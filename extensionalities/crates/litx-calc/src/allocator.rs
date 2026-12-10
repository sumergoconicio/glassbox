//! Module: glassbox-calc static engine allocator and per-pool placement model.
//! File: allocator.rs.
//! Responsibility: Compute checked per-pool startup/serving peaks, piecewise-linear context inversion, discrete layer offload, and verdicts.

use crate::error::CalcError;
use crate::types::{
    AllocatorModel, AttentionKind, GpuRank, HardwareProfile, KvQuantFormat, LayerGeometry,
    MemoryTopology, ModelGeometry, PlacementPlan, PoolBudget, PoolKind, QuantSpec, Verdict,
    WorkloadSpec,
};

/// One mebibyte (`1,048,576` bytes).
const MIB: u64 = 1024 * 1024;
/// One gibibyte (`1,073,741,824` bytes).
const GIB: u64 = 1024 * MIB;
/// `0.25 GiB` baseline communication staging floor.
const QUARTER_GIB: u64 = 256 * MIB;
/// `0.5 GiB` baseline runtime/activation/capture scratch floor.
const HALF_GIB: u64 = 512 * MIB;
/// `0.75 GiB` per-rank discrete CUDA runtime baseline for `llama.cpp`.
const THREE_QUARTER_GIB: u64 = 768 * MIB;
/// `1.5 GiB` minimum comfortable headroom floor separating `Fits` from `TightFit`.
const ONE_AND_HALF_GIB: u64 = 1536 * MIB;
/// KV cache page/block allocation granularity in tokens (`16` tokens).
pub const KV_BLOCK_TOKENS: u64 = 16;
/// Baseline activation element width (`2` bytes for BF16/FP16).
const ACTIVATION_BYTES_PER_ELEM: u64 = 2;
/// Maximum micro-batch tokens considered in activation scratch `X = min(batch, 512) * hidden * 2`.
const ACTIVATION_BATCH_CAP: u64 = 512;
/// Default `vLLM` usable device memory ceiling percentage (`90%`), applied at most once.
const VLLM_USABLE_CEILING_PCT: u64 = 90;

/// Structured input bundle for [`evaluate_placement`].
#[derive(Debug, Clone)]
pub struct PlacementInput<'a> {
    /// Normalized per-layer model geometry.
    pub geometry: &'a ModelGeometry,
    /// Single-counted quantization specification.
    pub quant: &'a QuantSpec,
    /// Requested context, concurrency, KV format, and scenario flags.
    pub workload: &'a WorkloadSpec,
    /// Target host memory topology and capacities.
    pub host: &'a HardwareProfile,
    /// Closed static engine allocator model to evaluate.
    pub allocator: AllocatorModel,
    /// Resident model weight bytes to place in memory pools.
    pub resident_weight_bytes: u64,
    /// Resident vision or auxiliary module bytes required for the workload.
    pub aux_bytes: u64,
    /// Total disk/NVMe footprint of the model files in bytes.
    pub disk_footprint_bytes: u64,
    /// Largest single tensor payload bytes for repacking/loading scratch, when observed.
    pub largest_tensor_bytes: Option<u64>,
    /// True when `largest_tensor_bytes` was observed from only a subset of shards (a lower bound).
    pub largest_tensor_is_lower_bound: bool,
    /// Largest file size in bytes among shards whose tensor headers were not inspected.
    pub uninspected_max_shard_bytes: Option<u64>,
}

/// Parameters needed to construct one validated [`PoolBudget`].
struct PoolSpec {
    pool_id: String,
    kind: PoolKind,
    capacity_bytes: u64,
    usable_bytes: u64,
    weights_bytes: u64,
    aux_bytes: u64,
    replicated_tensor_bytes: u64,
    kv_cache_bytes: u64,
    recurrent_state_bytes: u64,
    runtime_overhead_bytes: u64,
    compute_scratch_bytes: u64,
    graph_bytes: u64,
    comm_bytes: u64,
    load_scratch_bytes: u64,
    mmap_duplication_bytes: u64,
    capture_scratch_bytes: u64,
    track_unified_residency: bool,
}

/// Evaluates static memory placement, per-pool startup/serving peaks, context inversion, and verdict.
///
/// Accepts `input: &PlacementInput<'_>`. Validates workload and geometry, applies allocator-owned
/// runtime/activation/graph/communication/offload rules across every physical memory pool or rank,
/// attempts discrete suffix-layer offload (`g in (0..L).rev()`) when supported and needed, and
/// solves piecewise-linear context inversion for `max_single_request_ctx` and
/// `guaranteed_ctx_at_concurrency`. Returns [`PlacementPlan`] or [`CalcError`] on invalid workload,
/// missing geometry, or checked integer overflow.
pub fn evaluate_placement(input: &PlacementInput<'_>) -> Result<PlacementPlan, CalcError> {
    input.workload.validate()?;
    if input.geometry.layers.is_empty()
        || input.geometry.hidden_size == 0
        || input.geometry.max_position_embeddings == 0
    {
        return Err(CalcError::InsufficientGeometry {
            detail:
                "model geometry requires positive layers, hidden_size, and max_position_embeddings"
                    .to_string(),
        });
    }

    let effective_ctx = input
        .workload
        .target_ctx
        .min(input.geometry.max_position_embeddings);
    let num_layers = input.geometry.layers.len();
    let total_layers_u32 = u32::try_from(num_layers).unwrap_or(u32::MAX);

    let activation_x = compute_activation_unit(
        input.workload.micro_batch_tokens,
        input.geometry.hidden_size,
    )?;
    let load_scratch_total = estimate_load_scratch_bytes(
        input.geometry,
        input.quant,
        input.resident_weight_bytes,
        input.largest_tensor_bytes,
        input.largest_tensor_is_lower_bound,
        input.uninspected_max_shard_bytes,
    );
    let mmap_copy_total = if input.workload.mmap_duplication_case {
        input.resident_weight_bytes
    } else {
        0
    };

    let kv_bytes_per_token_full =
        total_full_kv_bytes_per_token(&input.geometry.layers, input.workload.kv_quant)?;
    let recurrent_per_seq = total_recurrent_state_per_seq(&input.geometry.layers)?;
    let recurrent_copies =
        recurrent_state_copy_count(input.workload, input.allocator, recurrent_per_seq > 0)?;

    match &input.host.memory_topology {
        MemoryTopology::Unified {
            total_bytes,
            gpu_working_set_bytes,
            ..
        } => evaluate_unified_placement(
            input,
            *total_bytes,
            *gpu_working_set_bytes,
            effective_ctx,
            activation_x,
            load_scratch_total,
            mmap_copy_total,
            kv_bytes_per_token_full,
            recurrent_per_seq,
            recurrent_copies,
            total_layers_u32,
        ),
        MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_total_bytes,
            host_ram_usable_bytes,
            ..
        } => evaluate_discrete_placement(
            input,
            gpu_ranks,
            *host_ram_total_bytes,
            *host_ram_usable_bytes,
            effective_ctx,
            activation_x,
            load_scratch_total,
            mmap_copy_total,
            kv_bytes_per_token_full,
            recurrent_per_seq,
            recurrent_copies,
            total_layers_u32,
        ),
    }
}

/// Computes exact KV cache bytes per token for one layer's [`AttentionKind`] under `kv_quant`.
///
/// Accepts `attention: &AttentionKind` and `kv_quant: KvQuantFormat`. Uses exact rational block
/// widths (`F16 = 2/1`, `Fp8 = 1/1`, `Q8_0 = 34/32`, `Q4_0 = 18/32`, `MlxAffine4BitG64 = 36/64`)
/// with ceiling division and checked `u64` math. Returns `0` for recurrent/SSM and feed-forward-only
/// ([`AttentionKind::None`]) layers, or [`CalcError::ArithmeticOverflow`] on overflow.
pub fn layer_kv_bytes_per_token(
    attention: &AttentionKind,
    kv_quant: KvQuantFormat,
) -> Result<u64, CalcError> {
    let (num, den) = kv_quant_rational(kv_quant);
    match attention {
        AttentionKind::FullGqa {
            num_kv_heads,
            head_dim_k,
            head_dim_v,
        }
        | AttentionKind::SlidingWindow {
            num_kv_heads,
            head_dim_k,
            head_dim_v,
            ..
        } => {
            let head_sum = u64::from(*head_dim_k)
                .checked_add(u64::from(*head_dim_v))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "kv_head_dim_sum",
                })?;
            let elems = u64::from(*num_kv_heads).checked_mul(head_sum).ok_or(
                CalcError::ArithmeticOverflow {
                    context: "kv_elements_per_token",
                },
            )?;
            rational_ceil_mul(elems, num, den, "kv_bytes_per_token")
        }
        AttentionKind::Mla {
            kv_lora_rank,
            qk_rope_head_dim,
            pad_bytes,
            ..
        } => {
            let elems = u64::from(*kv_lora_rank)
                .checked_add(u64::from(*qk_rope_head_dim))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "mla_elements_per_token",
                })?;
            let payload = rational_ceil_mul(elems, num, den, "mla_kv_bytes_per_token")?;
            payload
                .checked_add(u64::from(*pad_bytes))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "mla_kv_pad_bytes",
                })
        }
        AttentionKind::Recurrent { .. } | AttentionKind::None => Ok(0),
    }
}

/// Computes exact per-rank KV cache bytes per token for one layer under `kv_quant` and TP `ranks`.
///
/// Accepts `attention: &AttentionKind`, `kv_quant: KvQuantFormat`, and tensor-parallel rank count
/// `ranks`. When `ranks <= 1`, matches [`layer_kv_bytes_per_token`] identically. When `ranks > 1`:
/// - [`AttentionKind::FullGqa`] and [`AttentionKind::SlidingWindow`] partition KV heads across
///   ranks as `ceil(num_kv_heads / ranks)` when `num_kv_heads >= ranks`, or replicate `1` KV head
///   per rank when `0 < num_kv_heads < ranks` (matching vLLM KV-head replication).
/// - [`AttentionKind::Mla`] replicates its compressed latent KV cache on every TP rank (full
///   layer KV bytes per rank).
/// - [`AttentionKind::Recurrent`] and [`AttentionKind::None`] return `0`.
///
/// Returns per-rank KV bytes per token as `u64`, or [`CalcError::ArithmeticOverflow`] on overflow.
pub fn layer_per_rank_kv_bytes_per_token(
    attention: &AttentionKind,
    kv_quant: KvQuantFormat,
    ranks: u64,
) -> Result<u64, CalcError> {
    if ranks <= 1 {
        return layer_kv_bytes_per_token(attention, kv_quant);
    }
    let (num, den) = kv_quant_rational(kv_quant);
    match attention {
        AttentionKind::FullGqa {
            num_kv_heads,
            head_dim_k,
            head_dim_v,
        }
        | AttentionKind::SlidingWindow {
            num_kv_heads,
            head_dim_k,
            head_dim_v,
            ..
        } => {
            let per_rank_kv_heads = if *num_kv_heads == 0 {
                0
            } else if u64::from(*num_kv_heads) >= ranks {
                ceil_div(u64::from(*num_kv_heads), ranks)
            } else {
                1
            };
            let head_sum = u64::from(*head_dim_k)
                .checked_add(u64::from(*head_dim_v))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "kv_head_dim_sum",
                })?;
            let elems =
                per_rank_kv_heads
                    .checked_mul(head_sum)
                    .ok_or(CalcError::ArithmeticOverflow {
                        context: "per_rank_kv_elements_per_token",
                    })?;
            rational_ceil_mul(elems, num, den, "per_rank_kv_bytes_per_token")
        }
        AttentionKind::Mla { .. } => layer_kv_bytes_per_token(attention, kv_quant),
        AttentionKind::Recurrent { .. } | AttentionKind::None => Ok(0),
    }
}

/// Computes exact recurrent/SSM state bytes per active sequence for one layer.
///
/// Accepts `attention: &AttentionKind`. For [`AttentionKind::Recurrent`], computes
/// `conv_channels * conv_kernel * 4 + state_elements * state_dtype_bytes` with checked `u64` math.
/// Returns `0` for attention and feed-forward-only ([`AttentionKind::None`]) layers, or
/// [`CalcError::ArithmeticOverflow`] on overflow.
pub fn layer_recurrent_state_bytes(attention: &AttentionKind) -> Result<u64, CalcError> {
    match attention {
        AttentionKind::Recurrent {
            conv_channels,
            conv_kernel,
            state_elements,
            state_dtype_bytes,
        } => {
            let conv = conv_channels
                .checked_mul(u64::from(*conv_kernel))
                .and_then(|v| v.checked_mul(4))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "recurrent_conv_state_bytes",
                })?;
            let state = state_elements
                .checked_mul(u64::from(*state_dtype_bytes))
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "recurrent_hidden_state_bytes",
                })?;
            conv.checked_add(state)
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "recurrent_layer_state_bytes",
                })
        }
        AttentionKind::FullGqa { .. }
        | AttentionKind::SlidingWindow { .. }
        | AttentionKind::Mla { .. }
        | AttentionKind::None => Ok(0),
    }
}

/// Computes exact block-aligned forward KV cache bytes across `layers` for `per_req_ctx` and `concurrency`.
///
/// Accepts `layers`, `kv_quant`, `per_req_ctx` (tokens per request), and `concurrency` (`Q`).
/// Rounds token spans up to [`KV_BLOCK_TOKENS`] (`16`-token blocks), scales full-attention and MLA
/// layers by `Q * ceil(ctx/16) * 16`, and bounds sliding-window layers by
/// `Q * min(ceil(ctx/16), ceil(window/16)) * 16`. Returns total single-pool KV bytes or
/// [`CalcError::ArithmeticOverflow`].
pub fn forward_kv_bytes(
    layers: &[LayerGeometry],
    kv_quant: KvQuantFormat,
    per_req_ctx: u64,
    concurrency: u32,
) -> Result<u64, CalcError> {
    forward_per_rank_kv_bytes(layers, kv_quant, per_req_ctx, concurrency, 1)
}

/// Computes exact block-aligned per-rank forward KV cache bytes across `layers` for TP `ranks`.
///
/// Accepts `layers`, `kv_quant`, `per_req_ctx` (tokens per request), `concurrency` (`Q`), and
/// tensor-parallel rank count `ranks`. Uses [`layer_per_rank_kv_bytes_per_token`] so KV heads
/// replicate when `num_kv_heads < ranks` and MLA compressed caches replicate across every rank.
/// Returns per-rank KV bytes or [`CalcError::ArithmeticOverflow`].
pub fn forward_per_rank_kv_bytes(
    layers: &[LayerGeometry],
    kv_quant: KvQuantFormat,
    per_req_ctx: u64,
    concurrency: u32,
    ranks: u64,
) -> Result<u64, CalcError> {
    if per_req_ctx == 0 || concurrency == 0 || layers.is_empty() {
        return Ok(0);
    }
    let blocks = ceil_div(per_req_ctx, KV_BLOCK_TOKENS);
    let q = u64::from(concurrency);
    let mut total = 0_u64;

    for layer in layers {
        let bpt = layer_per_rank_kv_bytes_per_token(&layer.attention, kv_quant, ranks)?;
        if bpt == 0 {
            continue;
        }
        let layer_blocks = match layer.attention {
            AttentionKind::SlidingWindow { window_size, .. } => {
                let w_blocks = ceil_div(window_size, KV_BLOCK_TOKENS);
                blocks.min(w_blocks)
            }
            AttentionKind::FullGqa { .. } | AttentionKind::Mla { .. } => blocks,
            AttentionKind::Recurrent { .. } | AttentionKind::None => 0,
        };
        let tokens =
            layer_blocks
                .checked_mul(KV_BLOCK_TOKENS)
                .ok_or(CalcError::ArithmeticOverflow {
                    context: "kv_block_tokens",
                })?;
        let layer_bytes = q
            .checked_mul(tokens)
            .and_then(|v| v.checked_mul(bpt))
            .ok_or(CalcError::ArithmeticOverflow {
                context: "forward_kv_layer_bytes",
            })?;
        total = total
            .checked_add(layer_bytes)
            .ok_or(CalcError::ArithmeticOverflow {
                context: "forward_kv_total_bytes",
            })?;
    }
    Ok(total)
}

/// Solves exact piecewise-linear context inversion across sorted sliding-window breakpoints.
///
/// Accepts `layers`, `kv_quant`, `available_kv_bytes`, sequence count `concurrency` (`n = 1` or
/// `n = Q`), and `max_position_embeddings`. Finds the largest block-aligned token count `ctx = t * 16`
/// (capped at `max_position_embeddings`) satisfying
/// `n * 16 * [F * t + sum(S_i * min(t, ceil(w_i / 16)))] <= available_kv_bytes`. Returns
/// `max_position_embeddings` when KV cost saturates or all layers are recurrent, `0` when
/// `available_kv_bytes == 0` and attention layers exist, or [`CalcError::ArithmeticOverflow`].
pub fn invert_context_piecewise(
    layers: &[LayerGeometry],
    kv_quant: KvQuantFormat,
    available_kv_bytes: u64,
    concurrency: u32,
    max_position_embeddings: u64,
) -> Result<u64, CalcError> {
    invert_context_piecewise_per_rank(
        layers,
        kv_quant,
        Some(available_kv_bytes),
        concurrency,
        max_position_embeddings,
        1,
    )
}

/// Solves exact per-rank piecewise-linear context inversion with explicit fixed-memory feasibility.
///
/// Accepts `layers`, `kv_quant`, `available_kv_bytes: Option<u64>` (`None` when fixed non-KV or
/// startup memory already overflows the pool, `Some(bytes)` when fixed memory fits), `concurrency`
/// (`n = 1` or `n = Q`), `max_position_embeddings`, and tensor-parallel `ranks`. Returns `0`
/// immediately when `available_kv_bytes` is `None` (including for pure recurrent/SSM models), uses
/// [`layer_per_rank_kv_bytes_per_token`] so TP KV-head and MLA replication match forward placement
/// to within one [`KV_BLOCK_TOKENS`] block, and returns [`CalcError::ArithmeticOverflow`] on
/// integer overflow.
pub fn invert_context_piecewise_per_rank(
    layers: &[LayerGeometry],
    kv_quant: KvQuantFormat,
    available_kv_bytes: Option<u64>,
    concurrency: u32,
    max_position_embeddings: u64,
    ranks: u64,
) -> Result<u64, CalcError> {
    let Some(available_kv_bytes) = available_kv_bytes else {
        return Ok(0);
    };
    if concurrency == 0 || max_position_embeddings == 0 {
        return Ok(0);
    }

    let mut full_bpt: u128 = 0;
    let mut sliding: Vec<(u128, u128)> = Vec::new();

    for layer in layers {
        let bpt = u128::from(layer_per_rank_kv_bytes_per_token(
            &layer.attention,
            kv_quant,
            ranks,
        )?);
        if bpt == 0 {
            continue;
        }
        match layer.attention {
            AttentionKind::FullGqa { .. } | AttentionKind::Mla { .. } => {
                full_bpt = full_bpt
                    .checked_add(bpt)
                    .ok_or(CalcError::ArithmeticOverflow {
                        context: "invert_full_bpt",
                    })?;
            }
            AttentionKind::SlidingWindow { window_size, .. } => {
                let w_blocks = u128::from(ceil_div(window_size, KV_BLOCK_TOKENS));
                if w_blocks > 0 {
                    sliding.push((w_blocks, bpt));
                }
            }
            AttentionKind::Recurrent { .. } | AttentionKind::None => {}
        }
    }

    // Pure recurrent/SSM models require zero KV cache for any context length, provided fixed memory fit.
    if full_bpt == 0 && sliding.is_empty() {
        return Ok(max_position_embeddings);
    }
    if available_kv_bytes == 0 {
        return Ok(0);
    }

    sliding.sort_unstable_by_key(|&(w_blocks, _)| w_blocks);

    let budget = u128::from(available_kv_bytes);
    let n_times_b = u128::from(concurrency) * u128::from(KV_BLOCK_TOKENS);
    let mut active_bpt: u128 = full_bpt;
    for &(_, s_bpt) in &sliding {
        active_bpt = active_bpt
            .checked_add(s_bpt)
            .ok_or(CalcError::ArithmeticOverflow {
                context: "invert_active_bpt",
            })?;
    }

    let mut prev_t: u128 = 0;
    let mut prev_cost: u128 = 0;
    let mut idx = 0;

    while idx < sliding.len() {
        let wb = sliding[idx].0;
        let mut drop_bpt: u128 = 0;
        while idx < sliding.len() && sliding[idx].0 == wb {
            drop_bpt += sliding[idx].1;
            idx += 1;
        }

        if wb > prev_t {
            let slope = active_bpt * n_times_b;
            let delta_t = wb - prev_t;
            let seg_cost = slope.saturating_mul(delta_t);
            let next_cost = prev_cost.saturating_add(seg_cost);

            if next_cost > budget {
                let rem = budget.saturating_sub(prev_cost);
                let extra_t = rem.checked_div(slope).unwrap_or(0);
                let total_tokens = (prev_t + extra_t).saturating_mul(u128::from(KV_BLOCK_TOKENS));
                let capped = total_tokens.min(u128::from(max_position_embeddings));
                return Ok(capped as u64);
            }

            prev_t = wb;
            prev_cost = next_cost;
        }

        active_bpt = active_bpt.saturating_sub(drop_bpt);
    }

    // Past the largest sliding-window breakpoint: only full-attention / MLA slope remains.
    let full_slope = full_bpt * n_times_b;
    if full_slope == 0 {
        return Ok(max_position_embeddings);
    }

    let rem = budget.saturating_sub(prev_cost);
    let extra_t = rem / full_slope;
    let total_tokens = (prev_t + extra_t).saturating_mul(u128::from(KV_BLOCK_TOKENS));
    let capped = total_tokens.min(u128::from(max_position_embeddings));
    Ok(capped as u64)
}

/// Evaluates placement on a single unified-memory host (Apple Silicon, DGX Spark GB10, UMA).
///
/// Accepts placement inputs, unified memory totals, activation/scratch baselines, and precomputed
/// KV/recurrent metrics. Applies allocator-specific runtime, activation, CUDA graph, and working-set
/// rules (including single-applied `0.90` ceiling for `VllmPaged`), solves context inversion, and
/// returns a [`PlacementPlan`] or [`CalcError`] on overflow.
#[allow(clippy::too_many_arguments)]
fn evaluate_unified_placement(
    input: &PlacementInput<'_>,
    total_bytes: u64,
    gpu_working_set_bytes: u64,
    effective_ctx: u64,
    activation_x: u64,
    load_scratch: u64,
    mmap_copy: u64,
    kv_bytes_per_token_full: u64,
    recurrent_per_seq: u64,
    recurrent_copies: u64,
    total_layers: u32,
) -> Result<PlacementPlan, CalcError> {
    let mut notes = Vec::new();
    let usable_bytes = match input.allocator {
        AllocatorModel::VllmPaged => {
            let ninety_pct = percent_of_u64(total_bytes, VLLM_USABLE_CEILING_PCT, 100);
            let capped = gpu_working_set_bytes.min(ninety_pct);
            notes.push("Applied vLLM 0.90 usable memory ceiling once on unified pool.".to_string());
            capped
        }
        AllocatorModel::LlamaCppUnified
        | AllocatorModel::LlamaCppPartitioned
        | AllocatorModel::MlxUnified => gpu_working_set_bytes,
    };

    let (runtime_overhead, compute_scratch, graph_bytes, capture_scratch) = match input.allocator {
        AllocatorModel::LlamaCppUnified
        | AllocatorModel::LlamaCppPartitioned
        | AllocatorModel::MlxUnified => (
            HALF_GIB,
            HALF_GIB.max(checked_mul(activation_x, 8, "activation_scratch_8x")?),
            0,
            0,
        ),
        AllocatorModel::VllmPaged => {
            // Host (1.0 GiB) + CUDA rank (1.0 GiB) summed on UMA = 2.0 GiB.
            let runtime = checked_mul(GIB, 2, "vllm_uma_runtime")?;
            let act = GIB.max(checked_mul(activation_x, 12, "vllm_activation_12x")?);
            let graph = GIB.max(percent_of_u64(usable_bytes, 5, 100));
            (runtime, act, graph, HALF_GIB)
        }
    };

    let kv_bytes = forward_kv_bytes(
        &input.geometry.layers,
        input.workload.kv_quant,
        effective_ctx,
        input.workload.concurrency,
    )?;
    let recurrent_bytes = checked_mul(recurrent_per_seq, recurrent_copies, "uma_recurrent_bytes")?;

    let pool = build_pool_budget(PoolSpec {
        pool_id: "unified".to_string(),
        kind: PoolKind::Unified,
        capacity_bytes: total_bytes,
        usable_bytes,
        weights_bytes: input.resident_weight_bytes,
        aux_bytes: input.aux_bytes,
        replicated_tensor_bytes: 0,
        kv_cache_bytes: kv_bytes,
        recurrent_state_bytes: recurrent_bytes,
        runtime_overhead_bytes: runtime_overhead,
        compute_scratch_bytes: compute_scratch,
        graph_bytes,
        comm_bytes: 0,
        load_scratch_bytes: load_scratch,
        mmap_duplication_bytes: mmap_copy,
        capture_scratch_bytes: capture_scratch,
        track_unified_residency: true,
    })?;

    let avail_kv = available_kv_for_pool(&pool);
    let single_n = match input.allocator {
        AllocatorModel::LlamaCppPartitioned => input.workload.concurrency,
        AllocatorModel::LlamaCppUnified
        | AllocatorModel::VllmPaged
        | AllocatorModel::MlxUnified => 1,
    };
    let max_single_request_ctx = invert_context_piecewise_per_rank(
        &input.geometry.layers,
        input.workload.kv_quant,
        avail_kv,
        single_n,
        input.geometry.max_position_embeddings,
        1,
    )?;
    let guaranteed_ctx_at_concurrency = invert_context_piecewise_per_rank(
        &input.geometry.layers,
        input.workload.kv_quant,
        avail_kv,
        input.workload.concurrency,
        input.geometry.max_position_embeddings,
        1,
    )?;

    let tight_margin_bytes = tight_margin_for(pool.usable_bytes);
    let verdict = classify_non_offload_verdict(pool.headroom_bytes, tight_margin_bytes);
    let headroom_bytes = pool.headroom_bytes;

    Ok(PlacementPlan {
        allocator: input.allocator,
        verdict,
        tight_margin_bytes,
        gpu_pools: Vec::new(),
        unified_pool: Some(pool),
        host_ram: None,
        gpu_layers_offloaded: total_layers,
        total_layers,
        alpha_gpu: 1.0,
        max_single_request_ctx,
        guaranteed_ctx_at_concurrency,
        kv_bytes_per_token_full,
        recurrent_state_per_seq_bytes: recurrent_per_seq,
        nvme_disk_footprint_bytes: input.disk_footprint_bytes,
        nvme_inference_fetch_bytes_per_step: 0,
        binding_pool_id: "unified".to_string(),
        headroom_bytes,
        notes,
    })
}

/// Evaluates placement on a discrete GPU (1..N ranks) + optional host RAM topology.
///
/// Accepts placement inputs, discrete rank list, host RAM bounds, and precomputed sizing baselines.
/// First tries full GPU placement (`g = L`). When a GPU rank overflows and the allocator supports
/// RAM offload (`LlamaCpp*`), enumerates suffix-layer offload counts `g in (0..L).rev()` against
/// both startup and serving peaks on GPU ranks and host RAM. Returns [`PlacementPlan`] or
/// [`CalcError`] on overflow.
#[allow(clippy::too_many_arguments)]
fn evaluate_discrete_placement(
    input: &PlacementInput<'_>,
    gpu_ranks: &[GpuRank],
    host_ram_total_bytes: u64,
    host_ram_usable_bytes: u64,
    effective_ctx: u64,
    activation_x: u64,
    load_scratch_total: u64,
    mmap_copy_total: u64,
    kv_bytes_per_token_full: u64,
    recurrent_per_seq: u64,
    recurrent_copies: u64,
    total_layers: u32,
) -> Result<PlacementPlan, CalcError> {
    let mut notes = Vec::new();
    if input.allocator == AllocatorModel::MlxUnified {
        notes.push(
            "MlxUnified targets unified Apple Silicon hosts; evaluated against discrete GPU ranks without RAM offload."
                .to_string(),
        );
    }

    // CPU-only discrete host (zero GPU ranks).
    if gpu_ranks.is_empty() {
        return evaluate_cpu_only_discrete(
            input,
            host_ram_total_bytes,
            host_ram_usable_bytes,
            effective_ctx,
            activation_x,
            load_scratch_total,
            mmap_copy_total,
            kv_bytes_per_token_full,
            recurrent_per_seq,
            recurrent_copies,
            total_layers,
            notes,
        );
    }

    // Attempt full GPU placement (`g = L`).
    let full_attempt = build_discrete_attempt(
        input,
        gpu_ranks,
        host_ram_total_bytes,
        host_ram_usable_bytes,
        effective_ctx,
        activation_x,
        load_scratch_total,
        mmap_copy_total,
        recurrent_copies,
        input.geometry.layers.len(),
    )?;

    let gpu_min_headroom = full_attempt
        .gpu_pools
        .iter()
        .map(|p| p.headroom_bytes)
        .min()
        .unwrap_or(i64::MIN);

    if gpu_min_headroom >= 0 {
        return finalize_discrete_plan(
            input,
            full_attempt,
            total_layers,
            total_layers,
            false,
            kv_bytes_per_token_full,
            recurrent_per_seq,
            notes,
        );
    }

    // GPU overflow: if allocator supports RAM offload and host RAM is usable, search suffix layers `g in (0..L).rev()`.
    if input.allocator.supports_ram_offload() && host_ram_usable_bytes > 0 {
        let num_layers = input.geometry.layers.len();
        for g in (0..num_layers).rev() {
            let attempt = build_discrete_attempt(
                input,
                gpu_ranks,
                host_ram_total_bytes,
                host_ram_usable_bytes,
                effective_ctx,
                activation_x,
                load_scratch_total,
                mmap_copy_total,
                recurrent_copies,
                g,
            )?;

            let gpu_ok = if g == 0 {
                true
            } else {
                attempt.gpu_pools.iter().all(|p| p.headroom_bytes >= 0)
            };
            let ram_ok = attempt
                .host_ram
                .as_ref()
                .is_some_and(|ram| ram.headroom_bytes >= 0);

            if gpu_ok && ram_ok {
                notes.push(format!(
                    "VRAM overflow resolved via suffix-layer RAM offload: {g}/{num_layers} layers on GPU, embeddings + {} layers in host RAM.",
                    num_layers - g
                ));
                return finalize_discrete_plan(
                    input,
                    attempt,
                    u32::try_from(g).unwrap_or(0),
                    total_layers,
                    true,
                    kv_bytes_per_token_full,
                    recurrent_per_seq,
                    notes,
                );
            }
        }
        notes.push(
            "Combined GPU VRAM and host RAM cannot fit model and target context.".to_string(),
        );
    } else if !input.allocator.supports_ram_offload() {
        notes.push(format!(
            "Allocator '{}' does not support host RAM layer offload on GPU VRAM overflow.",
            input.allocator.engine_id()
        ));
    }

    finalize_discrete_plan(
        input,
        full_attempt,
        total_layers,
        total_layers,
        false,
        kv_bytes_per_token_full,
        recurrent_per_seq,
        notes,
    )
}

/// Evaluates a discrete profile that has zero GPU ranks (host RAM only).
///
/// Accepts placement inputs, host RAM capacity/usable bounds, and sizing baselines. Returns
/// `Verdict::DoesNotFit` for non-offloading GPU allocators (`VllmPaged`, `MlxUnified`) or
/// evaluates full CPU RAM execution for `LlamaCpp*`. Returns [`PlacementPlan`] or [`CalcError`].
#[allow(clippy::too_many_arguments)]
fn evaluate_cpu_only_discrete(
    input: &PlacementInput<'_>,
    host_ram_total_bytes: u64,
    host_ram_usable_bytes: u64,
    effective_ctx: u64,
    activation_x: u64,
    load_scratch_total: u64,
    mmap_copy_total: u64,
    kv_bytes_per_token_full: u64,
    recurrent_per_seq: u64,
    recurrent_copies: u64,
    total_layers: u32,
    mut notes: Vec<String>,
) -> Result<PlacementPlan, CalcError> {
    let kv_bytes = forward_kv_bytes(
        &input.geometry.layers,
        input.workload.kv_quant,
        effective_ctx,
        input.workload.concurrency,
    )?;
    let recurrent_bytes = checked_mul(recurrent_per_seq, recurrent_copies, "cpu_recurrent_bytes")?;
    let runtime = if input.allocator == AllocatorModel::VllmPaged {
        GIB
    } else {
        HALF_GIB
    };
    let act = HALF_GIB.max(checked_mul(activation_x, 8, "cpu_activation_8x")?);

    let host_pool = build_pool_budget(PoolSpec {
        pool_id: "host_ram".to_string(),
        kind: PoolKind::HostRam,
        capacity_bytes: host_ram_total_bytes,
        usable_bytes: host_ram_usable_bytes,
        weights_bytes: input.resident_weight_bytes,
        aux_bytes: input.aux_bytes,
        replicated_tensor_bytes: 0,
        kv_cache_bytes: kv_bytes,
        recurrent_state_bytes: recurrent_bytes,
        runtime_overhead_bytes: runtime,
        compute_scratch_bytes: act,
        graph_bytes: 0,
        comm_bytes: 0,
        load_scratch_bytes: load_scratch_total,
        mmap_duplication_bytes: mmap_copy_total,
        capture_scratch_bytes: 0,
        track_unified_residency: false,
    })?;

    let tight_margin_bytes = tight_margin_for(host_pool.usable_bytes);
    let headroom_bytes = host_pool.headroom_bytes;

    if !input.allocator.supports_ram_offload() {
        notes.push(format!(
            "Allocator '{}' requires GPU memory ranks; zero GPU ranks present.",
            input.allocator.engine_id()
        ));
        return Ok(PlacementPlan {
            allocator: input.allocator,
            verdict: Verdict::DoesNotFit,
            tight_margin_bytes,
            gpu_pools: Vec::new(),
            unified_pool: None,
            host_ram: Some(host_pool),
            gpu_layers_offloaded: 0,
            total_layers,
            alpha_gpu: 0.0,
            max_single_request_ctx: 0,
            guaranteed_ctx_at_concurrency: 0,
            kv_bytes_per_token_full,
            recurrent_state_per_seq_bytes: recurrent_per_seq,
            nvme_disk_footprint_bytes: input.disk_footprint_bytes,
            nvme_inference_fetch_bytes_per_step: 0,
            binding_pool_id: "host_ram".to_string(),
            headroom_bytes,
            notes,
        });
    }

    let avail_kv = available_kv_for_pool(&host_pool);
    let single_n = match input.allocator {
        AllocatorModel::LlamaCppPartitioned => input.workload.concurrency,
        _ => 1,
    };
    let max_single_request_ctx = invert_context_piecewise_per_rank(
        &input.geometry.layers,
        input.workload.kv_quant,
        avail_kv,
        single_n,
        input.geometry.max_position_embeddings,
        1,
    )?;
    let guaranteed_ctx_at_concurrency = invert_context_piecewise_per_rank(
        &input.geometry.layers,
        input.workload.kv_quant,
        avail_kv,
        input.workload.concurrency,
        input.geometry.max_position_embeddings,
        1,
    )?;

    let verdict = if host_pool.headroom_bytes >= 0 {
        notes.push("No discrete GPU present; executing all layers in host RAM.".to_string());
        Verdict::RamOffloadSlow
    } else {
        Verdict::DoesNotFit
    };

    Ok(PlacementPlan {
        allocator: input.allocator,
        verdict,
        tight_margin_bytes,
        gpu_pools: Vec::new(),
        unified_pool: None,
        host_ram: Some(host_pool),
        gpu_layers_offloaded: 0,
        total_layers,
        alpha_gpu: 0.0,
        max_single_request_ctx,
        guaranteed_ctx_at_concurrency,
        kv_bytes_per_token_full,
        recurrent_state_per_seq_bytes: recurrent_per_seq,
        nvme_disk_footprint_bytes: input.disk_footprint_bytes,
        nvme_inference_fetch_bytes_per_step: 0,
        binding_pool_id: "host_ram".to_string(),
        headroom_bytes,
        notes,
    })
}

/// Intermediate per-pool budgets for one discrete layer-split candidate `g` (`0..=L`).
struct DiscreteAttempt {
    gpu_pools: Vec<PoolBudget>,
    host_ram: Option<PoolBudget>,
    gpu_layer_start: usize,
}

/// Builds per-rank GPU and host RAM [`PoolBudget`] entries for suffix-layer count `g_layers_on_gpu`.
///
/// Accepts placement inputs, discrete `gpu_ranks`, host RAM bounds, sizing baselines, and
/// `g_layers_on_gpu` (`0..=L`). When `g_layers_on_gpu == L`, places all model weights and aux bytes
/// across GPU ranks (sharding non-replicated weights across TP ranks and keeping embeddings/norms
/// replicated when `ranks > 1`). When `g_layers_on_gpu < L`, keeps embeddings and prefix layers
/// `0..L-g` in host RAM and places suffix layers `L-g..L` (with their KV and recurrent state) on
/// GPU ranks. Every active GPU rank (`g_layers_on_gpu > 0`) budgets the full `load_scratch_total`
/// without dividing across ranks because a single tensor or uninspected shard file bound cannot be
/// proven divisible across ranks. Returns [`DiscreteAttempt`] or [`CalcError`] on overflow.
#[allow(clippy::too_many_arguments)]
fn build_discrete_attempt(
    input: &PlacementInput<'_>,
    gpu_ranks: &[GpuRank],
    host_ram_total_bytes: u64,
    host_ram_usable_bytes: u64,
    effective_ctx: u64,
    activation_x: u64,
    load_scratch_total: u64,
    mmap_copy_total: u64,
    recurrent_copies: u64,
    g_layers_on_gpu: usize,
) -> Result<DiscreteAttempt, CalcError> {
    let num_layers = input.geometry.layers.len();
    let gpu_layer_start = num_layers.saturating_sub(g_layers_on_gpu);
    let ram_layers = &input.geometry.layers[..gpu_layer_start];
    let gpu_layers = &input.geometry.layers[gpu_layer_start..];
    let ranks = gpu_ranks.len() as u64;

    let embedding_bytes = estimate_embedding_bytes(input.geometry, input.resident_weight_bytes);
    let (gpu_weights_total, ram_weights_total, gpu_aux_total, ram_aux_total) =
        if g_layers_on_gpu == num_layers {
            (input.resident_weight_bytes, 0_u64, input.aux_bytes, 0_u64)
        } else if g_layers_on_gpu == 0 {
            (0_u64, input.resident_weight_bytes, 0_u64, input.aux_bytes)
        } else {
            let layer_weight_pool = input.resident_weight_bytes.saturating_sub(embedding_bytes);
            let gpu_w = ((u128::from(layer_weight_pool) * (g_layers_on_gpu as u128))
                / (num_layers as u128)) as u64;
            let ram_w = input.resident_weight_bytes.saturating_sub(gpu_w);
            (gpu_w, ram_w, 0_u64, input.aux_bytes)
        };

    let per_rank_kv = if g_layers_on_gpu > 0 {
        forward_per_rank_kv_bytes(
            gpu_layers,
            input.workload.kv_quant,
            effective_ctx,
            input.workload.concurrency,
            ranks,
        )?
    } else {
        0
    };
    let ram_kv_total = forward_kv_bytes(
        ram_layers,
        input.workload.kv_quant,
        effective_ctx,
        input.workload.concurrency,
    )?;

    let gpu_rec_per_seq = total_recurrent_state_per_seq(gpu_layers)?;
    let ram_rec_per_seq = total_recurrent_state_per_seq(ram_layers)?;
    let gpu_rec_total = checked_mul(gpu_rec_per_seq, recurrent_copies, "gpu_recurrent_bytes")?;
    let ram_rec_total = checked_mul(ram_rec_per_seq, recurrent_copies, "ram_recurrent_bytes")?;

    let replicated_per_rank = if ranks > 1 && g_layers_on_gpu == num_layers {
        embedding_bytes.min(gpu_weights_total)
    } else {
        0
    };
    let sharded_gpu_weights = gpu_weights_total.saturating_sub(replicated_per_rank);
    let per_rank_weights = if g_layers_on_gpu > 0 {
        ceil_div(sharded_gpu_weights, ranks)
    } else {
        0
    };
    let per_rank_aux = if g_layers_on_gpu > 0 {
        ceil_div(gpu_aux_total, ranks)
    } else {
        0
    };
    let per_rank_rec = if g_layers_on_gpu > 0 {
        ceil_div(gpu_rec_total, ranks)
    } else {
        0
    };
    let per_rank_load_scratch = if g_layers_on_gpu > 0 {
        load_scratch_total
    } else {
        0
    };

    let mut gpu_pools = Vec::with_capacity(gpu_ranks.len());
    for rank in gpu_ranks {
        let usable = match input.allocator {
            AllocatorModel::VllmPaged => {
                let ninety_pct =
                    percent_of_u64(rank.vram_total_bytes, VLLM_USABLE_CEILING_PCT, 100);
                rank.vram_usable_bytes.min(ninety_pct)
            }
            AllocatorModel::LlamaCppUnified
            | AllocatorModel::LlamaCppPartitioned
            | AllocatorModel::MlxUnified => rank.vram_usable_bytes,
        };

        let (runtime, act, graph, comm, capture) = if g_layers_on_gpu == 0 {
            (0, 0, 0, 0, 0)
        } else {
            match input.allocator {
                AllocatorModel::LlamaCppUnified | AllocatorModel::LlamaCppPartitioned => {
                    let act = HALF_GIB.max(checked_mul(activation_x, 8, "llamacpp_act_8x")?);
                    let comm = if ranks > 1 {
                        QUARTER_GIB.max(checked_mul(activation_x, 2, "llamacpp_tp_comm_2x")?)
                    } else {
                        0
                    };
                    (THREE_QUARTER_GIB, act, 0, comm, 0)
                }
                AllocatorModel::VllmPaged => {
                    let act = GIB.max(checked_mul(activation_x, 12, "vllm_act_12x")?);
                    let graph = GIB.max(percent_of_u64(usable, 5, 100));
                    let comm = if ranks > 1 {
                        QUARTER_GIB.max(checked_mul(activation_x, 2, "vllm_tp_comm_2x")?)
                    } else {
                        0
                    };
                    (GIB, act, graph, comm, HALF_GIB)
                }
                AllocatorModel::MlxUnified => {
                    let act = HALF_GIB.max(checked_mul(activation_x, 8, "mlx_act_8x")?);
                    (HALF_GIB, act, 0, 0, 0)
                }
            }
        };

        gpu_pools.push(build_pool_budget(PoolSpec {
            pool_id: format!("gpu:{}", rank.rank_index),
            kind: PoolKind::GpuRank,
            capacity_bytes: rank.vram_total_bytes,
            usable_bytes: usable,
            weights_bytes: per_rank_weights,
            aux_bytes: per_rank_aux,
            replicated_tensor_bytes: replicated_per_rank,
            kv_cache_bytes: per_rank_kv,
            recurrent_state_bytes: per_rank_rec,
            runtime_overhead_bytes: runtime,
            compute_scratch_bytes: act,
            graph_bytes: graph,
            comm_bytes: comm,
            load_scratch_bytes: per_rank_load_scratch,
            mmap_duplication_bytes: 0,
            capture_scratch_bytes: capture,
            track_unified_residency: false,
        })?);
    }

    let host_ram = if host_ram_total_bytes > 0 {
        let host_runtime = match input.allocator {
            AllocatorModel::VllmPaged => GIB,
            AllocatorModel::LlamaCppUnified
            | AllocatorModel::LlamaCppPartitioned
            | AllocatorModel::MlxUnified => HALF_GIB,
        };
        let host_act = if g_layers_on_gpu < num_layers {
            HALF_GIB.max(checked_mul(activation_x, 8, "host_ram_act_8x")?)
        } else {
            0
        };
        Some(build_pool_budget(PoolSpec {
            pool_id: "host_ram".to_string(),
            kind: PoolKind::HostRam,
            capacity_bytes: host_ram_total_bytes,
            usable_bytes: host_ram_usable_bytes,
            weights_bytes: ram_weights_total,
            aux_bytes: ram_aux_total,
            replicated_tensor_bytes: 0,
            kv_cache_bytes: ram_kv_total,
            recurrent_state_bytes: ram_rec_total,
            runtime_overhead_bytes: host_runtime,
            compute_scratch_bytes: host_act,
            graph_bytes: 0,
            comm_bytes: 0,
            load_scratch_bytes: load_scratch_total,
            mmap_duplication_bytes: mmap_copy_total,
            capture_scratch_bytes: 0,
            track_unified_residency: false,
        })?)
    } else {
        None
    };

    Ok(DiscreteAttempt {
        gpu_pools,
        host_ram,
        gpu_layer_start,
    })
}

/// Converts a finalized [`DiscreteAttempt`] into a [`PlacementPlan`] with inverted context limits.
///
/// Accepts `input`, `attempt`, offloaded GPU layer count, total layers, whether RAM offload
/// resolved VRAM overflow, full-attention KV bytes/token, recurrent state/seq, and factual notes.
/// Evaluates every active discrete pool (`gpu_pools` when `gpu_layers_offloaded > 0`, plus active
/// `host_ram` when `binding_peak_bytes > 0`) against its own [`tight_margin_for`] reserve so
/// `Verdict::Fits` is emitted only when every active pool fits and clears its own tight margin.
/// Returns [`PlacementPlan`] or [`CalcError`] on arithmetic overflow or missing pools.
#[allow(clippy::too_many_arguments)]
fn finalize_discrete_plan(
    input: &PlacementInput<'_>,
    attempt: DiscreteAttempt,
    gpu_layers_offloaded: u32,
    total_layers: u32,
    is_ram_offload: bool,
    kv_bytes_per_token_full: u64,
    recurrent_per_seq: u64,
    notes: Vec<String>,
) -> Result<PlacementPlan, CalcError> {
    let single_n = match input.allocator {
        AllocatorModel::LlamaCppPartitioned => input.workload.concurrency,
        AllocatorModel::LlamaCppUnified
        | AllocatorModel::VllmPaged
        | AllocatorModel::MlxUnified => 1,
    };

    let gpu_layers = &input.geometry.layers[attempt.gpu_layer_start..];
    let ram_layers = &input.geometry.layers[..attempt.gpu_layer_start];

    let (max_single_ctx, guaranteed_ctx) = invert_discrete_context(
        input,
        &attempt,
        gpu_layers,
        ram_layers,
        single_n,
        input.workload.concurrency,
    )?;

    // Collect every active discrete pool: GPU ranks when layers are on GPU, plus active host RAM.
    let mut active_pools: Vec<&PoolBudget> = Vec::new();
    if gpu_layers_offloaded > 0 {
        active_pools.extend(attempt.gpu_pools.iter());
    }
    if let Some(ref ram) = attempt.host_ram
        && ram.binding_peak_bytes > 0
    {
        active_pools.push(ram);
    }
    if active_pools.is_empty()
        && let Some(ref ram) = attempt.host_ram
    {
        active_pools.push(ram);
    }

    let (binding, non_offload_verdict) = select_binding_discrete_pool(&active_pools)?;
    let binding_pool_id = binding.pool_id.clone();
    let headroom_bytes = binding.headroom_bytes;
    let tight_margin_bytes = tight_margin_for(binding.usable_bytes);

    let verdict = if is_ram_offload {
        Verdict::RamOffloadSlow
    } else {
        non_offload_verdict
    };

    let alpha_gpu = if total_layers > 0 {
        f64::from(gpu_layers_offloaded) / f64::from(total_layers)
    } else {
        0.0
    };

    Ok(PlacementPlan {
        allocator: input.allocator,
        verdict,
        tight_margin_bytes,
        gpu_pools: attempt.gpu_pools,
        unified_pool: None,
        host_ram: attempt.host_ram,
        gpu_layers_offloaded,
        total_layers,
        alpha_gpu,
        max_single_request_ctx: max_single_ctx,
        guaranteed_ctx_at_concurrency: guaranteed_ctx,
        kv_bytes_per_token_full,
        recurrent_state_per_seq_bytes: recurrent_per_seq,
        nvme_disk_footprint_bytes: input.disk_footprint_bytes,
        nvme_inference_fetch_bytes_per_step: 0,
        binding_pool_id,
        headroom_bytes,
        notes,
    })
}

/// Evaluates every active discrete [`PoolBudget`] against its own tight-margin threshold and selects the binding pool.
///
/// Accepts `active_pools: &[&PoolBudget]`. Evaluates each pool's `headroom_bytes` against
/// `tight_margin_for(pool.usable_bytes)`:
/// - If any active pool overflows (`headroom_bytes < 0`), returns `Verdict::DoesNotFit` and binds
///   to the pool with the lowest `headroom_bytes` (tie-broken by `pool_id`).
/// - Else if any active pool misses its own tight-margin threshold
///   (`(headroom_bytes as u64) < tight_margin_for(pool.usable_bytes)`), returns `Verdict::TightFit`
///   and binds to the violating pool with the deepest deficit below its own tight margin
///   (`headroom_bytes - tight_margin`, then lowest `headroom_bytes`, then `pool_id`).
/// - Otherwise every active pool fits and clears its own reserve; returns `Verdict::Fits` and binds
///   to the pool with the lowest `headroom_bytes` (tie-broken by `pool_id`).
///
/// Returns `Ok((binding_pool, non_offload_verdict))` or [`CalcError::InsufficientGeometry`] when
/// `active_pools` is empty.
fn select_binding_discrete_pool<'a>(
    active_pools: &[&'a PoolBudget],
) -> Result<(&'a PoolBudget, Verdict), CalcError> {
    let mut worst: Option<(&'a PoolBudget, u8, i128)> = None;

    for &pool in active_pools {
        let margin = tight_margin_for(pool.usable_bytes);
        let pool_verdict = classify_non_offload_verdict(pool.headroom_bytes, margin);
        let severity_rank = match pool_verdict {
            Verdict::DoesNotFit => 0_u8,
            Verdict::TightFit => 1_u8,
            Verdict::Fits | Verdict::RamOffloadSlow => 2_u8,
        };
        let metric = match pool_verdict {
            Verdict::TightFit => i128::from(pool.headroom_bytes) - i128::from(margin),
            _ => i128::from(pool.headroom_bytes),
        };
        let is_worse = match worst {
            None => true,
            Some((cur_pool, cur_rank, cur_metric)) => {
                (
                    severity_rank,
                    metric,
                    pool.headroom_bytes,
                    pool.pool_id.as_str(),
                ) < (
                    cur_rank,
                    cur_metric,
                    cur_pool.headroom_bytes,
                    cur_pool.pool_id.as_str(),
                )
            }
        };
        if is_worse {
            worst = Some((pool, severity_rank, metric));
        }
    }

    let (binding, severity_rank, _) = worst.ok_or_else(|| CalcError::InsufficientGeometry {
        detail: "no active memory pools present on discrete hardware profile".to_string(),
    })?;
    let verdict = match severity_rank {
        0 => Verdict::DoesNotFit,
        1 => Verdict::TightFit,
        _ => Verdict::Fits,
    };
    Ok((binding, verdict))
}

/// Solves piecewise-linear context inversion across discrete GPU ranks and optional host RAM layers.
///
/// Accepts `input`, `attempt`, GPU-owned `gpu_layers`, RAM-owned `ram_layers`, `single_n`, and
/// `concurrent_n`. Solves per-rank GPU KV limits directly against the tightest rank's available KV
/// budget (using [`invert_context_piecewise_per_rank`] so TP KV-head and MLA replication match
/// forward placement) and takes the minimum achievable context across GPU and host RAM pools.
/// Returns `(max_single_request_ctx, guaranteed_ctx_at_concurrency)` or [`CalcError`].
fn invert_discrete_context(
    input: &PlacementInput<'_>,
    attempt: &DiscreteAttempt,
    gpu_layers: &[LayerGeometry],
    ram_layers: &[LayerGeometry],
    single_n: u32,
    concurrent_n: u32,
) -> Result<(u64, u64), CalcError> {
    let mut single_ctx = input.geometry.max_position_embeddings;
    let mut conc_ctx = input.geometry.max_position_embeddings;

    if !gpu_layers.is_empty() && !attempt.gpu_pools.is_empty() {
        let ranks = attempt.gpu_pools.len() as u64;
        let mut min_rank_avail: Option<u64> = Some(u64::MAX);
        for pool in &attempt.gpu_pools {
            match available_kv_for_pool(pool) {
                Some(avail) => {
                    min_rank_avail = min_rank_avail.map(|cur| cur.min(avail));
                }
                None => {
                    min_rank_avail = None;
                    break;
                }
            }
        }
        single_ctx = single_ctx.min(invert_context_piecewise_per_rank(
            gpu_layers,
            input.workload.kv_quant,
            min_rank_avail,
            single_n,
            input.geometry.max_position_embeddings,
            ranks,
        )?);
        conc_ctx = conc_ctx.min(invert_context_piecewise_per_rank(
            gpu_layers,
            input.workload.kv_quant,
            min_rank_avail,
            concurrent_n,
            input.geometry.max_position_embeddings,
            ranks,
        )?);
    }

    if !ram_layers.is_empty() {
        let ram_avail = attempt.host_ram.as_ref().and_then(available_kv_for_pool);
        single_ctx = single_ctx.min(invert_context_piecewise_per_rank(
            ram_layers,
            input.workload.kv_quant,
            ram_avail,
            single_n,
            input.geometry.max_position_embeddings,
            1,
        )?);
        conc_ctx = conc_ctx.min(invert_context_piecewise_per_rank(
            ram_layers,
            input.workload.kv_quant,
            ram_avail,
            concurrent_n,
            input.geometry.max_position_embeddings,
            1,
        )?);
    }

    // If host RAM cannot even fit fixed non-KV startup overhead, zero out achievable context.
    if let Some(ref ram) = attempt.host_ram
        && ram_layers.is_empty()
        && available_kv_for_pool(ram).is_none()
    {
        return Ok((0, 0));
    }

    Ok((single_ctx, conc_ctx))
}

/// Builds a validated [`PoolBudget`] computing serving peak, startup peak, binding peak, and headroom.
///
/// Accepts `spec: PoolSpec`. Computes:
/// - `serving_peak = W + aux + replicated + R + A + G + C + recurrent + kv`
/// - `startup_peak = max(serving_peak, W + aux + replicated + R + load_scratch + mmap_copy, serving_peak + capture_scratch)`
/// - `binding_peak = max(serving_peak, startup_peak)`
/// - `headroom = usable - binding_peak` (signed `i64`).
///
/// Returns [`PoolBudget`] or [`CalcError::ArithmeticOverflow`].
fn build_pool_budget(spec: PoolSpec) -> Result<PoolBudget, CalcError> {
    let base_resident = checked_add(spec.weights_bytes, spec.aux_bytes, "pool_weights_aux")?;
    let base_resident = checked_add(
        base_resident,
        spec.replicated_tensor_bytes,
        "pool_replicated",
    )?;
    let base_with_runtime =
        checked_add(base_resident, spec.runtime_overhead_bytes, "pool_runtime")?;

    let serving_peak = checked_add(
        base_with_runtime,
        spec.compute_scratch_bytes,
        "pool_serving_act",
    )?;
    let serving_peak = checked_add(serving_peak, spec.graph_bytes, "pool_serving_graph")?;
    let serving_peak = checked_add(serving_peak, spec.comm_bytes, "pool_serving_comm")?;
    let serving_peak = checked_add(
        serving_peak,
        spec.recurrent_state_bytes,
        "pool_serving_recurrent",
    )?;
    let serving_peak = checked_add(serving_peak, spec.kv_cache_bytes, "pool_serving_kv")?;

    let load_peak = checked_add(
        base_with_runtime,
        spec.load_scratch_bytes,
        "pool_load_scratch",
    )?;
    let load_peak = checked_add(load_peak, spec.mmap_duplication_bytes, "pool_mmap_copy")?;
    let capture_peak = checked_add(
        serving_peak,
        spec.capture_scratch_bytes,
        "pool_capture_scratch",
    )?;

    let startup_peak = serving_peak.max(load_peak).max(capture_peak);
    let binding_peak = serving_peak.max(startup_peak);
    let headroom = signed_headroom(spec.usable_bytes, binding_peak);

    let (mapped_bytes, physical_resident_bytes, gpu_visible_bytes) = if spec.track_unified_residency
    {
        (
            Some(base_resident),
            Some(serving_peak),
            Some(serving_peak.min(spec.usable_bytes)),
        )
    } else {
        (None, None, None)
    };

    Ok(PoolBudget {
        pool_id: spec.pool_id,
        kind: spec.kind,
        capacity_bytes: spec.capacity_bytes,
        usable_bytes: spec.usable_bytes,
        weights_bytes: spec.weights_bytes,
        aux_bytes: spec.aux_bytes,
        replicated_tensor_bytes: spec.replicated_tensor_bytes,
        kv_cache_bytes: spec.kv_cache_bytes,
        recurrent_state_bytes: spec.recurrent_state_bytes,
        runtime_overhead_bytes: spec.runtime_overhead_bytes,
        compute_scratch_bytes: spec.compute_scratch_bytes,
        graph_bytes: spec.graph_bytes,
        comm_bytes: spec.comm_bytes,
        load_scratch_bytes: spec.load_scratch_bytes,
        mmap_duplication_bytes: spec.mmap_duplication_bytes,
        capture_scratch_bytes: spec.capture_scratch_bytes,
        serving_peak_bytes: serving_peak,
        startup_peak_bytes: startup_peak,
        binding_peak_bytes: binding_peak,
        headroom_bytes: headroom,
        mapped_bytes,
        physical_resident_bytes,
        gpu_visible_bytes,
    })
}

/// Computes exact available KV cache bytes remaining in one [`PoolBudget`] after fixed peaks.
///
/// Accepts `pool: &PoolBudget`. Returns `None` if fixed non-KV startup loading
/// (`W + aux + replicated + R + load_scratch + mmap_copy`) or fixed serving/capture memory
/// (`W + aux + replicated + R + A + G + C + recurrent + capture_scratch`) already exceeds
/// `usable_bytes`. Returns `Some(usable_bytes - fixed_with_capture)` when fixed memory fits
/// (including `Some(0)` when fixed memory equals `usable_bytes` exactly). Cannot fail.
fn available_kv_for_pool(pool: &PoolBudget) -> Option<u64> {
    let base_with_runtime = pool
        .weights_bytes
        .saturating_add(pool.aux_bytes)
        .saturating_add(pool.replicated_tensor_bytes)
        .saturating_add(pool.runtime_overhead_bytes);
    let load_peak = base_with_runtime
        .saturating_add(pool.load_scratch_bytes)
        .saturating_add(pool.mmap_duplication_bytes);
    if load_peak > pool.usable_bytes {
        return None;
    }
    let fixed_serving = pool.serving_peak_bytes.saturating_sub(pool.kv_cache_bytes);
    let fixed_with_capture = fixed_serving.saturating_add(pool.capture_scratch_bytes);
    pool.usable_bytes.checked_sub(fixed_with_capture)
}

/// Resolves startup tensor-repacking scratch bytes using a provable package-wide upper bound.
///
/// Accepts `geometry`, `quant`, `resident_weight_bytes`, optional `largest_tensor_bytes`,
/// `largest_tensor_is_lower_bound`, and optional `uninspected_max_shard_bytes`.
/// - When `uninspected_max_shard_bytes` is `Some(max_uninspected)`, returns
///   `max(largest_tensor_bytes.unwrap_or(0), max_uninspected)` because no single tensor in an
///   uninspected shard can exceed that shard's file size.
/// - When `uninspected_max_shard_bytes` is `None` and `largest_tensor_is_lower_bound` is `true`,
///   conservatively bounds by `max(largest_tensor_bytes.unwrap_or(0), resident_weight_bytes)`.
/// - When `uninspected_max_shard_bytes` is `None`, `largest_tensor_bytes` is `Some(exact)`, and
///   `!largest_tensor_is_lower_bound`, uses `exact` directly.
/// - When neither observed tensor size nor partial-bound metadata is present (for example,
///   analytical projected tiers from `config.json` or Safetensors), returns
///   [`analytical_load_scratch_bytes`].
///
/// Returns startup load-scratch bytes as `u64`. Cannot fail.
fn estimate_load_scratch_bytes(
    geometry: &ModelGeometry,
    quant: &QuantSpec,
    resident_weight_bytes: u64,
    largest_tensor_bytes: Option<u64>,
    largest_tensor_is_lower_bound: bool,
    uninspected_max_shard_bytes: Option<u64>,
) -> u64 {
    if let Some(max_uninspected) = uninspected_max_shard_bytes {
        return largest_tensor_bytes.unwrap_or(0).max(max_uninspected);
    }
    if largest_tensor_is_lower_bound {
        return largest_tensor_bytes.unwrap_or(0).max(resident_weight_bytes);
    }
    if let Some(exact) = largest_tensor_bytes {
        return exact;
    }
    analytical_load_scratch_bytes(geometry, quant, resident_weight_bytes)
}

/// Computes an architecture-aware analytical load-scratch estimate for uninspected projected tiers.
///
/// Accepts `geometry`, `quant`, and `resident_weight_bytes`. Returns
/// `max(embedding_tensor_bytes_est, ceil_div(resident_weight_bytes, num_layers.max(1)))`, where
/// `embedding_tensor_bytes_est` scales `embedding_params` (or `vocab_size * hidden_size`) by
/// effective bytes per parameter and caps at `resident_weight_bytes`. Cannot fail.
fn analytical_load_scratch_bytes(
    geometry: &ModelGeometry,
    quant: &QuantSpec,
    resident_weight_bytes: u64,
) -> u64 {
    let num_layers = (geometry.layers.len() as u64).max(1);
    let avg_layer_bytes = ceil_div(resident_weight_bytes, num_layers);

    let embed_params = geometry.embedding_params.or_else(|| {
        geometry
            .vocab_size
            .and_then(|v| v.checked_mul(geometry.hidden_size))
    });
    let embedding_tensor_bytes_est = match embed_params {
        Some(ep) if ep > 0 && geometry.total_params > 0 => {
            let num = u128::from(ep).saturating_mul(u128::from(resident_weight_bytes));
            let den = u128::from(geometry.total_params);
            let ceil_bytes = num.saturating_add(den - 1) / den;
            u64::try_from(ceil_bytes)
                .unwrap_or(resident_weight_bytes)
                .min(resident_weight_bytes)
        }
        Some(ep) if ep > 0 => {
            let bytes_per_param = quant.total_effective_bits_per_weight() / 8.0;
            let est = ((ep as f64) * bytes_per_param).ceil();
            if est.is_finite() && est >= 0.0 {
                (est as u64).min(resident_weight_bytes)
            } else {
                0
            }
        }
        _ => 0,
    };

    avg_layer_bytes.max(embedding_tensor_bytes_est)
}

/// Computes activation scratch unit `X = min(micro_batch_tokens, 512) * hidden_size * 2`.
///
/// Accepts `micro_batch_tokens` and `hidden_size`. Returns `X` in bytes or
/// [`CalcError::ArithmeticOverflow`].
fn compute_activation_unit(micro_batch_tokens: u64, hidden_size: u64) -> Result<u64, CalcError> {
    let batch = micro_batch_tokens.min(ACTIVATION_BATCH_CAP);
    batch
        .checked_mul(hidden_size)
        .and_then(|v| v.checked_mul(ACTIVATION_BYTES_PER_ELEM))
        .ok_or(CalcError::ArithmeticOverflow {
            context: "activation_scratch_unit",
        })
}

/// Sums KV bytes per token across all full-context (FullGqa + MLA) layers.
///
/// Accepts `layers` and `kv_quant`. Returns total full-attention KV bytes per token or
/// [`CalcError::ArithmeticOverflow`].
fn total_full_kv_bytes_per_token(
    layers: &[LayerGeometry],
    kv_quant: KvQuantFormat,
) -> Result<u64, CalcError> {
    let mut sum = 0_u64;
    for layer in layers {
        if matches!(
            layer.attention,
            AttentionKind::FullGqa { .. } | AttentionKind::Mla { .. }
        ) {
            let bpt = layer_kv_bytes_per_token(&layer.attention, kv_quant)?;
            sum = checked_add(sum, bpt, "kv_bytes_per_token_full")?;
        }
    }
    Ok(sum)
}

/// Sums per-sequence recurrent/SSM state bytes across a layer slice.
///
/// Accepts `layers: &[LayerGeometry]`. Returns total per-sequence recurrent state bytes or
/// [`CalcError::ArithmeticOverflow`].
fn total_recurrent_state_per_seq(layers: &[LayerGeometry]) -> Result<u64, CalcError> {
    let mut sum = 0_u64;
    for layer in layers {
        let bytes = layer_recurrent_state_bytes(&layer.attention)?;
        sum = checked_add(sum, bytes, "total_recurrent_state_per_seq")?;
    }
    Ok(sum)
}

/// Computes total recurrent/SSM state copies (`live + additional_reserved + speculative + checkpoints`).
///
/// Accepts `workload`, `allocator`, and `has_recurrent_layers`. Returns total state entry copies
/// or [`CalcError::ArithmeticOverflow`].
fn recurrent_state_copy_count(
    workload: &WorkloadSpec,
    allocator: AllocatorModel,
    has_recurrent_layers: bool,
) -> Result<u64, CalcError> {
    if !has_recurrent_layers {
        return Ok(0);
    }
    let live = u64::from(workload.concurrency);
    let additional_reserved = if matches!(allocator, AllocatorModel::VllmPaged) {
        1_u64
    } else {
        0_u64
    };
    let speculative = if workload.enable_speculative {
        checked_mul(
            live,
            u64::from(workload.speculative_extra_state_copies),
            "speculative_recurrent_copies",
        )?
    } else {
        0
    };
    let checkpoints = checked_mul(
        live,
        u64::from(workload.retained_checkpoints_per_seq),
        "checkpoint_recurrent_copies",
    )?;
    let sum = checked_add(live, additional_reserved, "recurrent_live_reserved")?;
    let sum = checked_add(sum, speculative, "recurrent_speculative")?;
    checked_add(sum, checkpoints, "recurrent_checkpoints")
}

/// Estimates resident embedding and output-head bytes for TP replication and RAM offload split.
///
/// Accepts `geometry` and `resident_weight_bytes`. Scales proportionally by `embedding_params /
/// total_params` when known (capped at 50% of weights), or falls back to `3%` of resident weights.
/// Cannot fail.
fn estimate_embedding_bytes(geometry: &ModelGeometry, resident_weight_bytes: u64) -> u64 {
    if let Some(ep) = geometry.embedding_params
        && geometry.total_params > 0
    {
        let est = ((u128::from(resident_weight_bytes) * u128::from(ep))
            / u128::from(geometry.total_params)) as u64;
        return est.min(resident_weight_bytes / 2);
    }
    percent_of_u64(resident_weight_bytes, 3, 100)
}

/// Computes the tight-fit headroom threshold `max(1.5 GiB, 8% of usable_bytes)`.
///
/// Accepts `usable_bytes: u64`. Returns the tight-fit margin in bytes. Cannot fail.
fn tight_margin_for(usable_bytes: u64) -> u64 {
    ONE_AND_HALF_GIB.max(percent_of_u64(usable_bytes, 8, 100))
}

/// Maps signed binding headroom and tight-fit margin to `Fits`, `TightFit`, or `DoesNotFit`.
///
/// Accepts `headroom_bytes: i64` and `tight_margin_bytes: u64`. Returns a monotonic [`Verdict`].
/// Cannot fail.
fn classify_non_offload_verdict(headroom_bytes: i64, tight_margin_bytes: u64) -> Verdict {
    if headroom_bytes < 0 {
        Verdict::DoesNotFit
    } else if (headroom_bytes as u64) >= tight_margin_bytes {
        Verdict::Fits
    } else {
        Verdict::TightFit
    }
}

/// Returns exact `(numerator, denominator)` storage bytes per KV element for `kv_quant`.
///
/// Accepts `kv_quant: KvQuantFormat`. Returns `(num, den)` with `den > 0`. Cannot fail.
fn kv_quant_rational(kv_quant: KvQuantFormat) -> (u64, u64) {
    match kv_quant {
        KvQuantFormat::F16 => (2, 1),
        KvQuantFormat::Fp8 => (1, 1),
        KvQuantFormat::Q8_0 => (34, 32),
        KvQuantFormat::Q4_0 => (18, 32),
        KvQuantFormat::MlxAffine4BitG64 => (36, 64),
    }
}

/// Computes `ceil(value * num / den)` using widened `u128` arithmetic and checked `u64` conversion.
///
/// Accepts `value`, `num`, `den` (`> 0`), and error `context`. Returns `Result<u64, CalcError>`.
fn rational_ceil_mul(
    value: u64,
    num: u64,
    den: u64,
    context: &'static str,
) -> Result<u64, CalcError> {
    let prod = u128::from(value) * u128::from(num);
    let ceil = prod.div_ceil(u128::from(den));
    u64::try_from(ceil).map_err(|_| CalcError::ArithmeticOverflow { context })
}

/// Computes integer ceiling division `ceil(a / b)` for positive `b`.
///
/// Accepts `a: u64` and `b: u64` (`b > 0`). Returns `a.div_ceil(b)`. Cannot fail when `b > 0`.
fn ceil_div(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

/// Computes `floor(value * num / den)` using widened `u128` arithmetic.
///
/// Accepts `value`, `num`, and `den` (`den > 0`). Returns `u64`. Cannot fail when `den > 0`.
fn percent_of_u64(value: u64, num: u64, den: u64) -> u64 {
    ((u128::from(value) * u128::from(num)) / u128::from(den)) as u64
}

/// Computes signed headroom `usable - peak` clamped safely into `i64`.
///
/// Accepts `usable: u64` and `peak: u64`. Returns `i64` (negative indicates overflow). Cannot fail.
fn signed_headroom(usable: u64, peak: u64) -> i64 {
    let diff = i128::from(usable) - i128::from(peak);
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Checked `u64` addition returning [`CalcError::ArithmeticOverflow`] on wrap.
///
/// Accepts `a`, `b`, and diagnostic `context`. Returns `Ok(a + b)` or `Err(CalcError::ArithmeticOverflow)`.
fn checked_add(a: u64, b: u64, context: &'static str) -> Result<u64, CalcError> {
    a.checked_add(b)
        .ok_or(CalcError::ArithmeticOverflow { context })
}

/// Checked `u64` multiplication returning [`CalcError::ArithmeticOverflow`] on wrap.
///
/// Accepts `a`, `b`, and diagnostic `context`. Returns `Ok(a * b)` or `Err(CalcError::ArithmeticOverflow)`.
fn checked_mul(a: u64, b: u64, context: &'static str) -> Result<u64, CalcError> {
    a.checked_mul(b)
        .ok_or(CalcError::ArithmeticOverflow { context })
}
