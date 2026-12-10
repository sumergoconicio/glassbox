//! Module: glassbox-calc two-number speed forecaster and report builder.
//! File: forecaster.rs.
//! Responsibility: Compute Theoretical roofline ceilings, Path A receipt-backed and Path B regime-derated Estimated forecasts, task durations, and ProjectionReport assembly.

use crate::allocator::{PlacementInput, evaluate_placement, layer_per_rank_kv_bytes_per_token};
use crate::error::CalcError;
use crate::types::{
    AllocatorModel, ArchitectureKind, AttentionKind, CacheState, CalibrationReceipt,
    CalibrationReceiptRegistry, DecodeScope, EvidenceSource, FfnKind, GeometryCompleteness,
    HardwareProfile, KernelRegime, KvQuantFormat, MemoryTopology, ModelGeometry, PlacementPlan,
    ProjectionReport, ProjectionRow, QuantCatalog, QuantSpec, RowOrigin, SetupSummary,
    SpeedForecast, SpeedRange, TaskDurationEstimate, TaskProfile, Verdict, WorkloadSpec,
};
use crate::variants::{build_candidate_variants, select_recommended_row};
use std::collections::BTreeMap;

/// Reference prompt length for [`TaskProfile::StandardChat`] (`8,192` tokens).
const STANDARD_CHAT_INPUT_TOKENS: u64 = 8_192;
/// Reference output length for [`TaskProfile::StandardChat`] (`4,096` tokens).
const STANDARD_CHAT_OUTPUT_TOKENS: u64 = 4_096;
/// Reference prompt length for [`TaskProfile::Reasoning`] (`20,480` tokens).
const REASONING_INPUT_TOKENS: u64 = 20_480;
/// Reference hidden/chain-of-thought token count for [`TaskProfile::Reasoning`] (`20,480` tokens).
const REASONING_THINKING_TOKENS: u64 = 20_480;
/// Reference visible answer token count for [`TaskProfile::Reasoning`] (`5,120` tokens).
const REASONING_VISIBLE_TOKENS: u64 = 5_120;
/// Reference total output length for [`TaskProfile::Reasoning`] (`25,600` tokens).
const REASONING_OUTPUT_TOKENS: u64 = REASONING_THINKING_TOKENS + REASONING_VISIBLE_TOKENS;
/// Midpoint quadrature segments used to integrate decode step times across growing context.
const TASK_INTEGRATION_SEGMENTS: usize = 16;
/// Default physical micro-batch token count assumed when a receipt omits physical microbatch flags (`llama.cpp` `-ub 512`).
const DEFAULT_PHYSICAL_UBATCH_TOKENS: u64 = 512;
/// Default `llama.cpp` logical batch token count assumed when a `llama.cpp` receipt omits `-b`/`--batch-size` (`2048`).
const LLAMACPP_DEFAULT_LOGICAL_BATCH_TOKENS: u64 = 2048;

/// Peak-to-sustained GPU bandwidth derating band applied only when `sustained_bw_gb_s` is absent.
const PEAK_TO_SUSTAINED_LOW: f64 = 0.65;
const PEAK_TO_SUSTAINED_HIGH: f64 = 0.85;
/// Sustained GPU/unified memory kernel efficiency band.
const SUSTAINED_KERNEL_EFF_LOW: f64 = 0.70;
const SUSTAINED_KERNEL_EFF_HIGH: f64 = 0.95;
/// Low-bit compute-bound dequantization efficiency band (`Q1_0`, `Q2_0`, `PQ2_0`).
const LOW_BIT_COMPUTE_EFF_LOW: f64 = 0.20;
const LOW_BIT_COMPUTE_EFF_HIGH: f64 = 0.50;
/// Host CPU RAM offload bandwidth efficiency band.
const CPU_RAM_EFF_LOW: f64 = 0.45;
const CPU_RAM_EFF_HIGH: f64 = 0.75;
/// PCIe host-to-device transfer efficiency band.
const PCIE_EFF_LOW: f64 = 0.55;
const PCIE_EFF_HIGH: f64 = 0.80;
/// Multi-rank collective interconnect efficiency band.
const INTERCONNECT_EFF_LOW: f64 = 0.65;
const INTERCONNECT_EFF_HIGH: f64 = 0.85;
/// Prefill compute/sustained efficiency band.
const PREFILL_EFF_LOW: f64 = 0.55;
const PREFILL_EFF_HIGH: f64 = 0.80;
/// Maximum estimated decode throughput when streaming weights from NVMe (`<= 3.0 tok/s`).
const NVME_STREAMING_MAX_TOK_S: f64 = 3.0;
/// Conservative vision encoder latency in seconds when required auxiliary vision bytes are loaded.
const VISION_ENCODE_OVERHEAD_S: f64 = 0.05;

/// Structured input bundle for [`forecast_speed`].
#[derive(Debug, Clone)]
pub struct ForecastInput<'a> {
    /// Normalized per-layer model geometry.
    pub geometry: &'a ModelGeometry,
    /// Single-counted quantization specification.
    pub quant: &'a QuantSpec,
    /// Requested workload specification.
    pub workload: &'a WorkloadSpec,
    /// Target host hardware profile.
    pub host: &'a HardwareProfile,
    /// Evaluated per-pool memory placement plan.
    pub placement: &'a PlacementPlan,
    /// Single-run calibration receipt registry (embedded or user-supplied).
    pub receipts: &'a CalibrationReceiptRegistry,
    /// Resident model weight bytes placed into memory.
    pub resident_weight_bytes: u64,
}

/// Top-level request bundle for [`build_projection_report`].
#[derive(Debug, Clone)]
pub struct ReportRequest<'a> {
    /// Normalized per-layer model geometry.
    pub geometry: &'a ModelGeometry,
    /// Target host hardware profile.
    pub host: &'a HardwareProfile,
    /// Requested context, concurrency, KV format, and task parameters.
    pub workload: &'a WorkloadSpec,
    /// Primary static engine allocator evaluated for default rows.
    pub primary_allocator: AllocatorModel,
    /// Whether to append companion engine-comparison rows (for example, `vLLM` alongside `llama.cpp`).
    pub compare_engines: bool,
    /// Single-counted quantization catalog.
    pub catalog: &'a QuantCatalog,
    /// Single-run calibration receipt registry.
    pub receipts: &'a CalibrationReceiptRegistry,
    /// True when the inspected target is already present on local disk.
    pub is_local_source: bool,
}

/// Resolved hardware bandwidth and compute capabilities for roofline evaluation.
struct HostThroughputSpec {
    ranks: usize,
    gpu_peak_bw_gb_s: Option<f64>,
    gpu_sustained_bw_gb_s: Option<f64>,
    ram_bw_gb_s: Option<f64>,
    pcie_bw_gb_s: Option<f64>,
    nvme_bw_gb_s: Option<f64>,
    interconnect_bw_gb_s: Option<f64>,
    interconnect_latency_us: f64,
    compute_tflops_per_rank: Option<f64>,
    low_bit_tflops_per_rank: Option<f64>,
}

/// Per-step roofline time components in seconds at one context length.
#[derive(Debug, Clone, Copy)]
struct StepTimeComponents {
    gpu_bw_peak_s: f64,
    gpu_bw_sustained_s: Option<f64>,
    gpu_comp_peak_s: f64,
    low_bit_comp_peak_s: Option<f64>,
    cpu_ram_s: f64,
    pcie_s: f64,
    nvme_s: f64,
    comm_s: f64,
}

/// Computes the expected number of unique routed experts activated across `concurrency` tokens.
///
/// Accepts `num_experts` (`E`), `top_k` (`K`), and `concurrency` (`Q`). Evaluates the exact
/// coupon-collector expectation `U(Q) = E * (1 - (1 - K / E)^Q)`. Returns `0.0` if any parameter
/// is zero, or `E` when `K >= E`. Cannot fail.
pub fn moe_expected_unique_experts(num_experts: u32, top_k: u32, concurrency: u32) -> f64 {
    if num_experts == 0 || top_k == 0 || concurrency == 0 {
        return 0.0;
    }
    if top_k >= num_experts {
        return f64::from(num_experts);
    }
    let e = f64::from(num_experts);
    let k = f64::from(top_k);
    let q = i32::try_from(concurrency).unwrap_or(i32::MAX);
    e * (1.0 - (1.0 - k / e).powi(q))
}

/// Computes active weight bytes read per batched decode step for dense or MoE architectures.
///
/// Accepts `geometry`, `resident_weight_bytes`, and `concurrency` (`Q`). For dense models returns
/// `resident_weight_bytes as f64`. For MoE models separates always-active weights from routed
/// expert weights and scales routed reads by [`moe_expected_unique_experts`], never exceeding
/// `resident_weight_bytes`. Cannot fail.
pub fn active_decode_weight_bytes(
    geometry: &ModelGeometry,
    resident_weight_bytes: u64,
    concurrency: u32,
) -> f64 {
    let total_w = resident_weight_bytes as f64;
    if !geometry.is_moe() || resident_weight_bytes == 0 {
        return total_w;
    }

    let total_params = geometry.total_params.max(1) as f64;
    let bytes_per_param = total_w / total_params;

    let mut total_routed_params = 0_u64;
    let mut active_routed_params_q = 0.0_f64;
    let mut all_moe_have_expert_params = true;
    let mut fallback_e_k: Option<(u32, u32)> = None;

    for layer in &geometry.layers {
        if let FfnKind::MoE {
            num_experts,
            top_k,
            params_per_routed_expert,
            ..
        } = layer.ffn
        {
            if fallback_e_k.is_none() {
                fallback_e_k = Some((num_experts, top_k));
            }
            if let Some(p_expert) = params_per_routed_expert {
                total_routed_params = total_routed_params
                    .saturating_add(p_expert.saturating_mul(u64::from(num_experts)));
                let unique = moe_expected_unique_experts(num_experts, top_k, concurrency);
                active_routed_params_q += unique * (p_expert as f64);
            } else {
                all_moe_have_expert_params = false;
            }
        }
    }

    if all_moe_have_expert_params && total_routed_params > 0 {
        let always_params = geometry.total_params.saturating_sub(total_routed_params) as f64;
        let step_bytes = (always_params + active_routed_params_q) * bytes_per_param;
        return step_bytes.clamp(0.0, total_w);
    }

    if let (Some(active_1), Some((e, k))) = (geometry.active_params, fallback_e_k)
        && e > 0
        && k > 0
    {
        let w_act_1 = (total_w * (active_1 as f64 / total_params)).clamp(0.0, total_w);
        let k_over_e = (f64::from(k) / f64::from(e)).clamp(0.0, 1.0);
        if (1.0 - k_over_e) > 1e-9 {
            let w_routed_pool = ((total_w - w_act_1) / (1.0 - k_over_e)).clamp(0.0, total_w);
            let w_always = (total_w - w_routed_pool).max(0.0);
            let unique_frac = moe_expected_unique_experts(e, k, concurrency) / f64::from(e);
            return (w_always + w_routed_pool * unique_frac).clamp(0.0, total_w);
        }
        return w_act_1;
    }

    total_w
}

/// Computes the two-number (`Theoretical` + `Estimated`) throughput, latency, and task-duration forecast.
///
/// Accepts `input: &ForecastInput<'_>`. Evaluates multi-bus hardware rooflines (GPU/unified, CPU
/// RAM, PCIe, NVMe, and TP ring AllReduce) for `Theoretical` ceilings; resolves `Estimated` via
/// **Path A** (exact receipt match or single-axis log-linear bracket interpolation, capped at
/// `Theoretical`) or **Path B** (bottleneck-specific regime bands without double-derating
/// `sustained_bw_gb_s`); and computes non-speculative `ttft_ms`, reasoning `ttvt_ms`, and
/// context-integrated reference task duration in minutes. Returns [`SpeedForecast`]. Cannot fail.
pub fn forecast_speed(input: &ForecastInput<'_>) -> SpeedForecast {
    let hw = extract_host_throughput(input.host, input.quant);
    let alpha_gpu = input.placement.alpha_gpu.clamp(0.0, 1.0);
    let beta_cpu = 1.0 - alpha_gpu;
    let effective_ctx = input
        .workload
        .target_ctx
        .min(input.geometry.max_position_embeddings);
    let context_shortfall = check_reference_task_context_limit(
        input.workload.task_profile,
        effective_ctx,
        input.placement.guaranteed_ctx_at_concurrency,
    );

    if alpha_gpu > 0.0 && hw.gpu_peak_bw_gb_s.is_none() {
        return unknown_bandwidth_forecast(
            "GPU or unified memory bandwidth is unknown; supply --host or a profile with bandwidth data.",
            input.placement.verdict,
            context_shortfall,
        );
    }
    if hw.ranks > 1
        && alpha_gpu > 0.0
        && input.placement.gpu_pools.len() > 1
        && hw.interconnect_bw_gb_s.is_none()
    {
        return unknown_bandwidth_forecast(
            "Multi-GPU interconnect bandwidth is unknown; speed forecast omitted.",
            input.placement.verdict,
            context_shortfall,
        );
    }
    if beta_cpu > 0.0 && hw.ram_bw_gb_s.is_none() {
        return unknown_bandwidth_forecast(
            "Host RAM memory bandwidth is unknown for CPU-offloaded layers; supply --host or a profile with host_ram_bw_gb_s.",
            input.placement.verdict,
            context_shortfall,
        );
    }

    let q = f64::from(input.workload.concurrency.max(1));

    let step_at_target = compute_step_components(input, &hw, effective_ctx);
    let t_step_peak = theoretical_step_time_s(&step_at_target);
    if !t_step_peak.is_finite() || t_step_peak <= 0.0 {
        return unknown_bandwidth_forecast(
            "Computed step time was non-positive or non-finite.",
            input.placement.verdict,
            context_shortfall,
        );
    }

    let theo_per_seq = 1.0 / t_step_peak;
    let theo_agg = q / t_step_peak;
    let theo_prefill = compute_theoretical_prefill_tok_s(input, &hw, effective_ctx);

    // Always compute non-speculative Path B decode throughput so speculative TTFT never derives
    // first-token latency from steady-state speculative decode rates (`ADR-003`).
    let (path_b_per_seq, path_b_regimes) =
        compute_path_b_decode_range(input, &hw, &step_at_target, theo_per_seq);
    let base_non_spec_tg_mid =
        geometric_midpoint(path_b_per_seq.low_tok_s, path_b_per_seq.high_tok_s);

    let (
        est_per_seq,
        est_prefill,
        evidence_source,
        receipt_ids,
        regime_bounds_used,
        matched_receipt_ttft,
    ) = match try_path_a_receipts(input, effective_ctx, theo_per_seq, theo_prefill) {
        Some(path_a) => (
            path_a.est_per_seq,
            path_a.est_prefill,
            path_a.evidence_source,
            path_a.receipt_ids,
            Vec::new(),
            path_a.exact_ttft,
        ),
        None => {
            let prefill = compute_path_b_prefill_range(theo_prefill, beta_cpu);
            (
                path_b_per_seq,
                prefill,
                EvidenceSource::RegimeEstimated,
                Vec::new(),
                path_b_regimes,
                None,
            )
        }
    };

    let est_agg = SpeedRange {
        low_tok_s: (est_per_seq.low_tok_s * q).min(theo_agg),
        high_tok_s: (est_per_seq.high_tok_s * q).min(theo_agg),
    };

    // Derive decode scale factors relative to theoretical so context quadrature matches Path A/B.
    let eff_low_ratio = (est_per_seq.low_tok_s / theo_per_seq).clamp(1e-6, 1.0);
    let eff_high_ratio = (est_per_seq.high_tok_s / theo_per_seq).clamp(eff_low_ratio, 1.0);

    let is_reasoning = input.workload.task_profile == TaskProfile::Reasoning;

    let (ref_input, ref_output, ref_thinking, ref_visible) = if is_reasoning {
        (
            REASONING_INPUT_TOKENS,
            REASONING_OUTPUT_TOKENS,
            Some(REASONING_THINKING_TOKENS),
            Some(REASONING_VISIBLE_TOKENS),
        )
    } else {
        (
            STANDARD_CHAT_INPUT_TOKENS,
            STANDARD_CHAT_OUTPUT_TOKENS,
            None,
            None,
        )
    };

    let vision_s = if input.geometry.vision_or_aux_bytes > 0 {
        VISION_ENCODE_OVERHEAD_S
    } else {
        0.0
    };
    let pp_mid = geometric_midpoint(est_prefill.low_tok_s, est_prefill.high_tok_s);
    let tg_mid = geometric_midpoint(est_per_seq.low_tok_s, est_per_seq.high_tok_s);
    let first_decode_tg_mid = if input.workload.enable_speculative {
        base_non_spec_tg_mid
    } else {
        tg_mid
    };

    // Non-speculative TTFT = vision + prefill(L_uncached) + first decode token.
    // Never derive first-token latency from steady-state speculative decode throughput (`ADR-003`).
    // Reuse a measured receipt TTFT only when the receipt's prompt length equals `prompt_for_ttft`.
    let prompt_for_ttft = ref_input.min(effective_ctx);
    let ttft_ms = if let Some((receipt_prompt_tokens, exact_ttft)) = matched_receipt_ttft
        && receipt_prompt_tokens == prompt_for_ttft
    {
        Some(exact_ttft)
    } else if pp_mid > 0.0 && first_decode_tg_mid > 0.0 {
        let t_prefill = (prompt_for_ttft as f64) / pp_mid;
        let t_first_decode = 1.0 / first_decode_tg_mid;
        Some((vision_s + t_prefill + t_first_decode) * 1000.0)
    } else {
        None
    };

    let ttvt_ms = if is_reasoning {
        if let (Some(ttft), Some(think_toks)) = (ttft_ms, ref_thinking) {
            let mid_ratio = geometric_midpoint(eff_low_ratio, eff_high_ratio);
            let think_s = integrate_decode_seconds(
                input,
                &hw,
                prompt_for_ttft,
                think_toks,
                mid_ratio,
                input.placement.nvme_inference_fetch_bytes_per_step > 0,
            );
            Some(ttft + think_s * 1000.0)
        } else {
            None
        }
    } else {
        None
    };

    // Omit reference task duration when model does not fit or reference tokens exceed configured
    // or supported context, recording a plain jargon-free reason on fitting rows.
    let (task_duration, task_duration_unavailable_reason) = if input.placement.verdict
        == Verdict::DoesNotFit
    {
        (None, None)
    } else if let Some(reason) = context_shortfall {
        (None, Some(reason))
    } else {
        let prefill_fast_s = (ref_input as f64) / est_prefill.high_tok_s.max(1e-9);
        let prefill_slow_s = (ref_input as f64) / est_prefill.low_tok_s.max(1e-9);
        let nvme_active = input.placement.nvme_inference_fetch_bytes_per_step > 0;
        let decode_fast_s = integrate_decode_seconds(
            input,
            &hw,
            ref_input,
            ref_output,
            eff_high_ratio,
            nvme_active,
        );
        let decode_slow_s = integrate_decode_seconds(
            input,
            &hw,
            ref_input,
            ref_output,
            eff_low_ratio,
            nvme_active,
        );
        let minutes_low = (vision_s + prefill_fast_s + decode_fast_s) / 60.0;
        let minutes_high = ((vision_s + prefill_slow_s + decode_slow_s) / 60.0).max(minutes_low);
        (
            Some(TaskDurationEstimate {
                minutes_low,
                minutes_high,
                input_tokens: ref_input,
                output_tokens: ref_output,
                thinking_tokens: ref_thinking,
                visible_tokens: ref_visible,
                includes_thinking: is_reasoning,
            }),
            None,
        )
    };

    SpeedForecast {
        theoretical_per_seq_tok_s: Some(theo_per_seq),
        theoretical_aggregate_tok_s: Some(theo_agg),
        theoretical_prefill_tok_s: Some(theo_prefill),
        estimated_per_seq_tok_s: Some(est_per_seq),
        estimated_aggregate_tok_s: Some(est_agg),
        estimated_prefill_tok_s: Some(est_prefill),
        ttft_ms,
        ttvt_ms,
        task_duration,
        task_duration_unavailable_reason,
        evidence_source,
        receipt_ids,
        regime_bounds_used,
        unknown_reason: None,
    }
}

/// Orchestrates variant construction, placement evaluation, forecasting, and recommendation into a [`ProjectionReport`].
///
/// Accepts `req: &ReportRequest<'_>`. Validates workload and geometry completeness, caps context
/// to `model.max_position_embeddings`, evaluates every candidate variant under `primary_allocator`
/// (plus companion engine rows when `compare_engines == true`), selects the recommended primary
/// row, and collects factual warnings. Returns a schema-v1 [`ProjectionReport`] or [`CalcError`]
/// on invalid workload, insufficient geometry, or arithmetic overflow.
pub fn build_projection_report(req: &ReportRequest<'_>) -> Result<ProjectionReport, CalcError> {
    req.workload.validate()?;
    if req.geometry.fit_completeness == GeometryCompleteness::Insufficient
        || req.geometry.layers.is_empty()
    {
        return Err(CalcError::InsufficientGeometry {
            detail: "model geometry is insufficient for safe placement evaluation".to_string(),
        });
    }

    let effective_ctx = req
        .workload
        .target_ctx
        .min(req.geometry.max_position_embeddings);
    let ctx_capped_to_model_max = req.workload.target_ctx > req.geometry.max_position_embeddings;

    let mut primary_workload = req.workload.clone();
    primary_workload.target_ctx = effective_ctx;

    let candidates =
        build_candidate_variants(req.geometry, req.catalog, req.host, req.is_local_source);

    let companion_allocator = if req.compare_engines {
        Some(if req.primary_allocator == AllocatorModel::VllmPaged {
            AllocatorModel::LlamaCppUnified
        } else {
            AllocatorModel::VllmPaged
        })
    } else {
        None
    };

    let mut primary_rows = Vec::with_capacity(candidates.len());
    let mut all_rows = Vec::with_capacity(if companion_allocator.is_some() {
        candidates.len() * 2
    } else {
        candidates.len()
    });

    for variant in &candidates {
        let primary_row = evaluate_variant_row(
            req,
            variant,
            &primary_workload,
            req.primary_allocator,
            false,
        )?;
        primary_rows.push(primary_row.clone());
        all_rows.push(primary_row);

        if let Some(comp_alloc) = companion_allocator {
            let mut comp_workload = primary_workload.clone();
            comp_workload.kv_quant = comp_alloc.default_kv_quant(req.host);
            let comp_row = evaluate_variant_row(req, variant, &comp_workload, comp_alloc, true)?;
            all_rows.push(comp_row);
        }
    }

    let recommended_row_id =
        select_recommended_row(&primary_rows, req.host.free_disk_bytes, req.catalog);

    let mut warnings = Vec::new();
    if ctx_capped_to_model_max {
        warnings.push(format!(
            "Requested context ({}) exceeded model maximum ({}); capped to {}.",
            req.workload.target_ctx, req.geometry.max_position_embeddings, effective_ctx
        ));
    }
    for assumption in &req.geometry.assumptions {
        warnings.push(assumption.clone());
    }
    if req.geometry.speed_completeness != GeometryCompleteness::Exact {
        warnings.push(
            "Some speed-relevant parameters were approximated from architecture metadata."
                .to_string(),
        );
    }

    let setup = SetupSummary {
        primary_allocator: req.primary_allocator,
        compare_engines: req.compare_engines,
        workload: primary_workload,
        effective_ctx,
        ctx_capped_to_model_max,
    };

    Ok(ProjectionReport::new(
        req.geometry.clone(),
        req.host.clone(),
        setup,
        all_rows,
        recommended_row_id,
        warnings,
    ))
}

/// Evaluates one [`CandidateVariant`] under a given allocator and workload to produce a [`ProjectionRow`].
///
/// Accepts `req`, `variant`, `workload`, `allocator`, and `is_companion`. Runs placement and speed
/// forecasting, computes disk-fit warnings, and formats companion row IDs/labels cleanly. Returns
/// [`ProjectionRow`] or [`CalcError`].
fn evaluate_variant_row(
    req: &ReportRequest<'_>,
    variant: &crate::variants::CandidateVariant,
    workload: &WorkloadSpec,
    allocator: AllocatorModel,
    is_companion: bool,
) -> Result<ProjectionRow, CalcError> {
    let placement = evaluate_placement(&PlacementInput {
        geometry: req.geometry,
        quant: &variant.quant,
        workload,
        host: req.host,
        allocator,
        resident_weight_bytes: variant.resident_weight_bytes,
        aux_bytes: variant.aux_bytes,
        disk_footprint_bytes: variant.download_bytes,
        largest_tensor_bytes: variant.largest_tensor_bytes,
        largest_tensor_is_lower_bound: variant.largest_tensor_is_lower_bound,
        uninspected_max_shard_bytes: variant.uninspected_max_shard_bytes,
    })?;

    let speed = forecast_speed(&ForecastInput {
        geometry: req.geometry,
        quant: &variant.quant,
        workload,
        host: req.host,
        placement: &placement,
        receipts: req.receipts,
        resident_weight_bytes: variant.resident_weight_bytes,
    });

    let disk_fits = if variant.is_local_present {
        Some(true)
    } else {
        req.host
            .free_disk_bytes
            .map(|free| variant.download_bytes <= free)
    };

    let mut row_warnings = Vec::new();
    if disk_fits == Some(false)
        && let Some(free) = req.host.free_disk_bytes
    {
        row_warnings.push(format!(
            "Download size ({:.1} GB) exceeds available free disk space ({:.1} GB).",
            (variant.download_bytes as f64) / 1e9,
            (free as f64) / 1e9
        ));
    }

    let row_id = if is_companion {
        format!("{}:{}", variant.row_id, allocator.engine_id())
    } else {
        variant.row_id.clone()
    };
    let display_label = if is_companion {
        format!("{} [{}]", variant.display_label, allocator.engine_id())
    } else {
        variant.display_label.clone()
    };
    let artifact_id = if variant.origin == RowOrigin::Observed {
        Some(variant.row_id.clone())
    } else {
        None
    };

    Ok(ProjectionRow {
        row_id,
        display_label,
        origin: variant.origin,
        quant_id: variant.quant.quant_id.clone(),
        artifact_id,
        download_bytes: variant.download_bytes,
        disk_fits,
        placement,
        speed,
        trade_off_note: variant.quant.trade_off_note.clone(),
        warnings: row_warnings,
    })
}

/// Canonical parsed workload flags extracted from a compatible [`CalibrationReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalEffectiveFlags {
    kv_quant: KvQuantFormat,
    mmap_duplication_case: bool,
    kv_unified_pool: Option<bool>,
    tp_size: usize,
    physical_ubatch_tokens: u64,
    logical_batch_tokens: Option<u64>,
    vllm_max_num_batched_tokens: Option<u64>,
    enable_speculative: bool,
}

/// Canonical comparable benchmark cohort key covering every non-prompt receipt axis.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ReceiptCohortKey {
    host_profile_id_lower: String,
    engine_lower: String,
    engine_version: String,
    model_family_lower: String,
    architecture_kind: ArchitectureKind,
    quant_lower: String,
    concurrency: u32,
    cache_state: CacheState,
    gen_tokens: u64,
    decode_scope: DecodeScope,
    ttft_definition: String,
    ttvt_definition: Option<String>,
    canonical_flags: CanonicalEffectiveFlags,
}

impl ReceiptCohortKey {
    /// Builds a deterministic [`ReceiptCohortKey`] from one validated receipt and its parsed flags.
    ///
    /// Accepts `receipt: &CalibrationReceipt` and `canonical_flags: CanonicalEffectiveFlags`.
    /// Normalizes case-insensitive identifiers while preserving exact trimmed `engine_version`,
    /// `gen_tokens`, metric definitions, and canonical flags so receipts from distinct benchmark
    /// cohorts can never be mixed during matching or interpolation. Cannot fail.
    fn from_receipt(
        receipt: &CalibrationReceipt,
        canonical_flags: CanonicalEffectiveFlags,
    ) -> Self {
        Self {
            host_profile_id_lower: receipt.host_profile_id.trim().to_ascii_lowercase(),
            engine_lower: receipt.engine.trim().to_ascii_lowercase(),
            engine_version: receipt.engine_version.trim().to_string(),
            model_family_lower: receipt.model_family.trim().to_ascii_lowercase(),
            architecture_kind: receipt.architecture_kind,
            quant_lower: receipt.quant.trim().to_ascii_lowercase(),
            concurrency: receipt.concurrency,
            cache_state: receipt.cache_state,
            gen_tokens: receipt.gen_tokens,
            decode_scope: receipt.metric_definitions.decode_scope,
            ttft_definition: receipt
                .metric_definitions
                .ttft_definition
                .trim()
                .to_ascii_lowercase(),
            ttvt_definition: receipt
                .metric_definitions
                .ttvt_definition
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase()),
            canonical_flags,
        }
    }
}

/// Receipt-backed Path A forecast result returned by [`try_path_a_receipts`].
struct PathAResult {
    est_per_seq: SpeedRange,
    est_prefill: SpeedRange,
    evidence_source: EvidenceSource,
    receipt_ids: Vec<String>,
    /// Optional exact `(receipt_prompt_tokens, ttft_ms)` captured from an exact-match receipt.
    exact_ttft: Option<(u64, f64)>,
}

/// Attempts Path A single-run receipt matching or strict single-axis log-linear bracket interpolation.
///
/// Accepts `input`, `effective_ctx`, `theo_per_seq`, and `theo_prefill`. Filters receipts strictly
/// matching `(host_profile_id, engine, model_family, architecture_kind, quant, effective_flags,
/// concurrency, Cold)`, groups eligible receipts by canonical [`ReceiptCohortKey`] (holding
/// `engine_version`, `gen_tokens`, metric definitions, and parsed canonical flags fixed within each
/// cohort), normalizes `Aggregate` decode rates to per-sequence, and returns `Some(PathAResult)`
/// only on an exact single-cohort match or a strict single-cohort interior bracket
/// `[r0.prompt_tokens < effective_ctx < r1.prompt_tokens]` (never extrapolating or mixing cohorts).
/// Caps all returned rates at `Theoretical`. Cannot fail.
fn try_path_a_receipts(
    input: &ForecastInput<'_>,
    effective_ctx: u64,
    theo_per_seq: f64,
    theo_prefill: f64,
) -> Option<PathAResult> {
    let target_engine = input.placement.allocator.engine_id();
    let target_arch = input.geometry.architecture_kind();

    let mut cohorts: BTreeMap<ReceiptCohortKey, Vec<&CalibrationReceipt>> = BTreeMap::new();
    for r in &input.receipts.receipts {
        if !(r
            .host_profile_id
            .eq_ignore_ascii_case(&input.host.profile_id)
            && r.engine.eq_ignore_ascii_case(target_engine)
            && r.model_family
                .eq_ignore_ascii_case(&input.geometry.architecture_family)
            && r.architecture_kind == target_arch
            && r.quant.eq_ignore_ascii_case(&input.quant.quant_id)
            && r.concurrency == input.workload.concurrency
            && r.cache_state == CacheState::Cold)
        {
            continue;
        }
        let Some(canonical_flags) =
            parse_and_validate_receipt_effective_flags(&r.effective_flags, input)
        else {
            continue;
        };
        let key = ReceiptCohortKey::from_receipt(r, canonical_flags);
        cohorts.entry(key).or_default().push(r);
    }

    if cohorts.is_empty() {
        return None;
    }

    for receipts in cohorts.values_mut() {
        receipts.sort_by(|a, b| {
            a.prompt_tokens
                .cmp(&b.prompt_tokens)
                .then_with(|| a.receipt_id.cmp(&b.receipt_id))
        });
    }

    // 1. Exact prompt-length match within ONE deterministic cohort (prefer largest receipt count,
    //    then lexicographical `ReceiptCohortKey`; never mix distinct cohorts into one range).
    let mut best_exact: Option<(&ReceiptCohortKey, Vec<&CalibrationReceipt>)> = None;
    for (key, receipts) in &cohorts {
        let exact: Vec<&CalibrationReceipt> = receipts
            .iter()
            .copied()
            .filter(|r| r.prompt_tokens == effective_ctx)
            .collect();
        if exact.is_empty() {
            continue;
        }
        let is_better = match &best_exact {
            None => true,
            Some((best_key, best_vec)) => {
                exact.len() > best_vec.len() || (exact.len() == best_vec.len() && key < *best_key)
            }
        };
        if is_better {
            best_exact = Some((key, exact));
        }
    }

    if let Some((_, exact)) = best_exact {
        let mut tg_min = f64::INFINITY;
        let mut tg_max = 0.0_f64;
        let mut pp_min = f64::INFINITY;
        let mut pp_max = 0.0_f64;
        let mut ids = Vec::with_capacity(exact.len());
        let mut exact_ttft = None;

        for r in &exact {
            let tg = normalized_per_seq_decode(r);
            tg_min = tg_min.min(tg);
            tg_max = tg_max.max(tg);
            pp_min = pp_min.min(r.pp_tok_s);
            pp_max = pp_max.max(r.pp_tok_s);
            ids.push(r.receipt_id.clone());
            if exact_ttft.is_none()
                && let Some(ttft_ms) = r.ttft_ms
            {
                exact_ttft = Some((r.prompt_tokens, ttft_ms));
            }
        }

        let (tg_low, tg_high) = if exact.len() == 1 {
            (
                (tg_min * 0.97).min(theo_per_seq),
                (tg_max * 1.03).min(theo_per_seq),
            )
        } else {
            (tg_min.min(theo_per_seq), tg_max.min(theo_per_seq))
        };
        let (pp_low, pp_high) = if exact.len() == 1 {
            (
                (pp_min * 0.97).min(theo_prefill),
                (pp_max * 1.03).min(theo_prefill),
            )
        } else {
            (pp_min.min(theo_prefill), pp_max.min(theo_prefill))
        };

        return Some(PathAResult {
            est_per_seq: SpeedRange {
                low_tok_s: tg_low.min(tg_high),
                high_tok_s: tg_high,
            },
            est_prefill: SpeedRange {
                low_tok_s: pp_low.min(pp_high),
                high_tok_s: pp_high,
            },
            evidence_source: EvidenceSource::MeasuredMatch,
            receipt_ids: ids,
            exact_ttft,
        });
    }

    // 2. Strict interior single-axis log-linear bracket `[r0.prompt_tokens < effective_ctx < r1.prompt_tokens]`
    //    searched strictly within each individual cohort (pick narrowest span, then lexicographical cohort key).
    let mut best_bracket: Option<(
        u64,
        &ReceiptCohortKey,
        &CalibrationReceipt,
        &CalibrationReceipt,
    )> = None;
    for (key, receipts) in &cohorts {
        let Some(lower) = receipts
            .iter()
            .copied()
            .rfind(|r| r.prompt_tokens < effective_ctx)
        else {
            continue;
        };
        let Some(upper) = receipts
            .iter()
            .copied()
            .find(|r| r.prompt_tokens > effective_ctx)
        else {
            continue;
        };
        let span = upper.prompt_tokens - lower.prompt_tokens;
        let is_better = match best_bracket {
            None => true,
            Some((best_span, best_key, _, _)) => {
                span < best_span || (span == best_span && key < best_key)
            }
        };
        if is_better {
            best_bracket = Some((span, key, lower, upper));
        }
    }

    let (_, _, lower, upper) = best_bracket?;

    let span = (upper.prompt_tokens - lower.prompt_tokens) as f64;
    let frac = ((effective_ctx - lower.prompt_tokens) as f64) / span;

    let tg0 = normalized_per_seq_decode(lower);
    let tg1 = normalized_per_seq_decode(upper);
    let interp_tg = ((1.0 - frac) * tg0.ln() + frac * tg1.ln()).exp();
    let interp_pp = ((1.0 - frac) * lower.pp_tok_s.ln() + frac * upper.pp_tok_s.ln()).exp();

    let tg_high = (interp_tg * 1.05).min(theo_per_seq);
    let tg_low = (interp_tg * 0.95).min(tg_high);
    let pp_high = (interp_pp * 1.05).min(theo_prefill);
    let pp_low = (interp_pp * 0.95).min(pp_high);

    Some(PathAResult {
        est_per_seq: SpeedRange {
            low_tok_s: tg_low,
            high_tok_s: tg_high,
        },
        est_prefill: SpeedRange {
            low_tok_s: pp_low,
            high_tok_s: pp_high,
        },
        evidence_source: EvidenceSource::Interpolated,
        receipt_ids: vec![lower.receipt_id.clone(), upper.receipt_id.clone()],
        exact_ttft: None,
    })
}

/// Validates and parses a receipt's `effective_flags` against the active engine, workload, and topology.
///
/// Accepts `effective_flags: &[String]` and `input: &ForecastInput<'_>`. Enforces a fail-closed,
/// engine-scoped canonical workload allowlist over every token in `effective_flags`:
/// - KV cache quantization: `--cache-type-k`/`-ctk` and `--cache-type-v`/`-ctv` (`llamacpp` /
///   `llamacpp-partitioned` only), `--kv-cache-dtype` (`vllm` only), `--kv-bits` (`mlx` only),
///   and generic `kv_quant=`/`kv_quant:`, defaulting to `F16` when omitted and rejecting
///   asymmetric K/V types;
/// - mmap residency mode: `--no-mmap`/`--mmap` (`llamacpp` / `llamacpp-partitioned` only) and
///   generic `mmap_duplication_case=<bool>`, defaulting to `false`;
/// - allocator KV pool mode: `--kv-unified`/`--no-kv-unified`/`partitioned` (`llamacpp` /
///   `llamacpp-partitioned` only);
/// - tensor-parallel rank count (`--tensor-parallel-size`, `-tp`, `tp=<n>`), requiring an explicit
///   matching declaration whenever active GPU ranks `> 1`;
/// - engine-specific batch controls kept strictly distinct:
///   - `physical_ubatch_tokens`: `--ubatch-size`/`-ub`/`--micro-batch`/`--micro-batch-tokens`
///     (`llamacpp` / `llamacpp-partitioned` only) or generic `micro_batch_tokens=`, defaulting to
///     `512` when omitted and required to equal `input.workload.micro_batch_tokens`;
///   - `logical_batch_tokens`: `--batch-size`/`-b`/`batch_tokens=` (`llamacpp` /
///     `llamacpp-partitioned` only), defaulting to `Some(2048)` on `llama.cpp`, rejecting
///     `logical < physical_ubatch_tokens` and non-default logical batch sizes;
///   - `vllm_max_num_batched_tokens`: `--max-num-batched-tokens` (`vllm` only), required to equal
///     `input.workload.micro_batch_tokens` when present and preserved in [`CanonicalEffectiveFlags`];
/// - speculative decoding mode (`--speculative`, `--no-speculative`, `enable_speculative=<bool>`),
///   defaulting to `false`.
///
/// Returns `Some(CanonicalEffectiveFlags)` when every token is recognized for the target engine
/// and strictly matches `input`, or `None` on any unrecognized or cross-engine flag, extra
/// positional token, blank entry, invalid value, conflicting duplicate declaration, or workload
/// mismatch. Cannot fail.
fn parse_and_validate_receipt_effective_flags(
    effective_flags: &[String],
    input: &ForecastInput<'_>,
) -> Option<CanonicalEffectiveFlags> {
    if effective_flags.iter().any(|entry| entry.trim().is_empty()) {
        return None;
    }

    let is_llamacpp = matches!(
        input.placement.allocator,
        AllocatorModel::LlamaCppUnified | AllocatorModel::LlamaCppPartitioned
    );
    let is_vllm = input.placement.allocator == AllocatorModel::VllmPaged;
    let is_mlx = input.placement.allocator == AllocatorModel::MlxUnified;

    let tokens: Vec<&str> = effective_flags
        .iter()
        .flat_map(|entry| entry.split_ascii_whitespace())
        .collect();

    let mut k_quant: Option<KvQuantFormat> = None;
    let mut v_quant: Option<KvQuantFormat> = None;
    let mut unified_kv: Option<KvQuantFormat> = None;
    let mut no_mmap: Option<bool> = None;
    let mut kv_unified_pool: Option<bool> = None;
    let mut tp_size: Option<usize> = None;
    let mut physical_ubatch_tokens: Option<u64> = None;
    let mut logical_batch_tokens: Option<u64> = None;
    let mut vllm_max_num_batched_tokens: Option<u64> = None;
    let mut enable_speculative: Option<bool> = None;

    let mut i = 0;
    while i < tokens.len() {
        let lower = tokens[i].to_ascii_lowercase();

        if let Some(val) = lower
            .strip_prefix("--cache-type-k=")
            .or_else(|| lower.strip_prefix("-ctk="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_receipt_kv_quant(val)?;
            if !assign_consistent_opt(&mut k_quant, parsed) {
                return None;
            }
        } else if lower == "--cache-type-k" || lower == "-ctk" {
            if !is_llamacpp {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_receipt_kv_quant(next)?;
            if !assign_consistent_opt(&mut k_quant, parsed) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--cache-type-v=")
            .or_else(|| lower.strip_prefix("-ctv="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_receipt_kv_quant(val)?;
            if !assign_consistent_opt(&mut v_quant, parsed) {
                return None;
            }
        } else if lower == "--cache-type-v" || lower == "-ctv" {
            if !is_llamacpp {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_receipt_kv_quant(next)?;
            if !assign_consistent_opt(&mut v_quant, parsed) {
                return None;
            }
        } else if let Some(val) = lower.strip_prefix("--kv-cache-dtype=") {
            if !is_vllm {
                return None;
            }
            let parsed = parse_receipt_kv_quant(val)?;
            if !assign_consistent_opt(&mut unified_kv, parsed) {
                return None;
            }
        } else if lower == "--kv-cache-dtype" {
            if !is_vllm {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_receipt_kv_quant(next)?;
            if !assign_consistent_opt(&mut unified_kv, parsed) {
                return None;
            }
        } else if let Some(val) = lower.strip_prefix("--kv-bits=") {
            if !is_mlx {
                return None;
            }
            let parsed = parse_receipt_kv_quant(val)?;
            if !assign_consistent_opt(&mut unified_kv, parsed) {
                return None;
            }
        } else if lower == "--kv-bits" {
            if !is_mlx {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_receipt_kv_quant(next)?;
            if !assign_consistent_opt(&mut unified_kv, parsed) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("kv_quant=")
            .or_else(|| lower.strip_prefix("kv_quant:"))
        {
            let parsed = parse_receipt_kv_quant(val)?;
            if !assign_consistent_opt(&mut unified_kv, parsed) {
                return None;
            }
        } else if matches!(lower.as_str(), "--no-mmap" | "no_mmap" | "no-mmap") {
            if !is_llamacpp {
                return None;
            }
            if !assign_consistent_opt(&mut no_mmap, true) {
                return None;
            }
        } else if lower == "--mmap-duplication-case" {
            if !assign_consistent_opt(&mut no_mmap, true) {
                return None;
            }
        } else if matches!(lower.as_str(), "--mmap" | "mmap") {
            if !is_llamacpp {
                return None;
            }
            if !assign_consistent_opt(&mut no_mmap, false) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--no-mmap=")
            .or_else(|| lower.strip_prefix("no_mmap="))
            .or_else(|| lower.strip_prefix("no-mmap="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_receipt_bool(val)?;
            if !assign_consistent_opt(&mut no_mmap, parsed) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("mmap_duplication_case=")
            .or_else(|| lower.strip_prefix("--mmap-duplication-case="))
        {
            let parsed = parse_receipt_bool(val)?;
            if !assign_consistent_opt(&mut no_mmap, parsed) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--mmap=")
            .or_else(|| lower.strip_prefix("mmap="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_receipt_bool(val)?;
            if !assign_consistent_opt(&mut no_mmap, !parsed) {
                return None;
            }
        } else if matches!(lower.as_str(), "--kv-unified" | "kv_unified" | "kv-unified") {
            if !is_llamacpp {
                return None;
            }
            if !assign_consistent_opt(&mut kv_unified_pool, true) {
                return None;
            }
        } else if matches!(
            lower.as_str(),
            "--no-kv-unified"
                | "no_kv_unified"
                | "no-kv-unified"
                | "partitioned"
                | "--kv-partitioned"
        ) {
            if !is_llamacpp {
                return None;
            }
            if !assign_consistent_opt(&mut kv_unified_pool, false) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--kv-unified=")
            .or_else(|| lower.strip_prefix("kv_unified="))
            .or_else(|| lower.strip_prefix("kv-unified="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_receipt_bool(val)?;
            if !assign_consistent_opt(&mut kv_unified_pool, parsed) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--tensor-parallel-size=")
            .or_else(|| lower.strip_prefix("-tp="))
            .or_else(|| lower.strip_prefix("tp="))
        {
            let parsed = parse_positive_usize(val)?;
            if !assign_consistent_opt(&mut tp_size, parsed) {
                return None;
            }
        } else if lower == "--tensor-parallel-size" || lower == "-tp" {
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_positive_usize(next)?;
            if !assign_consistent_opt(&mut tp_size, parsed) {
                return None;
            }
        } else if let Some(val) = lower.strip_prefix("micro_batch_tokens=") {
            let parsed = parse_positive_u32(val)?;
            if !assign_consistent_opt(&mut physical_ubatch_tokens, u64::from(parsed)) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--ubatch-size=")
            .or_else(|| lower.strip_prefix("-ub="))
            .or_else(|| lower.strip_prefix("--micro-batch="))
            .or_else(|| lower.strip_prefix("--micro-batch-tokens="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_positive_u32(val)?;
            if !assign_consistent_opt(&mut physical_ubatch_tokens, u64::from(parsed)) {
                return None;
            }
        } else if matches!(
            lower.as_str(),
            "--ubatch-size" | "-ub" | "--micro-batch" | "--micro-batch-tokens"
        ) {
            if !is_llamacpp {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_positive_u32(next)?;
            if !assign_consistent_opt(&mut physical_ubatch_tokens, u64::from(parsed)) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--batch-size=")
            .or_else(|| lower.strip_prefix("-b="))
            .or_else(|| lower.strip_prefix("batch_tokens="))
        {
            if !is_llamacpp {
                return None;
            }
            let parsed = parse_positive_u32(val)?;
            if !assign_consistent_opt(&mut logical_batch_tokens, u64::from(parsed)) {
                return None;
            }
        } else if matches!(lower.as_str(), "--batch-size" | "-b") {
            if !is_llamacpp {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_positive_u32(next)?;
            if !assign_consistent_opt(&mut logical_batch_tokens, u64::from(parsed)) {
                return None;
            }
        } else if let Some(val) = lower.strip_prefix("--max-num-batched-tokens=") {
            if !is_vllm {
                return None;
            }
            let parsed = parse_positive_u32(val)?;
            if !assign_consistent_opt(&mut vllm_max_num_batched_tokens, u64::from(parsed)) {
                return None;
            }
        } else if lower == "--max-num-batched-tokens" {
            if !is_vllm {
                return None;
            }
            let next = tokens.get(i + 1)?;
            i += 1;
            let parsed = parse_positive_u32(next)?;
            if !assign_consistent_opt(&mut vllm_max_num_batched_tokens, u64::from(parsed)) {
                return None;
            }
        } else if matches!(
            lower.as_str(),
            "--speculative" | "speculative" | "--enable-speculative"
        ) {
            if !assign_consistent_opt(&mut enable_speculative, true) {
                return None;
            }
        } else if matches!(
            lower.as_str(),
            "--no-speculative" | "no_speculative" | "no-speculative"
        ) {
            if !assign_consistent_opt(&mut enable_speculative, false) {
                return None;
            }
        } else if let Some(val) = lower
            .strip_prefix("--speculative=")
            .or_else(|| lower.strip_prefix("speculative="))
            .or_else(|| lower.strip_prefix("enable_speculative="))
            .or_else(|| lower.strip_prefix("--enable-speculative="))
        {
            let parsed = parse_receipt_bool(val)?;
            if !assign_consistent_opt(&mut enable_speculative, parsed) {
                return None;
            }
        } else {
            // Fail-closed: any unrecognized or unmodeled flag/token cannot establish receipt compatibility.
            return None;
        }

        i += 1;
    }

    let receipt_kv_quant = if k_quant.is_some() || v_quant.is_some() {
        let k = k_quant.unwrap_or(KvQuantFormat::F16);
        let v = v_quant.unwrap_or(KvQuantFormat::F16);
        if k != v {
            return None;
        }
        if unified_kv.is_some_and(|u| u != k) {
            return None;
        }
        k
    } else if let Some(u) = unified_kv {
        u
    } else {
        // Real engine default when no KV quantization flag is passed (`llama.cpp`, `vLLM`, `MLX`).
        KvQuantFormat::F16
    };

    if receipt_kv_quant != input.workload.kv_quant {
        return None;
    }

    let receipt_no_mmap = no_mmap.unwrap_or(false);
    if receipt_no_mmap != input.workload.mmap_duplication_case {
        return None;
    }

    if kv_unified_pool == Some(true)
        && input.placement.allocator == AllocatorModel::LlamaCppPartitioned
    {
        return None;
    }
    if kv_unified_pool == Some(false)
        && input.placement.allocator == AllocatorModel::LlamaCppUnified
    {
        return None;
    }

    let active_ranks = active_gpu_ranks(input.placement);
    let canonical_tp_size = if active_ranks > 1 {
        if tp_size != Some(active_ranks) {
            return None;
        }
        active_ranks
    } else {
        if let Some(tp) = tp_size
            && tp != 1
        {
            return None;
        }
        1
    };

    let receipt_vllm_batched = if is_vllm {
        if let Some(batched) = vllm_max_num_batched_tokens
            && batched != input.workload.micro_batch_tokens
        {
            return None;
        }
        vllm_max_num_batched_tokens
    } else {
        None
    };

    let receipt_physical_ubatch = if is_vllm {
        physical_ubatch_tokens
            .or(receipt_vllm_batched)
            .unwrap_or(DEFAULT_PHYSICAL_UBATCH_TOKENS)
    } else {
        physical_ubatch_tokens.unwrap_or(DEFAULT_PHYSICAL_UBATCH_TOKENS)
    };
    if receipt_physical_ubatch != input.workload.micro_batch_tokens {
        return None;
    }

    let receipt_logical_batch = if is_llamacpp {
        let logical = logical_batch_tokens.unwrap_or(LLAMACPP_DEFAULT_LOGICAL_BATCH_TOKENS);
        let expected_logical = LLAMACPP_DEFAULT_LOGICAL_BATCH_TOKENS.max(receipt_physical_ubatch);
        if logical < receipt_physical_ubatch || logical != expected_logical {
            return None;
        }
        Some(logical)
    } else {
        None
    };

    let receipt_speculative = enable_speculative.unwrap_or(false);
    if receipt_speculative != input.workload.enable_speculative {
        return None;
    }

    Some(CanonicalEffectiveFlags {
        kv_quant: receipt_kv_quant,
        mmap_duplication_case: receipt_no_mmap,
        kv_unified_pool,
        tp_size: canonical_tp_size,
        physical_ubatch_tokens: receipt_physical_ubatch,
        logical_batch_tokens: receipt_logical_batch,
        vllm_max_num_batched_tokens: receipt_vllm_batched,
        enable_speculative: receipt_speculative,
    })
}

/// Returns the number of active GPU ranks executing layers in a [`PlacementPlan`] (`>= 1`).
///
/// Accepts `placement: &PlacementPlan`. Returns `placement.gpu_pools.len()` when at least one
/// layer is offloaded onto discrete GPU ranks, or `1` for unified-memory or CPU-only placements.
/// Cannot fail.
fn active_gpu_ranks(placement: &PlacementPlan) -> usize {
    if placement.gpu_layers_offloaded > 0 && !placement.gpu_pools.is_empty() {
        placement.gpu_pools.len()
    } else {
        1
    }
}

/// Parses a receipt boolean flag value (`true`/`1`/`yes`/`on` vs. `false`/`0`/`no`/`off`).
///
/// Accepts `raw: &str`. Returns `Some(bool)` for recognized ASCII boolean tokens, or `None` for
/// unrecognized values. Cannot fail.
fn parse_receipt_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Parses a strictly positive `u32` integer token from a receipt flag value.
///
/// Accepts `raw: &str`. Returns `Some(v)` when `raw` parses as a `u32` greater than `0`, or
/// `None` on zero or parse error. Cannot fail.
fn parse_positive_u32(raw: &str) -> Option<u32> {
    raw.trim().parse::<u32>().ok().filter(|&v| v > 0)
}

/// Parses a strictly positive `usize` integer token from a receipt flag value.
///
/// Accepts `raw: &str`. Returns `Some(v)` when `raw` parses as a `usize` greater than `0`, or
/// `None` on zero or parse error. Cannot fail.
fn parse_positive_usize(raw: &str) -> Option<usize> {
    raw.trim().parse::<usize>().ok().filter(|&v| v > 0)
}

/// Normalizes a receipt KV cache quantization flag value into [`KvQuantFormat`].
///
/// Accepts `raw: &str`. Maps `q8_0`/`q8` -> `Q8_0`, `q4_0`/`q4` -> `Q4_0`,
/// `f16`/`fp16`/`bf16`/`auto` -> `F16`, `fp8`/`fp8_e4m3`/`fp8_e5m2` -> `Fp8`, and
/// `4`/`4bit`/`mlx-4bit`/`mlx_affine_4bit_g64` -> `MlxAffine4BitG64`. Returns `None` on
/// unrecognized values. Cannot fail.
fn parse_receipt_kv_quant(raw: &str) -> Option<KvQuantFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "q8_0" | "q8" => Some(KvQuantFormat::Q8_0),
        "q4_0" | "q4" => Some(KvQuantFormat::Q4_0),
        "f16" | "fp16" | "bf16" | "auto" => Some(KvQuantFormat::F16),
        "fp8" | "fp8_e4m3" | "fp8_e5m2" => Some(KvQuantFormat::Fp8),
        "4" | "4bit" | "mlx-4bit" | "mlx_affine_4bit_g64" => Some(KvQuantFormat::MlxAffine4BitG64),
        _ => None,
    }
}

/// Assigns `value` into an optional slot, rejecting conflicting duplicate declarations.
///
/// Accepts `slot: &mut Option<T>` and `value: T`. Sets `*slot = Some(value)` if empty, returning
/// `true`; returns `true` if already equal to `value`, or `false` on conflict. Cannot fail.
fn assign_consistent_opt<T: Copy + PartialEq>(slot: &mut Option<T>, value: T) -> bool {
    match *slot {
        None => {
            *slot = Some(value);
            true
        }
        Some(existing) => existing == value,
    }
}

/// Normalizes a calibration receipt's decode rate to per-sequence tokens/sec.
///
/// Accepts `receipt: &CalibrationReceipt`. Divides `tg_tok_s` by `concurrency` when
/// `decode_scope == DecodeScope::Aggregate`, or returns `tg_tok_s` directly for `PerSequence`.
/// Cannot fail.
fn normalized_per_seq_decode(receipt: &CalibrationReceipt) -> f64 {
    match receipt.metric_definitions.decode_scope {
        DecodeScope::PerSequence => receipt.tg_tok_s,
        DecodeScope::Aggregate => receipt.tg_tok_s / f64::from(receipt.concurrency.max(1)),
    }
}

/// Computes Path B bottleneck-regime estimated per-sequence decode range and applied regime labels.
///
/// Accepts `input`, resolved `hw`, `step` time components, and `theo_per_seq`. Skips the
/// `peak->sustained` factor whenever `sustained_bw_gb_s` is already provided, applies low-bit
/// compute bounds (`0.20..0.50`) for [`KernelRegime::LowBitComputeBound`], applies separate CPU
/// RAM (`0.45..0.75`), PCIe (`0.55..0.80`), interconnect (`0.65..0.85`), and NVMe streaming
/// (`<= 3.0 tok/s`) bounds, and enforces `low <= high <= theo_per_seq`. Cannot fail.
fn compute_path_b_decode_range(
    input: &ForecastInput<'_>,
    hw: &HostThroughputSpec,
    step: &StepTimeComponents,
    theo_per_seq: f64,
) -> (SpeedRange, Vec<String>) {
    let mut regimes = Vec::new();
    let alpha_gpu = input.placement.alpha_gpu.clamp(0.0, 1.0);
    let beta_cpu = 1.0 - alpha_gpu;

    let (t_gpu_fast, t_gpu_slow) = if alpha_gpu > 0.0 {
        let (bw_fast, bw_slow) = if let Some(t_sust) = step.gpu_bw_sustained_s {
            regimes.push("gpu_sustained_kernel_eff_0.70_0.95".to_string());
            (
                t_sust / SUSTAINED_KERNEL_EFF_HIGH,
                t_sust / SUSTAINED_KERNEL_EFF_LOW,
            )
        } else {
            regimes.push("gpu_peak_to_sustained_0.65_0.85".to_string());
            regimes.push("gpu_sustained_kernel_eff_0.70_0.95".to_string());
            (
                step.gpu_bw_peak_s / (PEAK_TO_SUSTAINED_HIGH * SUSTAINED_KERNEL_EFF_HIGH),
                step.gpu_bw_peak_s / (PEAK_TO_SUSTAINED_LOW * SUSTAINED_KERNEL_EFF_LOW),
            )
        };

        if input.quant.kernel_regime == KernelRegime::LowBitComputeBound {
            regimes.push("low_bit_compute_bound_0.20_0.50".to_string());
            if let Some(t_lowbit_peak) = step.low_bit_comp_peak_s {
                let comp_fast = t_lowbit_peak / LOW_BIT_COMPUTE_EFF_HIGH;
                let comp_slow = t_lowbit_peak / LOW_BIT_COMPUTE_EFF_LOW;
                (bw_fast.max(comp_fast), bw_slow.max(comp_slow))
            } else {
                // Compute ceilings absent on host: apply conservative low-bit compute derating.
                (
                    bw_fast / LOW_BIT_COMPUTE_EFF_HIGH,
                    bw_slow / LOW_BIT_COMPUTE_EFF_LOW,
                )
            }
        } else {
            let comp_fast = step.gpu_comp_peak_s / SUSTAINED_KERNEL_EFF_HIGH;
            let comp_slow = step.gpu_comp_peak_s / SUSTAINED_KERNEL_EFF_LOW;
            (bw_fast.max(comp_fast), bw_slow.max(comp_slow))
        }
    } else {
        (0.0, 0.0)
    };

    let (t_cpu_fast, t_cpu_slow) = if beta_cpu > 0.0 {
        regimes.push("cpu_ram_eff_0.45_0.75".to_string());
        (
            step.cpu_ram_s / CPU_RAM_EFF_HIGH,
            step.cpu_ram_s / CPU_RAM_EFF_LOW,
        )
    } else {
        (0.0, 0.0)
    };

    let (t_pcie_fast, t_pcie_slow) = if step.pcie_s > 0.0 {
        regimes.push("pcie_eff_0.55_0.80".to_string());
        (step.pcie_s / PCIE_EFF_HIGH, step.pcie_s / PCIE_EFF_LOW)
    } else {
        (0.0, 0.0)
    };

    let (t_comm_fast, t_comm_slow) = if hw.ranks > 1 && step.comm_s > 0.0 {
        regimes.push("interconnect_eff_0.65_0.85".to_string());
        (
            step.comm_s / INTERCONNECT_EFF_HIGH,
            step.comm_s / INTERCONNECT_EFF_LOW,
        )
    } else {
        (0.0, 0.0)
    };

    let (t_nvme_fast, t_nvme_slow) = if step.nvme_s > 0.0 {
        regimes.push("nvme_streaming_cap_3_tok_s".to_string());
        (step.nvme_s / 0.80, step.nvme_s / 0.50)
    } else {
        (0.0, 0.0)
    };

    let t_fast = t_gpu_fast + t_cpu_fast + t_pcie_fast + t_comm_fast + t_nvme_fast;
    let t_slow = t_gpu_slow + t_cpu_slow + t_pcie_slow + t_comm_slow + t_nvme_slow;

    let mut high_tok_s = (1.0 / t_fast.max(1e-12)).min(theo_per_seq);
    let mut low_tok_s = (1.0 / t_slow.max(1e-12)).min(high_tok_s);

    if input.placement.nvme_inference_fetch_bytes_per_step > 0 {
        high_tok_s = high_tok_s.min(NVME_STREAMING_MAX_TOK_S).min(theo_per_seq);
        low_tok_s = low_tok_s.min(high_tok_s);
    }

    (
        SpeedRange {
            low_tok_s,
            high_tok_s,
        },
        regimes,
    )
}

/// Computes Path B estimated prefill throughput range capped at `theo_prefill`.
///
/// Accepts `theo_prefill` and `beta_cpu` (CPU layer fraction). Returns [`SpeedRange`]. Cannot fail.
fn compute_path_b_prefill_range(theo_prefill: f64, beta_cpu: f64) -> SpeedRange {
    let (low_eff, high_eff) = if beta_cpu >= 0.5 {
        (CPU_RAM_EFF_LOW, CPU_RAM_EFF_HIGH)
    } else {
        (PREFILL_EFF_LOW, PREFILL_EFF_HIGH)
    };
    let high = (theo_prefill * high_eff).min(theo_prefill);
    let low = (theo_prefill * low_eff).min(high);
    SpeedRange {
        low_tok_s: low,
        high_tok_s: high,
    }
}

/// Computes per-bus decode step time components in seconds at a given per-sequence context `ctx`.
///
/// Accepts `input`, resolved `hw`, and context length `ctx`. Evaluates MoE coupon-collector active
/// weights, per-rank active KV read bytes (matching [`layer_per_rank_kv_bytes_per_token`] so
/// replicated KV heads and replicated MLA latent caches are never divided by TP ranks), recurrent
/// state read+write bytes, per-rank roofline GPU terms, CPU RAM offload terms, serial PCIe
/// activation transfer, NVMe fetch, and TP ring AllReduce. Returns [`StepTimeComponents`]. Cannot
/// fail.
fn compute_step_components(
    input: &ForecastInput<'_>,
    hw: &HostThroughputSpec,
    ctx: u64,
) -> StepTimeComponents {
    let q = input.workload.concurrency.max(1);
    let q_f = f64::from(q);
    let alpha_gpu = input.placement.alpha_gpu.clamp(0.0, 1.0);
    let beta_cpu = 1.0 - alpha_gpu;
    let ranks_u64 = hw.ranks.max(1) as u64;
    let ranks_f = ranks_u64 as f64;

    let active_weights = active_decode_weight_bytes(input.geometry, input.resident_weight_bytes, q);
    let kv_read = active_kv_read_bytes(input.geometry, input.workload.kv_quant, ctx, q);
    let kv_read_per_rank =
        active_per_rank_kv_read_bytes(input.geometry, input.workload.kv_quant, ctx, q, ranks_u64);
    // Recurrent state is both read and updated each decode step (`2 * Q * state_per_seq`).
    let ssm_rw = 2.0 * q_f * (input.placement.recurrent_state_per_seq_bytes as f64);
    let total_step_bytes = active_weights + kv_read + ssm_rw;

    let active_params = input
        .geometry
        .active_params
        .unwrap_or(input.geometry.total_params) as f64;
    let flops_step = 2.0 * active_params * q_f;

    let weights_gpu_per_rank = (alpha_gpu * active_weights) / ranks_f;
    let kv_gpu_per_rank = alpha_gpu * kv_read_per_rank;
    let ssm_gpu_per_rank = (alpha_gpu * ssm_rw) / ranks_f;
    let bytes_gpu_per_rank = weights_gpu_per_rank + kv_gpu_per_rank + ssm_gpu_per_rank;
    let flops_gpu_per_rank = (alpha_gpu * flops_step) / ranks_f;

    let gpu_bw_peak_s = if alpha_gpu > 0.0 {
        hw.gpu_peak_bw_gb_s
            .map_or(0.0, |bw| bytes_gpu_per_rank / (bw * 1e9))
    } else {
        0.0
    };
    let gpu_bw_sustained_s = if alpha_gpu > 0.0 {
        hw.gpu_sustained_bw_gb_s
            .map(|bw| bytes_gpu_per_rank / (bw * 1e9))
    } else {
        None
    };
    let gpu_comp_peak_s = if alpha_gpu > 0.0 {
        hw.compute_tflops_per_rank
            .map_or(0.0, |tf| flops_gpu_per_rank / (tf * 1e12))
    } else {
        0.0
    };
    // Low-bit dequantization executes unpack + matvec overhead modeled as ~8 ops/weight per active param.
    let low_bit_comp_peak_s =
        if alpha_gpu > 0.0 && input.quant.kernel_regime == KernelRegime::LowBitComputeBound {
            hw.low_bit_tflops_per_rank.map(|tf| {
                let lowbit_ops_per_rank = (alpha_gpu * 8.0 * active_params * q_f) / ranks_f;
                lowbit_ops_per_rank / (tf * 1e12)
            })
        } else {
            None
        };

    let bytes_cpu = beta_cpu * total_step_bytes;
    let cpu_ram_s = if beta_cpu > 0.0 {
        hw.ram_bw_gb_s.map_or(0.0, |bw| bytes_cpu / (bw * 1e9))
    } else {
        0.0
    };

    let pcie_s = if alpha_gpu > 0.0 && beta_cpu > 0.0 {
        // Boundary activation transfer GPU<->CPU (`2 * Q * hidden_size * 2 B`).
        let boundary_bytes = 2.0 * q_f * (input.geometry.hidden_size as f64) * 2.0;
        hw.pcie_bw_gb_s
            .map_or(0.0, |bw| boundary_bytes / (bw * 1e9))
    } else {
        0.0
    };

    let nvme_s = if input.placement.nvme_inference_fetch_bytes_per_step > 0 {
        let bw = hw.nvme_bw_gb_s.unwrap_or(3.0);
        (input.placement.nvme_inference_fetch_bytes_per_step as f64) / (bw * 1e9)
    } else {
        0.0
    };

    let comm_s = if hw.ranks > 1 && alpha_gpu > 0.0 {
        let p = ranks_f;
        let msg_bytes = q_f * (input.geometry.hidden_size as f64) * 2.0;
        let bw_term = hw.interconnect_bw_gb_s.map_or(0.0, |link_bw| {
            2.0 * ((p - 1.0) / p) * msg_bytes / (link_bw * 1e9)
        });
        let lat_term = 2.0 * (p - 1.0) * (hw.interconnect_latency_us * 1e-6);
        let num_layers = input.geometry.layers.len() as f64;
        // 2 AllReduces per transformer layer (post-attention + post-FFN).
        2.0 * num_layers * alpha_gpu * (bw_term + lat_term)
    } else {
        0.0
    };

    StepTimeComponents {
        gpu_bw_peak_s,
        gpu_bw_sustained_s,
        gpu_comp_peak_s,
        low_bit_comp_peak_s,
        cpu_ram_s,
        pcie_s,
        nvme_s,
        comm_s,
    }
}

/// Combines per-bus step components into the theoretical roofline step time in seconds.
///
/// Accepts `c: &StepTimeComponents`. Returns `max(gpu_bw_peak, gpu_comp_peak) + cpu + pcie + nvme + comm`.
/// Cannot fail.
fn theoretical_step_time_s(c: &StepTimeComponents) -> f64 {
    c.gpu_bw_peak_s.max(c.gpu_comp_peak_s) + c.cpu_ram_s + c.pcie_s + c.nvme_s + c.comm_s
}

/// Computes theoretical prompt prefill throughput ceiling in tokens/sec.
///
/// Accepts `input`, resolved `hw`, and `effective_ctx`. Models chunked prefill compute and weight
/// bandwidth across GPU ranks, CPU RAM layers, and multi-rank ring AllReduce. Returns positive
/// tokens/sec. Cannot fail.
fn compute_theoretical_prefill_tok_s(
    input: &ForecastInput<'_>,
    hw: &HostThroughputSpec,
    effective_ctx: u64,
) -> f64 {
    let chunk_tokens = effective_ctx
        .min(input.workload.micro_batch_tokens.max(1))
        .max(1) as f64;
    let alpha_gpu = input.placement.alpha_gpu.clamp(0.0, 1.0);
    let beta_cpu = 1.0 - alpha_gpu;
    let ranks_f = (hw.ranks.max(1)) as f64;
    let active_params = input
        .geometry
        .active_params
        .unwrap_or(input.geometry.total_params) as f64;
    let total_w = input.resident_weight_bytes as f64;

    let t_gpu = if alpha_gpu > 0.0 {
        let flops_chunk_rank = (alpha_gpu * 2.0 * active_params * chunk_tokens) / ranks_f;
        let bytes_chunk_rank = (alpha_gpu * total_w) / ranks_f;
        let t_comp = hw
            .compute_tflops_per_rank
            .map_or(0.0, |tf| flops_chunk_rank / (tf * 1e12));
        let t_bw = hw
            .gpu_peak_bw_gb_s
            .map_or(0.0, |bw| bytes_chunk_rank / (bw * 1e9));
        t_comp.max(t_bw)
    } else {
        0.0
    };

    let t_cpu = if beta_cpu > 0.0 {
        hw.ram_bw_gb_s
            .map_or(0.0, |bw| (beta_cpu * total_w) / (bw * 1e9))
    } else {
        0.0
    };

    let t_comm = if hw.ranks > 1 && alpha_gpu > 0.0 {
        let p = ranks_f;
        let msg_bytes = chunk_tokens * (input.geometry.hidden_size as f64) * 2.0;
        let bw_term = hw.interconnect_bw_gb_s.map_or(0.0, |link_bw| {
            2.0 * ((p - 1.0) / p) * msg_bytes / (link_bw * 1e9)
        });
        let lat_term = 2.0 * (p - 1.0) * (hw.interconnect_latency_us * 1e-6);
        2.0 * (input.geometry.layers.len() as f64) * alpha_gpu * (bw_term + lat_term)
    } else {
        0.0
    };

    let t_chunk = (t_gpu + t_cpu + t_comm).max(1e-12);
    chunk_tokens / t_chunk
}

/// Integrates decode generation time in seconds across growing context `[start_ctx, start_ctx + gen_tokens]`.
///
/// Accepts `input`, resolved `hw`, `start_ctx`, `gen_tokens`, `efficiency_ratio` (relative to
/// theoretical), and `nvme_cap_active`. Evaluates [`TASK_INTEGRATION_SEGMENTS`]-point midpoint
/// quadrature so KV cache read growth across long generations is captured accurately. Returns
/// total decode duration in seconds. Cannot fail.
fn integrate_decode_seconds(
    input: &ForecastInput<'_>,
    hw: &HostThroughputSpec,
    start_ctx: u64,
    gen_tokens: u64,
    efficiency_ratio: f64,
    nvme_cap_active: bool,
) -> f64 {
    if gen_tokens == 0 {
        return 0.0;
    }
    let segs = TASK_INTEGRATION_SEGMENTS;
    let seg_tokens = (gen_tokens as f64) / (segs as f64);
    let mut total_s = 0.0_f64;

    for i in 0..segs {
        let mid_offset = ((i as f64) + 0.5) * seg_tokens;
        let ctx_mid = start_ctx.saturating_add(mid_offset.round() as u64);
        let comp = compute_step_components(input, hw, ctx_mid);
        let t_peak = theoretical_step_time_s(&comp);
        let mut rate = (1.0 / t_peak.max(1e-12)) * efficiency_ratio;
        if nvme_cap_active {
            rate = rate.min(NVME_STREAMING_MAX_TOK_S);
        }
        total_s += seg_tokens / rate.max(1e-9);
    }
    total_s
}

/// Computes total single-pool KV cache bytes read during one decode step across `concurrency` sequences at `ctx`.
///
/// Accepts `geometry`, `kv_quant`, `ctx`, and `concurrency`. Delegates to
/// [`active_per_rank_kv_read_bytes`] with `ranks = 1`. Cannot fail.
fn active_kv_read_bytes(
    geometry: &ModelGeometry,
    kv_quant: KvQuantFormat,
    ctx: u64,
    concurrency: u32,
) -> f64 {
    active_per_rank_kv_read_bytes(geometry, kv_quant, ctx, concurrency, 1)
}

/// Computes per-rank KV cache bytes read during one decode step across `concurrency` sequences at `ctx`.
///
/// Accepts `geometry`, `kv_quant`, `ctx`, `concurrency`, and tensor-parallel `ranks`. Uses
/// [`layer_per_rank_kv_bytes_per_token`] so KV head replication (`num_kv_heads < ranks`), uneven
/// head sharding (`ceil(num_kv_heads / ranks)`), and MLA latent replication match placement
/// budgeting exactly, while [`AttentionKind::Recurrent`] and [`AttentionKind::None`] contribute
/// `0.0`. Cannot fail.
fn active_per_rank_kv_read_bytes(
    geometry: &ModelGeometry,
    kv_quant: KvQuantFormat,
    ctx: u64,
    concurrency: u32,
    ranks: u64,
) -> f64 {
    let mut per_seq_bytes = 0.0_f64;
    for layer in &geometry.layers {
        let Ok(bpt) = layer_per_rank_kv_bytes_per_token(&layer.attention, kv_quant, ranks) else {
            continue;
        };
        if bpt == 0 {
            continue;
        }
        let tokens = match layer.attention {
            AttentionKind::FullGqa { .. } | AttentionKind::Mla { .. } => ctx,
            AttentionKind::SlidingWindow { window_size, .. } => ctx.min(window_size),
            AttentionKind::Recurrent { .. } | AttentionKind::None => 0,
        };
        per_seq_bytes += (tokens as f64) * (bpt as f64);
    }
    per_seq_bytes * f64::from(concurrency.max(1))
}

/// Extracts normalized bandwidth and per-rank compute ceilings from a [`HardwareProfile`].
///
/// Accepts `host` and `quant`. For multi-rank discrete profiles, uses the minimum bandwidth across
/// ranks as the synchronous collective bottleneck. Returns [`HostThroughputSpec`]. Cannot fail.
fn extract_host_throughput(host: &HardwareProfile, quant: &QuantSpec) -> HostThroughputSpec {
    let compute_tflops_per_rank = match quant.kernel_regime {
        KernelRegime::NativeFp4Accelerated => host
            .compute_ceilings
            .fp4_tflops
            .or(host.compute_ceilings.fp8_tflops)
            .or(host.compute_ceilings.fp16_bf16_tflops),
        KernelRegime::LowBitComputeBound => host
            .compute_ceilings
            .int8_dp4a_tflops
            .or(host.compute_ceilings.fp16_bf16_tflops),
        KernelRegime::GpuBandwidthBound => {
            if quant.quant_id.eq_ignore_ascii_case("FP8") {
                host.compute_ceilings
                    .fp8_tflops
                    .or(host.compute_ceilings.fp16_bf16_tflops)
            } else {
                host.compute_ceilings
                    .fp16_bf16_tflops
                    .or(host.compute_ceilings.int8_dp4a_tflops)
            }
        }
    };
    let low_bit_tflops_per_rank = host
        .compute_ceilings
        .int8_dp4a_tflops
        .or(host.compute_ceilings.fp16_bf16_tflops);

    match &host.memory_topology {
        MemoryTopology::Unified {
            sustained_bw_gb_s,
            peak_bw_gb_s,
            ..
        } => HostThroughputSpec {
            ranks: 1,
            gpu_peak_bw_gb_s: peak_bw_gb_s.or(*sustained_bw_gb_s),
            gpu_sustained_bw_gb_s: *sustained_bw_gb_s,
            ram_bw_gb_s: sustained_bw_gb_s.or(*peak_bw_gb_s),
            pcie_bw_gb_s: None,
            nvme_bw_gb_s: host.nvme_read_gb_s,
            interconnect_bw_gb_s: host
                .interconnect_bw_gb_s
                .filter(|bw| bw.is_finite() && *bw > 0.0),
            interconnect_latency_us: host.interconnect_latency_us.unwrap_or(0.0),
            compute_tflops_per_rank,
            low_bit_tflops_per_rank,
        },
        MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_bw_gb_s,
            pcie_bw_gb_s,
            ..
        } => {
            let gpu_peak = if gpu_ranks.is_empty() {
                None
            } else {
                gpu_ranks
                    .iter()
                    .map(|r| r.peak_bw_gb_s.or(r.sustained_bw_gb_s))
                    .try_fold(f64::INFINITY, |acc, v| v.map(|bw| acc.min(bw)))
                    .filter(|v| v.is_finite())
            };
            let gpu_sustained = if gpu_ranks.is_empty() {
                None
            } else {
                gpu_ranks
                    .iter()
                    .map(|r| r.sustained_bw_gb_s)
                    .try_fold(f64::INFINITY, |acc, v| v.map(|bw| acc.min(bw)))
                    .filter(|v| v.is_finite())
            };

            HostThroughputSpec {
                ranks: gpu_ranks.len().max(1),
                gpu_peak_bw_gb_s: gpu_peak,
                gpu_sustained_bw_gb_s: gpu_sustained,
                ram_bw_gb_s: *host_ram_bw_gb_s,
                pcie_bw_gb_s: *pcie_bw_gb_s,
                nvme_bw_gb_s: host.nvme_read_gb_s,
                interconnect_bw_gb_s: host
                    .interconnect_bw_gb_s
                    .filter(|bw| bw.is_finite() && *bw > 0.0),
                interconnect_latency_us: host.interconnect_latency_us.unwrap_or(0.0),
                compute_tflops_per_rank,
                low_bit_tflops_per_rank,
            }
        }
    }
}

/// Checks whether the reference task for `task_profile` fits within configured and supported context.
///
/// Accepts `task_profile`, configured `effective_ctx`, and `max_supported_ctx`
/// (`placement.guaranteed_ctx_at_concurrency`). Returns `Some(reason)` using plain jargon-free
/// wording when the reference task (`46,080` tokens for reasoning, `12,288` tokens for chat)
/// exceeds `max_supported_ctx` or `effective_ctx`, or `None` when the task fits within both.
/// Cannot fail.
fn check_reference_task_context_limit(
    task_profile: TaskProfile,
    effective_ctx: u64,
    max_supported_ctx: u64,
) -> Option<String> {
    let (ref_total, task_label) = match task_profile {
        TaskProfile::Reasoning => (
            REASONING_INPUT_TOKENS.saturating_add(REASONING_OUTPUT_TOKENS),
            "reasoning",
        ),
        TaskProfile::StandardChat => (
            STANDARD_CHAT_INPUT_TOKENS.saturating_add(STANDARD_CHAT_OUTPUT_TOKENS),
            "chat",
        ),
    };
    if ref_total > max_supported_ctx {
        Some(format!(
            "Reference {task_label} task ({ref_total} tokens) exceeds supported chat length ({max_supported_ctx} tokens)."
        ))
    } else if ref_total > effective_ctx {
        Some(format!(
            "Reference {task_label} task ({ref_total} tokens) exceeds configured context length ({effective_ctx} tokens)."
        ))
    } else {
        None
    }
}

/// Constructs an [`EvidenceSource::UnknownBandwidth`] forecast with a plain explanation.
///
/// Accepts `reason: &str`, placement `verdict: Verdict`, and optional `context_shortfall` from
/// [`check_reference_task_context_limit`]. Returns a [`SpeedForecast`] with all numeric fields
/// `None`, surfacing any independent reference-task context shortfall alongside unavailable speed
/// on fitting rows. Cannot fail.
fn unknown_bandwidth_forecast(
    reason: &str,
    verdict: Verdict,
    context_shortfall: Option<String>,
) -> SpeedForecast {
    let task_duration_unavailable_reason = if verdict != Verdict::DoesNotFit {
        match context_shortfall {
            Some(ctx_msg) => Some(format!(
                "{ctx_msg} Estimated speed is also unavailable for this hardware profile."
            )),
            None => Some("Estimated speed unavailable for this hardware profile.".to_string()),
        }
    } else {
        None
    };
    SpeedForecast {
        theoretical_per_seq_tok_s: None,
        theoretical_aggregate_tok_s: None,
        theoretical_prefill_tok_s: None,
        estimated_per_seq_tok_s: None,
        estimated_aggregate_tok_s: None,
        estimated_prefill_tok_s: None,
        ttft_ms: None,
        ttvt_ms: None,
        task_duration: None,
        task_duration_unavailable_reason,
        evidence_source: EvidenceSource::UnknownBandwidth,
        receipt_ids: Vec::new(),
        regime_bounds_used: Vec::new(),
        unknown_reason: Some(reason.to_string()),
    }
}

/// Computes the geometric midpoint `sqrt(low * high)` for positive rates, falling back to arithmetic mean.
///
/// Accepts `low: f64` and `high: f64`. Returns midpoint `f64`. Cannot fail.
fn geometric_midpoint(low: f64, high: f64) -> f64 {
    if low > 0.0 && high > 0.0 {
        (low * high).sqrt()
    } else {
        0.5 * (low + high)
    }
}
