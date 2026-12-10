//! Module: glassbox-calc embedded registries and schema validation.
//! File: registry.rs.
//! Responsibility: Load and strictly validate hardware profiles, quantization specs, and single-run calibration receipts.

use crate::error::CalcError;
use crate::types::{
    CalibrationReceipt, CalibrationReceiptRegistry, GpuRank, HardwareProfile,
    HardwareProfileRegistry, MemoryTopology, QuantCatalog, QuantSpec, REGISTRY_SCHEMA_VERSION,
};
use std::collections::BTreeSet;

/// Raw embedded JSON for declarative hardware profiles.
pub const EMBEDDED_HARDWARE_PROFILES_JSON: &str = include_str!("../data/hardware_profiles.json");

/// Raw embedded JSON for the single-counted quantization catalog.
pub const EMBEDDED_QUANT_CATALOG_JSON: &str = include_str!("../data/quant_catalog.json");

/// Raw embedded JSON for single-run calibration receipts.
pub const EMBEDDED_CALIBRATION_RECEIPTS_JSON: &str =
    include_str!("../data/calibration_receipts.json");

/// Maximum permitted total byte size across all embedded JSON registries (`512 KiB`).
pub const MAX_EMBEDDED_REGISTRY_BYTES: usize = 512 * 1024;

/// Returns the combined byte size of all three embedded JSON registry payloads.
///
/// Accepts no arguments. Returns the total byte length as `usize`. Cannot fail.
pub fn embedded_registry_total_bytes() -> usize {
    EMBEDDED_HARDWARE_PROFILES_JSON.len()
        + EMBEDDED_QUANT_CATALOG_JSON.len()
        + EMBEDDED_CALIBRATION_RECEIPTS_JSON.len()
}

/// Loads and validates the embedded declarative hardware profile registry.
///
/// Accepts no arguments. Returns a validated [`HardwareProfileRegistry`].
/// Returns [`CalcError`] if embedded JSON is malformed or violates profile invariants.
pub fn load_embedded_hardware_profiles() -> Result<HardwareProfileRegistry, CalcError> {
    parse_hardware_profiles_json(EMBEDDED_HARDWARE_PROFILES_JSON)
}

/// Loads and validates the embedded quantization catalog.
///
/// Accepts no arguments. Returns a validated [`QuantCatalog`].
/// Returns [`CalcError`] if embedded JSON is malformed or violates single-counting invariants.
pub fn load_embedded_quant_catalog() -> Result<QuantCatalog, CalcError> {
    parse_quant_catalog_json(EMBEDDED_QUANT_CATALOG_JSON)
}

/// Loads and validates the embedded single-run calibration receipt registry.
///
/// Accepts no arguments. Returns a validated [`CalibrationReceiptRegistry`].
/// Returns [`CalcError`] if embedded JSON is malformed or violates single-run receipt invariants.
pub fn load_embedded_calibration_receipts() -> Result<CalibrationReceiptRegistry, CalcError> {
    parse_calibration_receipts_json(EMBEDDED_CALIBRATION_RECEIPTS_JSON)
}

/// Parses and validates a declarative hardware profiles JSON payload.
///
/// Accepts `raw: &str`. Returns a validated [`HardwareProfileRegistry`].
/// Returns [`CalcError::InvalidRegistryJson`], [`CalcError::UnsupportedSchemaVersion`],
/// [`CalcError::RegistryValidation`], or [`CalcError::InvalidHardwareProfile`] on failure.
pub fn parse_hardware_profiles_json(raw: &str) -> Result<HardwareProfileRegistry, CalcError> {
    let registry: HardwareProfileRegistry =
        serde_json::from_str(raw).map_err(|source| CalcError::InvalidRegistryJson {
            registry: "hardware_profiles",
            source,
        })?;
    validate_hardware_profiles(&registry)?;
    Ok(registry)
}

/// Parses and validates a quantization catalog JSON payload.
///
/// Accepts `raw: &str`. Returns a validated [`QuantCatalog`].
/// Returns [`CalcError::InvalidRegistryJson`], [`CalcError::UnsupportedSchemaVersion`],
/// [`CalcError::RegistryValidation`], or [`CalcError::InvalidQuantSpec`] on failure.
pub fn parse_quant_catalog_json(raw: &str) -> Result<QuantCatalog, CalcError> {
    let catalog: QuantCatalog =
        serde_json::from_str(raw).map_err(|source| CalcError::InvalidRegistryJson {
            registry: "quant_catalog",
            source,
        })?;
    validate_quant_catalog(&catalog)?;
    Ok(catalog)
}

/// Parses and validates a single-run calibration receipts JSON payload.
///
/// Accepts `raw: &str`. Returns a validated [`CalibrationReceiptRegistry`].
/// Returns [`CalcError::InvalidRegistryJson`], [`CalcError::UnsupportedSchemaVersion`],
/// [`CalcError::DuplicateReceiptId`], [`CalcError::MissingReceiptField`], or
/// [`CalcError::InvalidReceiptMetric`] on failure.
pub fn parse_calibration_receipts_json(raw: &str) -> Result<CalibrationReceiptRegistry, CalcError> {
    let registry: CalibrationReceiptRegistry =
        serde_json::from_str(raw).map_err(|source| CalcError::InvalidRegistryJson {
            registry: "calibration_receipts",
            source,
        })?;
    validate_receipt_registry(&registry)?;
    Ok(registry)
}

/// Validates schema version, uniqueness, capacity bounds, and bandwidth invariants for hardware profiles.
///
/// Accepts `registry: &HardwareProfileRegistry`. Returns `Ok(())` when every profile is valid.
/// Returns [`CalcError`] if schema version mismatches, profile IDs duplicate, or bounds are invalid.
pub fn validate_hardware_profiles(registry: &HardwareProfileRegistry) -> Result<(), CalcError> {
    if registry.schema_version != REGISTRY_SCHEMA_VERSION {
        return Err(CalcError::UnsupportedSchemaVersion {
            registry: "hardware_profiles",
            expected: REGISTRY_SCHEMA_VERSION,
            found: registry.schema_version,
        });
    }
    if registry.profiles.is_empty() {
        return Err(CalcError::RegistryValidation {
            registry: "hardware_profiles",
            message: "profiles list must not be empty".to_string(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for profile in &registry.profiles {
        validate_single_hardware_profile(profile, &mut seen_ids)?;
    }
    Ok(())
}

/// Validates one declarative [`HardwareProfile`] and records its normalized identifier.
///
/// Accepts `profile: &HardwareProfile` and `seen_ids: &mut BTreeSet<String>`.
/// Returns `Ok(())` when the profile is valid and unique.
/// Returns [`CalcError::InvalidHardwareProfile`] on duplicate IDs or invalid topology/bandwidth values.
fn validate_single_hardware_profile(
    profile: &HardwareProfile,
    seen_ids: &mut BTreeSet<String>,
) -> Result<(), CalcError> {
    let id = profile.profile_id.trim();
    if id.is_empty() {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: "<empty>".to_string(),
            detail: "profile_id must not be empty".to_string(),
        });
    }
    if !seen_ids.insert(id.to_ascii_lowercase()) {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: id.to_string(),
            detail: "duplicate profile_id".to_string(),
        });
    }
    if profile.display_name.trim().is_empty() {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: id.to_string(),
            detail: "display_name must not be empty".to_string(),
        });
    }

    validate_memory_topology(id, &profile.memory_topology)?;
    validate_opt_positive_host_metric(id, "interconnect_bw_gb_s", profile.interconnect_bw_gb_s)?;
    validate_opt_positive_host_metric(
        id,
        "interconnect_latency_us",
        profile.interconnect_latency_us,
    )?;
    validate_opt_positive_host_metric(id, "nvme_read_gb_s", profile.nvme_read_gb_s)?;
    validate_opt_positive_host_metric(
        id,
        "compute_ceilings.fp16_bf16_tflops",
        profile.compute_ceilings.fp16_bf16_tflops,
    )?;
    validate_opt_positive_host_metric(
        id,
        "compute_ceilings.fp8_tflops",
        profile.compute_ceilings.fp8_tflops,
    )?;
    validate_opt_positive_host_metric(
        id,
        "compute_ceilings.fp4_tflops",
        profile.compute_ceilings.fp4_tflops,
    )?;
    validate_opt_positive_host_metric(
        id,
        "compute_ceilings.int8_dp4a_tflops",
        profile.compute_ceilings.int8_dp4a_tflops,
    )?;

    Ok(())
}

/// Validates physical memory and bandwidth bounds for one [`MemoryTopology`].
///
/// Accepts `profile_id: &str` and `topology: &MemoryTopology`. Returns `Ok(())` when valid.
/// Returns [`CalcError::InvalidHardwareProfile`] when usable exceeds total, ranks duplicate,
/// or bandwidth figures are non-finite/non-positive/inverted.
fn validate_memory_topology(profile_id: &str, topology: &MemoryTopology) -> Result<(), CalcError> {
    match topology {
        MemoryTopology::Unified {
            total_bytes,
            gpu_working_set_bytes,
            sustained_bw_gb_s,
            peak_bw_gb_s,
        } => {
            if *total_bytes == 0 || *gpu_working_set_bytes == 0 {
                return Err(CalcError::InvalidHardwareProfile {
                    profile_id: profile_id.to_string(),
                    detail: "unified total_bytes and gpu_working_set_bytes must be > 0".to_string(),
                });
            }
            if gpu_working_set_bytes > total_bytes {
                return Err(CalcError::InvalidHardwareProfile {
                    profile_id: profile_id.to_string(),
                    detail: "gpu_working_set_bytes must not exceed total_bytes".to_string(),
                });
            }
            validate_bw_pair(profile_id, *sustained_bw_gb_s, *peak_bw_gb_s)?;
        }
        MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_total_bytes,
            host_ram_usable_bytes,
            host_ram_bw_gb_s,
            pcie_bw_gb_s,
        } => {
            if gpu_ranks.is_empty() && *host_ram_usable_bytes == 0 {
                return Err(CalcError::InvalidHardwareProfile {
                    profile_id: profile_id.to_string(),
                    detail:
                        "discrete profile must provide at least one GPU rank or usable host RAM"
                            .to_string(),
                });
            }
            if host_ram_usable_bytes > host_ram_total_bytes {
                return Err(CalcError::InvalidHardwareProfile {
                    profile_id: profile_id.to_string(),
                    detail: "host_ram_usable_bytes must not exceed host_ram_total_bytes"
                        .to_string(),
                });
            }
            validate_opt_positive_host_metric(profile_id, "host_ram_bw_gb_s", *host_ram_bw_gb_s)?;
            validate_opt_positive_host_metric(profile_id, "pcie_bw_gb_s", *pcie_bw_gb_s)?;

            let mut seen_ranks = BTreeSet::new();
            for rank in gpu_ranks {
                validate_gpu_rank(profile_id, rank, &mut seen_ranks)?;
            }
        }
    }
    Ok(())
}

/// Validates one discrete [`GpuRank`] entry for unique index, capacity order, and bandwidth bounds.
///
/// Accepts `profile_id: &str`, `rank: &GpuRank`, and `seen_ranks: &mut BTreeSet<u32>`.
/// Returns `Ok(())` when valid. Returns [`CalcError::InvalidHardwareProfile`] on violation.
fn validate_gpu_rank(
    profile_id: &str,
    rank: &GpuRank,
    seen_ranks: &mut BTreeSet<u32>,
) -> Result<(), CalcError> {
    if !seen_ranks.insert(rank.rank_index) {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: profile_id.to_string(),
            detail: format!("duplicate gpu rank_index {}", rank.rank_index),
        });
    }
    if rank.name.trim().is_empty() {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: profile_id.to_string(),
            detail: format!("gpu rank {} name must not be empty", rank.rank_index),
        });
    }
    if rank.vram_total_bytes == 0 || rank.vram_usable_bytes == 0 {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: profile_id.to_string(),
            detail: format!(
                "gpu rank {} vram_total_bytes and vram_usable_bytes must be > 0",
                rank.rank_index
            ),
        });
    }
    if rank.vram_usable_bytes > rank.vram_total_bytes {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: profile_id.to_string(),
            detail: format!(
                "gpu rank {} vram_usable_bytes must not exceed vram_total_bytes",
                rank.rank_index
            ),
        });
    }
    validate_bw_pair(profile_id, rank.sustained_bw_gb_s, rank.peak_bw_gb_s)?;
    Ok(())
}

/// Validates an optional `(sustained, peak)` bandwidth pair in GB/s.
///
/// Accepts `profile_id: &str`, `sustained: Option<f64>`, and `peak: Option<f64>`.
/// Returns `Ok(())` when present values are finite positive and `sustained <= peak`.
/// Returns [`CalcError::InvalidHardwareProfile`] on violation.
fn validate_bw_pair(
    profile_id: &str,
    sustained: Option<f64>,
    peak: Option<f64>,
) -> Result<(), CalcError> {
    validate_opt_positive_host_metric(profile_id, "sustained_bw_gb_s", sustained)?;
    validate_opt_positive_host_metric(profile_id, "peak_bw_gb_s", peak)?;
    if let (Some(sust), Some(pk)) = (sustained, peak)
        && sust > pk
    {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: profile_id.to_string(),
            detail: format!("sustained_bw_gb_s ({sust}) must not exceed peak_bw_gb_s ({pk})"),
        });
    }
    Ok(())
}

/// Validates that an optional numeric hardware profile metric is finite and strictly positive.
///
/// Accepts `profile_id: &str`, `field: &str`, and `value: Option<f64>`. Returns `Ok(())` when
/// absent or finite positive. Returns [`CalcError::InvalidHardwareProfile`] otherwise.
fn validate_opt_positive_host_metric(
    profile_id: &str,
    field: &str,
    value: Option<f64>,
) -> Result<(), CalcError> {
    if let Some(v) = value
        && (!v.is_finite() || v <= 0.0)
    {
        return Err(CalcError::InvalidHardwareProfile {
            profile_id: profile_id.to_string(),
            detail: format!("{field} must be finite and > 0.0"),
        });
    }
    Ok(())
}

/// Validates schema version, uniqueness, and single-counted scale rules across a [`QuantCatalog`].
///
/// Accepts `catalog: &QuantCatalog`. Returns `Ok(())` when all specs are valid.
/// Returns [`CalcError::UnsupportedSchemaVersion`], [`CalcError::RegistryValidation`], or
/// [`CalcError::InvalidQuantSpec`] on violation.
pub fn validate_quant_catalog(catalog: &QuantCatalog) -> Result<(), CalcError> {
    if catalog.schema_version != REGISTRY_SCHEMA_VERSION {
        return Err(CalcError::UnsupportedSchemaVersion {
            registry: "quant_catalog",
            expected: REGISTRY_SCHEMA_VERSION,
            found: catalog.schema_version,
        });
    }
    if catalog.quants.is_empty() {
        return Err(CalcError::RegistryValidation {
            registry: "quant_catalog",
            message: "quants list must not be empty".to_string(),
        });
    }

    let mut seen_ids = BTreeSet::new();
    for spec in &catalog.quants {
        validate_single_quant_spec(spec, &mut seen_ids)?;
    }
    Ok(())
}

/// Validates one [`QuantSpec`] entry, enforcing `includes_scales` single-counting invariants.
///
/// Accepts `spec: &QuantSpec` and `seen_ids: &mut BTreeSet<String>`. Returns `Ok(())` when valid.
/// Returns [`CalcError::InvalidQuantSpec`] on duplicate ID, out-of-range bits, or double-counted scales.
fn validate_single_quant_spec(
    spec: &QuantSpec,
    seen_ids: &mut BTreeSet<String>,
) -> Result<(), CalcError> {
    let id = spec.quant_id.trim();
    if id.is_empty() {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: "<empty>".to_string(),
            detail: "quant_id must not be empty".to_string(),
        });
    }
    if !seen_ids.insert(id.to_ascii_lowercase()) {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "duplicate quant_id".to_string(),
        });
    }
    if spec.display_name.trim().is_empty() {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "display_name must not be empty".to_string(),
        });
    }
    if !spec.effective_bits_per_weight.is_finite()
        || spec.effective_bits_per_weight <= 0.0
        || spec.effective_bits_per_weight > 64.0
    {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "effective_bits_per_weight must be finite and in (0.0, 64.0]".to_string(),
        });
    }
    if !spec.external_scale_overhead_fraction.is_finite()
        || spec.external_scale_overhead_fraction < 0.0
        || spec.external_scale_overhead_fraction > 1.0
    {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "external_scale_overhead_fraction must be finite and in [0.0, 1.0]".to_string(),
        });
    }
    if spec.includes_scales && spec.external_scale_overhead_fraction != 0.0 {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "external_scale_overhead_fraction must be 0.0 when includes_scales is true"
                .to_string(),
        });
    }
    if let Some(keep_bf16) = spec.unquantized_keep_bf16_fraction
        && (!keep_bf16.is_finite() || !(0.0..=1.0).contains(&keep_bf16))
    {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "unquantized_keep_bf16_fraction must be finite and in [0.0, 1.0]".to_string(),
        });
    }
    if spec.trade_off_note.trim().is_empty() {
        return Err(CalcError::InvalidQuantSpec {
            quant_id: id.to_string(),
            detail: "trade_off_note must not be empty".to_string(),
        });
    }
    Ok(())
}

/// Validates schema version and single-run provenance/metric invariants for calibration receipts.
///
/// Accepts `registry: &CalibrationReceiptRegistry`. Returns `Ok(())` when `schema_version == 1`
/// and every receipt (if any) satisfies uniqueness, required provenance, and positive metric checks.
/// Returns [`CalcError`] on any schema or single-run invariant violation.
pub fn validate_receipt_registry(registry: &CalibrationReceiptRegistry) -> Result<(), CalcError> {
    if registry.schema_version != REGISTRY_SCHEMA_VERSION {
        return Err(CalcError::UnsupportedSchemaVersion {
            registry: "calibration_receipts",
            expected: REGISTRY_SCHEMA_VERSION,
            found: registry.schema_version,
        });
    }

    let mut seen_ids = BTreeSet::new();
    for receipt in &registry.receipts {
        validate_single_receipt(receipt, &mut seen_ids)?;
    }
    Ok(())
}

/// Validates one [`CalibrationReceipt`] against single-run provenance and positive metric rules.
///
/// Accepts `receipt: &CalibrationReceipt` and `seen_ids: &mut BTreeSet<String>`.
/// Enforces unique non-empty IDs, single-run provenance (`pp_run_id` and `tg_run_id`, when present,
/// must be non-blank and equal to `run_id`), required metric definitions (including
/// `metric_definitions.ttvt_definition` whenever `ttvt_ms` is populated), positive token/concurrency
/// bounds, and finite positive metrics with `ttvt_ms >= ttft_ms`.
/// Returns `Ok(())` when valid and unique. Returns [`CalcError::MissingReceiptField`],
/// [`CalcError::DuplicateReceiptId`], or [`CalcError::InvalidReceiptMetric`] on violation.
fn validate_single_receipt(
    receipt: &CalibrationReceipt,
    seen_ids: &mut BTreeSet<String>,
) -> Result<(), CalcError> {
    let id = receipt.receipt_id.trim();
    if id.is_empty() {
        return Err(CalcError::MissingReceiptField {
            receipt_id: "<empty>".to_string(),
            field: "receipt_id",
        });
    }
    if !seen_ids.insert(id.to_string()) {
        return Err(CalcError::DuplicateReceiptId {
            receipt_id: id.to_string(),
        });
    }

    require_non_empty_receipt_field(id, "source_ref", &receipt.source_ref)?;
    require_non_empty_receipt_field(id, "run_id", &receipt.run_id)?;
    let canonical_run_id = receipt.run_id.trim();
    if let Some(pp_run_id) = receipt.pp_run_id.as_deref() {
        let trimmed = pp_run_id.trim();
        if trimmed.is_empty() || trimmed != canonical_run_id {
            return Err(CalcError::InvalidReceiptMetric {
                receipt_id: id.to_string(),
                field: "pp_run_id",
                detail: format!(
                    "pp_run_id ('{trimmed}') must match single-run run_id ('{canonical_run_id}')"
                ),
            });
        }
    }
    if let Some(tg_run_id) = receipt.tg_run_id.as_deref() {
        let trimmed = tg_run_id.trim();
        if trimmed.is_empty() || trimmed != canonical_run_id {
            return Err(CalcError::InvalidReceiptMetric {
                receipt_id: id.to_string(),
                field: "tg_run_id",
                detail: format!(
                    "tg_run_id ('{trimmed}') must match single-run run_id ('{canonical_run_id}')"
                ),
            });
        }
    }
    require_non_empty_receipt_field(id, "host_profile_id", &receipt.host_profile_id)?;
    require_non_empty_receipt_field(id, "engine", &receipt.engine)?;
    require_non_empty_receipt_field(id, "engine_version", &receipt.engine_version)?;
    require_non_empty_receipt_field(id, "model_family", &receipt.model_family)?;
    require_non_empty_receipt_field(id, "quant", &receipt.quant)?;
    require_non_empty_receipt_field(
        id,
        "metric_definitions.ttft_definition",
        &receipt.metric_definitions.ttft_definition,
    )?;
    if receipt.ttvt_ms.is_some()
        && receipt
            .metric_definitions
            .ttvt_definition
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
    {
        return Err(CalcError::MissingReceiptField {
            receipt_id: id.to_string(),
            field: "metric_definitions.ttvt_definition",
        });
    }

    if receipt.prompt_tokens < 1 {
        return Err(CalcError::InvalidReceiptMetric {
            receipt_id: id.to_string(),
            field: "prompt_tokens",
            detail: "must be >= 1".to_string(),
        });
    }
    if receipt.gen_tokens < 1 {
        return Err(CalcError::InvalidReceiptMetric {
            receipt_id: id.to_string(),
            field: "gen_tokens",
            detail: "must be >= 1".to_string(),
        });
    }
    if receipt.concurrency < 1 {
        return Err(CalcError::InvalidReceiptMetric {
            receipt_id: id.to_string(),
            field: "concurrency",
            detail: "must be >= 1".to_string(),
        });
    }

    validate_positive_receipt_metric(id, "pp_tok_s", receipt.pp_tok_s)?;
    validate_positive_receipt_metric(id, "tg_tok_s", receipt.tg_tok_s)?;
    validate_opt_positive_receipt_metric(id, "ttft_ms", receipt.ttft_ms)?;
    validate_opt_positive_receipt_metric(id, "ttvt_ms", receipt.ttvt_ms)?;
    validate_opt_positive_receipt_metric(id, "startup_peak_mib", receipt.startup_peak_mib)?;
    validate_opt_positive_receipt_metric(id, "serving_peak_mib", receipt.serving_peak_mib)?;

    if let (Some(ttft), Some(ttvt)) = (receipt.ttft_ms, receipt.ttvt_ms)
        && ttvt < ttft
    {
        return Err(CalcError::InvalidReceiptMetric {
            receipt_id: id.to_string(),
            field: "ttvt_ms",
            detail: format!("ttvt_ms ({ttvt}) must be >= ttft_ms ({ttft})"),
        });
    }

    Ok(())
}

/// Ensures one string provenance field on a calibration receipt is non-blank.
///
/// Accepts `receipt_id: &str`, `field: &'static str`, and `value: &str`.
/// Returns `Ok(())` when `value.trim()` is non-empty, or [`CalcError::MissingReceiptField`].
fn require_non_empty_receipt_field(
    receipt_id: &str,
    field: &'static str,
    value: &str,
) -> Result<(), CalcError> {
    if value.trim().is_empty() {
        return Err(CalcError::MissingReceiptField {
            receipt_id: receipt_id.to_string(),
            field,
        });
    }
    Ok(())
}

/// Ensures one required numeric calibration metric is finite and strictly positive.
///
/// Accepts `receipt_id: &str`, `field: &'static str`, and `value: f64`.
/// Returns `Ok(())` when `value.is_finite() && value > 0.0`, or [`CalcError::InvalidReceiptMetric`].
fn validate_positive_receipt_metric(
    receipt_id: &str,
    field: &'static str,
    value: f64,
) -> Result<(), CalcError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(CalcError::InvalidReceiptMetric {
            receipt_id: receipt_id.to_string(),
            field,
            detail: "must be finite and > 0.0".to_string(),
        });
    }
    Ok(())
}

/// Ensures one optional numeric calibration metric is finite and strictly positive when present.
///
/// Accepts `receipt_id: &str`, `field: &'static str`, and `value: Option<f64>`.
/// Returns `Ok(())` when absent or valid, or [`CalcError::InvalidReceiptMetric`].
fn validate_opt_positive_receipt_metric(
    receipt_id: &str,
    field: &'static str,
    value: Option<f64>,
) -> Result<(), CalcError> {
    if let Some(v) = value {
        validate_positive_receipt_metric(receipt_id, field, v)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ArchitectureKind, CacheState, DecodeScope, ReceiptMetricDefinitions};

    /// Constructs one valid synthetic [`CalibrationReceipt`] for invariant unit tests.
    ///
    /// Accepts `receipt_id: &str`. Returns a complete, schema-valid [`CalibrationReceipt`].
    /// Cannot fail.
    fn valid_sample_receipt(receipt_id: &str) -> CalibrationReceipt {
        CalibrationReceipt {
            receipt_id: receipt_id.to_string(),
            source_ref: "bench/2026-12-09/run-001.json".to_string(),
            run_id: "run-20261209-001".to_string(),
            pp_run_id: None,
            tg_run_id: None,
            host_profile_id: "psychedervish".to_string(),
            engine: "llamacpp".to_string(),
            engine_version: "b5000".to_string(),
            model_family: "qwen3".to_string(),
            architecture_kind: ArchitectureKind::FullAttention,
            quant: "Q4_K_M".to_string(),
            effective_flags: vec!["--kv-unified".to_string(), "-ctk q8_0".to_string()],
            prompt_tokens: 4096,
            gen_tokens: 512,
            concurrency: 1,
            cache_state: CacheState::Cold,
            metric_definitions: ReceiptMetricDefinitions {
                decode_scope: DecodeScope::PerSequence,
                ttft_definition: "prompt_eval_ms + first_token_decode_ms".to_string(),
                ttvt_definition: Some("ttft_ms + thinking_eval_ms".to_string()),
            },
            pp_tok_s: 610.5,
            tg_tok_s: 42.3,
            ttft_ms: Some(6720.0),
            ttvt_ms: Some(12500.0),
            startup_peak_mib: Some(21500.0),
            serving_peak_mib: Some(20900.0),
        }
    }

    #[test]
    /// Verifies all embedded registries parse, validate, stay under 512 KiB, and expose expected presets.
    ///
    /// Accepts no arguments. Returns `()` after asserting profiles, quants, receipts, and size cap.
    /// Panics if any embedded registry fails validation or exceeds size bounds.
    fn embedded_registries_parse_validate_and_respect_size_budget() {
        assert!(
            embedded_registry_total_bytes() <= MAX_EMBEDDED_REGISTRY_BYTES,
            "embedded JSON exceeded 512 KiB budget: {} bytes",
            embedded_registry_total_bytes()
        );

        let hosts = load_embedded_hardware_profiles().expect("embedded hardware profiles valid");
        for expected in [
            "psychedervish",
            "glytchbot-1",
            "glytchbot-tp2",
            "glytchflow",
            "mac-m3-16g",
            "mac-m4-24g",
            "mac-studio-m2-ultra-192g",
            "rtx-4060-8g",
            "rtx-3090-24g",
            "rtx-4090-24g",
            "rtx-5090-32g",
        ] {
            assert!(
                hosts.find(expected).is_some(),
                "missing expected host profile: {expected}"
            );
        }

        let tp2 = hosts.find("glytchbot-tp2").expect("glytchbot-tp2 present");
        assert_eq!(tp2.gpu_rank_count(), 2);
        assert_eq!(tp2.interconnect_bw_gb_s, Some(14.81));
        assert!(tp2.supports_hw_quant("NVFP4"));
        assert!(tp2.supports_hw_quant("FP8"));

        let quants = load_embedded_quant_catalog().expect("embedded quant catalog valid");
        for expected in [
            "BF16", "F16", "FP8", "NVFP4", "MXFP4", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0",
            "IQ4_XS", "Q3_K_M", "Q2_0", "PQ2_0", "Q1_0",
        ] {
            let spec = quants
                .find(expected)
                .unwrap_or_else(|| panic!("missing expected quant: {expected}"));
            let note_lower = spec.trade_off_note.to_ascii_lowercase();
            assert!(
                !note_lower.contains("lossless") && !note_lower.contains("sweet spot"),
                "hype slogan leaked in quant note for {expected}: {}",
                spec.trade_off_note
            );
        }

        let receipts =
            load_embedded_calibration_receipts().expect("embedded calibration receipts valid");
        assert_eq!(receipts.schema_version, REGISTRY_SCHEMA_VERSION);
        assert!(
            receipts.receipts.is_empty(),
            "Milestone 1 embedded calibration_receipts.json must remain empty until VS0 promotion"
        );
    }

    #[test]
    /// Verifies `validate_receipt_registry` accepts valid single-run receipts and rejects violations.
    ///
    /// Accepts no arguments. Returns `()` after testing valid, duplicate, blank-run-id,
    /// blank-source-ref, non-positive throughput, invalid concurrency, and inverted latency cases.
    /// Panics if any invariant fails to trigger.
    fn calibration_receipt_invariants_reject_malformed_and_duplicate_entries() {
        let valid_registry = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![valid_sample_receipt("rcpt-001")],
        };
        assert!(validate_receipt_registry(&valid_registry).is_ok());

        let bad_version = CalibrationReceiptRegistry {
            schema_version: 2,
            receipts: vec![],
        };
        assert!(matches!(
            validate_receipt_registry(&bad_version),
            Err(CalcError::UnsupportedSchemaVersion {
                registry: "calibration_receipts",
                expected: 1,
                found: 2
            })
        ));

        let dup_registry = CalibrationReceiptRegistry {
            schema_version: 1,
            receipts: vec![
                valid_sample_receipt("rcpt-dup"),
                valid_sample_receipt("rcpt-dup"),
            ],
        };
        assert!(matches!(
            validate_receipt_registry(&dup_registry),
            Err(CalcError::DuplicateReceiptId { .. })
        ));

        let mut missing_run = valid_sample_receipt("rcpt-no-run");
        missing_run.run_id = "   ".to_string();
        assert!(matches!(
            validate_receipt_registry(&CalibrationReceiptRegistry {
                schema_version: 1,
                receipts: vec![missing_run],
            }),
            Err(CalcError::MissingReceiptField {
                field: "run_id",
                ..
            })
        ));

        let mut missing_source = valid_sample_receipt("rcpt-no-src");
        missing_source.source_ref.clear();
        assert!(matches!(
            validate_receipt_registry(&CalibrationReceiptRegistry {
                schema_version: 1,
                receipts: vec![missing_source],
            }),
            Err(CalcError::MissingReceiptField {
                field: "source_ref",
                ..
            })
        ));

        let mut zero_tg = valid_sample_receipt("rcpt-zero-tg");
        zero_tg.tg_tok_s = 0.0;
        assert!(matches!(
            validate_receipt_registry(&CalibrationReceiptRegistry {
                schema_version: 1,
                receipts: vec![zero_tg],
            }),
            Err(CalcError::InvalidReceiptMetric {
                field: "tg_tok_s",
                ..
            })
        ));

        let mut nan_pp = valid_sample_receipt("rcpt-nan-pp");
        nan_pp.pp_tok_s = f64::NAN;
        assert!(matches!(
            validate_receipt_registry(&CalibrationReceiptRegistry {
                schema_version: 1,
                receipts: vec![nan_pp],
            }),
            Err(CalcError::InvalidReceiptMetric {
                field: "pp_tok_s",
                ..
            })
        ));

        let mut zero_concurrency = valid_sample_receipt("rcpt-zero-q");
        zero_concurrency.concurrency = 0;
        assert!(matches!(
            validate_receipt_registry(&CalibrationReceiptRegistry {
                schema_version: 1,
                receipts: vec![zero_concurrency],
            }),
            Err(CalcError::InvalidReceiptMetric {
                field: "concurrency",
                ..
            })
        ));

        let mut bad_ttvt = valid_sample_receipt("rcpt-bad-ttvt");
        bad_ttvt.ttft_ms = Some(500.0);
        bad_ttvt.ttvt_ms = Some(400.0);
        assert!(matches!(
            validate_receipt_registry(&CalibrationReceiptRegistry {
                schema_version: 1,
                receipts: vec![bad_ttvt],
            }),
            Err(CalcError::InvalidReceiptMetric {
                field: "ttvt_ms",
                ..
            })
        ));
    }

    #[test]
    /// Verifies `validate_quant_catalog` rejects double-counted scales (`includes_scales: true` with overhead > 0).
    ///
    /// Accepts no arguments. Returns `()` after asserting rejection of scale double-counting.
    /// Panics if invalid catalog is accepted.
    fn quant_catalog_rejects_scale_double_counting() {
        let mut catalog = load_embedded_quant_catalog().expect("embedded catalog valid");
        catalog.quants[0].includes_scales = true;
        catalog.quants[0].external_scale_overhead_fraction = 0.05;
        assert!(matches!(
            validate_quant_catalog(&catalog),
            Err(CalcError::InvalidQuantSpec { .. })
        ));
    }

    #[test]
    /// Verifies `validate_hardware_profiles` rejects inverted sustained/peak bandwidth and oversized working sets.
    ///
    /// Accepts no arguments. Returns `()` after asserting validation rejections. Panics if accepted.
    fn hardware_profiles_reject_inverted_bandwidth_and_working_set_overflow() {
        let bad_bw_json = r#"{
            "schema_version": 1,
            "profiles": [{
                "profile_id": "bad-bw",
                "display_name": "Bad BW",
                "memory_topology": {
                    "kind": "unified",
                    "total_bytes": 17179869184,
                    "gpu_working_set_bytes": 12884901888,
                    "sustained_bw_gb_s": 300.0,
                    "peak_bw_gb_s": 250.0
                },
                "interconnect_bw_gb_s": null,
                "interconnect_latency_us": null,
                "nvme_read_gb_s": null,
                "compute_ceilings": {},
                "supported_hw_quants": [],
                "free_disk_bytes": null,
                "probe_confidence": "declarative_preset",
                "notes": []
            }]
        }"#;
        assert!(matches!(
            parse_hardware_profiles_json(bad_bw_json),
            Err(CalcError::InvalidHardwareProfile { .. })
        ));

        let bad_ws_json = r#"{
            "schema_version": 1,
            "profiles": [{
                "profile_id": "bad-ws",
                "display_name": "Bad Working Set",
                "memory_topology": {
                    "kind": "unified",
                    "total_bytes": 1000,
                    "gpu_working_set_bytes": 2000,
                    "sustained_bw_gb_s": 100.0,
                    "peak_bw_gb_s": 120.0
                },
                "interconnect_bw_gb_s": null,
                "interconnect_latency_us": null,
                "nvme_read_gb_s": null,
                "compute_ceilings": {},
                "supported_hw_quants": [],
                "free_disk_bytes": null,
                "probe_confidence": "declarative_preset",
                "notes": []
            }]
        }"#;
        assert!(matches!(
            parse_hardware_profiles_json(bad_ws_json),
            Err(CalcError::InvalidHardwareProfile { .. })
        ));
    }

    #[test]
    /// Verifies JSON parse errors report the specific registry name cleanly.
    ///
    /// Accepts no arguments. Returns `()` after asserting `InvalidRegistryJson` error variants.
    /// Panics on mismatch.
    fn malformed_json_reports_registry_name() {
        assert!(matches!(
            parse_calibration_receipts_json("{not valid json"),
            Err(CalcError::InvalidRegistryJson {
                registry: "calibration_receipts",
                ..
            })
        ));
    }
}
