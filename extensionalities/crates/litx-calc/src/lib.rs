//! Module: glassbox-calc pure-Rust local LLM inference calculator library.
//! File: lib.rs.
//! Responsibility: Enforce unsafe-free compilation and expose domain errors, types, registries, normalization, variants, allocator, and forecaster APIs.

#![forbid(unsafe_code)]

pub mod allocator;
pub mod error;
pub mod forecaster;
pub mod normalize;
pub mod registry;
pub mod types;
pub mod variants;

pub use allocator::{
    KV_BLOCK_TOKENS, PlacementInput, evaluate_placement, forward_kv_bytes,
    invert_context_piecewise, layer_kv_bytes_per_token, layer_recurrent_state_bytes,
};
pub use error::CalcError;
pub use forecaster::{
    ForecastInput, ReportRequest, active_decode_weight_bytes, build_projection_report,
    forecast_speed, moe_expected_unique_experts,
};
pub use normalize::{
    NormalizeConfigRequest, RawGgufInput, normalize_from_gguf, normalize_from_hf_config,
};
pub use registry::{
    EMBEDDED_CALIBRATION_RECEIPTS_JSON, EMBEDDED_HARDWARE_PROFILES_JSON,
    EMBEDDED_QUANT_CATALOG_JSON, MAX_EMBEDDED_REGISTRY_BYTES, embedded_registry_total_bytes,
    load_embedded_calibration_receipts, load_embedded_hardware_profiles,
    load_embedded_quant_catalog, parse_calibration_receipts_json, parse_hardware_profiles_json,
    parse_quant_catalog_json, validate_hardware_profiles, validate_quant_catalog,
    validate_receipt_registry,
};
pub use types::{
    AllocatorModel, ArchitectureKind, ArtifactFormat, AttentionKind, AuxiliaryArtifact, CacheState,
    CalibrationReceipt, CalibrationReceiptRegistry, ComputeCeilings, DecodeScope, EvidenceSource,
    FfnKind, GeometryCompleteness, GpuRank, HardwareProfile, HardwareProfileRegistry, KernelRegime,
    KvQuantFormat, LayerGeometry, MemoryTopology, ModelGeometry, ObservedArtifact,
    PROJECTION_REPORT_SCHEMA_VERSION, PlacementPlan, PoolBudget, PoolKind, ProbeConfidence,
    ProjectionReport, ProjectionRow, QuantCatalog, QuantSpec, REGISTRY_SCHEMA_VERSION,
    ReceiptMetricDefinitions, RowOrigin, SetupSummary, SpeedForecast, SpeedRange,
    TaskDurationEstimate, TaskProfile, Verdict, WorkloadSpec,
};
pub use variants::{
    CandidateVariant, GroupedArtifacts, RawFileEntry, build_candidate_variants,
    estimate_projected_weight_bytes, group_file_tree, infer_quant_id_from_filename,
    quant_id_from_gguf_file_type, select_recommended_row,
};
