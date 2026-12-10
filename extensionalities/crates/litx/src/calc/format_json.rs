//! Module: glassbox-cli inference calculator JSON presenter.
//! File: format_json.rs.
//! Responsibility: Serialize ProjectionReport v1 contracts deterministically into a single JSON document.

use glassbox_calc::{PROJECTION_REPORT_SCHEMA_VERSION, ProjectionReport};

/// Renders a [`ProjectionReport`] as a single pretty-printed deterministic JSON v1 document.
///
/// Accepts `report: &ProjectionReport`. Always emits a single JSON object with
/// `schema_version == 1` regardless of verbosity flags. Returns the formatted JSON string on
/// success, or [`serde_json::Error`] if serialization fails (for example, on non-finite float
/// values in the report).
pub fn render_projection_json(report: &ProjectionReport) -> Result<String, serde_json::Error> {
    if report.schema_version == PROJECTION_REPORT_SCHEMA_VERSION {
        serde_json::to_string_pretty(report)
    } else {
        let mut normalized = report.clone();
        normalized.schema_version = PROJECTION_REPORT_SCHEMA_VERSION;
        serde_json::to_string_pretty(&normalized)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glassbox_calc::{
        AllocatorModel, AttentionKind, ComputeCeilings, EvidenceSource, FfnKind,
        GeometryCompleteness, HardwareProfile, KvQuantFormat, LayerGeometry, MemoryTopology,
        ModelGeometry, PlacementPlan, PoolBudget, PoolKind, ProbeConfidence, ProjectionRow,
        RowOrigin, SetupSummary, SpeedForecast, SpeedRange, TaskDurationEstimate, TaskProfile,
        Verdict, WorkloadSpec,
    };

    /// Builds a minimal deterministic [`ProjectionReport`] fixture for JSON serialization tests.
    ///
    /// Accepts `unknown_speed: bool` to toggle between populated speed ranges and `null` speed
    /// fields with an `unknown_reason`. Returns a schema-v1 [`ProjectionReport`]. Cannot fail.
    fn sample_report(unknown_speed: bool) -> ProjectionReport {
        let model = ModelGeometry {
            display_name: "Qwen2.5-32B-Instruct".to_string(),
            source_ref: "Qwen/Qwen2.5-32B-Instruct".to_string(),
            architecture_family: "qwen2".to_string(),
            is_reasoning_model: Some(false),
            reasoning_evidence: None,
            total_params: 32_763_876_352,
            active_params: None,
            embedding_params: Some(778_240_000),
            hidden_size: 5120,
            vocab_size: Some(152_064),
            vision_or_aux_bytes: 0,
            layers: vec![LayerGeometry {
                layer_index: 0,
                attention: AttentionKind::FullGqa {
                    num_kv_heads: 8,
                    head_dim_k: 128,
                    head_dim_v: 128,
                },
                ffn: FfnKind::Dense,
            }],
            max_position_embeddings: 131_072,
            fit_completeness: GeometryCompleteness::Exact,
            speed_completeness: GeometryCompleteness::Exact,
            assumptions: Vec::new(),
            observed_artifacts: Vec::new(),
            auxiliary_artifacts: Vec::new(),
        };

        let hardware = HardwareProfile {
            profile_id: "test-unified".to_string(),
            display_name: "Test Unified 64 GB".to_string(),
            memory_topology: MemoryTopology::Unified {
                total_bytes: 64 * 1024 * 1024 * 1024,
                gpu_working_set_bytes: 48 * 1024 * 1024 * 1024,
                sustained_bw_gb_s: Some(320.0),
                peak_bw_gb_s: Some(400.0),
            },
            interconnect_bw_gb_s: None,
            interconnect_latency_us: None,
            nvme_read_gb_s: Some(5.0),
            compute_ceilings: ComputeCeilings::default(),
            supported_hw_quants: vec!["FP8".to_string()],
            free_disk_bytes: Some(200 * 1024 * 1024 * 1024),
            probe_confidence: ProbeConfidence::DeclarativePreset,
            notes: Vec::new(),
        };

        let setup = SetupSummary {
            primary_allocator: AllocatorModel::LlamaCppUnified,
            compare_engines: false,
            workload: WorkloadSpec {
                target_ctx: 32_768,
                concurrency: 1,
                kv_quant: KvQuantFormat::Q8_0,
                task_profile: TaskProfile::StandardChat,
                ..WorkloadSpec::default()
            },
            effective_ctx: 32_768,
            ctx_capped_to_model_max: false,
        };

        let pool = PoolBudget {
            pool_id: "unified".to_string(),
            kind: PoolKind::Unified,
            capacity_bytes: 64 * 1024 * 1024 * 1024,
            usable_bytes: 48 * 1024 * 1024 * 1024,
            weights_bytes: 20 * 1024 * 1024 * 1024,
            aux_bytes: 0,
            replicated_tensor_bytes: 0,
            kv_cache_bytes: 2 * 1024 * 1024 * 1024,
            recurrent_state_bytes: 0,
            runtime_overhead_bytes: 512 * 1024 * 1024,
            compute_scratch_bytes: 512 * 1024 * 1024,
            graph_bytes: 0,
            comm_bytes: 0,
            load_scratch_bytes: 256 * 1024 * 1024,
            mmap_duplication_bytes: 0,
            capture_scratch_bytes: 0,
            serving_peak_bytes: 23 * 1024 * 1024 * 1024,
            startup_peak_bytes: 23 * 1024 * 1024 * 1024,
            binding_peak_bytes: 23 * 1024 * 1024 * 1024,
            headroom_bytes: 25 * 1024 * 1024 * 1024,
            mapped_bytes: Some(20 * 1024 * 1024 * 1024),
            physical_resident_bytes: Some(23 * 1024 * 1024 * 1024),
            gpu_visible_bytes: Some(23 * 1024 * 1024 * 1024),
        };

        let placement = PlacementPlan {
            allocator: AllocatorModel::LlamaCppUnified,
            verdict: Verdict::Fits,
            tight_margin_bytes: 4 * 1024 * 1024 * 1024,
            gpu_pools: Vec::new(),
            unified_pool: Some(pool),
            host_ram: None,
            gpu_layers_offloaded: 1,
            total_layers: 1,
            alpha_gpu: 1.0,
            max_single_request_ctx: 65_536,
            guaranteed_ctx_at_concurrency: 65_536,
            kv_bytes_per_token_full: 65_536,
            recurrent_state_per_seq_bytes: 0,
            nvme_disk_footprint_bytes: 20 * 1024 * 1024 * 1024,
            nvme_inference_fetch_bytes_per_step: 0,
            binding_pool_id: "unified".to_string(),
            headroom_bytes: 25 * 1024 * 1024 * 1024,
            notes: Vec::new(),
        };

        let speed = if unknown_speed {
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
                task_duration_unavailable_reason: Some(
                    "Estimated speed unavailable for this hardware profile.".to_string(),
                ),
                evidence_source: EvidenceSource::UnknownBandwidth,
                receipt_ids: Vec::new(),
                regime_bounds_used: Vec::new(),
                unknown_reason: Some("Host memory bandwidth could not be determined.".to_string()),
            }
        } else {
            SpeedForecast {
                theoretical_per_seq_tok_s: Some(68.0),
                theoretical_aggregate_tok_s: Some(68.0),
                theoretical_prefill_tok_s: Some(420.0),
                estimated_per_seq_tok_s: Some(SpeedRange {
                    low_tok_s: 35.0,
                    high_tok_s: 48.0,
                }),
                estimated_aggregate_tok_s: Some(SpeedRange {
                    low_tok_s: 35.0,
                    high_tok_s: 48.0,
                }),
                estimated_prefill_tok_s: Some(SpeedRange {
                    low_tok_s: 260.0,
                    high_tok_s: 340.0,
                }),
                ttft_ms: Some(1800.0),
                ttvt_ms: None,
                task_duration: Some(TaskDurationEstimate {
                    minutes_low: 15.0,
                    minutes_high: 21.0,
                    input_tokens: 8_192,
                    output_tokens: 4_096,
                    thinking_tokens: None,
                    visible_tokens: None,
                    includes_thinking: false,
                }),
                task_duration_unavailable_reason: None,
                evidence_source: EvidenceSource::RegimeEstimated,
                receipt_ids: Vec::new(),
                regime_bounds_used: vec!["gpu_bandwidth_sustained".to_string()],
                unknown_reason: None,
            }
        };

        let row = ProjectionRow {
            row_id: "proj:q4_k_m".to_string(),
            display_label: "Q4_K_M (projected)".to_string(),
            origin: RowOrigin::Projected,
            quant_id: "Q4_K_M".to_string(),
            artifact_id: None,
            download_bytes: 20 * 1024 * 1024 * 1024,
            disk_fits: Some(true),
            placement,
            speed,
            trade_off_note: "4-bit K-quant projection.".to_string(),
            warnings: Vec::new(),
        };

        ProjectionReport::new(
            model,
            hardware,
            setup,
            vec![row],
            Some("proj:q4_k_m".to_string()),
            Vec::new(),
        )
    }

    #[test]
    /// Verifies `render_projection_json` emits a single deterministic v1 JSON object with all required fields.
    ///
    /// Accepts no arguments. Returns `()` after asserting top-level keys, integral fields,
    /// deterministic serialization, and round-trip equality. Panics on mismatch.
    fn render_projection_json_emits_schema_v1_contract() {
        let report = sample_report(false);
        let first = render_projection_json(&report).expect("serialization succeeds");
        let second = render_projection_json(&report).expect("deterministic serialization succeeds");
        assert_eq!(first, second);

        let value: serde_json::Value = serde_json::from_str(&first).expect("valid single JSON doc");
        let obj = value.as_object().expect("top-level JSON object");
        for key in [
            "schema_version",
            "model",
            "hardware",
            "setup",
            "rows",
            "recommended_row_id",
            "warnings",
        ] {
            assert!(
                obj.contains_key(key),
                "missing required top-level key {key}"
            );
        }
        assert_eq!(value["schema_version"], serde_json::json!(1));
        assert_eq!(
            value["rows"][0]["download_bytes"],
            serde_json::json!(20_u64 * 1024 * 1024 * 1024)
        );
        assert_eq!(value["setup"]["effective_ctx"], serde_json::json!(32_768));
        assert!(
            value["rows"][0]["speed"]
                .as_object()
                .expect("speed JSON object")
                .contains_key("task_duration_unavailable_reason")
        );
        assert!(value["rows"][0]["speed"]["task_duration_unavailable_reason"].is_null());

        let round_trip: ProjectionReport =
            serde_json::from_str(&first).expect("round-trip deserialization succeeds");
        assert_eq!(round_trip, report);
    }

    #[test]
    /// Verifies unknown speed serializes as `null` alongside `unknown_reason` and enforces `schema_version == 1`.
    ///
    /// Accepts no arguments. Returns `()` after checking null speed fields and schema pinning.
    /// Panics on mismatch.
    fn render_projection_json_handles_unknown_speed_and_pins_schema_version() {
        let mut report = sample_report(true);
        report.schema_version = 99;
        let json = render_projection_json(&report).expect("serialization succeeds");
        let value: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");

        assert_eq!(value["schema_version"], serde_json::json!(1));
        assert!(value["rows"][0]["speed"]["estimated_per_seq_tok_s"].is_null());
        assert!(value["rows"][0]["speed"]["theoretical_per_seq_tok_s"].is_null());
        assert_eq!(
            value["rows"][0]["speed"]["unknown_reason"],
            serde_json::json!("Host memory bandwidth could not be determined.")
        );
        assert_eq!(
            value["rows"][0]["speed"]["task_duration_unavailable_reason"],
            serde_json::json!("Estimated speed unavailable for this hardware profile.")
        );
    }

    #[test]
    /// Verifies `task_duration_unavailable_reason` serializes cleanly when context limits omit task duration.
    ///
    /// Accepts no arguments. Returns `()` after asserting schema v1 pinning, null `task_duration`,
    /// non-null plain-English `task_duration_unavailable_reason`, deterministic output, and
    /// round-trip equality. Panics on mismatch.
    fn render_projection_json_serializes_task_duration_unavailable_reason() {
        let mut report = sample_report(false);
        let reason =
            "Reference reasoning task (46080 tokens) exceeds supported chat length (40960 tokens).";
        report.model.is_reasoning_model = Some(true);
        report.model.max_position_embeddings = 40_960;
        report.setup.workload.task_profile = TaskProfile::Reasoning;
        report.setup.effective_ctx = 40_960;
        report.setup.ctx_capped_to_model_max = true;
        report.rows[0].placement.max_single_request_ctx = 40_960;
        report.rows[0].placement.guaranteed_ctx_at_concurrency = 40_960;
        report.rows[0].speed.task_duration = None;
        report.rows[0].speed.task_duration_unavailable_reason = Some(reason.to_string());

        let first = render_projection_json(&report).expect("serialization succeeds");
        let second = render_projection_json(&report).expect("deterministic serialization succeeds");
        assert_eq!(first, second);

        let value: serde_json::Value = serde_json::from_str(&first).expect("valid single JSON doc");
        assert_eq!(value["schema_version"], serde_json::json!(1));
        assert!(value["rows"][0]["speed"]["task_duration"].is_null());
        assert_eq!(
            value["rows"][0]["speed"]["task_duration_unavailable_reason"],
            serde_json::json!(reason)
        );

        let round_trip: ProjectionReport =
            serde_json::from_str(&first).expect("round-trip deserialization succeeds");
        assert_eq!(round_trip, report);
    }
}
