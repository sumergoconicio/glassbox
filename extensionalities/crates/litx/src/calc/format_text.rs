//! Module: glassbox-cli inference calculator text presenter and Jargon Firewall.
//! File: format_text.rs.
//! Responsibility: Render 99-column jargon-firewalled projection tables, optional verbose engineering appendices, and firewall violation scans.

use glassbox_calc::{
    AllocatorModel, ArchitectureKind, EvidenceSource, HardwareProfile, MemoryTopology,
    ModelGeometry, ObservedArtifact, PlacementPlan, PoolBudget, PoolKind, ProbeConfidence,
    ProjectionReport, ProjectionRow, RowOrigin, SpeedForecast, SpeedRange, TaskDurationEstimate,
    TaskProfile, Verdict,
};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

/// Maximum permitted display width for any line in default (`--format text`) output.
#[cfg(test)]
pub const MAX_DEFAULT_LINE_WIDTH: usize = 100;

/// Fixed table width in display columns (`24 + 8 + 24 + 11 + 16 + 11 + 5` gaps = `99`).
const TABLE_WIDTH: usize = 99;

/// Indentation prefix applied to wrapped header and footer continuation lines.
const CONTINUATION_INDENT: &str = "  ";

/// Fixed display widths for the 6 projection table columns.
const COLUMN_WIDTHS: [usize; 6] = [24, 8, 24, 11, 16, 11];

/// Plain user-facing column headers for the 6-column projection table.
const COLUMN_HEADERS: [&str; 6] = [
    "Version",
    "Download",
    "Fit",
    "Chat Length",
    "Estimated",
    "Theoretical",
];

/// Binary kibibyte constant in bytes.
const KIB: f64 = 1024.0;
/// Binary mebibyte constant in bytes.
const MIB: f64 = 1024.0 * 1024.0;
/// Binary gibibyte constant in bytes.
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
/// Binary tebibyte constant in bytes.
const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;

/// Internal domain tokens prohibited from appearing in formatter-owned default text output.
pub const JARGON_FIREWALL_DENYLIST: &[&str] = &[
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

/// Renders a [`ProjectionReport`] as 99-column jargon-firewalled text with an optional `--verbose` appendix.
///
/// Accepts `report: &ProjectionReport` and `verbose: bool`. Returns a deterministic multi-line
/// string whose default section strictly obeys [`MAX_DEFAULT_LINE_WIDTH`] (`<= 100` display
/// columns) and the Jargon Firewall, appending structured per-pool and receipt details only when
/// `verbose` is `true`. Cannot fail.
pub fn render_projection_text(report: &ProjectionReport, verbose: bool) -> String {
    let disambiguated_labels = build_disambiguated_row_labels(report);
    let mut lines = Vec::new();
    append_context_header(report, &mut lines);
    lines.push(String::new());
    append_projection_table(report, &disambiguated_labels, &mut lines);
    append_default_footer(report, &disambiguated_labels, &mut lines);

    if verbose {
        lines.push(String::new());
        append_verbose_appendix(report, &mut lines);
    }

    lines.join("\n")
}

/// Splits a trailing engine bracket tag (such as `" [vllm]"` or `" [MLX]"`) from a sanitized row label.
///
/// Accepts sanitized `label: &str` and `allocator: AllocatorModel`. Matches ASCII case-insensitively
/// against `" [<engine_id>]"` or `" <compact_engine_tag>"` at the end of `label` when a non-empty
/// core precedes it. Returns `(label_core, Option<trailing_tag>)`. Performs no I/O and cannot fail.
fn split_trailing_engine_tag(label: &str, allocator: AllocatorModel) -> (&str, Option<&str>) {
    let id_tag = format!(" [{}]", allocator.engine_id());
    let compact_tag = format!(" {}", compact_engine_tag(allocator));
    for candidate in [id_tag.as_str(), compact_tag.as_str()] {
        if label.len() > candidate.len() {
            let split_idx = label.len() - candidate.len();
            if label.is_char_boundary(split_idx)
                && label[split_idx..].eq_ignore_ascii_case(candidate)
            {
                let core = label[..split_idx].trim_end();
                if !core.is_empty() {
                    return (core, Some(&label[split_idx..]));
                }
            }
        }
    }
    (label, None)
}

/// Builds disambiguated display labels for observed rows whose base `display_label` collides across distinct artifacts.
///
/// Accepts `report: &ProjectionReport`. Detects collisions only when two or more **distinct**
/// `artifact_id`s among `RowOrigin::Observed` rows share the same case-insensitive base display
/// label (so evaluating one artifact across multiple engines with `--compare-engines` never
/// triggers unnecessary disambiguation). For each colliding artifact, resolves its primary
/// filename via [`sanitize_terminal_identifier`] (preserving repeated ASCII spaces so names like
/// `"Model  Q4_K_M.gguf"` and `"Model Q4_K_M.gguf"` never collapse onto each other), always
/// retains the full relative path so nested artifacts (such as `imatrix/Alternate-Q4_K_M.gguf`)
/// never lose their directory prefix, and applies a post-selection collision safety check on
/// `trim_end()` so two distinct artifacts in a group never render identically. Returns a map from
/// `row.row_id` to its disambiguated display label. Performs no I/O and cannot fail.
fn build_disambiguated_row_labels(report: &ProjectionReport) -> HashMap<&str, String> {
    let mut distinct_artifacts_by_label: HashMap<String, BTreeSet<&str>> = HashMap::new();
    for row in &report.rows {
        if row.origin != RowOrigin::Observed {
            continue;
        }
        let Some(artifact_id) = row.artifact_id.as_deref() else {
            continue;
        };
        let sanitized = sanitize_terminal_text(&row.display_label);
        let (core, _) = split_trailing_engine_tag(&sanitized, row.placement.allocator);
        distinct_artifacts_by_label
            .entry(core.to_ascii_lowercase())
            .or_default()
            .insert(artifact_id);
    }

    let observed_by_id: HashMap<&str, &ObservedArtifact> = report
        .model
        .observed_artifacts
        .iter()
        .map(|artifact| (artifact.artifact_id.as_str(), artifact))
        .collect();

    struct CollisionCandidate<'a> {
        artifact_id: &'a str,
        raw_path: &'a str,
        chosen: String,
    }

    let mut chosen_ident_by_group: HashMap<(String, &str), String> = HashMap::new();
    for (label_key, artifact_ids) in &distinct_artifacts_by_label {
        if artifact_ids.len() < 2 {
            continue;
        }

        let mut candidates: Vec<CollisionCandidate<'_>> = Vec::with_capacity(artifact_ids.len());
        for &artifact_id in artifact_ids {
            let stripped_id = artifact_id
                .strip_prefix("file:")
                .or_else(|| artifact_id.strip_prefix("local:"))
                .unwrap_or(artifact_id);
            let raw_path = observed_by_id
                .get(artifact_id)
                .and_then(|obs| obs.filenames.first())
                .map(String::as_str)
                .filter(|name| !name.is_empty())
                .unwrap_or(stripped_id);
            let sanitized_raw = sanitize_terminal_identifier(raw_path);
            let full_path = if sanitized_raw.is_empty() {
                sanitize_terminal_identifier(stripped_id)
            } else {
                sanitized_raw
            };
            // Always preserve `full_path` (nested paths retain directory segments; root files
            // already satisfy `full_path == basename`).
            candidates.push(CollisionCandidate {
                artifact_id,
                raw_path,
                chosen: full_path,
            });
        }

        // Post-selection collision safety check: distinct artifacts must never share `trim_end()`.
        // Stage 1: if any `trim_end()` collision remains (for example trailing-space-only or
        // stripped control-character differences), fall back to quoted escaped `raw_path`.
        let mut trimmed_counts: HashMap<String, usize> = HashMap::new();
        for candidate in &candidates {
            *trimmed_counts
                .entry(candidate.chosen.trim_end().to_string())
                .or_insert(0) += 1;
        }
        if trimmed_counts.values().any(|&count| count > 1) {
            for candidate in &mut candidates {
                if trimmed_counts
                    .get(candidate.chosen.trim_end())
                    .copied()
                    .unwrap_or(0)
                    > 1
                {
                    candidate.chosen = format_escaped_terminal_identifier(candidate.raw_path);
                }
            }
        }

        // Stage 2: if two distinct `artifact_id`s still collide (identical raw filenames),
        // disambiguate deterministically with quoted escaped `artifact_id`.
        trimmed_counts.clear();
        for candidate in &candidates {
            *trimmed_counts
                .entry(candidate.chosen.trim_end().to_string())
                .or_insert(0) += 1;
        }
        if trimmed_counts.values().any(|&count| count > 1) {
            for candidate in &mut candidates {
                if trimmed_counts
                    .get(candidate.chosen.trim_end())
                    .copied()
                    .unwrap_or(0)
                    > 1
                {
                    candidate.chosen = format_escaped_terminal_identifier(candidate.artifact_id);
                }
            }
        }

        for candidate in candidates {
            chosen_ident_by_group
                .insert((label_key.clone(), candidate.artifact_id), candidate.chosen);
        }
    }

    let mut disambiguated = HashMap::new();
    if chosen_ident_by_group.is_empty() {
        return disambiguated;
    }

    for row in &report.rows {
        if row.origin != RowOrigin::Observed {
            continue;
        }
        let Some(artifact_id) = row.artifact_id.as_deref() else {
            continue;
        };
        let sanitized = sanitize_terminal_text(&row.display_label);
        let (core, trailing_tag) = split_trailing_engine_tag(&sanitized, row.placement.allocator);
        let label_key = core.to_ascii_lowercase();
        let Some(ident) = chosen_ident_by_group.get(&(label_key, artifact_id)) else {
            continue;
        };
        if ident.is_empty() {
            continue;
        }

        let disambiguated_core = if core.is_empty()
            || ident
                .to_ascii_lowercase()
                .contains(&core.to_ascii_lowercase())
        {
            ident.clone()
        } else {
            format!("{core} ({ident})")
        };
        let full_label = match trailing_tag {
            Some(tag) => format!("{disambiguated_core}{tag}"),
            None => disambiguated_core,
        };
        disambiguated.insert(row.row_id.as_str(), full_label);
    }

    disambiguated
}

/// Resolves the sanitized user-facing display label for `row`, applying any collision disambiguation.
///
/// Accepts `row: &ProjectionRow` and `disambiguated_labels: &HashMap<&str, String>`. Returns the
/// disambiguated label when `row.row_id` participates in an observed label collision, or the
/// sanitized `row.display_label` otherwise. Performs no I/O and cannot fail.
fn display_label_for_row(
    row: &ProjectionRow,
    disambiguated_labels: &HashMap<&str, String>,
) -> String {
    disambiguated_labels
        .get(row.row_id.as_str())
        .cloned()
        .unwrap_or_else(|| sanitize_terminal_text(&row.display_label))
}

/// Scans default text output for Jargon Firewall violations after stripping allowed user strings.
///
/// Accepts `default_text: &str` and `allowed_user_strings: &[&str]` (user-supplied identifiers
/// such as repository IDs, local paths, display labels, or hardware names). Strips allowed
/// strings (including wrapped header and table-cell continuations) and performs a case-insensitive,
/// token-aware scan against [`JARGON_FIREWALL_DENYLIST`]. Returns matching denylist tokens in
/// deterministic order (empty when clean). Cannot fail.
pub fn find_jargon_firewall_violations(
    default_text: &str,
    allowed_user_strings: &[&str],
) -> Vec<String> {
    let scrubbed = strip_allowed_user_strings(default_text, allowed_user_strings);
    let lower = scrubbed.to_ascii_lowercase();
    let mut violations = Vec::new();

    for &banned in JARGON_FIREWALL_DENYLIST {
        let needle = banned.to_ascii_lowercase();
        if contains_identifier_token(&lower, &needle) {
            violations.push(banned.to_string());
        }
    }

    violations
}

/// Appends the 3-field neutral Context Header (`Model:`, `Hardware:`, `Setup:`) wrapped to `<= 99` cols.
///
/// Accepts `report: &ProjectionReport` and output `lines: &mut Vec<String>`. Uses space-preserving
/// [`wrap_prefixed_identifier_line`] for `Model:` so local paths with repeated spaces never lose
/// characters across wraps, and [`wrap_prefixed_line`] for `Hardware:` and `Setup:`. Cannot fail.
fn append_context_header(report: &ProjectionReport, lines: &mut Vec<String>) {
    let model_line = format_model_header(&report.model);
    let hardware_line = format_hardware_header(&report.hardware);
    let setup_line = format_setup_header(report);

    lines.extend(wrap_prefixed_identifier_line(
        &model_line,
        TABLE_WIDTH,
        CONTINUATION_INDENT,
    ));
    for raw in [hardware_line, setup_line] {
        lines.extend(wrap_prefixed_line(&raw, TABLE_WIDTH, CONTINUATION_INDENT));
    }
}

/// Formats the `Model:` context header line in plain, factual language.
///
/// Accepts `model: &ModelGeometry`. Sanitizes `display_name` with [`sanitize_terminal_text`] and
/// `source_ref` with [`sanitize_terminal_identifier`] so exact repeated ASCII spaces in local
/// paths are preserved. Returns a single logical line naming the model, source reference,
/// parameter summary, and plain architecture description. Cannot fail.
fn format_model_header(model: &ModelGeometry) -> String {
    let name = sanitize_terminal_text(&model.display_name);
    let source = sanitize_terminal_identifier(&model.source_ref);
    let identity = if name.is_empty() {
        source
    } else if source.is_empty() || name == source {
        name
    } else {
        format!("{name} ({source})")
    };

    let params = format_params_summary(model.total_params, model.active_params);
    let arch = format_plain_architecture(model);
    if model.is_reasoning_model == Some(true) {
        format!("Model: {identity} · {params} · {arch} · reasoning")
    } else {
        format!("Model: {identity} · {params} · {arch}")
    }
}

/// Formats parameter counts cleanly for the `Model:` header, showing active params for MoE models.
///
/// Accepts `total_params: u64` and `active_params: Option<u64>`. Returns a concise parameter
/// summary string such as `"32.8B params"` or `"30B total (3B active)"`. Cannot fail.
fn format_params_summary(total_params: u64, active_params: Option<u64>) -> String {
    let total = format_param_count(total_params);
    match active_params {
        Some(active) if active > 0 && active < total_params => {
            format!("{total} total ({} active)", format_param_count(active))
        }
        _ => format!("{total} params"),
    }
}

/// Formats one parameter count into a compact human-readable unit (`T`, `B`, `M`, `K`).
///
/// Accepts `count: u64`. Returns a compact string such as `"32.8B"` or `"7B"`. Cannot fail.
fn format_param_count(count: u64) -> String {
    const TRILLION: f64 = 1_000_000_000_000.0;
    const BILLION: f64 = 1_000_000_000.0;
    const MILLION: f64 = 1_000_000.0;
    const THOUSAND: f64 = 1_000.0;

    let value = count as f64;
    if value >= TRILLION {
        format_compact_decimal(value / TRILLION, "T")
    } else if value >= BILLION {
        format_compact_decimal(value / BILLION, "B")
    } else if value >= MILLION {
        format_compact_decimal(value / MILLION, "M")
    } else if value >= THOUSAND {
        format_compact_decimal(value / THOUSAND, "K")
    } else {
        count.to_string()
    }
}

/// Formats a decimal quantity with up to one fractional digit, dropping `.0` suffixes.
///
/// Accepts `value: f64` and `suffix: &str`. Returns a compact formatted string. Cannot fail.
fn format_compact_decimal(value: f64, suffix: &str) -> String {
    let rounded_tenths = (value * 10.0).round() / 10.0;
    if (rounded_tenths - rounded_tenths.round()).abs() < 0.05 || rounded_tenths >= 100.0 {
        format!("{}{suffix}", rounded_tenths.round() as u64)
    } else {
        format!("{rounded_tenths:.1}{suffix}")
    }
}

/// Translates [`ModelGeometry`] attention and FFN structure into plain, jargon-free English.
///
/// Accepts `model: &ModelGeometry`. Returns a plain architecture phrase without exposing internal
/// enum variants or attention-rank jargon. Cannot fail.
fn format_plain_architecture(model: &ModelGeometry) -> &'static str {
    let is_moe = model.is_moe();
    match model.architecture_kind() {
        ArchitectureKind::Mla => {
            if is_moe {
                "compressed-cache MoE"
            } else {
                "compressed-cache transformer"
            }
        }
        ArchitectureKind::HybridSsm => {
            if is_moe {
                "hybrid attention/state-space MoE"
            } else {
                "hybrid attention/state-space"
            }
        }
        ArchitectureKind::FullAttention => {
            if model.sliding_window_layers() > 0 {
                if is_moe {
                    "windowed-attention MoE"
                } else {
                    "windowed-attention transformer"
                }
            } else if is_moe {
                "mixture-of-experts"
            } else {
                "dense transformer"
            }
        }
    }
}

/// Strips a trailing memory/capacity parenthetical from a hardware display name to prevent duplication.
///
/// Accepts sanitized `name: &str`. When `name` ends with `"(...)"` containing memory or probe
/// sizing tokens (`unified`, `vram`, `ram`, `gib`, `gb`, `mib`, `mb`, `unprobed`), trims that
/// parenthetical so `format_hardware_header` prints memory capacities exactly once. Returns the
/// trimmed prefix (or original `name` when no redundant suffix is present). Cannot fail.
fn strip_redundant_memory_parenthetical(name: &str) -> &str {
    let trimmed = name.trim();
    let Some(without_close) = trimmed.strip_suffix(')') else {
        return trimmed;
    };
    let Some(open_idx) = without_close.rfind('(') else {
        return trimmed;
    };
    let inner = without_close[open_idx + 1..].to_ascii_lowercase();
    let has_memory_token = [
        "unified", "vram", "ram", "gib", "gb", "mib", "mb", "unprobed",
    ]
    .iter()
    .any(|tok| inner.contains(tok));
    if !has_memory_token {
        return trimmed;
    }
    let prefix = without_close[..open_idx].trim();
    if prefix.is_empty() { trimmed } else { prefix }
}

/// Formats the `Hardware:` context header line with memory summary, free disk, and conditional hint.
///
/// Accepts `hardware: &HardwareProfile`. Returns a sanitized single logical line without repeating
/// memory/topology parentheticals; appends the `--host`/`--vram`/`--ram`/`--unified` override hint
/// only when the GPU probe was partial or unknown. Cannot fail.
fn format_hardware_header(hardware: &HardwareProfile) -> String {
    let raw_name = sanitize_terminal_text(&hardware.display_name);
    let topology_summary = format_topology_summary(&hardware.memory_topology, hardware);
    let name = if topology_summary.is_empty() {
        raw_name.as_str()
    } else {
        strip_redundant_memory_parenthetical(&raw_name)
    };
    let mut parts = Vec::new();

    if name.is_empty() {
        parts.push(topology_summary);
    } else if topology_summary.is_empty() {
        parts.push(name.to_string());
    } else {
        parts.push(format!("{name} ({topology_summary})"));
    }

    if let Some(free_disk) = hardware.free_disk_bytes {
        parts.push(format!("{} free disk", format_bytes_plain(free_disk)));
    }

    if is_partial_or_unknown_gpu_probe(hardware) {
        parts.push("Override with --host, --vram, --ram, or --unified".to_string());
    }

    format!("Hardware: {}", parts.join(" · "))
}

/// Formats memory topology details into a concise parenthetical summary.
///
/// Accepts `topology: &MemoryTopology` and `hardware: &HardwareProfile`. Returns a plain-English
/// capacity summary using checked integer arithmetic across multi-GPU ranks. Cannot fail.
fn format_topology_summary(topology: &MemoryTopology, hardware: &HardwareProfile) -> String {
    match topology {
        MemoryTopology::Unified {
            total_bytes,
            gpu_working_set_bytes,
            ..
        } => {
            let total = format_bytes_plain(*total_bytes);
            if *gpu_working_set_bytes > 0 && *gpu_working_set_bytes != *total_bytes {
                let usable = format_bytes_plain(*gpu_working_set_bytes);
                format!("{total} unified, {usable} usable for AI")
            } else {
                format!("{total} unified")
            }
        }
        MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_total_bytes,
            ..
        } => {
            let ram_str = (*host_ram_total_bytes > 0)
                .then(|| format!("{} RAM", format_bytes_plain(*host_ram_total_bytes)));
            let gpu_str = if gpu_ranks.is_empty() {
                if hardware.probe_confidence == ProbeConfidence::Partial {
                    "GPU unknown".to_string()
                } else {
                    "CPU only".to_string()
                }
            } else if gpu_ranks.len() == 1 {
                format!(
                    "{} GPU memory",
                    format_bytes_plain(gpu_ranks[0].vram_total_bytes)
                )
            } else {
                let first_vram = gpu_ranks[0].vram_total_bytes;
                let uniform = gpu_ranks
                    .iter()
                    .all(|rank| rank.vram_total_bytes == first_vram);
                if uniform {
                    format!(
                        "{}×{} GPU memory",
                        gpu_ranks.len(),
                        format_bytes_plain(first_vram)
                    )
                } else {
                    let total_vram = gpu_ranks
                        .iter()
                        .fold(0_u64, |acc, rank| acc.saturating_add(rank.vram_total_bytes));
                    format!(
                        "{} GPUs, {} GPU memory",
                        gpu_ranks.len(),
                        format_bytes_plain(total_vram)
                    )
                }
            };

            match ram_str {
                Some(ram) => format!("{gpu_str}, {ram}"),
                None => gpu_str,
            }
        }
    }
}

/// Determines whether a hardware profile came from a partial or unknown GPU probe.
///
/// Accepts `hardware: &HardwareProfile`. Returns `true` only when `probe_confidence` is
/// [`ProbeConfidence::Partial`] or when a non-preset/non-override discrete probe found zero GPUs.
/// Cannot fail.
fn is_partial_or_unknown_gpu_probe(hardware: &HardwareProfile) -> bool {
    if hardware.probe_confidence == ProbeConfidence::Partial {
        return true;
    }
    if matches!(
        hardware.probe_confidence,
        ProbeConfidence::DeclarativePreset | ProbeConfidence::ManualOverride
    ) {
        return false;
    }
    matches!(
        &hardware.memory_topology,
        MemoryTopology::Discrete { gpu_ranks, .. } if gpu_ranks.is_empty()
    )
}

/// Formats the `Setup:` context header line with plain engine name, context, chats, and task basis.
///
/// Accepts `report: &ProjectionReport`. Returns a single logical header string. Cannot fail.
fn format_setup_header(report: &ProjectionReport) -> String {
    let engine = plain_engine_name(report.setup.primary_allocator);
    let ctx = format_tokens_short(report.setup.effective_ctx);
    let ctx_label = if report.setup.ctx_capped_to_model_max {
        format!("{ctx} context (model max)")
    } else {
        format!("{ctx} context")
    };
    let chats = report.setup.workload.concurrency;
    let chats_label = if chats == 1 {
        "1 chat".to_string()
    } else {
        format!("{chats} chats")
    };
    let task_basis = match report.setup.workload.task_profile {
        TaskProfile::StandardChat => "Task: 8K in + 4K out",
        TaskProfile::Reasoning => "Task: 20K in + 25K out (incl. thinking)",
    };

    format!("Setup: {engine}, {ctx_label}, {chats_label} · {task_basis}")
}

/// Maps an internal [`AllocatorModel`] variant to its plain user-facing runner label.
///
/// Accepts `allocator: AllocatorModel`. Returns a static jargon-free description string.
/// Cannot fail.
fn plain_engine_name(allocator: AllocatorModel) -> &'static str {
    match allocator {
        AllocatorModel::LlamaCppUnified => "Standard local runner (shared cache)",
        AllocatorModel::LlamaCppPartitioned => "Local runner (separate slot caches)",
        AllocatorModel::VllmPaged => "Container server (vLLM)",
        AllocatorModel::MlxUnified => "Apple Silicon runner (MLX)",
    }
}

/// Maps an internal [`AllocatorModel`] variant to a compact tag for `--compare-engines` rows.
///
/// Accepts `allocator: AllocatorModel`. Returns a short bracketed user-facing label. Cannot fail.
fn compact_engine_tag(allocator: AllocatorModel) -> &'static str {
    match allocator {
        AllocatorModel::LlamaCppUnified => "[local runner]",
        AllocatorModel::LlamaCppPartitioned => "[separate slots]",
        AllocatorModel::VllmPaged => "[vLLM]",
        AllocatorModel::MlxUnified => "[MLX]",
    }
}

/// Appends the fixed 99-column 6-column projection table header, divider, and all rows.
///
/// Accepts `report: &ProjectionReport`, `disambiguated_labels: &HashMap<&str, String>`, and output
/// `lines: &mut Vec<String>`. Pushes formatted table rows guaranteed to fit within `TABLE_WIDTH`
/// (`99`) display columns. Cannot fail.
fn append_projection_table(
    report: &ProjectionReport,
    disambiguated_labels: &HashMap<&str, String>,
    lines: &mut Vec<String>,
) {
    let header_cells: [Vec<String>; 6] =
        std::array::from_fn(|idx| vec![COLUMN_HEADERS[idx].to_string()]);
    emit_table_row(&header_cells, lines);

    let separator = COLUMN_WIDTHS
        .iter()
        .map(|&width| "-".repeat(width))
        .collect::<Vec<_>>()
        .join(" ");
    lines.push(separator);

    if report.rows.is_empty() {
        lines.push("No model versions available to evaluate.".to_string());
        return;
    }

    let show_engine_tags = report.setup.compare_engines && has_multiple_allocators(&report.rows);
    for row in &report.rows {
        let is_recommended = report
            .recommended_row_id
            .as_deref()
            .is_some_and(|rec_id| rec_id == row.row_id);
        let cells = build_row_cells(
            row,
            report,
            disambiguated_labels,
            is_recommended,
            show_engine_tags,
        );
        emit_table_row(&cells, lines);
    }
}

/// Checks whether the projection rows span more than one distinct [`AllocatorModel`].
///
/// Accepts `rows: &[ProjectionRow]`. Returns `true` when at least two distinct allocators appear.
/// Cannot fail.
fn has_multiple_allocators(rows: &[ProjectionRow]) -> bool {
    let Some(first) = rows.first() else {
        return false;
    };
    let first_alloc = first.placement.allocator;
    rows.iter()
        .any(|row| row.placement.allocator != first_alloc)
}

/// Formats one [`ProjectionRow`] into wrapped display lines across all 6 fixed columns.
///
/// Accepts `row: &ProjectionRow`, `report: &ProjectionReport`, `disambiguated_labels`,
/// `is_recommended: bool`, and `show_engine_tags: bool`. Returns an array of 6 column line vectors,
/// each respecting its corresponding [`COLUMN_WIDTHS`] ceiling. Cannot fail.
fn build_row_cells(
    row: &ProjectionRow,
    report: &ProjectionReport,
    disambiguated_labels: &HashMap<&str, String>,
    is_recommended: bool,
    show_engine_tags: bool,
) -> [Vec<String>; 6] {
    let version = format_version_cell(row, disambiguated_labels, is_recommended, show_engine_tags);
    let download = vec![format_download_cell(row.download_bytes, row.origin)];
    let fit = wrap_cell_text(&format_fit_cell(&row.placement), COLUMN_WIDTHS[2]);
    let chat_len = format_chat_length_cell(&row.placement, report.setup.workload.concurrency);
    let (estimated, theoretical) = if row.placement.verdict == Verdict::DoesNotFit {
        (vec!["-".to_string()], vec!["-".to_string()])
    } else {
        (
            format_estimated_cell(&row.speed),
            vec![format_theoretical_cell(&row.speed)],
        )
    };

    [version, download, fit, chat_len, estimated, theoretical]
}

/// Reports whether a version label already contains an engine bracket tag for `allocator`.
///
/// Accepts `label: &str` and `allocator: AllocatorModel`. Matches case-insensitively against
/// `[<engine_id>]` (as emitted by `glassbox-calc` companion rows) or [`compact_engine_tag`].
/// Returns `true` when a bracket tag is already present so it is not duplicated. Cannot fail.
fn has_engine_bracket_tag(label: &str, allocator: AllocatorModel) -> bool {
    let lower = label.to_ascii_lowercase();
    let engine_id_tag = format!("[{}]", allocator.engine_id());
    let compact_tag = compact_engine_tag(allocator).to_ascii_lowercase();
    lower.contains(&engine_id_tag) || lower.contains(&compact_tag)
}

/// Formats the `Version` column (`24` cols), marking recommended rows and engine comparison tags.
///
/// Accepts `row: &ProjectionRow`, `disambiguated_labels: &HashMap<&str, String>`,
/// `is_recommended: bool`, and `show_engine_tags: bool`. Uses lossless [`wrap_identifier_chunks`]
/// for observed or disambiguated rows so wrapped filenames never drop spaces or break immediately
/// around `' '` (keeping `" *"` attached to the final identifier chunk and keeping trailing
/// `[engine]` tags intact on their own final line when wrapping is required). Returns wrapped
/// display lines of width `<= 24`. Cannot fail.
fn format_version_cell(
    row: &ProjectionRow,
    disambiguated_labels: &HashMap<&str, String>,
    is_recommended: bool,
    show_engine_tags: bool,
) -> Vec<String> {
    let base = display_label_for_row(row, disambiguated_labels);
    let already_tagged = has_engine_bracket_tag(&base, row.placement.allocator);
    let use_identifier_wrap =
        row.origin == RowOrigin::Observed || disambiguated_labels.contains_key(row.row_id.as_str());

    let mut lines = if use_identifier_wrap {
        let single_line = if is_recommended {
            format!("{base} *")
        } else {
            base.clone()
        };
        if display_width(&single_line) <= COLUMN_WIDTHS[0] {
            vec![single_line]
        } else if let (core, Some(trailing_tag)) =
            split_trailing_engine_tag(&base, row.placement.allocator)
        {
            let core_label = if is_recommended {
                format!("{core} *")
            } else {
                core.to_string()
            };
            let mut wrapped =
                wrap_identifier_chunks(&core_label, COLUMN_WIDTHS[0], COLUMN_WIDTHS[0]);
            let trimmed_tag = trailing_tag.trim();
            if !trimmed_tag.is_empty() {
                wrapped.extend(wrap_cell_text(trimmed_tag, COLUMN_WIDTHS[0]));
            }
            wrapped
        } else {
            wrap_identifier_chunks(&single_line, COLUMN_WIDTHS[0], COLUMN_WIDTHS[0])
        }
    } else {
        let label = if is_recommended {
            format!("{base} *")
        } else {
            base
        };
        wrap_cell_text(&label, COLUMN_WIDTHS[0])
    };

    if show_engine_tags && !already_tagged {
        lines.extend(wrap_cell_text(
            compact_engine_tag(row.placement.allocator),
            COLUMN_WIDTHS[0],
        ));
    }
    lines
}

/// Formats the `Download` column (`<= 8` cols) for observed or projected artifact footprints.
///
/// Accepts `bytes: u64` and `origin: RowOrigin`. Returns a compact string prefixed with `~` for
/// projected rows and guaranteed to fit inside `8` display columns. Cannot fail.
fn format_download_cell(bytes: u64, origin: RowOrigin) -> String {
    if bytes == 0 {
        return "0 B".to_string();
    }

    let prefix = match origin {
        RowOrigin::Observed => "",
        RowOrigin::Projected => "~",
    };
    let b = bytes as f64;
    if b < KIB {
        format!("{prefix}{bytes} B")
    } else if b < MIB {
        let kb = (b / KIB).round() as u64;
        if kb >= 1000 {
            format!("{prefix}1 MB")
        } else {
            format!("{prefix}{kb} KB")
        }
    } else if b < GIB {
        let mb = (b / MIB).round() as u64;
        if mb >= 1000 {
            format!("{prefix}1.0 GB")
        } else {
            format!("{prefix}{mb} MB")
        }
    } else if b < TIB {
        let gb = b / GIB;
        if gb >= 1000.0 {
            format!("{prefix}1.0 TB")
        } else if matches!(origin, RowOrigin::Projected) {
            if gb < 10.0 {
                format!("~{gb:.1} GB")
            } else {
                format!("~{} GB", gb.round() as u64)
            }
        } else if gb < 100.0 {
            format!("{gb:.1} GB")
        } else {
            format!("{} GB", gb.round() as u64)
        }
    } else {
        let tb = b / TIB;
        if tb < 100.0 {
            format!("{prefix}{tb:.1} TB")
        } else {
            format!("{prefix}{} TB", tb.round() as u64)
        }
    }
}

/// Translates an internal [`PlacementPlan`] verdict into its plain user-facing `Fit` label.
///
/// Accepts `placement: &PlacementPlan`. Returns `"Fits (X.X GB free)"`, `"Tight fit (X.X GB free)"`,
/// `"Slow (uses regular RAM)"`, or `"Does not fit"`, all strictly `<= 24` cols. Cannot fail.
fn format_fit_cell(placement: &PlacementPlan) -> String {
    match placement.verdict {
        Verdict::Fits => {
            let free = format_headroom_gb(placement.headroom_bytes);
            format!("Fits ({free} free)")
        }
        Verdict::TightFit => {
            let free = format_headroom_gb(placement.headroom_bytes);
            format!("Tight fit ({free} free)")
        }
        Verdict::RamOffloadSlow => "Slow (uses regular RAM)".to_string(),
        Verdict::DoesNotFit => "Does not fit".to_string(),
    }
}

/// Formats positive memory headroom in GB for the `Fit` column within compact column limits.
///
/// Accepts `headroom_bytes: i64`. Clamps negative values to `0.0 GB` and switches to integer GB at
/// `>= 100 GB` so `"Tight fit (120 GB free)"` stays within `24` columns. Cannot fail.
fn format_headroom_gb(headroom_bytes: i64) -> String {
    let positive = headroom_bytes.max(0) as u64;
    let gb = (positive as f64) / GIB;
    if gb >= 100.0 {
        format!("{} GB", gb.round() as u64)
    } else {
        format!("{gb:.1} GB")
    }
}

/// Formats the `Chat Length` column (`<= 11` cols) for single and multi-chat concurrency.
///
/// Accepts `placement: &PlacementPlan` and `concurrency: u32`. Returns one or two wrapped lines
/// showing max single-chat length and guaranteed per-chat length at concurrency `Q`. Cannot fail.
fn format_chat_length_cell(placement: &PlacementPlan, concurrency: u32) -> Vec<String> {
    if placement.verdict == Verdict::DoesNotFit && placement.max_single_request_ctx == 0 {
        return vec!["-".to_string()];
    }

    let single = format_tokens_short(placement.max_single_request_ctx);
    if concurrency <= 1 {
        return wrap_cell_text(&single, COLUMN_WIDTHS[3]);
    }

    let per_chat = format_tokens_short(placement.guaranteed_ctx_at_concurrency);
    let combined = format!("{single} / {concurrency}×{per_chat}");
    if display_width(&combined) <= COLUMN_WIDTHS[3] {
        vec![combined]
    } else {
        let mut out = wrap_cell_text(&single, COLUMN_WIDTHS[3]);
        out.extend(wrap_cell_text(
            &format!("{concurrency}×{per_chat}"),
            COLUMN_WIDTHS[3],
        ));
        out
    }
}

/// Formats the `Estimated` column (`<= 16` cols) with rate range and optional reference task duration.
///
/// Accepts `speed: &SpeedForecast`. Returns `["Unknown"]` when unavailable, or rate range plus
/// wrapped task duration (and `"incl. thinking"` when reasoning tokens are modeled). Cannot fail.
fn format_estimated_cell(speed: &SpeedForecast) -> Vec<String> {
    let Some(range) = speed.estimated_per_seq_tok_s else {
        return vec!["Unknown".to_string()];
    };
    if !is_valid_speed_range(range) {
        return vec!["Unknown".to_string()];
    }

    let mut lines = wrap_cell_text(&format_speed_range_plain(range), COLUMN_WIDTHS[4]);
    if let Some(duration) = speed.task_duration
        && let Some(dur_text) = format_task_duration_plain(duration)
    {
        lines.extend(wrap_cell_text(&dur_text, COLUMN_WIDTHS[4]));
        if duration.includes_thinking {
            lines.push("incl. thinking".to_string());
        }
    }
    lines
}

/// Validates that a [`SpeedRange`] contains finite, strictly positive throughput bounds.
///
/// Accepts `range: SpeedRange`. Returns `true` when both endpoints are finite and `> 0.0`.
/// Cannot fail.
fn is_valid_speed_range(range: SpeedRange) -> bool {
    range.low_tok_s.is_finite()
        && range.high_tok_s.is_finite()
        && range.low_tok_s > 0.0
        && range.high_tok_s > 0.0
}

/// Formats a validated [`SpeedRange`] into a compact `tok/s` string fitting inside `16` columns.
///
/// Accepts `range: SpeedRange`. Returns a plain string like `"35-48 tok/s"` or `"1.5-3.2 tok/s"`.
/// Cannot fail.
fn format_speed_range_plain(range: SpeedRange) -> String {
    let low = range.low_tok_s.min(range.high_tok_s);
    let high = range.low_tok_s.max(range.high_tok_s);

    if high < 10.0 {
        if (low * 10.0).round() == (high * 10.0).round() {
            format!("~{low:.1} tok/s")
        } else {
            format!("{low:.1}-{high:.1} tok/s")
        }
    } else {
        let lo = low.round() as u64;
        let hi = high.round() as u64;
        if lo == hi {
            format!("~{lo} tok/s")
        } else {
            format!("{lo}-{hi} tok/s")
        }
    }
}

/// Formats a [`TaskDurationEstimate`] into a plain duration string in minutes.
///
/// Accepts `duration: TaskDurationEstimate`. Returns `Some("~18 min")`, `Some("~14-19 min")`, or
/// `Some("<1 min")` when finite and positive, or `None` if non-finite/non-positive. Cannot fail.
fn format_task_duration_plain(duration: TaskDurationEstimate) -> Option<String> {
    if !duration.minutes_low.is_finite()
        || !duration.minutes_high.is_finite()
        || duration.minutes_low <= 0.0
        || duration.minutes_high <= 0.0
    {
        return None;
    }

    let low = duration.minutes_low.min(duration.minutes_high);
    let high = duration.minutes_low.max(duration.minutes_high);
    if high < 0.5 {
        return Some("<1 min".to_string());
    }

    let lo = low.round().max(1.0) as u64;
    let hi = high.round().max(1.0) as u64;
    if lo == hi {
        Some(format!("~{lo} min"))
    } else {
        Some(format!("~{lo}-{hi} min"))
    }
}

/// Formats the `Theoretical` column (`<= 11` cols) from peak per-sequence decode throughput.
///
/// Accepts `speed: &SpeedForecast`. Returns `"~68 tok/s"` (or compact `k tok/s` for extreme rates)
/// when available, or `"Unknown"` otherwise. Cannot fail.
fn format_theoretical_cell(speed: &SpeedForecast) -> String {
    let Some(rate) = speed.theoretical_per_seq_tok_s else {
        return "Unknown".to_string();
    };
    if !rate.is_finite() || rate <= 0.0 {
        return "Unknown".to_string();
    }

    if rate < 1.0 {
        format!("~{rate:.2} tok/s")
    } else if rate < 10.0 {
        format!("~{rate:.1} tok/s")
    } else if rate < 10_000.0 {
        format!("~{} tok/s", rate.round() as u64)
    } else {
        format!("~{}k tok/s", (rate / 1_000.0).round() as u64)
    }
}

/// Emits one multi-line row of 6 column cell vectors aligned to [`COLUMN_WIDTHS`].
///
/// Accepts `cells: &[Vec<String>; 6]` and output `lines: &mut Vec<String>`. Pads each column cell
/// to its fixed width with single-space separators and trims trailing spaces. Cannot fail.
fn emit_table_row(cells: &[Vec<String>; 6], lines: &mut Vec<String>) {
    let height = cells.iter().map(Vec::len).max().unwrap_or(1);
    for row_idx in 0..height {
        let mut line = String::with_capacity(TABLE_WIDTH);
        for col_idx in 0..6 {
            if col_idx > 0 {
                line.push(' ');
            }
            let text = cells[col_idx]
                .get(row_idx)
                .map(String::as_str)
                .unwrap_or("");
            let width = display_width(text);
            let target = COLUMN_WIDTHS[col_idx];
            line.push_str(text);
            if width < target {
                for _ in 0..(target - width) {
                    line.push(' ');
                }
            }
        }
        lines.push(line.trim_end_matches(' ').to_string());
    }
}

/// Appends the factual recommendation footer, task-duration caveat, download-disk warning, and clean report warnings.
///
/// Accepts `report: &ProjectionReport`, `disambiguated_labels: &HashMap<&str, String>`, and output
/// `lines: &mut Vec<String>`. Emits at most one `Best fit:` line (matching the table's
/// disambiguated artifact label when observed labels collide), one jargon-clean
/// task-duration-unavailable note when `task_duration` is omitted, one remote download-disk warning
/// line (omitted for already-local weights), and any jargon-clean non-duplicate report warnings
/// wrapped to `<= 99` cols. Cannot fail.
fn append_default_footer(
    report: &ProjectionReport,
    disambiguated_labels: &HashMap<&str, String>,
    lines: &mut Vec<String>,
) {
    let mut footer = Vec::new();
    let task_duration_note = build_task_duration_unavailable_note(report);

    if let Some(rec_id) = report.recommended_row_id.as_deref()
        && let Some(row) = report.rows.iter().find(|row| row.row_id == rec_id)
    {
        let label = display_label_for_row(row, disambiguated_labels);
        let download = format_download_cell(row.download_bytes, row.origin);
        let best_fit = format!("Best fit: {label} ({download})");
        footer.extend(wrap_prefixed_identifier_line(
            &best_fit,
            TABLE_WIDTH,
            CONTINUATION_INDENT,
        ));
    }

    if let Some((_, ref note)) = task_duration_note {
        footer.extend(wrap_prefixed_line(note, TABLE_WIDTH, CONTINUATION_INDENT));
    }

    let disk_warning = build_disk_shortfall_warning(report, disambiguated_labels);
    if let Some(warning) = &disk_warning {
        footer.extend(wrap_prefixed_line(
            warning,
            TABLE_WIDTH,
            CONTINUATION_INDENT,
        ));
    }

    for raw_warning in &report.warnings {
        let clean = sanitize_terminal_text(raw_warning);
        if clean.is_empty() {
            continue;
        }
        if disk_warning.is_some() && is_disk_warning_text(&clean) {
            continue;
        }
        if let Some((ref emitted_reason, ref emitted_note)) = task_duration_note
            && matches_emitted_task_note(&clean, emitted_reason, emitted_note)
        {
            continue;
        }
        if !find_jargon_firewall_violations(&clean, &[]).is_empty() {
            continue;
        }
        let prefixed = if clean.starts_with("Warning:") {
            clean
        } else {
            format!("Warning: {clean}")
        };
        footer.extend(wrap_prefixed_line(
            &prefixed,
            TABLE_WIDTH,
            CONTINUATION_INDENT,
        ));
    }

    if !footer.is_empty() {
        lines.push(String::new());
        lines.extend(footer);
    }
}

/// Builds a jargon-clean footer note when the displayed reference task duration is omitted.
///
/// Accepts `report: &ProjectionReport`. When `recommended_row_id` resolves to a row, inspects that
/// recommended row's `task_duration` and `task_duration_unavailable_reason`; otherwise emits a
/// note only when all runnable (`verdict != Verdict::DoesNotFit`) rows omit `task_duration` for
/// the same clean reason. Returns `Some((sanitized_reason, formatted_note))` when a firewall-clean
/// note applies, or `None` otherwise. Cannot fail.
fn build_task_duration_unavailable_note(report: &ProjectionReport) -> Option<(String, String)> {
    let raw_reason = if let Some(rec_id) = report.recommended_row_id.as_deref() {
        let row = report.rows.iter().find(|row| row.row_id == rec_id)?;
        if row.speed.task_duration.is_some() {
            return None;
        }
        row.speed.task_duration_unavailable_reason.as_deref()?
    } else {
        let mut runnable = report
            .rows
            .iter()
            .filter(|row| row.placement.verdict != Verdict::DoesNotFit);
        let first = runnable.next()?;
        if first.speed.task_duration.is_some() {
            return None;
        }
        let first_reason = first.speed.task_duration_unavailable_reason.as_deref()?;
        if !runnable.all(|row| {
            row.speed.task_duration.is_none()
                && row.speed.task_duration_unavailable_reason.as_deref() == Some(first_reason)
        }) {
            return None;
        }
        first_reason
    };

    let clean = sanitize_terminal_text(raw_reason);
    if clean.is_empty() || !find_jargon_firewall_violations(&clean, &[]).is_empty() {
        return None;
    }

    let trimmed = clean.trim_end_matches('.');
    let note = if trimmed.starts_with("Note:") || trimmed.starts_with("Warning:") {
        clean.clone()
    } else if trimmed.to_ascii_lowercase().contains("task duration") {
        format!("Note: {trimmed}.")
    } else {
        format!("Note: {trimmed}; task duration omitted.")
    };

    Some((clean, note))
}

/// Checks whether a report-level warning duplicates an already-emitted task-duration footer note.
///
/// Accepts sanitized `warning: &str`, `emitted_reason: &str`, and `emitted_note: &str`. Normalizes
/// optional `"Warning:"`/`"Note:"` prefixes and trailing periods before ASCII case-insensitive
/// comparison. Returns `true` when `warning` duplicates the emitted note. Cannot fail.
fn matches_emitted_task_note(warning: &str, emitted_reason: &str, emitted_note: &str) -> bool {
    /// Normalizes optional `"Warning:"`/`"Note:"` prefixes and trailing periods for deduplication.
    ///
    /// Accepts `text: &str`. Returns the trimmed core message slice. Cannot fail.
    fn normalize(text: &str) -> &str {
        text.strip_prefix("Warning:")
            .or_else(|| text.strip_prefix("Note:"))
            .unwrap_or(text)
            .trim()
            .trim_end_matches('.')
    }
    let norm_warn = normalize(warning);
    norm_warn.eq_ignore_ascii_case(normalize(emitted_reason))
        || norm_warn.eq_ignore_ascii_case(normalize(emitted_note))
}

/// Computes the engine-independent download deduplication key for a [`ProjectionRow`].
///
/// Accepts `row: &ProjectionRow`. Keys observed artifacts by `artifact_id` (falling back to
/// `quant_id` when absent) and projected rows by `quant_id` so `--compare-engines` companion rows
/// sharing one underlying download are counted exactly once. Returns `(is_observed, artifact_id,
/// quant_id_fallback)`. Performs no I/O and cannot fail.
fn row_download_dedup_key(row: &ProjectionRow) -> (bool, Option<&str>, &str) {
    let artifact_id = row.artifact_id.as_deref();
    (
        row.origin == RowOrigin::Observed,
        artifact_id,
        if artifact_id.is_some() {
            ""
        } else {
            row.quant_id.as_str()
        },
    )
}

/// Builds a concise plain-English download-disk warning when remote downloads exceed free storage.
///
/// Accepts `report: &ProjectionReport` and `disambiguated_labels: &HashMap<&str, String>`.
/// Deduplicates distinct downloadable items across `--compare-engines` rows so one failing file or
/// projected tier evaluated under multiple engines is counted once, and omits rows whose weights
/// are already local (`download_bytes == 0`, `disk_fits == Some(true)`, or observed artifacts
/// under a local filesystem `source_ref` with `disk_fits == None`). Returns `Some(warning)` when
/// one or more distinct remote downloads exceed free disk space, otherwise `None`. Cannot fail.
fn build_disk_shortfall_warning(
    report: &ProjectionReport,
    disambiguated_labels: &HashMap<&str, String>,
) -> Option<String> {
    let is_local_source = is_local_source_ref(&report.model.source_ref);
    let mut seen_total = BTreeSet::new();
    let mut seen_shortfalls = BTreeSet::new();
    let mut unique_shortfalls: Vec<&ProjectionRow> = Vec::new();

    for row in &report.rows {
        let key = row_download_dedup_key(row);
        seen_total.insert(key);
        if row_has_remote_disk_shortfall(row, is_local_source, report.hardware.free_disk_bytes)
            && seen_shortfalls.insert(key)
        {
            unique_shortfalls.push(row);
        }
    }

    if unique_shortfalls.is_empty() {
        return None;
    }

    let unique_total = seen_total.len();
    let free_str = report.hardware.free_disk_bytes.map(format_bytes_plain);
    if unique_shortfalls.len() == 1 {
        let row = unique_shortfalls[0];
        let label = display_label_for_row(row, disambiguated_labels);
        let size = format_download_cell(row.download_bytes, row.origin);
        return Some(match free_str {
            Some(free) => format!(
                "Warning: {label} needs {size} to download, which exceeds {free} free disk space."
            ),
            None => format!("Warning: {label} ({size}) exceeds available free disk space."),
        });
    }

    if unique_shortfalls.len() == unique_total {
        return Some(match free_str {
            Some(free) => format!("Warning: All listed downloads exceed {free} free disk space."),
            None => "Warning: All listed downloads exceed available free disk space.".to_string(),
        });
    }

    let smallest = unique_shortfalls
        .iter()
        .map(|row| row.download_bytes)
        .min()
        .unwrap_or(0);
    let smallest_str = format_bytes_plain(smallest);
    Some(match free_str {
        Some(free) => format!(
            "Warning: {} larger downloads ({smallest_str}+) exceed {free} free disk space.",
            unique_shortfalls.len()
        ),
        None => format!(
            "Warning: {} larger downloads ({smallest_str}+) exceed available free disk space.",
            unique_shortfalls.len()
        ),
    })
}

/// Reports whether a single [`ProjectionRow`] represents a remote download exceeding free disk space.
///
/// Accepts `row: &ProjectionRow`, `is_local_source: bool`, and `free_disk_bytes: Option<u64>`.
/// Returns `false` when `row.download_bytes == 0`. Honors authoritative `row.disk_fits` first
/// (`Some(false) => true`, `Some(true) => false`) so remote repositories whose normalized
/// `source_ref` ends with `.gguf` or `.safetensors` never lose their shortfall warning, and falls
/// back to `is_local_source` + `free_disk_bytes` only when `row.disk_fits` is `None`. Cannot fail.
fn row_has_remote_disk_shortfall(
    row: &ProjectionRow,
    is_local_source: bool,
    free_disk_bytes: Option<u64>,
) -> bool {
    if row.download_bytes == 0 {
        return false;
    }
    match row.disk_fits {
        Some(false) => true,
        Some(true) => false,
        None => {
            if row.origin == RowOrigin::Observed && is_local_source {
                false
            } else {
                free_disk_bytes.is_some_and(|free| row.download_bytes > free)
            }
        }
    }
}

/// Classifies whether `source_ref` points to a local filesystem path rather than a remote HF repo.
///
/// Accepts `source_ref: &str`. Returns `false` for `http://`, `https://`, `hf://`, and canonical
/// two-segment `org/repo` identifiers (including remote repos whose repo name ends with `.gguf` or
/// `.safetensors`); returns `true` for local absolute/relative paths, Windows drive paths,
/// multi-segment paths, and bare single-segment filenames. Cannot fail.
fn is_local_source_ref(source_ref: &str) -> bool {
    let trimmed = source_ref.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") || lower.starts_with("hf://") {
        return false;
    }
    if trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with("~/")
        || trimmed == "~"
        || trimmed.contains('\\')
    {
        return true;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'/' || bytes[2] == b'\\')
    {
        return true;
    }
    let slash_count = trimmed.matches('/').count();
    slash_count != 1
}

/// Checks whether a report-level warning already discusses free disk or storage space.
///
/// Accepts `text: &str`. Returns `true` when `text` mentions disk or storage space so duplicate
/// download-disk warnings are suppressed in default output. Cannot fail.
fn is_disk_warning_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("free disk") || lower.contains("disk space") || lower.contains("storage space")
}

/// Appends the structured engineering appendix emitted only when `--verbose` is active.
///
/// Accepts `report: &ProjectionReport` and output `lines: &mut Vec<String>`. Emits per-pool
/// startup/serving peaks, headroom, `alpha_gpu`, `EvidenceSource`, `receipt_ids`, regime bounds,
/// per-sequence vs. aggregate decode throughput, and `ttft_ms` vs. `ttvt_ms`. Cannot fail.
fn append_verbose_appendix(report: &ProjectionReport, lines: &mut Vec<String>) {
    lines.push("Verbose engineering details:".to_string());
    let ffn_only_layers = report.model.feed_forward_only_layers();
    let ffn_only_clause = if ffn_only_layers > 0 {
        format!(", ffn_only={ffn_only_layers}")
    } else {
        String::new()
    };
    lines.push(format!(
        "  Model geometry: family={}, layers={} (full={}, sliding={}, mla={}, recurrent={}{}), fit_completeness={:?}, speed_completeness={:?}",
        sanitize_terminal_text(&report.model.architecture_family),
        report.model.num_layers(),
        report.model.full_attention_layers(),
        report.model.sliding_window_layers(),
        report.model.mla_layers(),
        report.model.recurrent_ssm_layers(),
        ffn_only_clause,
        report.model.fit_completeness,
        report.model.speed_completeness,
    ));
    lines.push(format!(
        "  Hardware: profile_id={}, probe_confidence={:?}, interconnect_bw_gb_s={}, nvme_read_gb_s={}",
        sanitize_terminal_text(&report.hardware.profile_id),
        report.hardware.probe_confidence,
        format_opt_f64(report.hardware.interconnect_bw_gb_s, " GB/s"),
        format_opt_f64(report.hardware.nvme_read_gb_s, " GB/s"),
    ));

    for row in &report.rows {
        append_verbose_row(row, report, lines);
    }

    if !report.model.assumptions.is_empty() {
        let joined = report
            .model
            .assumptions
            .iter()
            .map(|a| sanitize_terminal_text(a))
            .collect::<Vec<_>>()
            .join("; ");
        lines.push(format!("  Assumptions: {joined}"));
    }
    if !report.hardware.notes.is_empty() {
        let joined = report
            .hardware
            .notes
            .iter()
            .map(|n| sanitize_terminal_text(n))
            .collect::<Vec<_>>()
            .join("; ");
        lines.push(format!("  Hardware notes: {joined}"));
    }
    if !report.warnings.is_empty() {
        let joined = report
            .warnings
            .iter()
            .map(|w| sanitize_terminal_text(w))
            .collect::<Vec<_>>()
            .join("; ");
        lines.push(format!("  Report warnings: {joined}"));
    }
}

/// Appends the verbose engineering breakdown for a single [`ProjectionRow`].
///
/// Accepts `row: &ProjectionRow`, `report: &ProjectionReport`, and `lines: &mut Vec<String>`.
/// Formats per-pool memory math, GPU/RAM layer split, evidence provenance, and throughput/latency
/// metrics onto `lines`. Cannot fail.
fn append_verbose_row(row: &ProjectionRow, report: &ProjectionReport, lines: &mut Vec<String>) {
    let label = sanitize_terminal_text(&row.display_label);
    let row_id = sanitize_terminal_text(&row.row_id);
    let quant_id = sanitize_terminal_text(&row.quant_id);
    let origin = match row.origin {
        RowOrigin::Observed => "observed",
        RowOrigin::Projected => "projected",
    };
    lines.push(format!(
        "- {label} [row_id={row_id}, origin={origin}, quant={quant_id}, allocator={:?}]",
        row.placement.allocator
    ));

    let p = &row.placement;
    lines.push(format!(
        "  Placement: verdict={:?}, binding_pool={}, headroom={}, tight_margin={}, gpu_layers={}/{} (alpha_gpu={:.3})",
        p.verdict,
        sanitize_terminal_text(&p.binding_pool_id),
        format_signed_gib(p.headroom_bytes),
        format_gib_verbose(p.tight_margin_bytes),
        p.gpu_layers_offloaded,
        p.total_layers,
        p.alpha_gpu,
    ));
    lines.push(format!(
        "  Context & state: max_single_ctx={}, guaranteed_ctx_at_q={}, kv_per_token_full={} B, recurrent_state_per_seq={} B, nvme_footprint={}, nvme_fetch_per_step={} B",
        p.max_single_request_ctx,
        p.guaranteed_ctx_at_concurrency,
        p.kv_bytes_per_token_full,
        p.recurrent_state_per_seq_bytes,
        format_gib_verbose(p.nvme_disk_footprint_bytes),
        p.nvme_inference_fetch_bytes_per_step,
    ));

    if let Some(pool) = &p.unified_pool {
        append_verbose_pool(pool, lines);
    }
    for pool in &p.gpu_pools {
        append_verbose_pool(pool, lines);
    }
    if let Some(pool) = &p.host_ram {
        append_verbose_pool(pool, lines);
    }

    append_verbose_speed(row, report, lines);

    if !p.notes.is_empty() {
        let joined = p
            .notes
            .iter()
            .map(|n| sanitize_terminal_text(n))
            .collect::<Vec<_>>()
            .join("; ");
        lines.push(format!("  Allocator notes: {joined}"));
    }
    if !row.warnings.is_empty() {
        let joined = row
            .warnings
            .iter()
            .map(|w| sanitize_terminal_text(w))
            .collect::<Vec<_>>()
            .join("; ");
        lines.push(format!("  Row warnings: {joined}"));
    }
}

/// Appends one physical pool's startup peak, serving peak, headroom, and byte component breakdown.
///
/// Accepts `pool: &PoolBudget` and output `lines: &mut Vec<String>`. Formats all pool budget
/// components in GiB without risking signed overflow. Cannot fail.
fn append_verbose_pool(pool: &PoolBudget, lines: &mut Vec<String>) {
    let kind = match pool.kind {
        PoolKind::GpuRank => "gpu_rank",
        PoolKind::Unified => "unified",
        PoolKind::HostRam => "host_ram",
    };
    lines.push(format!(
        "  Pool {} ({kind}): capacity={}, usable={}, startup_peak={}, serving_peak={}, binding_peak={}, headroom={}",
        sanitize_terminal_text(&pool.pool_id),
        format_gib_verbose(pool.capacity_bytes),
        format_gib_verbose(pool.usable_bytes),
        format_gib_verbose(pool.startup_peak_bytes),
        format_gib_verbose(pool.serving_peak_bytes),
        format_gib_verbose(pool.binding_peak_bytes),
        format_signed_gib(pool.headroom_bytes),
    ));
    lines.push(format!(
        "    breakdown: weights={}, aux={}, replicated={}, kv={}, recurrent={}, runtime={}, scratch={}, graph={}, comm={}, load_scratch={}, mmap_dup={}, capture_scratch={}",
        format_gib_verbose(pool.weights_bytes),
        format_gib_verbose(pool.aux_bytes),
        format_gib_verbose(pool.replicated_tensor_bytes),
        format_gib_verbose(pool.kv_cache_bytes),
        format_gib_verbose(pool.recurrent_state_bytes),
        format_gib_verbose(pool.runtime_overhead_bytes),
        format_gib_verbose(pool.compute_scratch_bytes),
        format_gib_verbose(pool.graph_bytes),
        format_gib_verbose(pool.comm_bytes),
        format_gib_verbose(pool.load_scratch_bytes),
        format_gib_verbose(pool.mmap_duplication_bytes),
        format_gib_verbose(pool.capture_scratch_bytes),
    ));
    if pool.mapped_bytes.is_some()
        || pool.physical_resident_bytes.is_some()
        || pool.gpu_visible_bytes.is_some()
    {
        lines.push(format!(
            "    residency: mapped={}, physical_resident={}, gpu_visible={}",
            format_opt_gib(pool.mapped_bytes),
            format_opt_gib(pool.physical_resident_bytes),
            format_opt_gib(pool.gpu_visible_bytes),
        ));
    }
}

/// Appends evidence provenance, receipt IDs, regime bounds, decode scopes, and TTFT/TTVT latencies.
///
/// Accepts `row: &ProjectionRow`, `report: &ProjectionReport`, and `lines: &mut Vec<String>`.
/// Surfaces all internal [`SpeedForecast`] provenance and latency metrics in `--verbose` mode.
/// Cannot fail.
fn append_verbose_speed(row: &ProjectionRow, report: &ProjectionReport, lines: &mut Vec<String>) {
    let s = &row.speed;
    let receipts = if s.receipt_ids.is_empty() {
        "none".to_string()
    } else {
        s.receipt_ids
            .iter()
            .map(|id| sanitize_terminal_text(id))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let regimes = if s.regime_bounds_used.is_empty() {
        "none".to_string()
    } else {
        s.regime_bounds_used
            .iter()
            .map(|r| sanitize_terminal_text(r))
            .collect::<Vec<_>>()
            .join(", ")
    };
    lines.push(format!(
        "  Evidence: evidence_source={}, receipt_ids=[{receipts}], regime_bounds=[{regimes}]",
        evidence_source_label(s.evidence_source)
    ));
    if let Some(reason) = &s.unknown_reason {
        lines.push(format!(
            "  Unknown speed reason: {}",
            sanitize_terminal_text(reason)
        ));
    }

    lines.push(format!(
        "  Decode (per-sequence): estimated={}, theoretical={}",
        format_opt_range(s.estimated_per_seq_tok_s),
        format_opt_f64(s.theoretical_per_seq_tok_s, " tok/s"),
    ));
    lines.push(format!(
        "  Decode (aggregate, Q={}): estimated={}, theoretical={}",
        report.setup.workload.concurrency,
        format_opt_range(s.estimated_aggregate_tok_s),
        format_opt_f64(s.theoretical_aggregate_tok_s, " tok/s"),
    ));
    lines.push(format!(
        "  Prefill: estimated={}, theoretical={}",
        format_opt_range(s.estimated_prefill_tok_s),
        format_opt_f64(s.theoretical_prefill_tok_s, " tok/s"),
    ));

    let is_reasoning = report.model.is_reasoning_model == Some(true)
        || report.setup.workload.task_profile == TaskProfile::Reasoning
        || s.ttvt_ms.is_some();
    if is_reasoning {
        lines.push(format!(
            "  Latency: ttft_ms={}, ttvt_ms={}",
            format_opt_f64(s.ttft_ms, " ms"),
            format_opt_f64(s.ttvt_ms, " ms"),
        ));
    } else {
        lines.push(format!(
            "  Latency: ttft_ms={}",
            format_opt_f64(s.ttft_ms, " ms")
        ));
    }

    if let Some(dur) = s.task_duration {
        let mut detail = format!(
            "  Task duration: {:.1}-{:.1} min (input_tokens={}, output_tokens={}",
            dur.minutes_low, dur.minutes_high, dur.input_tokens, dur.output_tokens
        );
        if let Some(thinking) = dur.thinking_tokens {
            let _ = write!(detail, ", thinking_tokens={thinking}");
        }
        if let Some(visible) = dur.visible_tokens {
            let _ = write!(detail, ", visible_tokens={visible}");
        }
        detail.push(')');
        lines.push(detail);
    } else if let Some(reason) = &s.task_duration_unavailable_reason {
        let clean = sanitize_terminal_text(reason);
        if !clean.is_empty() {
            lines.push(format!("  Task duration: unavailable ({clean})"));
        }
    }
}

/// Returns the canonical variant name of an [`EvidenceSource`] for `--verbose` output.
///
/// Accepts `source: EvidenceSource`. Returns a static string slice naming the internal evidence
/// classification. Cannot fail.
fn evidence_source_label(source: EvidenceSource) -> &'static str {
    match source {
        EvidenceSource::MeasuredMatch => "MeasuredMatch",
        EvidenceSource::Interpolated => "Interpolated",
        EvidenceSource::RegimeEstimated => "RegimeEstimated",
        EvidenceSource::CeilingOnly => "CeilingOnly",
        EvidenceSource::UnknownBandwidth => "UnknownBandwidth",
    }
}

/// Formats an optional byte count in binary GiB for verbose output.
///
/// Accepts `bytes: Option<u64>`. Returns `"n/a"` when `None`, or `"{:.2} GiB"`. Cannot fail.
fn format_opt_gib(bytes: Option<u64>) -> String {
    match bytes {
        Some(value) => format_gib_verbose(value),
        None => "n/a".to_string(),
    }
}

/// Formats an unsigned byte count in binary GiB for verbose engineering output.
///
/// Accepts `bytes: u64`. Returns `"{:.2} GiB"`. Cannot fail.
fn format_gib_verbose(bytes: u64) -> String {
    format!("{:.2} GiB", (bytes as f64) / GIB)
}

/// Formats a signed byte headroom value in binary GiB without overflowing on `i64::MIN`.
///
/// Accepts `bytes: i64`. Returns `"+{:.2} GiB"` or `"-{:.2} GiB"`. Cannot fail.
fn format_signed_gib(bytes: i64) -> String {
    let sign = if bytes < 0 { "-" } else { "+" };
    let mag = (bytes.unsigned_abs() as f64) / GIB;
    format!("{sign}{mag:.2} GiB")
}

/// Formats an optional finite float with a unit suffix for verbose output.
///
/// Accepts `value: Option<f64>` and `unit: &str`. Returns `"n/a"` when absent or non-finite.
/// Cannot fail.
fn format_opt_f64(value: Option<f64>, unit: &str) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.1}{unit}"),
        _ => "n/a".to_string(),
    }
}

/// Formats an optional [`SpeedRange`] for verbose engineering lines.
///
/// Accepts `range: Option<SpeedRange>`. Returns `"n/a"` when absent or non-finite, otherwise
/// `"{low:.1}-{high:.1} tok/s"`. Cannot fail.
fn format_opt_range(range: Option<SpeedRange>) -> String {
    match range {
        Some(r) if is_valid_speed_range(r) => {
            format!("{:.1}-{:.1} tok/s", r.low_tok_s, r.high_tok_s)
        }
        _ => "n/a".to_string(),
    }
}

/// Formats a byte count into a plain user-facing storage or memory label (`GB`, `TB`, `MB`).
///
/// Accepts `bytes: u64`. Uses binary multiples labeled as plain `GB`/`TB`/`MB` so standard RAM
/// sizes (for example `64 GiB`) read naturally as `"64 GB"`. Cannot fail.
fn format_bytes_plain(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= TIB {
        format_compact_decimal(b / TIB, " TB")
    } else if b >= GIB {
        format_compact_decimal(b / GIB, " GB")
    } else if b >= MIB {
        format!("{} MB", (b / MIB).round() as u64)
    } else if b >= KIB {
        format!("{} KB", (b / KIB).round() as u64)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a token count into a compact binary-floored label (`32K`, `128K`, `1M`, `512`).
///
/// Accepts `tokens: u64`. Uses strict binary floor units (`1K = 1,024`, `1M = 1,048,576`) so the
/// rendered context limit never rounds up above the exact supported token count (matching CLI
/// `--ctx 32k` = `32,768` binary tokens). Returns a compact string suitable for headers and the
/// `11`-column `Chat Length` cell. Cannot fail.
fn format_tokens_short(tokens: u64) -> String {
    const KIB_TOKENS: u64 = 1_024;
    const MIB_TOKENS: u64 = 1_048_576;

    if tokens == 0 {
        return "0".to_string();
    }
    if tokens >= MIB_TOKENS {
        if tokens.is_multiple_of(MIB_TOKENS) || tokens >= 10 * MIB_TOKENS {
            return format!("{}M", tokens / MIB_TOKENS);
        }
        let tenths = (u128::from(tokens) * 10) / u128::from(MIB_TOKENS);
        let whole = tenths / 10;
        let frac = tenths % 10;
        return if frac == 0 {
            format!("{whole}M")
        } else {
            format!("{whole}.{frac}M")
        };
    }
    if tokens >= 10 * KIB_TOKENS {
        return format!("{}K", tokens / KIB_TOKENS);
    }
    if tokens >= KIB_TOKENS {
        if tokens.is_multiple_of(KIB_TOKENS) {
            return format!("{}K", tokens / KIB_TOKENS);
        }
        let tenths = (u128::from(tokens) * 10) / u128::from(KIB_TOKENS);
        let whole = tenths / 10;
        let frac = tenths % 10;
        return if frac == 0 {
            format!("{whole}K")
        } else {
            format!("{whole}.{frac}K")
        };
    }
    tokens.to_string()
}

/// Strips ANSI CSI/OSC escape sequences, C0/C1 control characters, DEL, and bidi overrides while preserving ASCII spaces.
///
/// Accepts `input: &str`. Removes `\x1b` and `\u{009b}` escape sequences plus all characters
/// matching [`is_disallowed_control_or_bidi`], and converts `\n`, `\r`, and `\t` to single ASCII
/// spaces without collapsing adjacent `' '` runs or trimming leading/trailing `' '` spaces.
/// Returns a terminal-safe identifier string that preserves exact space-based filename identity.
/// Cannot fail.
fn sanitize_terminal_identifier(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            skip_escape_sequence(&mut chars);
            continue;
        }
        if ch == '\u{009b}' {
            skip_csi_body(&mut chars);
            continue;
        }
        if matches!(ch, '\n' | '\r' | '\t') {
            out.push(' ');
            continue;
        }
        if is_disallowed_control_or_bidi(ch) {
            continue;
        }
        out.push(ch);
    }

    out
}

/// Renders an unambiguous quoted terminal-safe identifier when sanitized filenames still collide on `trim_end()`.
///
/// Accepts `raw: &str`. Wraps the identifier in double quotes and escapes backslashes, double
/// quotes, `\n`, `\r`, `\t`, and every character matching [`is_disallowed_control_or_bidi`] into
/// visible ASCII escapes while keeping spaces intact so trailing-space or control-character
/// differences remain visibly distinct and safe for terminal output. Cannot fail.
fn format_escaped_terminal_identifier(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        if ch == '\\' {
            out.push_str("\\\\");
        } else if ch == '"' {
            out.push_str("\\\"");
        } else if ch == '\n' {
            out.push_str("\\n");
        } else if ch == '\r' {
            out.push_str("\\r");
        } else if ch == '\t' {
            out.push_str("\\t");
        } else if is_disallowed_control_or_bidi(ch) {
            let _ = write!(out, "\\u{{{:x}}}", ch as u32);
        } else {
            out.push(ch);
        }
    }
    out.push('"');
    out
}

/// Strips ANSI CSI/OSC escape sequences, C0/C1 control characters, DEL, and bidi overrides.
///
/// Accepts `input: &str`. Converts ASCII whitespace controls (`\n`, `\r`, `\t`) into spaces,
/// collapses redundant spaces, and removes all terminal control sequences so untrusted external
/// strings cannot spoof or corrupt terminal output. Cannot fail.
fn sanitize_terminal_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    let mut last_was_space = false;

    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            skip_escape_sequence(&mut chars);
            continue;
        }
        if ch == '\u{009b}' {
            skip_csi_body(&mut chars);
            continue;
        }
        if matches!(ch, '\n' | '\r' | '\t') {
            if !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
            continue;
        }
        if is_disallowed_control_or_bidi(ch) {
            continue;
        }
        if ch == ' ' {
            if !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = false;
        }
    }

    out.trim().to_string()
}

/// Consumes an ANSI escape sequence immediately following an ASCII `ESC` (`\x1b`) character.
///
/// Accepts `chars: &mut std::iter::Peekable<std::str::Chars<'_>>`. Handles CSI (`[`), OSC (`]`),
/// and 2-character escape commands without panicking on truncated sequences. Cannot fail.
fn skip_escape_sequence(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    match chars.peek().copied() {
        Some('[') => {
            let _ = chars.next();
            skip_csi_body(chars);
        }
        Some(']') => {
            let _ = chars.next();
            while let Some(c) = chars.next() {
                if c == '\x07' {
                    break;
                }
                if c == '\x1b' && chars.peek().copied() == Some('\\') {
                    let _ = chars.next();
                    break;
                }
            }
        }
        Some(c) if (' '..='~').contains(&c) => {
            let _ = chars.next();
        }
        _ => {}
    }
}

/// Consumes the parameter, intermediate, and final bytes of an ANSI CSI escape sequence.
///
/// Accepts `chars: &mut std::iter::Peekable<std::str::Chars<'_>>`. Stops immediately after the
/// CSI final byte (`0x40..=0x7e`) or at an unexpected non-CSI character. Cannot fail.
fn skip_csi_body(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(&c) = chars.peek() {
        let code = c as u32;
        if (0x20..=0x3f).contains(&code) {
            let _ = chars.next();
        } else if (0x40..=0x7e).contains(&code) {
            let _ = chars.next();
            break;
        } else {
            break;
        }
    }
}

/// Reports whether a character is a C0/C1 control character, DEL, or Unicode bidi override.
///
/// Accepts `ch: char`. Returns `true` when `ch` must be stripped from terminal output. Cannot fail.
fn is_disallowed_control_or_bidi(ch: char) -> bool {
    let code = ch as u32;
    code <= 0x1f
        || code == 0x7f
        || (0x80..=0x9f).contains(&code)
        || (0x202a..=0x202e).contains(&code)
        || (0x2066..=0x2069).contains(&code)
}

/// Computes the terminal display width of a string in columns using pure-Rust Unicode width rules.
///
/// Accepts `text: &str`. Returns the sum of per-character column widths. Cannot fail.
fn display_width(text: &str) -> usize {
    text.chars().map(char_display_width).sum()
}

/// Computes the terminal column width (`0`, `1`, or `2`) of a single Unicode scalar value.
///
/// Accepts `ch: char`. Returns `0` for controls/combining marks, `2` for wide East Asian / emoji
/// scalars, and `1` for ordinary printable characters. Cannot fail.
fn char_display_width(ch: char) -> usize {
    let code = ch as u32;
    if code <= 0x1f || code == 0x7f || (0x80..=0x9f).contains(&code) {
        return 0;
    }
    if (0x0300..=0x036f).contains(&code)
        || (0x1ab0..=0x1aff).contains(&code)
        || (0x1dc0..=0x1dff).contains(&code)
        || (0x200b..=0x200f).contains(&code)
        || (0x20d0..=0x20ff).contains(&code)
        || (0xfe20..=0xfe2f).contains(&code)
        || code == 0xfeff
    {
        return 0;
    }
    if (0x1100..=0x115f).contains(&code)
        || code == 0x2329
        || code == 0x232a
        || (0x2e80..=0x303e).contains(&code)
        || (0x3040..=0xa4cf).contains(&code)
        || (0xac00..=0xd7a3).contains(&code)
        || (0xf900..=0xfaff).contains(&code)
        || (0xfe10..=0xfe19).contains(&code)
        || (0xfe30..=0xfe6f).contains(&code)
        || (0xff00..=0xff60).contains(&code)
        || (0xffe0..=0xffe6).contains(&code)
        || (0x1f300..=0x1faff).contains(&code)
        || (0x20000..=0x3fffd).contains(&code)
    {
        return 2;
    }
    1
}

/// Wraps an identifier-bearing header or footer line to `max_width` without dropping any characters.
///
/// Accepts `line: &str`, `max_width: usize`, and `indent: &str`. Delegates to
/// [`wrap_identifier_chunks`] so spaces inside local paths or filenames are never dropped or
/// split onto trimmed line edges, prefixing continuation lines with `indent`. Guarantees every
/// returned line satisfies `display_width(line) <= max_width`. Cannot fail.
fn wrap_prefixed_identifier_line(line: &str, max_width: usize, indent: &str) -> Vec<String> {
    let indent_width = display_width(indent);
    let cont_width = max_width.saturating_sub(indent_width).max(1);
    let chunks = wrap_identifier_chunks(line, max_width.max(1), cont_width);
    chunks
        .into_iter()
        .enumerate()
        .map(|(idx, chunk)| {
            if idx == 0 {
                chunk
            } else {
                format!("{indent}{chunk}")
            }
        })
        .collect()
}

/// Splits an identifier or filesystem path into display-width-bounded chunks without dropping characters.
///
/// Accepts `text: &str`, `first_width: usize`, and `next_width: usize`. Never drops any character
/// or space, and steps the split point backward off ASCII spaces (`' '`) whenever an earlier
/// interior boundary exists so no chunk begins or ends with a space adjacent to the wrap boundary
/// (preserving reversible space identity under column trimming). Falls back to `fit_end` when
/// stepping back reaches `0` to guarantee forward progress. Returns at least one chunk. Cannot fail.
fn wrap_identifier_chunks(text: &str, first_width: usize, next_width: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }

    let mut chunks = Vec::new();
    let mut rem = text;

    while !rem.is_empty() {
        let limit = if chunks.is_empty() {
            first_width.max(1)
        } else {
            next_width.max(1)
        };
        if display_width(rem) <= limit {
            chunks.push(rem.to_string());
            break;
        }

        let mut acc_width = 0_usize;
        let mut fit_end = 0_usize;
        for (idx, ch) in rem.char_indices() {
            let ch_width = char_display_width(ch);
            if acc_width + ch_width > limit {
                break;
            }
            acc_width += ch_width;
            fit_end = idx + ch.len_utf8();
        }
        if fit_end == 0 {
            fit_end = rem.chars().next().map(char::len_utf8).unwrap_or(rem.len());
        }

        let mut split_at = fit_end;
        while split_at > 0 && (rem[..split_at].ends_with(' ') || rem[split_at..].starts_with(' ')) {
            if let Some((prev_idx, _)) = rem[..split_at].char_indices().next_back() {
                split_at = prev_idx;
            } else {
                split_at = 0;
            }
        }
        if split_at == 0 {
            split_at = fit_end;
        }

        chunks.push(rem[..split_at].to_string());
        rem = &rem[split_at..];
    }

    chunks
}

/// Wraps a header or footer line to `max_width`, prefixing continuation lines with `indent`.
///
/// Accepts `line: &str`, `max_width: usize`, and `indent: &str`. Guarantees every returned line
/// satisfies `display_width(line) <= max_width` even on unspaced paths longer than `max_width`.
/// Cannot fail.
fn wrap_prefixed_line(line: &str, max_width: usize, indent: &str) -> Vec<String> {
    let indent_width = display_width(indent);
    let cont_width = max_width.saturating_sub(indent_width).max(1);
    let chunks = wrap_text_chunks(line, max_width.max(1), cont_width);
    chunks
        .into_iter()
        .enumerate()
        .map(|(idx, chunk)| {
            if idx == 0 {
                chunk
            } else {
                format!("{indent}{chunk}")
            }
        })
        .collect()
}

/// Wraps a table cell string into reversible display lines strictly within `width` columns.
///
/// Accepts `text: &str` and `width: usize`. Returns at least one line, breaking cleanly on spaces
/// or path/identifier delimiters and falling back to character boundaries when needed. Cannot fail.
fn wrap_cell_text(text: &str, width: usize) -> Vec<String> {
    wrap_text_chunks(text, width.max(1), width.max(1))
}

/// Splits `text` into display-width-bounded chunks using `first_width` and `next_width`.
///
/// Accepts `text: &str`, `first_width: usize`, and `next_width: usize`. Preserves all non-space
/// characters and any remaining adjacent spaces after a single wrap-break space reversibly, and
/// guarantees every chunk fits within its column budget. Cannot fail.
fn wrap_text_chunks(text: &str, first_width: usize, next_width: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }

    let mut chunks = Vec::new();
    let mut rem = text;

    while !rem.is_empty() {
        let limit = if chunks.is_empty() {
            first_width
        } else {
            next_width
        };
        if display_width(rem) <= limit {
            chunks.push(rem.to_string());
            break;
        }

        let (split_at, skip_space) = find_wrap_split(rem, limit);
        chunks.push(rem[..split_at].to_string());
        rem = &rem[split_at..];
        if skip_space {
            rem = rem.strip_prefix(' ').unwrap_or(rem);
        }
    }

    chunks
}

/// Chooses the optimal UTF-8 byte split point for one wrapped line within `limit` display columns.
///
/// Accepts `text: &str` and `limit: usize`. Prefers clause boundaries (`" · "`) in the latter half
/// of the line, then space boundaries, then soft delimiters (`/`, `-`, `_`, `.`), and finally hard
/// character boundaries while always advancing by at least one character. Returns
/// `(byte_offset, skip_following_spaces)`. Cannot fail.
fn find_wrap_split(text: &str, limit: usize) -> (usize, bool) {
    let mut acc_width = 0_usize;
    let mut fit_end = 0_usize;
    let mut last_clause_sep: Option<usize> = None;
    let mut last_space: Option<usize> = None;
    let mut last_delim_end: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        let ch_width = char_display_width(ch);
        if acc_width + ch_width > limit {
            break;
        }
        acc_width += ch_width;
        let end = idx + ch.len_utf8();
        fit_end = end;

        if ch == ' ' && idx > 0 {
            last_space = Some(idx);
            if acc_width >= limit / 2 && text[end..].starts_with("· ") {
                last_clause_sep = Some(idx);
            }
        } else if matches!(ch, '/' | '-' | '_' | '.') && end < text.len() {
            last_delim_end = Some(end);
        }
    }

    if let Some(clause_idx) = last_clause_sep {
        return (clause_idx, true);
    }
    if let Some(space_idx) = last_space {
        return (space_idx, true);
    }
    if let Some(delim_end) = last_delim_end {
        return (delim_end, false);
    }
    if fit_end > 0 {
        return (fit_end, false);
    }

    let first_len = text.chars().next().map(char::len_utf8).unwrap_or(0);
    (first_len, false)
}

/// Strips all allowed user-supplied strings (including wrapped continuations) from `text`.
///
/// Accepts `text: &str` and `allowed_user_strings: &[&str]`. Includes both collapsed
/// [`sanitize_terminal_text`] and space-preserving [`sanitize_terminal_identifier`] forms so
/// filenames with repeated spaces are stripped cleanly without merging adjacent tokens. Cannot fail.
fn strip_allowed_user_strings(text: &str, allowed_user_strings: &[&str]) -> String {
    let mut allowed: Vec<String> = Vec::with_capacity(allowed_user_strings.len() * 2);
    for &s in allowed_user_strings {
        let collapsed = sanitize_terminal_text(s);
        if !collapsed.is_empty() {
            allowed.push(collapsed);
        }
        let ident = sanitize_terminal_identifier(s);
        if !ident.trim().is_empty() {
            allowed.push(ident);
        }
    }
    allowed.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    allowed.dedup();

    let mut scrubbed = text.to_string();
    for item in &allowed {
        scrubbed = blank_ascii_case_insensitive(&scrubbed, item);
        scrubbed = blank_across_continuation_wraps(&scrubbed, item);
        if display_width(item) > COLUMN_WIDTHS[0] {
            scrubbed = blank_wrapped_version_column(&scrubbed, item);
        }
    }
    scrubbed
}

/// Replaces all ASCII case-insensitive occurrences of `needle` in `haystack` with spaces.
///
/// Accepts `haystack: &str` and `needle: &str`. Preserves non-ASCII characters and line structure
/// outside matched ranges. Cannot fail.
fn blank_ascii_case_insensitive(haystack: &str, needle: &str) -> String {
    if needle.is_empty() || needle.len() > haystack.len() {
        return haystack.to_string();
    }

    let hay_chars: Vec<(usize, char)> = haystack.char_indices().collect();
    let needle_lower: Vec<char> = needle.chars().map(|c| c.to_ascii_lowercase()).collect();
    let n_len = needle_lower.len();
    if n_len == 0 || n_len > hay_chars.len() {
        return haystack.to_string();
    }

    let mut masked = vec![false; hay_chars.len()];
    let mut i = 0;
    while i + n_len <= hay_chars.len() {
        let matches =
            (0..n_len).all(|j| hay_chars[i + j].1.to_ascii_lowercase() == needle_lower[j]);
        if matches {
            for flag in &mut masked[i..i + n_len] {
                *flag = true;
            }
            i += n_len;
        } else {
            i += 1;
        }
    }

    let mut out = String::with_capacity(haystack.len());
    for (idx, (_, ch)) in hay_chars.into_iter().enumerate() {
        if masked[idx] && ch != '\n' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Blanks occurrences of `needle` that were split across `"\n  "` header continuation wraps.
///
/// Accepts `haystack: &str` and `needle: &str`. Maps characters across continuation joins without
/// disturbing newline boundaries outside matched spans. Cannot fail.
fn blank_across_continuation_wraps(haystack: &str, needle: &str) -> String {
    let needle_lower: Vec<char> = needle.chars().map(|c| c.to_ascii_lowercase()).collect();
    if needle_lower.is_empty() {
        return haystack.to_string();
    }

    let hay_chars: Vec<(usize, char)> = haystack.char_indices().collect();
    let mut view: Vec<(usize, char)> = Vec::with_capacity(hay_chars.len());
    let mut idx = 0;
    while idx < hay_chars.len() {
        if hay_chars[idx].1 == '\n'
            && idx + 2 < hay_chars.len()
            && hay_chars[idx + 1].1 == ' '
            && hay_chars[idx + 2].1 == ' '
        {
            idx += 3;
            continue;
        }
        view.push((idx, hay_chars[idx].1));
        idx += 1;
    }

    let n_len = needle_lower.len();
    if n_len > view.len() {
        return haystack.to_string();
    }

    let mut masked = vec![false; hay_chars.len()];
    let mut i = 0;
    while i + n_len <= view.len() {
        let matches = (0..n_len).all(|j| view[i + j].1.to_ascii_lowercase() == needle_lower[j]);
        if matches {
            for &(orig_idx, _) in &view[i..i + n_len] {
                masked[orig_idx] = true;
            }
            i += n_len;
        } else {
            i += 1;
        }
    }

    let mut out = String::with_capacity(haystack.len());
    for (pos, (_, ch)) in hay_chars.into_iter().enumerate() {
        if masked[pos] && ch != '\n' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Blanks occurrences of a long `Version` cell string wrapped across consecutive column-0 lines.
///
/// Accepts `haystack: &str` and `needle: &str`. Matches wrapped `COLUMN_WIDTHS[0]` chunks from
/// both [`wrap_identifier_chunks`] (with and without recommended `" *"`) and [`wrap_cell_text`]
/// starting at column 0 of consecutive lines and blanks only those exact column-0 prefixes.
/// Cannot fail.
fn blank_wrapped_version_column(haystack: &str, needle: &str) -> String {
    let mut chunk_variants = vec![
        wrap_identifier_chunks(needle, COLUMN_WIDTHS[0], COLUMN_WIDTHS[0]),
        wrap_identifier_chunks(&format!("{needle} *"), COLUMN_WIDTHS[0], COLUMN_WIDTHS[0]),
        wrap_cell_text(needle, COLUMN_WIDTHS[0]),
    ];
    chunk_variants.retain(|chunks| chunks.len() > 1);
    if chunk_variants.is_empty() {
        return haystack.to_string();
    }

    let mut lines: Vec<String> = haystack.split('\n').map(str::to_string).collect();
    for chunks in chunk_variants {
        let c_len = chunks.len();
        if c_len > lines.len() {
            continue;
        }

        let mut start = 0;
        while start + c_len <= lines.len() {
            let all_match = (0..c_len).all(|offset| {
                let line_prefix = &lines[start + offset];
                let chunk = &chunks[offset];
                line_prefix.len() >= chunk.len()
                    && line_prefix.is_char_boundary(chunk.len())
                    && line_prefix[..chunk.len()].eq_ignore_ascii_case(chunk)
            });
            if all_match {
                for offset in 0..c_len {
                    let chunk_len = chunks[offset].len();
                    let rest = lines[start + offset][chunk_len..].to_string();
                    let spaces = " ".repeat(chunks[offset].chars().count());
                    lines[start + offset] = format!("{spaces}{rest}");
                }
                start += c_len;
            } else {
                start += 1;
            }
        }
    }

    lines.join("\n")
}

/// Performs a token-aware search for `needle` inside an already-lowercased `haystack`.
///
/// Accepts `haystack_lower: &str` and `needle_lower: &str`. Returns `true` only when `needle_lower`
/// occurs bounded on both sides by start/end of text or a non-identifier character (outside ASCII
/// alphanumerics and `'_'`). Cannot fail.
fn contains_identifier_token(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return false;
    }

    let bytes = haystack_lower.as_bytes();
    let mut search_from = 0;
    while let Some(rel) = haystack_lower[search_from..].find(needle_lower) {
        let start = search_from + rel;
        let end = start + needle_lower.len();
        let left_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
        while search_from < haystack_lower.len() && !haystack_lower.is_char_boundary(search_from) {
            search_from += 1;
        }
    }
    false
}

/// Reports whether a byte belongs to an ASCII identifier token (`[A-Za-z0-9_]`).
///
/// Accepts `byte: u8`. Returns `true` for ASCII alphanumeric bytes and `b'_'`. Cannot fail.
fn is_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

#[cfg(test)]
mod tests {
    use super::*;
    use glassbox_calc::{
        AttentionKind, ComputeCeilings, FfnKind, GeometryCompleteness, GpuRank, KvQuantFormat,
        LayerGeometry, SetupSummary, WorkloadSpec,
    };

    /// Builds a realistic unified-memory [`ProjectionReport`] fixture for presenter tests.
    ///
    /// Accepts no arguments. Returns a multi-row [`ProjectionReport`] covering `Fits`, `TightFit`,
    /// `RamOffloadSlow`, and `DoesNotFit` verdicts. Cannot fail.
    fn sample_multi_verdict_report() -> ProjectionReport {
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
            assumptions: vec!["Assumed Q8_0 KV cache".to_string()],
            observed_artifacts: Vec::new(),
            auxiliary_artifacts: Vec::new(),
        };

        let hardware = HardwareProfile {
            profile_id: "test-host".to_string(),
            display_name: "Apple M3 Max".to_string(),
            memory_topology: MemoryTopology::Unified {
                total_bytes: 64 * 1024 * 1024 * 1024,
                gpu_working_set_bytes: 48 * 1024 * 1024 * 1024,
                sustained_bw_gb_s: Some(320.0),
                peak_bw_gb_s: Some(400.0),
            },
            interconnect_bw_gb_s: None,
            interconnect_latency_us: None,
            nvme_read_gb_s: Some(6.0),
            compute_ceilings: ComputeCeilings::default(),
            supported_hw_quants: vec!["FP8".to_string()],
            free_disk_bytes: Some(184 * 1024 * 1024 * 1024),
            probe_confidence: ProbeConfidence::Exact,
            notes: vec!["Unified Metal working set".to_string()],
        };

        let setup = SetupSummary {
            primary_allocator: AllocatorModel::LlamaCppUnified,
            compare_engines: false,
            workload: WorkloadSpec {
                target_ctx: 32_768,
                concurrency: 2,
                kv_quant: KvQuantFormat::Q8_0,
                task_profile: TaskProfile::StandardChat,
                ..WorkloadSpec::default()
            },
            effective_ctx: 32_768,
            ctx_capped_to_model_max: false,
        };

        let rows = vec![
            make_row(
                "row:q4",
                "Q4_K_M (projected)",
                RowOrigin::Projected,
                "Q4_K_M",
                21 * 1024 * 1024 * 1024,
                Some(true),
                Verdict::Fits,
                (6.2 * GIB) as i64,
                65_536,
                32_768,
                Some(SpeedRange {
                    low_tok_s: 35.0,
                    high_tok_s: 48.0,
                }),
                Some(68.0),
                Some(TaskDurationEstimate {
                    minutes_low: 18.0,
                    minutes_high: 18.0,
                    input_tokens: 8_192,
                    output_tokens: 4_096,
                    thinking_tokens: None,
                    visible_tokens: None,
                    includes_thinking: false,
                }),
                EvidenceSource::Interpolated,
                vec!["rcpt-001".to_string()],
            ),
            make_row(
                "row:q8",
                "Q8_0 (projected)",
                RowOrigin::Projected,
                "Q8_0",
                36 * 1024 * 1024 * 1024,
                Some(true),
                Verdict::TightFit,
                (0.9 * GIB) as i64,
                32_768,
                16_384,
                Some(SpeedRange {
                    low_tok_s: 18.0,
                    high_tok_s: 24.0,
                }),
                Some(36.0),
                None,
                EvidenceSource::MeasuredMatch,
                vec!["rcpt-002".to_string()],
            ),
            make_row(
                "row:fp16",
                "BF16",
                RowOrigin::Observed,
                "BF16",
                65 * 1024 * 1024 * 1024,
                Some(true),
                Verdict::RamOffloadSlow,
                -(10.0 * GIB) as i64,
                16_384,
                8_192,
                Some(SpeedRange {
                    low_tok_s: 4.5,
                    high_tok_s: 7.2,
                }),
                Some(12.0),
                None,
                EvidenceSource::RegimeEstimated,
                Vec::new(),
            ),
            make_row(
                "row:huge",
                "FP32 (projected)",
                RowOrigin::Projected,
                "FP32",
                130 * 1024 * 1024 * 1024,
                Some(true),
                Verdict::DoesNotFit,
                -(80.0 * GIB) as i64,
                0,
                0,
                None,
                None,
                None,
                EvidenceSource::UnknownBandwidth,
                Vec::new(),
            ),
        ];

        ProjectionReport::new(
            model,
            hardware,
            setup,
            rows,
            Some("row:q4".to_string()),
            Vec::new(),
        )
    }

    /// Helper constructing a customizable [`ProjectionRow`] for presenter unit tests.
    ///
    /// Accepts row identity, sizing, verdict, speed, and provenance parameters. Returns a fully
    /// populated [`ProjectionRow`]. Cannot fail.
    #[allow(clippy::too_many_arguments)]
    fn make_row(
        row_id: &str,
        label: &str,
        origin: RowOrigin,
        quant_id: &str,
        download_bytes: u64,
        disk_fits: Option<bool>,
        verdict: Verdict,
        headroom_bytes: i64,
        max_single_ctx: u64,
        guaranteed_ctx: u64,
        estimated: Option<SpeedRange>,
        theoretical: Option<f64>,
        task_duration: Option<TaskDurationEstimate>,
        evidence_source: EvidenceSource,
        receipt_ids: Vec<String>,
    ) -> ProjectionRow {
        let pool = PoolBudget {
            pool_id: "unified".to_string(),
            kind: PoolKind::Unified,
            capacity_bytes: 64 * 1024 * 1024 * 1024,
            usable_bytes: 48 * 1024 * 1024 * 1024,
            weights_bytes: download_bytes,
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
            serving_peak_bytes: 24 * 1024 * 1024 * 1024,
            startup_peak_bytes: 25 * 1024 * 1024 * 1024,
            binding_peak_bytes: 25 * 1024 * 1024 * 1024,
            headroom_bytes,
            mapped_bytes: Some(download_bytes),
            physical_resident_bytes: Some(24 * 1024 * 1024 * 1024),
            gpu_visible_bytes: Some(24 * 1024 * 1024 * 1024),
        };

        ProjectionRow {
            row_id: row_id.to_string(),
            display_label: label.to_string(),
            origin,
            quant_id: quant_id.to_string(),
            artifact_id: None,
            download_bytes,
            disk_fits,
            placement: PlacementPlan {
                allocator: AllocatorModel::LlamaCppUnified,
                verdict,
                tight_margin_bytes: 4 * 1024 * 1024 * 1024,
                gpu_pools: Vec::new(),
                unified_pool: Some(pool),
                host_ram: None,
                gpu_layers_offloaded: if verdict == Verdict::RamOffloadSlow {
                    32
                } else {
                    64
                },
                total_layers: 64,
                alpha_gpu: if verdict == Verdict::RamOffloadSlow {
                    0.5
                } else {
                    1.0
                },
                max_single_request_ctx: max_single_ctx,
                guaranteed_ctx_at_concurrency: guaranteed_ctx,
                kv_bytes_per_token_full: 65_536,
                recurrent_state_per_seq_bytes: 0,
                nvme_disk_footprint_bytes: download_bytes,
                nvme_inference_fetch_bytes_per_step: 0,
                binding_pool_id: "unified".to_string(),
                headroom_bytes,
                notes: Vec::new(),
            },
            speed: SpeedForecast {
                theoretical_per_seq_tok_s: theoretical,
                theoretical_aggregate_tok_s: theoretical.map(|v| v * 2.0),
                theoretical_prefill_tok_s: theoretical.map(|v| v * 6.0),
                estimated_per_seq_tok_s: estimated,
                estimated_aggregate_tok_s: estimated.map(|r| SpeedRange {
                    low_tok_s: r.low_tok_s * 1.8,
                    high_tok_s: r.high_tok_s * 1.8,
                }),
                estimated_prefill_tok_s: estimated.map(|r| SpeedRange {
                    low_tok_s: r.low_tok_s * 5.0,
                    high_tok_s: r.high_tok_s * 5.0,
                }),
                ttft_ms: Some(1250.0),
                ttvt_ms: task_duration
                    .filter(|d| d.includes_thinking)
                    .map(|_| 9800.0),
                task_duration,
                task_duration_unavailable_reason: None,
                evidence_source,
                receipt_ids,
                regime_bounds_used: vec!["sustained_kernel_eff".to_string()],
                unknown_reason: None,
            },
            trade_off_note: "Factual note.".to_string(),
            warnings: Vec::new(),
        }
    }

    #[test]
    /// Verifies default output obeys the 99-col layout, Jargon Firewall, and verdict labels.
    ///
    /// Accepts no arguments. Returns `()` after asserting every line is `<= 100` cols, zero banned
    /// tokens leak, and all four user-facing verdict labels appear. Panics on mismatch.
    fn default_output_respects_width_and_jargon_firewall() {
        let report = sample_multi_verdict_report();
        let text = render_projection_text(&report, false);

        for line in text.lines() {
            assert!(
                display_width(line) <= MAX_DEFAULT_LINE_WIDTH,
                "line exceeded {MAX_DEFAULT_LINE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }

        let violations = find_jargon_firewall_violations(&text, &[]);
        assert!(
            violations.is_empty(),
            "jargon violations found: {violations:?}\n{text}"
        );

        assert!(text.contains("Model: Qwen2.5-32B-Instruct (Qwen/Qwen2.5-32B-Instruct)"));
        assert!(text.contains("Hardware: Apple M3 Max (64 GB unified, 48 GB usable for AI)"));
        assert!(text.contains("Setup: Standard local runner (shared cache), 32K context, 2 chats"));
        assert!(text.contains("Fits (6.2 GB free)"));
        assert!(text.contains("Tight fit (0.9 GB free)"));
        assert!(text.contains("Slow (uses regular RAM)"));
        assert!(text.contains("Does not fit"));
        assert!(text.contains("64K / 2×32K"));
        assert!(text.contains("35-48 tok/s"));
        assert!(text.contains("~18 min"));
        assert!(text.contains("~68 tok/s"));
        assert!(text.contains("Best fit: Q4_K_M (projected) (~21 GB)"));
        assert!(!text.contains("--vram"));
    }

    #[test]
    /// Verifies 150+ char local paths, ANSI escapes, and reasoning durations stay clean and bounded.
    ///
    /// Accepts no arguments. Returns `()` after asserting control-char removal, width bounds,
    /// `incl. thinking` preservation, and local-weight disk-warning omission. Panics on mismatch.
    fn long_local_paths_ansi_sanitization_and_reasoning_wrapping() {
        let mut report = sample_multi_verdict_report();
        let long_path = format!(
            "/media/modelhub/models/models--very-long-org-name--extremely-long-reasoning-checkpoint-name/snapshots/0123456789abcdef0123456789abcdef/{}",
            "qwen3-32b-reasoning-dp4a-Q4_K_M-00001-of-00004.gguf"
        );
        assert!(long_path.len() > 150);

        report.model.display_name = "\x1b[31mQwen3\x1b[0m\nReasoner\x07\x7f".to_string();
        report.model.source_ref = format!("\x1b]0;evil\x07{long_path}");
        report.model.is_reasoning_model = Some(true);
        report.setup.workload.task_profile = TaskProfile::Reasoning;
        report.hardware.free_disk_bytes = Some(2 * 1024 * 1024 * 1024);
        report.hardware.probe_confidence = ProbeConfidence::Partial;
        report.hardware.memory_topology = MemoryTopology::Discrete {
            gpu_ranks: Vec::new(),
            host_ram_total_bytes: 32 * 1024 * 1024 * 1024,
            host_ram_usable_bytes: 28 * 1024 * 1024 * 1024,
            host_ram_bw_gb_s: Some(50.0),
            pcie_bw_gb_s: None,
        };
        report.rows.truncate(1);
        report.rows[0].origin = RowOrigin::Observed;
        report.rows[0].display_label =
            "qwen3-32b-reasoning-dp4a-Q4_K_M-00001-of-00004.gguf".to_string();
        report.rows[0].disk_fits = None;
        report.rows[0].speed.task_duration = Some(TaskDurationEstimate {
            minutes_low: 18.0,
            minutes_high: 22.0,
            input_tokens: 20_480,
            output_tokens: 25_600,
            thinking_tokens: Some(20_480),
            visible_tokens: Some(5_120),
            includes_thinking: true,
        });
        report.rows[0].speed.ttvt_ms = Some(14_500.0);

        let text = render_projection_text(&report, false);
        assert!(!text.contains('\x1b'), "ANSI escape leaked:\n{text}");
        assert!(!text.contains('\x07'), "BEL control char leaked:\n{text}");
        assert!(!text.contains('\x7f'), "DEL control char leaked:\n{text}");
        assert!(text.contains("incl. thinking"));
        assert!(text.contains("--host, --vram, --ram, or --unified"));
        assert!(
            !text.contains("exceeds 2 GB free disk space"),
            "already-local observed file must not trigger download disk warning:\n{text}"
        );

        for line in text.lines() {
            assert!(
                display_width(line) <= MAX_DEFAULT_LINE_WIDTH,
                "line exceeded {MAX_DEFAULT_LINE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }

        let allowed = [
            long_path.as_str(),
            "qwen3-32b-reasoning-dp4a-Q4_K_M-00001-of-00004.gguf",
        ];
        let violations = find_jargon_firewall_violations(&text, &allowed);
        assert!(
            violations.is_empty(),
            "wrapped user strings triggered false positives: {violations:?}\n{text}"
        );
    }

    #[test]
    /// Verifies remote download shortfall emits a concise warning while `download_bytes == 0` omits it.
    ///
    /// Accepts no arguments. Returns `()` after checking remote vs zero-byte disk warnings.
    /// Panics on mismatch.
    fn remote_disk_shortfall_warning_emitted_only_for_remote_nonzero_rows() {
        let mut report = sample_multi_verdict_report();
        report.hardware.free_disk_bytes = Some(10 * 1024 * 1024 * 1024);
        report.rows.truncate(1);
        report.rows[0].disk_fits = Some(false);

        let text = render_projection_text(&report, false);
        assert!(text.contains("Warning: Q4_K_M (projected) needs ~21 GB to download"));

        report.rows[0].download_bytes = 0;
        let zero_text = render_projection_text(&report, false);
        assert!(!zero_text.contains("Warning:"));
    }

    #[test]
    /// Verifies `--verbose` appendix exposes per-pool peaks, `alpha_gpu`, receipts, and `ttft_ms`/`ttvt_ms`.
    ///
    /// Accepts no arguments. Returns `()` after asserting all required engineering fields appear.
    /// Panics on mismatch.
    fn verbose_appendix_exposes_engineering_breakdown() {
        let mut report = sample_multi_verdict_report();
        report.model.is_reasoning_model = Some(true);
        report.rows[0].speed.ttvt_ms = Some(11_200.0);

        let verbose_text = render_projection_text(&report, true);
        assert!(verbose_text.contains("Verbose engineering details:"));
        assert!(verbose_text.contains("startup_peak="));
        assert!(verbose_text.contains("serving_peak="));
        assert!(verbose_text.contains("headroom="));
        assert!(verbose_text.contains("alpha_gpu=1.000"));
        assert!(verbose_text.contains("alpha_gpu=0.500"));
        assert!(verbose_text.contains("evidence_source=Interpolated"));
        assert!(verbose_text.contains("receipt_ids=[rcpt-001]"));
        assert!(verbose_text.contains("regime_bounds=[sustained_kernel_eff]"));
        assert!(verbose_text.contains("Decode (per-sequence):"));
        assert!(verbose_text.contains("Decode (aggregate, Q=2):"));
        assert!(verbose_text.contains("ttft_ms=1250.0 ms, ttvt_ms=11200.0 ms"));
    }

    #[test]
    /// Verifies `find_jargon_firewall_violations` catches case-insensitive tokens while ignoring allowed strings.
    ///
    /// Accepts no arguments. Returns `()` after testing positive and negative firewall cases.
    /// Panics on mismatch.
    fn jargon_firewall_scanner_is_case_insensitive_and_token_aware() {
        let leaked = "Model: user/dp4a-repo\nEngine: llamacppunified\nDetail: kv_lora_rank=512 (alpha_gpu)\n";
        let violations = find_jargon_firewall_violations(leaked, &["user/dp4a-repo"]);
        assert!(violations.contains(&"LlamaCppUnified".to_string()));
        assert!(violations.contains(&"kv_lora_rank".to_string()));
        assert!(violations.contains(&"alpha_gpu".to_string()));
        assert!(!violations.contains(&"dp4a".to_string()));

        let multi_gpu = HardwareProfile {
            profile_id: "tp2".to_string(),
            display_name: "Dual GPU".to_string(),
            memory_topology: MemoryTopology::Discrete {
                gpu_ranks: vec![
                    GpuRank {
                        rank_index: 0,
                        name: "GPU 0".to_string(),
                        vram_total_bytes: 24 * 1024 * 1024 * 1024,
                        vram_usable_bytes: 22 * 1024 * 1024 * 1024,
                        sustained_bw_gb_s: Some(800.0),
                        peak_bw_gb_s: Some(1000.0),
                    },
                    GpuRank {
                        rank_index: 1,
                        name: "GPU 1".to_string(),
                        vram_total_bytes: 24 * 1024 * 1024 * 1024,
                        vram_usable_bytes: 22 * 1024 * 1024 * 1024,
                        sustained_bw_gb_s: Some(800.0),
                        peak_bw_gb_s: Some(1000.0),
                    },
                ],
                host_ram_total_bytes: 64 * 1024 * 1024 * 1024,
                host_ram_usable_bytes: 56 * 1024 * 1024 * 1024,
                host_ram_bw_gb_s: Some(60.0),
                pcie_bw_gb_s: Some(25.0),
            },
            interconnect_bw_gb_s: Some(14.81),
            interconnect_latency_us: Some(5.0),
            nvme_read_gb_s: Some(5.0),
            compute_ceilings: ComputeCeilings::default(),
            supported_hw_quants: vec!["FP8".to_string()],
            free_disk_bytes: Some(500 * 1024 * 1024 * 1024),
            probe_confidence: ProbeConfidence::DeclarativePreset,
            notes: Vec::new(),
        };
        let header = format_hardware_header(&multi_gpu);
        assert!(header.contains("2×24 GB GPU memory, 64 GB RAM"));
        assert!(!header.contains("--vram"));
    }

    #[test]
    /// Verifies `Hardware:` avoids duplicate memory parentheticals and `DoesNotFit` hides tok/s in default text.
    ///
    /// Accepts no arguments. Returns `()` after checking deduplicated hardware headers and `-`
    /// speed cells on `DoesNotFit` rows (while `--verbose` retains full forecast fields).
    /// Panics on mismatch.
    fn hardware_header_deduplicates_memory_and_does_not_fit_hides_tok_s() {
        let mut report = sample_multi_verdict_report();
        report.hardware.display_name = "NVIDIA DGX Spark GB10 (122 GiB Unified)".to_string();
        report.hardware.memory_topology = MemoryTopology::Unified {
            total_bytes: 122 * 1024 * 1024 * 1024,
            gpu_working_set_bytes: 114 * 1024 * 1024 * 1024,
            sustained_bw_gb_s: Some(230.0),
            peak_bw_gb_s: Some(273.0),
        };
        report.rows.truncate(1);
        report.rows[0].placement.verdict = Verdict::DoesNotFit;
        report.rows[0].placement.max_single_request_ctx = 0;
        report.rows[0].speed.estimated_per_seq_tok_s = Some(SpeedRange {
            low_tok_s: 19.0,
            high_tok_s: 26.0,
        });
        report.rows[0].speed.theoretical_per_seq_tok_s = Some(42.0);
        report.recommended_row_id = None;

        let default_text = render_projection_text(&report, false);
        assert!(
            default_text
                .contains("Hardware: NVIDIA DGX Spark GB10 (122 GB unified, 114 GB usable for AI)"),
            "expected deduplicated Hardware header:\n{default_text}"
        );
        assert!(
            !default_text.contains("122 GiB Unified"),
            "redundant parenthetical must be stripped:\n{default_text}"
        );
        assert!(
            !default_text.contains("tok/s"),
            "Does not fit default row must render `-` instead of tok/s:\n{default_text}"
        );

        let verbose_text = render_projection_text(&report, true);
        assert!(
            verbose_text.contains("19.0-26.0 tok/s") && verbose_text.contains("42.0 tok/s"),
            "verbose appendix must preserve full forecast fields:\n{verbose_text}"
        );
    }

    #[test]
    /// Verifies reasoning context-limit `task_duration_unavailable_reason` renders cleanly without duplication or jargon.
    ///
    /// Accepts no arguments. Returns `()` after asserting a 40,960-token reasoning model surfaces
    /// the omitted-duration caveat immediately after `Best fit:`, deduplicates identical report
    /// warnings, obeys the 99-col line budget, passes the Jargon Firewall, and exposes the reason
    /// in `--verbose` mode. Panics on mismatch.
    fn reasoning_task_duration_unavailable_reason_renders_in_footer_and_verbose() {
        let mut report = sample_multi_verdict_report();
        let reason =
            "Reference reasoning task (46080 tokens) exceeds supported chat length (40960 tokens).";
        report.model.is_reasoning_model = Some(true);
        report.model.max_position_embeddings = 40_960;
        report.setup.workload.task_profile = TaskProfile::Reasoning;
        report.setup.workload.concurrency = 1;
        report.setup.effective_ctx = 40_960;
        report.setup.ctx_capped_to_model_max = true;
        report.rows.truncate(1);
        report.rows[0].placement.max_single_request_ctx = 40_960;
        report.rows[0].placement.guaranteed_ctx_at_concurrency = 40_960;
        report.rows[0].speed.task_duration = None;
        report.rows[0].speed.task_duration_unavailable_reason = Some(reason.to_string());
        report.warnings.push(reason.to_string());

        let default_text = render_projection_text(&report, false);
        for line in default_text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "line exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }

        let violations = find_jargon_firewall_violations(&default_text, &[]);
        assert!(
            violations.is_empty(),
            "jargon violations found: {violations:?}\n{default_text}"
        );

        let flattened = default_text.replace("\n  ", " ");
        assert!(
            flattened.contains("Best fit: Q4_K_M (projected) (~21 GB)"),
            "expected Best fit line:\n{default_text}"
        );
        assert!(
            flattened.contains(
                "Note: Reference reasoning task (46080 tokens) exceeds supported chat length (40960 tokens); task duration omitted."
            ),
            "expected reasoning context-limit caveat in default footer:\n{default_text}"
        );
        assert_eq!(
            flattened.matches("46080 tokens").count(),
            1,
            "duplicate warning with same reason text must be suppressed:\n{default_text}"
        );

        let verbose_text = render_projection_text(&report, true);
        assert!(
            verbose_text.contains(&format!("Task duration: unavailable ({reason})")),
            "expected task duration unavailable reason in verbose appendix:\n{verbose_text}"
        );
    }

    #[test]
    /// Verifies `task_duration_unavailable_reason` is suppressed on firewall violations and respects `DoesNotFit` chat length.
    ///
    /// Accepts no arguments. Returns `()` after asserting banned tokens in a reason string are
    /// filtered out of default text and `DoesNotFit` rows with zero viable context render `"-"`.
    /// Panics on mismatch.
    fn task_duration_reason_firewall_filter_and_does_not_fit_chat_length_dash() {
        let mut report = sample_multi_verdict_report();
        report.rows.truncate(1);
        report.rows[0].speed.task_duration = None;
        report.rows[0].speed.task_duration_unavailable_reason =
            Some("Blocked by RegimeEstimated fallback.".to_string());

        let filtered_text = render_projection_text(&report, false);
        assert!(
            find_jargon_firewall_violations(&filtered_text, &[]).is_empty(),
            "jargon in task_duration_unavailable_reason must never leak:\n{filtered_text}"
        );
        assert!(
            !filtered_text.contains("Note:"),
            "jargon-tainted task_duration_unavailable_reason must be omitted:\n{filtered_text}"
        );

        // DoesNotFit with max_single_request_ctx == 0 emits `-` in Chat Length;
        // DoesNotFit with lower viable context > 0 preserves that viable context.
        report.rows[0].placement.verdict = Verdict::DoesNotFit;
        report.rows[0].placement.max_single_request_ctx = 0;
        report.rows[0].placement.guaranteed_ctx_at_concurrency = 0;
        assert_eq!(
            format_chat_length_cell(&report.rows[0].placement, 1),
            vec!["-".to_string()]
        );

        report.rows[0].placement.max_single_request_ctx = 16_384;
        assert_eq!(
            format_chat_length_cell(&report.rows[0].placement, 1),
            vec!["16K".to_string()]
        );

        // When no row is recommended, a shared clean reason on runnable rows still renders,
        // while all-DoesNotFit reports emit no task-duration note.
        let mut no_rec_report = sample_multi_verdict_report();
        no_rec_report.recommended_row_id = None;
        no_rec_report.rows.truncate(1);
        no_rec_report.rows[0].placement.verdict = Verdict::RamOffloadSlow;
        no_rec_report.rows[0].speed.task_duration = None;
        no_rec_report.rows[0].speed.task_duration_unavailable_reason = Some(
            "Reference reasoning task (46080 tokens) exceeds supported chat length (40960 tokens)."
                .to_string(),
        );
        let ram_only_text = render_projection_text(&no_rec_report, false);
        assert!(
            ram_only_text
                .replace("\n  ", " ")
                .contains("Note: Reference reasoning task (46080 tokens) exceeds supported chat length (40960 tokens); task duration omitted."),
            "expected shared task-duration note when recommended_row_id is None:\n{ram_only_text}"
        );
        for line in ram_only_text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "line exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }

        no_rec_report.rows[0].placement.verdict = Verdict::DoesNotFit;
        no_rec_report.rows[0].placement.max_single_request_ctx = 0;
        let oom_text = render_projection_text(&no_rec_report, false);
        assert!(
            !oom_text.contains("Note:"),
            "all-DoesNotFit report must not emit task-duration note:\n{oom_text}"
        );
    }

    #[test]
    /// Verifies colliding observed `display_label`s disambiguate both table and `Best fit:` footer (`75e8cb708984`).
    ///
    /// Accepts no arguments. Reproduces Wave 6's `hf-gguf-ambiguous` fixture
    /// (`Alternate-Q4_K_M.gguf` and `Custom-Q4_K_M.gguf` at `307_712` bytes each), subdirectory
    /// basename collisions, sharded path collisions, and `--compare-engines` on a single observed
    /// artifact. Asserts exact download identity in table and footer, `<= 99` column widths, zero
    /// Jargon Firewall violations, and no unnecessary disambiguation for single-artifact
    /// multi-engine comparison. Panics on mismatch.
    fn colliding_observed_display_labels_disambiguate_table_and_best_fit() {
        use glassbox_calc::ArtifactFormat;

        let make_obs = |id: &str, filenames: Vec<&str>, bytes: u64, label: &str| ObservedArtifact {
            artifact_id: id.to_string(),
            display_label: label.to_string(),
            filenames: filenames.into_iter().map(str::to_string).collect(),
            quant_id: Some(label.to_string()),
            exact_bytes: bytes,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: Some(64),
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        };

        // 1. Wave 6 `hf-gguf-ambiguous` fixture: two distinct Q4_K_M GGUF files at 307_712 bytes.
        let mut report = sample_multi_verdict_report();
        report.model.display_name = "Synthetic-Llama-8B".to_string();
        report.model.source_ref = "community/Custom-GGUF".to_string();
        report.model.observed_artifacts = vec![
            make_obs(
                "file:Alternate-Q4_K_M.gguf",
                vec!["Alternate-Q4_K_M.gguf"],
                307_712,
                "Q4_K_M",
            ),
            make_obs(
                "file:Custom-Q4_K_M.gguf",
                vec!["Custom-Q4_K_M.gguf"],
                307_712,
                "Q4_K_M",
            ),
        ];
        let mut alt_row = make_row(
            "file:Alternate-Q4_K_M.gguf",
            "Q4_K_M",
            RowOrigin::Observed,
            "Q4_K_M",
            307_712,
            None,
            Verdict::Fits,
            (34.3 * GIB) as i64,
            131_072,
            131_072,
            Some(SpeedRange {
                low_tok_s: 71.0,
                high_tok_s: 97.0,
            }),
            Some(120.0),
            None,
            EvidenceSource::RegimeEstimated,
            Vec::new(),
        );
        alt_row.artifact_id = Some("file:Alternate-Q4_K_M.gguf".to_string());
        let mut custom_row = alt_row.clone();
        custom_row.row_id = "file:Custom-Q4_K_M.gguf".to_string();
        custom_row.artifact_id = Some("file:Custom-Q4_K_M.gguf".to_string());
        report.rows = vec![alt_row, custom_row];
        report.recommended_row_id = Some("file:Alternate-Q4_K_M.gguf".to_string());

        let text = render_projection_text(&report, false);
        for line in text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "line exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }
        let violations = find_jargon_firewall_violations(&text, &[]);
        assert!(
            violations.is_empty(),
            "jargon violations found: {violations:?}\n{text}"
        );
        assert!(
            text.contains("Alternate-Q4_K_M.gguf *"),
            "recommended row must show exact disambiguated filename:\n{text}"
        );
        assert!(
            text.contains("Custom-Q4_K_M.gguf"),
            "competing observed row must show exact disambiguated filename:\n{text}"
        );
        assert!(
            text.contains("Best fit: Alternate-Q4_K_M.gguf (301 KB)"),
            "Best fit footer must explicitly identify Alternate-Q4_K_M.gguf:\n{text}"
        );

        // 2. Subdirectory basename collision (both named `model.gguf`, label `Q4_K_M`) falls back
        //    to full relative path and formats `{label} ({path})` when filename lacks label.
        let mut subdir_report = report.clone();
        subdir_report.model.observed_artifacts = vec![
            make_obs(
                "file:v1/model.gguf",
                vec!["v1/model.gguf"],
                307_712,
                "Q4_K_M",
            ),
            make_obs(
                "file:v2/model.gguf",
                vec!["v2/model.gguf"],
                307_712,
                "Q4_K_M",
            ),
        ];
        subdir_report.rows[0].row_id = "file:v1/model.gguf".to_string();
        subdir_report.rows[0].artifact_id = Some("file:v1/model.gguf".to_string());
        subdir_report.rows[1].row_id = "file:v2/model.gguf".to_string();
        subdir_report.rows[1].artifact_id = Some("file:v2/model.gguf".to_string());
        subdir_report.recommended_row_id = Some("file:v1/model.gguf".to_string());

        let subdir_text = render_projection_text(&subdir_report, false);
        for line in subdir_text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "subdir collision line exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }
        assert!(
            find_jargon_firewall_violations(&subdir_text, &[]).is_empty(),
            "jargon violations in subdir collision:\n{subdir_text}"
        );
        assert!(
            subdir_text.contains("Q4_K_M (v1/model.gguf)"),
            "expected full relative path for v1/model.gguf:\n{subdir_text}"
        );
        assert!(
            subdir_text.contains("Q4_K_M (v2/model.gguf)"),
            "expected full relative path for v2/model.gguf:\n{subdir_text}"
        );
        assert!(
            subdir_text.contains("Best fit: Q4_K_M (v1/model.gguf) (301 KB)"),
            "Best fit footer must match subdir-disambiguated label:\n{subdir_text}"
        );

        // 3. Sharded colliding packages wrap cleanly within 24-col Version cell and 99-col grid.
        let mut sharded_report = report.clone();
        let shard_a = "dir_a/Model-Q4_K_M-00001-of-00002.gguf";
        let shard_b = "dir_b/Model-Q4_K_M-00001-of-00002.gguf";
        let mut obs_a = make_obs("file:shard_a", vec![shard_a], 307_712, "Q4_K_M");
        obs_a.is_sharded = true;
        obs_a.shard_count = 2;
        let mut obs_b = make_obs("file:shard_b", vec![shard_b], 307_712, "Q4_K_M");
        obs_b.is_sharded = true;
        obs_b.shard_count = 2;
        sharded_report.model.observed_artifacts = vec![obs_a, obs_b];
        sharded_report.rows[0].row_id = "file:shard_a".to_string();
        sharded_report.rows[0].artifact_id = Some("file:shard_a".to_string());
        sharded_report.rows[1].row_id = "file:shard_b".to_string();
        sharded_report.rows[1].artifact_id = Some("file:shard_b".to_string());
        sharded_report.recommended_row_id = Some("file:shard_a".to_string());

        let sharded_text = render_projection_text(&sharded_report, false);
        for line in sharded_text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "sharded collision line exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }
        assert!(
            sharded_text.contains(&format!("Best fit: {shard_a} (301 KB)")),
            "Best fit footer must identify sharded full path:\n{sharded_text}"
        );

        // 4. `--compare-engines` on a SINGLE observed artifact must NOT trigger disambiguation.
        let mut cmp_report = report.clone();
        cmp_report.setup.compare_engines = true;
        cmp_report.model.observed_artifacts = vec![make_obs(
            "file:Only-Q4_K_M.gguf",
            vec!["Only-Q4_K_M.gguf"],
            307_712,
            "Q4_K_M",
        )];
        cmp_report.rows[0].row_id = "file:Only-Q4_K_M.gguf".to_string();
        cmp_report.rows[0].artifact_id = Some("file:Only-Q4_K_M.gguf".to_string());
        cmp_report.rows[0].display_label = "Q4_K_M".to_string();
        cmp_report.rows[0].placement.allocator = AllocatorModel::LlamaCppUnified;
        cmp_report.rows[1].row_id = "file:Only-Q4_K_M.gguf:vllm".to_string();
        cmp_report.rows[1].artifact_id = Some("file:Only-Q4_K_M.gguf".to_string());
        cmp_report.rows[1].display_label = "Q4_K_M [vllm]".to_string();
        cmp_report.rows[1].placement.allocator = AllocatorModel::VllmPaged;
        cmp_report.recommended_row_id = Some("file:Only-Q4_K_M.gguf".to_string());

        let cmp_text = render_projection_text(&cmp_report, false);
        for line in cmp_text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "compare-engines line exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }
        assert!(
            !cmp_text.contains("Only-Q4_K_M.gguf"),
            "--compare-engines on a single observed artifact must not unnecessarily trigger filename disambiguation:\n{cmp_text}"
        );
        assert!(
            cmp_text.contains("Best fit: Q4_K_M (301 KB)"),
            "single-artifact Best fit footer must remain clean:\n{cmp_text}"
        );
    }

    #[test]
    /// Verifies space-differing remote GGUFs, subdir basename collisions, `--compare-engines`, and post-selection `trim_end()` collisions preserve exact download identity (`fa58dece109d`).
    ///
    /// Accepts no arguments. Exercises:
    /// 1. Two equal-size remote GGUFs differing only by adjacent spaces (`"Model  Q4_K_M.gguf"` vs `"Model Q4_K_M.gguf"`).
    /// 2. Equal basenames in distinct subdirectories (`"a/Model-Q4_K_M.gguf"` vs `"b/Model-Q4_K_M.gguf"`).
    /// 3. `--compare-engines` on both a single observed artifact and space-colliding artifacts.
    /// 4. Post-selection `trim_end()` collision fallback on trailing-space and control-char differences, plus `wrap_text_chunks` multi-space preservation.
    ///
    /// Asserts exact filenames in both table and `Best fit:` footer, max line width `<= 99`, and
    /// zero Jargon Firewall violations. Panics on mismatch.
    fn space_filename_identity_subdir_collision_and_compare_engines_stay_unambiguous() {
        use glassbox_calc::ArtifactFormat;

        let make_obs = |id: &str, filename: &str, bytes: u64, label: &str| ObservedArtifact {
            artifact_id: id.to_string(),
            display_label: label.to_string(),
            filenames: vec![filename.to_string()],
            quant_id: Some(label.to_string()),
            exact_bytes: bytes,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: Some(64),
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        };

        let assert_layout_and_firewall = |text: &str, allowed: &[&str], ctx: &str| {
            for line in text.lines() {
                assert!(
                    display_width(line) <= TABLE_WIDTH,
                    "{ctx}: line exceeded {TABLE_WIDTH} cols ({}): {line}",
                    display_width(line)
                );
            }
            let violations = find_jargon_firewall_violations(text, allowed);
            assert!(
                violations.is_empty(),
                "{ctx}: jargon violations {violations:?}:\n{text}"
            );
        };

        // 1. Two equal-size remote GGUFs differing only by adjacent ASCII spaces.
        let mut base_report = sample_multi_verdict_report();
        base_report.model.display_name = "Space-GGUF".to_string();
        base_report.model.source_ref = "community/Space-GGUF".to_string();
        base_report.model.observed_artifacts = vec![
            make_obs(
                "file:Model  Q4_K_M.gguf",
                "Model  Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
            make_obs(
                "file:Model Q4_K_M.gguf",
                "Model Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
        ];
        let mut double_space_row = make_row(
            "file:Model  Q4_K_M.gguf",
            "Q4_K_M",
            RowOrigin::Observed,
            "Q4_K_M",
            307_712,
            None,
            Verdict::Fits,
            (34.3 * GIB) as i64,
            131_072,
            131_072,
            Some(SpeedRange {
                low_tok_s: 71.0,
                high_tok_s: 97.0,
            }),
            Some(120.0),
            None,
            EvidenceSource::RegimeEstimated,
            Vec::new(),
        );
        double_space_row.artifact_id = Some("file:Model  Q4_K_M.gguf".to_string());
        let mut single_space_row = double_space_row.clone();
        single_space_row.row_id = "file:Model Q4_K_M.gguf".to_string();
        single_space_row.artifact_id = Some("file:Model Q4_K_M.gguf".to_string());
        base_report.rows = vec![double_space_row.clone(), single_space_row.clone()];
        base_report.recommended_row_id = Some("file:Model  Q4_K_M.gguf".to_string());

        let space_text = render_projection_text(&base_report, false);
        assert_layout_and_firewall(
            &space_text,
            &["Model  Q4_K_M.gguf", "Model Q4_K_M.gguf"],
            "remote-space-filename-identity",
        );
        assert!(
            space_text.contains("Model  Q4_K_M.gguf *"),
            "table row must preserve exact double-space filename with recommendation marker:\n{space_text}"
        );
        assert!(
            space_text.contains("Model Q4_K_M.gguf  "),
            "competing table row must preserve exact single-space filename:\n{space_text}"
        );
        assert!(
            space_text.contains("Best fit: Model  Q4_K_M.gguf (301 KB)"),
            "Best fit footer must print exact double-space filename, not the single-space sibling:\n{space_text}"
        );
        assert!(
            !space_text.contains("Best fit: Model Q4_K_M.gguf (301 KB)"),
            "Best fit footer must NOT collapse to the competing single-space filename:\n{space_text}"
        );

        // Verify `wrap_text_chunks` preserves remaining adjacent spaces when breaking on a space run.
        let wrapped = wrap_text_chunks("Alpha  Beta", 6, 6);
        assert_eq!(
            wrapped,
            vec!["Alpha".to_string(), " Beta".to_string()],
            "wrapping at a multi-space run must consume only one break space"
        );
        assert_eq!(wrapped.join(" "), "Alpha  Beta");

        // 2. Equal basenames in distinct subdirectories (`a/Model-Q4_K_M.gguf` vs `b/Model-Q4_K_M.gguf`).
        let mut dir_report = base_report.clone();
        dir_report.model.observed_artifacts = vec![
            make_obs(
                "file:a/Model-Q4_K_M.gguf",
                "a/Model-Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
            make_obs(
                "file:b/Model-Q4_K_M.gguf",
                "b/Model-Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
        ];
        dir_report.rows[0].row_id = "file:a/Model-Q4_K_M.gguf".to_string();
        dir_report.rows[0].artifact_id = Some("file:a/Model-Q4_K_M.gguf".to_string());
        dir_report.rows[1].row_id = "file:b/Model-Q4_K_M.gguf".to_string();
        dir_report.rows[1].artifact_id = Some("file:b/Model-Q4_K_M.gguf".to_string());
        dir_report.recommended_row_id = Some("file:a/Model-Q4_K_M.gguf".to_string());

        let dir_text = render_projection_text(&dir_report, false);
        assert_layout_and_firewall(
            &dir_text,
            &["a/Model-Q4_K_M.gguf", "b/Model-Q4_K_M.gguf"],
            "distinct-subdirs-equal-basename",
        );
        assert!(
            dir_text.contains("a/Model-Q4_K_M.gguf *"),
            "table must show full relative path for a/Model-Q4_K_M.gguf:\n{dir_text}"
        );
        assert!(
            dir_text.contains("b/Model-Q4_K_M.gguf"),
            "table must show full relative path for b/Model-Q4_K_M.gguf:\n{dir_text}"
        );
        assert!(
            dir_text.contains("Best fit: a/Model-Q4_K_M.gguf (301 KB)"),
            "Best fit footer must print exact relative path:\n{dir_text}"
        );

        // 3a. `--compare-engines` on a single observed artifact keeps concise label.
        let mut single_cmp = base_report.clone();
        single_cmp.setup.compare_engines = true;
        single_cmp.model.observed_artifacts = vec![make_obs(
            "file:Model  Q4_K_M.gguf",
            "Model  Q4_K_M.gguf",
            307_712,
            "Q4_K_M",
        )];
        let mut single_cmp_vllm = double_space_row.clone();
        single_cmp_vllm.row_id = "file:Model  Q4_K_M.gguf:vllm".to_string();
        single_cmp_vllm.display_label = "Q4_K_M [vllm]".to_string();
        single_cmp_vllm.placement.allocator = AllocatorModel::VllmPaged;
        single_cmp.rows = vec![double_space_row.clone(), single_cmp_vllm];
        single_cmp.recommended_row_id = Some("file:Model  Q4_K_M.gguf".to_string());

        let single_cmp_text = render_projection_text(&single_cmp, false);
        assert_layout_and_firewall(
            &single_cmp_text,
            &["Model  Q4_K_M.gguf"],
            "compare-engines-single-artifact",
        );
        assert!(
            !single_cmp_text.contains("Model  Q4_K_M.gguf"),
            "single-artifact --compare-engines must not force filename disambiguation:\n{single_cmp_text}"
        );
        assert!(single_cmp_text.contains("Best fit: Q4_K_M (301 KB)"));

        // 3b. `--compare-engines` on space-colliding artifacts disambiguates both engines cleanly.
        let mut multi_cmp = base_report.clone();
        multi_cmp.setup.compare_engines = true;
        let mut double_vllm = double_space_row.clone();
        double_vllm.row_id = "file:Model  Q4_K_M.gguf:vllm".to_string();
        double_vllm.display_label = "Q4_K_M [vllm]".to_string();
        double_vllm.placement.allocator = AllocatorModel::VllmPaged;
        let mut single_vllm = single_space_row.clone();
        single_vllm.row_id = "file:Model Q4_K_M.gguf:vllm".to_string();
        single_vllm.display_label = "Q4_K_M [vllm]".to_string();
        single_vllm.placement.allocator = AllocatorModel::VllmPaged;
        multi_cmp.rows = vec![double_space_row, double_vllm, single_space_row, single_vllm];
        multi_cmp.recommended_row_id = Some("file:Model  Q4_K_M.gguf".to_string());

        let multi_cmp_text = render_projection_text(&multi_cmp, false);
        assert_layout_and_firewall(
            &multi_cmp_text,
            &["Model  Q4_K_M.gguf", "Model Q4_K_M.gguf"],
            "compare-engines-space-colliding",
        );
        assert!(
            multi_cmp_text.contains("Best fit: Model  Q4_K_M.gguf (301 KB)"),
            "compare-engines Best fit must preserve double-space identity:\n{multi_cmp_text}"
        );
        assert!(
            multi_cmp_text.contains("Model  Q4_K_M.gguf")
                && multi_cmp_text.contains("Model Q4_K_M.gguf")
                && multi_cmp_text.contains("[vllm]")
                && !multi_cmp_text.contains("[vLLM]"),
            "compare-engines colliding rows must keep exact space identity without duplicate [vLLM] tag:\n{multi_cmp_text}"
        );

        // 4. Post-selection collision safety check on trailing-space-only and stripped-control-char files.
        let mut trailing_report = base_report.clone();
        trailing_report.model.observed_artifacts = vec![
            make_obs(
                "file:Model-Q4_K_M.gguf ",
                "Model-Q4_K_M.gguf ",
                307_712,
                "Q4_K_M",
            ),
            make_obs(
                "file:\x07Model-Q4_K_M.gguf",
                "\x07Model-Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
        ];
        trailing_report.rows[0].row_id = "file:Model-Q4_K_M.gguf ".to_string();
        trailing_report.rows[0].artifact_id = Some("file:Model-Q4_K_M.gguf ".to_string());
        trailing_report.rows[1].row_id = "file:\x07Model-Q4_K_M.gguf".to_string();
        trailing_report.rows[1].artifact_id = Some("file:\x07Model-Q4_K_M.gguf".to_string());
        trailing_report.recommended_row_id = Some("file:Model-Q4_K_M.gguf ".to_string());

        let trailing_labels = build_disambiguated_row_labels(&trailing_report);
        let lbl_a = trailing_labels
            .get("file:Model-Q4_K_M.gguf ")
            .expect("trailing-space label");
        let lbl_b = trailing_labels
            .get("file:\x07Model-Q4_K_M.gguf")
            .expect("control-char label");
        assert_ne!(
            lbl_a.trim_end(),
            lbl_b.trim_end(),
            "distinct artifacts must never collapse to identical trim_end() labels: {lbl_a:?} vs {lbl_b:?}"
        );
        let trailing_text = render_projection_text(&trailing_report, false);
        assert!(!trailing_text.contains('\x07'));
        assert_layout_and_firewall(&trailing_text, &[], "post-selection-collision-fallback");
    }

    #[test]
    /// Verifies Wave 9-R2 report accuracy: lossless wrapped filenames, nested path retention, double-space local headers, binary-floored context limits, remote `.gguf` disk warnings, and `--compare-engines` shortfall deduplication (`V-IC-02`, `V-IC-10`).
    ///
    /// Accepts no arguments. Exercises:
    /// 1. Wrapped colliding filenames (`Model A*94- F16.gguf` vs `Model A*94-F16.gguf`, `A*142`, and exact 24-col boundary `A*89`/`A*88`) both plain and `--compare-engines`, verifying distinct trimmed 24-col visible chunks and lossless `Best fit:` footers.
    /// 2. Nested `imatrix/Alternate-Q4_K_M.gguf` vs root `Custom-Q4_K_M.gguf` keeping `imatrix/` in table and footer.
    /// 3. `local  source/model.gguf` preserving double spaces in the `Model:` header even across 99-col wraps.
    /// 4. Strict binary-floor `format_tokens_short` (`32000 -> "31K"`, `32767 -> "31K"`, `32768 -> "32K"`).
    /// 5. Remote `community/Custom-GGUF.gguf` with `disk_fits: Some(false)` emitting disk warning, and `--compare-engines` deduplicating shortfall counts (`2` instead of `4`).
    ///
    /// Panics on assertion mismatch.
    fn wave9_r2_report_accuracy_wrapping_paths_tokens_and_disk_warnings() {
        use glassbox_calc::ArtifactFormat;

        let make_obs = |id: &str, filename: &str, bytes: u64, label: &str| ObservedArtifact {
            artifact_id: id.to_string(),
            display_label: label.to_string(),
            filenames: vec![filename.to_string()],
            quant_id: Some(label.to_string()),
            exact_bytes: bytes,
            format: ArtifactFormat::Gguf,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: Some(64),
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        };

        // Helper matching cli-domain-matrix.py's visible 24-col chunk extraction.
        let extract_visible_chunks = |lines: &[String]| -> Vec<String> {
            lines
                .iter()
                .map(|line| {
                    let prefix: String = line.chars().take(COLUMN_WIDTHS[0]).collect();
                    let trimmed = prefix.trim();
                    trimmed.strip_suffix(" *").unwrap_or(trimmed).to_string()
                })
                .collect()
        };

        // 1. Dash-boundary and over-120 wrapped colliding filenames (plain and --compare-engines).
        for repeat_a in [88_usize, 89, 94, 142] {
            let name_spaced = format!("Model {}- F16.gguf", "A".repeat(repeat_a));
            let name_compact = format!("Model {}-F16.gguf", "A".repeat(repeat_a));

            for compare_engines in [false, true] {
                let mut report = sample_multi_verdict_report();
                report.model.display_name = "Wrap-Collision".to_string();
                report.model.source_ref = "community/Wrap-Collision".to_string();
                report.setup.compare_engines = compare_engines;
                report.model.observed_artifacts = vec![
                    make_obs(&format!("file:{name_spaced}"), &name_spaced, 307_712, "F16"),
                    make_obs(
                        &format!("file:{name_compact}"),
                        &name_compact,
                        307_712,
                        "F16",
                    ),
                ];

                let mut row_spaced = make_row(
                    &format!("file:{name_spaced}"),
                    "F16",
                    RowOrigin::Observed,
                    "F16",
                    307_712,
                    Some(true),
                    Verdict::Fits,
                    (34.3 * GIB) as i64,
                    131_072,
                    131_072,
                    Some(SpeedRange {
                        low_tok_s: 71.0,
                        high_tok_s: 97.0,
                    }),
                    Some(120.0),
                    None,
                    EvidenceSource::RegimeEstimated,
                    Vec::new(),
                );
                row_spaced.artifact_id = Some(format!("file:{name_spaced}"));

                let mut row_compact = row_spaced.clone();
                row_compact.row_id = format!("file:{name_compact}");
                row_compact.artifact_id = Some(format!("file:{name_compact}"));

                if compare_engines {
                    let mut row_spaced_vllm = row_spaced.clone();
                    row_spaced_vllm.row_id = format!("file:{name_spaced}:vllm");
                    row_spaced_vllm.display_label = "F16 [vllm]".to_string();
                    row_spaced_vllm.placement.allocator = AllocatorModel::VllmPaged;

                    let mut row_compact_vllm = row_compact.clone();
                    row_compact_vllm.row_id = format!("file:{name_compact}:vllm");
                    row_compact_vllm.display_label = "F16 [vllm]".to_string();
                    row_compact_vllm.placement.allocator = AllocatorModel::VllmPaged;

                    report.rows = vec![row_spaced, row_spaced_vllm, row_compact, row_compact_vllm];
                } else {
                    report.rows = vec![row_spaced, row_compact];
                }
                report.recommended_row_id = Some(format!("file:{name_spaced}"));

                let disambig = build_disambiguated_row_labels(&report);
                let show_tags = compare_engines;
                let primary_spaced_lines =
                    format_version_cell(&report.rows[0], &disambig, true, show_tags);
                let primary_compact_idx = if compare_engines { 2 } else { 1 };
                let primary_compact_lines = format_version_cell(
                    &report.rows[primary_compact_idx],
                    &disambig,
                    false,
                    show_tags,
                );
                assert_ne!(
                    extract_visible_chunks(&primary_spaced_lines),
                    extract_visible_chunks(&primary_compact_lines),
                    "repeat={repeat_a}, cmp={compare_engines}: colliding primary rows must produce distinct 24-col chunks"
                );
                if compare_engines {
                    let vllm_spaced_lines =
                        format_version_cell(&report.rows[1], &disambig, false, show_tags);
                    let vllm_compact_lines =
                        format_version_cell(&report.rows[3], &disambig, false, show_tags);
                    assert_ne!(
                        extract_visible_chunks(&vllm_spaced_lines),
                        extract_visible_chunks(&vllm_compact_lines),
                        "repeat={repeat_a}: colliding vllm rows must produce distinct 24-col chunks"
                    );
                    assert!(
                        vllm_spaced_lines.iter().any(|l| l == "[vllm]"),
                        "vllm tag must remain intact on its own line: {vllm_spaced_lines:?}"
                    );
                }

                let text = render_projection_text(&report, false);
                for line in text.lines() {
                    assert!(
                        display_width(line) <= TABLE_WIDTH,
                        "repeat={repeat_a}, cmp={compare_engines}: line exceeded {TABLE_WIDTH} cols ({}): {line}",
                        display_width(line)
                    );
                }
                let unwrapped_footer = text.replace("\n  ", "");
                assert!(
                    unwrapped_footer.contains(&format!("Best fit: {name_spaced} (301 KB)")),
                    "repeat={repeat_a}, cmp={compare_engines}: Best fit footer lost exact spaced filename:\n{text}"
                );
                let violations = find_jargon_firewall_violations(
                    &text,
                    &[name_spaced.as_str(), name_compact.as_str()],
                );
                assert!(violations.is_empty(), "jargon violations: {violations:?}");
            }
        }

        // 2. Nested `imatrix/Alternate-Q4_K_M.gguf` retains directory prefix even when basename is unique.
        let mut nested_report = sample_multi_verdict_report();
        nested_report.model.source_ref = "community/Nested-GGUF".to_string();
        nested_report.model.observed_artifacts = vec![
            make_obs(
                "file:imatrix/Alternate-Q4_K_M.gguf",
                "imatrix/Alternate-Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
            make_obs(
                "file:Custom-Q4_K_M.gguf",
                "Custom-Q4_K_M.gguf",
                307_712,
                "Q4_K_M",
            ),
        ];
        let mut nested_row = make_row(
            "file:imatrix/Alternate-Q4_K_M.gguf",
            "Q4_K_M",
            RowOrigin::Observed,
            "Q4_K_M",
            307_712,
            Some(true),
            Verdict::Fits,
            (34.3 * GIB) as i64,
            131_072,
            131_072,
            Some(SpeedRange {
                low_tok_s: 71.0,
                high_tok_s: 97.0,
            }),
            Some(120.0),
            None,
            EvidenceSource::RegimeEstimated,
            Vec::new(),
        );
        nested_row.artifact_id = Some("file:imatrix/Alternate-Q4_K_M.gguf".to_string());
        let mut root_row = nested_row.clone();
        root_row.row_id = "file:Custom-Q4_K_M.gguf".to_string();
        root_row.artifact_id = Some("file:Custom-Q4_K_M.gguf".to_string());
        nested_report.rows = vec![nested_row, root_row];
        nested_report.recommended_row_id = Some("file:imatrix/Alternate-Q4_K_M.gguf".to_string());

        let nested_text = render_projection_text(&nested_report, false);
        assert!(
            nested_text.contains("Best fit: imatrix/Alternate-Q4_K_M.gguf (301 KB)"),
            "nested download must retain imatrix/ directory prefix in footer:\n{nested_text}"
        );
        assert!(
            nested_text.contains("imatrix/"),
            "nested download must retain imatrix/ directory prefix in table:\n{nested_text}"
        );

        // 3. `local  source/model.gguf` preserves its double space in `Model:` header (unwrapped and wrapped).
        let mut space_hdr_report = sample_multi_verdict_report();
        space_hdr_report.model.display_name = "Local-Model".to_string();
        space_hdr_report.model.source_ref = "local  source/model.gguf".to_string();
        let space_hdr_text = render_projection_text(&space_hdr_report, false);
        assert!(
            space_hdr_text.contains("local  source/model.gguf"),
            "Model: header must preserve double space in local source_ref:\n{space_hdr_text}"
        );

        let long_spaced_source =
            format!("/media/models/{}/local  source/model.gguf", "x".repeat(80));
        space_hdr_report.model.source_ref = long_spaced_source.clone();
        let wrapped_hdr_text = render_projection_text(&space_hdr_report, false);
        for line in wrapped_hdr_text.lines() {
            assert!(
                display_width(line) <= TABLE_WIDTH,
                "wrapped Model: header exceeded {TABLE_WIDTH} cols ({}): {line}",
                display_width(line)
            );
        }
        assert!(
            wrapped_hdr_text
                .replace("\n  ", "")
                .contains(&long_spaced_source),
            "wrapped Model: header must preserve exact double space losslessly:\n{wrapped_hdr_text}"
        );

        // 4. `format_tokens_short` uses strict binary floor and never rounds up above exact tokens.
        assert_eq!(format_tokens_short(0), "0");
        assert_eq!(format_tokens_short(512), "512");
        assert_eq!(format_tokens_short(1_024), "1K");
        assert_eq!(format_tokens_short(1_535), "1.4K");
        assert_eq!(format_tokens_short(1_536), "1.5K");
        assert_eq!(format_tokens_short(10_239), "9.9K");
        assert_eq!(format_tokens_short(10_240), "10K");
        assert_eq!(format_tokens_short(32_000), "31K");
        assert_eq!(format_tokens_short(32_767), "31K");
        assert_eq!(format_tokens_short(32_768), "32K");
        assert_eq!(format_tokens_short(131_072), "128K");
        assert_eq!(format_tokens_short(1_048_575), "1023K");
        assert_eq!(format_tokens_short(1_048_576), "1M");
        assert_eq!(format_tokens_short(2_000_000), "1.9M");

        // 5. Remote `.gguf` repo (`community/Custom-GGUF.gguf`) with `disk_fits: Some(false)` emits warning.
        assert!(!is_local_source_ref("community/Custom-GGUF.gguf"));
        assert!(!is_local_source_ref("community/Custom-ST.safetensors"));
        assert!(is_local_source_ref("Custom-GGUF.gguf"));
        assert!(is_local_source_ref("./community/Custom-GGUF.gguf"));

        let mut remote_gguf_repo = sample_multi_verdict_report();
        remote_gguf_repo.model.source_ref = "community/Custom-GGUF.gguf".to_string();
        remote_gguf_repo.hardware.free_disk_bytes = Some(10 * 1024 * 1024 * 1024);
        remote_gguf_repo.rows.truncate(1);
        remote_gguf_repo.rows[0].origin = RowOrigin::Observed;
        remote_gguf_repo.rows[0].display_label = "Q4_K_M".to_string();
        remote_gguf_repo.rows[0].artifact_id = Some("file:Custom-Q4_K_M.gguf".to_string());
        remote_gguf_repo.rows[0].disk_fits = Some(false);
        let remote_warn_text = render_projection_text(&remote_gguf_repo, false);
        assert!(
            remote_warn_text.contains(
                "Warning: Q4_K_M needs 21.0 GB to download, which exceeds 10 GB free disk space."
            ),
            "remote .gguf repo with disk_fits=Some(false) must emit disk shortfall warning:\n{remote_warn_text}"
        );

        // 6. `--compare-engines` deduplicates shortfall counts (2 failing downloads across 2 engines -> "2 larger downloads", not "4").
        let mut cmp_disk = sample_multi_verdict_report();
        cmp_disk.setup.compare_engines = true;
        cmp_disk.hardware.free_disk_bytes = Some(25 * 1024 * 1024 * 1024);
        let small_fit = cmp_disk.rows[0].clone(); // 21 GB -> fits
        let mut small_fit_vllm = small_fit.clone();
        small_fit_vllm.row_id = "row:q4:vllm".to_string();
        small_fit_vllm.display_label = "Q4_K_M (projected) [vllm]".to_string();
        small_fit_vllm.placement.allocator = AllocatorModel::VllmPaged;

        let mut med_fail = cmp_disk.rows[1].clone(); // 36 GB -> exceeds 25 GB
        med_fail.disk_fits = Some(false);
        let mut med_fail_vllm = med_fail.clone();
        med_fail_vllm.row_id = "row:q8:vllm".to_string();
        med_fail_vllm.display_label = "Q8_0 (projected) [vllm]".to_string();
        med_fail_vllm.placement.allocator = AllocatorModel::VllmPaged;

        let mut big_fail = cmp_disk.rows[2].clone(); // 65 GB -> exceeds 25 GB
        big_fail.artifact_id = Some("file:model-BF16.gguf".to_string());
        big_fail.disk_fits = Some(false);
        let mut big_fail_vllm = big_fail.clone();
        big_fail_vllm.row_id = "row:fp16:vllm".to_string();
        big_fail_vllm.display_label = "BF16 [vllm]".to_string();
        big_fail_vllm.placement.allocator = AllocatorModel::VllmPaged;

        cmp_disk.rows = vec![
            small_fit,
            small_fit_vllm,
            med_fail,
            med_fail_vllm,
            big_fail,
            big_fail_vllm,
        ];
        let cmp_disk_text = render_projection_text(&cmp_disk, false);
        assert!(
            cmp_disk_text
                .contains("Warning: 2 larger downloads (36 GB+) exceed 25 GB free disk space."),
            "--compare-engines must deduplicate failing download count to 2 (not 4):\n{cmp_disk_text}"
        );
        assert!(
            !cmp_disk_text.contains("4 larger downloads"),
            "must never double-count companion engine rows:\n{cmp_disk_text}"
        );
    }
}
