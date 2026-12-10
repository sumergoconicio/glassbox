//! Module: glassbox-cli offline local model target adapter.
//! File: calc/local.rs.
//! Responsibility: Detect local paths, inspect local GGUF/Safetensors metadata offline without weight reads, and convert inspect facts into glassbox-calc inputs.

#[cfg(test)]
use glassbox_calc::RawFileEntry;
use glassbox_calc::{ArtifactFormat, AuxiliaryArtifact, ObservedArtifact, RawGgufInput};
use glassbox_inspect::models::{
    GgufGeometryRead, LocalModelFacts, ModelFormatKind, ModelReadError, read_local_model_metadata,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Offline inspection bundle produced for a local GGUF file, Ollama blob, snapshot symlink, or Safetensors directory.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalTargetBundle {
    /// Caller-supplied logical filesystem path (preserving HF snapshot paths when used).
    pub logical_path: PathBuf,
    /// Structured local model facts extracted offline without hashing or reading weight payloads.
    pub facts: LocalModelFacts,
}

/// Reports whether a CLI `<TARGET>` string should be routed as a local filesystem path rather than a Hugging Face repo ID.
///
/// Accepts `target: &str`. Returns `false` for empty strings and URLs containing `"://"`. Returns
/// `true` when the path exists on disk (including broken symlinks via `symlink_metadata`) OR looks
/// explicitly path-like (`./`, `../`, `/`, `~/`, Windows drive letter, backslash, or `.gguf` /
/// `.safetensors` suffix) so missing local files fail cleanly as local errors instead of triggering
/// remote Hugging Face requests. Cannot fail.
pub fn is_likely_local_target(target: &str) -> bool {
    let trimmed = target.trim();
    if trimmed.is_empty() || trimmed.contains("://") {
        return false;
    }

    if std::fs::symlink_metadata(trimmed).is_ok() {
        return true;
    }

    if trimmed == "." || trimmed == ".." {
        return true;
    }

    if trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with('/')
        || trimmed.starts_with("~/")
        || trimmed.starts_with(".\\")
        || trimmed.starts_with("..\\")
        || trimmed.starts_with('\\')
    {
        return true;
    }

    let bytes = trimmed.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        return true;
    }

    if trimmed.contains('\\') {
        return true;
    }

    let lower = trimmed.to_ascii_lowercase();
    lower.ends_with(".gguf") || lower.ends_with(".safetensors")
}

/// Inspects a local model file or directory completely offline without reading tensor weight payloads.
///
/// Accepts `path: &Path`. Delegates to [`glassbox_inspect::models::read_local_model_metadata`]
/// (preserving `O_NOFOLLOW`, same-device 1-hop Hugging Face snapshot blob admission, and zero
/// full-file hashing). Returns [`LocalTargetBundle`] on success, or a plain-English error `String`
/// describing why the path was missing, rejected, or unreadable.
pub fn load_local_target(path: &Path) -> Result<LocalTargetBundle, String> {
    let facts = read_local_model_metadata(path).map_err(format_local_read_error)?;
    Ok(LocalTargetBundle {
        logical_path: facts.logical_path.clone(),
        facts,
    })
}

/// Formats a [`ModelReadError`] from `glassbox-inspect` into a clear, plain-English diagnostic.
///
/// Accepts `err: ModelReadError`. Returns an actionable `String` free of internal Rust error
/// formatting. Performs no I/O and cannot fail.
fn format_local_read_error(err: ModelReadError) -> String {
    match err.code {
        "local_path_not_found" => {
            "Local model path was not found. Check the file or directory path and try again."
                .to_string()
        }
        "local_symlink_rejected" => format!(
            "Local model path was rejected for symlink safety: {}.",
            err.message
        ),
        "local_source_changed" => {
            "Local model file changed while its header was being read. Retry once writes complete."
                .to_string()
        }
        _ => err.message,
    }
}

/// Converts a `glassbox-inspect` [`GgufGeometryRead`] into a pure `glassbox-calc` [`RawGgufInput`].
///
/// Accepts `read: &GgufGeometryRead` and `has_complete_package_inventory: bool` indicating whether
/// `read.tensors` spans all shards `1..=N` of the checkpoint (for example, from
/// [`glassbox_inspect::models::LocalPackageFacts::has_complete_gguf_tensor_inventory`] or a
/// complete single-shard scan). Copies all extracted architecture, attention, sliding-window, MLA,
/// RoPE, SSM/GDN, and tensor-inventory fields into [`RawGgufInput`]. When
/// `has_complete_package_inventory` is `true`, preserves package-wide `total_elements`,
/// `total_unpadded_bytes`, and `largest_tensor_bytes` even for split GGUF packages
/// (`split_count > 1`) so directory, shard 1, and shard `k` entrypoints yield identical
/// `total_params`. When `false` on a multi-shard GGUF (such as a remote shard-1 prefix read),
/// withholds shard-local `total_elements` and `total_unpadded_bytes` (`None`) so whole-model
/// parameter counts are derived analytically rather than under-sized to shard 1. Performs no I/O
/// and cannot fail.
pub fn gguf_read_to_raw_input(
    read: &GgufGeometryRead,
    has_complete_package_inventory: bool,
) -> RawGgufInput {
    let facts = &read.facts;
    let tensors = (read.coverage == glassbox_inspect::models::GgufScanCoverage::Complete)
        .then_some(read.tensors.as_ref())
        .flatten();
    let is_multi_shard = facts.split_count.is_some_and(|c| c > 1);
    let use_inventory_totals = has_complete_package_inventory || !is_multi_shard;

    RawGgufInput {
        architecture: facts.architecture.clone(),
        name: facts.name.clone(),
        file_type: facts.file_type,
        vocab_size: facts.vocab_size,
        chat_template_has_thinking: facts.chat_template_has_thinking,
        block_count: facts.block_count,
        embedding_length: facts.embedding_length,
        context_length: facts.context_length,
        feed_forward_length: facts.feed_forward_length,
        expert_count: facts.expert_count,
        expert_used_count: facts.expert_used_count,
        expert_shared_count: facts.expert_shared_count,
        expert_feed_forward_length: facts.expert_feed_forward_length,
        expert_shared_feed_forward_length: facts.expert_shared_feed_forward_length,
        attention_head_count: facts.attention_head_count,
        attention_head_count_kv: facts.attention_head_count_kv,
        attention_head_count_kv_per_layer: facts.attention_head_count_kv_per_layer.clone(),
        attention_key_length: facts.attention_key_length,
        attention_value_length: facts.attention_value_length,
        attention_sliding_window: facts.attention_sliding_window,
        attention_sliding_window_pattern: facts.attention_sliding_window_pattern.clone(),
        attention_kv_lora_rank: facts.attention_kv_lora_rank,
        attention_key_length_mla: facts.attention_key_length_mla,
        attention_value_length_mla: facts.attention_value_length_mla,
        rope_dimension_count: facts.rope_dimension_count,
        rope_original_context_length: facts.rope_original_context_length,
        ssm_inner_size: facts.ssm_inner_size,
        ssm_state_size: facts.ssm_state_size,
        ssm_conv_kernel: facts.ssm_conv_kernel,
        ssm_group_count: facts.ssm_group_count,
        ssm_time_step_rank: facts.ssm_time_step_rank,
        ssm_layer_pattern: facts.ssm_layer_pattern.clone(),
        full_attention_interval: facts.full_attention_interval,
        total_elements: if use_inventory_totals {
            tensors.map(|inv| inv.total_elements)
        } else {
            None
        },
        total_unpadded_bytes: if use_inventory_totals {
            tensors.and_then(|inv| {
                (!inv.has_unknown_dtype_extent)
                    .then_some(inv.total_unpadded_bytes)
                    .flatten()
            })
        } else {
            None
        },
        largest_tensor_bytes: tensors.and_then(|inv| {
            (!inv.has_unknown_dtype_extent)
                .then_some(inv.largest_tensor_bytes)
                .flatten()
        }),
    }
}

/// Converts verified primary and auxiliary files in [`LocalModelFacts`] into `Vec<RawFileEntry>`.
///
/// Accepts `facts: &LocalModelFacts`. Deduplicates entries by filename and sorts deterministically
/// by filename. Returns `Vec<RawFileEntry>` suitable for `glassbox_calc::group_file_tree`.
/// Performs no I/O and cannot fail.
#[cfg(test)]
pub fn local_facts_to_raw_files(facts: &LocalModelFacts) -> Vec<RawFileEntry> {
    let mut seen = BTreeSet::new();
    let mut entries = Vec::new();

    for pkg in &facts.packages {
        for member in &pkg.members {
            if seen.insert(member.filename.clone()) {
                entries.push(RawFileEntry {
                    filename: member.filename.clone(),
                    bytes: member.bytes,
                });
            }
        }
        for aux in &pkg.auxiliaries {
            if seen.insert(aux.filename.clone()) {
                entries.push(RawFileEntry {
                    filename: aux.filename.clone(),
                    bytes: aux.bytes,
                });
            }
        }
    }

    entries.sort_by(|a, b| a.filename.cmp(&b.filename));
    entries
}

/// Converts verified packages in [`LocalModelFacts`] directly into [`ObservedArtifact`]s, [`AuxiliaryArtifact`]s, and warnings.
///
/// Accepts `facts: &LocalModelFacts`. Preserves magic-detected extensionless Ollama GGUF blobs,
/// header-derived quantization hints, package-wide `largest_tensor_bytes` strictly when
/// [`glassbox_inspect::models::LocalPackageFacts::has_complete_gguf_tensor_inventory`] holds AND
/// every tensor encoding has a verified byte extent (`!has_unknown_dtype_extent` and
/// `largest_tensor_bytes.is_some()`, yielding `largest_tensor_is_lower_bound: false` and
/// `uninspected_max_shard_bytes: None`), provable shard-size upper bounds
/// (`largest_tensor_bytes: None`, `largest_tensor_is_lower_bound: true`,
/// `uninspected_max_shard_bytes: Some(max_member_bytes)`) plus factual jargon-free warnings
/// whenever a local GGUF package lacks a complete tensor inventory or contains an unrecognized
/// tensor encoding whose byte extent cannot be verified, and exact single-shard unpadded payload
/// bytes (leaving `tensor_payload_bytes: None` on multi-shard packages so full-package
/// `exact_bytes` across all `1..=N` shards governs sizing). Returns
/// `(observed, auxiliaries, warnings)`. Performs no I/O and cannot fail.
pub fn local_facts_to_observed_artifacts(
    facts: &LocalModelFacts,
) -> (Vec<ObservedArtifact>, Vec<AuxiliaryArtifact>, Vec<String>) {
    let mut observed = Vec::new();
    let mut auxiliaries = Vec::new();
    let mut seen_aux = BTreeSet::new();
    let mut warnings = Vec::new();

    for (pkg_idx, pkg) in facts.packages.iter().enumerate() {
        for aux in &pkg.auxiliaries {
            if seen_aux.insert(aux.filename.clone()) {
                auxiliaries.push(AuxiliaryArtifact {
                    kind: aux.kind.clone(),
                    filename: aux.filename.clone(),
                    bytes: aux.bytes,
                    required_for_workload: false,
                });
            }
        }

        let format = match pkg.format {
            ModelFormatKind::Gguf => ArtifactFormat::Gguf,
            ModelFormatKind::Safetensors => ArtifactFormat::Safetensors,
            ModelFormatKind::Onnx => continue,
        };

        if !pkg.complete {
            let note = pkg.completeness_note.clone().unwrap_or_else(|| {
                "Local model checkpoint appears to be missing one or more shards.".to_string()
            });
            warnings.push(note);
            continue;
        }

        if let Some(note) = pkg
            .completeness_note
            .as_deref()
            .map(str::trim)
            .filter(|n| !n.is_empty())
        {
            warnings.push(note.to_string());
        }

        if pkg.members.is_empty() {
            continue;
        }

        let filenames: Vec<String> = pkg.members.iter().map(|m| m.filename.clone()).collect();
        let exact_bytes = pkg
            .members
            .iter()
            .fold(0_u64, |acc, m| acc.saturating_add(m.bytes));
        let shard_count = u32::try_from(filenames.len()).unwrap_or(u32::MAX);
        let (quant_id, display_label) = resolve_local_quant_and_label(
            pkg.format,
            &filenames,
            facts.config_json.as_deref(),
            pkg.quant_hint.as_deref(),
            &pkg.dtypes,
            pkg_idx,
        );
        let artifact_id = if filenames.len() == 1 {
            format!("local:{}", filenames[0])
        } else {
            format!("local:{}:{}shards", filenames[0], filenames.len())
        };
        let has_complete_gguf_inventory = pkg.has_complete_gguf_tensor_inventory();
        let verified_max = pkg
            .gguf_geometry
            .as_ref()
            .and_then(|g| g.tensors.as_ref())
            .and_then(|inv| {
                (!inv.has_unknown_dtype_extent)
                    .then_some(inv.largest_tensor_bytes)
                    .flatten()
            });
        let tensor_payload_bytes = if has_complete_gguf_inventory {
            pkg.gguf_geometry.as_ref().and_then(|g| {
                if shard_count > 1 || g.facts.split_count.is_some_and(|c| c > 1) {
                    None
                } else {
                    g.tensors.as_ref().and_then(|t| {
                        (!t.has_unknown_dtype_extent)
                            .then_some(t.total_unpadded_bytes)
                            .flatten()
                    })
                }
            })
        } else {
            None
        };
        let (largest_tensor_bytes, largest_tensor_is_lower_bound, uninspected_max_shard_bytes) =
            match pkg.format {
                ModelFormatKind::Gguf if has_complete_gguf_inventory && verified_max.is_some() => {
                    (verified_max, false, None)
                }
                ModelFormatKind::Gguf => {
                    let max_member = pkg
                        .members
                        .iter()
                        .map(|m| m.bytes)
                        .max()
                        .or(Some(exact_bytes));
                    if has_complete_gguf_inventory && verified_max.is_none() {
                        let unknown_dtype = pkg
                            .gguf_geometry
                            .as_ref()
                            .and_then(|g| g.tensors.as_ref())
                            .is_some_and(|inv| inv.has_unknown_dtype_extent);
                        let warning = if unknown_dtype {
                            "GGUF contains an unrecognized tensor encoding; startup memory uses the shard file size as a safe upper bound."
                        } else {
                            "GGUF header did not report a verified largest tensor size; startup memory uses the shard file size as a safe upper bound."
                        };
                        warnings.push(warning.to_string());
                    }
                    (None, true, max_member)
                }
                ModelFormatKind::Safetensors | ModelFormatKind::Onnx => (None, false, None),
            };
        let membership_source = match (format, shard_count > 1) {
            (ArtifactFormat::Gguf, true) => "local_gguf_shards",
            (ArtifactFormat::Gguf, false) => "local_gguf_file",
            (ArtifactFormat::Safetensors, true) => "local_safetensors_shards",
            (ArtifactFormat::Safetensors, false) => "local_safetensors_file",
        };

        observed.push(ObservedArtifact {
            artifact_id,
            display_label,
            filenames,
            quant_id,
            exact_bytes,
            format,
            is_sharded: shard_count > 1,
            shard_count,
            membership_source: membership_source.to_string(),
            tensor_payload_bytes,
            largest_tensor_bytes,
            largest_tensor_is_lower_bound,
            uninspected_max_shard_bytes,
        });
    }

    observed.sort_by(|a, b| {
        a.exact_bytes
            .cmp(&b.exact_bytes)
            .then_with(|| a.artifact_id.cmp(&b.artifact_id))
    });
    auxiliaries.sort_by(|a, b| a.filename.cmp(&b.filename));

    (observed, auxiliaries, warnings)
}

/// Resolves the canonical `quant_id` and clean user-facing `display_label` for a local package.
///
/// Accepts `format: ModelFormatKind`, `filenames`, optional `config_json`, optional header
/// `quant_hint`, observed `dtypes`, and fallback `pkg_idx`. Never allows parent directory names
/// to override verified artifact precision:
/// - For [`ModelFormatKind::Gguf`]: checks explicit delimiter-bounded filename quant tokens first,
///   then verified header/tensor `quant_hint` (filtering out norm-skewed `F32`), and never consults
///   sibling `config.json` or parent directory names.
/// - For [`ModelFormatKind::Safetensors`]: checks explicit filename quant tokens first, then
///   target-owned `config.json` `quantization_config`, then verified merged header `quant_hint`
///   (filtering out norm-skewed `F32`), and never lets parent directory names override header
///   precision.
///
/// Returns `(Option<String>, String)`. Performs no I/O and cannot fail.
fn resolve_local_quant_and_label(
    format: ModelFormatKind,
    filenames: &[String],
    config_json: Option<&[u8]>,
    quant_hint: Option<&str>,
    dtypes: &std::collections::BTreeMap<String, u64>,
    pkg_idx: usize,
) -> (Option<String>, String) {
    if let Some((display, canonical)) = filenames
        .iter()
        .find_map(|name| extract_quant_token_pair(name))
    {
        return (Some(canonical.to_string()), display.to_string());
    }

    if format == ModelFormatKind::Safetensors
        && let Some((display, canonical)) = config_json.and_then(extract_quant_from_config_json)
    {
        return (Some(canonical.to_string()), display.to_string());
    }

    let usable_hint = quant_hint
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .filter(|h| !is_misleading_f32_hint(h, dtypes))
        .map(str::to_string);

    let display_label = usable_hint
        .clone()
        .or_else(|| filenames.first().cloned())
        .unwrap_or_else(|| format!("local-{pkg_idx}"));
    (usable_hint, display_label)
}

/// Reports whether a `"F32"` header hint is likely skewed by norm/scale tensors on a quantized file.
///
/// Accepts `hint: &str` and `dtypes: &BTreeMap<String, u64>`. Returns `true` when `hint` is
/// `"F32"` (case-insensitive) while `dtypes` also contains non-`F32` weight dtypes (such as `U8`,
/// `F8_E4M3`, `BF16`, `F16`, or GGUF quant types), preventing false `F32` labeling. Cannot fail.
fn is_misleading_f32_hint(hint: &str, dtypes: &std::collections::BTreeMap<String, u64>) -> bool {
    if !hint.eq_ignore_ascii_case("f32") {
        return false;
    }
    dtypes
        .keys()
        .any(|dtype| !dtype.eq_ignore_ascii_case("f32"))
}

/// Extracts `(display_label, canonical_quant_id)` from delimiter-bounded tokens in `name`.
///
/// Accepts a filename or directory basename `name: &str`. Matches longest/most-specific patterns
/// first (preserving labels such as `UD-Q4_K_XL`, `MXFP4_MOE`, `PQ2_0`, and `NVFP4`) on
/// non-alphanumeric delimiter boundaries. Returns `Option<(&'static str, &'static str)>`.
/// Performs no I/O and cannot fail.
fn extract_quant_token_pair(name: &str) -> Option<(&'static str, &'static str)> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = base
        .strip_suffix(".gguf")
        .or_else(|| base.strip_suffix(".GGUF"))
        .or_else(|| base.strip_suffix(".safetensors"))
        .or_else(|| base.strip_suffix(".SAFETENSORS"))
        .unwrap_or(base);
    let upper = stem.to_ascii_uppercase();

    const PATTERNS: &[(&str, &str)] = &[
        ("UD-Q4_K_XL", "Q4_K_M"),
        ("UD-Q5_K_XL", "Q5_K_M"),
        ("UD-Q6_K_XL", "Q6_K"),
        ("UD-Q8_K_XL", "Q8_0"),
        ("UD-Q3_K_XL", "Q3_K_M"),
        ("UD-Q2_K_XL", "Q2_0"),
        ("UD-IQ4_XS", "IQ4_XS"),
        ("MXFP4_MOE", "MXFP4"),
        ("MXFP4", "MXFP4"),
        ("NVFP4", "NVFP4"),
        ("PQ2_0", "PQ2_0"),
        ("Q4_K_XL", "Q4_K_M"),
        ("Q4_K_M", "Q4_K_M"),
        ("Q4_K_S", "Q4_K_M"),
        ("Q5_K_M", "Q5_K_M"),
        ("Q5_K_S", "Q5_K_M"),
        ("Q3_K_M", "Q3_K_M"),
        ("Q3_K_L", "Q3_K_M"),
        ("Q3_K_S", "Q3_K_M"),
        ("Q6_K", "Q6_K"),
        ("Q8_0", "Q8_0"),
        ("Q4_0", "Q4_0"),
        ("Q4_1", "Q4_0"),
        ("IQ4_XS", "IQ4_XS"),
        ("IQ4_NL", "Q4_0"),
        ("Q2_0", "Q2_0"),
        ("Q2_K", "Q2_0"),
        ("Q1_0", "Q1_0"),
        ("FP8_E4M3", "FP8"),
        ("F8_E4M3", "FP8"),
        ("FP8", "FP8"),
        ("BF16", "BF16"),
        ("FP16", "F16"),
        ("F16", "F16"),
    ];

    for &(display, canonical) in PATTERNS {
        if has_delimited_quant_token(&upper, display) {
            return Some((display, canonical));
        }
    }
    None
}

/// Checks whether `haystack_upper` contains `token` bounded by start/end or non-alphanumeric delimiters.
///
/// Accepts uppercase `haystack_upper: &str` and uppercase `token: &str`. Returns `true` on a
/// clean delimiter-bounded match, otherwise `false`. Performs no I/O and cannot fail.
fn has_delimited_quant_token(haystack_upper: &str, token: &str) -> bool {
    let bytes = haystack_upper.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack_upper[start..].find(token) {
        let pos = start + rel;
        let end = pos + token.len();
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Inspects `config.json` `quantization_config` for explicit NVFP4, MXFP4, or FP8 metadata.
///
/// Accepts raw `config_json: &[u8]`. Returns `Some((display, canonical))` when `quantization_config`
/// unambiguously names NVFP4, MXFP4, or FP8 quantization; returns `None` otherwise. Never fails.
fn extract_quant_from_config_json(config_json: &[u8]) -> Option<(&'static str, &'static str)> {
    let root: serde_json::Value = serde_json::from_slice(config_json).ok()?;
    let qcfg = root.get("quantization_config").or_else(|| {
        root.get("text_config")
            .and_then(|t| t.get("quantization_config"))
    })?;
    let serialized = qcfg.to_string().to_ascii_lowercase();
    if serialized.contains("nvfp4") {
        Some(("NVFP4", "NVFP4"))
    } else if serialized.contains("mxfp4") {
        Some(("MXFP4", "MXFP4"))
    } else if serialized.contains("fp8") || serialized.contains("f8_e4m3") {
        Some(("FP8", "FP8"))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glassbox_inspect::models::{
        GgufGeometryFacts, GgufScanCoverage, GgufTensorInventory, LocalAuxMemberFact,
        LocalMemberFact, LocalPackageFacts,
    };
    use std::collections::BTreeMap;

    /// Verifies `is_likely_local_target` distinguishes local paths/suffixes from HF URLs and bare repo IDs.
    ///
    /// Accepts no arguments. Returns `()` after testing URLs, bare repos, missing local paths, and
    /// Windows drive prefixes. Panics on assertion mismatch.
    #[test]
    fn likely_local_target_routing_rules() {
        assert!(!is_likely_local_target(""));
        assert!(!is_likely_local_target("meta-llama/Llama-3.1-8B-Instruct"));
        assert!(!is_likely_local_target(
            "https://huggingface.co/bartowski/Qwen2.5-7B-GGUF"
        ));
        assert!(!is_likely_local_target(
            "https://huggingface.co/org/repo/blob/main/model.gguf"
        ));

        assert!(is_likely_local_target("./missing-model.gguf"));
        assert!(is_likely_local_target("../models/llama"));
        assert!(is_likely_local_target("/nonexistent/model-dir"));
        assert!(is_likely_local_target("~/models/qwen"));
        assert!(is_likely_local_target("missing.gguf"));
        assert!(is_likely_local_target("model.safetensors"));
        assert!(is_likely_local_target(r"C:\models\qwen.gguf"));
    }

    /// Verifies `gguf_read_to_raw_input` and `local_facts_to_raw_files` preserve all fields losslessly.
    ///
    /// Accepts no arguments. Returns `()` after checking field-by-field conversion parity.
    /// Panics on assertion mismatch.
    #[test]
    fn conversion_helpers_preserve_geometry_and_files() {
        let facts = GgufGeometryFacts {
            architecture: Some("qwen3".to_string()),
            block_count: Some(36),
            embedding_length: Some(4096),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(8),
            chat_template_has_thinking: true,
            ..GgufGeometryFacts::default()
        };

        let read = GgufGeometryRead {
            facts,
            coverage: GgufScanCoverage::Complete,
            tensors: Some(GgufTensorInventory {
                total_tensors: 291,
                total_elements: 8_000_000_000,
                total_unpadded_bytes: Some(4_500_000_000),
                block_unpadded_bytes: Some(4_000_000_000),
                non_block_unpadded_bytes: Some(500_000_000),
                largest_tensor_bytes: Some(250_000_000),
                by_dtype: BTreeMap::new(),
                has_unknown_dtype_extent: false,
            }),
            dir_end_offset: Some(65_536),
        };

        let raw = gguf_read_to_raw_input(&read, true);
        assert_eq!(raw.architecture.as_deref(), Some("qwen3"));
        assert_eq!(raw.block_count, Some(36));
        assert_eq!(raw.embedding_length, Some(4096));
        assert_eq!(raw.attention_head_count, Some(32));
        assert_eq!(raw.attention_head_count_kv, Some(8));
        assert!(raw.chat_template_has_thinking);
        assert_eq!(raw.total_elements, Some(8_000_000_000));
        assert_eq!(raw.total_unpadded_bytes, Some(4_500_000_000));
        assert_eq!(raw.largest_tensor_bytes, Some(250_000_000));

        let local_facts = LocalModelFacts {
            logical_path: PathBuf::from("/tmp/sha256-ollama-blob"),
            is_directory: false,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![LocalMemberFact {
                    filename: "sha256-ollama-blob".to_string(),
                    bytes: 4_800_000_000,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: Some("Q4_K_M".to_string()),
                dtypes: BTreeMap::new(),
                parameter_count: Some(8_000_000_000),
                gguf_geometry: Some(read),
                auxiliaries: vec![LocalAuxMemberFact {
                    filename: "mmproj-model-f16.gguf".to_string(),
                    kind: "mmproj".to_string(),
                    bytes: 600_000_000,
                }],
            }],
        };

        let raw_files = local_facts_to_raw_files(&local_facts);
        assert_eq!(raw_files.len(), 2);
        assert_eq!(raw_files[0].filename, "mmproj-model-f16.gguf");
        assert_eq!(raw_files[1].filename, "sha256-ollama-blob");

        let (observed, aux, warnings) = local_facts_to_observed_artifacts(&local_facts);
        assert!(warnings.is_empty());
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].quant_id.as_deref(), Some("Q4_K_M"));
        assert_eq!(observed[0].exact_bytes, 4_800_000_000);
        assert_eq!(observed[0].tensor_payload_bytes, Some(4_500_000_000));
        assert_eq!(observed[0].largest_tensor_bytes, Some(250_000_000));
        assert!(!observed[0].largest_tensor_is_lower_bound);
        assert_eq!(observed[0].uninspected_max_shard_bytes, None);
        assert_eq!(aux.len(), 1);
        assert_eq!(aux[0].kind, "mmproj");
    }

    /// Verifies multi-shard GGUF preserves package-wide inventory when complete, withholds shard-1-only totals on remote prefix scans, and surfaces completeness warnings when capped.
    ///
    /// Accepts no arguments. Returns `()` after asserting `gguf_read_to_raw_input` and
    /// `local_facts_to_observed_artifacts` handle complete merged split packages, shard-1-only
    /// prefix scans, capped complete-membership packages, and single-shard GGUF files accurately.
    /// Panics on assertion mismatch.
    #[test]
    fn multi_shard_gguf_withholds_shard_one_totals_while_single_shard_keeps_them() {
        let shared_inventory = GgufTensorInventory {
            total_tensors: 120,
            total_elements: 23_000_000_000,
            total_unpadded_bytes: Some(13_500_000_000),
            block_unpadded_bytes: Some(13_000_000_000),
            non_block_unpadded_bytes: Some(500_000_000),
            largest_tensor_bytes: Some(350_000_000),
            by_dtype: BTreeMap::new(),
            has_unknown_dtype_extent: false,
        };

        let multi_read = GgufGeometryRead {
            facts: GgufGeometryFacts {
                architecture: Some("llama".to_string()),
                block_count: Some(80),
                embedding_length: Some(8192),
                attention_head_count: Some(64),
                attention_head_count_kv: Some(8),
                split_no: Some(0),
                split_count: Some(3),
                ..GgufGeometryFacts::default()
            },
            coverage: GgufScanCoverage::Complete,
            tensors: Some(shared_inventory.clone()),
            dir_end_offset: Some(131_072),
        };

        // Remote shard-1-only prefix scan (`has_complete_package_inventory = false`) withholds totals.
        let multi_raw_partial = gguf_read_to_raw_input(&multi_read, false);
        assert_eq!(multi_raw_partial.total_elements, None);
        assert_eq!(multi_raw_partial.total_unpadded_bytes, None);
        assert_eq!(multi_raw_partial.largest_tensor_bytes, Some(350_000_000));

        // Local complete merged split package (`has_complete_package_inventory = true`) preserves package-wide totals.
        let multi_raw_complete = gguf_read_to_raw_input(&multi_read, true);
        assert_eq!(multi_raw_complete.total_elements, Some(23_000_000_000));
        assert_eq!(
            multi_raw_complete.total_unpadded_bytes,
            Some(13_500_000_000)
        );
        assert_eq!(multi_raw_complete.largest_tensor_bytes, Some(350_000_000));

        let multi_facts = LocalModelFacts {
            logical_path: PathBuf::from("/models/llama-70b-q4_k_m"),
            is_directory: true,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![
                    LocalMemberFact {
                        filename: "llama-70b-Q4_K_M-00001-of-00003.gguf".to_string(),
                        bytes: 14_000_000_000,
                    },
                    LocalMemberFact {
                        filename: "llama-70b-Q4_K_M-00002-of-00003.gguf".to_string(),
                        bytes: 14_000_000_000,
                    },
                    LocalMemberFact {
                        filename: "llama-70b-Q4_K_M-00003-of-00003.gguf".to_string(),
                        bytes: 14_000_000_000,
                    },
                ],
                complete: true,
                completeness_note: None,
                quant_hint: Some("Q4_K_M".to_string()),
                dtypes: BTreeMap::new(),
                parameter_count: None,
                gguf_geometry: Some(multi_read),
                auxiliaries: Vec::new(),
            }],
        };

        let (multi_obs, _, multi_warn) = local_facts_to_observed_artifacts(&multi_facts);
        assert!(multi_warn.is_empty());
        assert_eq!(multi_obs.len(), 1);
        assert!(multi_obs[0].is_sharded);
        assert_eq!(multi_obs[0].shard_count, 3);
        assert_eq!(multi_obs[0].exact_bytes, 42_000_000_000);
        assert_eq!(multi_obs[0].tensor_payload_bytes, None);
        assert_eq!(multi_obs[0].largest_tensor_bytes, Some(350_000_000));
        assert!(!multi_obs[0].largest_tensor_is_lower_bound);
        assert_eq!(multi_obs[0].uninspected_max_shard_bytes, None);

        // Membership-complete split GGUF that hit cumulative metadata cap -> sets provable shard-size upper bound and surfaces warning.
        let capped_read = GgufGeometryRead {
            facts: GgufGeometryFacts {
                architecture: Some("llama".to_string()),
                block_count: Some(80),
                embedding_length: Some(8192),
                split_no: Some(0),
                split_count: Some(3),
                ..GgufGeometryFacts::default()
            },
            coverage: GgufScanCoverage::TruncatedTensorDirectory,
            tensors: None,
            dir_end_offset: None,
        };
        let capped_facts = LocalModelFacts {
            logical_path: PathBuf::from("/models/llama-70b-capped"),
            is_directory: true,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![
                    LocalMemberFact {
                        filename: "llama-70b-Q4_K_M-00001-of-00003.gguf".to_string(),
                        bytes: 12_000_000_000,
                    },
                    LocalMemberFact {
                        filename: "llama-70b-Q4_K_M-00002-of-00003.gguf".to_string(),
                        bytes: 16_000_000_000,
                    },
                    LocalMemberFact {
                        filename: "llama-70b-Q4_K_M-00003-of-00003.gguf".to_string(),
                        bytes: 14_000_000_000,
                    },
                ],
                complete: true,
                completeness_note: Some(
                    "GGUF package metadata cap exceeded; package-wide tensor inventory unavailable"
                        .to_string(),
                ),
                quant_hint: Some("Q4_K_M".to_string()),
                dtypes: BTreeMap::new(),
                parameter_count: None,
                gguf_geometry: Some(capped_read),
                auxiliaries: Vec::new(),
            }],
        };
        let (capped_obs, _, capped_warn) = local_facts_to_observed_artifacts(&capped_facts);
        assert_eq!(capped_obs.len(), 1);
        assert_eq!(capped_obs[0].largest_tensor_bytes, None);
        assert!(capped_obs[0].largest_tensor_is_lower_bound);
        assert_eq!(
            capped_obs[0].uninspected_max_shard_bytes,
            Some(16_000_000_000)
        );
        assert_eq!(capped_obs[0].tensor_payload_bytes, None);
        assert_eq!(capped_warn.len(), 1);
        assert!(capped_warn[0].contains("metadata cap exceeded"));

        let single_read = GgufGeometryRead {
            facts: GgufGeometryFacts {
                architecture: Some("llama".to_string()),
                block_count: Some(32),
                embedding_length: Some(4096),
                attention_head_count: Some(32),
                attention_head_count_kv: Some(8),
                split_no: None,
                split_count: None,
                ..GgufGeometryFacts::default()
            },
            coverage: GgufScanCoverage::Complete,
            tensors: Some(shared_inventory),
            dir_end_offset: Some(65_536),
        };

        let single_raw = gguf_read_to_raw_input(&single_read, true);
        assert_eq!(single_raw.total_elements, Some(23_000_000_000));
        assert_eq!(single_raw.total_unpadded_bytes, Some(13_500_000_000));
        assert_eq!(single_raw.largest_tensor_bytes, Some(350_000_000));

        let single_facts = LocalModelFacts {
            logical_path: PathBuf::from("/models/llama-8b-Q4_K_M.gguf"),
            is_directory: false,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![LocalMemberFact {
                    filename: "llama-8b-Q4_K_M.gguf".to_string(),
                    bytes: 14_000_000_000,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: Some("Q4_K_M".to_string()),
                dtypes: BTreeMap::new(),
                parameter_count: Some(23_000_000_000),
                gguf_geometry: Some(single_read),
                auxiliaries: Vec::new(),
            }],
        };

        let (single_obs, _, single_warn) = local_facts_to_observed_artifacts(&single_facts);
        assert!(single_warn.is_empty());
        assert_eq!(single_obs.len(), 1);
        assert!(!single_obs[0].is_sharded);
        assert_eq!(single_obs[0].shard_count, 1);
        assert_eq!(single_obs[0].exact_bytes, 14_000_000_000);
        assert_eq!(single_obs[0].tensor_payload_bytes, Some(13_500_000_000));
        assert_eq!(single_obs[0].largest_tensor_bytes, Some(350_000_000));
        assert!(!single_obs[0].largest_tensor_is_lower_bound);
        assert_eq!(single_obs[0].uninspected_max_shard_bytes, None);
    }

    /// Verifies clean display labels (`UD-Q4_K_XL`, `MXFP4_MOE`, `PQ2_0`, `NVFP4`) and no forced `F32`.
    ///
    /// Accepts no arguments. Returns `()` after asserting explicit quant tokens win over missing or
    /// norm-skewed `F32` hints and missing hints never fabricate `F32`. Panics on mismatch.
    #[test]
    fn observed_labels_preserve_quant_tokens_and_never_force_f32() {
        let cases = [
            ("Qwen3.6-35B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL", Some("Q4_K_M")),
            ("gpt-oss-20b-MXFP4_MOE.gguf", "MXFP4_MOE", Some("MXFP4")),
            ("bonsai-PQ2_0.gguf", "PQ2_0", Some("PQ2_0")),
        ];
        for (filename, expected_label, expected_quant) in cases {
            let facts = LocalModelFacts {
                logical_path: PathBuf::from(format!("/models/{filename}")),
                is_directory: false,
                config_json: None,
                tokenizer_config_json: None,
                readme_frontmatter: None,
                packages: vec![LocalPackageFacts {
                    format: ModelFormatKind::Gguf,
                    members: vec![LocalMemberFact {
                        filename: filename.to_string(),
                        bytes: 10_000_000_000,
                    }],
                    complete: true,
                    completeness_note: None,
                    quant_hint: None,
                    dtypes: BTreeMap::new(),
                    parameter_count: None,
                    gguf_geometry: None,
                    auxiliaries: Vec::new(),
                }],
            };
            let (obs, _, _) = local_facts_to_observed_artifacts(&facts);
            assert_eq!(obs.len(), 1);
            assert_eq!(obs[0].display_label, expected_label);
            assert_eq!(obs[0].quant_id.as_deref(), expected_quant);
        }

        // Safetensors NVFP4 directory with generic shard filenames and norm-skewed F32 hint.
        let mut mixed_dtypes = BTreeMap::new();
        mixed_dtypes.insert("F32".to_string(), 120);
        mixed_dtypes.insert("U8".to_string(), 96);
        let nvfp4_dir = LocalModelFacts {
            logical_path: PathBuf::from(
                "/media/modelhub/models/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated-NVFP4",
            ),
            is_directory: true,
            config_json: Some(
                br#"{"quantization_config":{"quant_method":"modelopt","format":"nvfp4"}}"#.to_vec(),
            ),
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Safetensors,
                members: vec![LocalMemberFact {
                    filename: "model-00001-of-00002.safetensors".to_string(),
                    bytes: 12_000_000_000,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: Some("F32".to_string()),
                dtypes: mixed_dtypes.clone(),
                parameter_count: None,
                gguf_geometry: None,
                auxiliaries: Vec::new(),
            }],
        };
        let (nvfp4_obs, _, _) = local_facts_to_observed_artifacts(&nvfp4_dir);
        assert_eq!(nvfp4_obs[0].display_label, "NVFP4");
        assert_eq!(nvfp4_obs[0].quant_id.as_deref(), Some("NVFP4"));
        assert_eq!(nvfp4_obs[0].largest_tensor_bytes, None);
        assert!(!nvfp4_obs[0].largest_tensor_is_lower_bound);
        assert_eq!(nvfp4_obs[0].uninspected_max_shard_bytes, None);

        // Unknown file with `quant_hint: None` (and mixed F32+U8) must never force F32.
        let unlabelled = LocalModelFacts {
            logical_path: PathBuf::from("/models/custom-weights.gguf"),
            is_directory: false,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![LocalMemberFact {
                    filename: "custom-weights.gguf".to_string(),
                    bytes: 4_000_000_000,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: None,
                dtypes: mixed_dtypes,
                parameter_count: None,
                gguf_geometry: None,
                auxiliaries: Vec::new(),
            }],
        };
        let (unlabelled_obs, _, _) = local_facts_to_observed_artifacts(&unlabelled);
        assert_eq!(unlabelled_obs[0].quant_id, None);
        assert_ne!(unlabelled_obs[0].display_label, "F32");
    }

    /// Verifies a local GGUF with `has_unknown_dtype_extent = true` uses shard file size as startup upper bound and warns (`2ef25fdae31a`).
    ///
    /// Accepts no arguments. Constructs both a single-shard and a 2-shard `LocalModelFacts` whose
    /// `GgufScanCoverage` is `Complete` while `has_unknown_dtype_extent` is `true`, asserting
    /// `largest_tensor_bytes == None`, `largest_tensor_is_lower_bound == true`,
    /// `uninspected_max_shard_bytes == Some(max_member_bytes)`, and a factual jargon-free warning.
    /// Panics on assertion mismatch.
    #[test]
    fn unrecognized_gguf_dtype_sets_shard_file_size_upper_bound_and_warns() {
        let unknown_read = GgufGeometryRead {
            facts: GgufGeometryFacts {
                architecture: Some("llama".to_string()),
                block_count: Some(32),
                embedding_length: Some(4096),
                attention_head_count: Some(32),
                attention_head_count_kv: Some(8),
                ..GgufGeometryFacts::default()
            },
            coverage: GgufScanCoverage::Complete,
            tensors: Some(GgufTensorInventory {
                total_tensors: 1,
                total_elements: 301_989_888,
                total_unpadded_bytes: None,
                block_unpadded_bytes: None,
                non_block_unpadded_bytes: None,
                largest_tensor_bytes: None,
                by_dtype: BTreeMap::new(),
                has_unknown_dtype_extent: true,
            }),
            dir_end_offset: Some(512),
        };

        let file_size: u64 = 1_152 * 1024 * 1024 + 512;
        let single_facts = LocalModelFacts {
            logical_path: PathBuf::from("/models/unknown-dtype-Q4_K_M.gguf"),
            is_directory: false,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![LocalMemberFact {
                    filename: "unknown-dtype-Q4_K_M.gguf".to_string(),
                    bytes: file_size,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: Some("Q4_K_M".to_string()),
                dtypes: BTreeMap::new(),
                parameter_count: Some(301_989_888),
                gguf_geometry: Some(unknown_read),
                auxiliaries: Vec::new(),
            }],
        };

        let (obs, _, warnings) = local_facts_to_observed_artifacts(&single_facts);
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].largest_tensor_bytes, None);
        assert!(obs[0].largest_tensor_is_lower_bound);
        assert_eq!(obs[0].uninspected_max_shard_bytes, Some(file_size));
        assert_eq!(obs[0].tensor_payload_bytes, None);
        assert!(
            warnings.iter().any(|w| {
                w.contains("unrecognized tensor encoding") && w.contains("shard file size")
            }),
            "expected factual unknown-dtype startup bound warning, got: {warnings:?}"
        );

        // Even if a manually populated inventory reports a stale largest_tensor_bytes while
        // `has_unknown_dtype_extent == true`, `verified_max` must reject it and fall back to max member size.
        let mut stale_read = GgufGeometryRead {
            facts: GgufGeometryFacts {
                architecture: Some("llama".to_string()),
                block_count: Some(32),
                embedding_length: Some(4096),
                split_no: Some(0),
                split_count: Some(2),
                ..GgufGeometryFacts::default()
            },
            coverage: GgufScanCoverage::Complete,
            tensors: Some(GgufTensorInventory {
                total_tensors: 2,
                total_elements: 600_000_000,
                total_unpadded_bytes: Some(50_000_000),
                block_unpadded_bytes: None,
                non_block_unpadded_bytes: None,
                largest_tensor_bytes: Some(18 * 1024 * 1024),
                by_dtype: BTreeMap::new(),
                has_unknown_dtype_extent: true,
            }),
            dir_end_offset: Some(512),
        };
        let raw_stale = gguf_read_to_raw_input(&stale_read, true);
        assert_eq!(raw_stale.largest_tensor_bytes, None);
        assert_eq!(raw_stale.total_unpadded_bytes, None);

        let split_facts = LocalModelFacts {
            logical_path: PathBuf::from("/models/unknown-dtype-split"),
            is_directory: true,
            config_json: None,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![
                    LocalMemberFact {
                        filename: "split-Q4_K_M-00001-of-00002.gguf".to_string(),
                        bytes: 18 * 1024 * 1024,
                    },
                    LocalMemberFact {
                        filename: "split-Q4_K_M-00002-of-00002.gguf".to_string(),
                        bytes: file_size,
                    },
                ],
                complete: true,
                completeness_note: None,
                quant_hint: Some("Q4_K_M".to_string()),
                dtypes: BTreeMap::new(),
                parameter_count: None,
                gguf_geometry: Some({
                    stale_read.tensors.as_mut().unwrap().largest_tensor_bytes = None;
                    stale_read
                }),
                auxiliaries: Vec::new(),
            }],
        };
        let (split_obs, _, split_warnings) = local_facts_to_observed_artifacts(&split_facts);
        assert_eq!(split_obs.len(), 1);
        assert_eq!(split_obs[0].largest_tensor_bytes, None);
        assert!(split_obs[0].largest_tensor_is_lower_bound);
        assert_eq!(split_obs[0].uninspected_max_shard_bytes, Some(file_size));
        assert!(
            split_warnings
                .iter()
                .any(|w| w.contains("unrecognized tensor encoding"))
        );
    }

    /// Verifies parent directory names never override verified GGUF or Safetensors header precision (`V-IC-05`).
    ///
    /// Accepts no arguments. Exercises both directory mode (`gguf-parent-Q8_0`) and explicit-file
    /// mode (`gguf-parent-Q8_0/model.gguf`) for an `F16` GGUF beside an FP8 `config.json`, a
    /// Safetensors directory named `st-parent-Q8_0` with verified `BF16` header precision, and
    /// auxiliary preservation when an indexed Safetensors package carries partitioned sidecars.
    /// Panics on assertion mismatch.
    #[test]
    fn parent_directory_name_never_overrides_verified_artifact_precision_and_keeps_auxiliaries() {
        let mut f16_dtypes = BTreeMap::new();
        f16_dtypes.insert("F16".to_string(), 64);
        let fp8_cfg = Some(br#"{"quantization_config":{"quant_method":"fp8"}}"#.to_vec());

        let dir_gguf = LocalModelFacts {
            logical_path: PathBuf::from("/models/gguf-parent-Q8_0"),
            is_directory: true,
            config_json: fp8_cfg.clone(),
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: vec![LocalMemberFact {
                    filename: "model.gguf".to_string(),
                    bytes: 4_000_000_000,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: Some("F16".to_string()),
                dtypes: f16_dtypes.clone(),
                parameter_count: None,
                gguf_geometry: None,
                auxiliaries: Vec::new(),
            }],
        };
        let mut file_gguf = dir_gguf.clone();
        file_gguf.logical_path = PathBuf::from("/models/gguf-parent-Q8_0/model.gguf");
        file_gguf.is_directory = false;

        let (dir_obs, _, _) = local_facts_to_observed_artifacts(&dir_gguf);
        let (file_obs, _, _) = local_facts_to_observed_artifacts(&file_gguf);
        assert_eq!(dir_obs.len(), 1);
        assert_eq!(file_obs.len(), 1);
        assert_eq!(dir_obs[0].quant_id.as_deref(), Some("F16"));
        assert_eq!(dir_obs[0].display_label, "F16");
        assert_eq!(dir_obs[0].quant_id, file_obs[0].quant_id);
        assert_eq!(dir_obs[0].display_label, file_obs[0].display_label);

        let mut bf16_dtypes = BTreeMap::new();
        bf16_dtypes.insert("BF16".to_string(), 128);
        let st_dir = LocalModelFacts {
            logical_path: PathBuf::from("/models/st-parent-Q8_0"),
            is_directory: true,
            config_json: Some(br#"{"model_type":"llama"}"#.to_vec()),
            tokenizer_config_json: None,
            readme_frontmatter: None,
            packages: vec![LocalPackageFacts {
                format: ModelFormatKind::Safetensors,
                members: vec![LocalMemberFact {
                    filename: "model.safetensors".to_string(),
                    bytes: 8_000_000_000,
                }],
                complete: true,
                completeness_note: None,
                quant_hint: Some("BF16".to_string()),
                dtypes: bf16_dtypes,
                parameter_count: None,
                gguf_geometry: None,
                auxiliaries: vec![
                    LocalAuxMemberFact {
                        filename: "vision.safetensors".to_string(),
                        kind: "vision_tower".to_string(),
                        bytes: 500_000_000,
                    },
                    LocalAuxMemberFact {
                        filename: "mmproj.safetensors".to_string(),
                        kind: "mmproj".to_string(),
                        bytes: 300_000_000,
                    },
                ],
            }],
        };

        let (st_obs, st_aux, _) = local_facts_to_observed_artifacts(&st_dir);
        assert_eq!(st_obs.len(), 1);
        assert_eq!(st_obs[0].quant_id.as_deref(), Some("BF16"));
        assert_eq!(st_obs[0].display_label, "BF16");
        assert_eq!(st_aux.len(), 2);
        assert_eq!(st_aux[0].filename, "mmproj.safetensors");
        assert_eq!(st_aux[1].filename, "vision.safetensors");
        assert!(st_obs.iter().all(|o| {
            !o.filenames
                .iter()
                .any(|f| f.contains("vision") || f.contains("mmproj"))
        }));
    }
}
