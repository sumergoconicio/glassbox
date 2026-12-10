//! Module: glassbox-calc artifact grouping and candidate variant selection.
//! File: variants.rs.
//! Responsibility: Separate auxiliaries, group complete GGUF/Safetensors shards, build candidate variants, and pick the recommended row.

use crate::error::CalcError;
use crate::types::{
    ArtifactFormat, AuxiliaryArtifact, HardwareProfile, KernelRegime, ModelGeometry,
    ObservedArtifact, ProjectionRow, QuantCatalog, QuantSpec, RowOrigin, Verdict,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Hard upper bound on declared shards in one split weight group to prevent `O(N)` diagnostic amplification.
pub const MAX_SHARD_GROUP_COUNT: u32 = 512;

/// Maximum per-group shard warnings emitted by [`group_file_tree`] before summarizing overflow.
const MAX_GROUP_WARNINGS: usize = 32;

/// One raw file path and byte size observed from a Hugging Face repo tree or local directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawFileEntry {
    /// Relative path or filename of the file.
    pub filename: String,
    /// Exact file size in bytes.
    pub bytes: u64,
}

/// Output of [`group_file_tree`] separating primary weight groups, auxiliaries, and warnings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupedArtifacts {
    /// Complete observed primary LLM weight artifacts (single files or verified shard sets).
    pub observed: Vec<ObservedArtifact>,
    /// Auxiliary non-LLM artifacts (`mmproj`, vision towers, draft/MTP weights, LoRA adapters).
    pub auxiliaries: Vec<AuxiliaryArtifact>,
    /// Plain factual warnings (for example, incomplete shard groups excluded from scoring).
    pub warnings: Vec<String>,
}

/// Resolved candidate quantization variant ready for allocator placement and speed forecasting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateVariant {
    /// Stable row identifier (`artifact_id` for observed rows, `"projected:<quant>"` for projected).
    pub row_id: String,
    /// Human-readable label shown in the projection table `Version` column.
    pub display_label: String,
    /// Whether this candidate comes from observed files or analytical quant projection.
    pub origin: RowOrigin,
    /// Single-counted quantization specification governing projected weights and kernel regime.
    pub quant: QuantSpec,
    /// Exact download or disk footprint in bytes.
    pub download_bytes: u64,
    /// Resident weight bytes placed into memory pools.
    pub resident_weight_bytes: u64,
    /// Additional required auxiliary bytes loaded alongside primary weights.
    pub aux_bytes: u64,
    /// Member filenames backing this variant (empty for analytically projected variants).
    pub filenames: Vec<String>,
    /// Largest single tensor payload bytes when known from header inspection.
    pub largest_tensor_bytes: Option<u64>,
    /// True when `largest_tensor_bytes` is only a lower bound from partial shard inspection.
    #[serde(default)]
    pub largest_tensor_is_lower_bound: bool,
    /// Largest file size in bytes among shards whose tensor headers were not inspected.
    #[serde(default)]
    pub uninspected_max_shard_bytes: Option<u64>,
    /// True when the backing files are already present on local disk.
    pub is_local_present: bool,
}

/// Ordered delimiter-bounded quantization token table: `(needle, display_label, canonical_catalog_id)`.
const QUANT_TOKEN_PATTERNS: &[(&str, &str, &str)] = &[
    ("UD-Q4_K_XL", "UD-Q4_K_XL", "Q4_K_M"),
    ("UD-Q5_K_XL", "UD-Q5_K_XL", "Q5_K_M"),
    ("UD-Q6_K_XL", "UD-Q6_K_XL", "Q6_K"),
    ("UD-Q8_K_XL", "UD-Q8_K_XL", "Q8_0"),
    ("UD-Q3_K_XL", "UD-Q3_K_XL", "Q3_K_M"),
    ("UD-Q2_K_XL", "UD-Q2_K_XL", "Q2_0"),
    ("UD-IQ4_XS", "UD-IQ4_XS", "IQ4_XS"),
    ("MXFP4_MOE", "MXFP4_MOE", "MXFP4"),
    ("Q4_K_XL", "Q4_K_XL", "Q4_K_M"),
    ("Q4_K_M", "Q4_K_M", "Q4_K_M"),
    ("Q4_K_S", "Q4_K_S", "Q4_K_M"),
    ("Q5_K_M", "Q5_K_M", "Q5_K_M"),
    ("Q5_K_S", "Q5_K_S", "Q5_K_M"),
    ("Q5_0", "Q5_0", "Q5_K_M"),
    ("Q5_1", "Q5_1", "Q5_K_M"),
    ("Q3_K_M", "Q3_K_M", "Q3_K_M"),
    ("Q3_K_L", "Q3_K_L", "Q3_K_M"),
    ("Q3_K_S", "Q3_K_S", "Q3_K_M"),
    ("IQ3_XXS", "IQ3_XXS", "Q3_K_M"),
    ("IQ3_XS", "IQ3_XS", "Q3_K_M"),
    ("IQ3_M", "IQ3_M", "Q3_K_M"),
    ("IQ3_S", "IQ3_S", "Q3_K_M"),
    ("Q6_K", "Q6_K", "Q6_K"),
    ("Q8_0", "Q8_0", "Q8_0"),
    ("Q4_0", "Q4_0", "Q4_0"),
    ("Q4_1", "Q4_1", "Q4_0"),
    ("IQ4_XS", "IQ4_XS", "IQ4_XS"),
    ("IQ4_NL", "IQ4_NL", "Q4_0"),
    ("PQ2_0", "PQ2_0", "PQ2_0"),
    ("Q2_K_S", "Q2_K_S", "Q2_0"),
    ("Q2_0", "Q2_0", "Q2_0"),
    ("Q2_K", "Q2_K", "Q2_0"),
    ("IQ2_XXS", "IQ2_XXS", "Q2_0"),
    ("IQ2_XS", "IQ2_XS", "Q2_0"),
    ("IQ2_M", "IQ2_M", "Q2_0"),
    ("IQ2_S", "IQ2_S", "Q2_0"),
    ("TQ2_0", "TQ2_0", "Q2_0"),
    ("TQ1_0", "TQ1_0", "Q1_0"),
    ("IQ1_M", "IQ1_M", "Q1_0"),
    ("IQ1_S", "IQ1_S", "Q1_0"),
    ("Q1_0", "Q1_0", "Q1_0"),
    ("NVFP4", "NVFP4", "NVFP4"),
    ("MXFP4", "MXFP4", "MXFP4"),
    ("FP8_E4M3", "FP8", "FP8"),
    ("F8_E4M3", "FP8", "FP8"),
    ("FP8", "FP8", "FP8"),
    ("AWQ", "AWQ", "AWQ"),
    ("GPTQ", "GPTQ", "GPTQ"),
    ("INT4", "INT4", "INT4"),
    ("W4A16", "W4A16", "INT4"),
    ("INT8", "INT8", "INT8"),
    ("W8A8", "W8A8", "INT8"),
    ("BF16", "BF16", "BF16"),
    ("FP16", "F16", "F16"),
    ("F16", "F16", "F16"),
];

/// Parsed canonical shard filename components (`<parent>/<stem>-DDDDD-of-DDDDD.<ext>`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedShard {
    parent: String,
    stem: String,
    index: u32,
    count: u32,
    ext_lower: String,
}

/// Classifies auxiliaries and groups complete GGUF and Safetensors weight artifacts from a file tree.
///
/// Accepts `files: &[RawFileEntry]` and optional `explicit_safetensors_members` sourced from a
/// verified `*.safetensors.index.json` `weight_map`. Separates `mmproj*`, auxiliary vision
/// tower/encoder/projector modules, `draft*`, `mtp*`, and `*adapter*`/`*lora*` into `auxiliaries`
/// across both loose files and explicit Safetensors index members before grouping primary rows,
/// preserves `quant_id: None` for Safetensors groups without an explicit filename quant token so
/// `config.json` provenance is not masked by a placeholder `BF16`, enforces `1..=N` completeness
/// on split GGUF and filename-derived Safetensors shard groups (excluding incomplete groups with
/// warnings), and returns deterministic [`GroupedArtifacts`]. Cannot fail.
pub fn group_file_tree(
    files: &[RawFileEntry],
    explicit_safetensors_members: Option<&[RawFileEntry]>,
) -> GroupedArtifacts {
    let mut observed = Vec::new();
    let mut auxiliaries = Vec::new();
    let mut warnings = Vec::new();
    let mut suppressed_warnings = 0_usize;

    let mut explicit_member_names = BTreeSet::new();
    if let Some(members) = explicit_safetensors_members
        && !members.is_empty()
    {
        let mut sorted_members: Vec<&RawFileEntry> = members.iter().collect();
        sorted_members.sort_by(|a, b| a.filename.cmp(&b.filename));
        let mut filenames = Vec::with_capacity(sorted_members.len());
        let mut total_bytes = 0_u64;
        for entry in sorted_members {
            explicit_member_names.insert(entry.filename.clone());
            if let Some(aux_kind) = classify_auxiliary_kind(&entry.filename) {
                auxiliaries.push(AuxiliaryArtifact {
                    kind: aux_kind.to_string(),
                    filename: entry.filename.clone(),
                    bytes: entry.bytes,
                    required_for_workload: false,
                });
                continue;
            }
            filenames.push(entry.filename.clone());
            total_bytes = total_bytes.saturating_add(entry.bytes);
        }
        if !filenames.is_empty() {
            let quant_id = filenames
                .iter()
                .find_map(|name| infer_quant_id_from_filename(name));
            let label = filenames
                .iter()
                .find_map(|name| infer_display_quant_label_from_filename(name))
                .or_else(|| quant_id.clone())
                .unwrap_or_else(|| "Safetensors".to_string());
            let shard_count = u32::try_from(filenames.len()).unwrap_or(u32::MAX);
            observed.push(ObservedArtifact {
                artifact_id: format!("safetensors:{}", label.to_ascii_lowercase()),
                display_label: label,
                filenames,
                quant_id,
                exact_bytes: total_bytes,
                format: ArtifactFormat::Safetensors,
                is_sharded: shard_count > 1,
                shard_count,
                membership_source: "safetensors_index_weight_map".to_string(),
                tensor_payload_bytes: None,
                largest_tensor_bytes: None,
                largest_tensor_is_lower_bound: false,
                uninspected_max_shard_bytes: None,
            });
        }
    }

    // Group key: (format_ext_lower, parent, stem, declared_count) -> BTreeMap<shard_index, &RawFileEntry>
    let mut shard_groups: BTreeMap<(String, String, String, u32), BTreeMap<u32, &RawFileEntry>> =
        BTreeMap::new();
    let mut single_files: Vec<(&RawFileEntry, ArtifactFormat)> = Vec::new();

    for entry in files {
        if explicit_member_names.contains(&entry.filename) {
            continue;
        }
        let Some(format) = detect_weight_format(&entry.filename) else {
            continue;
        };

        if let Some(aux_kind) = classify_auxiliary_kind(&entry.filename) {
            auxiliaries.push(AuxiliaryArtifact {
                kind: aux_kind.to_string(),
                filename: entry.filename.clone(),
                bytes: entry.bytes,
                required_for_workload: false,
            });
            continue;
        }

        if let Some(shard) = parse_shard_filename(&entry.filename) {
            let group_key = (shard.ext_lower, shard.parent, shard.stem, shard.count);
            let group = shard_groups.entry(group_key).or_default();
            if group.insert(shard.index, entry).is_some() {
                push_bounded_warning(&mut warnings, &mut suppressed_warnings, || {
                    format!(
                        "Duplicate shard index {} detected for '{}'; keeping latest entry.",
                        shard.index, entry.filename
                    )
                });
            }
        } else {
            single_files.push((entry, format));
        }
    }

    // Resolve single unsharded weight files.
    for (entry, format) in single_files {
        let quant_id = infer_quant_id_from_filename(&entry.filename);
        let base = basename_of(&entry.filename);
        let display_label = infer_display_quant_label_from_filename(&entry.filename)
            .or_else(|| quant_id.clone())
            .unwrap_or_else(|| base.to_string());
        observed.push(ObservedArtifact {
            artifact_id: format!("file:{}", entry.filename),
            display_label,
            filenames: vec![entry.filename.clone()],
            quant_id,
            exact_bytes: entry.bytes,
            format,
            is_sharded: false,
            shard_count: 1,
            membership_source: "single_file".to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        });
    }

    // Validate bounded shard count and O(1) 1..=N completeness for every discovered shard group.
    for ((ext_lower, parent, stem, declared_count), members) in shard_groups {
        if declared_count > MAX_SHARD_GROUP_COUNT {
            push_bounded_warning(&mut warnings, &mut suppressed_warnings, || {
                format!(
                    "Excluded {ext_lower} shard group '{stem}': declared {declared_count} shards exceeds maximum supported shard count ({MAX_SHARD_GROUP_COUNT})."
                )
            });
            continue;
        }

        // `parse_shard_filename` enforces `1 <= index <= declared_count` and `BTreeMap` deduplicates keys,
        // so `members.len() == declared_count as usize` is an exact O(1) completeness check.
        let present_count = u32::try_from(members.len()).unwrap_or(u32::MAX);
        if present_count != declared_count {
            let missing_count = declared_count.saturating_sub(present_count);
            push_bounded_warning(&mut warnings, &mut suppressed_warnings, || {
                format!(
                    "Incomplete {ext_lower} shard group '{stem}': found {present_count} of {declared_count} shards (missing {missing_count} of {declared_count} shards); excluded from fit rows."
                )
            });
            continue;
        }

        let format = if ext_lower == "gguf" {
            ArtifactFormat::Gguf
        } else {
            ArtifactFormat::Safetensors
        };
        let mut filenames = Vec::with_capacity(members.len());
        let mut total_bytes = 0_u64;
        for entry in members.values() {
            filenames.push(entry.filename.clone());
            total_bytes = total_bytes.saturating_add(entry.bytes);
        }
        let quant_id = infer_quant_id_from_filename(&stem).or_else(|| {
            filenames
                .iter()
                .find_map(|f| infer_quant_id_from_filename(f))
        });
        let display_label = infer_display_quant_label_from_filename(&stem)
            .or_else(|| {
                filenames
                    .iter()
                    .find_map(|f| infer_display_quant_label_from_filename(f))
            })
            .or_else(|| quant_id.clone())
            .unwrap_or_else(|| stem.clone());
        let qualified_stem = if parent.is_empty() {
            stem.clone()
        } else {
            format!("{parent}/{stem}")
        };
        let membership_source = if format == ArtifactFormat::Gguf {
            "gguf_shard_pattern"
        } else {
            "filename_derived"
        };
        observed.push(ObservedArtifact {
            artifact_id: format!("shards:{qualified_stem}:{declared_count}"),
            display_label,
            filenames,
            quant_id,
            exact_bytes: total_bytes,
            format,
            is_sharded: true,
            shard_count: declared_count,
            membership_source: membership_source.to_string(),
            tensor_payload_bytes: None,
            largest_tensor_bytes: None,
            largest_tensor_is_lower_bound: false,
            uninspected_max_shard_bytes: None,
        });
    }

    if suppressed_warnings > 0 {
        warnings.push(format!(
            "Suppressed {suppressed_warnings} additional shard-grouping warnings (cap: {MAX_GROUP_WARNINGS})."
        ));
    }

    observed.sort_by(|a, b| {
        a.exact_bytes
            .cmp(&b.exact_bytes)
            .then_with(|| a.artifact_id.cmp(&b.artifact_id))
    });
    auxiliaries.sort_by(|a, b| a.filename.cmp(&b.filename));

    GroupedArtifacts {
        observed,
        auxiliaries,
        warnings,
    }
}

/// Selects shard 1 of the smallest non-zero complete primary `.gguf` artifact without building diagnostics.
///
/// Accepts `files: &[RawFileEntry]`. Inspects only `.gguf` entries, applies the exact same
/// auxiliary exclusions (`mmproj`, standalone vision encoder/projector modules, `draft`, `dflash`,
/// `mtp`, `lora`, `adapter`) and bounded `1..=N` (`N <= MAX_SHARD_GROUP_COUNT`) shard completeness
/// rule as [`group_file_tree`], allocates zero warning strings or missing-index lists, and chooses
/// deterministically by non-zero total bytes first, then smallest total bytes, then lexicographical
/// shard-1 path. Returns `Some(filename)` for the selected shard-1 or unsharded GGUF, or `None` if
/// none exist. Cannot fail.
pub fn select_primary_gguf_shard_one(files: &[RawFileEntry]) -> Option<String> {
    let mut shard_groups: BTreeMap<(String, String, u32), BTreeMap<u32, &RawFileEntry>> =
        BTreeMap::new();
    let mut best: Option<(bool, u64, &str)> = None;

    for entry in files {
        if detect_weight_format(&entry.filename) != Some(ArtifactFormat::Gguf) {
            continue;
        }
        if classify_auxiliary_kind(&entry.filename).is_some() {
            continue;
        }
        if let Some(shard) = parse_shard_filename(&entry.filename) {
            if shard.count > MAX_SHARD_GROUP_COUNT {
                continue;
            }
            let key = (shard.parent, shard.stem, shard.count);
            shard_groups
                .entry(key)
                .or_default()
                .insert(shard.index, entry);
        } else {
            let candidate = (entry.bytes == 0, entry.bytes, entry.filename.as_str());
            if best.is_none_or(|cur| candidate < cur) {
                best = Some(candidate);
            }
        }
    }

    for ((_, _, declared_count), members) in shard_groups {
        if members.len() != declared_count as usize {
            continue;
        }
        let Some(shard_one) = members.get(&1) else {
            continue;
        };
        let total_bytes = members
            .values()
            .fold(0_u64, |acc, entry| acc.saturating_add(entry.bytes));
        let candidate = (total_bytes == 0, total_bytes, shard_one.filename.as_str());
        if best.is_none_or(|cur| candidate < cur) {
            best = Some(candidate);
        }
    }

    best.map(|(_, _, path)| path.to_string())
}

/// Maps a GGUF `general.file_type` enum ID (`llama.h` `enum llama_ftype`) to its exact wire label.
///
/// Accepts `file_type: u32`. Mirrors `glassbox-inspect`'s `gguf_file_type_info` 1-to-1 across
/// every recognized `llama_ftype` code (`0 = F32` through `42 = F8_E4M3`). Returns `Some(label)`
/// for recognized IDs or `None` for deprecated, unknown, or sentinel codes (such as `1024`).
/// Cannot fail.
pub fn exact_gguf_file_type_label(file_type: u32) -> Option<&'static str> {
    match file_type {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        36 => Some("TQ1_0"),
        37 => Some("TQ2_0"),
        38 => Some("MXFP4_MOE"),
        39 => Some("NVFP4"),
        40 => Some("Q1_0"),
        41 => Some("Q2_0"),
        42 => Some("F8_E4M3"),
        _ => None,
    }
}

/// Maps an exact GGUF wire label or observed quant tag to its canonical `quant_catalog.json` family ID.
///
/// Accepts `label: &str` (matched ASCII case-insensitively after trimming). Returns `Some(catalog_id)`
/// pointing to a valid embedded `quant_catalog.json` entry for bpw/kernel-regime sizing (for example,
/// `"IQ3_XXS" -> Some("Q3_K_M")`, `"IQ4_NL" -> Some("Q4_0")`, `"F8_E4M3" -> Some("FP8")`), or `None`
/// for uncataloged/unrecognized labels (including `"F32"`). Cannot fail.
pub fn catalog_quant_id_for_label(label: &str) -> Option<&'static str> {
    match label.trim().to_ascii_uppercase().as_str() {
        "BF16" => Some("BF16"),
        "F16" | "FP16" => Some("F16"),
        "FP8" | "FP8_E4M3" | "F8_E4M3" => Some("FP8"),
        "NVFP4" => Some("NVFP4"),
        "MXFP4" | "MXFP4_MOE" => Some("MXFP4"),
        "Q8_0" | "UD-Q8_K_XL" => Some("Q8_0"),
        "Q6_K" | "UD-Q6_K_XL" => Some("Q6_K"),
        "Q5_K_M" | "Q5_K_S" | "Q5_0" | "Q5_1" | "UD-Q5_K_XL" => Some("Q5_K_M"),
        "Q4_K_M" | "Q4_K_S" | "Q4_K_XL" | "UD-Q4_K_XL" => Some("Q4_K_M"),
        "Q4_0" | "Q4_1" | "IQ4_NL" => Some("Q4_0"),
        "IQ4_XS" | "UD-IQ4_XS" => Some("IQ4_XS"),
        "Q3_K_M" | "Q3_K_S" | "Q3_K_L" | "IQ3_XXS" | "IQ3_XS" | "IQ3_S" | "IQ3_M"
        | "UD-Q3_K_XL" => Some("Q3_K_M"),
        "Q2_0" | "Q2_K" | "Q2_K_S" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ2_M" | "TQ2_0"
        | "UD-Q2_K_XL" => Some("Q2_0"),
        "PQ2_0" => Some("PQ2_0"),
        "Q1_0" | "IQ1_S" | "IQ1_M" | "TQ1_0" => Some("Q1_0"),
        _ => None,
    }
}

/// Maps a verified GGUF `general.file_type` enum code to its canonical catalog sizing family ID.
///
/// Accepts `file_type: u32` matching llama.cpp `enum llama_ftype` values. Composes
/// [`exact_gguf_file_type_label`] with [`catalog_quant_id_for_label`] so catalog sizing lookup
/// stays strictly aligned with exact wire labels (`0 = F32` and unknown/sentinel codes return
/// `None`). Use [`exact_gguf_file_type_label`] when preserving the exact observed display tag.
/// Cannot fail.
pub fn quant_id_from_gguf_file_type(file_type: u32) -> Option<&'static str> {
    exact_gguf_file_type_label(file_type).and_then(catalog_quant_id_for_label)
}

/// Infers a canonical quantization identifier from delimiter-bounded filename tokens.
///
/// Accepts `filename: &str` (relative path or basename). Splits tokens on path/delimiter
/// separators and checks canonical quantization patterns (most specific first, mapping
/// dynamic/XL GGUF variants like `UD-Q4_K_XL` to their closest catalog entry). Returns
/// `Some(String)` on match or `None` when no recognized token is present. Cannot fail.
pub fn infer_quant_id_from_filename(filename: &str) -> Option<String> {
    match_quant_token_from_filename(filename).map(|(_, canonical)| canonical.to_string())
}

/// Extracts the exact observed quantization display token from a filename when present.
///
/// Accepts `filename: &str`. Returns specific tags such as `"UD-Q4_K_XL"`, `"MXFP4_MOE"`, or
/// `"PQ2_0"` verbatim so the `Version` column preserves the checkpoint's observed variant label
/// while catalog lookup still uses the canonical quantization ID. Cannot fail.
fn infer_display_quant_label_from_filename(filename: &str) -> Option<String> {
    match_quant_token_from_filename(filename).map(|(display, _)| display.to_string())
}

/// Matches the most specific delimiter-bounded quantization pattern in a filename.
///
/// Accepts `filename: &str`. Strips container suffixes and matches against [`QUANT_TOKEN_PATTERNS`]
/// in specificity order. Returns `Some((display_label, canonical_catalog_id))` or `None`. Cannot fail.
fn match_quant_token_from_filename(filename: &str) -> Option<(&'static str, &'static str)> {
    let base = basename_of(filename);
    let stem = base
        .strip_suffix(".gguf")
        .or_else(|| base.strip_suffix(".GGUF"))
        .or_else(|| base.strip_suffix(".safetensors"))
        .or_else(|| base.strip_suffix(".SAFETENSORS"))
        .unwrap_or(base);
    let upper = stem.to_ascii_uppercase();

    for &(needle, display, canonical) in QUANT_TOKEN_PATTERNS {
        if has_delimited_token(&upper, needle) {
            return Some((display, canonical));
        }
    }
    None
}

/// Analytically estimates projected weight bytes for a model under one single-counted [`QuantSpec`].
///
/// Accepts `geometry: &ModelGeometry` and `quant: &QuantSpec`. Computes effective bits per weight
/// via [`QuantSpec::total_effective_bits_per_weight`] (adding external scales strictly when
/// `includes_scales == false`), applies optional `unquantized_keep_bf16_fraction` when `bpw < 16.0`,
/// and converts to rounded-up bytes. Returns `Ok(u64)` or [`CalcError::ArithmeticOverflow`].
pub fn estimate_projected_weight_bytes(
    geometry: &ModelGeometry,
    quant: &QuantSpec,
) -> Result<u64, CalcError> {
    let base_bpw = quant.total_effective_bits_per_weight();
    let effective_bpw = match quant.unquantized_keep_bf16_fraction {
        Some(keep_frac) if keep_frac > 0.0 && base_bpw < 16.0 => {
            (1.0 - keep_frac) * base_bpw + keep_frac * 16.0
        }
        _ => base_bpw,
    };

    let bytes_f64 = ((geometry.total_params as f64) * effective_bpw / 8.0).ceil();
    if !bytes_f64.is_finite() || bytes_f64 < 0.0 || bytes_f64 > (u64::MAX as f64) {
        return Err(CalcError::ArithmeticOverflow {
            context: "estimate_projected_weight_bytes",
        });
    }
    Ok(bytes_f64 as u64)
}

/// Builds deterministic candidate variants (observed + analytical projected tiers) for evaluation.
///
/// Accepts `geometry`, `catalog`, target `host`, and `is_local_source`. Scores every observed
/// primary artifact using exact observed file bytes. When no observed GGUF artifact exists (for
/// example, BF16/FP8 Safetensors repos or config-only inputs), appends deduplicated analytical
/// projected tiers (`Q8_0`, `Q4_K_M`, `Q4_0`, plus hardware-supported `FP8`/`NVFP4`). Sorts
/// observed variants before projected variants, then by byte size and stable row ID. Cannot fail.
pub fn build_candidate_variants(
    geometry: &ModelGeometry,
    catalog: &QuantCatalog,
    host: &HardwareProfile,
    is_local_source: bool,
) -> Vec<CandidateVariant> {
    let mut candidates = Vec::new();
    let mut seen_quant_ids = BTreeSet::new();
    let aux_bytes = geometry.vision_or_aux_bytes;

    for artifact in &geometry.observed_artifacts {
        // Defense-in-depth: never score standalone auxiliary files as primary LLM variants.
        if is_auxiliary_artifact(artifact) {
            continue;
        }

        let file_match = artifact
            .filenames
            .iter()
            .find_map(|f| match_quant_token_from_filename(f));
        let label_match = match_quant_token_from_filename(&artifact.display_label);

        let inferred_match = file_match.or(label_match);
        let raw_quant_id = artifact.quant_id.as_deref().map(str::trim);
        let raw_is_f32_or_none = raw_quant_id.is_none() || raw_quant_id.is_some_and(is_f32_label);

        let resolved_quant_id = if let Some((inf_disp, inf_canon)) = inferred_match
            && (raw_is_f32_or_none
                || inf_disp.eq_ignore_ascii_case("MXFP4_MOE")
                || inf_disp.eq_ignore_ascii_case("PQ2_0"))
            && !is_unquantized_precision(inf_canon)
        {
            inf_canon.to_string()
        } else if let Some(raw) = raw_quant_id.filter(|s| !s.is_empty()) {
            if catalog.find(raw).is_some() {
                raw.to_string()
            } else if let Some(canon) = catalog_quant_id_for_label(raw) {
                canon.to_string()
            } else if let Some((_, canon)) = match_quant_token_from_filename(raw) {
                canon.to_string()
            } else if let Some((_, canon)) = inferred_match {
                canon.to_string()
            } else {
                raw.to_string()
            }
        } else if let Some((_, canon)) = inferred_match {
            canon.to_string()
        } else if artifact.format == ArtifactFormat::Safetensors {
            "UNKNOWN".to_string()
        } else {
            "Q4_K_M".to_string()
        };

        let quant_spec = catalog
            .find(&resolved_quant_id)
            .cloned()
            .unwrap_or_else(|| fallback_quant_spec(&resolved_quant_id));

        seen_quant_ids.insert(quant_spec.quant_id.to_ascii_lowercase());

        // Preserve specific observed quant labels (e.g., UD-Q4_K_XL, MXFP4_MOE, PQ2_0) on Version column.
        let display_label = resolve_observed_display_label(artifact, file_match, &quant_spec);

        let resident_bytes = artifact
            .tensor_payload_bytes
            .filter(|&b| b > 0)
            .unwrap_or(artifact.exact_bytes);

        candidates.push(CandidateVariant {
            row_id: artifact.artifact_id.clone(),
            display_label,
            origin: RowOrigin::Observed,
            quant: quant_spec,
            download_bytes: artifact.exact_bytes,
            resident_weight_bytes: resident_bytes,
            aux_bytes,
            filenames: artifact.filenames.clone(),
            largest_tensor_bytes: artifact.largest_tensor_bytes,
            largest_tensor_is_lower_bound: artifact.largest_tensor_is_lower_bound
                || artifact.uninspected_max_shard_bytes.is_some(),
            uninspected_max_shard_bytes: artifact.uninspected_max_shard_bytes,
            is_local_present: is_local_source,
        });
    }

    let has_observed_gguf = geometry
        .observed_artifacts
        .iter()
        .filter(|artifact| !is_auxiliary_artifact(artifact))
        .any(|artifact| artifact.format == ArtifactFormat::Gguf);

    let has_local_quantized_safetensors = is_local_source
        && candidates.iter().any(|candidate| {
            !is_unquantized_precision(&candidate.quant.quant_id)
                && !candidate.quant.quant_id.eq_ignore_ascii_case("UNKNOWN")
        });

    if !has_observed_gguf && !has_local_quantized_safetensors {
        let projected_tiers = ["FP8", "NVFP4", "Q8_0", "Q4_K_M", "Q4_0"];
        for tier_id in projected_tiers {
            let Some(spec) = catalog.find(tier_id) else {
                continue;
            };
            if !spec.is_supported_on(host) {
                continue;
            }
            if !seen_quant_ids.insert(spec.quant_id.to_ascii_lowercase()) {
                continue;
            }
            if let Ok(bytes) = estimate_projected_weight_bytes(geometry, spec) {
                candidates.push(CandidateVariant {
                    row_id: format!("projected:{}", spec.quant_id.to_ascii_lowercase()),
                    display_label: format!("{} (projected)", spec.display_name),
                    origin: RowOrigin::Projected,
                    quant: spec.clone(),
                    download_bytes: bytes,
                    resident_weight_bytes: bytes,
                    aux_bytes,
                    filenames: Vec::new(),
                    largest_tensor_bytes: None,
                    largest_tensor_is_lower_bound: false,
                    uninspected_max_shard_bytes: None,
                    is_local_present: false,
                });
            }
        }
    }

    candidates.sort_by(|a, b| {
        let origin_rank = |origin: RowOrigin| match origin {
            RowOrigin::Observed => 0_u8,
            RowOrigin::Projected => 1_u8,
        };
        origin_rank(a.origin)
            .cmp(&origin_rank(b.origin))
            .then_with(|| a.download_bytes.cmp(&b.download_bytes))
            .then_with(|| a.row_id.cmp(&b.row_id))
    });

    candidates
}

/// Selects the recommended row identifier from evaluated [`ProjectionRow`] entries.
///
/// Accepts evaluated `rows`, optional `free_disk_bytes`, and `catalog`. Excludes rows that do not
/// fit cleanly (`DoesNotFit`, `RamOffloadSlow`) or fail available disk space, then prefers
/// [`Verdict::Fits`] over [`Verdict::TightFit`], higher-precision quantizations (lower
/// [`QuantSpec::priority_rank`]), observed rows over projected rows, and larger memory headroom.
/// Returns `Some(row_id)` when at least one row fits cleanly, or `None` otherwise. Cannot fail.
pub fn select_recommended_row(
    rows: &[ProjectionRow],
    free_disk_bytes: Option<u64>,
    catalog: &QuantCatalog,
) -> Option<String> {
    rows.iter()
        .filter(|row| matches!(row.placement.verdict, Verdict::Fits | Verdict::TightFit))
        .filter(|row| match row.disk_fits {
            Some(fits) => fits,
            None => free_disk_bytes.is_none_or(|free| row.download_bytes <= free),
        })
        .min_by(|a, b| {
            let verdict_rank = |v: Verdict| match v {
                Verdict::Fits => 0_u8,
                Verdict::TightFit => 1_u8,
                Verdict::RamOffloadSlow => 2_u8,
                Verdict::DoesNotFit => 3_u8,
            };
            let quant_rank = |quant_id: &str| {
                catalog
                    .find(quant_id)
                    .map(|q| q.priority_rank)
                    .unwrap_or(u32::MAX)
            };
            let origin_rank = |origin: RowOrigin| match origin {
                RowOrigin::Observed => 0_u8,
                RowOrigin::Projected => 1_u8,
            };
            verdict_rank(a.placement.verdict)
                .cmp(&verdict_rank(b.placement.verdict))
                .then_with(|| origin_rank(a.origin).cmp(&origin_rank(b.origin)))
                .then_with(|| quant_rank(&a.quant_id).cmp(&quant_rank(&b.quant_id)))
                .then_with(|| b.placement.headroom_bytes.cmp(&a.placement.headroom_bytes))
                .then_with(|| a.row_id.cmp(&b.row_id))
        })
        .map(|row| row.row_id.clone())
}

/// Detects whether a filename represents a GGUF or Safetensors weight container.
///
/// Accepts `filename: &str`. Returns `Some(ArtifactFormat)` for `.gguf` or `.safetensors`
/// extensions (ASCII case-insensitive), else `None`. Cannot fail.
fn detect_weight_format(filename: &str) -> Option<ArtifactFormat> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        Some(ArtifactFormat::Gguf)
    } else if lower.ends_with(".safetensors") {
        Some(ArtifactFormat::Safetensors)
    } else {
        None
    }
}

/// Classifies whether a weight filename belongs to a non-LLM auxiliary module.
///
/// Accepts `filename: &str`. Inspects prefix, infix, explicit compound auxiliary parent directory
/// segments, standalone vision/visual/clip sidecar stems, and delimiter-bounded tokens across
/// basename and parent path segments for `mmproj`, standalone vision tower/encoder/model/projector
/// modules (`vision_tower`, `vision-tower`, `vision_encoder`, `vision-encoder`, `vision_model`,
/// `vision-model`, `vision_proj`, `vision-proj`, `visual_encoder`, `visual-encoder`, `clip_model`,
/// `clip-model`, `clip_vision`, `clip-vision`, `projector`), parent directories named
/// `vision_tower`, `vision-tower`, `vision_encoder`, `vision-encoder`, `projector`, or `mmproj`
/// (never classifying arbitrary primary weights solely because a parent directory is named
/// `vision` or `visual`), standalone sidecar basenames such as `vision.gguf`, `vision-f16.gguf`,
/// `vision_q8_0.gguf`, `vision.safetensors`, `clip.gguf`, or `clip-f16.gguf` (first token
/// `vision`, `visual`, or `clip` with any remaining tokens strictly precision/quant/dtype/version
/// qualifiers), `draft`, `dflash`, `mtp`, `adapter`, `lora`, and sidecar `*_head.safetensors` /
/// `*-head.safetensors` weights. Preserves primary VLM checkpoints (for example,
/// `Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf`, `vision/Llama-3.2-11B-Vision-Instruct-Q4_K_M.gguf`,
/// `Qwen2.5-VL-7B-Vision-Instruct-Q4_K_M.gguf`, `InternVL2-8B-Vision-Q4_K_M.gguf`, and
/// `Vision-7B-Instruct-Q4_K_M.gguf`) as `None`. Returns `Some(kind)` when auxiliary, else `None`.
/// Cannot fail.
fn classify_auxiliary_kind(filename: &str) -> Option<&'static str> {
    let lower = filename.to_ascii_lowercase();
    let (parent, base) = split_parent_and_base(&lower);
    if base.starts_with("mmproj")
        || base.contains("-mmproj-")
        || base.contains("_mmproj_")
        || base.contains("mmproj")
        || has_delimited_token(&lower, "mmproj")
    {
        return Some("mmproj");
    }
    if has_delimited_token(&lower, "vision_tower")
        || has_delimited_token(&lower, "vision-tower")
        || has_delimited_token(&lower, "vision_encoder")
        || has_delimited_token(&lower, "vision-encoder")
        || has_delimited_token(&lower, "vision_model")
        || has_delimited_token(&lower, "vision-model")
        || has_delimited_token(&lower, "vision_proj")
        || has_delimited_token(&lower, "vision-proj")
        || has_delimited_token(&lower, "visual_encoder")
        || has_delimited_token(&lower, "visual-encoder")
        || has_delimited_token(&lower, "clip_model")
        || has_delimited_token(&lower, "clip-model")
        || has_delimited_token(&lower, "clip_vision")
        || has_delimited_token(&lower, "clip-vision")
        || has_delimited_token(&lower, "projector")
    {
        return Some("vision_tower");
    }
    if !parent.is_empty() {
        for segment in parent.split(['/', '\\']) {
            if segment == "mmproj" {
                return Some("mmproj");
            }
            if matches!(
                segment,
                "vision_tower" | "vision-tower" | "vision_encoder" | "vision-encoder" | "projector"
            ) {
                return Some("vision_tower");
            }
        }
    }
    if is_standalone_vision_sidecar_basename(base) {
        return Some("vision_tower");
    }
    if base.starts_with("draft")
        || has_delimited_token(&lower, "draft")
        || base.starts_with("dflash")
        || has_delimited_token(&lower, "dflash")
    {
        return Some("draft");
    }
    if base.starts_with("mtp")
        || has_delimited_token(&lower, "mtp-head")
        || has_delimited_token(&lower, "mtp_head")
        || has_delimited_token(&lower, "mtp-draft")
        || has_delimited_token(&lower, "mtp_draft")
        || has_delimited_token(&lower, "mtp-predictor")
        || has_delimited_token(&lower, "mtp_predictor")
    {
        return Some("mtp");
    }
    if has_delimited_token(&lower, "adapter") || has_delimited_token(&lower, "lora") {
        return Some("lora");
    }
    if let Some(stem) = base.strip_suffix(".safetensors")
        && (stem.ends_with("_head") || stem.ends_with("-head"))
    {
        return Some("head");
    }
    None
}

/// Reports whether a lowercase weight basename represents a standalone vision, visual, or clip sidecar.
///
/// Accepts `base_lower: &str` (ASCII-lowercased basename). Strips `.gguf`/`.safetensors` and any
/// canonical `-DDDDD-of-DDDDD` shard suffix, splits the stem on `-`, `_`, `.`, and space, and
/// returns `true` when the first token is `"vision"`, `"visual"`, or `"clip"` and every remaining
/// token (if any) is strictly a precision, quant, dtype, or version token. Returns `false`
/// otherwise so primary VLM checkpoints such as `Vision-7B-Instruct-Q4_K_M.gguf` remain primary.
/// Cannot fail.
fn is_standalone_vision_sidecar_basename(base_lower: &str) -> bool {
    let stem_no_ext = base_lower
        .strip_suffix(".gguf")
        .or_else(|| base_lower.strip_suffix(".safetensors"))
        .unwrap_or(base_lower);
    let stem = strip_canonical_shard_suffix(stem_no_ext);
    let mut tokens = stem
        .split(['-', '_', '.', ' '])
        .filter(|tok| !tok.is_empty());
    let Some(first) = tokens.next() else {
        return false;
    };
    if !matches!(first, "vision" | "visual" | "clip") {
        return false;
    }
    tokens.all(is_sidecar_precision_or_version_token)
}

/// Strips a trailing canonical `-DDDDD-of-DDDDD` 5-digit shard suffix from an extensionless stem.
///
/// Accepts `stem: &str` without file extension. Returns the non-empty prefix preceding
/// `-DDDDD-of-DDDDD` when a canonical 15-byte shard suffix is present, or `stem` unchanged.
/// Cannot fail.
fn strip_canonical_shard_suffix(stem: &str) -> &str {
    if stem.len() >= 16 {
        let split_at = stem.len() - 15;
        if stem.is_char_boundary(split_at) {
            let bytes = &stem.as_bytes()[split_at..];
            if bytes.len() == 15
                && bytes[0] == b'-'
                && &bytes[6..10] == b"-of-"
                && bytes[1..6].iter().all(u8::is_ascii_digit)
                && bytes[10..15].iter().all(u8::is_ascii_digit)
            {
                return &stem[..split_at];
            }
        }
    }
    stem
}

/// Reports whether a lowercase stem token is strictly a precision, quant, dtype, or version qualifier.
///
/// Accepts `token: &str` (ASCII-lowercased). Used by [`is_standalone_vision_sidecar_basename`] so
/// standalone vision sidecars (`vision-f16.gguf`, `vision_q8_0.gguf`, `clip-f16.gguf`) classify as
/// auxiliary while primary VLM checkpoints (`Vision-7B-Instruct-Q4_K_M.gguf`) remain primary.
/// Returns `true` for recognized qualifier tokens, else `false`. Cannot fail.
fn is_sidecar_precision_or_version_token(token: &str) -> bool {
    matches!(
        token,
        "f32"
            | "fp32"
            | "float32"
            | "f16"
            | "fp16"
            | "float16"
            | "bf16"
            | "bfloat16"
            | "fp8"
            | "f8"
            | "e4m3"
            | "e4m3fn"
            | "e5m2"
            | "q8"
            | "q6"
            | "q5"
            | "q4"
            | "q3"
            | "q2"
            | "q1"
            | "k"
            | "m"
            | "s"
            | "l"
            | "xs"
            | "xxs"
            | "xl"
            | "0"
            | "1"
            | "iq4"
            | "iq3"
            | "iq2"
            | "iq1"
            | "pq2"
            | "tq2"
            | "tq1"
            | "nl"
            | "ud"
            | "int8"
            | "int4"
            | "w4a16"
            | "w8a8"
            | "mxfp4"
            | "nvfp4"
            | "awq"
            | "gptq"
            | "v1"
            | "v2"
    )
}

/// Checks whether an [`ObservedArtifact`] consists solely of auxiliary files.
///
/// Accepts `artifact: &ObservedArtifact`. Returns `true` when every member filename classifies as
/// auxiliary (or when filenames are empty and `display_label` classifies as auxiliary), else
/// `false`. Cannot fail.
fn is_auxiliary_artifact(artifact: &ObservedArtifact) -> bool {
    if !artifact.filenames.is_empty() {
        artifact
            .filenames
            .iter()
            .all(|f| classify_auxiliary_kind(f).is_some())
    } else {
        classify_auxiliary_kind(&artifact.display_label).is_some()
    }
}

/// Reports whether a quantization identifier represents an unquantized floating-point base format.
///
/// Accepts `quant_id: &str`. Returns `true` for `BF16`, `F16`, `FP16`, `F32`, or `FP32` (ASCII
/// case-insensitive), else `false`. Cannot fail.
fn is_unquantized_precision(quant_id: &str) -> bool {
    matches!(
        quant_id.trim().to_ascii_uppercase().as_str(),
        "BF16" | "F16" | "FP16" | "F32" | "FP32"
    )
}

/// Reports whether a label is a generic 32-bit float placeholder (`F32` / `FP32`).
///
/// Accepts `label: &str`. Returns `true` for `F32` or `FP32` (ASCII case-insensitive), else `false`.
/// Cannot fail.
fn is_f32_label(label: &str) -> bool {
    matches!(label.trim().to_ascii_uppercase().as_str(), "F32" | "FP32")
}

/// Appends one warning up to [`MAX_GROUP_WARNINGS`], counting overflow without allocating strings.
///
/// Accepts mutable `warnings`, mutable `suppressed` counter, and lazy message builder `build`.
/// Pushes `build()` when `warnings.len() < MAX_GROUP_WARNINGS`, otherwise increments `*suppressed`.
/// Cannot fail.
fn push_bounded_warning(
    warnings: &mut Vec<String>,
    suppressed: &mut usize,
    build: impl FnOnce() -> String,
) {
    if warnings.len() < MAX_GROUP_WARNINGS {
        warnings.push(build());
    } else {
        *suppressed = suppressed.saturating_add(1);
    }
}

/// Resolves the user-facing `Version` display label for an observed artifact while preserving specific tags.
///
/// Accepts `artifact`, optional filename match `(display_tag, canonical_id)`, and resolved `quant_spec`.
/// Preserves specific filename tokens (`UD-Q4_K_XL`, `MXFP4_MOE`, `PQ2_0`, etc.) when present, and
/// otherwise preserves exact observed wire labels recorded in `artifact.quant_id` (such as
/// `IQ3_XXS`, `IQ4_NL`, `Q2_K`, or `F8_E4M3`) when the existing display label is empty, `"F32"`,
/// `"Safetensors"`, a broader catalog family alias, or a raw filename/shard-stem fallback.
/// Cannot fail.
fn resolve_observed_display_label(
    artifact: &ObservedArtifact,
    file_match: Option<(&'static str, &'static str)>,
    quant_spec: &QuantSpec,
) -> String {
    let existing = artifact.display_label.trim();
    let existing_is_filename_fallback = !existing.is_empty()
        && artifact.filenames.iter().any(|f| {
            basename_of(f).eq_ignore_ascii_case(existing)
                || parse_shard_filename(f).is_some_and(|s| s.stem.eq_ignore_ascii_case(existing))
        });
    let existing_is_generic_base = existing.is_empty()
        || is_f32_label(existing)
        || existing.eq_ignore_ascii_case("safetensors")
        || existing.eq_ignore_ascii_case(&quant_spec.quant_id)
        || existing_is_filename_fallback;

    if let Some((file_disp, _)) = file_match {
        let existing_is_generic = existing_is_generic_base
            || file_disp.starts_with("UD-")
            || file_disp.eq_ignore_ascii_case("MXFP4_MOE")
            || file_disp.eq_ignore_ascii_case("PQ2_0");
        if existing_is_generic {
            return file_disp.to_string();
        }
    }
    if let Some(raw_quant) = artifact
        .quant_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !is_f32_label(s))
        && existing_is_generic_base
    {
        return raw_quant.to_string();
    }
    if existing.is_empty()
        || is_f32_label(existing)
        || (artifact.format == ArtifactFormat::Safetensors && existing_is_generic_base)
    {
        return quant_spec.display_name.clone();
    }
    artifact.display_label.clone()
}

/// Extracts the 1-based `(index, count)` shard ordinal from a canonical split GGUF filename.
///
/// Accepts `filename: &str` (relative path or basename). Uses [`parse_shard_filename`] as the
/// single source of truth and requires a `.gguf` extension (ASCII case-insensitive), `count >= 2`,
/// and `1 <= index <= count`. Returns `Some((index, count))` when `filename` is a canonical
/// multi-shard `.gguf` (`<stem>-DDDDD-of-DDDDD.gguf`), or `None` for unsharded GGUFs, non-GGUF
/// shards, or out-of-range ordinals. Cannot fail.
pub fn parse_gguf_shard_ordinal(filename: &str) -> Option<(u32, u32)> {
    let shard = parse_shard_filename(filename)?;
    if shard.ext_lower == "gguf" {
        Some((shard.index, shard.count))
    } else {
        None
    }
}

/// Reports whether `path` matches a canonical filename-split GGUF shard pattern (`<stem>-DDDDD-of-DDDDD.gguf`).
///
/// Accepts `path: &str` (relative path or basename). Delegates to [`parse_gguf_shard_ordinal`] as
/// the single source of truth and requires a `.gguf` extension (ASCII case-insensitive),
/// `count >= 2`, and `1 <= index <= count`. Returns `true` when `path` identifies a multi-shard
/// GGUF file, or `false` otherwise. Cannot fail.
pub fn is_gguf_shard_path(path: &str) -> bool {
    parse_gguf_shard_ordinal(path).is_some()
}

/// Parses a canonical split shard filename `<parent>/<stem>-DDDDD-of-DDDDD.<ext>`.
///
/// Accepts `filename: &str`. Requires 5-digit shard index and count with `1 <= index <= count`
/// and `count >= 2`. Returns `Some(ParsedShard)` on match or `None`. Cannot fail.
fn parse_shard_filename(filename: &str) -> Option<ParsedShard> {
    let (parent, base) = split_parent_and_base(filename);
    let dot_idx = base.rfind('.')?;
    let full_stem = base.get(..dot_idx)?;
    let ext = base.get(dot_idx + 1..)?;
    if ext.is_empty() || full_stem.len() < 16 {
        return None;
    }
    let suffix_start = full_stem.len() - 15;
    if !full_stem.is_char_boundary(suffix_start) {
        return None;
    }
    let stem = full_stem.get(..suffix_start)?;
    let suffix = full_stem.get(suffix_start..)?;
    if stem.is_empty() {
        return None;
    }
    let bytes = suffix.as_bytes();
    if bytes.len() != 15
        || bytes[0] != b'-'
        || &bytes[6..10] != b"-of-"
        || !bytes[1..6].iter().all(u8::is_ascii_digit)
        || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let index: u32 = suffix.get(1..6)?.parse().ok()?;
    let count: u32 = suffix.get(10..15)?.parse().ok()?;
    if index == 0 || count < 2 || index > count {
        return None;
    }
    Some(ParsedShard {
        parent: parent.to_string(),
        stem: stem.to_string(),
        index,
        count,
        ext_lower: ext.to_ascii_lowercase(),
    })
}

/// Splits a relative file path into `(parent, basename)` across `/` or `\`.
///
/// Accepts `path: &str`. Returns `("", path)` when no path separator is present. Cannot fail.
fn split_parent_and_base(path: &str) -> (&str, &str) {
    match path.rfind(['/', '\\']) {
        Some(idx) => (&path[..idx], &path[idx + 1..]),
        None => ("", path),
    }
}

/// Extracts the basename portion after the last `/` or `\` separator.
///
/// Accepts `path: &str`. Returns the basename slice. Cannot fail.
fn basename_of(path: &str) -> &str {
    split_parent_and_base(path).1
}

/// Checks whether `haystack` contains `needle` bounded on both sides by delimiters or string edges.
///
/// Accepts `haystack: &str` and `needle: &str` (caller normalizes ASCII case). Treats `/`, `\`,
/// `-`, `_`, `.`, and whitespace as delimiters. Returns `true` on bounded match, else `false`.
/// Cannot fail.
fn has_delimited_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let is_delim = |b: u8| matches!(b, b'/' | b'\\' | b'-' | b'_' | b'.' | b' ');

    let mut search_from = 0;
    while let Some(rel_pos) = haystack[search_from..].find(needle) {
        let start = search_from + rel_pos;
        let end = start + needle.len();
        let left_ok = start == 0 || is_delim(bytes[start - 1]);
        let right_ok = end == bytes.len() || is_delim(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
    }
    false
}

/// Constructs a conservative fallback [`QuantSpec`] when an observed quant tag is absent from catalog.
///
/// Accepts `quant_id: &str`. Returns a dedicated `"UNKNOWN"` specification with `display_name: "Unknown"`
/// and `effective_bits_per_weight: 16.0` when precision is unverified, or a conservative fallback
/// [`QuantSpec`] with `includes_scales: true` and `GpuBandwidthBound` regime for uncataloged tags.
/// Cannot fail.
fn fallback_quant_spec(quant_id: &str) -> QuantSpec {
    let upper = quant_id.trim().to_ascii_uppercase();
    if upper == "UNKNOWN" {
        return QuantSpec {
            quant_id: "UNKNOWN".to_string(),
            display_name: "Unknown".to_string(),
            effective_bits_per_weight: 16.0,
            includes_scales: true,
            external_scale_overhead_fraction: 0.0,
            kernel_regime: KernelRegime::GpuBandwidthBound,
            unquantized_keep_bf16_fraction: None,
            priority_rank: 500,
            hardware_requirement: None,
            trade_off_note:
                "Observed checkpoint with unverified precision; sized from exact file bytes."
                    .to_string(),
        };
    }
    let (bpw, priority_rank) = match upper.as_str() {
        "F32" | "FP32" => (32.0, 5),
        "INT8" | "W8A8" => (8.5, 36),
        "AWQ" | "GPTQ" | "INT4" | "W4A16" => (4.5, 52),
        _ => (4.85, 500),
    };
    QuantSpec {
        quant_id: quant_id.to_string(),
        display_name: quant_id.to_string(),
        effective_bits_per_weight: bpw,
        includes_scales: true,
        external_scale_overhead_fraction: 0.0,
        kernel_regime: KernelRegime::GpuBandwidthBound,
        unquantized_keep_bf16_fraction: None,
        priority_rank,
        hardware_requirement: None,
        trade_off_note: "Observed quantized checkpoint using exact file size.".to_string(),
    }
}
