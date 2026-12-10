//! Module: glassbox-inspect AI model structural inspection domain types and orchestrator.
//! File: models/mod.rs.
//! Responsibility: Define canonical AI model metadata types, provenance enums, reader result contracts, and the bounded inspection entry seam for GGUF, Safetensors, ONNX, and local companion enrichment.

pub(crate) mod companions;
pub(crate) mod geometry;
pub(crate) mod gguf;
pub(crate) mod onnx;
pub(crate) mod safetensors;

pub use companions::{DIR_COMPANION_CACHE_MAX_DIRS, DirCompanionCache};
pub use geometry::{
    GgufDtypeStats, GgufGeometryFacts, GgufGeometryRead, GgufReadMode, GgufScanCoverage,
    GgufTensorInventory, LocalAuxMemberFact, LocalMemberFact, LocalModelFacts, LocalPackageFacts,
    ModelReadError, read_gguf_geometry, read_local_model_metadata,
};

use crate::hashing::CompanionFileStat;
use crate::reports::{Diagnostic, InspectOptions};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Canonical AI model container formats supported by `glassbox-inspect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormatKind {
    Gguf,
    Safetensors,
    Onnx,
}

impl ModelFormatKind {
    /// Returns the canonical lowercase schema v3 `structure.model.format` string.
    ///
    /// Accepts `self`. Returns `"gguf"`, `"safetensors"`, or `"onnx"`.
    /// Performs no I/O and cannot fail.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Safetensors => "safetensors",
            Self::Onnx => "onnx",
        }
    }
}

/// Confidence-ordered provenance source for one `structure.model` fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFactSource {
    BinaryHeader,
    SiblingConfig,
    ReadmeFrontmatter,
    PathHint,
}

impl ModelFactSource {
    /// Returns the numeric merge precedence for this source (higher wins).
    ///
    /// Accepts `self`. Returns `4` for [`Self::BinaryHeader`], `3` for
    /// [`Self::SiblingConfig`], `2` for [`Self::ReadmeFrontmatter`], and `1`
    /// for [`Self::PathHint`]. Performs no I/O and cannot fail.
    pub fn precedence(self) -> u8 {
        match self {
            Self::BinaryHeader => 4,
            Self::SiblingConfig => 3,
            Self::ReadmeFrontmatter => 2,
            Self::PathHint => 1,
        }
    }

    /// Returns the canonical snake_case string label for this provenance source.
    ///
    /// Accepts `self`. Returns the static label serialized in verbose v3 reports.
    /// Performs no I/O and cannot fail.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BinaryHeader => "binary_header",
            Self::SiblingConfig => "sibling_config",
            Self::ReadmeFrontmatter => "readme_frontmatter",
            Self::PathHint => "path_hint",
        }
    }
}

/// Atomic input and output modalities supported by an AI model.
///
/// Entries are sorted unique tokens drawn from `["audio", "embedding", "image", "text", "video"]`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ModelModalities {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<String>,
}

impl ModelModalities {
    /// Reports whether both `inputs` and `outputs` modality lists are empty.
    ///
    /// Accepts `&self`. Returns `true` when no input or output modalities were
    /// established. Performs no I/O and cannot fail.
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty() && self.outputs.is_empty()
    }
}

/// Multi-shard checkpoint membership and completeness summary (`count > 1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelShard {
    pub index: u32,
    pub count: u32,
    pub complete: bool,
}

/// Bounded descriptor for one ONNX graph input or output tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxTensorDesc {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dims: Vec<String>,
}

/// Helper for serde to skip `false` boolean flags when omitted by default.
///
/// Accepts a reference to a `bool`. Returns `true` when `*value` is `false`.
/// Performs no I/O and cannot fail.
fn is_false(value: &bool) -> bool {
    !*value
}

/// Bounded ONNX-specific graph metadata projected under `structure.model.onnx`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OnnxSummary {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opsets: BTreeMap<String, i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initializer_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<OnnxTensorDesc>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<OnnxTensorDesc>,
    pub external_weights: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub io_truncated: bool,
}

/// Verified external-data sidecar reference extracted from ONNX tensor `external_data` entries ([W2-B13]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OnnxExternalDataRef {
    pub(crate) location: String,
    pub(crate) required_min_bytes: u64,
}

/// Canonical internal AI model metadata stored on [`crate::reports::DocumentMetadata`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub format: ModelFormatKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modalities: Option<ModelModalities>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dtypes: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub huggingface_repo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard: Option<ModelShard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnx: Option<OnnxSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub companion_files: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sources: BTreeMap<String, ModelFactSource>,
}

impl ModelMetadata {
    /// Creates an empty [`ModelMetadata`] initialized with the given [`ModelFormatKind`].
    ///
    /// Accepts `format`. Returns a fresh `ModelMetadata` with all optional fields
    /// set to `None` and all collections empty. Performs no I/O and cannot fail.
    pub fn new(format: ModelFormatKind) -> Self {
        Self {
            format,
            format_version: None,
            architecture: None,
            task: None,
            modalities: None,
            capabilities: Vec::new(),
            parameter_count: None,
            quantization: None,
            dtypes: BTreeMap::new(),
            context_length: None,
            vocab_size: None,
            license: None,
            base_model: None,
            huggingface_repo: None,
            package_bytes: None,
            shard: None,
            onnx: None,
            companion_files: Vec::new(),
            sources: BTreeMap::new(),
        }
    }
}

/// Explanatory I/O work counters recorded by pure-Rust model header readers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct ModelReadCounters {
    pub(crate) metadata_bytes_examined: u64,
    pub(crate) seeks_issued: usize,
}

/// Allowlisted standard document description properties extracted from model headers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct ModelEmbeddedDescription {
    pub(crate) title: Option<String>,
    pub(crate) authors: Vec<String>,
    pub(crate) producer: Option<String>,
}

/// Complete structured output from one pure-Rust binary model reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelParseResult {
    pub(crate) model: ModelMetadata,
    pub(crate) tensor_count: Option<u64>,
    pub(crate) description: ModelEmbeddedDescription,
    pub(crate) diagnostics: Vec<Diagnostic>,
    pub(crate) partial: bool,
    pub(crate) counters: ModelReadCounters,
}

/// Typed content-free error returned by bounded binary model readers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelReaderError {
    pub(crate) code: &'static str,
    pub(crate) message: String,
    pub(crate) partial: bool,
}

impl ModelReaderError {
    /// Constructs a typed fatal model reader error with a stable diagnostic code.
    ///
    /// Accepts a stable diagnostic `code` and a content-free `message`. Returns
    /// a non-partial [`ModelReaderError`]. Performs no I/O and cannot fail.
    pub(crate) fn fatal(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            partial: false,
        }
    }

    /// Constructs a typed cap-hit partial model reader error with a stable diagnostic code.
    ///
    /// Accepts a stable diagnostic `code` and a content-free `message`. Returns
    /// a partial [`ModelReaderError`]. Performs no I/O and cannot fail.
    pub(crate) fn partial(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            partial: true,
        }
    }
}

impl fmt::Display for ModelReaderError {
    /// Formats the content-free model reader error message.
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`. Cannot fail on valid streams.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ModelReaderError {}

/// Closed ADR-001 canonical `structure.model.task` vocabulary.
const VALID_TASKS: [&str; 12] = [
    "text_generation",
    "feature_extraction",
    "reranking",
    "image_generation",
    "video_generation",
    "speech_recognition",
    "text_to_speech",
    "image_classification",
    "object_detection",
    "ocr",
    "adapter",
    "projector",
];

/// Closed ADR-001 atomic modality vocabulary.
const VALID_MODALITIES: [&str; 5] = ["audio", "embedding", "image", "text", "video"];

/// Closed ADR-001 orthogonal capability vocabulary.
const VALID_CAPABILITIES: [&str; 5] = [
    "lora_adapter",
    "quantized",
    "reasoning",
    "tool_use",
    "vision_projector",
];

/// Inspects an AI model artifact using an already-opened pinned file handle, dispatching to
/// the format-specific wire reader, local companion enricher, packed-quantization parameter
/// synthesis, and orthogonal taxonomy normalization.
///
/// Accepts the confirmed [`ModelFormatKind`], a mutable pinned [`std::fs::File`] handle, its
/// known `file_len`, logical `target_path` (preserving HF snapshot paths), optional pinned
/// [`CompanionFileStat`], and [`InspectOptions`]. Returns a fully synthesized
/// [`ModelParseResult`] or a typed content-free [`ModelReaderError`]. Rewinds `file` to offset
/// `0` before parsing and never reads weight payload bytes.
pub(crate) fn inspect_model_from_file(
    format: ModelFormatKind,
    file: &mut std::fs::File,
    file_len: u64,
    target_path: &Path,
    target_file_stat: Option<CompanionFileStat>,
    options: &InspectOptions,
) -> Result<ModelParseResult, ModelReaderError> {
    inspect_model_from_reader(
        format,
        file,
        file_len,
        target_path,
        target_file_stat,
        options,
    )
}

/// Transport-decoupled AI model inspection orchestrator over any seekable reader.
///
/// Accepts [`ModelFormatKind`], a mutable `R: Read + Seek`, `file_len`, logical `target_path`,
/// optional pinned [`CompanionFileStat`], and [`InspectOptions`]. Always invokes
/// [`companions::enrich_model_with_companions`] (with zero sibling I/O when
/// `options.allow_companions == false`), resolves packed Safetensors logical parameter counts
/// strictly when deterministically proven, derives dominant precision fallbacks, and
/// synthesizes orthogonal `task`, atomic `modalities`, and `capabilities`. Returns
/// [`ModelParseResult`] or [`ModelReaderError`].
pub(crate) fn inspect_model_from_reader<R: Read + Seek>(
    format: ModelFormatKind,
    reader: &mut R,
    file_len: u64,
    target_path: &Path,
    target_file_stat: Option<CompanionFileStat>,
    options: &InspectOptions,
) -> Result<ModelParseResult, ModelReaderError> {
    reader.seek(SeekFrom::Start(0)).map_err(|error| {
        ModelReaderError::fatal(
            "model_read_failed",
            format!("failed to rewind model handle before header inspection: {error}"),
        )
    })?;

    let (mut parse, safetensors_quant_stats, onnx_external_data, onnx_external_data_complete) =
        match format {
            ModelFormatKind::Gguf => {
                let parsed = gguf::parse_gguf(&mut *reader, file_len)?;
                (parsed, None, Vec::new(), true)
            }
            ModelFormatKind::Safetensors => {
                let detailed = safetensors::parse_safetensors_detailed(&mut *reader, file_len)?;
                (
                    detailed.result,
                    Some(detailed.quant_stats),
                    Vec::new(),
                    true,
                )
            }
            ModelFormatKind::Onnx => {
                let out = onnx::parse_onnx_with_external_data(&mut *reader, file_len)?;
                (
                    out.parse,
                    None,
                    out.external_data,
                    out.external_data_complete,
                )
            }
        };

    // Synthesize binary-header-derived `task` and `modalities` BEFORE companion enrichment so
    // weaker companion sources (`sibling_config`, `readme_frontmatter`) can never preempt or
    // contaminate facts already established by the binary header (`BinaryHeader` precedence 4).
    synthesize_binary_header_taxonomy(&mut parse.model);

    let enrich_request = companions::CompanionEnrichRequest {
        target_path,
        target_file_bytes: file_len,
        target_file_stat,
        allow_companions: options.allow_companions,
        cache: options.companion_cache.as_deref(),
        onnx_external_data,
        onnx_external_data_complete,
    };
    let enrich = companions::enrich_model_with_companions(&mut parse.model, &enrich_request);
    parse.diagnostics.extend(enrich.diagnostics);
    parse.partial |= enrich.partial;

    if let Some(quant_stats) = safetensors_quant_stats {
        let quant_hint = enrich.quantization_hint.as_ref().and_then(|hint| {
            let bits = hint.bits.and_then(|b| u32::try_from(b).ok())?;
            let method = hint.quant_method.as_deref()?;
            Some((bits, method))
        });
        let has_any_quant_config = enrich.quantization_hint.is_some()
            || enrich.has_packed_quant_config
            || enrich.has_quantization_config;
        let has_quant_evidence = quant_stats.has_corroborated_quant_evidence(has_any_quant_config);
        match quant_stats.resolve_logical_parameter_count(
            quant_hint,
            enrich.has_packed_quant_config,
            has_any_quant_config,
        ) {
            Some(logical_params) => {
                parse.model.parameter_count = Some(logical_params);
                let source = if quant_stats.qweight_tensor_count > 0 {
                    ModelFactSource::SiblingConfig
                } else {
                    ModelFactSource::BinaryHeader
                };
                parse
                    .model
                    .sources
                    .insert("parameter_count".to_owned(), source);
            }
            None => {
                parse.model.parameter_count = None;
                parse.model.sources.remove("parameter_count");
            }
        }

        if (has_quant_evidence || has_any_quant_config)
            && !parse.model.capabilities.iter().any(|c| c == "quantized")
        {
            let cap_source = if has_quant_evidence {
                ModelFactSource::BinaryHeader
            } else {
                ModelFactSource::SiblingConfig
            };
            parse.model.capabilities.push("quantized".to_owned());
            let existing_prec = parse
                .model
                .sources
                .get("capabilities")
                .map_or(0, |src| src.precedence());
            if cap_source.precedence() > existing_prec {
                parse
                    .model
                    .sources
                    .insert("capabilities".to_owned(), cap_source);
            }
        }

        if quant_stats.qweight_tensor_count == 0
            && !has_quant_evidence
            && !enrich.has_packed_quant_config
            && parse.model.quantization.is_none()
            && let Some(dominant) = dominant_precision_from_dtypes(&parse.model.dtypes)
        {
            parse.model.quantization = Some(dominant);
            parse
                .model
                .sources
                .insert("quantization".to_owned(), ModelFactSource::BinaryHeader);
        }
    } else if format == ModelFormatKind::Gguf
        && parse.model.quantization.is_none()
        && let Some(dominant) = dominant_precision_from_dtypes(&parse.model.dtypes)
    {
        parse.model.quantization = Some(dominant);
        parse
            .model
            .sources
            .insert("quantization".to_owned(), ModelFactSource::BinaryHeader);
    }

    synthesize_model_taxonomy(&mut parse.model);
    sanitize_embedded_description(&mut parse.description);
    Ok(parse)
}

/// Derives the dominant storage precision label from a tensor dtype histogram.
///
/// Accepts a `dtypes` count map. Selects the dtype with the highest tensor count (breaking
/// ties deterministically by lexicographical key order) and normalizes common storage labels
/// (`F8_E4M3` -> `FP8_E4M3`, `F8_E5M2` -> `FP8_E5M2`, `I8` -> `INT8`, `U8` -> `UINT8`).
/// Returns `None` when `dtypes` is empty. Performs no I/O and cannot fail.
pub(crate) fn dominant_precision_from_dtypes(dtypes: &BTreeMap<String, u64>) -> Option<String> {
    let mut best: Option<(&str, u64)> = None;
    for (dtype, &count) in dtypes {
        if count == 0 {
            continue;
        }
        match best {
            Some((_, best_count)) if count <= best_count => {}
            _ => best = Some((dtype.as_str(), count)),
        }
    }
    let (dominant, _) = best?;
    let normalized = match dominant {
        "F8_E4M3" => "FP8_E4M3",
        "F8_E5M2" => "FP8_E5M2",
        "F8_E8M0" => "FP8_E8M0",
        "I8" => "INT8",
        "U8" => "UINT8",
        other => other,
    };
    Some(normalized.to_owned())
}

/// Reports whether a normalized `quantization` label denotes a quantized (sub-FP16 / integer) scheme.
///
/// Accepts a quantization string. Returns `true` for GGUF block quants (`Q*`, `IQ*`, `TQ*`),
/// AWQ/GPTQ/BNB/FP8/FP4/INT8/INT4/UINT8/UINT4/MXFP/BITNET schemes, and `false` for standard
/// floating-point storage (`F32`, `F16`, `BF16`, `F64`, `FLOAT`, `FLOAT16`, `BFLOAT16`).
/// Performs no I/O and cannot fail.
fn is_quantized_label(label: &str) -> bool {
    let upper = label.trim().to_ascii_uppercase();
    if upper.is_empty()
        || matches!(
            upper.as_str(),
            "F32" | "F16" | "BF16" | "F64" | "FLOAT" | "FLOAT16" | "BFLOAT16" | "DOUBLE"
        )
    {
        return false;
    }
    upper.starts_with('Q')
        || upper.starts_with("IQ")
        || upper.starts_with("TQ")
        || upper.starts_with("FP8")
        || upper.starts_with("F8_")
        || upper.starts_with("FP4")
        || upper.starts_with("INT")
        || upper.starts_with("UINT")
        || upper.starts_with("AWQ")
        || upper.starts_with("GPTQ")
        || upper.starts_with("BNB")
        || upper.starts_with("BITSANDBYTES")
        || upper.starts_with("COMPRESSED")
        || upper.starts_with("MXFP")
        || upper.starts_with("BITNET")
        || upper.contains("INT4")
        || upper.contains("INT8")
        || upper.contains("NF4")
        || upper.contains("FP8")
        || upper.contains("NBITS")
}

/// Maps a closed ADR-001 `task` token to default atomic `(inputs, outputs)` when modalities are absent.
///
/// Accepts a canonical task string and current capability list. Returns `(inputs, outputs)`.
/// Performs no I/O and cannot fail.
fn default_modalities_for_task(
    task: &str,
    capabilities: &[String],
) -> (&'static [&'static str], &'static [&'static str]) {
    match task {
        "text_generation" => (&["text"], &["text"]),
        "feature_extraction" => (&["text"], &["embedding"]),
        "reranking" => (&["text"], &["embedding"]),
        "image_generation" => (&["text"], &["image"]),
        "video_generation" => (&["text"], &["video"]),
        "speech_recognition" => (&["audio"], &["text"]),
        "text_to_speech" => (&["text"], &["audio"]),
        "image_classification" | "object_detection" | "ocr" => (&["image"], &["text"]),
        "projector" if capabilities.iter().any(|c| c == "vision_projector") => {
            (&["image"], &["embedding"])
        }
        _ => (&[], &[]),
    }
}

/// Infers binary-header-derived `task` and `modalities` BEFORE companion enrichment so
/// weaker companion hints can never overwrite or merge over binary-header facts.
///
/// Accepts mutable [`ModelMetadata`] freshly produced by the primary binary reader. Enforces
/// the closed ADR-001 task set, derives missing `task` and `modalities` from a confirmed
/// binary-header `architecture` (or default modalities from a binary-header `task`), and
/// stamps [`ModelFactSource::BinaryHeader`] provenance on every inferred fact. Performs no
/// I/O and cannot fail.
fn synthesize_binary_header_taxonomy(model: &mut ModelMetadata) {
    if let Some(ref task) = model.task
        && !VALID_TASKS.contains(&task.as_str())
    {
        model.task = None;
        model.sources.remove("task");
    }

    if let Some(ref arch) = model.architecture
        && model.sources.get("architecture").copied() == Some(ModelFactSource::BinaryHeader)
    {
        let (inferred_task, inferred_in, inferred_out) =
            companions::infer_taxonomy_from_architecture(arch);
        if model.task.is_none()
            && let Some(task) = inferred_task
        {
            model.task = Some(task.to_owned());
            model
                .sources
                .insert("task".to_owned(), ModelFactSource::BinaryHeader);
        }
        if model
            .modalities
            .as_ref()
            .is_none_or(ModelModalities::is_empty)
            && (!inferred_in.is_empty() || !inferred_out.is_empty())
        {
            model.modalities = Some(ModelModalities {
                inputs: inferred_in.iter().map(|s| (*s).to_owned()).collect(),
                outputs: inferred_out.iter().map(|s| (*s).to_owned()).collect(),
            });
            model
                .sources
                .insert("modalities".to_owned(), ModelFactSource::BinaryHeader);
        }
    }

    if model
        .modalities
        .as_ref()
        .is_none_or(ModelModalities::is_empty)
        && let Some(ref task) = model.task
    {
        let (def_in, def_out) = default_modalities_for_task(task, &model.capabilities);
        if !def_in.is_empty() || !def_out.is_empty() {
            let task_source = model
                .sources
                .get("task")
                .copied()
                .unwrap_or(ModelFactSource::BinaryHeader);
            model.modalities = Some(ModelModalities {
                inputs: def_in.iter().map(|s| (*s).to_owned()).collect(),
                outputs: def_out.iter().map(|s| (*s).to_owned()).collect(),
            });
            model.sources.insert("modalities".to_owned(), task_source);
        }
    }
}

/// Synthesizes and normalizes orthogonal `task`, atomic `modalities`, `capabilities`, and
/// `sources` on `model` while strictly preserving source precedence (`binary_header >
/// sibling_config > readme_frontmatter > path_hint`).
///
/// Accepts mutable [`ModelMetadata`]. Never overwrites an already-established `task` or
/// non-empty `modalities`; fills deterministic fallbacks from confirmed architecture or task,
/// enforces the closed ADR-001 vocabularies, sorts/deduplicates collections, and prunes
/// `sources` entries for fields that remain `None` or empty. Performs no I/O and cannot fail.
fn synthesize_model_taxonomy(model: &mut ModelMetadata) {
    // Enforce closed ADR-001 task vocabulary.
    if let Some(ref task) = model.task
        && !VALID_TASKS.contains(&task.as_str())
    {
        model.task = None;
        model.sources.remove("task");
    }

    // Infer task/modalities from architecture ONLY when missing, inheriting architecture's source.
    if let Some(ref arch) = model.architecture {
        let arch_source = model
            .sources
            .get("architecture")
            .copied()
            .unwrap_or(ModelFactSource::BinaryHeader);
        let (inferred_task, inferred_in, inferred_out) =
            companions::infer_taxonomy_from_architecture(arch);
        if model.task.is_none()
            && let Some(task) = inferred_task
        {
            model.task = Some(task.to_owned());
            model.sources.insert("task".to_owned(), arch_source);
        }
        if model
            .modalities
            .as_ref()
            .is_none_or(ModelModalities::is_empty)
            && (!inferred_in.is_empty() || !inferred_out.is_empty())
        {
            model.modalities = Some(ModelModalities {
                inputs: inferred_in.iter().map(|s| (*s).to_owned()).collect(),
                outputs: inferred_out.iter().map(|s| (*s).to_owned()).collect(),
            });
            model.sources.insert("modalities".to_owned(), arch_source);
        }
    }

    // If quantization indicates a quantized scheme, ensure `"quantized"` capability is present.
    if let Some(ref quant) = model.quantization
        && is_quantized_label(quant)
        && !model.capabilities.iter().any(|c| c == "quantized")
    {
        let quant_source = model
            .sources
            .get("quantization")
            .copied()
            .unwrap_or(ModelFactSource::BinaryHeader);
        model.capabilities.push("quantized".to_owned());
        let existing_prec = model
            .sources
            .get("capabilities")
            .map_or(0, |src| src.precedence());
        if quant_source.precedence() > existing_prec {
            model
                .sources
                .insert("capabilities".to_owned(), quant_source);
        }
    }

    // Normalize and filter capabilities to the closed ADR-001 set.
    let cap_set: BTreeSet<String> = model
        .capabilities
        .drain(..)
        .filter(|cap| VALID_CAPABILITIES.contains(&cap.as_str()))
        .collect();
    model.capabilities = cap_set.into_iter().collect();

    // Fill default atomic modalities from confirmed task when modalities are still absent.
    if model
        .modalities
        .as_ref()
        .is_none_or(ModelModalities::is_empty)
        && let Some(ref task) = model.task
    {
        let (def_in, def_out) = default_modalities_for_task(task, &model.capabilities);
        if !def_in.is_empty() || !def_out.is_empty() {
            let task_source = model
                .sources
                .get("task")
                .copied()
                .unwrap_or(ModelFactSource::BinaryHeader);
            model.modalities = Some(ModelModalities {
                inputs: def_in.iter().map(|s| (*s).to_owned()).collect(),
                outputs: def_out.iter().map(|s| (*s).to_owned()).collect(),
            });
            model.sources.insert("modalities".to_owned(), task_source);
        }
    }

    // Normalize and filter modalities to the closed atomic set.
    if let Some(modalities) = model.modalities.as_mut() {
        let inputs: BTreeSet<String> = modalities
            .inputs
            .drain(..)
            .filter(|m| VALID_MODALITIES.contains(&m.as_str()))
            .collect();
        let outputs: BTreeSet<String> = modalities
            .outputs
            .drain(..)
            .filter(|m| VALID_MODALITIES.contains(&m.as_str()))
            .collect();
        modalities.inputs = inputs.into_iter().collect();
        modalities.outputs = outputs.into_iter().collect();
        if modalities.is_empty() {
            model.modalities = None;
        }
    }

    // Prune any dangling source entries whose corresponding field is absent/empty.
    model.sources.retain(|key, _| match key.as_str() {
        "format_version" => model.format_version.is_some(),
        "architecture" => model.architecture.is_some(),
        "task" => model.task.is_some(),
        "modalities" => model.modalities.as_ref().is_some_and(|m| !m.is_empty()),
        "capabilities" => !model.capabilities.is_empty(),
        "parameter_count" => model.parameter_count.is_some(),
        "quantization" => model.quantization.is_some(),
        "dtypes" => !model.dtypes.is_empty(),
        "context_length" => model.context_length.is_some(),
        "vocab_size" => model.vocab_size.is_some(),
        "license" => model.license.is_some(),
        "base_model" => model.base_model.is_some(),
        "huggingface_repo" => model.huggingface_repo.is_some(),
        "package_bytes" => model.package_bytes.is_some(),
        "shard" => model.shard.is_some(),
        "onnx" => model.onnx.is_some(),
        _ => true,
    });
}

/// Sanitizes embedded model description strings so control characters and newlines cannot leak
/// into document description fields.
///
/// Accepts mutable [`ModelEmbeddedDescription`]. Replaces ASCII/Unicode control characters
/// and line separators with single spaces, trims whitespace, and drops empty entries.
/// Performs no I/O and cannot fail.
fn sanitize_embedded_description(desc: &mut ModelEmbeddedDescription) {
    let clean = |s: String| -> Option<String> {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
        let trimmed = out.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };

    desc.title = desc.title.take().and_then(clean);
    desc.producer = desc.producer.take().and_then(clean);
    let mut cleaned_authors = Vec::new();
    for author in std::mem::take(&mut desc.authors) {
        if let Some(a) = clean(author)
            && !cleaned_authors.contains(&a)
        {
            cleaned_authors.push(a);
        }
    }
    desc.authors = cleaned_authors;
}
