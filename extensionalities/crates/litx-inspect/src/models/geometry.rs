//! Module: glassbox-inspect offline model geometry and local-package metadata seam.
//! File: models/geometry.rs.
//! Responsibility: Expose public GGUF geometry reading (`FullFile` and `Prefix` modes) and safe zero-hash local file/directory model inspection without altering schema v3 `ModelMetadata`.

#![forbid(unsafe_code)]

use crate::detect::detect_gguf_version_and_endianness;
use crate::hashing::{CompanionFileStat, ResolvedInspectSource};
use crate::models::companions::{
    COMPANION_JSON_MAX_BYTES, COMPANION_MAX_SHARDS, COMPANION_README_MAX_BYTES,
};
use crate::models::{ModelFormatKind, ModelReaderError, dominant_precision_from_dtypes};
use crate::shape::io::BoundedReader;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

/// Maximum immediate directory entries scanned when inspecting a local model directory.
const LOCAL_DIR_MAX_ENTRIES: usize = 512;
/// Maximum UTF-8 byte length permitted for a single shard or companion basename (`NAME_MAX`).
const MAX_SAFE_BASENAME_BYTES: usize = 255;
/// Maximum cumulative UTF-8 bytes retained across unique shard basenames in one `index.json`.
const MAX_INDEX_RETAINED_BYTES: usize = 128 * 1024;
/// Default GGUF tensor data alignment in bytes when `general.alignment` is absent.
const DEFAULT_GGUF_ALIGNMENT: u32 = 32;
/// Shared cumulative metadata byte budget across all shards of one local split GGUF package (64 MiB).
const GGUF_PACKAGE_METADATA_CAP_BYTES: u64 = 64 << 20;

/// Public typed error returned by `glassbox_inspect::models` geometry and local-metadata readers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelReadError {
    /// Stable content-free machine error code.
    pub code: &'static str,
    /// Human-readable content-free diagnostic message.
    pub message: String,
    /// `true` when reading failed after hitting a configured cap or partial boundary.
    pub partial: bool,
}

impl ModelReadError {
    /// Constructs a non-partial fatal [`ModelReadError`] with a stable code and message.
    ///
    /// Accepts a static diagnostic `code` and content-free `message`. Returns a non-partial
    /// [`ModelReadError`]. Performs no I/O and cannot fail.
    pub(crate) fn fatal(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            partial: false,
        }
    }

    /// Constructs a partial/cap-hit [`ModelReadError`] with a stable code and message.
    ///
    /// Accepts a static diagnostic `code` and content-free `message`. Returns a partial
    /// [`ModelReadError`]. Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub(crate) fn partial(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            partial: true,
        }
    }
}

impl fmt::Display for ModelReadError {
    /// Formats the content-free message of this [`ModelReadError`].
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`. Cannot fail on valid streams.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ModelReadError {}

impl From<ModelReaderError> for ModelReadError {
    /// Converts an internal crate [`ModelReaderError`] into a public [`ModelReadError`].
    ///
    /// Accepts an internal `ModelReaderError`. Returns a [`ModelReadError`] preserving `code`,
    /// `message`, and `partial`. Performs no I/O and cannot fail.
    fn from(err: ModelReaderError) -> Self {
        Self {
            code: err.code,
            message: err.message,
            partial: err.partial,
        }
    }
}

/// Framing mode controlling whether [`read_gguf_geometry`] scans a full local file or a bounded prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufReadMode {
    /// Complete local GGUF stream whose readable extent equals the total file size.
    FullFile { file_len: u64 },
    /// Bounded leading slice (`prefix_len`) of a larger remote GGUF object (`object_len`).
    Prefix { prefix_len: u64, object_len: u64 },
}

/// Completeness status of a [`read_gguf_geometry`] scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GgufScanCoverage {
    /// Both the KV section and full tensor directory were parsed and validated.
    Complete,
    /// `Prefix` mode reached `prefix_len` inside the KV section; only complete KVs are committed.
    TruncatedKv,
    /// `Prefix` mode completed all KVs but reached `prefix_len` inside the tensor directory.
    TruncatedTensorDirectory,
}

/// Exact per-dtype tensor count, logical element sum, and unpadded payload byte total.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GgufDtypeStats {
    pub tensor_count: u64,
    pub elements: u64,
    pub unpadded_bytes: Option<u64>,
}

/// Exact tensor-directory byte and element accounting produced on [`GgufScanCoverage::Complete`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GgufTensorInventory {
    pub total_tensors: u64,
    pub total_elements: u64,
    pub total_unpadded_bytes: Option<u64>,
    pub block_unpadded_bytes: Option<u64>,
    pub non_block_unpadded_bytes: Option<u64>,
    pub largest_tensor_bytes: Option<u64>,
    pub by_dtype: BTreeMap<String, GgufDtypeStats>,
    pub has_unknown_dtype_extent: bool,
}

/// Extracted architecture, attention, MoE, MLA, RoPE, and SSM/GDN geometry facts from GGUF KVs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufGeometryFacts {
    pub version: u32,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub alignment: u32,
    pub base_model_repo_url: Option<String>,
    pub split_no: Option<u32>,
    pub split_count: Option<u32>,
    pub split_tensors_count: Option<u64>,
    pub vocab_size: Option<u64>,
    pub chat_template_has_thinking: bool,
    pub block_count: Option<u64>,
    pub embedding_length: Option<u64>,
    pub context_length: Option<u64>,
    pub feed_forward_length: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub expert_shared_count: Option<u64>,
    pub expert_feed_forward_length: Option<u64>,
    pub expert_shared_feed_forward_length: Option<u64>,
    pub attention_head_count: Option<u64>,
    pub attention_head_count_kv: Option<u64>,
    pub attention_head_count_kv_per_layer: Option<Vec<u64>>,
    pub attention_key_length: Option<u64>,
    pub attention_value_length: Option<u64>,
    pub attention_sliding_window: Option<u64>,
    pub attention_sliding_window_pattern: Option<Vec<u64>>,
    pub attention_kv_lora_rank: Option<u64>,
    pub attention_key_length_mla: Option<u64>,
    pub attention_value_length_mla: Option<u64>,
    pub rope_dimension_count: Option<u64>,
    pub rope_scaling_type: Option<String>,
    pub rope_scaling_factor: Option<f64>,
    pub rope_original_context_length: Option<u64>,
    pub ssm_inner_size: Option<u64>,
    pub ssm_state_size: Option<u64>,
    pub ssm_conv_kernel: Option<u64>,
    pub ssm_group_count: Option<u64>,
    pub ssm_time_step_rank: Option<u64>,
    pub ssm_layer_pattern: Option<Vec<u64>>,
    pub full_attention_interval: Option<u64>,
}

impl Default for GgufGeometryFacts {
    /// Creates an empty [`GgufGeometryFacts`] with default GGUF alignment (`32` bytes).
    ///
    /// Accepts no parameters. Returns default geometry facts with all optional fields `None`.
    /// Performs no I/O and cannot fail.
    fn default() -> Self {
        Self {
            version: 0,
            architecture: None,
            name: None,
            file_type: None,
            alignment: DEFAULT_GGUF_ALIGNMENT,
            base_model_repo_url: None,
            split_no: None,
            split_count: None,
            split_tensors_count: None,
            vocab_size: None,
            chat_template_has_thinking: false,
            block_count: None,
            embedding_length: None,
            context_length: None,
            feed_forward_length: None,
            expert_count: None,
            expert_used_count: None,
            expert_shared_count: None,
            expert_feed_forward_length: None,
            expert_shared_feed_forward_length: None,
            attention_head_count: None,
            attention_head_count_kv: None,
            attention_head_count_kv_per_layer: None,
            attention_key_length: None,
            attention_value_length: None,
            attention_sliding_window: None,
            attention_sliding_window_pattern: None,
            attention_kv_lora_rank: None,
            attention_key_length_mla: None,
            attention_value_length_mla: None,
            rope_dimension_count: None,
            rope_scaling_type: None,
            rope_scaling_factor: None,
            rope_original_context_length: None,
            ssm_inner_size: None,
            ssm_state_size: None,
            ssm_conv_kernel: None,
            ssm_group_count: None,
            ssm_time_step_rank: None,
            ssm_layer_pattern: None,
            full_attention_interval: None,
        }
    }
}

/// Result returned by [`read_gguf_geometry`] combining KV facts, scan coverage, and tensor inventory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufGeometryRead {
    pub facts: GgufGeometryFacts,
    pub coverage: GgufScanCoverage,
    pub tensors: Option<GgufTensorInventory>,
    pub dir_end_offset: Option<u64>,
}

/// One verified primary weight file belonging to a local model package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalMemberFact {
    pub filename: String,
    pub bytes: u64,
}

/// One verified sibling auxiliary model artifact (such as a `mmproj*.gguf` vision projector).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAuxMemberFact {
    pub filename: String,
    pub kind: String,
    pub bytes: u64,
}

/// Summarized metadata for one local GGUF or Safetensors checkpoint package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalPackageFacts {
    pub format: ModelFormatKind,
    pub members: Vec<LocalMemberFact>,
    pub complete: bool,
    pub completeness_note: Option<String>,
    pub quant_hint: Option<String>,
    pub dtypes: BTreeMap<String, u64>,
    pub parameter_count: Option<u64>,
    pub gguf_geometry: Option<GgufGeometryRead>,
    pub auxiliaries: Vec<LocalAuxMemberFact>,
}

impl LocalPackageFacts {
    /// Reports whether this package carries a complete package-wide GGUF tensor inventory.
    ///
    /// Accepts `&self`. Returns `true` only when `format == ModelFormatKind::Gguf`, `complete` is
    /// `true`, and `gguf_geometry` completed header and tensor-directory scanning across every
    /// shard (`GgufScanCoverage::Complete` with `tensors.is_some()`). Returns `false` for
    /// non-GGUF packages or when any GGUF shard header was missing, failed verification, or
    /// exceeded the cumulative package metadata cap. Performs no I/O and cannot fail.
    pub fn has_complete_gguf_tensor_inventory(&self) -> bool {
        self.format == ModelFormatKind::Gguf
            && self.complete
            && self.gguf_geometry.as_ref().is_some_and(|geom| {
                geom.coverage == GgufScanCoverage::Complete && geom.tensors.is_some()
            })
    }
}

/// Local offline inspection bundle returned by [`read_local_model_metadata`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelFacts {
    pub logical_path: PathBuf,
    pub is_directory: bool,
    pub config_json: Option<Vec<u8>>,
    pub tokenizer_config_json: Option<Vec<u8>>,
    pub readme_frontmatter: Option<String>,
    pub packages: Vec<LocalPackageFacts>,
}

/// Reads GGUF v2/v3 architectural geometry and optional tensor inventory without reading weight payloads.
///
/// Accepts any seekable `reader` positioned at byte offset `0` and a [`GgufReadMode`]
/// (`FullFile` or `Prefix`). In `FullFile` mode, reads strictly up to `dir_end` with zero
/// weight-payload bytes touched. In `Prefix` mode, distinguishes `prefix_len` from `object_len`,
/// returning [`GgufScanCoverage::TruncatedKv`] or [`GgufScanCoverage::TruncatedTensorDirectory`]
/// with only complete fields committed when a valid field crosses `prefix_len`, while discarding
/// any trailing bytes past `dir_end` untouched. Returns `Err(ModelReadError)` on invalid magic,
/// version, types, UTF-8, alignment, impossible lengths (`> object_len`), cap violations, or I/O errors.
pub fn read_gguf_geometry<R: Read + Seek>(
    reader: R,
    mode: GgufReadMode,
) -> Result<GgufGeometryRead, ModelReadError> {
    crate::models::gguf::parse_gguf_geometry(reader, mode)
}

/// Inspects a local GGUF file, extensionless Ollama GGUF blob, HF snapshot symlink, single
/// Safetensors file, or local model directory without hashing weights or opening network sockets.
///
/// Accepts any filesystem `path`. Reuses `hashing::open_inspect_source` (`O_NOFOLLOW`, same-`st_dev`
/// 1-hop HF `snapshots/<rev>/<name> -> ../../blobs/<id>` admission) and verifies post-read handle
/// and path stability without running full-file SHA-256 hashing. Reads only bounded headers,
/// sibling `config.json` / `tokenizer_config.json` / `*.safetensors.index.json` (`<= 4 MiB`),
/// fence-exact `README.md` frontmatter (`<= 64 KiB`), and bounded immediate directory entries
/// (`<= 512`, zero recursion). Returns [`LocalModelFacts`] or a typed [`ModelReadError`] when the
/// path is missing, violates symlink confinement, mutates during read, or carries corrupt headers.
pub fn read_local_model_metadata(path: &Path) -> Result<LocalModelFacts, ModelReadError> {
    let meta = std::fs::symlink_metadata(path).map_err(map_local_io_error)?;
    if meta.is_dir() {
        read_local_directory_metadata(path)
    } else {
        read_local_file_metadata(path)
    }
}

/// Comparable stat identity snapshot captured on a pinned regular file handle before header reads.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LocalFileIdentity {
    len: u64,
    modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

/// Captures a comparable pre-read stat snapshot from an already-opened pinned [`File`] handle.
///
/// Accepts a shared reference to an opened `File`. Returns [`LocalFileIdentity`] or a
/// [`ModelReadError`] if `file.metadata()` fails or the descriptor is not a regular file.
fn capture_file_identity(file: &File) -> Result<LocalFileIdentity, ModelReadError> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata().map_err(map_local_io_error)?;
    if !meta.is_file() {
        return Err(ModelReadError::fatal(
            "local_invalid_input",
            "local model input is not a regular file",
        ));
    }
    Ok(LocalFileIdentity {
        len: meta.len(),
        modified: meta.modified().ok(),
        #[cfg(unix)]
        dev: meta.dev(),
        #[cfg(unix)]
        ino: meta.ino(),
        #[cfg(unix)]
        ctime: meta.ctime(),
        #[cfg(unix)]
        ctime_nsec: meta.ctime_nsec(),
    })
}

/// Verifies that a pinned [`ResolvedInspectSource`] remained unchanged after reading its header.
///
/// Accepts `resolved` and the pre-read [`LocalFileIdentity`] `before`. Re-checks descriptor
/// metadata, re-verifies any recorded HF snapshot leaf symlink binding, and performs a pinned
/// metadata-only path probe (`stat_companion_pinned` where supported, falling back to
/// `symlink_metadata`) without reopening payload bytes. Returns `Ok(())` when unchanged or
/// `Err(ModelReadError)` with code `"local_source_changed"` on any mutation or swap.
fn verify_pinned_unchanged(
    resolved: &ResolvedInspectSource,
    before: &LocalFileIdentity,
) -> Result<(), ModelReadError> {
    let after = capture_file_identity(&resolved.file).map_err(|_| {
        ModelReadError::fatal(
            "local_source_changed",
            "failed to verify local model descriptor after header read",
        )
    })?;
    if after != *before {
        return Err(ModelReadError::fatal(
            "local_source_changed",
            "local model file changed while reading header",
        ));
    }

    if let Some(ref binding) = resolved.snapshot_link_binding {
        let current_blob =
            crate::hashing::resolve_hf_snapshot_leaf_blob_path(binding.snapshot_path());
        if current_blob.as_deref() != Some(binding.resolved_blob_path()) {
            return Err(ModelReadError::fatal(
                "local_source_changed",
                "Hugging Face snapshot symlink binding changed while reading header",
            ));
        }
    }

    if let (Some(parent), Some(leaf)) = (
        resolved.logical_path.parent(),
        resolved.logical_path.file_name().and_then(|n| n.to_str()),
    ) {
        match crate::hashing::stat_companion_pinned(parent, leaf) {
            Ok(Some(stat)) => {
                #[cfg(unix)]
                let matches =
                    stat.len == before.len && stat.dev == before.dev && stat.ino == before.ino;
                #[cfg(not(unix))]
                let matches = stat.len == before.len;
                if !matches {
                    return Err(ModelReadError::fatal(
                        "local_source_changed",
                        "local model path target changed while reading header",
                    ));
                }
                return Ok(());
            }
            Ok(None) => {
                return Err(ModelReadError::fatal(
                    "local_source_changed",
                    "local model path disappeared while reading header",
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::Unsupported => {}
            Err(_) => {
                return Err(ModelReadError::fatal(
                    "local_source_changed",
                    "local model path verification failed after header read",
                ));
            }
        }
    }

    let fallback_meta = std::fs::symlink_metadata(&resolved.physical_path).map_err(|_| {
        ModelReadError::fatal(
            "local_source_changed",
            "local model path verification failed after header read",
        )
    })?;
    if !fallback_meta.is_file() || fallback_meta.len() != before.len {
        return Err(ModelReadError::fatal(
            "local_source_changed",
            "local model file changed while reading header",
        ));
    }
    Ok(())
}

/// Converts a [`LocalFileIdentity`] into a Unix [`CompanionFileStat`] when available.
///
/// Accepts a pre-read [`LocalFileIdentity`]. Returns `Some(CompanionFileStat)` on Unix hosts
/// and `None` on non-Unix hosts. Performs no I/O and cannot fail.
fn identity_to_companion_stat(identity: &LocalFileIdentity) -> Option<CompanionFileStat> {
    #[cfg(unix)]
    {
        Some(CompanionFileStat {
            len: identity.len,
            dev: identity.dev,
            ino: identity.ino,
        })
    }
    #[cfg(not(unix))]
    {
        let _ = identity;
        None
    }
}

/// Maps local filesystem open/stat [`io::Error`] values into typed [`ModelReadError`] codes.
///
/// Accepts an `io::Error`. Maps `NotFound` to `"local_path_not_found"`, symlink/confinement
/// rejections to `"local_symlink_rejected"`, non-regular/invalid inputs to `"local_invalid_input"`,
/// and other I/O failures to `"local_open_failed"`. Performs no I/O and cannot fail.
fn map_local_io_error(err: io::Error) -> ModelReadError {
    if err.kind() == io::ErrorKind::NotFound {
        return ModelReadError::fatal(
            "local_path_not_found",
            format!("local model path not found: {err}"),
        );
    }
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    let is_eloop = matches!(err.raw_os_error(), Some(40 | 62)) || lower.contains("symbolic link");
    if is_eloop {
        return ModelReadError::fatal("local_symlink_rejected", msg);
    }
    if err.kind() == io::ErrorKind::InvalidInput {
        if lower.contains("symlink")
            || lower.contains("symbolic")
            || lower.contains("cross-device")
            || lower.contains("blob")
        {
            return ModelReadError::fatal("local_symlink_rejected", msg);
        }
        return ModelReadError::fatal("local_invalid_input", msg);
    }
    ModelReadError::fatal("local_open_failed", msg)
}

/// Validates that a local directory path contains zero symbolic-link components before `..` folding.
///
/// Accepts a caller-supplied directory `path`. Walks every component from root/cwd using
/// `symlink_metadata`, rejecting any symlink ancestor or leaf and any parent traversal across a
/// missing or non-directory component, then confirms the final target is a real directory.
/// Returns the normalized absolute [`PathBuf`] or a [`ModelReadError`].
fn resolve_no_symlink_dir(path: &Path) -> Result<PathBuf, ModelReadError> {
    let supplied = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(map_local_io_error)?
            .join(path)
    };
    let mut current = PathBuf::new();
    let mut current_is_dir = true;
    for component in supplied.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => {
                current.push(component.as_os_str());
                current_is_dir = true;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if !current_is_dir {
                    return Err(ModelReadError::fatal(
                        "local_invalid_input",
                        "non-directory component before parent traversal",
                    ));
                }
                if !current.pop() {
                    return Err(ModelReadError::fatal(
                        "local_invalid_input",
                        "directory path escapes filesystem root",
                    ));
                }
                current_is_dir = true;
            }
            Component::Normal(part) => {
                current.push(part);
                let meta = std::fs::symlink_metadata(&current).map_err(map_local_io_error)?;
                if meta.file_type().is_symlink() {
                    return Err(ModelReadError::fatal(
                        "local_symlink_rejected",
                        format!(
                            "symbolic-link directory component rejected: {}",
                            current.display()
                        ),
                    ));
                }
                current_is_dir = meta.is_dir();
            }
        }
    }
    let final_meta = std::fs::symlink_metadata(&current).map_err(map_local_io_error)?;
    if final_meta.file_type().is_symlink() {
        return Err(ModelReadError::fatal(
            "local_symlink_rejected",
            "symbolic-link directory target rejected",
        ));
    }
    if !final_meta.is_dir() {
        return Err(ModelReadError::fatal(
            "local_invalid_input",
            "local model directory target is not a directory",
        ));
    }
    Ok(current)
}

/// Reports whether `name` is a safe single-component filename free of separators, dots, and controls.
///
/// Accepts a candidate filename string. Returns `true` only when `1..=255` bytes, not `.` or `..`,
/// and free of `/`, `\`, and ASCII control bytes. Performs no I/O and cannot fail.
fn is_safe_single_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SAFE_BASENAME_BYTES
        && name != "."
        && name != ".."
        && !name
            .bytes()
            .any(|b| b == b'/' || b == b'\\' || b < 0x20 || b == 0x7F)
}

/// Checks whether a filename ends with a given ASCII suffix case-insensitively.
///
/// Accepts `name` and lowercase ASCII `suffix` (for example `".gguf"`). Returns `true` on match.
/// Performs no I/O and cannot fail.
fn ends_with_ignore_ascii_case(name: &str, suffix: &str) -> bool {
    name.len() >= suffix.len()
        && name
            .get(name.len() - suffix.len()..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
}

/// Reports whether a lowercased filename stem contains `token` as a delimiter-bounded segment.
///
/// Accepts `stem_lower` and lowercase `token`. Splits on `-`, `_`, and `.` boundaries so infix
/// patterns (`-mmproj-`, `_mmproj_`, `.mmproj.`, `-dflash-`, etc.) match without matching
/// unrelated substrings inside words. Performs no I/O and cannot fail.
fn has_delimited_token(stem_lower: &str, token: &str) -> bool {
    stem_lower.split(['-', '_', '.']).any(|seg| seg == token)
}

/// Classifies an auxiliary model artifact filename into its canonical auxiliary role, if any.
///
/// Accepts a single basename `filename`. Classifies:
/// - `.gguf` files starting with `mmproj` or containing delimiter-bounded `mmproj` as
///   `"vision_projector"`;
/// - `.gguf` files containing delimiter-bounded `dflash` or `draft` as `"draft_model"`;
/// - `.safetensors` files ending in `_head.safetensors` or `-head.safetensors` as
///   `"auxiliary_head"`.
///
/// Returns `Some(kind)` for auxiliary artifacts or `None` for primary checkpoints. Performs no
/// I/O and cannot fail.
fn classify_auxiliary_filename(filename: &str) -> Option<&'static str> {
    if ends_with_ignore_ascii_case(filename, ".gguf") {
        let stem_lower = filename[..filename.len() - ".gguf".len()].to_ascii_lowercase();
        if stem_lower.starts_with("mmproj") || has_delimited_token(&stem_lower, "mmproj") {
            return Some("vision_projector");
        }
        if has_delimited_token(&stem_lower, "dflash") || has_delimited_token(&stem_lower, "draft") {
            return Some("draft_model");
        }
        return None;
    }
    if ends_with_ignore_ascii_case(filename, "_head.safetensors")
        || ends_with_ignore_ascii_case(filename, "-head.safetensors")
    {
        return Some("auxiliary_head");
    }
    None
}

/// Infers a quantization label from a `config_groups` object inside `compressed-tensors` configs.
///
/// Accepts a `quantization_config` JSON object map. Inspects `config_groups.*.weights` in sorted
/// key order for `(num_bits, type)` pairs (`4`+`float` -> `"NVFP4"`, `8`+`float` -> `"FP8"`,
/// `4`+`int` -> `"INT4"`, `8`+`int` -> `"INT8"`). Returns `Option<&'static str>`. Performs no I/O.
fn infer_quant_from_config_groups(
    qcfg: &serde_json::Map<String, serde_json::Value>,
) -> Option<&'static str> {
    let groups = qcfg.get("config_groups")?.as_object()?;
    let mut keys: Vec<&str> = groups.keys().map(String::as_str).collect();
    keys.sort_unstable();
    for key in keys {
        let Some(weights) = groups
            .get(key)
            .and_then(|group| group.get("weights"))
            .and_then(serde_json::Value::as_object)
        else {
            continue;
        };
        let bits = weights.get("num_bits").and_then(serde_json::Value::as_u64);
        let ty = weights
            .get("type")
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase());
        match (bits, ty.as_deref()) {
            (Some(4), Some("float")) => return Some("NVFP4"),
            (Some(8), Some("float")) => return Some("FP8"),
            (Some(4), Some("int")) => return Some("INT4"),
            (Some(8), Some("int")) => return Some("INT8"),
            _ => {}
        }
    }
    None
}

/// Maps a `quant_algo` string (such as `"NVFP4"`, `"MXFP4"`, `"FP8"`, `"INT4"`) to a canonical hint.
///
/// Accepts an uppercase `quant_algo` token. Returns a canonical quant label or `None`.
/// Performs no I/O and cannot fail.
fn infer_quant_from_algo(algo_upper: &str) -> Option<&'static str> {
    if algo_upper.contains("NVFP4") {
        Some("NVFP4")
    } else if algo_upper.contains("MXFP4") {
        Some("MXFP4")
    } else if algo_upper.contains("FP8") {
        Some("FP8")
    } else if algo_upper.contains("INT4") {
        Some("INT4")
    } else if algo_upper.contains("INT8") {
        Some("INT8")
    } else {
        None
    }
}

/// Infers a canonical quantization hint from one `quantization_config` JSON object.
///
/// Accepts `qcfg` (extracted from top-level or `text_config.quantization_config`). Handles
/// `compressed-tensors`, `modelopt`, `fp8`/`fbgemm_fp8`/`finegrained_fp8`, `awq`, `gptq`,
/// `mxfp4`, and `nvfp4` declarations. Returns `Option<String>`. Performs no I/O and cannot fail.
fn infer_quant_from_quant_config_obj(
    qcfg: &serde_json::Map<String, serde_json::Value>,
) -> Option<String> {
    let method = qcfg
        .get("quant_method")
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    let format = qcfg
        .get("format")
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    let algo = qcfg
        .get("quant_algo")
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_ascii_uppercase());

    let from_format = |fmt: &str| -> Option<&'static str> {
        if fmt.contains("nvfp4") {
            Some("NVFP4")
        } else if fmt.contains("mxfp4") {
            Some("MXFP4")
        } else if fmt.contains("fp8") {
            Some("FP8")
        } else {
            None
        }
    };

    let resolved = match method.as_deref() {
        Some("compressed-tensors") | Some("compressed_tensors") => format
            .as_deref()
            .and_then(from_format)
            .or_else(|| infer_quant_from_config_groups(qcfg))
            .or_else(|| algo.as_deref().and_then(infer_quant_from_algo)),
        Some("modelopt") => algo
            .as_deref()
            .and_then(infer_quant_from_algo)
            .or_else(|| format.as_deref().and_then(from_format))
            .or_else(|| infer_quant_from_config_groups(qcfg)),
        Some("fp8") | Some("fbgemm_fp8") | Some("finegrained_fp8") | Some("float8") => Some("FP8"),
        Some("awq") => Some("AWQ"),
        Some("gptq") => Some("GPTQ"),
        Some("mxfp4") => Some("MXFP4"),
        Some("nvfp4") => Some("NVFP4"),
        _ => algo
            .as_deref()
            .and_then(infer_quant_from_algo)
            .or_else(|| format.as_deref().and_then(from_format))
            .or_else(|| infer_quant_from_config_groups(qcfg)),
    };
    resolved.map(str::to_owned)
}

/// Infers a quantization hint from bounded `config.json` bytes before falling back to tensor dtypes.
///
/// Accepts raw `config_bytes` (`<= 4 MiB`). Inspects top-level `quantization_config` first and
/// falls back to `text_config.quantization_config`, recognizing `compressed-tensors`, `modelopt`,
/// `fp8`/`fbgemm_fp8`/`finegrained_fp8`, `awq`, `gptq`, and `mxfp4`. Returns `Some(label)` when
/// an explicit quantization configuration is found, or `None` on absence or malformed JSON.
/// Performs no I/O and cannot fail.
fn infer_quant_hint_from_config_json(config_bytes: &[u8]) -> Option<String> {
    let root: serde_json::Value = serde_json::from_slice(config_bytes).ok()?;
    let top_qcfg = root
        .get("quantization_config")
        .and_then(serde_json::Value::as_object);
    if let Some(hint) = top_qcfg.and_then(infer_quant_from_quant_config_obj) {
        return Some(hint);
    }
    let text_qcfg = root
        .get("text_config")
        .and_then(|tc| tc.get("quantization_config"))
        .and_then(serde_json::Value::as_object);
    text_qcfg.and_then(infer_quant_from_quant_config_obj)
}

/// Parsed canonical multi-shard filename `<prefix>-<5digit>-of-<5digit>.<ext>`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShardPattern {
    prefix: String,
    index: u32,
    count: u32,
    ext: String,
}

/// Parses a canonical `<prefix>-DDDDD-of-DDDDD.<ext>` shard filename.
///
/// Accepts `filename` (basename only). Requires exact 5-digit ASCII index and count with
/// `1 <= index <= count` and `count >= 2`. Returns `Some(ShardPattern)` on match or `None`.
/// Performs no I/O and cannot fail.
fn parse_shard_pattern(filename: &str) -> Option<ShardPattern> {
    if !is_safe_single_filename(filename) {
        return None;
    }
    let dot_idx = filename.rfind('.')?;
    let stem = filename.get(..dot_idx)?;
    let ext = filename.get(dot_idx + 1..)?;
    if ext.is_empty() || stem.len() < 16 {
        return None;
    }
    let suffix_start = stem.len() - 15;
    if !stem.is_char_boundary(suffix_start) {
        return None;
    }
    let prefix = stem.get(..suffix_start)?;
    let suffix = stem.get(suffix_start..)?;
    if prefix.is_empty() {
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
    Some(ShardPattern {
        prefix: prefix.to_owned(),
        index,
        count,
        ext: ext.to_owned(),
    })
}

/// Formats one canonical shard filename `<prefix>-<5digit>-of-<5digit>.<ext>`.
///
/// Accepts `pat` and 1-based shard `index`. Returns the formatted basename string.
/// Performs no I/O and cannot fail.
fn format_shard_filename(pat: &ShardPattern, index: u32) -> String {
    format!("{}-{index:05}-of-{:05}.{}", pat.prefix, pat.count, pat.ext)
}

/// Safely reads an optional bounded JSON companion file (`<= 4 MiB`) via pinned `open_companion_pinned`.
///
/// Accepts `parent_dir` and single `filename`. Rejects files larger than [`COMPANION_JSON_MAX_BYTES`]
/// before reading and enforces [`BoundedReader`] during streaming. Returns `Some(bytes)` on success
/// or `None` when absent, rejected, oversized, or unreadable.
fn read_bounded_companion_json_bytes(parent_dir: &Path, filename: &str) -> Option<Vec<u8>> {
    if !is_safe_single_filename(filename) {
        return None;
    }
    let file = crate::hashing::open_companion_pinned(parent_dir, filename)
        .ok()
        .flatten()?;
    let file_len = file.metadata().ok()?.len();
    if file_len > COMPANION_JSON_MAX_BYTES {
        return None;
    }
    let mut reader = BoundedReader::new(file, COMPANION_JSON_MAX_BYTES);
    let mut buf = Vec::with_capacity(usize::try_from(file_len).unwrap_or(0));
    if reader.read_to_end(&mut buf).is_err()
        || reader.cap_hit()
        || (buf.len() as u64) > COMPANION_JSON_MAX_BYTES
    {
        return None;
    }
    Some(buf)
}

/// Reports whether `line` (without trailing `\n`) is a closing column-0 YAML frontmatter fence.
///
/// Accepts a raw line slice. Returns `true` for `---` or `...` followed only by ASCII spaces/tabs
/// and optional `\r`. Performs no I/O and cannot fail.
fn is_closing_frontmatter_fence(line: &[u8]) -> bool {
    let stripped = line.strip_suffix(b"\r").unwrap_or(line);
    if let Some(rest) = stripped
        .strip_prefix(b"---")
        .or_else(|| stripped.strip_prefix(b"..."))
    {
        rest.iter().all(|b| matches!(b, b' ' | b'\t'))
    } else {
        false
    }
}

/// Reads up to `buf.len()` bytes without buffering ahead, retrying on `Interrupted`.
///
/// Accepts mutable `reader` and destination `buf`. Returns the exact byte count read (`<= buf.len()`)
/// or an `io::Error`.
fn read_up_to_exact_unbuffered<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(filled)
}

/// Safely reads bounded `README.md` YAML frontmatter (`<= 64 KiB`) with zero Markdown body read-ahead.
///
/// Accepts `parent_dir`. Opens `README.md` via `open_companion_pinned`, checks the leading `---\n`
/// or `---\r\n` fence in 4-5 bytes, and reads single bytes until the column-0 closing `---` or `...`
/// fence within [`COMPANION_README_MAX_BYTES`]. Returns `Some(frontmatter_utf8)` when a valid
/// UTF-8 fenced block is present, or `None` when absent, rejected, unterminated, invalid UTF-8, or capped.
fn read_bounded_readme_frontmatter(parent_dir: &Path) -> Option<String> {
    let mut file = crate::hashing::open_companion_pinned(parent_dir, "README.md")
        .ok()
        .flatten()?;
    let mut first4 = [0u8; 4];
    let n = read_up_to_exact_unbuffered(&mut file, &mut first4).ok()?;
    if n < 4 {
        return None;
    }
    let mut total_read: u64 = 4;
    if first4 == *b"---\n" {
        // Opening LF fence consumed.
    } else if first4 == *b"---\r" {
        let mut b5 = [0u8; 1];
        if read_up_to_exact_unbuffered(&mut file, &mut b5).ok()? != 1 || b5[0] != b'\n' {
            return None;
        }
        total_read = 5;
    } else {
        return None;
    }

    let mut yaml_buf = Vec::with_capacity(512);
    let mut line_buf = Vec::with_capacity(128);
    let mut byte = [0u8; 1];
    loop {
        if total_read >= COMPANION_README_MAX_BYTES {
            return None;
        }
        match file.read(&mut byte) {
            Ok(0) => {
                if !line_buf.is_empty() && is_closing_frontmatter_fence(&line_buf) {
                    return String::from_utf8(yaml_buf).ok();
                }
                return None;
            }
            Ok(_) => {
                let ch = byte[0];
                total_read += 1;
                if ch == b'\n' {
                    if is_closing_frontmatter_fence(&line_buf) {
                        return String::from_utf8(yaml_buf).ok();
                    }
                    yaml_buf.extend_from_slice(&line_buf);
                    yaml_buf.push(b'\n');
                    line_buf.clear();
                } else {
                    line_buf.push(ch);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

/// Optional directory-level companion payload bundle (`config.json`, `tokenizer_config.json`, `README.md`).
#[derive(Default)]
struct OptionalCompanions {
    config_json: Option<Vec<u8>>,
    tokenizer_config_json: Option<Vec<u8>>,
    readme_frontmatter: Option<String>,
}

/// Reads optional bounded sibling companions (`config.json`, `tokenizer_config.json`, `README.md`) from `parent_dir`.
///
/// Accepts `parent_dir`. Returns [`OptionalCompanions`] with missing, oversized, or rejected
/// companions left as `None`. Never panics or errors on optional companion absence.
fn load_optional_companions(parent_dir: &Path) -> OptionalCompanions {
    OptionalCompanions {
        config_json: read_bounded_companion_json_bytes(parent_dir, "config.json"),
        tokenizer_config_json: read_bounded_companion_json_bytes(
            parent_dir,
            "tokenizer_config.json",
        ),
        readme_frontmatter: read_bounded_readme_frontmatter(parent_dir),
    }
}

/// Zero-DOM streaming accumulator for unique validated shard filenames in `*.safetensors.index.json`.
#[derive(Default)]
struct IndexWeightMapAcc {
    shards: BTreeSet<String>,
    retained_bytes: usize,
    shard_cap_exceeded: bool,
    invalid_entry: bool,
}

/// Zero-DOM streaming result parsed from a bounded `*.safetensors.index.json` file.
#[derive(Default)]
struct ParsedLocalIndex {
    saw_weight_map: bool,
    shards: Vec<String>,
    shard_cap_exceeded: bool,
    invalid_entry: bool,
}

/// Serde seed interning validated shard basenames from `weight_map` values without key allocations.
struct LocalIndexShardValueSeed<'a> {
    acc: &'a mut IndexWeightMapAcc,
}

impl<'de> DeserializeSeed<'de> for LocalIndexShardValueSeed<'_> {
    type Value = ();

    /// Deserializes one `weight_map` value and interns it if valid and within shard/byte caps.
    ///
    /// Accepts `self` and any serde `Deserializer`. Returns `Ok(())` or a JSON syntax error.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(LocalIndexShardValueVisitor { acc: self.acc })
    }
}

/// Visitor backing [`LocalIndexShardValueSeed`].
struct LocalIndexShardValueVisitor<'a> {
    acc: &'a mut IndexWeightMapAcc,
}

impl<'de> Visitor<'de> for LocalIndexShardValueVisitor<'_> {
    type Value = ();

    /// Writes the expected type description for serde errors.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a shard basename string inside weight_map")
    }

    /// Validates and interns a single shard basename while enforcing `COMPANION_MAX_SHARDS` and byte caps.
    ///
    /// Accepts `self` and `value`. Returns `Ok(())`. Performs no I/O.
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if !is_safe_single_filename(value) {
            self.acc.invalid_entry = true;
            return Ok(());
        }
        if !self.acc.shards.contains(value) {
            let next_bytes = self.acc.retained_bytes.saturating_add(value.len());
            if self.acc.shards.len() >= COMPANION_MAX_SHARDS
                || next_bytes > MAX_INDEX_RETAINED_BYTES
            {
                self.acc.shard_cap_exceeded = true;
            } else {
                self.acc.retained_bytes = next_bytes;
                self.acc.shards.insert(value.to_owned());
            }
        }
        Ok(())
    }

    /// Marks null values as invalid shard entries.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.acc.invalid_entry = true;
        Ok(())
    }

    /// Marks boolean values as invalid shard entries.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        self.acc.invalid_entry = true;
        Ok(())
    }

    /// Marks signed integers as invalid shard entries.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        self.acc.invalid_entry = true;
        Ok(())
    }

    /// Marks unsigned integers as invalid shard entries.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        self.acc.invalid_entry = true;
        Ok(())
    }

    /// Marks floats as invalid shard entries.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        self.acc.invalid_entry = true;
        Ok(())
    }

    /// Consumes unexpected arrays and marks them invalid.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        self.acc.invalid_entry = true;
        Ok(())
    }

    /// Consumes unexpected objects and marks them invalid.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        self.acc.invalid_entry = true;
        Ok(())
    }
}

/// Serde seed streaming a `weight_map` object with zero tensor-key allocations.
struct LocalIndexWeightMapSeed;

impl<'de> DeserializeSeed<'de> for LocalIndexWeightMapSeed {
    type Value = IndexWeightMapAcc;

    /// Streams `weight_map` entries using `IgnoredAny` for tensor keys.
    ///
    /// Accepts `self` and any serde `Deserializer`. Returns [`IndexWeightMapAcc`] or syntax error.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(LocalIndexWeightMapVisitor)
    }
}

/// Visitor backing [`LocalIndexWeightMapSeed`].
struct LocalIndexWeightMapVisitor;

impl<'de> Visitor<'de> for LocalIndexWeightMapVisitor {
    type Value = IndexWeightMapAcc;

    /// Writes the expected type description for serde errors.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a weight_map JSON object")
    }

    /// Iterates every `(tensor_name, shard_filename)` entry with zero tensor-key allocations.
    ///
    /// Accepts `self` and `map`. Returns [`IndexWeightMapAcc`] or JSON syntax error.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut acc = IndexWeightMapAcc::default();
        while map.next_key::<IgnoredAny>()?.is_some() {
            map.next_value_seed(LocalIndexShardValueSeed { acc: &mut acc })?;
        }
        Ok(acc)
    }
}

/// Serde seed streaming top-level `*.safetensors.index.json` without DOM allocation.
struct LocalSafetensorsIndexSeed;

impl<'de> DeserializeSeed<'de> for LocalSafetensorsIndexSeed {
    type Value = ParsedLocalIndex;

    /// Deserializes `weight_map` while discarding all other top-level keys.
    ///
    /// Accepts `self` and any serde `Deserializer`. Returns [`ParsedLocalIndex`] or syntax error.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(LocalSafetensorsIndexVisitor)
    }
}

/// Visitor backing [`LocalSafetensorsIndexSeed`].
struct LocalSafetensorsIndexVisitor;

impl<'de> Visitor<'de> for LocalSafetensorsIndexVisitor {
    type Value = ParsedLocalIndex;

    /// Writes the expected type description for serde errors.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safetensors.index.json JSON object")
    }

    /// Streams top-level index keys, extracting only `weight_map`.
    ///
    /// Accepts `self` and `map`. Returns [`ParsedLocalIndex`] or JSON syntax error.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = ParsedLocalIndex::default();
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key.as_ref() == "weight_map" {
                out.saw_weight_map = true;
                let acc = map.next_value_seed(LocalIndexWeightMapSeed)?;
                out.shards = acc.shards.into_iter().collect();
                out.shard_cap_exceeded = acc.shard_cap_exceeded;
                out.invalid_entry = acc.invalid_entry;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(out)
    }
}

/// Opens and zero-DOM parses a bounded `*.safetensors.index.json` manifest in `parent_dir`.
///
/// Accepts `parent_dir` and validated `index_name`. Returns `Ok(Some(ParsedLocalIndex))` when
/// present and validly parsed, `Ok(None)` when absent, or `Err(String)` describing why an existing
/// manifest could not be trusted (oversized, malformed JSON, missing `weight_map`, unsafe/capped shard).
fn load_local_safetensors_index(
    parent_dir: &Path,
    index_name: &str,
) -> Result<Option<ParsedLocalIndex>, String> {
    if !is_safe_single_filename(index_name) {
        return Ok(None);
    }
    let file = match crate::hashing::open_companion_pinned(parent_dir, index_name) {
        Ok(Some(f)) => f,
        Ok(None) => return Ok(None),
        Err(err) if err.kind() == io::ErrorKind::Unsupported => return Ok(None),
        Err(_) => return Err(format!("failed to open {index_name}")),
    };
    let file_len = file
        .metadata()
        .map(|m| m.len())
        .map_err(|_| format!("failed to stat {index_name}"))?;
    if file_len > COMPANION_JSON_MAX_BYTES {
        return Err(format!("{index_name} exceeds 4 MiB index limit"));
    }
    let mut reader = BoundedReader::new(file, COMPANION_JSON_MAX_BYTES);
    let mut bytes = Vec::with_capacity(usize::try_from(file_len).unwrap_or(0));
    if reader.read_to_end(&mut bytes).is_err()
        || reader.cap_hit()
        || (bytes.len() as u64) > COMPANION_JSON_MAX_BYTES
    {
        return Err(format!("{index_name} exceeds 4 MiB index limit"));
    }
    let mut de = serde_json::Deserializer::from_slice(&bytes);
    let parsed = LocalSafetensorsIndexSeed
        .deserialize(&mut de)
        .and_then(|val| de.end().map(|()| val))
        .map_err(|_| format!("failed to parse {index_name}"))?;
    if parsed.shard_cap_exceeded {
        return Err(format!(
            "{index_name} exceeds {COMPANION_MAX_SHARDS}-shard or basename retention cap"
        ));
    }
    if parsed.invalid_entry {
        return Err(format!("{index_name} contains an unsafe weight_map entry"));
    }
    if !parsed.saw_weight_map || parsed.shards.is_empty() {
        return Err(format!("{index_name} is missing a non-empty weight_map"));
    }
    Ok(Some(parsed))
}

/// Computes allowlisted `*.safetensors.index.json` candidates for a single `.safetensors` filename.
///
/// Accepts `target_name` and optional parsed [`ShardPattern`]. Returns at most two validated
/// candidate basenames without running `read_dir`. Performs no I/O and cannot fail.
fn candidate_safetensors_index_names(
    target_name: &str,
    shard_pat: Option<&ShardPattern>,
) -> Vec<String> {
    let mut names = Vec::with_capacity(2);
    if let Some(pat) = shard_pat {
        let primary = format!("{}.safetensors.index.json", pat.prefix);
        if is_safe_single_filename(&primary) {
            names.push(primary);
        }
    } else if ends_with_ignore_ascii_case(target_name, ".safetensors") {
        let stem = &target_name[..target_name.len() - ".safetensors".len()];
        if !stem.is_empty() {
            let primary = format!("{stem}.safetensors.index.json");
            if is_safe_single_filename(&primary) {
                names.push(primary);
            }
        }
    }
    let default_name = "model.safetensors.index.json".to_owned();
    if !names.contains(&default_name) {
        names.push(default_name);
    }
    names
}

/// Outcome of verifying a list of expected sibling shard filenames via pinned `stat()`.
struct VerifiedShardSet {
    members: Vec<LocalMemberFact>,
    member_stats: Vec<Option<CompanionFileStat>>,
    complete: bool,
    missing_count: usize,
    duplicate_inode_count: usize,
}

/// Verifies expected sibling shard filenames in `parent_dir`, rejecting duplicate physical `(dev, ino)` aliases.
///
/// Accepts `parent_dir`, ordered `expected_shards` (`<= 512`), and an optional pinned primary
/// `(filename, len, stat)` so the already-opened target file never disagrees with its pinned stat.
/// Uses `stat_companion_pinned` for every sibling without reading weight bytes. Distinct required
/// shard names that resolve to the same physical `(dev, ino)` inode are not double-counted in
/// `members` and increment `duplicate_inode_count`, forcing `complete = false`. Returns
/// [`VerifiedShardSet`] recording all present unique-inode members, their verified stats, exact
/// missing count, and duplicate-inode alias count.
fn verify_local_shards(
    parent_dir: &Path,
    expected_shards: &[String],
    pinned_primary: Option<(&str, u64, Option<CompanionFileStat>)>,
) -> VerifiedShardSet {
    let mut members = Vec::with_capacity(expected_shards.len());
    let mut member_stats = Vec::with_capacity(expected_shards.len());
    let mut seen_inodes: HashMap<(u64, u64), u64> = HashMap::new();
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut missing_count: usize = 0;
    let mut duplicate_inode_count: usize = 0;

    for shard_name in expected_shards.iter().take(COMPANION_MAX_SHARDS) {
        if !seen_names.insert(shard_name.as_str()) {
            continue;
        }
        let stat_opt = if let Some((primary_name, primary_len, primary_stat)) = pinned_primary
            && shard_name == primary_name
        {
            Some((primary_len, primary_stat))
        } else {
            crate::hashing::stat_companion_pinned(parent_dir, shard_name)
                .ok()
                .flatten()
                .map(|st| (st.len, Some(st)))
        };

        let Some((len, stat)) = stat_opt else {
            missing_count += 1;
            continue;
        };

        if let Some(st) = stat {
            match seen_inodes.entry((st.dev, st.ino)) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(len);
                    members.push(LocalMemberFact {
                        filename: shard_name.clone(),
                        bytes: len,
                    });
                    member_stats.push(Some(st));
                }
                std::collections::hash_map::Entry::Occupied(_) => {
                    // Distinct required shard names resolved to the same physical file inode.
                    duplicate_inode_count += 1;
                }
            }
        } else {
            members.push(LocalMemberFact {
                filename: shard_name.clone(),
                bytes: len,
            });
            member_stats.push(None);
        }
    }

    let complete = missing_count == 0
        && duplicate_inode_count == 0
        && !expected_shards.is_empty()
        && expected_shards.len() <= COMPANION_MAX_SHARDS
        && members.len() == seen_names.len();
    VerifiedShardSet {
        members,
        member_stats,
        complete,
        missing_count,
        duplicate_inode_count,
    }
}

/// Formats a deterministic completeness warning note for an incomplete [`VerifiedShardSet`].
///
/// Accepts `verified`, the expected distinct shard count `expected_count`, format label
/// `kind_label` (`"GGUF"` or `"safetensors"`), and optional `index_name` when shards were listed
/// in a `*.safetensors.index.json` manifest. Returns `None` when `verified.complete` is `true`,
/// or `Some(note)` explaining missing shards, duplicate shard names resolving to the same file
/// inode, or both. Performs no I/O and cannot fail.
fn shard_completeness_note(
    verified: &VerifiedShardSet,
    expected_count: usize,
    kind_label: &str,
    index_name: Option<&str>,
) -> Option<String> {
    if verified.complete {
        return None;
    }
    let source_suffix = match index_name {
        Some(name) => format!(" listed in {name}"),
        None => String::new(),
    };
    let mut parts = Vec::new();
    if verified.missing_count > 0 {
        parts.push(format!(
            "missing {} of {expected_count} {kind_label} shards{source_suffix}",
            verified.missing_count
        ));
    }
    if verified.duplicate_inode_count > 0 {
        let noun = if verified.duplicate_inode_count == 1 {
            "name"
        } else {
            "names"
        };
        parts.push(format!(
            "{} duplicate {kind_label} shard {noun} resolved to the same file inode (expected {expected_count} distinct shards{source_suffix})",
            verified.duplicate_inode_count
        ));
    }
    if parts.is_empty() {
        parts.push(format!(
            "incomplete {kind_label} shard set ({} of {expected_count} unique shards verified{source_suffix})",
            verified.members.len()
        ));
    }
    Some(parts.join("; "))
}

/// Discovers sibling auxiliary model files inside `parent_dir` via bounded non-recursive `read_dir`.
///
/// Accepts `parent_dir` and optional `skip_filename` (to avoid listing the primary file as its own
/// auxiliary). Scans at most [`LOCAL_DIR_MAX_ENTRIES`] immediate entries, classifying each entry
/// with [`classify_auxiliary_filename`] (`"vision_projector"`, `"draft_model"`, `"auxiliary_head"`),
/// stat-verifying via `stat_companion_pinned`, and deduplicating by `(dev, ino)`. Returns
/// deterministically sorted [`LocalAuxMemberFact`] entries. Never recurses or panics.
fn discover_sibling_auxiliaries(
    parent_dir: &Path,
    skip_filename: Option<&str>,
) -> Vec<LocalAuxMemberFact> {
    let Ok(read_dir) = std::fs::read_dir(parent_dir) else {
        return Vec::new();
    };
    let mut candidates: Vec<(String, &'static str)> = Vec::new();
    for entry in read_dir.take(LOCAL_DIR_MAX_ENTRIES).flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !is_safe_single_filename(&name) {
            continue;
        }
        if skip_filename.is_some_and(|skip| skip == name) {
            continue;
        }
        if let Some(kind) = classify_auxiliary_filename(&name) {
            candidates.push((name, kind));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    candidates.dedup_by(|a, b| a.0 == b.0);

    let mut seen_inodes = BTreeSet::new();
    let mut out = Vec::new();
    for (name, kind) in candidates {
        if let Ok(Some(stat)) = crate::hashing::stat_companion_pinned(parent_dir, &name)
            && seen_inodes.insert((stat.dev, stat.ino))
        {
            out.push(LocalAuxMemberFact {
                filename: name,
                kind: kind.to_owned(),
                bytes: stat.len,
            });
        }
    }
    out
}

/// `Read + Seek` wrapper enforcing a shared cumulative byte cap across GGUF shard headers.
struct BudgetedShardReader<R> {
    inner: R,
    remaining: u64,
    bytes_read: u64,
    cap_hit: bool,
}

impl<R> BudgetedShardReader<R> {
    /// Creates a budgeted reader allowing at most `remaining` additional bytes to be read.
    ///
    /// Accepts seekable reader `inner` and remaining package metadata budget `remaining`.
    /// Returns a [`BudgetedShardReader`] initialized at zero bytes read. Performs no I/O and cannot fail.
    fn new(inner: R, remaining: u64) -> Self {
        Self {
            inner,
            remaining,
            bytes_read: 0,
            cap_hit: false,
        }
    }

    /// Returns the exact number of bytes read through this wrapper so far.
    ///
    /// Accepts `&self`. Returns `u64` bytes read. Performs no I/O and cannot fail.
    fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Reports whether reading was stopped because the shared byte budget reached zero.
    ///
    /// Accepts `&self`. Returns `true` iff a read attempted to exceed `remaining`. Performs no I/O.
    fn cap_hit(&self) -> bool {
        self.cap_hit
    }
}

impl<R: Read> Read for BudgetedShardReader<R> {
    /// Reads up to `min(buf.len(), remaining)` bytes from `inner`, failing cleanly once exhausted.
    ///
    /// Accepts `&mut self` and destination `buf`. Returns the byte count read or an `io::Error`
    /// when `remaining` reaches zero or `inner.read` fails.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.remaining == 0 {
            self.cap_hit = true;
            return Err(io::Error::other(
                "GGUF package cumulative metadata byte cap exceeded",
            ));
        }
        let allowed = usize::try_from(self.remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let n = self.inner.read(&mut buf[..allowed])?;
        self.remaining = self.remaining.saturating_sub(n as u64);
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        Ok(n)
    }
}

impl<R: Seek> Seek for BudgetedShardReader<R> {
    /// Delegates seek positioning directly to `inner`.
    ///
    /// Accepts `&mut self` and `pos`. Returns the new stream offset or an `io::Error`.
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Strips shard-local tensor inventory from a [`GgufGeometryRead`] while preserving KV `facts`.
///
/// Accepts a [`GgufGeometryRead`]. Marks `coverage` as [`GgufScanCoverage::TruncatedTensorDirectory`]
/// and clears `tensors` and `dir_end_offset` so partial single-shard inventories are never mistaken
/// for package-wide totals or maximum tensor sizes. Performs no I/O and cannot fail.
fn withhold_partial_gguf_tensors(mut geom: GgufGeometryRead) -> GgufGeometryRead {
    geom.coverage = GgufScanCoverage::TruncatedTensorDirectory;
    geom.tensors = None;
    geom.dir_end_offset = None;
    geom
}

/// Merges [`GgufGeometryFacts`] across split GGUF shards, canonically preferring shard 1.
///
/// Accepts primary shard `primary` (shard 1 when available) and ordered `extras` (`2..=N`).
/// Retains `primary.version`, `primary.alignment`, and `primary.split_no`, ORs
/// `chat_template_has_thinking`, and fills any missing (`None`) architecture/KV fields from
/// subsequent shards in ascending shard order so opening any shard or the directory yields
/// identical [`GgufGeometryFacts`]. Performs no I/O and cannot fail.
fn merge_gguf_geometry_facts(
    primary: &GgufGeometryFacts,
    extras: &[&GgufGeometryFacts],
) -> GgufGeometryFacts {
    let mut merged = primary.clone();
    for extra in extras {
        if merged.version == 0 {
            merged.version = extra.version;
        }
        if merged.architecture.is_none() {
            merged.architecture = extra.architecture.clone();
        }
        if merged.name.is_none() {
            merged.name = extra.name.clone();
        }
        if merged.file_type.is_none() {
            merged.file_type = extra.file_type;
        }
        if merged.base_model_repo_url.is_none() {
            merged.base_model_repo_url = extra.base_model_repo_url.clone();
        }
        if merged.split_count.is_none() {
            merged.split_count = extra.split_count;
        }
        if merged.split_tensors_count.is_none() {
            merged.split_tensors_count = extra.split_tensors_count;
        }
        if merged.vocab_size.is_none() {
            merged.vocab_size = extra.vocab_size;
        }
        merged.chat_template_has_thinking |= extra.chat_template_has_thinking;
        if merged.block_count.is_none() {
            merged.block_count = extra.block_count;
        }
        if merged.embedding_length.is_none() {
            merged.embedding_length = extra.embedding_length;
        }
        if merged.context_length.is_none() {
            merged.context_length = extra.context_length;
        }
        if merged.feed_forward_length.is_none() {
            merged.feed_forward_length = extra.feed_forward_length;
        }
        if merged.expert_count.is_none() {
            merged.expert_count = extra.expert_count;
        }
        if merged.expert_used_count.is_none() {
            merged.expert_used_count = extra.expert_used_count;
        }
        if merged.expert_shared_count.is_none() {
            merged.expert_shared_count = extra.expert_shared_count;
        }
        if merged.expert_feed_forward_length.is_none() {
            merged.expert_feed_forward_length = extra.expert_feed_forward_length;
        }
        if merged.expert_shared_feed_forward_length.is_none() {
            merged.expert_shared_feed_forward_length = extra.expert_shared_feed_forward_length;
        }
        if merged.attention_head_count.is_none() {
            merged.attention_head_count = extra.attention_head_count;
        }
        if merged.attention_head_count_kv.is_none() {
            merged.attention_head_count_kv = extra.attention_head_count_kv;
        }
        if merged.attention_head_count_kv_per_layer.is_none() {
            merged.attention_head_count_kv_per_layer =
                extra.attention_head_count_kv_per_layer.clone();
        }
        if merged.attention_key_length.is_none() {
            merged.attention_key_length = extra.attention_key_length;
        }
        if merged.attention_value_length.is_none() {
            merged.attention_value_length = extra.attention_value_length;
        }
        if merged.attention_sliding_window.is_none() {
            merged.attention_sliding_window = extra.attention_sliding_window;
        }
        if merged.attention_sliding_window_pattern.is_none() {
            merged.attention_sliding_window_pattern =
                extra.attention_sliding_window_pattern.clone();
        }
        if merged.attention_kv_lora_rank.is_none() {
            merged.attention_kv_lora_rank = extra.attention_kv_lora_rank;
        }
        if merged.attention_key_length_mla.is_none() {
            merged.attention_key_length_mla = extra.attention_key_length_mla;
        }
        if merged.attention_value_length_mla.is_none() {
            merged.attention_value_length_mla = extra.attention_value_length_mla;
        }
        if merged.rope_dimension_count.is_none() {
            merged.rope_dimension_count = extra.rope_dimension_count;
        }
        if merged.rope_scaling_type.is_none() {
            merged.rope_scaling_type = extra.rope_scaling_type.clone();
        }
        if merged.rope_scaling_factor.is_none() {
            merged.rope_scaling_factor = extra.rope_scaling_factor;
        }
        if merged.rope_original_context_length.is_none() {
            merged.rope_original_context_length = extra.rope_original_context_length;
        }
        if merged.ssm_inner_size.is_none() {
            merged.ssm_inner_size = extra.ssm_inner_size;
        }
        if merged.ssm_state_size.is_none() {
            merged.ssm_state_size = extra.ssm_state_size;
        }
        if merged.ssm_conv_kernel.is_none() {
            merged.ssm_conv_kernel = extra.ssm_conv_kernel;
        }
        if merged.ssm_group_count.is_none() {
            merged.ssm_group_count = extra.ssm_group_count;
        }
        if merged.ssm_time_step_rank.is_none() {
            merged.ssm_time_step_rank = extra.ssm_time_step_rank;
        }
        if merged.ssm_layer_pattern.is_none() {
            merged.ssm_layer_pattern = extra.ssm_layer_pattern.clone();
        }
        if merged.full_attention_interval.is_none() {
            merged.full_attention_interval = extra.full_attention_interval;
        }
    }
    merged
}

/// Merges complete per-shard [`GgufTensorInventory`] summaries across all shards `1..=N`.
///
/// Accepts non-empty slice `inventories` from all shards of a split GGUF package. Computes
/// checked sums for `total_tensors`, `total_elements`, `total_unpadded_bytes`,
/// `block_unpadded_bytes`, `non_block_unpadded_bytes`, and per-dtype `by_dtype` counters, takes
/// the package-wide `max` of `largest_tensor_bytes`, and clears `total_unpadded_bytes` /
/// `largest_tensor_bytes` if any shard carries `has_unknown_dtype_extent`. Returns
/// `Ok(GgufTensorInventory)` or `Err(reason)` if any `u64` sum overflows. Performs no I/O.
fn merge_gguf_tensor_inventories(
    inventories: &[&GgufTensorInventory],
) -> Result<GgufTensorInventory, &'static str> {
    let mut total_tensors: u64 = 0;
    let mut total_elements: u64 = 0;
    let mut total_unpadded: Option<u64> = Some(0);
    let mut block_unpadded: Option<u64> = Some(0);
    let mut non_block_unpadded: Option<u64> = Some(0);
    let mut largest_tensor_bytes: Option<u64> = None;
    let mut has_unknown_dtype_extent = false;
    let mut by_dtype: BTreeMap<String, GgufDtypeStats> = BTreeMap::new();

    for inv in inventories {
        total_tensors = total_tensors
            .checked_add(inv.total_tensors)
            .ok_or("merged GGUF tensor count overflowed u64")?;
        total_elements = total_elements
            .checked_add(inv.total_elements)
            .ok_or("merged GGUF element count overflowed u64")?;
        has_unknown_dtype_extent |= inv.has_unknown_dtype_extent;

        total_unpadded = match (total_unpadded, inv.total_unpadded_bytes) {
            (Some(acc), Some(v)) => Some(
                acc.checked_add(v)
                    .ok_or("merged GGUF total unpadded bytes overflowed u64")?,
            ),
            _ => None,
        };
        block_unpadded = match (block_unpadded, inv.block_unpadded_bytes) {
            (Some(acc), Some(v)) => Some(
                acc.checked_add(v)
                    .ok_or("merged GGUF block unpadded bytes overflowed u64")?,
            ),
            _ => None,
        };
        non_block_unpadded = match (non_block_unpadded, inv.non_block_unpadded_bytes) {
            (Some(acc), Some(v)) => Some(
                acc.checked_add(v)
                    .ok_or("merged GGUF non-block unpadded bytes overflowed u64")?,
            ),
            _ => None,
        };

        if let Some(shard_largest) = inv.largest_tensor_bytes {
            largest_tensor_bytes =
                Some(largest_tensor_bytes.map_or(shard_largest, |prev| prev.max(shard_largest)));
        }

        for (dtype, stats) in &inv.by_dtype {
            match by_dtype.entry(dtype.clone()) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert(stats.clone());
                }
                std::collections::btree_map::Entry::Occupied(mut slot) => {
                    let entry = slot.get_mut();
                    entry.tensor_count = entry
                        .tensor_count
                        .checked_add(stats.tensor_count)
                        .ok_or("merged GGUF per-dtype tensor count overflowed u64")?;
                    entry.elements = entry
                        .elements
                        .checked_add(stats.elements)
                        .ok_or("merged GGUF per-dtype element count overflowed u64")?;
                    entry.unpadded_bytes = match (entry.unpadded_bytes, stats.unpadded_bytes) {
                        (Some(acc), Some(v)) => Some(
                            acc.checked_add(v)
                                .ok_or("merged GGUF per-dtype unpadded bytes overflowed u64")?,
                        ),
                        _ => None,
                    };
                }
            }
        }
    }

    if has_unknown_dtype_extent {
        total_unpadded = None;
        largest_tensor_bytes = None;
    }

    Ok(GgufTensorInventory {
        total_tensors,
        total_elements,
        total_unpadded_bytes: total_unpadded,
        block_unpadded_bytes: block_unpadded,
        non_block_unpadded_bytes: non_block_unpadded,
        largest_tensor_bytes,
        by_dtype,
        has_unknown_dtype_extent,
    })
}

/// Verifies that an opened shard descriptor matches the stat identity recorded during shard verification.
///
/// Accepts opened `identity`, `expected_len`, and optional Unix `expected_stat`. Checks `(dev, ino, len)`
/// on Unix when `expected_stat` is available and `len` otherwise. Returns `Ok(())` on match or
/// `Err(reason)` if the file changed or was replaced between `stat()` and `open()`. Performs no I/O.
fn verify_opened_identity_matches_stat(
    identity: &LocalFileIdentity,
    expected_len: u64,
    expected_stat: Option<CompanionFileStat>,
) -> Result<(), &'static str> {
    #[cfg(unix)]
    if let Some(st) = expected_stat {
        if identity.dev != st.dev || identity.ino != st.ino || identity.len != st.len {
            return Err("file identity changed between shard verification and open");
        }
        return Ok(());
    }
    #[cfg(not(unix))]
    let _ = expected_stat;

    if identity.len != expected_len {
        return Err("file length changed between shard verification and open");
    }
    Ok(())
}

/// Outcome of reading one sibling GGUF shard header within a shared package metadata byte budget.
enum ShardHeaderOutcome {
    Ok(Box<GgufGeometryRead>),
    CapExceeded,
    Failed(String),
}

/// Safely opens and parses one verified sibling GGUF shard header within `budget_remaining`.
///
/// Accepts `parent_dir`, single `filename`, `expected_len`, optional verified `expected_stat`,
/// and mutable `budget_remaining`. Opens through `crate::hashing::open_inspect_source`
/// (`O_NOFOLLOW` / 1-hop HF snapshot rules, regular file), confirms `(dev, ino, len)` matches
/// `expected_stat`, parses strictly header + tensor directory via [`read_gguf_geometry`] wrapped in
/// [`BudgetedShardReader`], deducts exact bytes read from `budget_remaining`, and verifies post-read
/// descriptor and path stability with [`verify_pinned_unchanged`]. Returns [`ShardHeaderOutcome`].
fn inspect_gguf_shard_verified(
    parent_dir: &Path,
    filename: &str,
    expected_len: u64,
    expected_stat: Option<CompanionFileStat>,
    budget_remaining: &mut u64,
) -> ShardHeaderOutcome {
    if !is_safe_single_filename(filename) {
        return ShardHeaderOutcome::Failed("unsafe shard filename".to_owned());
    }
    let target = parent_dir.join(filename);
    let mut resolved = match crate::hashing::open_inspect_source(&target) {
        Ok(r) => r,
        Err(err) => return ShardHeaderOutcome::Failed(map_local_io_error(err).message),
    };
    let before_id = match capture_file_identity(&resolved.file) {
        Ok(id) => id,
        Err(err) => return ShardHeaderOutcome::Failed(err.message),
    };
    if let Err(reason) =
        verify_opened_identity_matches_stat(&before_id, expected_len, expected_stat)
    {
        return ShardHeaderOutcome::Failed(reason.to_owned());
    }

    let mut budgeted = BudgetedShardReader::new(&mut resolved.file, *budget_remaining);
    let read_res = read_gguf_geometry(
        &mut budgeted,
        GgufReadMode::FullFile {
            file_len: resolved.file_len,
        },
    );
    *budget_remaining = budget_remaining.saturating_sub(budgeted.bytes_read());

    if budgeted.cap_hit() {
        return ShardHeaderOutcome::CapExceeded;
    }
    let geom = match read_res {
        Ok(g) => g,
        Err(err) if err.code == "model_header_cap_exceeded" => {
            return ShardHeaderOutcome::CapExceeded;
        }
        Err(err) => return ShardHeaderOutcome::Failed(err.message),
    };
    if let Err(err) = verify_pinned_unchanged(&resolved, &before_id) {
        return ShardHeaderOutcome::Failed(err.message);
    }
    ShardHeaderOutcome::Ok(Box::new(geom))
}

/// Already-opened GGUF shard header reused during split-package assembly to avoid duplicate reads.
struct PreReadGgufShard<'a> {
    filename: &'a str,
    geom: GgufGeometryRead,
    bytes_read: u64,
}

/// Consolidated outcome of package-wide split GGUF header inspection across shards `1..=N`.
struct SplitGgufInspection {
    geom: Option<GgufGeometryRead>,
    members: Vec<LocalMemberFact>,
    complete: bool,
    completeness_note: Option<String>,
}

/// Inspects and merges bounded GGUF headers across all verified shards `1..=N` of a split package.
///
/// Accepts `parent_dir`, canonical [`ShardPattern`] `pat`, stat-verified `verified` shard set,
/// optional already-read shard `pre_read` (reused without reopening), and shared cumulative
/// `metadata_cap_bytes`. When `verified.complete` is `true`, inspects every verified shard `1..=N`
/// in ascending order under one cumulative metadata byte budget, canonically preferring shard 1's
/// KV `facts` and merging all `1..=N` tensor inventories (including package-wide `max`
/// `largest_tensor_bytes`). When any shard is missing, duplicated, unreadable, mismatched, or hits
/// the cumulative metadata cap, withholds partial tensor inventories (`tensors = None`,
/// `coverage = TruncatedTensorDirectory`) and records a clear diagnostic note. Returns
/// [`SplitGgufInspection`].
fn inspect_verified_split_gguf_package(
    parent_dir: &Path,
    pat: &ShardPattern,
    verified: VerifiedShardSet,
    pre_read: Option<PreReadGgufShard<'_>>,
    metadata_cap_bytes: u64,
) -> SplitGgufInspection {
    if !verified.complete {
        let mut notes = Vec::new();
        let base_geom = if let Some(pre) = pre_read {
            if let Some(hdr_cnt) = pre.geom.facts.split_count
                && hdr_cnt != pat.count
            {
                notes.push(format!(
                    "GGUF split.count ({hdr_cnt}) disagrees with filename shard count ({})",
                    pat.count
                ));
            }
            Some(withhold_partial_gguf_tensors(pre.geom))
        } else if let (Some(first), Some(first_stat)) = (
            verified.members.first(),
            verified.member_stats.first().copied(),
        ) {
            let mut budget = metadata_cap_bytes;
            match inspect_gguf_shard_verified(
                parent_dir,
                &first.filename,
                first.bytes,
                first_stat,
                &mut budget,
            ) {
                ShardHeaderOutcome::Ok(geom) => {
                    if let Some(hdr_cnt) = geom.facts.split_count
                        && hdr_cnt != pat.count
                    {
                        notes.push(format!(
                            "GGUF split.count ({hdr_cnt}) disagrees with filename shard count ({})",
                            pat.count
                        ));
                    }
                    Some(withhold_partial_gguf_tensors(*geom))
                }
                ShardHeaderOutcome::CapExceeded => {
                    notes.push(format!(
                        "GGUF package metadata cap ({metadata_cap_bytes} bytes) exceeded while inspecting shard {}",
                        first.filename
                    ));
                    None
                }
                ShardHeaderOutcome::Failed(reason) => {
                    notes.push(format!(
                        "failed to inspect GGUF shard {}: {reason}",
                        first.filename
                    ));
                    None
                }
            }
        } else {
            None
        };

        if let Some(shard_note) =
            shard_completeness_note(&verified, pat.count as usize, "GGUF", None)
        {
            notes.push(shard_note);
        }
        let completeness_note = (!notes.is_empty()).then(|| notes.join("; "));
        return SplitGgufInspection {
            geom: base_geom,
            members: verified.members,
            complete: false,
            completeness_note,
        };
    }

    let mut pre_read = pre_read;
    let mut budget_remaining = metadata_cap_bytes;
    let mut cap_exceeded_at: Option<(usize, String)> = None;
    let mut failed_shard: Option<(String, String)> = None;
    let mut header_mismatches: Vec<String> = Vec::new();
    let mut shard_reads: Vec<(usize, GgufGeometryRead)> =
        Vec::with_capacity(verified.members.len());

    if let Some(ref pre) = pre_read {
        if pre.bytes_read > budget_remaining {
            cap_exceeded_at = Some((1, pre.filename.to_owned()));
            budget_remaining = 0;
        } else {
            budget_remaining -= pre.bytes_read;
        }
    }

    if cap_exceeded_at.is_none() {
        for (shard_idx, (member, expected_stat)) in verified
            .members
            .iter()
            .zip(verified.member_stats.iter().copied())
            .enumerate()
        {
            let outcome = if pre_read
                .as_ref()
                .is_some_and(|pre| pre.filename == member.filename)
            {
                ShardHeaderOutcome::Ok(Box::new(
                    pre_read.take().expect("matched pre_read shard").geom,
                ))
            } else {
                inspect_gguf_shard_verified(
                    parent_dir,
                    &member.filename,
                    member.bytes,
                    expected_stat,
                    &mut budget_remaining,
                )
            };

            match outcome {
                ShardHeaderOutcome::Ok(geom) => {
                    let geom = *geom;
                    if let Some(hdr_cnt) = geom.facts.split_count
                        && hdr_cnt != pat.count
                    {
                        header_mismatches.push(format!(
                            "GGUF shard {} split.count ({hdr_cnt}) disagrees with filename shard count ({})",
                            member.filename, pat.count
                        ));
                    }
                    if let Some(hdr_no) = geom.facts.split_no
                        && hdr_no != shard_idx as u32
                    {
                        header_mismatches.push(format!(
                            "GGUF shard {} split.no ({hdr_no}) disagrees with filename shard index ({shard_idx})",
                            member.filename
                        ));
                    }
                    shard_reads.push((shard_idx, geom));
                }
                ShardHeaderOutcome::CapExceeded => {
                    cap_exceeded_at = Some((shard_idx + 1, member.filename.clone()));
                    break;
                }
                ShardHeaderOutcome::Failed(reason) => {
                    failed_shard = Some((member.filename.clone(), reason));
                    break;
                }
            }
        }
    }

    // Build canonical merged KV facts preferring shard 1 (index 0) and filling missing fields in shard order.
    let mut ordered_facts: Vec<(usize, &GgufGeometryFacts)> = shard_reads
        .iter()
        .map(|(idx, geom)| (*idx, &geom.facts))
        .collect();
    if let Some(ref unused_pre) = pre_read {
        let pre_idx = verified
            .members
            .iter()
            .position(|m| m.filename == unused_pre.filename)
            .unwrap_or(usize::MAX);
        ordered_facts.push((pre_idx, &unused_pre.geom.facts));
    }
    ordered_facts.sort_by_key(|(idx, _)| *idx);

    let Some((_, primary_facts)) = ordered_facts.first().copied() else {
        let mut notes = header_mismatches;
        if let Some((shard_num, shard_name)) = cap_exceeded_at {
            notes.push(format!(
                "GGUF package metadata cap ({metadata_cap_bytes} bytes) exceeded while inspecting shard {shard_num} of {} ({shard_name}); package-wide tensor inventory unavailable",
                verified.members.len()
            ));
        }
        if let Some((shard_name, reason)) = failed_shard {
            notes.push(format!(
                "failed to inspect GGUF shard {shard_name}: {reason}; package-wide tensor inventory unavailable"
            ));
        }
        return SplitGgufInspection {
            geom: None,
            members: verified.members,
            complete: false,
            completeness_note: (!notes.is_empty()).then(|| notes.join("; ")),
        };
    };

    let extra_facts: Vec<&GgufGeometryFacts> =
        ordered_facts.iter().skip(1).map(|(_, f)| *f).collect();
    let merged_facts = merge_gguf_geometry_facts(primary_facts, &extra_facts);

    let all_shards_read = shard_reads.len() == verified.members.len()
        && cap_exceeded_at.is_none()
        && failed_shard.is_none()
        && header_mismatches.is_empty();
    let all_inventories: Option<Vec<&GgufTensorInventory>> = if all_shards_read {
        shard_reads
            .iter()
            .map(|(_, g)| {
                (g.coverage == GgufScanCoverage::Complete)
                    .then_some(g.tensors.as_ref())
                    .flatten()
            })
            .collect()
    } else {
        None
    };

    if let Some(inventories) = all_inventories {
        match merge_gguf_tensor_inventories(&inventories) {
            Ok(merged_inv) => {
                let dir_end_offset = shard_reads.first().and_then(|(_, g)| g.dir_end_offset);
                return SplitGgufInspection {
                    geom: Some(GgufGeometryRead {
                        facts: merged_facts,
                        coverage: GgufScanCoverage::Complete,
                        tensors: Some(merged_inv),
                        dir_end_offset,
                    }),
                    members: verified.members,
                    complete: true,
                    completeness_note: None,
                };
            }
            Err(overflow_msg) => {
                return SplitGgufInspection {
                    geom: Some(withhold_partial_gguf_tensors(GgufGeometryRead {
                        facts: merged_facts,
                        coverage: GgufScanCoverage::TruncatedTensorDirectory,
                        tensors: None,
                        dir_end_offset: None,
                    })),
                    members: verified.members,
                    complete: false,
                    completeness_note: Some(format!(
                        "{overflow_msg}; package-wide tensor inventory unavailable"
                    )),
                };
            }
        }
    }

    let mut notes = Vec::new();
    notes.extend(header_mismatches.iter().cloned());
    if let Some((shard_num, ref shard_name)) = cap_exceeded_at {
        notes.push(format!(
            "GGUF package metadata cap ({metadata_cap_bytes} bytes) exceeded while inspecting shard {shard_num} of {} ({shard_name}); package-wide tensor inventory unavailable",
            verified.members.len()
        ));
    }
    if let Some((ref shard_name, ref reason)) = failed_shard {
        notes.push(format!(
            "failed to inspect GGUF shard {shard_name}: {reason}; package-wide tensor inventory unavailable"
        ));
    }
    if notes.is_empty() {
        notes.push(
            "one or more GGUF shards did not complete tensor directory scanning; package-wide tensor inventory unavailable"
                .to_owned(),
        );
    }

    let membership_complete =
        failed_shard.is_none() && header_mismatches.is_empty() && cap_exceeded_at.is_some();
    SplitGgufInspection {
        geom: Some(withhold_partial_gguf_tensors(GgufGeometryRead {
            facts: merged_facts,
            coverage: GgufScanCoverage::TruncatedTensorDirectory,
            tensors: None,
            dir_end_offset: None,
        })),
        members: verified.members,
        complete: membership_complete,
        completeness_note: Some(notes.join("; ")),
    }
}

/// Builds a [`LocalPackageFacts`] from an already-read GGUF geometry result and sibling metadata.
///
/// Accepts the parsed [`GgufGeometryRead`], `members`, `complete`, optional `completeness_note`,
/// and discovered `auxiliaries`. Derives `dtypes`, `quant_hint`, and `parameter_count` (emitting
/// `parameter_count` only when `complete` is `true` and the package-wide tensor inventory
/// completed across all shards). When `general.file_type` is absent/unmapped and the tensor
/// inventory contains unknown future dtypes (`has_unknown_dtype_extent`) or any non-float/quantized
/// dtype alongside dominant `F32` norm tensors, leaves `quant_hint = None` so downstream callers
/// infer the quant from the filename. Returns [`LocalPackageFacts`]. Performs no I/O and cannot fail.
fn build_gguf_package_facts(
    geom: GgufGeometryRead,
    members: Vec<LocalMemberFact>,
    complete: bool,
    completeness_note: Option<String>,
    auxiliaries: Vec<LocalAuxMemberFact>,
) -> LocalPackageFacts {
    let dtypes: BTreeMap<String, u64> = geom
        .tensors
        .as_ref()
        .map(|inv| {
            inv.by_dtype
                .iter()
                .map(|(k, stats)| (k.clone(), stats.tensor_count))
                .collect()
        })
        .unwrap_or_default();
    let all_headers_complete =
        complete && geom.coverage == GgufScanCoverage::Complete && geom.tensors.is_some();
    let parameter_count = if all_headers_complete {
        geom.tensors
            .as_ref()
            .and_then(|inv| (inv.total_tensors > 0).then_some(inv.total_elements))
    } else {
        None
    };
    let has_unknown_dtype_extent = geom
        .tensors
        .as_ref()
        .is_some_and(|inv| inv.has_unknown_dtype_extent);
    let has_non_float_or_quant = dtypes
        .keys()
        .any(|dt| !matches!(dt.as_str(), "F32" | "F16" | "BF16" | "F64"));
    let quant_hint = geom
        .facts
        .file_type
        .and_then(crate::models::gguf::gguf_file_type_info)
        .map(|(label, _)| label.to_owned())
        .or_else(|| {
            if has_unknown_dtype_extent {
                return None;
            }
            let dominant = dominant_precision_from_dtypes(&dtypes)?;
            if has_non_float_or_quant && dominant == "F32" {
                None
            } else {
                Some(dominant)
            }
        });

    LocalPackageFacts {
        format: ModelFormatKind::Gguf,
        members,
        complete,
        completeness_note,
        quant_hint,
        dtypes,
        parameter_count,
        gguf_geometry: Some(geom),
        auxiliaries,
    }
}

/// Inspects a single local model file (regular file, extensionless Ollama blob, or 1-hop HF symlink).
///
/// Accepts `path`. Opens via `crate::hashing::open_inspect_source`, detects GGUF by 8-byte magic
/// or Safetensors by `.safetensors` suffix, parses only header bytes without SHA-256 hashing,
/// verifies handle/path stability after reading, collects bounded sibling shard and companion
/// facts, and merges bounded headers across all verified shards `1..=N` on split GGUF checkpoints.
/// Returns [`LocalModelFacts`] or [`ModelReadError`].
fn read_local_file_metadata(path: &Path) -> Result<LocalModelFacts, ModelReadError> {
    let mut resolved = crate::hashing::open_inspect_source(path).map_err(map_local_io_error)?;
    let before_id = capture_file_identity(&resolved.file)?;

    let mut magic8 = [0u8; 8];
    let magic_read =
        read_up_to_exact_unbuffered(&mut resolved.file, &mut magic8).map_err(map_local_io_error)?;
    let logical_name = resolved
        .logical_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_owned();

    let format = if magic_read == 8 && detect_gguf_version_and_endianness(&magic8).is_some() {
        ModelFormatKind::Gguf
    } else if ends_with_ignore_ascii_case(&logical_name, ".safetensors") {
        ModelFormatKind::Safetensors
    } else {
        return Err(ModelReadError::fatal(
            "local_unsupported_format",
            "local file is neither a recognized GGUF nor a Safetensors model",
        ));
    };

    resolved
        .file
        .seek(SeekFrom::Start(0))
        .map_err(map_local_io_error)?;

    let parent_dir = resolved.logical_path.parent();
    let companions = parent_dir.map(load_optional_companions).unwrap_or_default();
    let primary_stat = identity_to_companion_stat(&before_id);

    let package = match format {
        ModelFormatKind::Gguf => {
            let mut budgeted =
                BudgetedShardReader::new(&mut resolved.file, GGUF_PACKAGE_METADATA_CAP_BYTES);
            let geom = read_gguf_geometry(
                &mut budgeted,
                GgufReadMode::FullFile {
                    file_len: resolved.file_len,
                },
            )?;
            let opened_bytes_read = budgeted.bytes_read();
            verify_pinned_unchanged(&resolved, &before_id)?;

            let shard_pat = parse_shard_pattern(&logical_name);
            let (final_geom, members, complete, completeness_note) = if let Some(ref pat) =
                shard_pat
                && (pat.count as usize) <= COMPANION_MAX_SHARDS
                && let Some(parent) = parent_dir
            {
                let expected: Vec<String> = (1..=pat.count)
                    .map(|idx| format_shard_filename(pat, idx))
                    .collect();
                let verified = verify_local_shards(
                    parent,
                    &expected,
                    Some((logical_name.as_str(), resolved.file_len, primary_stat)),
                );
                let inspection = inspect_verified_split_gguf_package(
                    parent,
                    pat,
                    verified,
                    Some(PreReadGgufShard {
                        filename: logical_name.as_str(),
                        geom,
                        bytes_read: opened_bytes_read,
                    }),
                    GGUF_PACKAGE_METADATA_CAP_BYTES,
                );
                (
                    inspection.geom,
                    inspection.members,
                    inspection.complete,
                    inspection.completeness_note,
                )
            } else if let Some(ref pat) = shard_pat
                && (pat.count as usize) > COMPANION_MAX_SHARDS
            {
                (
                    Some(withhold_partial_gguf_tensors(geom)),
                    vec![LocalMemberFact {
                        filename: logical_name.clone(),
                        bytes: resolved.file_len,
                    }],
                    false,
                    Some(format!(
                        "GGUF shard count ({}) exceeds {COMPANION_MAX_SHARDS}-shard limit",
                        pat.count
                    )),
                )
            } else if let Some(split_count) = geom.facts.split_count
                && split_count > 1
            {
                (
                    Some(withhold_partial_gguf_tensors(geom)),
                    vec![LocalMemberFact {
                        filename: logical_name.clone(),
                        bytes: resolved.file_len,
                    }],
                    false,
                    Some(format!(
                        "multi-shard GGUF (split.count={split_count}) could not locate sibling shards"
                    )),
                )
            } else {
                (
                    Some(geom),
                    vec![LocalMemberFact {
                        filename: logical_name.clone(),
                        bytes: resolved.file_len,
                    }],
                    true,
                    None,
                )
            };

            let auxiliaries = parent_dir
                .map(|parent| discover_sibling_auxiliaries(parent, Some(logical_name.as_str())))
                .unwrap_or_default();

            if let Some(geom) = final_geom {
                build_gguf_package_facts(geom, members, complete, completeness_note, auxiliaries)
            } else {
                LocalPackageFacts {
                    format: ModelFormatKind::Gguf,
                    members,
                    complete: false,
                    completeness_note,
                    quant_hint: None,
                    dtypes: BTreeMap::new(),
                    parameter_count: None,
                    gguf_geometry: None,
                    auxiliaries,
                }
            }
        }
        ModelFormatKind::Safetensors => {
            let detailed = crate::models::safetensors::parse_safetensors_detailed(
                &mut resolved.file,
                resolved.file_len,
            )
            .map_err(ModelReadError::from)?;
            verify_pinned_unchanged(&resolved, &before_id)?;

            let shard_pat = parse_shard_pattern(&logical_name);
            let mut members = vec![LocalMemberFact {
                filename: logical_name.clone(),
                bytes: resolved.file_len,
            }];
            let mut complete = true;
            let mut completeness_note = None;
            let mut resolved_via_index = false;

            if let Some(parent) = parent_dir {
                for index_name in
                    candidate_safetensors_index_names(&logical_name, shard_pat.as_ref())
                {
                    match load_local_safetensors_index(parent, &index_name) {
                        Ok(Some(idx)) => {
                            if idx.shards.iter().any(|s| s == &logical_name) {
                                let verified = verify_local_shards(
                                    parent,
                                    &idx.shards,
                                    Some((logical_name.as_str(), resolved.file_len, primary_stat)),
                                );
                                completeness_note = shard_completeness_note(
                                    &verified,
                                    idx.shards.len(),
                                    "safetensors",
                                    Some(&index_name),
                                );
                                complete = verified.complete;
                                members = verified.members;
                                resolved_via_index = true;
                                break;
                            }
                        }
                        Ok(None) => {}
                        Err(reason) => {
                            complete = false;
                            completeness_note = Some(reason);
                            resolved_via_index = true;
                            break;
                        }
                    }
                }

                if !resolved_via_index
                    && let Some(ref pat) = shard_pat
                    && (pat.count as usize) <= COMPANION_MAX_SHARDS
                {
                    let expected: Vec<String> = (1..=pat.count)
                        .map(|idx| format_shard_filename(pat, idx))
                        .collect();
                    let verified = verify_local_shards(
                        parent,
                        &expected,
                        Some((logical_name.as_str(), resolved.file_len, primary_stat)),
                    );
                    completeness_note =
                        shard_completeness_note(&verified, pat.count as usize, "safetensors", None);
                    complete = verified.complete;
                    members = verified.members;
                }
            }

            let dtypes = detailed.result.model.dtypes;
            let config_quant_hint = companions
                .config_json
                .as_deref()
                .and_then(infer_quant_hint_from_config_json);
            let quant_hint = config_quant_hint
                .or(detailed.result.model.quantization)
                .or_else(|| dominant_precision_from_dtypes(&dtypes));
            let parameter_count = if members.len() == 1 && complete {
                detailed.result.model.parameter_count
            } else {
                None
            };
            let auxiliaries = parent_dir
                .map(|parent| discover_sibling_auxiliaries(parent, Some(logical_name.as_str())))
                .unwrap_or_default();

            LocalPackageFacts {
                format: ModelFormatKind::Safetensors,
                members,
                complete,
                completeness_note,
                quant_hint,
                dtypes,
                parameter_count,
                gguf_geometry: None,
                auxiliaries,
            }
        }
        ModelFormatKind::Onnx => unreachable!("ONNX is not dispatched by local calculator seam"),
    };

    Ok(LocalModelFacts {
        logical_path: resolved.logical_path,
        is_directory: false,
        config_json: companions.config_json,
        tokenizer_config_json: companions.tokenizer_config_json,
        readme_frontmatter: companions.readme_frontmatter,
        packages: vec![package],
    })
}

/// Immediate directory entry listing partitioned into Safetensors indexes, Safetensors shards, and GGUF files.
#[derive(Default)]
struct DirEntryPartition {
    index_files: Vec<String>,
    safetensors_files: Vec<String>,
    gguf_files: Vec<String>,
}

/// Enumerates up to [`LOCAL_DIR_MAX_ENTRIES`] immediate entries in `dir` without recursion.
///
/// Accepts a symlink-free verified directory path `dir`. Partitions recognized model filenames
/// (`*.safetensors.index.json`, `*.safetensors`, `*.gguf`) deterministically sorted by basename.
/// Returns [`DirEntryPartition`] or [`ModelReadError`] if `read_dir` fails.
fn scan_dir_entries_bounded(dir: &Path) -> Result<DirEntryPartition, ModelReadError> {
    let read_dir = std::fs::read_dir(dir).map_err(map_local_io_error)?;
    let mut part = DirEntryPartition::default();
    for entry_res in read_dir.take(LOCAL_DIR_MAX_ENTRIES) {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !is_safe_single_filename(&name) {
            continue;
        }
        if ends_with_ignore_ascii_case(&name, ".safetensors.index.json") {
            part.index_files.push(name);
        } else if ends_with_ignore_ascii_case(&name, ".safetensors") {
            part.safetensors_files.push(name);
        } else if ends_with_ignore_ascii_case(&name, ".gguf") {
            part.gguf_files.push(name);
        }
    }
    part.index_files.sort();
    part.safetensors_files.sort();
    part.gguf_files.sort();
    Ok(part)
}

/// Header summary extracted from one inspected Safetensors file inside a local directory.
struct SafetensorsHeaderSummary {
    dtypes: BTreeMap<String, u64>,
    quant_hint: Option<String>,
    parameter_count: Option<u64>,
    file_len: u64,
}

/// Opens a Safetensors file inside `dir` via `open_inspect_source`, parses its header, and verifies stability.
///
/// Accepts `dir` and single `filename`. Returns [`SafetensorsHeaderSummary`] or
/// [`ModelReadError`] on disallowed symlink, I/O error, header error, or concurrent mutation.
fn inspect_safetensors_header_in_dir(
    dir: &Path,
    filename: &str,
    config_quant_hint: Option<&str>,
) -> Result<SafetensorsHeaderSummary, ModelReadError> {
    let target = dir.join(filename);
    let mut resolved = crate::hashing::open_inspect_source(&target).map_err(map_local_io_error)?;
    let before_id = capture_file_identity(&resolved.file)?;
    let detailed = crate::models::safetensors::parse_safetensors_detailed(
        &mut resolved.file,
        resolved.file_len,
    )
    .map_err(ModelReadError::from)?;
    verify_pinned_unchanged(&resolved, &before_id)?;
    let dtypes = detailed.result.model.dtypes;
    let quant_hint = config_quant_hint
        .map(str::to_owned)
        .or(detailed.result.model.quantization)
        .or_else(|| dominant_precision_from_dtypes(&dtypes));
    Ok(SafetensorsHeaderSummary {
        dtypes,
        quant_hint,
        parameter_count: detailed.result.model.parameter_count,
        file_len: resolved.file_len,
    })
}

/// Opens a GGUF file inside `dir` via `open_inspect_source`, parses geometry, and verifies stability.
///
/// Accepts `dir` and single `filename`. Returns `(GgufGeometryRead, file_len)` or
/// [`ModelReadError`] on disallowed symlink, I/O error, header error, or concurrent mutation.
fn inspect_gguf_header_in_dir(
    dir: &Path,
    filename: &str,
) -> Result<(GgufGeometryRead, u64), ModelReadError> {
    let target = dir.join(filename);
    let mut resolved = crate::hashing::open_inspect_source(&target).map_err(map_local_io_error)?;
    let before_id = capture_file_identity(&resolved.file)?;
    let geom = read_gguf_geometry(
        &mut resolved.file,
        GgufReadMode::FullFile {
            file_len: resolved.file_len,
        },
    )?;
    verify_pinned_unchanged(&resolved, &before_id)?;
    Ok((geom, resolved.file_len))
}

/// Inspects a local model directory without recursion, hashing, or untrusted symlink traversal.
///
/// Accepts directory `path`. Validates every path component against symlinks, reads bounded
/// `config.json`, `tokenizer_config.json`, `README.md` frontmatter, and up to `512` immediate
/// directory entries, groups indexed and canonical sharded Safetensors/GGUF packages with
/// inode-deduplicated `stat()` verification, inspects representative Safetensors headers, and
/// merges bounded headers across all verified shards `1..=N` of each complete split GGUF package.
/// Returns [`LocalModelFacts`] or [`ModelReadError`].
fn read_local_directory_metadata(path: &Path) -> Result<LocalModelFacts, ModelReadError> {
    let verified_dir = resolve_no_symlink_dir(path)?;
    let companions = load_optional_companions(&verified_dir);
    let config_quant_hint = companions
        .config_json
        .as_deref()
        .and_then(infer_quant_hint_from_config_json);
    let entries = scan_dir_entries_bounded(&verified_dir)?;

    let mut packages = Vec::new();
    let mut claimed_safetensors: BTreeSet<String> = BTreeSet::new();
    let mut dir_aux: Vec<LocalAuxMemberFact> = Vec::new();
    let mut dir_aux_inodes: BTreeSet<(u64, u64)> = BTreeSet::new();

    // Pre-collect auxiliary GGUF files (`mmproj`, `dflash`, `draft`) before building packages so
    // both Safetensors and GGUF packages carry a consistent, sorted auxiliary list.
    let mut gguf_groups: BTreeMap<(String, u32), ShardPattern> = BTreeMap::new();
    let mut gguf_singles: Vec<String> = Vec::new();
    for name in &entries.gguf_files {
        if let Some(kind) = classify_auxiliary_filename(name) {
            if let Ok(Some(stat)) = crate::hashing::stat_companion_pinned(&verified_dir, name)
                && dir_aux_inodes.insert((stat.dev, stat.ino))
            {
                dir_aux.push(LocalAuxMemberFact {
                    filename: name.clone(),
                    kind: kind.to_owned(),
                    bytes: stat.len,
                });
            }
            continue;
        }
        if let Some(pat) = parse_shard_pattern(name)
            && (pat.count as usize) <= COMPANION_MAX_SHARDS
        {
            gguf_groups
                .entry((pat.prefix.clone(), pat.count))
                .or_insert(pat);
        } else {
            gguf_singles.push(name.clone());
        }
    }

    // 1. Indexed Safetensors packages (`*.safetensors.index.json`).
    let mut indexed_st_packages = Vec::new();
    for index_name in &entries.index_files {
        match load_local_safetensors_index(&verified_dir, index_name) {
            Ok(Some(idx)) => {
                for shard in &idx.shards {
                    claimed_safetensors.insert(shard.clone());
                }
                let verified = verify_local_shards(&verified_dir, &idx.shards, None);
                let (dtypes, quant_hint, first_params) =
                    if let Some(first) = verified.members.first() {
                        let summary = inspect_safetensors_header_in_dir(
                            &verified_dir,
                            &first.filename,
                            config_quant_hint.as_deref(),
                        )?;
                        (summary.dtypes, summary.quant_hint, summary.parameter_count)
                    } else {
                        (BTreeMap::new(), config_quant_hint.clone(), None)
                    };
                let completeness_note = shard_completeness_note(
                    &verified,
                    idx.shards.len(),
                    "safetensors",
                    Some(index_name),
                );
                let parameter_count = if idx.shards.len() == 1 && verified.complete {
                    first_params
                } else {
                    None
                };
                indexed_st_packages.push(LocalPackageFacts {
                    format: ModelFormatKind::Safetensors,
                    members: verified.members,
                    complete: verified.complete,
                    completeness_note,
                    quant_hint,
                    dtypes,
                    parameter_count,
                    gguf_geometry: None,
                    auxiliaries: Vec::new(),
                });
            }
            Ok(None) => {}
            Err(reason) => {
                indexed_st_packages.push(LocalPackageFacts {
                    format: ModelFormatKind::Safetensors,
                    members: Vec::new(),
                    complete: false,
                    completeness_note: Some(reason),
                    quant_hint: config_quant_hint.clone(),
                    dtypes: BTreeMap::new(),
                    parameter_count: None,
                    gguf_geometry: None,
                    auxiliaries: Vec::new(),
                });
            }
        }
    }

    // 2. Remaining unclaimed Safetensors files (separate sidecar `*_head.safetensors` auxiliaries,
    // then group canonical shards + singletons).
    let mut st_groups: BTreeMap<(String, u32), ShardPattern> = BTreeMap::new();
    let mut st_singles: Vec<String> = Vec::new();
    for name in &entries.safetensors_files {
        if claimed_safetensors.contains(name) {
            continue;
        }
        if let Some(kind) = classify_auxiliary_filename(name) {
            if let Ok(Some(stat)) = crate::hashing::stat_companion_pinned(&verified_dir, name)
                && dir_aux_inodes.insert((stat.dev, stat.ino))
            {
                dir_aux.push(LocalAuxMemberFact {
                    filename: name.clone(),
                    kind: kind.to_owned(),
                    bytes: stat.len,
                });
            }
            continue;
        }
        if let Some(pat) = parse_shard_pattern(name)
            && (pat.count as usize) <= COMPANION_MAX_SHARDS
        {
            st_groups
                .entry((pat.prefix.clone(), pat.count))
                .or_insert(pat);
        } else {
            st_singles.push(name.clone());
        }
    }

    dir_aux.sort_by(|a, b| a.filename.cmp(&b.filename));

    for mut pkg in indexed_st_packages {
        pkg.auxiliaries = dir_aux.clone();
        packages.push(pkg);
    }

    for (_, pat) in st_groups {
        let expected: Vec<String> = (1..=pat.count)
            .map(|idx| format_shard_filename(&pat, idx))
            .collect();
        let verified = verify_local_shards(&verified_dir, &expected, None);
        let (dtypes, quant_hint) = if let Some(first) = verified.members.first() {
            let summary = inspect_safetensors_header_in_dir(
                &verified_dir,
                &first.filename,
                config_quant_hint.as_deref(),
            )?;
            (summary.dtypes, summary.quant_hint)
        } else {
            (BTreeMap::new(), config_quant_hint.clone())
        };
        let completeness_note =
            shard_completeness_note(&verified, pat.count as usize, "safetensors", None);
        packages.push(LocalPackageFacts {
            format: ModelFormatKind::Safetensors,
            members: verified.members,
            complete: verified.complete,
            completeness_note,
            quant_hint,
            dtypes,
            parameter_count: None,
            gguf_geometry: None,
            auxiliaries: dir_aux.clone(),
        });
    }

    for name in st_singles {
        let summary =
            inspect_safetensors_header_in_dir(&verified_dir, &name, config_quant_hint.as_deref())?;
        packages.push(LocalPackageFacts {
            format: ModelFormatKind::Safetensors,
            members: vec![LocalMemberFact {
                filename: name,
                bytes: summary.file_len,
            }],
            complete: true,
            completeness_note: None,
            quant_hint: summary.quant_hint,
            dtypes: summary.dtypes,
            parameter_count: summary.parameter_count,
            gguf_geometry: None,
            auxiliaries: dir_aux.clone(),
        });
    }

    // 3. Primary GGUF packages (single and split checkpoints).
    for (_, pat) in gguf_groups {
        let expected: Vec<String> = (1..=pat.count)
            .map(|idx| format_shard_filename(&pat, idx))
            .collect();
        let verified = verify_local_shards(&verified_dir, &expected, None);
        if verified.members.is_empty() {
            continue;
        }
        let inspection = inspect_verified_split_gguf_package(
            &verified_dir,
            &pat,
            verified,
            None,
            GGUF_PACKAGE_METADATA_CAP_BYTES,
        );
        if let Some(geom) = inspection.geom {
            packages.push(build_gguf_package_facts(
                geom,
                inspection.members,
                inspection.complete,
                inspection.completeness_note,
                dir_aux.clone(),
            ));
        } else {
            packages.push(LocalPackageFacts {
                format: ModelFormatKind::Gguf,
                members: inspection.members,
                complete: false,
                completeness_note: inspection.completeness_note,
                quant_hint: None,
                dtypes: BTreeMap::new(),
                parameter_count: None,
                gguf_geometry: None,
                auxiliaries: dir_aux.clone(),
            });
        }
    }

    for name in gguf_singles {
        let (geom, file_len) = inspect_gguf_header_in_dir(&verified_dir, &name)?;
        let (geom, complete, note) = if let Some(split_count) = geom.facts.split_count
            && split_count > 1
        {
            (
                withhold_partial_gguf_tensors(geom),
                false,
                Some(format!(
                    "multi-shard GGUF (split.count={split_count}) could not locate sibling shards"
                )),
            )
        } else {
            (geom, true, None)
        };
        packages.push(build_gguf_package_facts(
            geom,
            vec![LocalMemberFact {
                filename: name,
                bytes: file_len,
            }],
            complete,
            note,
            dir_aux.clone(),
        ));
    }

    Ok(LocalModelFacts {
        logical_path: verified_dir,
        is_directory: true,
        config_json: companions.config_json,
        tokenizer_config_json: companions.tokenizer_config_json,
        readme_frontmatter: companions.readme_frontmatter,
        packages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::fs;
    use std::io::Cursor;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Creates a unique canonical temporary test directory for isolated local filesystem tests.
    ///
    /// Accepts a descriptive test `label`. Returns the created [`PathBuf`]. Panics only if the OS
    /// temp directory cannot be created.
    fn make_temp_dir(label: &str) -> PathBuf {
        let base = fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!(
            "glassbox_geometry_test_{}_{}_{}",
            label,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    /// Observation counters recorded by [`RangeTrackedReader`] to prove zero weight-payload reads.
    #[derive(Debug, Default)]
    struct RangeTrackStats {
        max_read_end: u64,
        bytes_read: u64,
        seek_calls: usize,
    }

    /// `Read + Seek` wrapper asserting exact read extent for zero-weight-payload verification.
    struct RangeTrackedReader {
        inner: Cursor<Vec<u8>>,
        stats: Rc<RefCell<RangeTrackStats>>,
    }

    impl RangeTrackedReader {
        /// Creates a range-tracked reader over owned `bytes`.
        ///
        /// Accepts `bytes`. Returns `(RangeTrackedReader, Rc<RefCell<RangeTrackStats>>)`.
        /// Performs no I/O and cannot fail.
        fn new(bytes: Vec<u8>) -> (Self, Rc<RefCell<RangeTrackStats>>) {
            let stats = Rc::new(RefCell::new(RangeTrackStats::default()));
            (
                Self {
                    inner: Cursor::new(bytes),
                    stats: Rc::clone(&stats),
                },
                stats,
            )
        }
    }

    impl Read for RangeTrackedReader {
        /// Reads from the inner buffer while updating `max_read_end` and cumulative `bytes_read`.
        ///
        /// Accepts `&mut self` and `buf`. Returns byte count or `io::Error`.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            let mut stats = self.stats.borrow_mut();
            if n > 0 {
                let end = start + n as u64;
                stats.max_read_end = stats.max_read_end.max(end);
                stats.bytes_read += n as u64;
            }
            Ok(n)
        }
    }

    impl Seek for RangeTrackedReader {
        /// Seeks the inner buffer while counting explicit seek calls.
        ///
        /// Accepts `&mut self` and `pos`. Returns the new offset or `io::Error`.
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.stats.borrow_mut().seek_calls += 1;
            self.inner.seek(pos)
        }
    }

    /// Minimal little-endian GGUF v3 binary builder for deterministic geometry unit tests.
    struct GgufBuilder {
        kvs: Vec<Vec<u8>>,
        tensors: Vec<(String, Vec<u64>, u32, u64)>,
        alignment: u64,
    }

    impl GgufBuilder {
        /// Creates an empty GGUF v3 builder with default 32-byte alignment.
        ///
        /// Accepts no parameters. Returns [`GgufBuilder`]. Cannot fail.
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
                alignment: 32,
            }
        }

        /// Appends a UTF-8 string KV entry.
        ///
        /// Accepts `&mut self`, `key`, and `val`. Returns `&mut Self`. Performs no I/O.
        fn kv_str(&mut self, key: &str, val: &str) -> &mut Self {
            let mut b = Vec::new();
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&8u32.to_le_bytes()); // STRING
            b.extend_from_slice(&(val.len() as u64).to_le_bytes());
            b.extend_from_slice(val.as_bytes());
            self.kvs.push(b);
            self
        }

        /// Appends a `UINT32` KV entry.
        ///
        /// Accepts `&mut self`, `key`, and `val`. Returns `&mut Self`. Performs no I/O.
        fn kv_u32(&mut self, key: &str, val: u32) -> &mut Self {
            let mut b = Vec::new();
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            b.extend_from_slice(&val.to_le_bytes());
            self.kvs.push(b);
            self
        }

        /// Appends a `FLOAT32` KV entry.
        ///
        /// Accepts `&mut self`, `key`, and `val`. Returns `&mut Self`. Performs no I/O.
        fn kv_f32(&mut self, key: &str, val: f32) -> &mut Self {
            let mut b = Vec::new();
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
            b.extend_from_slice(&val.to_le_bytes());
            self.kvs.push(b);
            self
        }

        /// Appends a `UINT32` array KV entry.
        ///
        /// Accepts `&mut self`, `key`, and `vals`. Returns `&mut Self`. Performs no I/O.
        fn kv_u32_array(&mut self, key: &str, vals: &[u32]) -> &mut Self {
            let mut b = Vec::new();
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            b.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            self.kvs.push(b);
            self
        }

        /// Appends a `BOOL` array KV entry.
        ///
        /// Accepts `&mut self`, `key`, and `vals`. Returns `&mut Self`. Performs no I/O.
        fn kv_bool_array(&mut self, key: &str, vals: &[bool]) -> &mut Self {
            let mut b = Vec::new();
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            b.extend_from_slice(&7u32.to_le_bytes()); // BOOL
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.push(u8::from(v));
            }
            self.kvs.push(b);
            self
        }

        /// Appends a `STRING` array KV entry (for example `tokenizer.ggml.tokens`).
        ///
        /// Accepts `&mut self`, `key`, and `vals`. Returns `&mut Self`. Performs no I/O.
        fn kv_str_array(&mut self, key: &str, vals: &[&str]) -> &mut Self {
            let mut b = Vec::new();
            b.extend_from_slice(&(key.len() as u64).to_le_bytes());
            b.extend_from_slice(key.as_bytes());
            b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
            b.extend_from_slice(&8u32.to_le_bytes()); // STRING
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for s in vals {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
            self.kvs.push(b);
            self
        }

        /// Appends a tensor header with explicit byte offset relative to `tensor_data_start`.
        ///
        /// Accepts `&mut self`, `name`, `dims`, `ggml_type`, and `offset`. Returns `&mut Self`.
        fn tensor(&mut self, name: &str, dims: Vec<u64>, ggml_type: u32, offset: u64) -> &mut Self {
            self.tensors
                .push((name.to_owned(), dims, ggml_type, offset));
            self
        }

        /// Serializes the GGUF header plus aligned zero-filled weight payload of `payload_bytes`.
        ///
        /// Accepts `&self` and `payload_bytes`. Returns `(bytes, dir_end_offset, tensor_data_start)`.
        fn build_with_payload(&self, payload_bytes: usize) -> (Vec<u8>, u64, u64) {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for kv in &self.kvs {
                out.extend_from_slice(kv);
            }
            for (name, dims, ggml_type, offset) in &self.tensors {
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ggml_type.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }
            let dir_end = out.len() as u64;
            let rem = dir_end % self.alignment;
            let tensor_data_start = if rem == 0 {
                dir_end
            } else {
                dir_end + (self.alignment - rem)
            };
            out.resize(tensor_data_start as usize + payload_bytes, 0xA5);
            (out, dir_end, tensor_data_start)
        }
    }

    /// Builds a minimal valid Safetensors binary containing one F16 tensor of `elem_count` elements.
    ///
    /// Accepts `tensor_name` and `elem_count`. Returns raw Safetensors bytes. Performs no I/O.
    fn build_minimal_safetensors(tensor_name: &str, elem_count: usize) -> Vec<u8> {
        let byte_len = elem_count * 2;
        let header = format!(
            "{{\"{tensor_name}\":{{\"dtype\":\"F16\",\"shape\":[{elem_count}],\"data_offsets\":[0,{byte_len}]}}}}"
        );
        let header_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + byte_len);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.resize(out.len() + byte_len, 0u8);
        out
    }

    #[test]
    fn full_file_reads_zero_weight_payload_bytes_and_computes_exact_unpadded_totals() {
        let mut b = GgufBuilder::new();
        b.kv_str("general.architecture", "qwen3moe")
            .kv_str("general.name", "Test-Qwen3-MoE")
            .kv_u32("general.file_type", 15) // Q4_K_M
            .kv_u32("qwen3moe.block_count", 48)
            .kv_u32("qwen3moe.embedding_length", 2048)
            .kv_u32("qwen3moe.context_length", 40960)
            .kv_u32("qwen3moe.feed_forward_length", 6144)
            .kv_u32("qwen3moe.expert_count", 128)
            .kv_u32("qwen3moe.expert_used_count", 8)
            .kv_u32("qwen3moe.expert_feed_forward_length", 768)
            .kv_u32("qwen3moe.attention.head_count", 32)
            .kv_u32("qwen3moe.attention.head_count_kv", 4)
            .kv_u32("qwen3moe.attention.key_length", 128)
            .kv_u32("qwen3moe.attention.value_length", 128)
            .kv_str("qwen3moe.rope.scaling.type", "yarn")
            .kv_f32("qwen3moe.rope.scaling.factor", 4.0)
            .kv_u32("qwen3moe.rope.scaling.original_context_length", 32768)
            .kv_str(
                "tokenizer.chat_template",
                "{% if enable_thinking %}<think>{% endif %}",
            )
            .kv_str_array("tokenizer.ggml.tokens", &["<a>", "<b>", "<c>", "<d>"]);

        // Tensor 0: non-block F16 [64] -> 128 bytes (aligned to 128)
        b.tensor("token_embd.weight", vec![64], 1, 0);
        // Tensor 1: block Q4_K (type 12: blck=256, type_size=144) [256, 2] -> 288 bytes (aligned to 288)
        b.tensor("blk.0.attn_q.weight", vec![256, 2], 12, 128);
        // Tensor 2: block Q8_0 (type 8: blck=32, type_size=34) [32, 1] -> 34 bytes (unpadded!)
        // offset = 128 + 288 = 416 (multiple of 32)
        b.tensor("blk.0.ffn_gate.weight", vec![32, 1], 8, 416);

        // Total payload needed >= 416 + 34 = 450 bytes; add generous weight payload of 65,536 bytes.
        let (bytes, dir_end, tensor_data_start) = b.build_with_payload(65_536);
        let file_len = bytes.len() as u64;
        let (reader, stats) = RangeTrackedReader::new(bytes);

        let result =
            read_gguf_geometry(reader, GgufReadMode::FullFile { file_len }).expect("valid GGUF");

        assert_eq!(result.coverage, GgufScanCoverage::Complete);
        assert_eq!(result.dir_end_offset, Some(dir_end));

        // Prove strictly ZERO weight payload bytes were touched!
        let observed = stats.borrow();
        assert_eq!(observed.max_read_end, dir_end);
        assert!(observed.max_read_end <= tensor_data_start);
        assert_eq!(observed.seek_calls, 0);

        // Verify extracted KV facts
        assert_eq!(result.facts.version, 3);
        assert_eq!(result.facts.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(result.facts.name.as_deref(), Some("Test-Qwen3-MoE"));
        assert_eq!(result.facts.file_type, Some(15));
        assert_eq!(result.facts.alignment, 32);
        assert_eq!(result.facts.block_count, Some(48));
        assert_eq!(result.facts.embedding_length, Some(2048));
        assert_eq!(result.facts.context_length, Some(40960));
        assert_eq!(result.facts.expert_count, Some(128));
        assert_eq!(result.facts.expert_used_count, Some(8));
        assert_eq!(result.facts.expert_feed_forward_length, Some(768));
        assert_eq!(result.facts.attention_head_count, Some(32));
        assert_eq!(result.facts.attention_head_count_kv, Some(4));
        assert_eq!(result.facts.attention_key_length, Some(128));
        assert_eq!(result.facts.attention_value_length, Some(128));
        assert_eq!(result.facts.rope_scaling_type.as_deref(), Some("yarn"));
        assert_eq!(result.facts.rope_scaling_factor, Some(4.0));
        assert_eq!(result.facts.rope_original_context_length, Some(32768));
        assert_eq!(result.facts.vocab_size, Some(4));
        assert!(result.facts.chat_template_has_thinking);

        // Verify exact unpadded tensor byte accounting
        let inv = result.tensors.expect("complete tensor inventory");
        assert_eq!(inv.total_tensors, 3);
        assert_eq!(inv.total_elements, 64 + 512 + 32);
        assert_eq!(inv.total_unpadded_bytes, Some(128 + 288 + 34));
        assert_eq!(inv.block_unpadded_bytes, Some(288 + 34));
        assert_eq!(inv.non_block_unpadded_bytes, Some(128));
        assert_eq!(inv.largest_tensor_bytes, Some(288));
        assert!(!inv.has_unknown_dtype_extent);
        assert_eq!(inv.by_dtype["F16"].unpadded_bytes, Some(128));
        assert_eq!(inv.by_dtype["Q4_K"].unpadded_bytes, Some(288));
        assert_eq!(inv.by_dtype["Q8_0"].unpadded_bytes, Some(34));
    }

    #[test]
    fn key_order_independence_resolves_arch_fields_before_general_architecture() {
        let mut b = GgufBuilder::new();
        // Place `<arch>.*` keys BEFORE `general.architecture`!
        b.kv_u32("gemma3.block_count", 34)
            .kv_u32("gemma3.embedding_length", 2560)
            .kv_u32("gemma3.context_length", 131072)
            .kv_u32("gemma3.attention.sliding_window", 1024)
            .kv_bool_array(
                "gemma3.attention.sliding_window_pattern",
                &[true, true, false],
            )
            .kv_u32_array("gemma3.attention.head_count_kv", &[4, 4, 4])
            .kv_u32("gemma3.full_attention_interval", 6)
            .kv_u32("gemma3.ssm.inner_size", 4096)
            .kv_u32("gemma3.ssm.state_size", 128)
            .kv_u32("gemma3.ssm.conv_kernel", 4)
            .kv_u32("gemma3.ssm.group_count", 8)
            .kv_u32("gemma3.ssm.time_step_rank", 16)
            .kv_bool_array("gemma3.ssm.layer_pattern", &[true, false, true])
            .kv_str("general.architecture", "gemma3");

        let (bytes, _, _) = b.build_with_payload(0);
        let file_len = bytes.len() as u64;
        let res = read_gguf_geometry(Cursor::new(bytes), GgufReadMode::FullFile { file_len })
            .expect("key-order independent parse");

        assert_eq!(res.coverage, GgufScanCoverage::Complete);
        assert_eq!(res.facts.architecture.as_deref(), Some("gemma3"));
        assert_eq!(res.facts.block_count, Some(34));
        assert_eq!(res.facts.embedding_length, Some(2560));
        assert_eq!(res.facts.context_length, Some(131072));
        assert_eq!(res.facts.attention_sliding_window, Some(1024));
        assert_eq!(
            res.facts.attention_sliding_window_pattern.as_deref(),
            Some(&[1u64, 1, 0][..])
        );
        assert_eq!(
            res.facts.attention_head_count_kv_per_layer.as_deref(),
            Some(&[4u64, 4, 4][..])
        );
        assert_eq!(res.facts.full_attention_interval, Some(6));
        assert_eq!(res.facts.ssm_inner_size, Some(4096));
        assert_eq!(res.facts.ssm_state_size, Some(128));
        assert_eq!(res.facts.ssm_conv_kernel, Some(4));
        assert_eq!(res.facts.ssm_group_count, Some(8));
        assert_eq!(res.facts.ssm_time_step_rank, Some(16));
        assert_eq!(
            res.facts.ssm_layer_pattern.as_deref(),
            Some(&[1u64, 0, 1][..])
        );
    }

    #[test]
    fn prefix_mode_handles_complete_truncated_kv_truncated_tensors_and_hard_errors() {
        let mut b = GgufBuilder::new();
        let big_tokens: Vec<&str> = (0..128).map(|_| "tok_entry_padding").collect();
        b.kv_str("general.architecture", "llama")
            .kv_u32("llama.block_count", 32)
            .kv_u32("llama.attention.head_count_kv", 8)
            .kv_str_array("tokenizer.ggml.tokens", &big_tokens)
            .kv_u32("llama.context_length", 8192);
        b.tensor("token_embd.weight", vec![64], 1, 0);
        b.tensor("blk.0.attn_q.weight", vec![64], 1, 128);

        let (full_bytes, dir_end, tensor_data_start) = b.build_with_payload(8192);
        let object_len = full_bytes.len() as u64;

        // 1. Complete prefix extending past dir_end (simulating fixed 256 KiB Range on small header):
        // trailing bytes past dir_end are untouched/discarded.
        let prefix_complete_len = (tensor_data_start + 512).min(object_len);
        let (tracked, stats) =
            RangeTrackedReader::new(full_bytes[..prefix_complete_len as usize].to_vec());
        let complete = read_gguf_geometry(
            tracked,
            GgufReadMode::Prefix {
                prefix_len: prefix_complete_len,
                object_len,
            },
        )
        .expect("complete prefix");
        assert_eq!(complete.coverage, GgufScanCoverage::Complete);
        assert_eq!(complete.dir_end_offset, Some(dir_end));
        assert!(complete.tensors.is_some());
        assert_eq!(stats.borrow().max_read_end, dir_end);

        // 2. Truncated mid-vocab array: earlier arch facts AND vocab_size preserved, later KV omitted!
        // Find offset inside `tokenizer.ggml.tokens` string bodies (after array elem_type + len header).
        let tokens_key_pos = full_bytes
            .windows(b"tokenizer.ggml.tokens".len())
            .position(|w| w == b"tokenizer.ggml.tokens")
            .expect("tokens key present");
        // After key string: 4B ARRAY + 4B STRING + 8B len(128) = +16 bytes, then add 40 bytes into elements.
        let mid_vocab_prefix = (tokens_key_pos + b"tokenizer.ggml.tokens".len() + 16 + 40) as u64;
        let trunc_kv = read_gguf_geometry(
            Cursor::new(&full_bytes[..mid_vocab_prefix as usize]),
            GgufReadMode::Prefix {
                prefix_len: mid_vocab_prefix,
                object_len,
            },
        )
        .expect("clean TruncatedKv");
        assert_eq!(trunc_kv.coverage, GgufScanCoverage::TruncatedKv);
        assert!(trunc_kv.tensors.is_none());
        assert!(trunc_kv.dir_end_offset.is_none());
        assert_eq!(trunc_kv.facts.architecture.as_deref(), Some("llama"));
        assert_eq!(trunc_kv.facts.block_count, Some(32));
        assert_eq!(trunc_kv.facts.attention_head_count_kv, Some(8));
        assert_eq!(trunc_kv.facts.vocab_size, Some(128));
        assert_eq!(trunc_kv.facts.context_length, None);

        // 3. Truncated mid-tensor directory: all KVs committed, tensors=None, TruncatedTensorDirectory.
        let mid_tensor_prefix = dir_end - 12;
        let trunc_dir = read_gguf_geometry(
            Cursor::new(&full_bytes[..mid_tensor_prefix as usize]),
            GgufReadMode::Prefix {
                prefix_len: mid_tensor_prefix,
                object_len,
            },
        )
        .expect("clean TruncatedTensorDirectory");
        assert_eq!(
            trunc_dir.coverage,
            GgufScanCoverage::TruncatedTensorDirectory
        );
        assert!(trunc_dir.tensors.is_none());
        assert!(trunc_dir.dir_end_offset.is_none());
        assert_eq!(trunc_dir.facts.context_length, Some(8192));
        assert_eq!(trunc_dir.facts.vocab_size, Some(128));

        // 4. Hard errors in Prefix mode: corrupt magic and impossible length (> object_len)
        let mut bad_magic = full_bytes[..64].to_vec();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        let err = read_gguf_geometry(
            Cursor::new(bad_magic),
            GgufReadMode::Prefix {
                prefix_len: 64,
                object_len,
            },
        )
        .expect_err("corrupt magic must error");
        assert_eq!(err.code, "model_header_malformed");

        let err_bounds = read_gguf_geometry(
            Cursor::new(&full_bytes[..64]),
            GgufReadMode::Prefix {
                prefix_len: 128,
                object_len: 64,
            },
        )
        .expect_err("prefix_len > object_len must error");
        assert_eq!(err_bounds.code, "model_header_malformed");

        // Impossible string length exceeding object_len inside prefix must still error hard
        let mut impossible_kv = Vec::new();
        impossible_kv.extend_from_slice(b"GGUF");
        impossible_kv.extend_from_slice(&3u32.to_le_bytes());
        impossible_kv.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        impossible_kv.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        impossible_kv.extend_from_slice(&12u64.to_le_bytes());
        impossible_kv.extend_from_slice(b"general.name");
        impossible_kv.extend_from_slice(&8u32.to_le_bytes()); // STRING
        impossible_kv.extend_from_slice(&999_999u64.to_le_bytes()); // > object_len (1000)
        let prefix_len = impossible_kv.len() as u64;
        let err_imp = read_gguf_geometry(
            Cursor::new(impossible_kv),
            GgufReadMode::Prefix {
                prefix_len,
                object_len: 1000,
            },
        )
        .expect_err("string length > object_len must error even in Prefix mode");
        assert_eq!(err_imp.code, "model_header_malformed");
    }

    #[test]
    fn read_local_model_metadata_supports_gguf_ollama_blob_safetensors_dir_and_rejects_bad_symlinks()
     {
        let root = make_temp_dir("local_meta");

        // 1. Synthetic `.gguf` file with sibling `mmproj-f16.gguf` and `README.md` frontmatter
        let gguf_dir = root.join("gguf_model");
        fs::create_dir_all(&gguf_dir).unwrap();
        let mut gb = GgufBuilder::new();
        gb.kv_str("general.architecture", "llama")
            .kv_u32("general.file_type", 15)
            .kv_u32("llama.block_count", 24)
            .kv_u32("llama.embedding_length", 1024)
            .tensor("blk.0.attn_q.weight", vec![32, 1], 8, 0);
        let (gguf_bytes, _, _) = gb.build_with_payload(1024);
        let gguf_path = gguf_dir.join("demo-Q4_K_M.gguf");
        fs::write(&gguf_path, &gguf_bytes).unwrap();
        fs::write(gguf_dir.join("mmproj-f16.gguf"), &gguf_bytes).unwrap();
        fs::write(
            gguf_dir.join("README.md"),
            "---\nbase_model: Qwen/Qwen3-8B\nlicense: apache-2.0\n---\n# Body prose\n",
        )
        .unwrap();

        let gguf_facts = read_local_model_metadata(&gguf_path).expect("read .gguf file");
        assert!(!gguf_facts.is_directory);
        assert_eq!(gguf_facts.packages.len(), 1);
        let pkg = &gguf_facts.packages[0];
        assert_eq!(pkg.format, ModelFormatKind::Gguf);
        assert!(pkg.complete);
        assert_eq!(pkg.quant_hint.as_deref(), Some("Q4_K_M"));
        assert_eq!(pkg.members.len(), 1);
        assert_eq!(pkg.members[0].bytes, gguf_bytes.len() as u64);
        assert_eq!(pkg.auxiliaries.len(), 1);
        assert_eq!(pkg.auxiliaries[0].filename, "mmproj-f16.gguf");
        assert_eq!(pkg.auxiliaries[0].kind, "vision_projector");
        assert!(gguf_facts.readme_frontmatter.as_deref().is_some_and(|fm| {
            fm.contains("base_model: Qwen/Qwen3-8B") && !fm.contains("Body prose")
        }));

        // 2. Extensionless Ollama GGUF blob (`sha256-...`)
        let ollama_blob = root.join("sha256-abcdef0123456789");
        fs::write(&ollama_blob, &gguf_bytes).unwrap();
        let ollama_facts = read_local_model_metadata(&ollama_blob).expect("read ollama blob");
        assert!(!ollama_facts.is_directory);
        assert_eq!(ollama_facts.packages.len(), 1);
        assert_eq!(ollama_facts.packages[0].format, ModelFormatKind::Gguf);
        assert_eq!(
            ollama_facts.packages[0]
                .gguf_geometry
                .as_ref()
                .and_then(|g| g.facts.block_count),
            Some(24)
        );

        // 3. Safetensors directory with `config.json`, `tokenizer_config.json`, `model.safetensors.index.json`, and 2 shards
        let st_dir = root.join("st_model");
        fs::create_dir_all(&st_dir).unwrap();
        fs::write(
            st_dir.join("config.json"),
            br#"{"model_type":"llama","num_hidden_layers":32,"hidden_size":4096}"#,
        )
        .unwrap();
        fs::write(
            st_dir.join("tokenizer_config.json"),
            br#"{"model_max_length":32768}"#,
        )
        .unwrap();
        let s1 = build_minimal_safetensors("model.layers.0.weight", 32);
        let s2 = build_minimal_safetensors("model.layers.1.weight", 64);
        fs::write(st_dir.join("model-00001-of-00002.safetensors"), &s1).unwrap();
        fs::write(st_dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
        fs::write(
            st_dir.join("model.safetensors.index.json"),
            br#"{"metadata":{"total_size":192},"weight_map":{"model.layers.0.weight":"model-00001-of-00002.safetensors","model.layers.1.weight":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let dir_facts = read_local_model_metadata(&st_dir).expect("read safetensors dir");
        assert!(dir_facts.is_directory);
        assert!(dir_facts.config_json.is_some());
        assert!(dir_facts.tokenizer_config_json.is_some());
        assert_eq!(dir_facts.packages.len(), 1);
        let st_pkg = &dir_facts.packages[0];
        assert_eq!(st_pkg.format, ModelFormatKind::Safetensors);
        assert!(st_pkg.complete);
        assert_eq!(st_pkg.members.len(), 2);
        assert_eq!(st_pkg.members[0].bytes, s1.len() as u64);
        assert_eq!(st_pkg.members[1].bytes, s2.len() as u64);
        assert_eq!(st_pkg.quant_hint.as_deref(), Some("F16"));

        // 4. Reject external symlink and 2-hop symlink (Unix)
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // External symlink to file
            let ext_link = root.join("external.gguf");
            symlink(&gguf_path, &ext_link).unwrap();
            let err_ext =
                read_local_model_metadata(&ext_link).expect_err("external symlink rejected");
            assert_eq!(err_ext.code, "local_symlink_rejected");

            // Symlinked directory rejected
            let dir_link = root.join("linked_dir");
            symlink(&st_dir, &dir_link).unwrap();
            let err_dir =
                read_local_model_metadata(&dir_link).expect_err("directory symlink rejected");
            assert_eq!(err_dir.code, "local_symlink_rejected");

            // 1-hop valid HF snapshot symlink ADMITTED vs 2-hop HF blob symlink REJECTED
            let hf_repo = root.join("models--org--demo");
            let hf_snap = hf_repo.join("snapshots").join("rev1");
            let hf_blobs = hf_repo.join("blobs");
            fs::create_dir_all(&hf_snap).unwrap();
            fs::create_dir_all(&hf_blobs).unwrap();
            fs::write(hf_blobs.join("blob_real"), &gguf_bytes).unwrap();
            symlink("../../blobs/blob_real", hf_snap.join("ok.gguf")).unwrap();
            let hf_ok = read_local_model_metadata(&hf_snap.join("ok.gguf"))
                .expect("1-hop HF snapshot symlink admitted");
            assert_eq!(hf_ok.packages.len(), 1);
            assert_eq!(hf_ok.packages[0].format, ModelFormatKind::Gguf);

            // 2-hop symlink (snapshot -> blob_hop -> blob_real) MUST be rejected!
            symlink("blob_real", hf_blobs.join("blob_hop")).unwrap();
            symlink("../../blobs/blob_hop", hf_snap.join("twohop.gguf")).unwrap();
            let err_twohop = read_local_model_metadata(&hf_snap.join("twohop.gguf"))
                .expect_err("2-hop HF symlink rejected");
            assert_eq!(err_twohop.code, "local_symlink_rejected");
        }

        let _ = fs::remove_dir_all(&root);
    }

    /// Builds a minimal Safetensors file whose `F32` scale tensors outnumber packed `U8` weight tensors.
    ///
    /// Accepts no parameters. Returns raw Safetensors bytes with 3 `F32` scale tensors and 1 `U8`
    /// weight tensor so dominant-dtype fallback alone would mislabel the file `"F32"`. Performs no I/O.
    fn build_f32_scale_heavy_safetensors() -> Vec<u8> {
        let header = concat!(
            "{",
            "\"layer.0.weight_packed\":{\"dtype\":\"U8\",\"shape\":[64],\"data_offsets\":[0,64]},",
            "\"layer.0.weight_scale\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[64,80]},",
            "\"layer.0.input_scale\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[80,96]},",
            "\"layer.0.scale_2\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[96,112]}",
            "}"
        );
        let header_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + 112);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.resize(out.len() + 112, 0u8);
        out
    }

    #[test]
    fn auxiliary_classification_excludes_infix_mmproj_dflash_and_head_safetensors() {
        let root = make_temp_dir("aux_filter");
        let mut gb = GgufBuilder::new();
        gb.kv_str("general.architecture", "gemma4")
            .kv_u32("general.file_type", 15)
            .kv_u32("gemma4.block_count", 30)
            .tensor("blk.0.attn_q.weight", vec![32, 1], 8, 0);
        let (gguf_bytes, _, _) = gb.build_with_payload(512);
        let head_st = build_minimal_safetensors("clair_head.weight", 16);

        fs::write(root.join("gemma-4-26B-A4B-it-Q4_K_M.gguf"), &gguf_bytes).unwrap();
        fs::write(
            root.join("gemma-4-26B-A4B-it-mmproj-BF16.gguf"),
            &gguf_bytes,
        )
        .unwrap();
        fs::write(
            root.join("dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"),
            &gguf_bytes,
        )
        .unwrap();
        fs::write(root.join("clair_head.safetensors"), &head_st).unwrap();

        let dir_facts = read_local_model_metadata(&root).expect("inspect mixed GGUF/aux dir");
        assert_eq!(dir_facts.packages.len(), 1);
        let primary = &dir_facts.packages[0];
        assert_eq!(primary.format, ModelFormatKind::Gguf);
        assert_eq!(primary.members.len(), 1);
        assert_eq!(
            primary.members[0].filename,
            "gemma-4-26B-A4B-it-Q4_K_M.gguf"
        );
        assert_eq!(primary.auxiliaries.len(), 3);
        let aux_map: BTreeMap<&str, &str> = primary
            .auxiliaries
            .iter()
            .map(|a| (a.filename.as_str(), a.kind.as_str()))
            .collect();
        assert_eq!(
            aux_map.get("clair_head.safetensors"),
            Some(&"auxiliary_head")
        );
        assert_eq!(
            aux_map.get("dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf"),
            Some(&"draft_model")
        );
        assert_eq!(
            aux_map.get("gemma-4-26B-A4B-it-mmproj-BF16.gguf"),
            Some(&"vision_projector")
        );

        // Single-file inspection on the primary GGUF discovers all three sibling auxiliaries too.
        let file_facts = read_local_model_metadata(&root.join("gemma-4-26B-A4B-it-Q4_K_M.gguf"))
            .expect("inspect single primary GGUF");
        assert_eq!(file_facts.packages.len(), 1);
        assert_eq!(file_facts.packages[0].auxiliaries.len(), 3);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn safetensors_quant_hint_prefers_config_json_nvfp4_over_f32_scales() {
        let root = make_temp_dir("nvfp4_config");
        let st_bytes = build_f32_scale_heavy_safetensors();

        // 1. compressed-tensors with `format: "nvfp4-pack-quantized"`
        let ct_dir = root.join("compressed_nvfp4");
        fs::create_dir_all(&ct_dir).unwrap();
        fs::write(
            ct_dir.join("config.json"),
            br#"{"model_type":"qwen3_moe","quantization_config":{"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized","config_groups":{"group_0":{"weights":{"num_bits":4,"type":"float"}}}}}"#,
        )
        .unwrap();
        fs::write(ct_dir.join("model.safetensors"), &st_bytes).unwrap();
        let ct_facts = read_local_model_metadata(&ct_dir).expect("compressed-tensors dir");
        assert_eq!(ct_facts.packages.len(), 1);
        assert_eq!(ct_facts.packages[0].quant_hint.as_deref(), Some("NVFP4"));

        // 2. modelopt with `quant_algo: "NVFP4"` nested under `text_config`
        let mo_dir = root.join("modelopt_nvfp4");
        fs::create_dir_all(&mo_dir).unwrap();
        fs::write(
            mo_dir.join("config.json"),
            br#"{"model_type":"gemma4","text_config":{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}}"#,
        )
        .unwrap();
        fs::write(mo_dir.join("model-00001-of-00002.safetensors"), &st_bytes).unwrap();
        fs::write(mo_dir.join("model-00002-of-00002.safetensors"), &st_bytes).unwrap();
        fs::write(
            mo_dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let mo_facts = read_local_model_metadata(&mo_dir).expect("modelopt dir");
        assert_eq!(mo_facts.packages.len(), 1);
        assert_eq!(mo_facts.packages[0].quant_hint.as_deref(), Some("NVFP4"));

        // 3. Direct helper coverage for config_groups fallback and fp8/awq/gptq/mxfp4
        assert_eq!(
            infer_quant_hint_from_config_json(
                br#"{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g":{"weights":{"num_bits":4,"type":"float"}}}}}"#
            )
            .as_deref(),
            Some("NVFP4")
        );
        assert_eq!(
            infer_quant_hint_from_config_json(
                br#"{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g":{"weights":{"num_bits":8,"type":"float"}}}}}"#
            )
            .as_deref(),
            Some("FP8")
        );
        assert_eq!(
            infer_quant_hint_from_config_json(
                br#"{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g":{"weights":{"num_bits":4,"type":"int"}}}}}"#
            )
            .as_deref(),
            Some("INT4")
        );
        assert_eq!(
            infer_quant_hint_from_config_json(
                br#"{"quantization_config":{"quant_method":"fbgemm_fp8"}}"#
            )
            .as_deref(),
            Some("FP8")
        );
        assert_eq!(
            infer_quant_hint_from_config_json(br#"{"quantization_config":{"quant_method":"awq"}}"#)
                .as_deref(),
            Some("AWQ")
        );
        assert_eq!(
            infer_quant_hint_from_config_json(
                br#"{"quantization_config":{"quant_method":"gptq"}}"#
            )
            .as_deref(),
            Some("GPTQ")
        );
        assert_eq!(
            infer_quant_hint_from_config_json(
                br#"{"quantization_config":{"quant_method":"mxfp4"}}"#
            )
            .as_deref(),
            Some("MXFP4")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn custom_unknown_gguf_dtype_with_dominant_f32_norms_leaves_quant_hint_none() {
        let root = make_temp_dir("unknown_gguf_dtype");
        let mut gb = GgufBuilder::new();
        // Omit `general.file_type`; F32 norm tensors outnumber custom GGML_TYPE_142 tensors.
        gb.kv_str("general.architecture", "qwen3")
            .kv_u32("qwen3.block_count", 32)
            .tensor("blk.0.attn_norm.weight", vec![16], 0, 0) // F32 (64 B)
            .tensor("blk.0.ffn_norm.weight", vec![16], 0, 64) // F32 (64 B)
            .tensor("blk.0.attn_q.weight", vec![32, 32], 142, 128); // custom GGML_TYPE_142
        let (bytes, _, _) = gb.build_with_payload(4096);
        let path = root.join("Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf");
        fs::write(&path, &bytes).unwrap();

        let facts = read_local_model_metadata(&path).expect("read custom ggml_type GGUF");
        assert_eq!(facts.packages.len(), 1);
        let pkg = &facts.packages[0];
        assert_eq!(pkg.format, ModelFormatKind::Gguf);
        assert!(
            pkg.gguf_geometry
                .as_ref()
                .and_then(|g| g.tensors.as_ref())
                .is_some_and(|t| t.has_unknown_dtype_extent)
        );
        assert_eq!(pkg.quant_hint, None);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    /// Verifies that hard-linked duplicate shard files sharing one inode mark GGUF and Safetensors checkpoints incomplete with an explicit warning.
    ///
    /// Creates 2-shard GGUF, indexed Safetensors, and unindexed Safetensors checkpoints where shard 2
    /// is hard-linked to shard 1, then inspects both directories and individual shard files. Asserts
    /// `complete == false`, deduplicated `members.len() == 1`, preserved `gguf_geometry`, and a clear
    /// `completeness_note` explaining the duplicate file inode.
    fn hard_linked_duplicate_shard_inode_marks_checkpoint_incomplete_with_warning() {
        let root = make_temp_dir("dup_shard_inode");

        // 1. 2-shard GGUF checkpoint with shard 2 hard-linked to shard 1
        let gguf_dir = root.join("gguf_dup");
        fs::create_dir_all(&gguf_dir).unwrap();
        let mut gb = GgufBuilder::new();
        gb.kv_str("general.architecture", "llama")
            .kv_u32("general.file_type", 15)
            .kv_u32("split.no", 0)
            .kv_u32("split.count", 2)
            .kv_u32("llama.block_count", 16)
            .tensor("blk.0.attn_q.weight", vec![32, 1], 8, 0);
        let (gguf_bytes, _, _) = gb.build_with_payload(512);
        let gguf_s1 = gguf_dir.join("demo-00001-of-00002.gguf");
        let gguf_s2 = gguf_dir.join("demo-00002-of-00002.gguf");
        fs::write(&gguf_s1, &gguf_bytes).unwrap();
        fs::hard_link(&gguf_s1, &gguf_s2).unwrap();

        for target in [&gguf_dir, &gguf_s1, &gguf_s2] {
            let facts = read_local_model_metadata(target).expect("inspect aliased GGUF checkpoint");
            assert_eq!(facts.packages.len(), 1);
            let pkg = &facts.packages[0];
            assert_eq!(pkg.format, ModelFormatKind::Gguf);
            assert!(
                !pkg.complete,
                "hard-linked GGUF shard must not pass completeness"
            );
            assert_eq!(pkg.members.len(), 1);
            assert!(
                pkg.gguf_geometry.is_some(),
                "gguf_geometry must remain populated on incomplete GGUF package"
            );
            let note = pkg
                .completeness_note
                .as_deref()
                .expect("duplicate-inode GGUF warning note");
            assert!(
                note.contains("duplicate") && note.contains("inode"),
                "unexpected GGUF completeness_note: {note}"
            );
        }

        // 2. 2-shard indexed Safetensors checkpoint with shard 2 hard-linked to shard 1
        let st_idx_dir = root.join("st_idx_dup");
        fs::create_dir_all(&st_idx_dir).unwrap();
        let st_bytes = build_minimal_safetensors("model.layers.0.weight", 32);
        let st_s1 = st_idx_dir.join("model-00001-of-00002.safetensors");
        let st_s2 = st_idx_dir.join("model-00002-of-00002.safetensors");
        fs::write(&st_s1, &st_bytes).unwrap();
        fs::hard_link(&st_s1, &st_s2).unwrap();
        fs::write(
            st_idx_dir.join("model.safetensors.index.json"),
            br#"{"weight_map":{"model.layers.0.weight":"model-00001-of-00002.safetensors","model.layers.1.weight":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        for target in [&st_idx_dir, &st_s1, &st_s2] {
            let facts =
                read_local_model_metadata(target).expect("inspect aliased indexed Safetensors");
            assert_eq!(facts.packages.len(), 1);
            let pkg = &facts.packages[0];
            assert_eq!(pkg.format, ModelFormatKind::Safetensors);
            assert!(
                !pkg.complete,
                "hard-linked indexed Safetensors shard must not pass completeness"
            );
            assert_eq!(pkg.members.len(), 1);
            assert_eq!(pkg.parameter_count, None);
            let note = pkg
                .completeness_note
                .as_deref()
                .expect("duplicate-inode indexed Safetensors warning note");
            assert!(
                note.contains("duplicate")
                    && note.contains("inode")
                    && note.contains("model.safetensors.index.json"),
                "unexpected indexed Safetensors completeness_note: {note}"
            );
        }

        // 3. 2-shard unindexed canonical Safetensors checkpoint with shard 2 hard-linked to shard 1
        let st_canon_dir = root.join("st_canon_dup");
        fs::create_dir_all(&st_canon_dir).unwrap();
        let canon_s1 = st_canon_dir.join("weights-00001-of-00002.safetensors");
        let canon_s2 = st_canon_dir.join("weights-00002-of-00002.safetensors");
        fs::write(&canon_s1, &st_bytes).unwrap();
        fs::hard_link(&canon_s1, &canon_s2).unwrap();

        for target in [&st_canon_dir, &canon_s1, &canon_s2] {
            let facts =
                read_local_model_metadata(target).expect("inspect aliased canonical Safetensors");
            assert_eq!(facts.packages.len(), 1);
            let pkg = &facts.packages[0];
            assert_eq!(pkg.format, ModelFormatKind::Safetensors);
            assert!(
                !pkg.complete,
                "hard-linked canonical Safetensors shard must not pass completeness"
            );
            assert_eq!(pkg.members.len(), 1);
            assert_eq!(pkg.parameter_count, None);
            let note = pkg
                .completeness_note
                .as_deref()
                .expect("duplicate-inode canonical Safetensors warning note");
            assert!(
                note.contains("duplicate") && note.contains("inode"),
                "unexpected canonical Safetensors completeness_note: {note}"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    /// Writes a sparse GGUF file whose header bytes sit at offset 0 and whose payload extent is set via `set_len`.
    ///
    /// Accepts destination `path`, `builder`, and virtual `payload_bytes`. Writes strictly the
    /// serialized header bytes and extends logical file length to `tensor_data_start + payload_bytes`
    /// without allocating dense payload blocks on disk. Returns `(dir_end, file_len)`. Panics on I/O failure.
    fn write_sparse_gguf(path: &Path, builder: &GgufBuilder, payload_bytes: u64) -> (u64, u64) {
        use std::io::Write;
        let (header_bytes, dir_end, tensor_data_start) = builder.build_with_payload(0);
        let file_len = tensor_data_start
            .checked_add(payload_bytes)
            .expect("sparse GGUF length fits in u64");
        let mut file = File::create(path).expect("create sparse GGUF file");
        file.write_all(&header_bytes)
            .expect("write sparse GGUF header");
        file.set_len(file_len).expect("set sparse GGUF file length");
        (dir_end, file_len)
    }

    /// Verifies Wave 2 BLOCKER `df9dc2716b47`: split GGUF inspection merges headers across all verified shards `1..=N`.
    ///
    /// Creates a 2-shard sparse GGUF fixture where shard 1 (`00001-of-00002`) holds full architecture
    /// KV metadata and an 18 MiB largest tensor while shard 2 (`00002-of-00002`) holds only split
    /// metadata and a 1,152 MiB largest tensor. Calls `read_local_model_metadata` on the directory,
    /// shard 1, and shard 2 and asserts all three produce identical `facts`, `complete == true`,
    /// `has_complete_gguf_tensor_inventory() == true`, merged totals, and
    /// `largest_tensor_bytes == Some(1_207_959_552)` (1,152 MiB).
    #[test]
    fn split_gguf_package_merges_all_shard_headers_consistently_across_dir_and_shards() {
        let root = make_temp_dir("split_gguf_pkg_merge");
        let ckpt_dir = root.join("split_q4_0");
        fs::create_dir_all(&ckpt_dir).unwrap();

        const MIB_18: u64 = 18 * 1024 * 1024; // 18_874_368 bytes
        const MIB_1152: u64 = 1_152 * 1024 * 1024; // 1_207_959_552 bytes
        const NORM_BYTES: u64 = 4_096 * 4; // F32 [4096] = 16_384 bytes

        // Shard 1: full architecture KV metadata + 18 MiB Q4_0 tensor + 16 KiB F32 norm tensor.
        // Q4_0 has blck_size=32, type_size=18: [4096, 8192] = 33_554_432 elems -> 18 MiB exact.
        let mut s1_builder = GgufBuilder::new();
        s1_builder
            .kv_str("general.architecture", "llama")
            .kv_str("general.name", "Split-Audit-Model")
            .kv_u32("general.file_type", 2) // Q4_0
            .kv_u32("split.no", 0)
            .kv_u32("split.count", 2)
            .kv_u32("llama.block_count", 32)
            .kv_u32("llama.embedding_length", 4096)
            .kv_u32("llama.context_length", 32768)
            .kv_u32("llama.attention.head_count", 32)
            .kv_u32("llama.attention.head_count_kv", 8)
            .tensor("blk.0.attn_q.weight", vec![4096, 8192], 2, 0)
            .tensor("blk.0.attn_norm.weight", vec![4096], 0, MIB_18);

        // Shard 2: split metadata only (canonical llama.cpp split layout) + 1,152 MiB Q4_0 tensor + 16 KiB F32 norm.
        // Q4_0 [16384, 131072] = 2_147_483_648 elems -> (2_147_483_648 / 32) * 18 = 1_207_959_552 = 1,152 MiB exact.
        let mut s2_builder = GgufBuilder::new();
        s2_builder
            .kv_u32("split.no", 1)
            .kv_u32("split.count", 2)
            .tensor("output.weight", vec![16384, 131072], 2, 0)
            .tensor("output_norm.weight", vec![4096], 0, MIB_1152);

        let s1_path = ckpt_dir.join("model-Q4_0-00001-of-00002.gguf");
        let s2_path = ckpt_dir.join("model-Q4_0-00002-of-00002.gguf");
        let (s1_dir_end, s1_len) = write_sparse_gguf(&s1_path, &s1_builder, MIB_18 + NORM_BYTES);
        let (_, s2_len) = write_sparse_gguf(&s2_path, &s2_builder, MIB_1152 + NORM_BYTES);

        let expected_elements = (4096u64 * 8192) + 4096 + (16384u64 * 131072) + 4096;
        let expected_unpadded = MIB_18 + NORM_BYTES + MIB_1152 + NORM_BYTES;

        let dir_facts = read_local_model_metadata(&ckpt_dir).expect("inspect split GGUF dir");
        let s1_facts = read_local_model_metadata(&s1_path).expect("inspect split GGUF shard 1");
        let s2_facts = read_local_model_metadata(&s2_path).expect("inspect split GGUF shard 2");

        for (label, facts) in [
            ("directory", &dir_facts),
            ("shard1", &s1_facts),
            ("shard2", &s2_facts),
        ] {
            assert_eq!(facts.packages.len(), 1, "{label}: expected 1 package");
            let pkg = &facts.packages[0];
            assert_eq!(pkg.format, ModelFormatKind::Gguf, "{label}: format");
            assert!(pkg.complete, "{label}: package must be complete");
            assert!(
                pkg.has_complete_gguf_tensor_inventory(),
                "{label}: package-wide GGUF tensor inventory must be complete"
            );
            assert_eq!(pkg.completeness_note, None, "{label}: no completeness note");
            assert_eq!(pkg.members.len(), 2, "{label}: 2 verified shards");
            assert_eq!(pkg.members[0].filename, "model-Q4_0-00001-of-00002.gguf");
            assert_eq!(pkg.members[0].bytes, s1_len);
            assert_eq!(pkg.members[1].filename, "model-Q4_0-00002-of-00002.gguf");
            assert_eq!(pkg.members[1].bytes, s2_len);
            assert_eq!(
                pkg.parameter_count,
                Some(expected_elements),
                "{label}: merged parameter_count"
            );

            let geom = pkg
                .gguf_geometry
                .as_ref()
                .expect("merged gguf_geometry present");
            assert_eq!(geom.coverage, GgufScanCoverage::Complete, "{label}");
            assert_eq!(geom.dir_end_offset, Some(s1_dir_end), "{label}");
            assert_eq!(
                geom.facts.architecture.as_deref(),
                Some("llama"),
                "{label}: architecture"
            );
            assert_eq!(
                geom.facts.context_length,
                Some(32768),
                "{label}: context_length"
            );
            assert_eq!(geom.facts.block_count, Some(32), "{label}: block_count");
            assert_eq!(
                geom.facts.embedding_length,
                Some(4096),
                "{label}: embedding_length"
            );
            assert_eq!(
                geom.facts.split_no,
                Some(0),
                "{label}: canonical shard-1 split_no"
            );
            assert_eq!(geom.facts.split_count, Some(2), "{label}: split_count");

            let inv = geom
                .tensors
                .as_ref()
                .expect("merged tensor inventory present");
            assert_eq!(inv.total_tensors, 4, "{label}: total_tensors");
            assert_eq!(inv.total_elements, expected_elements, "{label}");
            assert_eq!(inv.total_unpadded_bytes, Some(expected_unpadded), "{label}");
            assert_eq!(
                inv.block_unpadded_bytes,
                Some(MIB_18 + NORM_BYTES),
                "{label}: block_unpadded_bytes"
            );
            assert_eq!(
                inv.non_block_unpadded_bytes,
                Some(MIB_1152 + NORM_BYTES),
                "{label}: non_block_unpadded_bytes"
            );
            assert_eq!(
                inv.largest_tensor_bytes,
                Some(MIB_1152),
                "{label}: largest_tensor_bytes must equal 1,152 MiB across all entrypoints"
            );
            assert_eq!(inv.by_dtype["Q4_0"].tensor_count, 2, "{label}");
            assert_eq!(
                inv.by_dtype["Q4_0"].unpadded_bytes,
                Some(MIB_18 + MIB_1152),
                "{label}"
            );
            assert_eq!(inv.by_dtype["F32"].tensor_count, 2, "{label}");
            assert_eq!(
                inv.by_dtype["F32"].unpadded_bytes,
                Some(NORM_BYTES * 2),
                "{label}"
            );
        }

        // Exact package-level parity across directory, shard 1, and shard 2 entrypoints.
        assert_eq!(
            dir_facts.packages[0].gguf_geometry,
            s1_facts.packages[0].gguf_geometry
        );
        assert_eq!(
            dir_facts.packages[0].gguf_geometry,
            s2_facts.packages[0].gguf_geometry
        );

        let _ = fs::remove_dir_all(&root);
    }

    /// Verifies that exceeding the shared cumulative metadata cap across split GGUF shards withholds partial tensor inventories.
    ///
    /// Builds a valid 2-shard sparse GGUF directory and invokes `inspect_verified_split_gguf_package`
    /// with a tight cumulative byte budget that allows shard 1 to complete but exhausts mid-shard 2.
    /// Asserts shard-1 architecture facts are preserved while `tensors` is `None`,
    /// `coverage == TruncatedTensorDirectory`, `has_complete_gguf_tensor_inventory() == false`, and
    /// `completeness_note` reports the metadata cap without claiming shard 1's tensor size as package max.
    #[test]
    fn split_gguf_cumulative_metadata_cap_withholds_partial_tensor_inventory() {
        let root = make_temp_dir("split_gguf_meta_cap");
        let mut s1_builder = GgufBuilder::new();
        s1_builder
            .kv_str("general.architecture", "llama")
            .kv_u32("split.no", 0)
            .kv_u32("split.count", 2)
            .kv_u32("llama.context_length", 16384)
            .tensor("blk.0.attn_q.weight", vec![32, 1], 8, 0);
        let mut s2_builder = GgufBuilder::new();
        s2_builder
            .kv_u32("split.no", 1)
            .kv_u32("split.count", 2)
            .tensor("output.weight", vec![32, 4], 8, 0);

        let s1_name = "capped-Q8_0-00001-of-00002.gguf";
        let s2_name = "capped-Q8_0-00002-of-00002.gguf";
        let (s1_dir_end, _) = write_sparse_gguf(&root.join(s1_name), &s1_builder, 64);
        let (s2_dir_end, _) = write_sparse_gguf(&root.join(s2_name), &s2_builder, 256);

        let pat = parse_shard_pattern(s1_name).expect("valid shard pattern");
        let expected = vec![s1_name.to_owned(), s2_name.to_owned()];
        let verified = verify_local_shards(&root, &expected, None);
        assert!(verified.complete);

        // Allow shard 1 to read completely, plus 16 bytes into shard 2 (< s1_dir_end + s2_dir_end).
        let tight_cap = s1_dir_end + 16;
        assert!(tight_cap < s1_dir_end + s2_dir_end);

        let inspection =
            inspect_verified_split_gguf_package(&root, &pat, verified, None, tight_cap);
        let geom = inspection
            .geom
            .expect("shard-1 architecture facts preserved on cap hit");
        assert_eq!(geom.facts.architecture.as_deref(), Some("llama"));
        assert_eq!(geom.facts.context_length, Some(16384));
        assert_eq!(geom.coverage, GgufScanCoverage::TruncatedTensorDirectory);
        assert!(
            geom.tensors.is_none(),
            "partial shard-1 tensor inventory must be withheld when cumulative cap is exceeded"
        );
        let note = inspection
            .completeness_note
            .clone()
            .expect("cap diagnostic note");
        assert!(
            note.contains("metadata cap") && note.contains(s2_name),
            "unexpected cap note: {note}"
        );

        let pkg = build_gguf_package_facts(
            geom,
            inspection.members,
            inspection.complete,
            inspection.completeness_note,
            Vec::new(),
        );
        assert!(!pkg.has_complete_gguf_tensor_inventory());
        assert_eq!(pkg.parameter_count, None);

        let _ = fs::remove_dir_all(&root);
    }

    /// Verifies that a corrupt sibling shard or mismatched sibling `split.count` marks a split GGUF incomplete and withholds partial tensors.
    ///
    /// Tests both (1) a 2-shard checkpoint whose shard 2 carries corrupt non-GGUF bytes and (2) a
    /// 2-shard checkpoint whose shard 2 declares `split.count = 3`, inspecting via both the parent
    /// directory and shard 1. Asserts `complete == false`, `has_complete_gguf_tensor_inventory() == false`,
    /// `tensors.is_none()`, `coverage == TruncatedTensorDirectory`, and an explicit diagnostic note.
    #[test]
    fn split_gguf_corrupt_or_mismatched_sibling_shard_marks_package_incomplete() {
        let root = make_temp_dir("split_gguf_bad_sibling");

        // 1. Corrupt shard 2
        let corrupt_dir = root.join("corrupt_s2");
        fs::create_dir_all(&corrupt_dir).unwrap();
        let mut s1 = GgufBuilder::new();
        s1.kv_str("general.architecture", "llama")
            .kv_u32("split.no", 0)
            .kv_u32("split.count", 2)
            .kv_u32("llama.context_length", 8192)
            .tensor("blk.0.attn_q.weight", vec![32, 1], 8, 0);
        let s1_path = corrupt_dir.join("broken-00001-of-00002.gguf");
        let s2_path = corrupt_dir.join("broken-00002-of-00002.gguf");
        write_sparse_gguf(&s1_path, &s1, 64);
        fs::write(&s2_path, b"NOT_A_GGUF_HEADER_AT_ALL_00000000").unwrap();

        for target in [&corrupt_dir, &s1_path] {
            let facts =
                read_local_model_metadata(target).expect("corrupt sibling degrades cleanly");
            assert_eq!(facts.packages.len(), 1);
            let pkg = &facts.packages[0];
            assert!(!pkg.complete);
            assert!(!pkg.has_complete_gguf_tensor_inventory());
            let geom = pkg.gguf_geometry.as_ref().expect("shard 1 facts retained");
            assert_eq!(geom.facts.architecture.as_deref(), Some("llama"));
            assert_eq!(geom.coverage, GgufScanCoverage::TruncatedTensorDirectory);
            assert!(geom.tensors.is_none());
            let note = pkg
                .completeness_note
                .as_deref()
                .expect("corrupt shard note");
            assert!(
                note.contains("broken-00002-of-00002.gguf"),
                "note should identify failing shard: {note}"
            );
        }

        // 2. Mismatched split.count on shard 2 (declares 3 instead of 2)
        let mismatch_dir = root.join("mismatch_s2");
        fs::create_dir_all(&mismatch_dir).unwrap();
        let mut s2_bad = GgufBuilder::new();
        s2_bad
            .kv_u32("split.no", 1)
            .kv_u32("split.count", 3)
            .tensor("output.weight", vec![32, 2], 8, 0);
        let m1_path = mismatch_dir.join("mismatch-00001-of-00002.gguf");
        let m2_path = mismatch_dir.join("mismatch-00002-of-00002.gguf");
        write_sparse_gguf(&m1_path, &s1, 64);
        write_sparse_gguf(&m2_path, &s2_bad, 128);

        for target in [&mismatch_dir, &m1_path] {
            let facts =
                read_local_model_metadata(target).expect("mismatched sibling degrades cleanly");
            assert_eq!(facts.packages.len(), 1);
            let pkg = &facts.packages[0];
            assert!(!pkg.complete);
            assert!(!pkg.has_complete_gguf_tensor_inventory());
            let geom = pkg.gguf_geometry.as_ref().expect("shard 1 facts retained");
            assert_eq!(geom.coverage, GgufScanCoverage::TruncatedTensorDirectory);
            assert!(geom.tensors.is_none());
            let note = pkg
                .completeness_note
                .as_deref()
                .expect("split.count mismatch note");
            assert!(
                note.contains("split.count (3)") && note.contains("mismatch-00002-of-00002.gguf"),
                "unexpected mismatch note: {note}"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }
}
