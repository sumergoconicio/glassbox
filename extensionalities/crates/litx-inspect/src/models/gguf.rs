//! Module: glassbox-inspect pure-Rust GGUF v2/v3 header and tensor-directory reader.
//! File: models/gguf.rs.
//! Responsibility: Parse little-endian GGUF v2/v3 and big-endian GGUF v3 binary headers, typed KV metadata, split-shard hints, and tensor directories over a bounded exact-read cursor without reading weight payloads or retaining token arrays.

use crate::detect::detect_gguf_version_and_endianness;
use crate::models::companions::canonicalize_hf_repo_url;
use crate::models::geometry::{
    GgufDtypeStats, GgufGeometryFacts, GgufGeometryRead, GgufReadMode, GgufScanCoverage,
    GgufTensorInventory, ModelReadError,
};
use crate::models::{
    ModelEmbeddedDescription, ModelFactSource, ModelFormatKind, ModelMetadata, ModelModalities,
    ModelParseResult, ModelReadCounters, ModelReaderError, ModelShard,
};
use crate::reports::{Diagnostic, DiagnosticSeverity, DiagnosticStage};
use crate::shape::io::{BoundedSeekCursor, ShapeIoError};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{self, Read, Seek};

/// Maximum cumulative metadata bytes examined when reading a GGUF header (64 MiB).
pub(crate) const GGUF_MAX_READ_BYTES: u64 = 64 << 20;
/// Maximum explicit seeks permitted when skipping oversized GGUF metadata or arrays.
pub(crate) const GGUF_MAX_SEEKS: usize = 4_096;
/// Maximum GGUF KV entries admitted per file.
pub(crate) const GGUF_MAX_KV_COUNT: u64 = 65_536;
/// Maximum GGUF tensor headers admitted per file.
pub(crate) const GGUF_MAX_TENSOR_COUNT: u64 = 262_144;

/// Default GGUF tensor data section alignment when `general.alignment` is absent (32 bytes).
const GGUF_DEFAULT_ALIGNMENT: u32 = 32;
/// Provable-window scratch buffer size used when skipping large GGUF string arrays (64 KiB).
const GGUF_STRING_ARRAY_BUF_BYTES: usize = 64 * 1024;
/// Maximum permitted UTF-8 byte length for a GGUF metadata key.
const GGUF_MAX_KEY_LEN: u64 = 4_096;
/// Maximum permitted UTF-8 byte length for a GGUF tensor name.
const GGUF_MAX_TENSOR_NAME_LEN: u64 = 1_024;
/// Maximum permitted nesting depth for GGUF array metadata values.
const GGUF_MAX_ARRAY_DEPTH: usize = 8;
/// Maximum permitted dimension count for a GGUF tensor header.
const GGUF_MAX_TENSOR_DIMS: u32 = 8;
/// Maximum accepted future `ggml_type` enum ID before rejecting as corrupt.
const GGUF_MAX_GGML_TYPE_ID: u32 = 255;
/// Maximum scalar string bytes retained from any allowlisted non-URL GGUF KV entry.
const GGUF_RETAINED_STR_CAP: usize = 512;
/// Maximum exact URL byte length admitted for full un-truncated URL validation (1 KiB).
const GGUF_MAX_URL_BYTES: usize = 1_024;
/// Maximum exact URL byte length admitted for `general.base_model.0.repo_url`.
const GGUF_MAX_BASE_MODEL_URL_BYTES: usize = 256;
/// Maximum string-array length eligible for bounded tag extraction before full discard.
const GGUF_MAX_SMALL_STR_ARRAY_LEN: u64 = 256;
/// Maximum lowercase tags retained from `general.tags`.
const GGUF_MAX_TAGS: usize = 32;
/// Maximum byte length retained for one `general.tags` entry.
const GGUF_MAX_TAG_LEN: usize = 64;
/// Maximum bytes scanned inside `tokenizer.chat_template` for `tool_use` capability detection.
const GGUF_MAX_CHAT_TEMPLATE_SCAN_BYTES: u64 = 64 * 1024;
/// Maximum `<arch>.context_length` candidates buffered until `general.architecture` resolves.
const GGUF_MAX_CONTEXT_CANDIDATES: usize = 16;

/// GGUF metadata value type discriminants per GGUF v2/v3 specification.
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// Descriptor for one GGUF `ggml_type` ID combining label, quantization flag, and block geometry.
struct GgmlTypeInfo {
    label: Cow<'static, str>,
    is_quantized: bool,
    /// Authoritative `(blck_size, type_size)` from upstream `gguf-py` `GGML_QUANT_SIZES`.
    /// `None` for removed or future unknown IDs (`>= 44`) so offset checks remain bounded.
    quant_size: Option<(u64, u64)>,
}

/// Intermediate KV observations accumulated while streaming GGUF metadata in arbitrary key order.
#[derive(Debug, Default)]
struct GgufKvState {
    architecture: Option<String>,
    title: Option<String>,
    author: Option<String>,
    organization: Option<String>,
    quantized_by: Option<String>,
    general_type: Option<String>,
    file_type: Option<u32>,
    alignment: Option<u32>,
    license: Option<String>,
    license_name: Option<String>,
    base_model_repo_url: Option<String>,
    base_model_name: Option<String>,
    repo_url: Option<String>,
    source_url: Option<String>,
    vocab_size: Option<u64>,
    context_candidates: Vec<(String, u64)>,
    tags: Vec<String>,
    has_vision_encoder: Option<bool>,
    has_audio_encoder: Option<bool>,
    chat_template_tool_use: bool,
    split_no: Option<u32>,
    split_count: Option<u32>,
}

/// Parses little-endian GGUF v2/v3 and big-endian GGUF v3 metadata and tensor headers.
///
/// Accepts any `R: Read + Seek` positioned at offset `0` and its known `file_len`.
/// Uses an exact-read [`BoundedSeekCursor`] capped at `64 MiB` metadata bytes and
/// `4,096` seeks so zero bytes are ever read ahead into tensor weight payloads, while
/// verifying `tensor_data_start + offset + byte_extent <= file_len` against `general.alignment`
/// and authoritative `GGML_QUANT_SIZES`. Returns a populated [`ModelParseResult`] on valid
/// GGUF v2/v3 streams, or a typed [`ModelReaderError`] when magic, version, alignment,
/// tensor extent, bounds, UTF-8, or caps fail.
pub(crate) fn parse_gguf<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<ModelParseResult, ModelReaderError> {
    let mut cursor = BoundedSeekCursor::new(reader, file_len, GGUF_MAX_READ_BYTES, GGUF_MAX_SEEKS);

    let mut header8 = [0u8; 8];
    cursor.read_exact(&mut header8).map_err(map_io_error)?;
    let (version, is_big_endian) =
        detect_gguf_version_and_endianness(&header8).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "invalid GGUF magic header or unsupported GGUF version",
            )
        })?;

    let tensor_count = read_u64_endian(&mut cursor, is_big_endian)?;
    if tensor_count > GGUF_MAX_TENSOR_COUNT {
        return Err(ModelReaderError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF tensor count ({tensor_count}) exceeds cap ({GGUF_MAX_TENSOR_COUNT})"),
        ));
    }

    let kv_count = read_u64_endian(&mut cursor, is_big_endian)?;
    if kv_count > GGUF_MAX_KV_COUNT {
        return Err(ModelReaderError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF metadata KV count ({kv_count}) exceeds cap ({GGUF_MAX_KV_COUNT})"),
        ));
    }

    let mut kv_state = GgufKvState::default();
    let mut key_buf = Vec::new();
    for _ in 0..kv_count {
        let key_len = read_u64_endian(&mut cursor, is_big_endian)?;
        if key_len == 0 || key_len > GGUF_MAX_KEY_LEN {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                format!("GGUF KV key length ({key_len}) is outside 1..={GGUF_MAX_KEY_LEN}"),
            ));
        }
        key_buf.resize(key_len as usize, 0);
        cursor.read_exact(&mut key_buf).map_err(map_io_error)?;
        let key = std::str::from_utf8(&key_buf).map_err(|_| {
            ModelReaderError::fatal("model_header_malformed", "GGUF KV key is not valid UTF-8")
        })?;
        let value_type = read_u32_endian(&mut cursor, is_big_endian)?;
        read_kv_value(&mut cursor, key, value_type, is_big_endian, &mut kv_state)?;
    }

    let alignment = u64::from(kv_state.alignment.unwrap_or(GGUF_DEFAULT_ALIGNMENT));
    let mut dtypes: BTreeMap<String, u64> = BTreeMap::new();
    let mut parameter_count: u64 = 0;
    let mut any_quantized_tensor = false;
    let mut expected_offset: u64 = 0;
    let mut max_unpadded_end: u64 = 0;
    let mut weight_ranges_unverified = false;
    let mut name_buf = [0u8; GGUF_MAX_TENSOR_NAME_LEN as usize];

    for _ in 0..tensor_count {
        let name_len = read_u64_endian(&mut cursor, is_big_endian)?;
        if name_len == 0 || name_len > GGUF_MAX_TENSOR_NAME_LEN {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                format!(
                    "GGUF tensor name length ({name_len}) is outside 1..={GGUF_MAX_TENSOR_NAME_LEN}"
                ),
            ));
        }
        let name_slice = &mut name_buf[..name_len as usize];
        cursor.read_exact(name_slice).map_err(map_io_error)?;
        if std::str::from_utf8(name_slice).is_err() {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor name is not valid UTF-8",
            ));
        }

        let n_dims = read_u32_endian(&mut cursor, is_big_endian)?;
        if n_dims > GGUF_MAX_TENSOR_DIMS {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                format!("GGUF tensor n_dims ({n_dims}) exceeds cap ({GGUF_MAX_TENSOR_DIMS})"),
            ));
        }

        let mut first_dim: u64 = 0;
        let mut rest_elems: u64 = 1;
        let mut tensor_elems: u64 = 1;
        for dim_idx in 0..n_dims {
            let dim = read_u64_endian(&mut cursor, is_big_endian)?;
            if dim_idx == 0 {
                first_dim = dim;
            } else {
                rest_elems = rest_elems.checked_mul(dim).ok_or_else(|| {
                    ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF tensor dimension product overflowed u64",
                    )
                })?;
            }
            tensor_elems = tensor_elems.checked_mul(dim).ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor dimension product overflowed u64",
                )
            })?;
        }
        parameter_count = parameter_count.checked_add(tensor_elems).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF cumulative parameter count overflowed u64",
            )
        })?;

        let ggml_type = read_u32_endian(&mut cursor, is_big_endian)?;
        let type_info = ggml_type_info(ggml_type).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                format!("unsupported GGUF tensor ggml_type {ggml_type}"),
            )
        })?;
        if type_info.is_quantized {
            any_quantized_tensor = true;
        }
        *dtypes.entry(type_info.label.into_owned()).or_insert(0) += 1;

        let offset = read_u64_endian(&mut cursor, is_big_endian)?;
        if !offset.is_multiple_of(alignment) {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor data offset is not aligned to general.alignment",
            ));
        }

        if let Some(quant_size) = type_info.quant_size {
            if !weight_ranges_unverified {
                if offset != expected_offset {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF tensor data offset does not match contiguous aligned layout",
                    ));
                }
            } else if offset < expected_offset {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor data offset overlaps earlier tensor range",
                ));
            }
            let byte_extent = compute_gguf_tensor_byte_extent(
                n_dims,
                first_dim,
                rest_elems,
                tensor_elems,
                quant_size,
            )?;
            let unpadded_end = offset.checked_add(byte_extent).ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor offset plus byte extent overflowed u64",
                )
            })?;
            max_unpadded_end = max_unpadded_end.max(unpadded_end);
            let padded_size = align_up_checked(byte_extent, alignment).ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF aligned tensor size overflowed u64",
                )
            })?;
            expected_offset = offset.checked_add(padded_size).ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF next expected tensor offset overflowed u64",
                )
            })?;
        } else {
            if !weight_ranges_unverified {
                if offset != expected_offset {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF tensor data offset does not match contiguous aligned layout",
                    ));
                }
            } else if offset < expected_offset {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor data offset overlaps earlier tensor range",
                ));
            }
            max_unpadded_end = max_unpadded_end.max(offset);
            expected_offset = offset;
            weight_ranges_unverified = true;
        }
    }

    if tensor_count > 0 {
        let dir_end = cursor.position();
        let tensor_data_start = align_up_checked(dir_end, alignment).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF aligned tensor_data_start overflowed u64",
            )
        })?;
        let required_end = tensor_data_start
            .checked_add(max_unpadded_end)
            .ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF weight section end offset overflowed u64",
                )
            })?;
        if required_end > file_len {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor weight section extends past end of file",
            ));
        }
    }

    let (model, description) = finalize_gguf_metadata(
        version,
        tensor_count,
        parameter_count,
        dtypes,
        any_quantized_tensor,
        kv_state,
    )?;

    let mut diagnostics = Vec::new();
    if weight_ranges_unverified {
        diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Metadata,
            severity: DiagnosticSeverity::Warning,
            code: "gguf_unknown_tensor_type".to_string(),
            message: "GGUF header contains an unrecognized future ggml_type; subsequent tensor weight ranges could not be fully verified".to_string(),
            unit_index: None,
        });
    }

    Ok(ModelParseResult {
        model,
        tensor_count: Some(tensor_count),
        description,
        diagnostics,
        partial: weight_ranges_unverified,
        counters: ModelReadCounters {
            metadata_bytes_examined: cursor.bytes_examined(),
            seeks_issued: cursor.seeks_issued(),
        },
    })
}

/// Rounds `offset` up to the nearest multiple of non-zero `alignment` using checked arithmetic.
///
/// Accepts byte `offset` and `alignment`. Returns `Some(aligned)` or `None` when
/// `alignment == 0` or rounding overflows `u64`. Performs no I/O and cannot fail.
fn align_up_checked(offset: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 {
        return None;
    }
    let rem = offset % alignment;
    if rem == 0 {
        Some(offset)
    } else {
        offset.checked_add(alignment - rem)
    }
}

/// Computes the exact storage byte extent of one GGUF tensor from its shape and block geometry.
///
/// Accepts `n_dims`, leading dimension `first_dim`, product of remaining dimensions `rest_elems`,
/// total elements `tensor_elems`, and `(blck_size, type_size)`. Returns `Ok(0)` for zero-element
/// tensors, validates `first_dim % blck_size == 0` for block-quantized types (`blck_size > 1`),
/// and returns checked byte size or `model_header_malformed` on unaligned rows or `u64` overflow.
/// Performs no I/O.
fn compute_gguf_tensor_byte_extent(
    n_dims: u32,
    first_dim: u64,
    rest_elems: u64,
    tensor_elems: u64,
    quant_size: (u64, u64),
) -> Result<u64, ModelReaderError> {
    if tensor_elems == 0 {
        return Ok(0);
    }
    let (blck_size, type_size) = quant_size;
    if blck_size == 1 {
        return tensor_elems.checked_mul(type_size).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor byte extent overflowed u64",
            )
        });
    }
    if n_dims == 0 || !first_dim.is_multiple_of(blck_size) {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF block-quantized tensor row dimension is not divisible by block size",
        ));
    }
    (first_dim / blck_size)
        .checked_mul(rest_elems)
        .and_then(|blocks| blocks.checked_mul(type_size))
        .ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF block-quantized tensor byte extent overflowed u64",
            )
        })
}

/// Reads one `u16` metadata integer in either little-endian or big-endian byte order.
///
/// Accepts `cursor` and `is_big_endian`. Returns the decoded `u16` or a mapped
/// [`ModelReaderError`] on bounds, cap, EOF, or I/O failure.
fn read_u16_endian<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    is_big_endian: bool,
) -> Result<u16, ModelReaderError> {
    let mut b = [0u8; 2];
    cursor.read_exact(&mut b).map_err(map_io_error)?;
    Ok(if is_big_endian {
        u16::from_be_bytes(b)
    } else {
        u16::from_le_bytes(b)
    })
}

/// Reads one `i16` metadata integer in either little-endian or big-endian byte order.
///
/// Accepts `cursor` and `is_big_endian`. Returns the decoded `i16` or a mapped
/// [`ModelReaderError`] on bounds, cap, EOF, or I/O failure.
fn read_i16_endian<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    is_big_endian: bool,
) -> Result<i16, ModelReaderError> {
    let mut b = [0u8; 2];
    cursor.read_exact(&mut b).map_err(map_io_error)?;
    Ok(if is_big_endian {
        i16::from_be_bytes(b)
    } else {
        i16::from_le_bytes(b)
    })
}

/// Reads one `u32` metadata integer in either little-endian or big-endian byte order.
///
/// Accepts `cursor` and `is_big_endian`. Returns the decoded `u32` or a mapped
/// [`ModelReaderError`] on bounds, cap, EOF, or I/O failure.
fn read_u32_endian<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    is_big_endian: bool,
) -> Result<u32, ModelReaderError> {
    let mut b = [0u8; 4];
    cursor.read_exact(&mut b).map_err(map_io_error)?;
    Ok(if is_big_endian {
        u32::from_be_bytes(b)
    } else {
        u32::from_le_bytes(b)
    })
}

/// Reads one `u64` metadata integer in either little-endian or big-endian byte order.
///
/// Accepts `cursor` and `is_big_endian`. Returns the decoded `u64` or a mapped
/// [`ModelReaderError`] on bounds, cap, EOF, or I/O failure.
fn read_u64_endian<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    is_big_endian: bool,
) -> Result<u64, ModelReaderError> {
    let mut b = [0u8; 8];
    cursor.read_exact(&mut b).map_err(map_io_error)?;
    Ok(if is_big_endian {
        u64::from_be_bytes(b)
    } else {
        u64::from_le_bytes(b)
    })
}

/// Decodes a `u64` from an 8-byte slice in either little-endian or big-endian byte order.
///
/// Accepts `bytes` (`[u8; 8]`) and `is_big_endian`. Returns the decoded `u64`.
/// Performs no I/O and cannot fail.
fn decode_u64_endian(bytes: [u8; 8], is_big_endian: bool) -> u64 {
    if is_big_endian {
        u64::from_be_bytes(bytes)
    } else {
        u64::from_le_bytes(bytes)
    }
}

/// Converts a [`ShapeIoError`] into a content-free [`ModelReaderError`] with a stable code.
///
/// Accepts `err` returned by [`BoundedSeekCursor`]. Returns `model_header_cap_exceeded`
/// on byte/seek budget exhaustion, `model_header_malformed` on EOF/bounds/limit violations,
/// or `model_read_failed` on underlying OS read failures. Performs no I/O and cannot fail.
fn map_io_error(err: ShapeIoError) -> ModelReaderError {
    match err {
        ShapeIoError::SeekByteBudgetExceeded { cap } => ModelReaderError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF metadata byte cap ({cap} bytes) exceeded"),
        ),
        ShapeIoError::SeekCountBudgetExceeded { cap } => ModelReaderError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF seek cap ({cap} seeks) exceeded"),
        ),
        ShapeIoError::OutOfBounds { .. }
        | ShapeIoError::LimitExceeded { .. }
        | ShapeIoError::MalformedVarint => ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF header extends past end of file",
        ),
        ShapeIoError::Io(io_err) if io_err.kind() == io::ErrorKind::UnexpectedEof => {
            ModelReaderError::fatal("model_header_malformed", "GGUF header is truncated")
        }
        ShapeIoError::Io(_)
        | ShapeIoError::InvalidRegularFile(_)
        | ShapeIoError::OpenFailed(_)
        | ShapeIoError::MetadataFailed(_)
        | ShapeIoError::NotRegularFile => {
            ModelReaderError::fatal("model_read_failed", "failed reading GGUF header")
        }
    }
}

/// Decodes or discards one typed GGUF metadata value for `key` and records allowlisted facts.
///
/// Accepts `cursor`, validated UTF-8 `key`, GGUF `value_type`, `is_big_endian`, and mutable
/// `state`. Returns `Ok(())` on valid typed payloads, or [`ModelReaderError`] on unknown types,
/// invalid booleans/UTF-8, overflow, cap exhaustion, or truncation.
fn read_kv_value<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    key: &str,
    value_type: u32,
    is_big_endian: bool,
    state: &mut GgufKvState,
) -> Result<(), ModelReaderError> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_UINT16 | GGUF_TYPE_INT16
        | GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 => {
            let signed_val = read_integer_value(cursor, value_type, is_big_endian)?;
            record_integer_kv(key, signed_val, state)?;
            Ok(())
        }
        GGUF_TYPE_FLOAT32 => cursor.discard_metadata_exact(4).map_err(map_io_error),
        GGUF_TYPE_FLOAT64 => cursor.discard_metadata_exact(8).map_err(map_io_error),
        GGUF_TYPE_BOOL => {
            let val = read_bool_value(cursor)?;
            match key {
                "clip.has_vision_encoder" => state.has_vision_encoder = Some(val),
                "clip.has_audio_encoder" => state.has_audio_encoder = Some(val),
                _ => {}
            }
            Ok(())
        }
        GGUF_TYPE_STRING => read_string_kv(cursor, key, is_big_endian, state),
        GGUF_TYPE_ARRAY => read_array_kv(cursor, key, is_big_endian, state),
        _ => Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!("unsupported GGUF metadata value type {value_type}"),
        )),
    }
}

/// Reads a GGUF integer scalar (`UINT8`..`INT64`) in stream endianness widened to `i128`.
///
/// Accepts `cursor`, an integer `value_type` discriminant, and `is_big_endian`. Returns the
/// decoded value widened to `i128`, or a [`ModelReaderError`] on I/O, bounds, or cap failure.
fn read_integer_value<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    value_type: u32,
    is_big_endian: bool,
) -> Result<i128, ModelReaderError> {
    match value_type {
        GGUF_TYPE_UINT8 => Ok(i128::from(cursor.read_u8().map_err(map_io_error)?)),
        GGUF_TYPE_INT8 => Ok(i128::from(cursor.read_u8().map_err(map_io_error)? as i8)),
        GGUF_TYPE_UINT16 => Ok(i128::from(read_u16_endian(cursor, is_big_endian)?)),
        GGUF_TYPE_INT16 => Ok(i128::from(read_i16_endian(cursor, is_big_endian)?)),
        GGUF_TYPE_UINT32 => Ok(i128::from(read_u32_endian(cursor, is_big_endian)?)),
        GGUF_TYPE_INT32 => Ok(i128::from(read_u32_endian(cursor, is_big_endian)? as i32)),
        GGUF_TYPE_UINT64 => Ok(i128::from(read_u64_endian(cursor, is_big_endian)?)),
        GGUF_TYPE_INT64 => Ok(i128::from(read_u64_endian(cursor, is_big_endian)? as i64)),
        _ => Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!("expected GGUF integer value type, got {value_type}"),
        )),
    }
}

/// Reads one GGUF boolean byte and rejects non-boolean payloads outside `{0, 1}`.
///
/// Accepts `cursor`. Returns `Ok(bool)` or [`ModelReaderError`] when the byte is
/// outside `{0, 1}` or the underlying read fails.
fn read_bool_value<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
) -> Result<bool, ModelReaderError> {
    match cursor.read_u8().map_err(map_io_error)? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!("invalid GGUF bool byte {other}"),
        )),
    }
}

/// Applies allowlisted integer KV entries (`general.alignment`, `general.file_type`, `split.*`, `<arch>.context_length`).
///
/// Accepts `key`, decoded `value`, and mutable `state`. Enforces `general.alignment >= 1`
/// and `alignment % 8 == 0`, and rejects negative or out-of-range counts on `split.no`,
/// `split.count`, and `<arch>.context_length`. Returns `Ok(())` or `model_header_malformed`.
fn record_integer_kv(
    key: &str,
    value: i128,
    state: &mut GgufKvState,
) -> Result<(), ModelReaderError> {
    match key {
        "general.alignment" => {
            let v = u32::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF general.alignment must be a positive u32 multiple of 8",
                )
            })?;
            if v == 0 || !v.is_multiple_of(8) {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF general.alignment must be a non-zero multiple of 8",
                ));
            }
            state.alignment = Some(v);
        }
        "general.file_type" => {
            if let Ok(v) = u32::try_from(value) {
                state.file_type = Some(v);
            }
        }
        "split.no" => {
            let v = u32::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.no must be a non-negative u32",
                )
            })?;
            state.split_no = Some(v);
        }
        "split.count" => {
            let v = u32::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.count must be a non-negative u32",
                )
            })?;
            state.split_count = Some(v);
        }
        _ => {
            if let Some(prefix) = key.strip_suffix(".context_length")
                && !prefix.is_empty()
                && !prefix.contains('.')
            {
                let v = u64::try_from(value).map_err(|_| {
                    ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF context_length must be non-negative",
                    )
                })?;
                if v > 0 && state.context_candidates.len() < GGUF_MAX_CONTEXT_CANDIDATES {
                    state
                        .context_candidates
                        .push((prefix.to_ascii_lowercase(), v));
                }
            }
        }
    }
    Ok(())
}

/// Handles one GGUF scalar `STRING` KV entry with exact URL bounds and zero chat-template capture.
///
/// Accepts `cursor`, `key`, `is_big_endian`, and mutable `state`. Discards non-allowlisted
/// strings with zero heap allocation, scans `tokenizer.chat_template` strictly via a stack
/// buffer for `tool_use` hints without retaining template text, suppresses oversized URLs
/// without ever truncating a URL prefix before validation, and retains allowlisted non-URL
/// keys up to `512 B`. Returns `Ok(())` or [`ModelReaderError`].
fn read_string_kv<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    key: &str,
    is_big_endian: bool,
    state: &mut GgufKvState,
) -> Result<(), ModelReaderError> {
    let str_len = read_u64_endian(cursor, is_big_endian)?;
    if key == "tokenizer.chat_template" || key.starts_with("tokenizer.chat_template.") {
        if scan_chat_template_for_tools(cursor, str_len)? {
            state.chat_template_tool_use = true;
        }
        return Ok(());
    }

    // URL keys are NEVER truncated before validation: oversized values are discarded and suppressed.
    match key {
        "general.repo_url" => {
            state.repo_url = read_exact_url_or_suppress(cursor, str_len, GGUF_MAX_URL_BYTES)?;
            return Ok(());
        }
        "general.source.url" => {
            state.source_url = read_exact_url_or_suppress(cursor, str_len, GGUF_MAX_URL_BYTES)?;
            return Ok(());
        }
        "general.base_model.0.repo_url" => {
            state.base_model_repo_url =
                read_exact_url_or_suppress(cursor, str_len, GGUF_MAX_BASE_MODEL_URL_BYTES)?;
            return Ok(());
        }
        _ => {}
    }

    let retain_cap = match key {
        "general.architecture" | "general.type" => 64,
        "general.license" | "general.license.name" => 128,
        "general.name"
        | "general.author"
        | "general.organization"
        | "general.quantized_by"
        | "general.base_model.0.name" => 256,
        _ => {
            return cursor.discard_metadata_exact(str_len).map_err(map_io_error);
        }
    };

    let retained = read_bounded_utf8_string(cursor, str_len, retain_cap)?;
    let trimmed = retained.trim();
    if trimmed.is_empty() {
        return Ok(());
    }

    match key {
        "general.architecture" => state.architecture = Some(trimmed.to_ascii_lowercase()),
        "general.name" => state.title = Some(trimmed.to_string()),
        "general.author" => state.author = Some(trimmed.to_string()),
        "general.organization" => state.organization = Some(trimmed.to_string()),
        "general.quantized_by" => state.quantized_by = Some(trimmed.to_string()),
        "general.type" => state.general_type = Some(trimmed.to_ascii_lowercase()),
        "general.license" => state.license = Some(trimmed.to_string()),
        "general.license.name" => state.license_name = Some(trimmed.to_string()),
        "general.base_model.0.name" => state.base_model_name = Some(trimmed.to_string()),
        _ => {}
    }
    Ok(())
}

/// Reads an exact URL string only when `str_len <= max_bytes`; otherwise discards and suppresses it.
///
/// Accepts `cursor`, wire byte length `str_len`, and exact ceiling `max_bytes` (`<= 1024`).
/// Guarantees that no oversized URL is ever truncated to a shorter prefix before downstream
/// host/path validation. Returns `Ok(Some(trimmed_url))` when within bounds and non-empty,
/// `Ok(None)` when empty or oversized (after discarding all `str_len` bytes), or
/// [`ModelReaderError`] on invalid UTF-8, bounds, cap, or I/O failure.
fn read_exact_url_or_suppress<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    str_len: u64,
    max_bytes: usize,
) -> Result<Option<String>, ModelReaderError> {
    let limit = max_bytes.min(GGUF_MAX_URL_BYTES);
    if str_len > limit as u64 {
        cursor
            .discard_metadata_exact(str_len)
            .map_err(map_io_error)?;
        return Ok(None);
    }
    let mut buf = [0u8; GGUF_MAX_URL_BYTES];
    let slice = &mut buf[..str_len as usize];
    cursor.read_exact(slice).map_err(map_io_error)?;
    let text = std::str::from_utf8(slice).map_err(|_| {
        ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF URL string value is not valid UTF-8",
        )
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

/// Reads at most `min(str_len, max_retain.min(512))` UTF-8 bytes and discards any remaining tail.
///
/// Accepts `cursor`, wire byte length `str_len`, and caller `max_retain` ceiling.
/// Returns a valid UTF-8 `String` truncated cleanly at a character boundary when
/// `str_len > cap`, or [`ModelReaderError`] when the read fails or contains invalid UTF-8.
fn read_bounded_utf8_string<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    str_len: u64,
    max_retain: usize,
) -> Result<String, ModelReaderError> {
    let cap = max_retain.min(GGUF_RETAINED_STR_CAP);
    let read_len = usize::try_from(str_len).unwrap_or(usize::MAX).min(cap);
    let mut buf = [0u8; GGUF_RETAINED_STR_CAP];
    let slice = &mut buf[..read_len];
    cursor.read_exact(slice).map_err(map_io_error)?;

    let tail = str_len - read_len as u64;
    if tail > 0 {
        cursor.discard_metadata_exact(tail).map_err(map_io_error)?;
    }

    match std::str::from_utf8(slice) {
        Ok(s) => Ok(s.to_string()),
        Err(err) if tail > 0 && err.error_len().is_none() => {
            // The cap fell inside a multi-byte UTF-8 sequence; keep the valid prefix.
            let valid = std::str::from_utf8(&slice[..err.valid_up_to()]).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF string value is not valid UTF-8",
                )
            })?;
            Ok(valid.to_string())
        }
        Err(_) => Err(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF string value is not valid UTF-8",
        )),
    }
}

/// Scans a `tokenizer.chat_template` string stream on the stack for `tool_use` hints without retaining text.
///
/// Accepts `cursor` and wire byte length `str_len`. Inspects at most 64 KiB in 4 KiB
/// stack chunks with a 32-byte boundary overlap and discards any remainder via
/// [`BoundedSeekCursor::discard_metadata_exact`]. Returns `Ok(true)` if tool-calling
/// template markers appear, `Ok(false)` otherwise, or [`ModelReaderError`] on read/cap failure.
fn scan_chat_template_for_tools<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    str_len: u64,
) -> Result<bool, ModelReaderError> {
    const OVERLAP: usize = 32;
    const CHUNK: usize = 4096;
    const NEEDLES: [&[u8]; 5] = [
        b"tool_call",
        b"tool_calls",
        b"AVAILABLE_TOOLS",
        b"for tool in tools",
        b"if tools",
    ];

    let to_scan = str_len.min(GGUF_MAX_CHAT_TEMPLATE_SCAN_BYTES);
    let tail = str_len - to_scan;
    let mut window = [0u8; OVERLAP + CHUNK];
    let mut carry = 0usize;
    let mut remaining = to_scan;
    let mut found = false;

    while remaining > 0 {
        let take = usize::try_from(remaining).unwrap_or(CHUNK).min(CHUNK);
        cursor
            .read_exact(&mut window[carry..carry + take])
            .map_err(map_io_error)?;
        let total = carry + take;
        if !found {
            let haystack = &window[..total];
            if NEEDLES
                .iter()
                .any(|needle| contains_subslice(haystack, needle))
            {
                found = true;
            }
        }
        if total >= OVERLAP {
            window.copy_within(total - OVERLAP..total, 0);
            carry = OVERLAP;
        } else {
            carry = total;
        }
        remaining -= take as u64;
    }

    if tail > 0 {
        cursor.discard_metadata_exact(tail).map_err(map_io_error)?;
    }
    Ok(found)
}

/// Checks whether `haystack` contains the exact byte sequence `needle`.
///
/// Accepts `haystack` and `needle` byte slices. Returns `true` when `needle` occurs
/// inside `haystack` (always `true` for empty `needle`). Performs no I/O and cannot fail.
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|win| win == needle)
}

/// Handles a top-level GGUF `ARRAY` KV entry, skipping giant string arrays with zero heap strings.
///
/// Accepts `cursor`, `key`, `is_big_endian`, and mutable `state`. Records `vocab_size` for
/// `tokenizer.ggml.tokens`, retains up to 32 short lowercase tags from small
/// `general.tags` arrays, and discards all other arrays using provable-window bounded reads.
/// Returns `Ok(())` or [`ModelReaderError`] on invalid types, nesting, bounds, or caps.
fn read_array_kv<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    key: &str,
    is_big_endian: bool,
    state: &mut GgufKvState,
) -> Result<(), ModelReaderError> {
    let elem_type = read_u32_endian(cursor, is_big_endian)?;
    let len = read_u64_endian(cursor, is_big_endian)?;

    if key == "tokenizer.ggml.tokens" && elem_type == GGUF_TYPE_STRING {
        if len > 0 {
            state.vocab_size = Some(len);
        }
        return discard_string_array_elements(cursor, len, is_big_endian);
    }

    if key == "general.tags" && elem_type == GGUF_TYPE_STRING && len <= GGUF_MAX_SMALL_STR_ARRAY_LEN
    {
        return read_tags_array(cursor, len, is_big_endian, state);
    }

    discard_array_elements(cursor, elem_type, len, is_big_endian, 0)
}

/// Reads up to 32 short lowercase tags from `general.tags` and discards any trailing entries.
///
/// Accepts `cursor`, element count `len` (`<= 256`), `is_big_endian`, and mutable `state`.
/// Retains each tag up to `64 B` (lowercased and trimmed) and discards entries past
/// index 31 without heap allocation. Returns `Ok(())` or [`ModelReaderError`].
fn read_tags_array<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    len: u64,
    is_big_endian: bool,
    state: &mut GgufKvState,
) -> Result<(), ModelReaderError> {
    validate_array_min_bytes(cursor, len, 8)?;
    for idx in 0..len {
        let str_len = read_u64_endian(cursor, is_big_endian)?;
        if (idx as usize) < GGUF_MAX_TAGS && state.tags.len() < GGUF_MAX_TAGS {
            let tag = read_bounded_utf8_string(cursor, str_len, GGUF_MAX_TAG_LEN)?;
            let normalized = tag.trim().to_ascii_lowercase();
            if !normalized.is_empty() {
                state.tags.push(normalized);
            }
        } else {
            cursor
                .discard_metadata_exact(str_len)
                .map_err(map_io_error)?;
        }
    }
    Ok(())
}

/// Discards `len` GGUF string elements using a provable-window 64 KiB buffer with zero overshoot.
///
/// Accepts `cursor`, element count `len`, and `is_big_endian`. Maintains the invariant that
/// buffered bytes never exceed `rem * 8` (the provable minimum byte footprint of the `rem`
/// remaining string length prefixes), so refills batch up to 64 KiB per underlying `read()`
/// while strictly guaranteeing zero bytes are ever read past the end of the array or into
/// tensor weight payloads. Charges all bytes against `GGUF_MAX_READ_BYTES` with `0` OS seeks.
/// Returns `Ok(())` or [`ModelReaderError`] on bounds, cap, EOF, or I/O failure.
fn discard_string_array_elements<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    len: u64,
    is_big_endian: bool,
) -> Result<(), ModelReaderError> {
    if len == 0 {
        return Ok(());
    }
    validate_array_min_bytes(cursor, len, 8)?;

    let buf_cap = usize::try_from(len.saturating_mul(16))
        .unwrap_or(GGUF_STRING_ARRAY_BUF_BYTES)
        .clamp(8, GGUF_STRING_ARRAY_BUF_BYTES);
    let mut buf = vec![0u8; buf_cap];
    let mut buf_pos: usize = 0;
    let mut buf_len: usize = 0;
    let mut rem: u64 = len;

    while rem > 0 {
        let avail = buf_len - buf_pos;
        if avail < 8 {
            if avail > 0 && buf_pos > 0 {
                buf.copy_within(buf_pos..buf_len, 0);
            }
            buf_pos = 0;
            buf_len = avail;

            let provable_min = rem.saturating_mul(8).saturating_sub(buf_len as u64);
            let need_min = (8 - buf_len) as u64;
            let rem_budget = GGUF_MAX_READ_BYTES.saturating_sub(cursor.bytes_examined());
            let rem_file = cursor.remaining_in_limit();
            let max_safe = provable_min.min(rem_budget).min(rem_file);
            let to_read = if max_safe < need_min {
                need_min as usize
            } else {
                (buf.len() - buf_len).min(usize::try_from(max_safe).unwrap_or(buf.len()))
            };

            cursor
                .read_exact(&mut buf[buf_len..buf_len + to_read])
                .map_err(map_io_error)?;
            buf_len += to_read;
        }

        let len_bytes: [u8; 8] = [
            buf[buf_pos],
            buf[buf_pos + 1],
            buf[buf_pos + 2],
            buf[buf_pos + 3],
            buf[buf_pos + 4],
            buf[buf_pos + 5],
            buf[buf_pos + 6],
            buf[buf_pos + 7],
        ];
        buf_pos += 8;
        rem -= 1;

        let str_len = decode_u64_endian(len_bytes, is_big_endian);
        let body_avail = (buf_len - buf_pos) as u64;
        if str_len <= body_avail {
            buf_pos += str_len as usize;
        } else {
            buf_pos = 0;
            buf_len = 0;
            let tail = str_len - body_avail;
            cursor.discard_metadata_exact(tail).map_err(map_io_error)?;
        }
    }

    debug_assert_eq!(buf_pos, buf_len);
    Ok(())
}

/// Discards all elements of a GGUF array of `elem_type` and length `len` up to depth `8`.
///
/// Accepts `cursor`, element discriminant `elem_type`, count `len`, `is_big_endian`, and
/// current nesting `depth`. Fixed-width primitive arrays are discarded in one bounded call;
/// string and nested array elements are walked sequentially with zero heap allocations.
/// Returns `Ok(())` or [`ModelReaderError`] on excessive nesting, unknown types, bounds, or caps.
fn discard_array_elements<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    elem_type: u32,
    len: u64,
    is_big_endian: bool,
    depth: usize,
) -> Result<(), ModelReaderError> {
    if depth >= GGUF_MAX_ARRAY_DEPTH {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!("GGUF array nesting exceeds maximum depth {GGUF_MAX_ARRAY_DEPTH}"),
        ));
    }
    if let Some(elem_size) = fixed_scalar_byte_size(elem_type) {
        let total = len.checked_mul(elem_size).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF primitive array byte size overflowed u64",
            )
        })?;
        return cursor.discard_metadata_exact(total).map_err(map_io_error);
    }

    match elem_type {
        GGUF_TYPE_STRING => discard_string_array_elements(cursor, len, is_big_endian),
        GGUF_TYPE_ARRAY => {
            validate_array_min_bytes(cursor, len, 12)?;
            for _ in 0..len {
                let nested_type = read_u32_endian(cursor, is_big_endian)?;
                let nested_len = read_u64_endian(cursor, is_big_endian)?;
                discard_array_elements(cursor, nested_type, nested_len, is_big_endian, depth + 1)?;
            }
            Ok(())
        }
        _ => Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!("unsupported GGUF array element type {elem_type}"),
        )),
    }
}

/// Validates that `len * min_elem_bytes` cannot overflow, exceed remaining file bytes, or exceed the read cap.
///
/// Accepts `cursor`, array count `len`, and minimum wire bytes per element `min_elem_bytes`.
/// Returns `Ok(())` when the minimum footprint fits within both remaining file length and
/// remaining metadata byte budget, or a typed [`ModelReaderError`] before looping.
fn validate_array_min_bytes<R>(
    cursor: &BoundedSeekCursor<R>,
    len: u64,
    min_elem_bytes: u64,
) -> Result<(), ModelReaderError> {
    let min_total = len.checked_mul(min_elem_bytes).ok_or_else(|| {
        ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF array length overflowed minimum byte calculation",
        )
    })?;
    if min_total > cursor.remaining_in_limit() {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF array minimum byte length exceeds remaining file size",
        ));
    }
    let remaining_budget = GGUF_MAX_READ_BYTES.saturating_sub(cursor.bytes_examined());
    if min_total > remaining_budget {
        return Err(ModelReaderError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF metadata byte cap ({GGUF_MAX_READ_BYTES} bytes) exceeded"),
        ));
    }
    Ok(())
}

/// Returns the fixed wire byte size for primitive GGUF scalar types, or `None` for strings/arrays.
///
/// Accepts a GGUF metadata type discriminant. Returns `Some(1 | 2 | 4 | 8)` for primitive
/// scalars or `None` for variable-length/unknown types. Performs no I/O and cannot fail.
fn fixed_scalar_byte_size(value_type: u32) -> Option<u64> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

/// Maps a GGUF `general.file_type` enum ID (`llama.h` `enum llama_ftype`) to `(canonical_label, is_quantized)`.
///
/// Accepts `file_type`. Returns `Some((label, quantized))` for recognized llama.cpp
/// `llama_ftype` IDs (through `42 = F8_E4M3`), or `None` for unrecognized, deprecated, or
/// sentinel IDs (such as `1024 = LLAMA_FTYPE_GUESSED`). Performs no I/O and cannot fail.
pub(crate) fn gguf_file_type_info(file_type: u32) -> Option<(&'static str, bool)> {
    match file_type {
        0 => Some(("F32", false)),
        1 => Some(("F16", false)),
        2 => Some(("Q4_0", true)),
        3 => Some(("Q4_1", true)),
        7 => Some(("Q8_0", true)),
        8 => Some(("Q5_0", true)),
        9 => Some(("Q5_1", true)),
        10 => Some(("Q2_K", true)),
        11 => Some(("Q3_K_S", true)),
        12 => Some(("Q3_K_M", true)),
        13 => Some(("Q3_K_L", true)),
        14 => Some(("Q4_K_S", true)),
        15 => Some(("Q4_K_M", true)),
        16 => Some(("Q5_K_S", true)),
        17 => Some(("Q5_K_M", true)),
        18 => Some(("Q6_K", true)),
        19 => Some(("IQ2_XXS", true)),
        20 => Some(("IQ2_XS", true)),
        21 => Some(("Q2_K_S", true)),
        22 => Some(("IQ3_XS", true)),
        23 => Some(("IQ3_XXS", true)),
        24 => Some(("IQ1_S", true)),
        25 => Some(("IQ4_NL", true)),
        26 => Some(("IQ3_S", true)),
        27 => Some(("IQ3_M", true)),
        28 => Some(("IQ2_S", true)),
        29 => Some(("IQ2_M", true)),
        30 => Some(("IQ4_XS", true)),
        31 => Some(("IQ1_M", true)),
        32 => Some(("BF16", false)),
        36 => Some(("TQ1_0", true)),
        37 => Some(("TQ2_0", true)),
        38 => Some(("MXFP4_MOE", true)),
        39 => Some(("NVFP4", true)),
        40 => Some(("Q1_0", true)),
        41 => Some(("Q2_0", true)),
        42 => Some(("F8_E4M3", true)),
        _ => None,
    }
}

/// Maps a GGUF tensor `ggml_type` enum ID (`ggml.h` `GGML_TYPE_COUNT = 44`) to [`GgmlTypeInfo`].
///
/// Accepts `ggml_type`. Carries exact upstream `GGML_QUANT_SIZES` `(blck_size, type_size)`
/// for all active types (`0..=43`), rejects removed/invalid IDs (`4, 5, 31, 32, 33, 36, 37, 38`,
/// where `blck_size == 0` in `ggml.c`) and corrupt IDs (`> 255`) by returning `None`, and
/// labels unknown future IDs in `44..=255` as `GGML_TYPE_<id>` with `quant_size: None`.
/// Performs no I/O and cannot fail.
fn ggml_type_info(ggml_type: u32) -> Option<GgmlTypeInfo> {
    if matches!(ggml_type, 4 | 5 | 31 | 32 | 33 | 36 | 37 | 38) {
        return None;
    }
    let known = match ggml_type {
        0 => Some(("F32", false, (1, 4))),
        1 => Some(("F16", false, (1, 2))),
        2 => Some(("Q4_0", true, (32, 18))),
        3 => Some(("Q4_1", true, (32, 20))),
        6 => Some(("Q5_0", true, (32, 22))),
        7 => Some(("Q5_1", true, (32, 24))),
        8 => Some(("Q8_0", true, (32, 34))),
        9 => Some(("Q8_1", true, (32, 36))),
        10 => Some(("Q2_K", true, (256, 84))),
        11 => Some(("Q3_K", true, (256, 110))),
        12 => Some(("Q4_K", true, (256, 144))),
        13 => Some(("Q5_K", true, (256, 176))),
        14 => Some(("Q6_K", true, (256, 210))),
        15 => Some(("Q8_K", true, (256, 292))),
        16 => Some(("IQ2_XXS", true, (256, 66))),
        17 => Some(("IQ2_XS", true, (256, 74))),
        18 => Some(("IQ3_XXS", true, (256, 98))),
        19 => Some(("IQ1_S", true, (256, 50))),
        20 => Some(("IQ4_NL", true, (32, 18))),
        21 => Some(("IQ3_S", true, (256, 110))),
        22 => Some(("IQ2_S", true, (256, 82))),
        23 => Some(("IQ4_XS", true, (256, 136))),
        24 => Some(("I8", false, (1, 1))),
        25 => Some(("I16", false, (1, 2))),
        26 => Some(("I32", false, (1, 4))),
        27 => Some(("I64", false, (1, 8))),
        28 => Some(("F64", false, (1, 8))),
        29 => Some(("IQ1_M", true, (256, 56))),
        30 => Some(("BF16", false, (1, 2))),
        34 => Some(("TQ1_0", true, (256, 54))),
        35 => Some(("TQ2_0", true, (256, 66))),
        39 => Some(("MXFP4", true, (32, 17))),
        40 => Some(("NVFP4", true, (64, 36))),
        41 => Some(("Q1_0", true, (128, 18))),
        42 => Some(("Q2_0", true, (64, 18))),
        43 => Some(("F8_E4M3", true, (1, 1))),
        _ => None,
    };
    if let Some((label, is_quantized, quant_size)) = known {
        return Some(GgmlTypeInfo {
            label: Cow::Borrowed(label),
            is_quantized,
            quant_size: Some(quant_size),
        });
    }
    if ggml_type <= GGUF_MAX_GGML_TYPE_ID {
        return Some(GgmlTypeInfo {
            label: Cow::Owned(format!("GGML_TYPE_{ggml_type}")),
            is_quantized: false,
            quant_size: None,
        });
    }
    None
}

/// Validates GGUF split metadata and resolves 0-based `split.no` into 1-based [`ModelShard`].
///
/// Accepts optional `split_no` (0-based) and `split_count` (total shards).
/// Returns `Ok(Some(ModelShard))` when `split_count > 1`, `Ok(None)` for unsharded files,
/// or `model_header_malformed` when `split.count == 0`, `split.no >= split.count`, or
/// `split.no` is missing for a multi-shard checkpoint. Performs no I/O.
fn resolve_split_shard(
    split_no: Option<u32>,
    split_count: Option<u32>,
) -> Result<Option<ModelShard>, ModelReaderError> {
    match (split_no, split_count) {
        (None, None) => Ok(None),
        (_, Some(0)) => Err(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF split.count must be at least 1",
        )),
        (Some(no), Some(1)) => {
            if no >= 1 {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.no must be less than split.count",
                ));
            }
            Ok(None)
        }
        (None, Some(1)) => Ok(None),
        (Some(no), Some(count)) => {
            if no >= count {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.no must be less than split.count",
                ));
            }
            Ok(Some(ModelShard {
                index: no.saturating_add(1),
                count,
                complete: false,
            }))
        }
        (None, Some(_)) => Err(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF multi-shard header missing split.no",
        )),
        (Some(no), None) => {
            if no > 0 {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF non-zero split.no without split.count",
                ));
            }
            Ok(None)
        }
    }
}

/// Synthesizes canonical [`ModelMetadata`] and [`ModelEmbeddedDescription`] from parsed GGUF state.
///
/// Accepts `version`, `tensor_count`, `parameter_count`, `dtypes`, `any_quantized_tensor`,
/// and collected `kv_state`. Validates split-shard invariants, resolves `<arch>.context_length`,
/// applies task/modality/capability hints, canonicalizes un-truncated HF URLs via the shared
/// companion validator, and populates `sources` with [`ModelFactSource::BinaryHeader`]. Returns
/// `(model, description)` or [`ModelReaderError`].
fn finalize_gguf_metadata(
    version: u32,
    tensor_count: u64,
    parameter_count: u64,
    dtypes: BTreeMap<String, u64>,
    any_quantized_tensor: bool,
    kv: GgufKvState,
) -> Result<(ModelMetadata, ModelEmbeddedDescription), ModelReaderError> {
    let mut model = ModelMetadata::new(ModelFormatKind::Gguf);
    model.format_version = Some(format!("v{version}"));
    model
        .sources
        .insert("format_version".to_string(), ModelFactSource::BinaryHeader);

    if let Some(arch) = kv.architecture.clone() {
        model.architecture = Some(arch);
        model
            .sources
            .insert("architecture".to_string(), ModelFactSource::BinaryHeader);
    }

    let context_length = match &model.architecture {
        Some(arch) => kv
            .context_candidates
            .iter()
            .find(|(prefix, _)| prefix == arch)
            .map(|(_, val)| *val),
        None if kv.context_candidates.len() == 1 => Some(kv.context_candidates[0].1),
        None => None,
    };
    if let Some(ctx) = context_length {
        model.context_length = Some(ctx);
        model
            .sources
            .insert("context_length".to_string(), ModelFactSource::BinaryHeader);
    }

    if let Some(vocab) = kv.vocab_size {
        model.vocab_size = Some(vocab);
        model
            .sources
            .insert("vocab_size".to_string(), ModelFactSource::BinaryHeader);
    }

    if let Some(license) = kv.license.or(kv.license_name) {
        model.license = Some(license);
        model
            .sources
            .insert("license".to_string(), ModelFactSource::BinaryHeader);
    }

    if let Some(base_model) = kv.base_model_repo_url.or(kv.base_model_name) {
        model.base_model = Some(base_model);
        model
            .sources
            .insert("base_model".to_string(), ModelFactSource::BinaryHeader);
    }

    let hf_repo = kv
        .repo_url
        .as_deref()
        .and_then(canonicalize_hf_repo_url)
        .or_else(|| kv.source_url.as_deref().and_then(canonicalize_hf_repo_url));
    if let Some(url) = hf_repo {
        model.huggingface_repo = Some(url);
        model.sources.insert(
            "huggingface_repo".to_string(),
            ModelFactSource::BinaryHeader,
        );
    }

    if let Some(shard) = resolve_split_shard(kv.split_no, kv.split_count)? {
        model.shard = Some(shard);
        model
            .sources
            .insert("shard".to_string(), ModelFactSource::BinaryHeader);
    }

    let mut capabilities: Vec<String> = Vec::new();
    let mut input_modalities: Vec<String> = Vec::new();
    let mut output_modalities: Vec<String> = Vec::new();

    if let Some(file_type) = kv.file_type
        && let Some((label, is_quant)) = gguf_file_type_info(file_type)
    {
        model.quantization = Some(label.to_string());
        model
            .sources
            .insert("quantization".to_string(), ModelFactSource::BinaryHeader);
        if is_quant {
            capabilities.push("quantized".to_string());
        }
    }
    if any_quantized_tensor {
        capabilities.push("quantized".to_string());
    }

    if kv.general_type.as_deref() == Some("adapter") {
        model.task = Some("adapter".to_string());
        capabilities.push("lora_adapter".to_string());
    }

    let is_clip_arch = matches!(model.architecture.as_deref(), Some("clip") | Some("mmproj"));
    if kv.has_vision_encoder == Some(true) {
        model.task = Some("projector".to_string());
        capabilities.push("vision_projector".to_string());
        input_modalities.push("image".to_string());
        output_modalities.push("embedding".to_string());
    }
    if kv.has_audio_encoder == Some(true) {
        model.task = Some("projector".to_string());
        input_modalities.push("audio".to_string());
        output_modalities.push("embedding".to_string());
    }
    if is_clip_arch {
        model.task = Some("projector".to_string());
        if kv.has_vision_encoder.is_none() && kv.has_audio_encoder.is_none() {
            capabilities.push("vision_projector".to_string());
            input_modalities.push("image".to_string());
            output_modalities.push("embedding".to_string());
        }
    }

    if kv.chat_template_tool_use {
        capabilities.push("tool_use".to_string());
    }

    for tag in &kv.tags {
        match tag.as_str() {
            "reasoning" | "thinking" => capabilities.push("reasoning".to_string()),
            "tool" | "tools" | "tool-use" | "tool_use" | "function-calling" => {
                capabilities.push("tool_use".to_string());
            }
            "lora" | "adapter" => capabilities.push("lora_adapter".to_string()),
            "embedding" | "embeddings" | "feature-extraction" | "sentence-similarity" => {
                if model.task.is_none() {
                    model.task = Some("feature_extraction".to_string());
                }
                input_modalities.push("text".to_string());
                output_modalities.push("embedding".to_string());
            }
            "reranker" | "reranking" | "text-ranking" => {
                if model.task.is_none() {
                    model.task = Some("reranking".to_string());
                }
                input_modalities.push("text".to_string());
            }
            _ => {}
        }
    }

    if model.task.is_some() {
        model
            .sources
            .insert("task".to_string(), ModelFactSource::BinaryHeader);
    }

    capabilities.sort();
    capabilities.dedup();
    if !capabilities.is_empty() {
        model.capabilities = capabilities;
        model
            .sources
            .insert("capabilities".to_string(), ModelFactSource::BinaryHeader);
    }

    input_modalities.sort();
    input_modalities.dedup();
    output_modalities.sort();
    output_modalities.dedup();
    if !input_modalities.is_empty() || !output_modalities.is_empty() {
        model.modalities = Some(ModelModalities {
            inputs: input_modalities,
            outputs: output_modalities,
        });
        model
            .sources
            .insert("modalities".to_string(), ModelFactSource::BinaryHeader);
    }

    if tensor_count > 0 {
        model.parameter_count = Some(parameter_count);
        model
            .sources
            .insert("parameter_count".to_string(), ModelFactSource::BinaryHeader);
    }
    if !dtypes.is_empty() {
        model.dtypes = dtypes;
        model
            .sources
            .insert("dtypes".to_string(), ModelFactSource::BinaryHeader);
    }

    let mut authors = Vec::new();
    if let Some(author) = kv.author {
        authors.push(author);
    }
    if let Some(org) = kv.organization
        && !authors.contains(&org)
    {
        authors.push(org);
    }

    let description = ModelEmbeddedDescription {
        title: kv.title,
        authors,
        producer: kv.quantized_by,
    };

    Ok((model, description))
}

/// Maximum distinct architecture prefixes buffered while scanning GGUF geometry KVs.
const GGUF_MAX_ARCH_PREFIXES: usize = 16;
/// Maximum per-layer array length retained for geometry pattern/head-count vectors.
const GGUF_MAX_LAYER_ARRAY_LEN: u64 = 1_024;

/// Internal control-flow error separating clean `Prefix` truncation from hard header errors.
enum GeomScanErr {
    Truncated,
    Fatal(ModelReaderError),
}

impl From<ModelReaderError> for GeomScanErr {
    /// Wraps a fatal [`ModelReaderError`] as [`GeomScanErr::Fatal`].
    ///
    /// Accepts `err`. Returns [`GeomScanErr::Fatal`]. Performs no I/O and cannot fail.
    fn from(err: ModelReaderError) -> Self {
        Self::Fatal(err)
    }
}

/// Prefix-aware bounded cursor wrapper separating available `prefix_len` from true `object_len`.
struct GeomCursor<R> {
    cursor: BoundedSeekCursor<R>,
    object_len: u64,
    is_prefix: bool,
    is_big_endian: bool,
}

impl<R> GeomCursor<R> {
    /// Checks that `needed` bytes fit within `object_len` and `GGUF_MAX_READ_BYTES` before testing `prefix_len`.
    ///
    /// Accepts `&self` and byte count `needed`. Returns `Ok(())` when `needed` bytes are readable
    /// inside the active cursor limit, `Err(GeomScanErr::Truncated)` when `is_prefix` and the field
    /// is plausible within `object_len` and `GGUF_MAX_READ_BYTES` but crosses `prefix_len`, or
    /// `Err(GeomScanErr::Fatal)` on overflow, impossible length (`> object_len`), or cap violation.
    fn ensure_bytes(&self, needed: u64) -> Result<(), GeomScanErr> {
        let end = self.cursor.position().checked_add(needed).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF header extends past end of file",
            ))
        })?;
        if end > self.object_len {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF header extends past end of file",
            )));
        }
        let next_bytes = self
            .cursor
            .bytes_examined()
            .checked_add(needed)
            .ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_cap_exceeded",
                    format!("GGUF metadata byte cap ({GGUF_MAX_READ_BYTES} bytes) exceeded"),
                ))
            })?;
        if next_bytes > GGUF_MAX_READ_BYTES {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_cap_exceeded",
                format!("GGUF metadata byte cap ({GGUF_MAX_READ_BYTES} bytes) exceeded"),
            )));
        }
        if needed > self.cursor.remaining_in_limit() {
            if self.is_prefix {
                return Err(GeomScanErr::Truncated);
            }
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF header extends past end of file",
            )));
        }
        Ok(())
    }

    /// Validates that `len * min_elem_bytes` fits within `object_len` and `GGUF_MAX_READ_BYTES`.
    ///
    /// Accepts `&self`, array count `len`, and minimum wire bytes per element `min_elem_bytes`.
    /// Returns `Ok(min_total)` when plausible inside `object_len` and remaining byte budget (even
    /// if `min_total` exceeds `prefix_len`), or `Err(GeomScanErr::Fatal)` on overflow, impossible
    /// length, or cap exhaustion. Performs no I/O.
    fn validate_array_min_in_object(
        &self,
        len: u64,
        min_elem_bytes: u64,
    ) -> Result<u64, GeomScanErr> {
        let min_total = len.checked_mul(min_elem_bytes).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF array length overflowed minimum byte calculation",
            ))
        })?;
        let end = self
            .cursor
            .position()
            .checked_add(min_total)
            .ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF array minimum byte length exceeds remaining file size",
                ))
            })?;
        if end > self.object_len {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF array minimum byte length exceeds remaining file size",
            )));
        }
        let remaining_budget = GGUF_MAX_READ_BYTES.saturating_sub(self.cursor.bytes_examined());
        if min_total > remaining_budget {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_cap_exceeded",
                format!("GGUF metadata byte cap ({GGUF_MAX_READ_BYTES} bytes) exceeded"),
            )));
        }
        Ok(min_total)
    }
}

impl<R: Read + Seek> GeomCursor<R> {
    /// Reads exactly `buf.len()` bytes with prefix-truncation awareness and zero read-ahead.
    ///
    /// Accepts `&mut self` and destination `buf`. Returns `Ok(())`, `Err(GeomScanErr::Truncated)`
    /// in `Prefix` mode when crossing `prefix_len`, or `Err(GeomScanErr::Fatal)` on error.
    fn read_exact_geom(&mut self, buf: &mut [u8]) -> Result<(), GeomScanErr> {
        self.ensure_bytes(buf.len() as u64)?;
        self.cursor
            .read_exact(buf)
            .map_err(|err| GeomScanErr::Fatal(map_io_error(err)))
    }

    /// Discards exactly `len` metadata bytes with prefix-truncation awareness and zero read-ahead.
    ///
    /// Accepts `&mut self` and byte length `len`. Returns `Ok(())`, `Err(GeomScanErr::Truncated)`,
    /// or `Err(GeomScanErr::Fatal)`.
    fn discard_exact_geom(&mut self, len: u64) -> Result<(), GeomScanErr> {
        self.ensure_bytes(len)?;
        self.cursor
            .discard_metadata_exact(len)
            .map_err(|err| GeomScanErr::Fatal(map_io_error(err)))
    }

    /// Reads one `u8` with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(u8)` or [`GeomScanErr`].
    fn read_u8_geom(&mut self) -> Result<u8, GeomScanErr> {
        self.ensure_bytes(1)?;
        self.cursor
            .read_u8()
            .map_err(|err| GeomScanErr::Fatal(map_io_error(err)))
    }

    /// Reads one `u16` in stream endianness with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(u16)` or [`GeomScanErr`].
    fn read_u16_geom(&mut self) -> Result<u16, GeomScanErr> {
        let mut b = [0u8; 2];
        self.read_exact_geom(&mut b)?;
        Ok(if self.is_big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    /// Reads one `i16` in stream endianness with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(i16)` or [`GeomScanErr`].
    fn read_i16_geom(&mut self) -> Result<i16, GeomScanErr> {
        let mut b = [0u8; 2];
        self.read_exact_geom(&mut b)?;
        Ok(if self.is_big_endian {
            i16::from_be_bytes(b)
        } else {
            i16::from_le_bytes(b)
        })
    }

    /// Reads one `u32` in stream endianness with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(u32)` or [`GeomScanErr`].
    fn read_u32_geom(&mut self) -> Result<u32, GeomScanErr> {
        let mut b = [0u8; 4];
        self.read_exact_geom(&mut b)?;
        Ok(if self.is_big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    /// Reads one `u64` in stream endianness with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(u64)` or [`GeomScanErr`].
    fn read_u64_geom(&mut self) -> Result<u64, GeomScanErr> {
        let mut b = [0u8; 8];
        self.read_exact_geom(&mut b)?;
        Ok(decode_u64_endian(b, self.is_big_endian))
    }

    /// Reads one `f32` in stream endianness widened to `f64` with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(f64)` or [`GeomScanErr`].
    fn read_f32_geom(&mut self) -> Result<f64, GeomScanErr> {
        let mut b = [0u8; 4];
        self.read_exact_geom(&mut b)?;
        let val = if self.is_big_endian {
            f32::from_be_bytes(b)
        } else {
            f32::from_le_bytes(b)
        };
        Ok(f64::from(val))
    }

    /// Reads one `f64` in stream endianness with prefix-truncation awareness.
    ///
    /// Accepts `&mut self`. Returns `Ok(f64)` or [`GeomScanErr`].
    fn read_f64_geom(&mut self) -> Result<f64, GeomScanErr> {
        let mut b = [0u8; 8];
        self.read_exact_geom(&mut b)?;
        Ok(if self.is_big_endian {
            f64::from_be_bytes(b)
        } else {
            f64::from_le_bytes(b)
        })
    }

    /// Reads one GGUF boolean byte, rejecting bytes outside `{0, 1}`.
    ///
    /// Accepts `&mut self`. Returns `Ok(bool)` or [`GeomScanErr`].
    fn read_bool_geom(&mut self) -> Result<bool, GeomScanErr> {
        match self.read_u8_geom()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                format!("invalid GGUF bool byte {other}"),
            ))),
        }
    }

    /// Reads one GGUF integer scalar (`UINT8`..`INT64`) widened to `i128`.
    ///
    /// Accepts `&mut self` and integer `value_type`. Returns `Ok(i128)` or [`GeomScanErr`].
    fn read_int_geom(&mut self, value_type: u32) -> Result<i128, GeomScanErr> {
        match value_type {
            GGUF_TYPE_UINT8 => Ok(i128::from(self.read_u8_geom()?)),
            GGUF_TYPE_INT8 => Ok(i128::from(self.read_u8_geom()? as i8)),
            GGUF_TYPE_UINT16 => Ok(i128::from(self.read_u16_geom()?)),
            GGUF_TYPE_INT16 => Ok(i128::from(self.read_i16_geom()?)),
            GGUF_TYPE_UINT32 => Ok(i128::from(self.read_u32_geom()?)),
            GGUF_TYPE_INT32 => Ok(i128::from(self.read_u32_geom()? as i32)),
            GGUF_TYPE_UINT64 => Ok(i128::from(self.read_u64_geom()?)),
            GGUF_TYPE_INT64 => Ok(i128::from(self.read_u64_geom()? as i64)),
            _ => Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                format!("expected GGUF integer value type, got {value_type}"),
            ))),
        }
    }
}

/// Architecture-scoped geometry fields buffered per `<prefix>` for key-order independence.
#[derive(Debug, Default)]
struct ArchGeometryBucket {
    block_count: Option<u64>,
    embedding_length: Option<u64>,
    context_length: Option<u64>,
    feed_forward_length: Option<u64>,
    expert_count: Option<u64>,
    expert_used_count: Option<u64>,
    expert_shared_count: Option<u64>,
    expert_feed_forward_length: Option<u64>,
    expert_shared_feed_forward_length: Option<u64>,
    attention_head_count: Option<u64>,
    attention_head_count_kv: Option<u64>,
    attention_head_count_kv_per_layer: Option<Vec<u64>>,
    attention_key_length: Option<u64>,
    attention_value_length: Option<u64>,
    attention_sliding_window: Option<u64>,
    attention_sliding_window_pattern: Option<Vec<u64>>,
    attention_kv_lora_rank: Option<u64>,
    attention_key_length_mla: Option<u64>,
    attention_value_length_mla: Option<u64>,
    rope_dimension_count: Option<u64>,
    rope_scaling_type: Option<String>,
    rope_scaling_factor: Option<f64>,
    rope_original_context_length: Option<u64>,
    ssm_inner_size: Option<u64>,
    ssm_state_size: Option<u64>,
    ssm_conv_kernel: Option<u64>,
    ssm_group_count: Option<u64>,
    ssm_time_step_rank: Option<u64>,
    ssm_layer_pattern: Option<Vec<u64>>,
    full_attention_interval: Option<u64>,
}

/// Accumulated global and per-architecture geometry KV state collected while streaming GGUF KVs.
#[derive(Debug, Default)]
struct GeomKvState {
    architecture: Option<String>,
    name: Option<String>,
    file_type: Option<u32>,
    alignment: Option<u32>,
    base_model_repo_url: Option<String>,
    split_no: Option<u32>,
    split_count: Option<u32>,
    split_tensors_count: Option<u64>,
    vocab_size: Option<u64>,
    chat_template_has_thinking: bool,
    arch_buckets: BTreeMap<String, ArchGeometryBucket>,
}

impl GeomKvState {
    /// Returns a mutable reference to the bucket for `prefix` if already present or under cap.
    ///
    /// Accepts `&mut self` and raw architecture `prefix`. Normalizes `prefix` to lowercase and
    /// caps distinct prefixes at [`GGUF_MAX_ARCH_PREFIXES`]. Returns `Option<&mut ArchGeometryBucket>`.
    /// Performs no I/O and cannot fail.
    fn bucket_mut(&mut self, prefix: &str) -> Option<&mut ArchGeometryBucket> {
        let lower = prefix.to_ascii_lowercase();
        if !self.arch_buckets.contains_key(&lower)
            && self.arch_buckets.len() >= GGUF_MAX_ARCH_PREFIXES
        {
            return None;
        }
        Some(self.arch_buckets.entry(lower).or_default())
    }

    /// Finalizes collected KV facts into a [`GgufGeometryFacts`], matching `<arch>.*` keys after scan.
    ///
    /// Accepts `self` and GGUF format `version`. Selects the bucket matching `general.architecture`
    /// (or the sole observed bucket when `general.architecture` was absent or truncated). Returns
    /// [`GgufGeometryFacts`]. Performs no I/O and cannot fail.
    fn into_facts(mut self, version: u32) -> GgufGeometryFacts {
        let chosen_bucket = match &self.architecture {
            Some(arch) => self.arch_buckets.remove(arch),
            None if self.arch_buckets.len() == 1 => self.arch_buckets.into_values().next(),
            None => None,
        }
        .unwrap_or_default();

        GgufGeometryFacts {
            version,
            architecture: self.architecture,
            name: self.name,
            file_type: self.file_type,
            alignment: self.alignment.unwrap_or(GGUF_DEFAULT_ALIGNMENT),
            base_model_repo_url: self.base_model_repo_url,
            split_no: self.split_no,
            split_count: self.split_count,
            split_tensors_count: self.split_tensors_count,
            vocab_size: self.vocab_size,
            chat_template_has_thinking: self.chat_template_has_thinking,
            block_count: chosen_bucket.block_count,
            embedding_length: chosen_bucket.embedding_length,
            context_length: chosen_bucket.context_length,
            feed_forward_length: chosen_bucket.feed_forward_length,
            expert_count: chosen_bucket.expert_count,
            expert_used_count: chosen_bucket.expert_used_count,
            expert_shared_count: chosen_bucket.expert_shared_count,
            expert_feed_forward_length: chosen_bucket.expert_feed_forward_length,
            expert_shared_feed_forward_length: chosen_bucket.expert_shared_feed_forward_length,
            attention_head_count: chosen_bucket.attention_head_count,
            attention_head_count_kv: chosen_bucket.attention_head_count_kv,
            attention_head_count_kv_per_layer: chosen_bucket.attention_head_count_kv_per_layer,
            attention_key_length: chosen_bucket.attention_key_length,
            attention_value_length: chosen_bucket.attention_value_length,
            attention_sliding_window: chosen_bucket.attention_sliding_window,
            attention_sliding_window_pattern: chosen_bucket.attention_sliding_window_pattern,
            attention_kv_lora_rank: chosen_bucket.attention_kv_lora_rank,
            attention_key_length_mla: chosen_bucket.attention_key_length_mla,
            attention_value_length_mla: chosen_bucket.attention_value_length_mla,
            rope_dimension_count: chosen_bucket.rope_dimension_count,
            rope_scaling_type: chosen_bucket.rope_scaling_type,
            rope_scaling_factor: chosen_bucket.rope_scaling_factor,
            rope_original_context_length: chosen_bucket.rope_original_context_length,
            ssm_inner_size: chosen_bucket.ssm_inner_size,
            ssm_state_size: chosen_bucket.ssm_state_size,
            ssm_conv_kernel: chosen_bucket.ssm_conv_kernel,
            ssm_group_count: chosen_bucket.ssm_group_count,
            ssm_time_step_rank: chosen_bucket.ssm_time_step_rank,
            ssm_layer_pattern: chosen_bucket.ssm_layer_pattern,
            full_attention_interval: chosen_bucket.full_attention_interval,
        }
    }
}

/// Parses GGUF v2/v3 geometry KV facts and optional tensor inventory in `FullFile` or `Prefix` mode.
///
/// Accepts any seekable `reader` positioned at offset `0` and [`GgufReadMode`]. Reuses
/// [`BoundedSeekCursor`] (`64 MiB` byte cap, `4,096` seeks, `65,536` KVs, `262,144` tensors),
/// stops strictly at `dir_end` with zero weight-payload reads, and cleanly reports
/// [`GgufScanCoverage::TruncatedKv`] or [`GgufScanCoverage::TruncatedTensorDirectory`] in
/// `Prefix` mode while rejecting corrupt magic, invalid types, impossible lengths (`> object_len`),
/// invalid UTF-8, or cap violations with [`ModelReadError`].
pub(crate) fn parse_gguf_geometry<R: Read + Seek>(
    reader: R,
    mode: GgufReadMode,
) -> Result<GgufGeometryRead, ModelReadError> {
    let (readable_len, object_len, is_prefix) = match mode {
        GgufReadMode::FullFile { file_len } => (file_len, file_len, false),
        GgufReadMode::Prefix {
            prefix_len,
            object_len,
        } => {
            if prefix_len > object_len {
                return Err(ModelReadError::fatal(
                    "model_header_malformed",
                    "GGUF prefix_len exceeds object_len",
                ));
            }
            (prefix_len, object_len, true)
        }
    };

    let mut cursor =
        BoundedSeekCursor::new(reader, readable_len, GGUF_MAX_READ_BYTES, GGUF_MAX_SEEKS);
    if object_len < 8 || readable_len < 8 {
        return Err(ModelReadError::fatal(
            "model_header_malformed",
            "GGUF header is shorter than 8-byte magic and version prefix",
        ));
    }
    let mut header8 = [0u8; 8];
    cursor
        .read_exact(&mut header8)
        .map_err(|err| ModelReadError::from(map_io_error(err)))?;
    let (version, is_big_endian) =
        detect_gguf_version_and_endianness(&header8).ok_or_else(|| {
            ModelReadError::fatal(
                "model_header_malformed",
                "invalid GGUF magic header or unsupported GGUF version",
            )
        })?;

    let mut stream = GeomCursor {
        cursor,
        object_len,
        is_prefix,
        is_big_endian,
    };

    let (tensor_count, kv_count) = match (stream.read_u64_geom(), stream.read_u64_geom()) {
        (Ok(tc), Ok(kc)) => (tc, kc),
        (Err(GeomScanErr::Truncated), _) | (_, Err(GeomScanErr::Truncated)) => {
            return Ok(GgufGeometryRead {
                facts: GeomKvState::default().into_facts(version),
                coverage: GgufScanCoverage::TruncatedKv,
                tensors: None,
                dir_end_offset: None,
            });
        }
        (Err(GeomScanErr::Fatal(err)), _) | (_, Err(GeomScanErr::Fatal(err))) => {
            return Err(ModelReadError::from(err));
        }
    };

    if tensor_count > GGUF_MAX_TENSOR_COUNT {
        return Err(ModelReadError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF tensor count ({tensor_count}) exceeds cap ({GGUF_MAX_TENSOR_COUNT})"),
        ));
    }
    if kv_count > GGUF_MAX_KV_COUNT {
        return Err(ModelReadError::fatal(
            "model_header_cap_exceeded",
            format!("GGUF metadata KV count ({kv_count}) exceeds cap ({GGUF_MAX_KV_COUNT})"),
        ));
    }

    let mut kv_state = GeomKvState::default();
    let mut key_buf = Vec::new();
    for _ in 0..kv_count {
        match scan_one_geom_kv(&mut stream, &mut key_buf, &mut kv_state) {
            Ok(()) => {}
            Err(GeomScanErr::Truncated) => {
                return Ok(GgufGeometryRead {
                    facts: kv_state.into_facts(version),
                    coverage: GgufScanCoverage::TruncatedKv,
                    tensors: None,
                    dir_end_offset: None,
                });
            }
            Err(GeomScanErr::Fatal(err)) => return Err(ModelReadError::from(err)),
        }
    }

    // All KVs completed: validate split invariants across complete KV state.
    resolve_split_shard(kv_state.split_no, kv_state.split_count).map_err(ModelReadError::from)?;

    let facts = kv_state.into_facts(version);
    let alignment = u64::from(facts.alignment);

    match scan_geom_tensor_directory(&mut stream, tensor_count, alignment) {
        Ok((inventory, dir_end)) => Ok(GgufGeometryRead {
            facts,
            coverage: GgufScanCoverage::Complete,
            tensors: Some(inventory),
            dir_end_offset: Some(dir_end),
        }),
        Err(GeomScanErr::Truncated) => Ok(GgufGeometryRead {
            facts,
            coverage: GgufScanCoverage::TruncatedTensorDirectory,
            tensors: None,
            dir_end_offset: None,
        }),
        Err(GeomScanErr::Fatal(err)) => Err(ModelReadError::from(err)),
    }
}

/// Scans one GGUF KV entry into `state` with prefix-truncation awareness.
///
/// Accepts `stream`, reusable `key_buf`, and mutable `state`. Commits only complete, validated
/// fields (preserving `vocab_size` once `tokenizer.ggml.tokens`'s length header is validated).
/// Returns `Ok(())` or [`GeomScanErr`].
fn scan_one_geom_kv<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    key_buf: &mut Vec<u8>,
    state: &mut GeomKvState,
) -> Result<(), GeomScanErr> {
    let key_len = stream.read_u64_geom()?;
    if key_len == 0 || key_len > GGUF_MAX_KEY_LEN {
        return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            format!("GGUF KV key length ({key_len}) is outside 1..={GGUF_MAX_KEY_LEN}"),
        )));
    }
    stream.ensure_bytes(key_len)?;
    key_buf.resize(key_len as usize, 0);
    stream.read_exact_geom(key_buf)?;
    let key = std::str::from_utf8(key_buf).map_err(|_| {
        GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF KV key is not valid UTF-8",
        ))
    })?;
    let value_type = stream.read_u32_geom()?;
    read_geom_kv_value(stream, key, value_type, state)
}

/// Splits an architecture-scoped GGUF key `<arch>.<suffix>` while excluding global namespaces.
///
/// Accepts a GGUF `key`. Returns `Some((arch_prefix, suffix))` when `key` contains `.` and its
/// leading prefix is non-empty and outside `{"general", "tokenizer", "split"}`. Performs no I/O.
fn split_arch_key(key: &str) -> Option<(&str, &str)> {
    let (prefix, suffix) = key.split_once('.')?;
    if prefix.is_empty() || suffix.is_empty() || matches!(prefix, "general" | "tokenizer" | "split")
    {
        return None;
    }
    Some((prefix, suffix))
}

/// Decodes or discards one typed GGUF geometry KV value for `key`.
///
/// Accepts `stream`, validated UTF-8 `key`, GGUF `value_type`, and mutable `state`. Returns
/// `Ok(())` on success or [`GeomScanErr`] on truncation, invalid type, malformed value, or cap hit.
fn read_geom_kv_value<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    key: &str,
    value_type: u32,
    state: &mut GeomKvState,
) -> Result<(), GeomScanErr> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_UINT16 | GGUF_TYPE_INT16
        | GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 => {
            let signed_val = stream.read_int_geom(value_type)?;
            record_geom_int_kv(key, signed_val, state)?;
            Ok(())
        }
        GGUF_TYPE_FLOAT32 => {
            let val = stream.read_f32_geom()?;
            record_geom_float_kv(key, val, state);
            Ok(())
        }
        GGUF_TYPE_FLOAT64 => {
            let val = stream.read_f64_geom()?;
            record_geom_float_kv(key, val, state);
            Ok(())
        }
        GGUF_TYPE_BOOL => {
            let _ = stream.read_bool_geom()?;
            Ok(())
        }
        GGUF_TYPE_STRING => read_geom_string_kv(stream, key, state),
        GGUF_TYPE_ARRAY => read_geom_array_kv(stream, key, state),
        _ => Err(GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            format!("unsupported GGUF metadata value type {value_type}"),
        ))),
    }
}

/// Records an integer KV into [`GeomKvState`] (global or architecture-scoped bucket).
///
/// Accepts `key`, decoded `value`, and mutable `state`. Validates alignment, split counters, and
/// non-negative geometry dimensions. Returns `Ok(())` or [`ModelReaderError`] on invalid values.
fn record_geom_int_kv(
    key: &str,
    value: i128,
    state: &mut GeomKvState,
) -> Result<(), ModelReaderError> {
    match key {
        "general.alignment" => {
            let v = u32::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF general.alignment must be a positive u32 multiple of 8",
                )
            })?;
            if v == 0 || !v.is_multiple_of(8) {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF general.alignment must be a non-zero multiple of 8",
                ));
            }
            state.alignment = Some(v);
            return Ok(());
        }
        "general.file_type" => {
            if let Ok(v) = u32::try_from(value) {
                state.file_type = Some(v);
            }
            return Ok(());
        }
        "split.no" => {
            let v = u32::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.no must be a non-negative u32",
                )
            })?;
            if let Some(count) = state.split_count
                && v >= count
            {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.no must be less than split.count",
                ));
            }
            state.split_no = Some(v);
            return Ok(());
        }
        "split.count" => {
            let v = u32::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.count must be a non-negative u32",
                )
            })?;
            if v == 0 {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.count must be at least 1",
                ));
            }
            if let Some(no) = state.split_no
                && no >= v
            {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.no must be less than split.count",
                ));
            }
            state.split_count = Some(v);
            return Ok(());
        }
        "split.tensors.count" => {
            let v = u64::try_from(value).map_err(|_| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF split.tensors.count must be non-negative",
                )
            })?;
            state.split_tensors_count = Some(v);
            return Ok(());
        }
        _ => {}
    }

    let Some((prefix, suffix)) = split_arch_key(key) else {
        return Ok(());
    };
    let is_known_int_suffix = matches!(
        suffix,
        "block_count"
            | "embedding_length"
            | "context_length"
            | "feed_forward_length"
            | "expert_count"
            | "expert_used_count"
            | "expert_shared_count"
            | "expert_feed_forward_length"
            | "expert_shared_feed_forward_length"
            | "attention.head_count"
            | "attention.head_count_kv"
            | "attention.key_length"
            | "attention.value_length"
            | "attention.sliding_window"
            | "attention.sliding_window_pattern"
            | "attention.kv_lora_rank"
            | "attention.key_length_mla"
            | "attention.value_length_mla"
            | "rope.dimension_count"
            | "rope.scaling.original_context_length"
            | "rope.scaling.factor"
            | "ssm.inner_size"
            | "ssm.state_size"
            | "ssm.conv_kernel"
            | "ssm.group_count"
            | "ssm.time_step_rank"
            | "full_attention_interval"
            | "attention.full_attention_interval"
    );
    if !is_known_int_suffix {
        return Ok(());
    }
    let v = u64::try_from(value).map_err(|_| {
        ModelReaderError::fatal(
            "model_header_malformed",
            format!("GGUF geometry integer key '{key}' must be non-negative"),
        )
    })?;
    let Some(bucket) = state.bucket_mut(prefix) else {
        return Ok(());
    };
    match suffix {
        "block_count" => bucket.block_count = Some(v),
        "embedding_length" => bucket.embedding_length = Some(v),
        "context_length" if v > 0 => bucket.context_length = Some(v),
        "feed_forward_length" => bucket.feed_forward_length = Some(v),
        "expert_count" => bucket.expert_count = Some(v),
        "expert_used_count" => bucket.expert_used_count = Some(v),
        "expert_shared_count" => bucket.expert_shared_count = Some(v),
        "expert_feed_forward_length" => bucket.expert_feed_forward_length = Some(v),
        "expert_shared_feed_forward_length" => bucket.expert_shared_feed_forward_length = Some(v),
        "attention.head_count" => bucket.attention_head_count = Some(v),
        "attention.head_count_kv" => bucket.attention_head_count_kv = Some(v),
        "attention.key_length" => bucket.attention_key_length = Some(v),
        "attention.value_length" => bucket.attention_value_length = Some(v),
        "attention.sliding_window" => bucket.attention_sliding_window = Some(v),
        "attention.sliding_window_pattern" if v > 0 && bucket.full_attention_interval.is_none() => {
            bucket.full_attention_interval = Some(v);
        }
        "attention.kv_lora_rank" => bucket.attention_kv_lora_rank = Some(v),
        "attention.key_length_mla" => bucket.attention_key_length_mla = Some(v),
        "attention.value_length_mla" => bucket.attention_value_length_mla = Some(v),
        "rope.dimension_count" => bucket.rope_dimension_count = Some(v),
        "rope.scaling.original_context_length" => bucket.rope_original_context_length = Some(v),
        "rope.scaling.factor" if v > 0 => bucket.rope_scaling_factor = Some(v as f64),
        "ssm.inner_size" => bucket.ssm_inner_size = Some(v),
        "ssm.state_size" => bucket.ssm_state_size = Some(v),
        "ssm.conv_kernel" => bucket.ssm_conv_kernel = Some(v),
        "ssm.group_count" => bucket.ssm_group_count = Some(v),
        "ssm.time_step_rank" => bucket.ssm_time_step_rank = Some(v),
        "full_attention_interval" | "attention.full_attention_interval" => {
            bucket.full_attention_interval = Some(v);
        }
        _ => {}
    }
    Ok(())
}

/// Records an allowlisted floating-point geometry KV (`<arch>.rope.scaling.factor`).
///
/// Accepts `key`, decoded `value`, and mutable `state`. Retains finite positive scaling factors
/// and ignores unrelated keys. Performs no I/O and cannot fail.
fn record_geom_float_kv(key: &str, value: f64, state: &mut GeomKvState) {
    if let Some((prefix, "rope.scaling.factor")) = split_arch_key(key)
        && value.is_finite()
        && value > 0.0
        && let Some(bucket) = state.bucket_mut(prefix)
    {
        bucket.rope_scaling_factor = Some(value);
    }
}

/// Handles one GGUF `STRING` KV in geometry scan mode, committing only complete strings.
///
/// Accepts `stream`, `key`, and mutable `state`. Validates full string availability before
/// committing any field or chat-template thinking scan result. Returns `Ok(())` or [`GeomScanErr`].
fn read_geom_string_kv<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    key: &str,
    state: &mut GeomKvState,
) -> Result<(), GeomScanErr> {
    let str_len = stream.read_u64_geom()?;
    // Ensure the full string fits in `object_len`, byte cap, and active prefix before committing.
    stream.ensure_bytes(str_len)?;

    if key == "tokenizer.chat_template" || key.starts_with("tokenizer.chat_template.") {
        if scan_chat_template_for_thinking(stream, str_len)? {
            state.chat_template_has_thinking = true;
        }
        return Ok(());
    }

    if key == "general.base_model.0.repo_url" {
        if str_len > GGUF_MAX_BASE_MODEL_URL_BYTES as u64 {
            stream.discard_exact_geom(str_len)?;
            return Ok(());
        }
        let mut buf = [0u8; GGUF_MAX_BASE_MODEL_URL_BYTES];
        let slice = &mut buf[..str_len as usize];
        stream.read_exact_geom(slice)?;
        let text = std::str::from_utf8(slice).map_err(|_| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF URL string value is not valid UTF-8",
            ))
        })?;
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            state.base_model_repo_url = Some(trimmed.to_owned());
        }
        return Ok(());
    }

    let retain_cap = match key {
        "general.architecture" => Some(64usize),
        "general.name" => Some(256usize),
        _ => match split_arch_key(key) {
            Some((_, "rope.scaling.type")) => Some(64usize),
            _ => None,
        },
    };
    let Some(cap) = retain_cap else {
        return stream.discard_exact_geom(str_len);
    };

    let retained = read_bounded_utf8_string_geom(stream, str_len, cap)?;
    let trimmed = retained.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    match key {
        "general.architecture" => state.architecture = Some(trimmed.to_ascii_lowercase()),
        "general.name" => state.name = Some(trimmed.to_owned()),
        _ => {
            if let Some((prefix, "rope.scaling.type")) = split_arch_key(key)
                && let Some(bucket) = state.bucket_mut(prefix)
            {
                bucket.rope_scaling_type = Some(trimmed.to_ascii_lowercase());
            }
        }
    }
    Ok(())
}

/// Reads up to `min(str_len, max_retain, 512)` UTF-8 bytes in geometry scan mode, discarding any tail.
///
/// Accepts `stream`, `str_len`, and `max_retain`. Returns a valid UTF-8 `String` or [`GeomScanErr`].
fn read_bounded_utf8_string_geom<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    str_len: u64,
    max_retain: usize,
) -> Result<String, GeomScanErr> {
    let cap = max_retain.min(GGUF_RETAINED_STR_CAP);
    let read_len = usize::try_from(str_len).unwrap_or(usize::MAX).min(cap);
    let mut buf = [0u8; GGUF_RETAINED_STR_CAP];
    let slice = &mut buf[..read_len];
    stream.read_exact_geom(slice)?;

    let tail = str_len - read_len as u64;
    if tail > 0 {
        stream.discard_exact_geom(tail)?;
    }

    match std::str::from_utf8(slice) {
        Ok(s) => Ok(s.to_owned()),
        Err(err) if tail > 0 && err.error_len().is_none() => {
            let valid = std::str::from_utf8(&slice[..err.valid_up_to()]).map_err(|_| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF string value is not valid UTF-8",
                ))
            })?;
            Ok(valid.to_owned())
        }
        Err(_) => Err(GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF string value is not valid UTF-8",
        ))),
    }
}

/// Scans a `tokenizer.chat_template` string on the stack for explicit reasoning/thinking markers.
///
/// Accepts `stream` (after verifying full `str_len` is available) and `str_len`. Inspects at most
/// 64 KiB in 4 KiB stack chunks with a 32-byte overlap and discards any tail without heap retention.
/// Returns `Ok(true)` when thinking markers occur, `Ok(false)` otherwise, or [`GeomScanErr`].
fn scan_chat_template_for_thinking<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    str_len: u64,
) -> Result<bool, GeomScanErr> {
    const OVERLAP: usize = 32;
    const CHUNK: usize = 4096;
    const THINKING_NEEDLES: [&[u8]; 8] = [
        b"<think>",
        b"</think>",
        b"<|thought|>",
        b"<thought>",
        b"enable_thinking",
        b"reasoning_content",
        b"<|channel|>analysis",
        b"add_thinking",
    ];

    let to_scan = str_len.min(GGUF_MAX_CHAT_TEMPLATE_SCAN_BYTES);
    let tail = str_len - to_scan;
    let mut window = [0u8; OVERLAP + CHUNK];
    let mut carry = 0usize;
    let mut remaining = to_scan;
    let mut found = false;

    while remaining > 0 {
        let take = usize::try_from(remaining).unwrap_or(CHUNK).min(CHUNK);
        stream.read_exact_geom(&mut window[carry..carry + take])?;
        let total = carry + take;
        if !found {
            let haystack = &window[..total];
            if THINKING_NEEDLES
                .iter()
                .any(|needle| contains_subslice(haystack, needle))
            {
                found = true;
            }
        }
        if total >= OVERLAP {
            window.copy_within(total - OVERLAP..total, 0);
            carry = OVERLAP;
        } else {
            carry = total;
        }
        remaining -= take as u64;
    }

    if tail > 0 {
        stream.discard_exact_geom(tail)?;
    }
    Ok(found)
}

/// Handles a top-level GGUF `ARRAY` KV in geometry scan mode, preserving `vocab_size` before skip.
///
/// Accepts `stream`, `key`, and mutable `state`. Validates `elem_type` and minimum footprint against
/// `object_len` and `GGUF_MAX_READ_BYTES` first; records `vocab_size` for `tokenizer.ggml.tokens`
/// before skipping elements so `Prefix` truncation mid-vocab retains `vocab_size`; captures small
/// per-layer geometry arrays atomically; and discards all other arrays cleanly. Returns `Ok(())` or
/// [`GeomScanErr`].
fn read_geom_array_kv<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    key: &str,
    state: &mut GeomKvState,
) -> Result<(), GeomScanErr> {
    let elem_type = stream.read_u32_geom()?;
    let len = stream.read_u64_geom()?;

    if key == "tokenizer.ggml.tokens" && elem_type == GGUF_TYPE_STRING {
        let _ = stream.validate_array_min_in_object(len, 8)?;
        if len > 0 {
            state.vocab_size = Some(len);
        }
        return discard_string_array_geom(stream, len);
    }

    if let Some((prefix, suffix)) = split_arch_key(key)
        && len > 0
        && len <= GGUF_MAX_LAYER_ARRAY_LEN
    {
        match suffix {
            "attention.head_count_kv" if is_gguf_int_type(elem_type) => {
                let vals = read_geom_u64_array(stream, elem_type, len, false)?;
                if let Some(bucket) = state.bucket_mut(prefix) {
                    bucket.attention_head_count_kv_per_layer = Some(vals);
                }
                return Ok(());
            }
            "attention.sliding_window_pattern"
                if elem_type == GGUF_TYPE_BOOL || is_gguf_int_type(elem_type) =>
            {
                let vals = read_geom_u64_array(stream, elem_type, len, true)?;
                if let Some(bucket) = state.bucket_mut(prefix) {
                    bucket.attention_sliding_window_pattern = Some(vals);
                }
                return Ok(());
            }
            "ssm.layer_pattern" if elem_type == GGUF_TYPE_BOOL || is_gguf_int_type(elem_type) => {
                let vals = read_geom_u64_array(stream, elem_type, len, true)?;
                if let Some(bucket) = state.bucket_mut(prefix) {
                    bucket.ssm_layer_pattern = Some(vals);
                }
                return Ok(());
            }
            "feed_forward_length" if is_gguf_int_type(elem_type) => {
                let vals = read_geom_u64_array(stream, elem_type, len, false)?;
                if let Some(max_val) = vals.into_iter().filter(|&v| v > 0).max()
                    && let Some(bucket) = state.bucket_mut(prefix)
                    && bucket.feed_forward_length.is_none()
                {
                    bucket.feed_forward_length = Some(max_val);
                }
                return Ok(());
            }
            _ => {}
        }
    }

    discard_array_elements_geom(stream, elem_type, len, 0)
}

/// Reports whether a GGUF metadata type discriminant is a signed or unsigned integer scalar.
///
/// Accepts `value_type`. Returns `true` for `UINT8`..`INT32`, `UINT64`, and `INT64`. Performs no I/O.
fn is_gguf_int_type(value_type: u32) -> bool {
    matches!(
        value_type,
        GGUF_TYPE_UINT8
            | GGUF_TYPE_INT8
            | GGUF_TYPE_UINT16
            | GGUF_TYPE_INT16
            | GGUF_TYPE_UINT32
            | GGUF_TYPE_INT32
            | GGUF_TYPE_UINT64
            | GGUF_TYPE_INT64
    )
}

/// Reads an entire small integer/boolean GGUF array atomically into `Vec<u64>`.
///
/// Accepts `stream`, validated `elem_type`, `len` (`<= 1024`), and `allow_bool`. Checks that the
/// full array fits inside `prefix_len` before reading so partial vectors are never committed.
/// Returns `Ok(Vec<u64>)` or [`GeomScanErr`].
fn read_geom_u64_array<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    elem_type: u32,
    len: u64,
    allow_bool: bool,
) -> Result<Vec<u64>, GeomScanErr> {
    let elem_size = fixed_scalar_byte_size(elem_type).ok_or_else(|| {
        GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            format!("unsupported GGUF geometry array element type {elem_type}"),
        ))
    })?;
    let total_bytes = len.checked_mul(elem_size).ok_or_else(|| {
        GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            "GGUF geometry array byte length overflowed u64",
        ))
    })?;
    stream.ensure_bytes(total_bytes)?;

    let mut out = Vec::with_capacity(len as usize);
    for _ in 0..len {
        let val = if allow_bool && elem_type == GGUF_TYPE_BOOL {
            u64::from(stream.read_bool_geom()?)
        } else {
            let signed = stream.read_int_geom(elem_type)?;
            u64::try_from(signed).map_err(|_| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF geometry array element must be non-negative",
                ))
            })?
        };
        out.push(val);
    }
    Ok(out)
}

/// Prefix-aware zero-overshoot string-array discarder for geometry scanning.
///
/// Accepts `stream` and element count `len`. Validates minimum wire footprint (`len * 8`) against
/// `object_len` and `GGUF_MAX_READ_BYTES` first, short-circuits cleanly to `Truncated` in `Prefix`
/// mode when `min_total` exceeds `prefix_len`, and otherwise uses a provable-window 64 KiB buffer
/// with zero overshoot. Returns `Ok(())` or [`GeomScanErr`].
fn discard_string_array_geom<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    len: u64,
) -> Result<(), GeomScanErr> {
    if len == 0 {
        return Ok(());
    }
    let min_total = stream.validate_array_min_in_object(len, 8)?;
    if min_total > stream.cursor.remaining_in_limit() {
        return if stream.is_prefix {
            Err(GeomScanErr::Truncated)
        } else {
            Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF array minimum byte length exceeds remaining file size",
            )))
        };
    }

    let buf_cap = usize::try_from(len.saturating_mul(16))
        .unwrap_or(GGUF_STRING_ARRAY_BUF_BYTES)
        .clamp(8, GGUF_STRING_ARRAY_BUF_BYTES);
    let mut buf = vec![0u8; buf_cap];
    let mut buf_pos: usize = 0;
    let mut buf_len: usize = 0;
    let mut rem: u64 = len;

    while rem > 0 {
        let avail = buf_len - buf_pos;
        if avail < 8 {
            if avail > 0 && buf_pos > 0 {
                buf.copy_within(buf_pos..buf_len, 0);
            }
            buf_pos = 0;
            buf_len = avail;

            let need_min = (8 - buf_len) as u64;
            stream.ensure_bytes(need_min)?;

            let provable_min = rem.saturating_mul(8).saturating_sub(buf_len as u64);
            let rem_budget = GGUF_MAX_READ_BYTES.saturating_sub(stream.cursor.bytes_examined());
            let rem_file = stream.cursor.remaining_in_limit();
            let max_safe = provable_min.min(rem_budget).min(rem_file);
            let to_read = if max_safe < need_min {
                need_min as usize
            } else {
                (buf.len() - buf_len).min(usize::try_from(max_safe).unwrap_or(buf.len()))
            };

            stream
                .cursor
                .read_exact(&mut buf[buf_len..buf_len + to_read])
                .map_err(|err| GeomScanErr::Fatal(map_io_error(err)))?;
            buf_len += to_read;
        }

        let len_bytes: [u8; 8] = [
            buf[buf_pos],
            buf[buf_pos + 1],
            buf[buf_pos + 2],
            buf[buf_pos + 3],
            buf[buf_pos + 4],
            buf[buf_pos + 5],
            buf[buf_pos + 6],
            buf[buf_pos + 7],
        ];
        buf_pos += 8;
        rem -= 1;

        let str_len = decode_u64_endian(len_bytes, stream.is_big_endian);
        let body_avail = (buf_len - buf_pos) as u64;
        if str_len <= body_avail {
            buf_pos += str_len as usize;
        } else {
            buf_pos = 0;
            buf_len = 0;
            let tail = str_len - body_avail;
            stream.discard_exact_geom(tail)?;
        }
    }

    debug_assert_eq!(buf_pos, buf_len);
    Ok(())
}

/// Prefix-aware recursive discarder for arbitrary GGUF arrays up to nesting depth 8.
///
/// Accepts `stream`, element discriminant `elem_type`, count `len`, and nesting `depth`.
/// Validates nesting depth, discriminant, object bounds, and byte budget before returning
/// `Truncated` in `Prefix` mode. Returns `Ok(())` or [`GeomScanErr`].
fn discard_array_elements_geom<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    elem_type: u32,
    len: u64,
    depth: usize,
) -> Result<(), GeomScanErr> {
    if depth >= GGUF_MAX_ARRAY_DEPTH {
        return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            format!("GGUF array nesting exceeds maximum depth {GGUF_MAX_ARRAY_DEPTH}"),
        )));
    }
    if let Some(elem_size) = fixed_scalar_byte_size(elem_type) {
        let total = len.checked_mul(elem_size).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF primitive array byte size overflowed u64",
            ))
        })?;
        return stream.discard_exact_geom(total);
    }

    match elem_type {
        GGUF_TYPE_STRING => discard_string_array_geom(stream, len),
        GGUF_TYPE_ARRAY => {
            let min_total = stream.validate_array_min_in_object(len, 12)?;
            if min_total > stream.cursor.remaining_in_limit() {
                return if stream.is_prefix {
                    Err(GeomScanErr::Truncated)
                } else {
                    Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF array minimum byte length exceeds remaining file size",
                    )))
                };
            }
            for _ in 0..len {
                let nested_type = stream.read_u32_geom()?;
                let nested_len = stream.read_u64_geom()?;
                discard_array_elements_geom(stream, nested_type, nested_len, depth + 1)?;
            }
            Ok(())
        }
        _ => Err(GeomScanErr::Fatal(ModelReaderError::fatal(
            "model_header_malformed",
            format!("unsupported GGUF array element type {elem_type}"),
        ))),
    }
}

/// Reports whether a GGUF tensor name belongs to a transformer/SSM layer block rather than embeddings/projectors.
///
/// Accepts a validated UTF-8 tensor `name`. Returns `true` for standard layer-block prefixes
/// (`blk.*`, `layers.*`, `model.layers.*`, `enc.blk.*`, `dec.blk.*`), and `false` for non-block
/// tensors (`token_embd.*`, `output.*`, `v.*`, `mm.*`, etc.). Performs no I/O and cannot fail.
fn is_block_tensor_name(name: &str) -> bool {
    name.starts_with("blk.")
        || name.starts_with("layers.")
        || name.starts_with("model.layers.")
        || name.starts_with("enc.blk.")
        || name.starts_with("dec.blk.")
}

/// Scans the entire GGUF tensor directory and computes exact unpadded byte totals without reading weights.
///
/// Accepts `stream`, validated `tensor_count`, and validated `alignment`. Validates contiguous
/// aligned tensor layout and `tensor_data_start + max_unpadded_end <= object_len`, returning
/// `(GgufTensorInventory, dir_end_offset)` strictly on full directory completion, or
/// [`GeomScanErr::Truncated`] in `Prefix` mode / [`GeomScanErr::Fatal`] on corruption.
fn scan_geom_tensor_directory<R: Read + Seek>(
    stream: &mut GeomCursor<R>,
    tensor_count: u64,
    alignment: u64,
) -> Result<(GgufTensorInventory, u64), GeomScanErr> {
    let mut by_dtype: BTreeMap<String, GgufDtypeStats> = BTreeMap::new();
    let mut total_elements: u64 = 0;
    let mut total_unpadded: u64 = 0;
    let mut block_unpadded: u64 = 0;
    let mut non_block_unpadded: u64 = 0;
    let mut largest_known: Option<u64> = None;
    let mut has_unknown_dtype_extent = false;
    let mut block_unknown = false;
    let mut non_block_unknown = false;
    let mut expected_offset: u64 = 0;
    let mut max_unpadded_end: u64 = 0;
    let mut weight_ranges_unverified = false;
    let mut name_buf = [0u8; GGUF_MAX_TENSOR_NAME_LEN as usize];

    for _ in 0..tensor_count {
        let name_len = stream.read_u64_geom()?;
        if name_len == 0 || name_len > GGUF_MAX_TENSOR_NAME_LEN {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                format!(
                    "GGUF tensor name length ({name_len}) is outside 1..={GGUF_MAX_TENSOR_NAME_LEN}"
                ),
            )));
        }
        stream.ensure_bytes(name_len)?;
        let name_slice = &mut name_buf[..name_len as usize];
        stream.read_exact_geom(name_slice)?;
        let tensor_name = std::str::from_utf8(name_slice).map_err(|_| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor name is not valid UTF-8",
            ))
        })?;
        let is_block = is_block_tensor_name(tensor_name);

        let n_dims = stream.read_u32_geom()?;
        if n_dims > GGUF_MAX_TENSOR_DIMS {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                format!("GGUF tensor n_dims ({n_dims}) exceeds cap ({GGUF_MAX_TENSOR_DIMS})"),
            )));
        }

        let mut first_dim: u64 = 0;
        let mut rest_elems: u64 = 1;
        let mut tensor_elems: u64 = 1;
        for dim_idx in 0..n_dims {
            let dim = stream.read_u64_geom()?;
            if dim_idx == 0 {
                first_dim = dim;
            } else {
                rest_elems = rest_elems.checked_mul(dim).ok_or_else(|| {
                    GeomScanErr::Fatal(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF tensor dimension product overflowed u64",
                    ))
                })?;
            }
            tensor_elems = tensor_elems.checked_mul(dim).ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor dimension product overflowed u64",
                ))
            })?;
        }
        total_elements = total_elements.checked_add(tensor_elems).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF cumulative parameter count overflowed u64",
            ))
        })?;

        let ggml_type = stream.read_u32_geom()?;
        let type_info = ggml_type_info(ggml_type).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                format!("unsupported GGUF tensor ggml_type {ggml_type}"),
            ))
        })?;

        let offset = stream.read_u64_geom()?;
        if !offset.is_multiple_of(alignment) {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor data offset is not aligned to general.alignment",
            )));
        }

        let dtype_stats = by_dtype
            .entry(type_info.label.into_owned())
            .or_insert_with(|| GgufDtypeStats {
                tensor_count: 0,
                elements: 0,
                unpadded_bytes: type_info.quant_size.map(|_| 0),
            });
        dtype_stats.tensor_count = dtype_stats.tensor_count.checked_add(1).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF dtype tensor count overflowed u64",
            ))
        })?;
        dtype_stats.elements = dtype_stats
            .elements
            .checked_add(tensor_elems)
            .ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF dtype element count overflowed u64",
                ))
            })?;

        if let Some(quant_size) = type_info.quant_size {
            if !weight_ranges_unverified {
                if offset != expected_offset {
                    return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF tensor data offset does not match contiguous aligned layout",
                    )));
                }
            } else if offset < expected_offset {
                return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor data offset overlaps earlier tensor range",
                )));
            }
            let byte_extent = compute_gguf_tensor_byte_extent(
                n_dims,
                first_dim,
                rest_elems,
                tensor_elems,
                quant_size,
            )?;
            let unpadded_end = offset.checked_add(byte_extent).ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor offset plus byte extent overflowed u64",
                ))
            })?;
            max_unpadded_end = max_unpadded_end.max(unpadded_end);
            let padded_size = align_up_checked(byte_extent, alignment).ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF aligned tensor size overflowed u64",
                ))
            })?;
            expected_offset = offset.checked_add(padded_size).ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF next expected tensor offset overflowed u64",
                ))
            })?;

            if let Some(prev) = dtype_stats.unpadded_bytes {
                dtype_stats.unpadded_bytes =
                    Some(prev.checked_add(byte_extent).ok_or_else(|| {
                        GeomScanErr::Fatal(ModelReaderError::fatal(
                            "model_header_malformed",
                            "GGUF dtype byte sum overflowed u64",
                        ))
                    })?);
            }
            total_unpadded = total_unpadded.checked_add(byte_extent).ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF total unpadded byte sum overflowed u64",
                ))
            })?;
            if is_block {
                block_unpadded = block_unpadded.checked_add(byte_extent).ok_or_else(|| {
                    GeomScanErr::Fatal(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF block unpadded byte sum overflowed u64",
                    ))
                })?;
            } else {
                non_block_unpadded =
                    non_block_unpadded.checked_add(byte_extent).ok_or_else(|| {
                        GeomScanErr::Fatal(ModelReaderError::fatal(
                            "model_header_malformed",
                            "GGUF non-block unpadded byte sum overflowed u64",
                        ))
                    })?;
            }
            largest_known = Some(largest_known.map_or(byte_extent, |prev| prev.max(byte_extent)));
        } else {
            if !weight_ranges_unverified {
                if offset != expected_offset {
                    return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                        "model_header_malformed",
                        "GGUF tensor data offset does not match contiguous aligned layout",
                    )));
                }
            } else if offset < expected_offset {
                return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF tensor data offset overlaps earlier tensor range",
                )));
            }
            max_unpadded_end = max_unpadded_end.max(offset);
            expected_offset = offset;
            weight_ranges_unverified = true;
            has_unknown_dtype_extent = true;
            dtype_stats.unpadded_bytes = None;
            if is_block {
                block_unknown = true;
            } else {
                non_block_unknown = true;
            }
        }
    }

    let dir_end = stream.cursor.position();
    if tensor_count > 0 {
        let tensor_data_start = align_up_checked(dir_end, alignment).ok_or_else(|| {
            GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF aligned tensor_data_start overflowed u64",
            ))
        })?;
        let required_end = tensor_data_start
            .checked_add(max_unpadded_end)
            .ok_or_else(|| {
                GeomScanErr::Fatal(ModelReaderError::fatal(
                    "model_header_malformed",
                    "GGUF weight section end offset overflowed u64",
                ))
            })?;
        if required_end > stream.object_len {
            return Err(GeomScanErr::Fatal(ModelReaderError::fatal(
                "model_header_malformed",
                "GGUF tensor weight section extends past end of file",
            )));
        }
    }

    Ok((
        GgufTensorInventory {
            total_tensors: tensor_count,
            total_elements,
            total_unpadded_bytes: (!has_unknown_dtype_extent).then_some(total_unpadded),
            block_unpadded_bytes: (!block_unknown).then_some(block_unpadded),
            non_block_unpadded_bytes: (!non_block_unknown).then_some(non_block_unpadded),
            largest_tensor_bytes: if has_unknown_dtype_extent {
                None
            } else {
                largest_known
            },
            by_dtype,
            has_unknown_dtype_extent,
        },
        dir_end,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::io::{Cursor, SeekFrom};
    use std::rc::Rc;

    /// Observation counters recorded by [`TrackedReader`] during unit tests.
    #[derive(Debug, Default)]
    struct TrackedStats {
        max_read_end: u64,
        read_calls: usize,
        seek_calls: usize,
    }

    /// Read+Seek wrapper recording exact read ranges, read syscall counts, and seek counts.
    struct TrackedReader {
        inner: Cursor<Vec<u8>>,
        stats: Rc<RefCell<TrackedStats>>,
    }

    impl TrackedReader {
        /// Creates a tracked reader over `bytes` with shared observation counters.
        ///
        /// Accepts owned `bytes`. Returns `(TrackedReader, Rc<RefCell<TrackedStats>>)`.
        /// Performs no I/O and cannot fail.
        fn new(bytes: Vec<u8>) -> (Self, Rc<RefCell<TrackedStats>>) {
            let stats = Rc::new(RefCell::new(TrackedStats::default()));
            (
                Self {
                    inner: Cursor::new(bytes),
                    stats: Rc::clone(&stats),
                },
                stats,
            )
        }
    }

    impl Read for TrackedReader {
        /// Reads bytes from the inner cursor, counting calls and updating the high-water offset.
        ///
        /// Accepts `&mut self` and destination `buf`. Returns bytes read or I/O error.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            let mut stats = self.stats.borrow_mut();
            stats.read_calls += 1;
            if n > 0 {
                let end = start + n as u64;
                if end > stats.max_read_end {
                    stats.max_read_end = end;
                }
            }
            Ok(n)
        }
    }

    impl Seek for TrackedReader {
        /// Seeks the inner cursor while counting every OS-level seek invocation.
        ///
        /// Accepts `&mut self` and `pos`. Returns the new byte offset or I/O error.
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.stats.borrow_mut().seek_calls += 1;
            self.inner.seek(pos)
        }
    }

    /// Builder for constructing synthetic little-endian or big-endian GGUF v2/v3 byte streams.
    struct GgufBuilder {
        version: u32,
        big_endian: bool,
        alignment: u64,
        kvs: Vec<Vec<u8>>,
        tensors: Vec<Vec<u8>>,
        next_offset: u64,
        max_rel_end: u64,
    }

    impl GgufBuilder {
        /// Starts a synthetic little-endian GGUF builder for `version` (`2` or `3`).
        ///
        /// Accepts GGUF `version`. Returns an empty little-endian [`GgufBuilder`]. Cannot fail.
        fn new(version: u32) -> Self {
            Self {
                version,
                big_endian: false,
                alignment: u64::from(GGUF_DEFAULT_ALIGNMENT),
                kvs: Vec::new(),
                tensors: Vec::new(),
                next_offset: 0,
                max_rel_end: 0,
            }
        }

        /// Starts a synthetic big-endian GGUF v3 builder.
        ///
        /// Accepts no arguments. Returns an empty big-endian [`GgufBuilder`]. Cannot fail.
        fn new_big_endian_v3() -> Self {
            Self {
                version: 3,
                big_endian: true,
                alignment: u64::from(GGUF_DEFAULT_ALIGNMENT),
                kvs: Vec::new(),
                tensors: Vec::new(),
                next_offset: 0,
                max_rel_end: 0,
            }
        }

        /// Encodes `v` as `u16` bytes matching `big_endian`.
        ///
        /// Accepts `v` and `big_endian`. Returns `[u8; 2]`. Cannot fail.
        fn enc_u16(v: u16, big_endian: bool) -> [u8; 2] {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        }

        /// Encodes `v` as `u32` bytes matching `big_endian`.
        ///
        /// Accepts `v` and `big_endian`. Returns `[u8; 4]`. Cannot fail.
        fn enc_u32(v: u32, big_endian: bool) -> [u8; 4] {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        }

        /// Encodes `v` as `u64` bytes matching `big_endian`.
        ///
        /// Accepts `v` and `big_endian`. Returns `[u8; 8]`. Cannot fail.
        fn enc_u64(v: u64, big_endian: bool) -> [u8; 8] {
            if big_endian {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            }
        }

        /// Appends a length-prefixed GGUF string to `buf` using `big_endian` length encoding.
        ///
        /// Accepts destination `buf`, UTF-8 `value`, and `big_endian`. Performs no I/O.
        fn push_str_endian(buf: &mut Vec<u8>, value: &str, big_endian: bool) {
            buf.extend_from_slice(&Self::enc_u64(value.len() as u64, big_endian));
            buf.extend_from_slice(value.as_bytes());
        }

        /// Appends a little-endian length-prefixed GGUF string to `buf`.
        ///
        /// Accepts destination `buf` and UTF-8 `value`. Performs no I/O and cannot fail.
        fn push_str(buf: &mut Vec<u8>, value: &str) {
            Self::push_str_endian(buf, value, false);
        }

        /// Adds a `STRING` KV pair to the GGUF builder.
        ///
        /// Accepts `key` and string `val`. Mutates `self` in place. Cannot fail.
        fn kv_string(&mut self, key: &str, val: &str) {
            let mut entry = Vec::new();
            Self::push_str_endian(&mut entry, key, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_STRING, self.big_endian));
            Self::push_str_endian(&mut entry, val, self.big_endian);
            self.kvs.push(entry);
        }

        /// Adds a `UINT32` KV pair to the GGUF builder.
        ///
        /// Accepts `key` and `u32` `val`. Mutates `self` in place. Cannot fail.
        fn kv_u32(&mut self, key: &str, val: u32) {
            if key == "general.alignment" && val > 0 {
                self.alignment = u64::from(val);
            }
            let mut entry = Vec::new();
            Self::push_str_endian(&mut entry, key, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_UINT32, self.big_endian));
            entry.extend_from_slice(&Self::enc_u32(val, self.big_endian));
            self.kvs.push(entry);
        }

        /// Adds a `UINT16` KV pair to the GGUF builder.
        ///
        /// Accepts `key` and `u16` `val`. Mutates `self` in place. Cannot fail.
        fn kv_u16(&mut self, key: &str, val: u16) {
            let mut entry = Vec::new();
            Self::push_str_endian(&mut entry, key, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_UINT16, self.big_endian));
            entry.extend_from_slice(&Self::enc_u16(val, self.big_endian));
            self.kvs.push(entry);
        }

        /// Adds a `BOOL` KV pair to the GGUF builder.
        ///
        /// Accepts `key` and boolean `val`. Mutates `self` in place. Cannot fail.
        fn kv_bool(&mut self, key: &str, val: bool) {
            let mut entry = Vec::new();
            Self::push_str_endian(&mut entry, key, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_BOOL, self.big_endian));
            entry.push(u8::from(val));
            self.kvs.push(entry);
        }

        /// Adds a `STRING` array KV pair to the GGUF builder.
        ///
        /// Accepts `key` and slice of string items. Mutates `self` in place. Cannot fail.
        fn kv_string_array(&mut self, key: &str, items: &[&str]) {
            let mut entry = Vec::new();
            Self::push_str_endian(&mut entry, key, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_ARRAY, self.big_endian));
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_STRING, self.big_endian));
            entry.extend_from_slice(&Self::enc_u64(items.len() as u64, self.big_endian));
            for item in items {
                Self::push_str_endian(&mut entry, item, self.big_endian);
            }
            self.kvs.push(entry);
        }

        /// Adds a giant repeated `STRING` array KV pair (for vocab-skip tests).
        ///
        /// Accepts `key`, element `count`, and repeated token payload `sample`. Cannot fail.
        fn kv_repeated_string_array(&mut self, key: &str, count: u64, sample: &str) {
            let mut entry =
                Vec::with_capacity(key.len() + 32 + (count as usize) * (8 + sample.len()));
            Self::push_str_endian(&mut entry, key, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_ARRAY, self.big_endian));
            entry.extend_from_slice(&Self::enc_u32(GGUF_TYPE_STRING, self.big_endian));
            entry.extend_from_slice(&Self::enc_u64(count, self.big_endian));
            let sample_len = Self::enc_u64(sample.len() as u64, self.big_endian);
            let sample_bytes = sample.as_bytes();
            for _ in 0..count {
                entry.extend_from_slice(&sample_len);
                entry.extend_from_slice(sample_bytes);
            }
            self.kvs.push(entry);
        }

        /// Adds a `gguf_tensor_info` header entry at an explicit `offset`.
        ///
        /// Accepts tensor `name`, dimensions `dims`, `ggml_type`, and payload `offset`.
        /// Tracks the expected relative tensor data end for valid synthetic file sizing.
        fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
            let mut entry = Vec::new();
            Self::push_str_endian(&mut entry, name, self.big_endian);
            entry.extend_from_slice(&Self::enc_u32(dims.len() as u32, self.big_endian));
            for &d in dims {
                entry.extend_from_slice(&Self::enc_u64(d, self.big_endian));
            }
            entry.extend_from_slice(&Self::enc_u32(ggml_type, self.big_endian));
            entry.extend_from_slice(&Self::enc_u64(offset, self.big_endian));
            self.tensors.push(entry);

            let extent = ggml_type_info(ggml_type)
                .and_then(|info| info.quant_size)
                .and_then(|quant_size| {
                    let first_dim = dims.first().copied().unwrap_or(0);
                    let rest: u64 = dims.iter().skip(1).copied().fold(1u64, u64::saturating_mul);
                    let total: u64 = dims.iter().copied().fold(1u64, u64::saturating_mul);
                    compute_gguf_tensor_byte_extent(
                        dims.len() as u32,
                        first_dim,
                        rest,
                        total,
                        quant_size,
                    )
                    .ok()
                })
                .unwrap_or(0);
            self.max_rel_end = self.max_rel_end.max(offset.saturating_add(extent));
            let padded = align_up_checked(extent, self.alignment).unwrap_or(extent);
            self.next_offset = offset.saturating_add(padded);
        }

        /// Adds a `gguf_tensor_info` header entry at the next contiguous aligned offset.
        ///
        /// Accepts tensor `name`, dimensions `dims`, and `ggml_type`. Uses `self.next_offset`
        /// and advances it by the alignment-padded tensor byte extent. Performs no I/O.
        fn tensor_auto(&mut self, name: &str, dims: &[u64], ggml_type: u32) {
            let offset = self.next_offset;
            self.tensor(name, dims, ggml_type, offset);
        }

        /// Serializes the GGUF header plus optional trailing bytes and returns `(bytes, header_end, valid_file_len)`.
        ///
        /// Accepts `payload_bytes` appended immediately after the tensor directory.
        /// Computes `valid_file_len` covering both `bytes.len()` and `align_up(header_end, alignment) + max_rel_end`
        /// so tests can prove zero payload reads without allocating multi-GB weight buffers.
        fn finish(self, payload_bytes: &[u8]) -> (Vec<u8>, u64, u64) {
            let has_tensors = !self.tensors.is_empty();
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&Self::enc_u32(self.version, self.big_endian));
            out.extend_from_slice(&Self::enc_u64(self.tensors.len() as u64, self.big_endian));
            out.extend_from_slice(&Self::enc_u64(self.kvs.len() as u64, self.big_endian));
            for kv in self.kvs {
                out.extend_from_slice(&kv);
            }
            for t in self.tensors {
                out.extend_from_slice(&t);
            }
            let header_end = out.len() as u64;
            out.extend_from_slice(payload_bytes);
            let min_required = if has_tensors {
                align_up_checked(header_end, self.alignment)
                    .unwrap_or(header_end)
                    .saturating_add(self.max_rel_end)
            } else {
                header_end
            };
            let valid_file_len = (out.len() as u64).max(min_required);
            (out, header_end, valid_file_len)
        }
    }

    /// Verifies full GGUF v3 parsing, zero weight-payload reads, and out-of-order context_length resolution.
    ///
    /// Accepts no arguments. Panics if extracted metadata or exact read bounds differ from expected.
    #[test]
    fn gguf_v3_parses_metadata_and_reads_zero_payload_bytes() {
        let mut b = GgufBuilder::new(3);
        // Deliberately emit <arch>.context_length BEFORE general.architecture.
        b.kv_u32("qwen3.context_length", 32_768);
        b.kv_string("general.architecture", "qwen3");
        b.kv_string("general.name", "Qwen3 8B Q4_K_M");
        b.kv_string("general.author", "Qwen Team");
        b.kv_string("general.organization", "Alibaba");
        b.kv_string("general.quantized_by", "bartowski");
        b.kv_u32("general.file_type", 15); // Q4_K_M
        b.kv_string("general.license", "apache-2.0");
        b.kv_string(
            "general.base_model.0.repo_url",
            "https://huggingface.co/Qwen/Qwen3-8B",
        );
        b.kv_string(
            "general.repo_url",
            "https://huggingface.co/bartowski/Qwen3-8B-GGUF",
        );
        b.kv_string_array("general.tags", &["Reasoning", "text-generation"]);
        b.kv_string(
            "tokenizer.chat_template",
            &format!(
                "{} {{% if tools %}}<tool_call>{{% endif %}} {}",
                "x".repeat(1024),
                "SECRET_TEMPLATE_BODY"
            ),
        );
        b.tensor_auto("blk.0.attn_q.weight", &[4096, 4096], 12); // Q4_K
        b.tensor_auto("blk.0.attn_norm.weight", &[4096], 0); // F32

        let sentinel_payload = vec![0xAA; 65_536];
        let (bytes, header_end, valid_file_len) = b.finish(&sentinel_payload);
        let (tracked, stats) = TrackedReader::new(bytes);

        let parsed = parse_gguf(tracked, valid_file_len).expect("valid GGUF v3 should parse");
        assert_eq!(stats.borrow().max_read_end, header_end);
        assert_eq!(stats.borrow().seek_calls, 0);
        assert_eq!(parsed.counters.metadata_bytes_examined, header_end);
        assert_eq!(parsed.counters.seeks_issued, 0);

        assert_eq!(parsed.model.format, ModelFormatKind::Gguf);
        assert_eq!(parsed.model.format_version.as_deref(), Some("v3"));
        assert_eq!(parsed.model.architecture.as_deref(), Some("qwen3"));
        assert_eq!(parsed.model.context_length, Some(32_768));
        assert_eq!(parsed.model.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(parsed.model.license.as_deref(), Some("apache-2.0"));
        assert_eq!(
            parsed.model.base_model.as_deref(),
            Some("https://huggingface.co/Qwen/Qwen3-8B")
        );
        assert_eq!(
            parsed.model.huggingface_repo.as_deref(),
            Some("https://huggingface.co/bartowski/Qwen3-8B-GGUF")
        );
        assert_eq!(
            parsed.model.capabilities,
            vec!["quantized", "reasoning", "tool_use"]
        );
        assert_eq!(parsed.tensor_count, Some(2));
        assert_eq!(parsed.model.parameter_count, Some(4096 * 4096 + 4096));
        assert_eq!(parsed.model.dtypes.get("Q4_K"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("F32"), Some(&1));
        assert_eq!(parsed.description.title.as_deref(), Some("Qwen3 8B Q4_K_M"));
        assert_eq!(parsed.description.authors, vec!["Qwen Team", "Alibaba"]);
        assert_eq!(parsed.description.producer.as_deref(), Some("bartowski"));

        // Confirm chat template raw prose never leaked into serialized metadata.
        let json = serde_json::to_string(&parsed.model).expect("serialize model");
        assert!(!json.contains("SECRET_TEMPLATE_BODY"));
    }

    /// Verifies big-endian GGUF v3 decoding, all upstream tensor IDs `39..=43`, file types `38..=42`, and `1024`.
    ///
    /// Accepts no arguments. Panics if BE fields, dtype/file_type mappings, or zero-payload-read bounds fail.
    #[test]
    fn gguf_v3_big_endian_and_current_upstream_tensor_and_file_types() {
        let mut b = GgufBuilder::new_big_endian_v3();
        b.kv_string("general.architecture", "llama");
        b.kv_string("general.name", "BigEndian FP4/FP8 Test");
        b.kv_u32("llama.context_length", 16_384);
        b.kv_u32("general.file_type", 38); // MXFP4_MOE
        b.kv_u16("split.no", 1);
        b.kv_u16("split.count", 3);
        b.kv_string_array("tokenizer.ggml.tokens", &["<s>", "</s>", "hello", "world"]);
        b.tensor_auto("blk.0.t39", &[2048, 4096], 39); // MXFP4 (blck=32, 2048%32==0)
        b.tensor_auto("blk.0.t40", &[4096, 2048], 40); // NVFP4 (blck=64, 4096%64==0)
        b.tensor_auto("blk.0.t41", &[512], 41); // Q1_0 (blck=128, 512%128==0)
        b.tensor_auto("blk.0.t42", &[512], 42); // Q2_0 (blck=64, 512%64==0)
        b.tensor_auto("blk.0.t43", &[512], 43); // F8_E4M3 (blck=1)

        let (bytes, header_end, valid_file_len) = b.finish(&[0xEE; 1024]);
        let (tracked, stats) = TrackedReader::new(bytes);

        let parsed = parse_gguf(tracked, valid_file_len).expect("big-endian GGUF v3 should parse");
        assert!(!parsed.partial);
        assert!(parsed.diagnostics.is_empty());
        assert_eq!(stats.borrow().max_read_end, header_end);
        assert_eq!(stats.borrow().seek_calls, 0);
        assert_eq!(parsed.model.format_version.as_deref(), Some("v3"));
        assert_eq!(parsed.model.architecture.as_deref(), Some("llama"));
        assert_eq!(parsed.model.context_length, Some(16_384));
        assert_eq!(parsed.model.vocab_size, Some(4));
        assert_eq!(parsed.model.quantization.as_deref(), Some("MXFP4_MOE"));
        assert_eq!(parsed.model.capabilities, vec!["quantized"]);
        assert_eq!(
            parsed.model.shard,
            Some(ModelShard {
                index: 2,
                count: 3,
                complete: false,
            })
        );
        assert_eq!(parsed.tensor_count, Some(5));
        assert_eq!(parsed.model.dtypes.get("MXFP4"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("NVFP4"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("Q1_0"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("Q2_0"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("F8_E4M3"), Some(&1));

        // Unknown future ggml_type (44) marks result.partial = true with a warning diagnostic.
        let mut future_b = GgufBuilder::new(3);
        future_b.tensor_auto("known_first", &[32], 0); // 128 bytes F32 at offset 0 -> next 128
        future_b.tensor("future_t", &[128], 44, 128);
        future_b.tensor("after_future", &[32], 0, 256); // >= 128 allowed
        let (fbytes, fend, flen) = future_b.finish(&[]);
        let (ftracked, fstats) = TrackedReader::new(fbytes);
        let fparsed = parse_gguf(ftracked, flen).expect("future ggml_type should parse partial");
        assert_eq!(fstats.borrow().max_read_end, fend);
        assert!(fparsed.partial);
        assert_eq!(fparsed.diagnostics.len(), 1);
        assert_eq!(fparsed.diagnostics[0].code, "gguf_unknown_tensor_type");
        assert_eq!(fparsed.model.dtypes.get("GGML_TYPE_44"), Some(&1));

        // Removed/invalid ggml_type IDs (blck_size == 0 in ggml.c) rejected cleanly.
        for removed_id in [4u32, 5, 31, 32, 33, 36, 37, 38] {
            let mut rb = GgufBuilder::new(3);
            rb.tensor("removed", &[32], removed_id, 0);
            let (rbytes, _, rlen) = rb.finish(&[0u8; 256]);
            let err = parse_gguf(Cursor::new(rbytes), rlen).unwrap_err();
            assert_eq!(err.code, "model_header_malformed");
        }

        // Verify upstream llama_ftype IDs 38..=42 and sentinel 1024 (LLAMA_FTYPE_GUESSED).
        for (ftype, expected) in [
            (38u32, Some("MXFP4_MOE")),
            (39, Some("NVFP4")),
            (40, Some("Q1_0")),
            (41, Some("Q2_0")),
            (42, Some("F8_E4M3")),
            (1024, None),
        ] {
            let mut fb = GgufBuilder::new(3);
            fb.kv_u32("general.file_type", ftype);
            let (fbytes, _, flen) = fb.finish(&[]);
            let fparsed =
                parse_gguf(Cursor::new(fbytes), flen).expect("file_type test GGUF should parse");
            assert_eq!(fparsed.model.quantization.as_deref(), expected);
        }

        // Corrupt ggml_type (> 255) still rejected cleanly.
        let mut corrupt_type = GgufBuilder::new(3);
        corrupt_type.tensor("bad", &[4], 300, 0);
        let (cbytes, _, clen) = corrupt_type.finish(&[]);
        let err = parse_gguf(Cursor::new(cbytes), clen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
    }

    /// Verifies truncated GGUFs where `tensor_data_start + offset + byte_extent > file_len` fail with zero weight reads, and oversized URLs are suppressed without prefix validation.
    ///
    /// Accepts no arguments. Panics if truncated weight sections or oversized URLs pass validation.
    #[test]
    fn gguf_rejects_truncated_tensor_extents_and_suppresses_oversized_urls() {
        // 1. Truncated GGUF: tensor is F32 [1024] = 4096 bytes at offset 0.
        //    File ends 100 bytes past tensor_data_start (so offset=0 < file_len, yet 4096 bytes don't fit!).
        let mut b = GgufBuilder::new(3);
        b.kv_u32("general.alignment", 64);
        b.tensor("w", &[1024], 0, 0); // 4096 bytes of F32
        let (bytes, header_end, valid_file_len) = b.finish(&[0xAB; 256]);
        let tensor_data_start = align_up_checked(header_end, 64).unwrap();
        assert_eq!(valid_file_len, tensor_data_start + 4096);

        // Truncated by 1 byte -> MUST fail with model_header_malformed and 0 weight bytes read!
        let (tracked_trunc, stats_trunc) = TrackedReader::new(bytes.clone());
        let err = parse_gguf(tracked_trunc, valid_file_len - 1).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
        assert_eq!(stats_trunc.borrow().max_read_end, header_end);

        // Exact valid_file_len -> succeeds with 0 weight bytes read!
        let (tracked_ok, stats_ok) = TrackedReader::new(bytes);
        let parsed = parse_gguf(tracked_ok, valid_file_len).expect("exact extent should pass");
        assert_eq!(stats_ok.borrow().max_read_end, header_end);
        assert_eq!(parsed.tensor_count, Some(1));

        // 2. Invalid general.alignment (0 or non-multiple of 8) rejected.
        for bad_align in [0u32, 4, 12, 33] {
            let mut ab = GgufBuilder::new(3);
            ab.kv_u32("general.alignment", bad_align);
            let (abytes, _, alen) = ab.finish(&[]);
            let err = parse_gguf(Cursor::new(abytes), alen).unwrap_err();
            assert_eq!(err.code, "model_header_malformed");
        }

        // 3. Unaligned block-quantized row dimension (`Q4_K` blck=256 with dim0=100) rejected.
        let mut bad_dim = GgufBuilder::new(3);
        bad_dim.tensor("bad_q4k", &[100, 4], 12, 0);
        let (dbytes, _, dlen) = bad_dim.finish(&[0u8; 4096]);
        let err = parse_gguf(Cursor::new(dbytes), dlen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // 4. Oversized general.repo_url (> GGUF_MAX_URL_BYTES) with a valid HF prefix and invalid suffix
        //    is discarded and suppressed (`huggingface_repo == None`), never validated on a truncated prefix!
        let oversized_url = format!(
            "https://huggingface.co/org/repo?evil={}",
            "x".repeat(GGUF_MAX_URL_BYTES + 200)
        );
        let mut ub = GgufBuilder::new(3);
        ub.kv_string("general.repo_url", &oversized_url);
        ub.kv_string(
            "general.base_model.0.repo_url",
            &format!(
                "https://huggingface.co/base/model/{}",
                "y".repeat(GGUF_MAX_BASE_MODEL_URL_BYTES + 50)
            ),
        );
        let (ubytes, uend, ulen) = ub.finish(&[]);
        let (utracked, ustats) = TrackedReader::new(ubytes);
        let uparsed = parse_gguf(utracked, ulen).expect("oversized URL GGUF should still parse");
        assert_eq!(ustats.borrow().max_read_end, uend);
        assert_eq!(uparsed.model.huggingface_repo, None);
        assert_eq!(uparsed.model.base_model, None);

        // 5. Overlapping weight ranges (two non-empty tensors sharing offset 0) fail closed with 0 weight reads.
        let mut overlap_same = GgufBuilder::new(3);
        overlap_same.tensor("a", &[16], 0, 0); // 64 bytes at [0..64]
        overlap_same.tensor("b", &[16], 0, 0); // overlaps [0..64]!
        let (obytes, oend, olen) = overlap_same.finish(&[0u8; 512]);
        let (otracked, ostats) = TrackedReader::new(obytes);
        let err = parse_gguf(otracked, olen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
        assert_eq!(ostats.borrow().max_read_end, oend);

        // 6. Partially overlapping / out-of-order second tensor fails closed.
        let mut overlap_partial = GgufBuilder::new(3);
        overlap_partial.tensor("a", &[1024], 0, 0); // 4096 bytes at [0..4096]
        overlap_partial.tensor("b", &[16], 0, 32); // overlaps inside [0..4096]!
        let (pbytes, _, plen) = overlap_partial.finish(&[0u8; 8192]);
        let err = parse_gguf(Cursor::new(pbytes), plen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // 7. Gap between two known tensors fails closed (gguf.cpp exact contiguous alignment).
        let mut gap_b = GgufBuilder::new(3);
        gap_b.tensor("a", &[16], 0, 0); // 64 bytes -> next expected offset is 64
        gap_b.tensor("b", &[16], 0, 128); // skips [64..128]
        let (gbytes, _, glen) = gap_b.finish(&[0u8; 512]);
        let err = parse_gguf(Cursor::new(gbytes), glen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // 8. Backwards offset after an unknown future ggml_type fails closed.
        let mut back_after_future = GgufBuilder::new(3);
        back_after_future.tensor_auto("k0", &[16], 0); // [0..64]
        back_after_future.tensor("f1", &[16], 44, 64); // unknown future at 64
        back_after_future.tensor("bad_back", &[16], 0, 32); // backwards into k0!
        let (bbytes, _, blen) = back_after_future.finish(&[0u8; 512]);
        let err = parse_gguf(Cursor::new(bbytes), blen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
    }

    /// Verifies 150,000-token `tokenizer.ggml.tokens` uses <100 `read()` calls and reads 0 payload bytes.
    ///
    /// Accepts no arguments. Panics if `read()` count, `vocab_size`, seek count, or zero-overshoot fails.
    #[test]
    fn gguf_skips_150k_vocab_tokens_with_buffered_reads_and_zero_payload_overshoot() {
        // Case 1: 150k tokens followed by a tensor header + sentinel weight bytes.
        let mut b = GgufBuilder::new(3);
        b.kv_string("general.architecture", "llama");
        b.kv_repeated_string_array("tokenizer.ggml.tokens", 150_000, "tok");
        b.tensor("token_embd.weight", &[4096, 150_000], 12, 0);

        let payload = vec![0x55; 8192];
        let (bytes, header_end, valid_file_len) = b.finish(&payload);
        let (tracked, stats) = TrackedReader::new(bytes);

        let parsed = parse_gguf(tracked, valid_file_len).expect("150k vocab GGUF should parse");
        assert_eq!(parsed.model.vocab_size, Some(150_000));
        assert_eq!(stats.borrow().max_read_end, header_end);
        assert_eq!(stats.borrow().seek_calls, 0);
        assert!(
            stats.borrow().read_calls < 100,
            "expected < 100 underlying read() calls for 150k vocab, got {}",
            stats.borrow().read_calls
        );
        assert_eq!(parsed.counters.seeks_issued, 0);
        assert_eq!(parsed.counters.metadata_bytes_examined, header_end);

        // Case 2: 0 tensors — sentinel payload bytes IMMEDIATELY follow the final token string!
        let mut b2 = GgufBuilder::new(3);
        b2.kv_repeated_string_array("tokenizer.ggml.tokens", 150_000, "abcde");
        let (bytes2, header_end2, valid_file_len2) = b2.finish(&[0xDE; 4096]);
        let (tracked2, stats2) = TrackedReader::new(bytes2);
        let parsed2 = parse_gguf(tracked2, valid_file_len2).expect("vocab-only GGUF should parse");
        assert_eq!(parsed2.model.vocab_size, Some(150_000));
        assert_eq!(stats2.borrow().max_read_end, header_end2);
        assert!(
            stats2.borrow().read_calls < 100,
            "expected < 100 read() calls, got {}",
            stats2.borrow().read_calls
        );
    }

    /// Verifies GGUF v2 extensionless Ollama blob parsing, 0-based split.no normalization, and clip projector hints.
    ///
    /// Accepts no arguments. Panics if shard indexing or projector/adapter fields mismatch.
    #[test]
    fn gguf_v2_split_shard_and_projector_and_adapter_semantics() {
        let mut b = GgufBuilder::new(2);
        b.kv_string("general.architecture", "clip");
        b.kv_bool("clip.has_vision_encoder", true);
        b.kv_bool("clip.has_audio_encoder", true);
        b.kv_u16("split.no", 0);
        b.kv_u16("split.count", 4);
        b.tensor("v.patch_embd.weight", &[768, 3, 14, 14], 1, 0);

        let (bytes, header_end, valid_file_len) = b.finish(&[0xCC; 128]);
        let (tracked, stats) = TrackedReader::new(bytes);
        let parsed =
            parse_gguf(tracked, valid_file_len).expect("GGUF v2 projector shard should parse");

        assert_eq!(stats.borrow().max_read_end, header_end);
        assert_eq!(parsed.model.format_version.as_deref(), Some("v2"));
        assert_eq!(parsed.model.task.as_deref(), Some("projector"));
        assert_eq!(parsed.model.capabilities, vec!["vision_projector"]);
        assert_eq!(
            parsed.model.modalities,
            Some(ModelModalities {
                inputs: vec!["audio".to_string(), "image".to_string()],
                outputs: vec!["embedding".to_string()],
            })
        );
        assert_eq!(
            parsed.model.shard,
            Some(ModelShard {
                index: 1,
                count: 4,
                complete: false,
            })
        );

        // Adapter file test.
        let mut adapter = GgufBuilder::new(3);
        adapter.kv_string("general.architecture", "llama");
        adapter.kv_string("general.type", "adapter");
        adapter.tensor("blk.0.attn_q.weight.lora_a", &[16, 4096], 1, 0);
        let (abytes, _, alen) = adapter.finish(&[]);
        let aparsed = parse_gguf(Cursor::new(abytes), alen).expect("GGUF adapter should parse");
        assert_eq!(aparsed.model.task.as_deref(), Some("adapter"));
        assert_eq!(aparsed.model.capabilities, vec!["lora_adapter"]);
    }

    /// Verifies malformed, overflow, invalid split.no, and cap-exceeded GGUF inputs fail cleanly.
    ///
    /// Accepts no arguments. Panics if any adversarial input succeeds or returns the wrong error code.
    #[test]
    fn gguf_rejects_malformed_overflow_and_cap_exceeded_inputs() {
        // Invalid magic.
        let bad_magic = b"NOPE\x03\x00\x00\x00".to_vec();
        let err = parse_gguf(Cursor::new(bad_magic.clone()), bad_magic.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Unsupported version 1.
        let (v1_bytes, _, v1_len) = GgufBuilder::new(1).finish(&[]);
        let err = parse_gguf(Cursor::new(v1_bytes), v1_len).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Tensor count exceeding cap.
        let mut over_tensors = Vec::new();
        over_tensors.extend_from_slice(b"GGUF");
        over_tensors.extend_from_slice(&3u32.to_le_bytes());
        over_tensors.extend_from_slice(&(GGUF_MAX_TENSOR_COUNT + 1).to_le_bytes());
        over_tensors.extend_from_slice(&0u64.to_le_bytes());
        let err =
            parse_gguf(Cursor::new(over_tensors.clone()), over_tensors.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        // KV count exceeding cap.
        let mut over_kvs = Vec::new();
        over_kvs.extend_from_slice(b"GGUF");
        over_kvs.extend_from_slice(&3u32.to_le_bytes());
        over_kvs.extend_from_slice(&0u64.to_le_bytes());
        over_kvs.extend_from_slice(&(GGUF_MAX_KV_COUNT + 1).to_le_bytes());
        let err = parse_gguf(Cursor::new(over_kvs.clone()), over_kvs.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        // split.no >= split.count rejected.
        let mut bad_split = GgufBuilder::new(3);
        bad_split.kv_u16("split.no", 3);
        bad_split.kv_u16("split.count", 3);
        let (sbytes, _, slen) = bad_split.finish(&[]);
        let err = parse_gguf(Cursor::new(sbytes), slen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Tensor dimension product overflow rejected.
        let mut overflow = GgufBuilder::new(3);
        overflow.tensor("huge", &[u64::MAX, 2], 0, 0);
        let (obytes, _, olen) = overflow.finish(&[]);
        let err = parse_gguf(Cursor::new(obytes), olen).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Metadata read cap exceeded via declared giant string within synthetic file_len.
        let mut over_cap = Vec::new();
        over_cap.extend_from_slice(b"GGUF");
        over_cap.extend_from_slice(&3u32.to_le_bytes());
        over_cap.extend_from_slice(&0u64.to_le_bytes());
        over_cap.extend_from_slice(&1u64.to_le_bytes());
        GgufBuilder::push_str(&mut over_cap, "general.custom_blob");
        over_cap.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        over_cap.extend_from_slice(&(GGUF_MAX_READ_BYTES + 1).to_le_bytes());
        let err = parse_gguf(Cursor::new(over_cap), GGUF_MAX_READ_BYTES + 1024).unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        // Invalid UTF-8 key rejected.
        let mut bad_utf8_key = Vec::new();
        bad_utf8_key.extend_from_slice(b"GGUF");
        bad_utf8_key.extend_from_slice(&3u32.to_le_bytes());
        bad_utf8_key.extend_from_slice(&0u64.to_le_bytes());
        bad_utf8_key.extend_from_slice(&1u64.to_le_bytes());
        bad_utf8_key.extend_from_slice(&2u64.to_le_bytes());
        bad_utf8_key.extend_from_slice(&[0xFF, 0xFE]);
        bad_utf8_key.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
        bad_utf8_key.extend_from_slice(&0u32.to_le_bytes());
        let err =
            parse_gguf(Cursor::new(bad_utf8_key.clone()), bad_utf8_key.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Nested array exceeding max depth 8 rejected.
        let mut deep_arr = Vec::new();
        deep_arr.extend_from_slice(b"GGUF");
        deep_arr.extend_from_slice(&3u32.to_le_bytes());
        deep_arr.extend_from_slice(&0u64.to_le_bytes());
        deep_arr.extend_from_slice(&1u64.to_le_bytes());
        GgufBuilder::push_str(&mut deep_arr, "custom.nested");
        deep_arr.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        for _ in 0..=GGUF_MAX_ARRAY_DEPTH {
            deep_arr.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
            deep_arr.extend_from_slice(&1u64.to_le_bytes());
        }
        deep_arr.extend_from_slice(&GGUF_TYPE_UINT8.to_le_bytes());
        deep_arr.extend_from_slice(&0u64.to_le_bytes());
        let err = parse_gguf(Cursor::new(deep_arr.clone()), deep_arr.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
    }

    /// Verifies extensionless Ollama blob GGUF parsing and embedding/reranker tag inference.
    ///
    /// Accepts no arguments. Panics if tag-derived tasks/modalities or tag capping fail.
    #[test]
    fn gguf_parses_extensionless_ollama_blob_and_tag_hints() {
        let mut b = GgufBuilder::new(3);
        b.kv_string("general.architecture", "nomic-bert");
        b.kv_string("general.name", "nomic-embed-text");
        b.kv_u32("nomic-bert.context_length", 8192);
        b.kv_u32("general.file_type", 7); // Q8_0
        let mut many_tags: Vec<String> = (0..40).map(|i| format!("tag-{i}")).collect();
        many_tags[0] = "embedding".to_string();
        let tag_refs: Vec<&str> = many_tags.iter().map(String::as_str).collect();
        b.kv_string_array("general.tags", &tag_refs);
        // Q8_0: blck=32, type_size=34 -> [64, 8] = (64/32) * 8 * 34 = 544 bytes.
        b.tensor("blk.0.ffn_up.weight", &[64, 8], 8, 0);

        let (mut bytes, header_end, valid_file_len) = b.finish(&[]);
        bytes.resize(valid_file_len as usize, 0u8);
        // Write to an extensionless `sha256-...` file inside a temp dir to mimic Ollama blobs.
        let dir = crate::shape::io::canonical_temp_dir();
        let blob_path = dir.join(format!("sha256-gguf-unit-{}", std::process::id()));
        std::fs::write(&blob_path, &bytes).expect("write synthetic ollama blob");
        let file = std::fs::File::open(&blob_path).expect("open synthetic ollama blob");
        let parsed =
            parse_gguf(file, valid_file_len).expect("extensionless ollama blob should parse");
        let _ = std::fs::remove_file(&blob_path);

        assert_eq!(parsed.counters.metadata_bytes_examined, header_end);
        assert_eq!(parsed.model.architecture.as_deref(), Some("nomic-bert"));
        assert_eq!(parsed.model.context_length, Some(8192));
        assert_eq!(parsed.model.quantization.as_deref(), Some("Q8_0"));
        assert_eq!(parsed.model.task.as_deref(), Some("feature_extraction"));
        assert_eq!(
            parsed.model.modalities,
            Some(ModelModalities {
                inputs: vec!["text".to_string()],
                outputs: vec!["embedding".to_string()],
            })
        );
        assert_eq!(parsed.model.capabilities, vec!["quantized"]);
    }
}
