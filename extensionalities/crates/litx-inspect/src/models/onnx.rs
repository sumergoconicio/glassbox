//! Module: glassbox-inspect pure-Rust seek-skipping ONNX Protobuf wire reader.
//! File: models/onnx.rs.
//! Responsibility: Walk ONNX `ModelProto`, `GraphProto`, `TensorProto`, `SparseTensorProto`, `NodeProto`, nested subgraphs, and `FunctionProto` wire fields over a bounded cursor while seek-skipping embedded tensor weight payloads, tracking `com.microsoft::MatMulNBits` logical dimensions and consumer roles, and certifying external sidecar byte requirements.

use crate::models::{
    ModelEmbeddedDescription, ModelFactSource, ModelFormatKind, ModelMetadata, ModelParseResult,
    ModelReadCounters, ModelReaderError, OnnxExternalDataRef, OnnxSummary, OnnxTensorDesc,
};
use crate::reports::{Diagnostic, DiagnosticSeverity, DiagnosticStage};
use crate::shape::io::{BoundedSeekCursor, ShapeIoError};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, Read, Seek};

/// Maximum cumulative metadata bytes examined when scanning an ONNX Protobuf stream (16 MiB).
pub(crate) const ONNX_MAX_READ_BYTES: u64 = 16 << 20;
/// Maximum explicit seeks permitted when skipping embedded ONNX tensor payloads.
pub(crate) const ONNX_MAX_SEEKS: usize = 16_384;
/// Maximum Protobuf submessage nesting depth admitted during ONNX inspection.
pub(crate) const ONNX_MAX_DEPTH: usize = 16;
/// Maximum nested subgraph recursion depth admitted before marking nested external/role analysis incomplete.
pub(crate) const ONNX_MAX_SUBGRAPH_DEPTH: usize = 4;
/// Maximum total Protobuf wire fields and packed dim elements traversed per ONNX stream.
pub(crate) const ONNX_MAX_ELEMENTS: u64 = 500_000;
/// Maximum graph input or output descriptors retained per ONNX model.
pub(crate) const ONNX_MAX_IO_DESCRIPTORS: usize = 64;
/// Maximum candidate `GraphProto.input` descriptors buffered before initializer filtering.
pub(crate) const ONNX_MAX_CANDIDATE_INPUTS: usize = 4_096;
/// Maximum `opset_import` entries retained per ONNX model.
pub(crate) const ONNX_MAX_OPSETS: usize = 64;
/// Maximum distinct operator types retained in the node op histogram.
pub(crate) const ONNX_MAX_DISTINCT_OPS: usize = 512;
/// Maximum distinct initializer names retained for order-independent input filtering.
pub(crate) const ONNX_MAX_INITIALIZER_NAMES: usize = 65_536;
/// Maximum cumulative UTF-8 bytes retained across initializer names (4 MiB).
pub(crate) const ONNX_MAX_INITIALIZER_NAME_BYTES: usize = 4 << 20;
/// Maximum distinct regular consumer tensor names retained for `MatMulNBits` role tracking.
pub(crate) const ONNX_MAX_REGULAR_CONSUMERS: usize = 65_536;
/// Maximum cumulative UTF-8 bytes retained across regular consumer names (4 MiB).
pub(crate) const ONNX_MAX_REGULAR_CONSUMER_BYTES: usize = 4 << 20;
/// Maximum inputs buffered per individual `NodeProto` while classifying operand roles.
const ONNX_MAX_NODE_INPUTS_BUFFERED: usize = 1_024;
/// Maximum unique external `.onnx_data` sidecar filenames retained per ONNX model.
pub(crate) const ONNX_MAX_EXTERNAL_DATA_FILES: usize = 256;
/// Maximum number of dimensions admitted per tensor shape or initializer.
const ONNX_MAX_TENSOR_DIMS: usize = 64;
/// Maximum valid ONNX IR version accepted for `ModelProto` confirmation.
const ONNX_MAX_IR_VERSION: i64 = 32;
/// Maximum Protobuf field number (`2^29 - 1`).
const PROTO_MAX_FIELD_NUMBER: u64 = 536_870_911;
/// Threshold below which non-payload metadata strings are discarded sequentially instead of seeking.
const SMALL_METADATA_DISCARD_THRESHOLD: u64 = 256;
/// Maximum byte window prefetched across guaranteed weight-free submessages (64 KiB).
const WEIGHT_FREE_PREFETCH_CAP: u64 = 64 * 1024;
/// Maximum byte length of pure-metadata strings/attributes prefetched and discarded in-buffer (4 KiB).
const INLINE_METADATA_PREFETCH_CAP: u64 = 4096;
/// Maximum byte length of `GraphProto.value_info` / non-weight entries discarded in-buffer (512 B).
const VALUE_INFO_INLINE_DISCARD_CAP: u64 = 512;
/// Minimum remaining metadata byte budget required before discarding `value_info` entries in-buffer (4 MiB).
const VALUE_INFO_DISCARD_MIN_BUDGET: u64 = 4 << 20;

/// Extended ONNX parse output pairing [`ModelParseResult`] with deduplicated external weight sidecars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OnnxParseOutput {
    pub(crate) parse: ModelParseResult,
    /// Deduplicated external `.onnx_data` sidecar requirements with minimum required byte lengths.
    pub(crate) external_data: Vec<OnnxExternalDataRef>,
    /// `true` iff every external weight reference had valid safe paths and exact checked bounds within traversal caps.
    pub(crate) external_data_complete: bool,
}

/// Configurable traversal bounds for [`parse_onnx_with_limits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OnnxLimits {
    max_read_bytes: u64,
    max_seeks: usize,
    max_depth: usize,
    max_subgraph_depth: usize,
    max_elements: u64,
    max_regular_consumers: usize,
}

impl Default for OnnxLimits {
    /// Returns the production ONNX safety caps (`16 MiB`, `16_384` seeks, depth `16`, subgraph depth `4`, `500_000` elements, `65_536` consumer roles).
    ///
    /// Accepts no arguments. Returns [`OnnxLimits`]. Performs no I/O and cannot fail.
    fn default() -> Self {
        Self {
            max_read_bytes: ONNX_MAX_READ_BYTES,
            max_seeks: ONNX_MAX_SEEKS,
            max_depth: ONNX_MAX_DEPTH,
            max_subgraph_depth: ONNX_MAX_SUBGRAPH_DEPTH,
            max_elements: ONNX_MAX_ELEMENTS,
            max_regular_consumers: ONNX_MAX_REGULAR_CONSUMERS,
        }
    }
}

/// Distinguishes top-level `ModelProto.graph` from nested subgraphs and function/training bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphScope {
    /// Root `ModelProto.graph`: contributes to counts, I/O, dtypes, initializers, consumer roles, and external data.
    Root,
    /// Nested control-flow subgraph (`AttributeProto.g` / `graphs`): contributes to consumer roles and external data.
    Subgraph,
    /// `FunctionProto` or `TrainingInfoProto` body: contributes only to external-data discovery.
    IsolatedExternalOnly,
}

/// Internal wire-walker error distinguishing cap hits, malformed wire streams, and disk I/O errors.
#[derive(Debug)]
enum WalkError {
    CapExceeded(&'static str),
    Malformed(String),
    Io(io::ErrorKind),
}

/// Outcome of parsing one `TensorProto.external_data` `StringStringEntryProto` entry.
#[derive(Debug)]
enum ExternalEntry {
    Pair(String, String),
    Oversized,
    Incomplete,
}

/// Summary extracted from one `TensorProto` submessage without reading weight payload bytes.
#[derive(Debug)]
struct ParsedTensor {
    name: Option<String>,
    name_oversized: bool,
    elem_count: Option<u64>,
    #[allow(dead_code)]
    data_type_code: Option<i32>,
    data_type: Option<&'static str>,
    unpacked_aborted: bool,
}

/// Mutable state accumulated across an ONNX `ModelProto` wire walk.
#[derive(Debug, Default)]
struct OnnxState {
    ir_version: Option<i64>,
    saw_opset: bool,
    saw_graph: bool,
    producer_name: Option<String>,
    producer_version: Option<String>,
    domain: Option<String>,
    model_version: Option<i64>,
    graph_name: Option<String>,
    opsets: BTreeMap<String, i64>,
    node_count: u64,
    initializer_count: u64,
    has_sparse_initializers: bool,
    op_counts: BTreeMap<String, u64>,
    has_quant_ops: bool,
    has_ms_matmul_nbits: bool,
    matmul_nbits_bits: Option<i64>,
    matmul_nbits_bits_mixed: bool,
    matmul_nbits_ambiguous: bool,
    matmul_nbits_weights: BTreeMap<String, u64>,
    matmul_nbits_bookkeeping: HashSet<String>,
    regular_consumers: HashSet<String>,
    regular_consumer_bytes: usize,
    consumer_roles_incomplete: bool,
    named_initializers: HashMap<String, u64>,
    named_initializer_bytes: usize,
    unnamed_raw_params: u64,
    overflow_raw_params: u64,
    initializer_names_saturated: bool,
    dtypes: BTreeMap<String, u64>,
    dtype_params: BTreeMap<&'static str, u64>,
    candidate_inputs: Vec<OnnxTensorDesc>,
    candidate_inputs_overflowed: bool,
    outputs: Vec<OnnxTensorDesc>,
    io_truncated: bool,
    external_weights: bool,
    external_data: BTreeMap<String, u64>,
    external_data_complete: bool,
    external_data_overflowed: bool,
    unsafe_external_path_reported: bool,
    invalid_external_range_reported: bool,
    subgraph_depth_cap_reported: bool,
    unpacked_payload_seen: bool,
    unpacked_payload_warning_reported: bool,
    params_unreliable: bool,
    partial: bool,
    cap_hit: bool,
    elements: u64,
    max_elements: u64,
    max_depth: usize,
    max_subgraph_depth: usize,
    max_regular_consumers: usize,
    model_architecture: Option<String>,
    model_task: Option<String>,
    model_license: Option<String>,
    model_base_model: Option<String>,
    model_hf_repo: Option<String>,
    model_quantization: Option<String>,
    desc_title: Option<String>,
    desc_authors: Vec<String>,
    desc_producer: Option<String>,
    diagnostics: Vec<Diagnostic>,
}

impl OnnxState {
    /// Creates a new traversal state configured with the supplied traversal limits.
    ///
    /// Accepts `limits`. Returns an empty [`OnnxState`] with `external_data_complete = true`.
    /// Performs no I/O and cannot fail.
    fn new(limits: OnnxLimits) -> Self {
        Self {
            max_elements: limits.max_elements,
            max_depth: limits.max_depth,
            max_subgraph_depth: limits.max_subgraph_depth,
            max_regular_consumers: limits.max_regular_consumers,
            external_data_complete: true,
            ..Self::default()
        }
    }

    /// Reports whether the stream has already been confirmed as a valid ONNX `ModelProto`.
    ///
    /// Accepts `&self`. Returns `true` when `ir_version` lies in `1..=32` and at least
    /// one `opset_import` or `graph` submessage has been observed. Performs no I/O and cannot fail.
    fn is_confirmed(&self) -> bool {
        self.ir_version
            .is_some_and(|v| (1..=ONNX_MAX_IR_VERSION).contains(&v))
            && (self.saw_opset || self.saw_graph)
    }

    /// Increments the traversed Protobuf element counter and enforces `max_elements`.
    ///
    /// Accepts `&mut self`. Returns `Ok(())` while within cap, or `Err(WalkError::CapExceeded)`
    /// once `elements` exceeds `max_elements`. Performs no I/O.
    fn bump_element(&mut self) -> Result<(), WalkError> {
        self.elements = self.elements.saturating_add(1);
        if self.elements > self.max_elements {
            return Err(WalkError::CapExceeded("element cap exceeded"));
        }
        Ok(())
    }

    /// Records a single metadata-stage warning diagnostic.
    ///
    /// Accepts `&mut self`, a stable `code`, and a content-free `message`.
    /// Appends the [`Diagnostic`] to `self.diagnostics`. Performs no I/O and cannot fail.
    fn push_warning(&mut self, code: &str, message: impl Into<String>) {
        self.diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Metadata,
            severity: DiagnosticSeverity::Warning,
            code: code.to_owned(),
            message: message.into(),
            unit_index: None,
        });
    }

    /// Records that nested subgraph recursion exceeded `max_subgraph_depth`.
    ///
    /// Accepts `&mut self`. Marks `external_data_complete = false`, `consumer_roles_incomplete = true`,
    /// `partial = true`, and emits a deduplicated `metadata_cap_exceeded` warning. Performs no I/O.
    fn mark_subgraph_depth_exceeded(&mut self) {
        self.external_data_complete = false;
        self.consumer_roles_incomplete = true;
        self.partial = true;
        if !self.subgraph_depth_cap_reported {
            self.subgraph_depth_cap_reported = true;
            self.push_warning(
                "metadata_cap_exceeded",
                "ONNX nested subgraph recursion depth cap exceeded; nested external-data and consumer-role analysis incomplete",
            );
        }
    }

    /// Records a tensor name as consumed by a regular (non-`MatMulNBits`-bookkeeping) operand slot.
    ///
    /// Accepts `&mut self` and non-empty tensor `name`. Enforces `max_regular_consumers` and
    /// [`ONNX_MAX_REGULAR_CONSUMER_BYTES`], setting `consumer_roles_incomplete = true` if the
    /// bounded consumer-role set saturates. Performs no I/O and cannot fail.
    fn record_regular_consumer(&mut self, name: &str) {
        if name.is_empty() || self.regular_consumers.contains(name) {
            return;
        }
        let next_bytes = self.regular_consumer_bytes.saturating_add(name.len());
        if self.regular_consumers.len() < self.max_regular_consumers
            && next_bytes <= ONNX_MAX_REGULAR_CONSUMER_BYTES
        {
            self.regular_consumer_bytes = next_bytes;
            self.regular_consumers.insert(name.to_owned());
        } else {
            self.consumer_roles_incomplete = true;
        }
    }

    /// Records a bounded initializer name and its raw element count for later parameter accounting.
    ///
    /// Accepts `&mut self`, optional initializer `name`, and optional `raw_elem_count`.
    /// Enforces [`ONNX_MAX_INITIALIZER_NAMES`] and [`ONNX_MAX_INITIALIZER_NAME_BYTES`], setting
    /// `initializer_names_saturated` on saturation and `params_unreliable` on arithmetic overflow.
    /// Performs no I/O and cannot fail.
    fn record_initializer(&mut self, name: Option<String>, raw_elem_count: Option<u64>) {
        let count = match raw_elem_count {
            Some(c) => c,
            None => {
                self.params_unreliable = true;
                0
            }
        };
        let Some(name) = name.filter(|s| !s.is_empty()) else {
            match self.unnamed_raw_params.checked_add(count) {
                Some(sum) => self.unnamed_raw_params = sum,
                None => self.params_unreliable = true,
            }
            return;
        };

        if let Some(existing) = self.named_initializers.get_mut(&name) {
            match existing.checked_add(count) {
                Some(sum) => *existing = sum,
                None => self.params_unreliable = true,
            }
            return;
        }

        let next_bytes = self.named_initializer_bytes.saturating_add(name.len());
        if self.named_initializers.len() < ONNX_MAX_INITIALIZER_NAMES
            && next_bytes <= ONNX_MAX_INITIALIZER_NAME_BYTES
        {
            self.named_initializer_bytes = next_bytes;
            self.named_initializers.insert(name, count);
        } else {
            self.initializer_names_saturated = true;
            match self.overflow_raw_params.checked_add(count) {
                Some(sum) => self.overflow_raw_params = sum,
                None => self.params_unreliable = true,
            }
        }
    }

    /// Marks external-data range metadata invalid/incomplete and emits a deduplicated warning.
    ///
    /// Accepts `&mut self` and a content-free diagnostic `message`. Sets `external_data_complete = false`
    /// and `partial = true`. Performs no I/O and cannot fail.
    fn mark_external_data_invalid_range(&mut self, message: &'static str) {
        self.external_data_complete = false;
        self.partial = true;
        if !self.invalid_external_range_reported {
            self.invalid_external_range_reported = true;
            self.push_warning("model_external_data_invalid_range", message);
        }
    }

    /// Records a validated external `.onnx_data` reference with its checked minimum required byte length.
    ///
    /// Accepts `&mut self`, raw `location`, optional `offset` / `length` strings, and optional
    /// `min_storage_bytes` computed from the tensor's `dims` and `data_type`. Rejects unsafe
    /// paths containing `..`, leading `/` or `\`, or path separators; ALWAYS requires
    /// `min_storage_bytes` to be `Some` before certifying any sidecar range (rejecting `STRING`,
    /// `UNDEFINED`, unknown dtypes, or overflowed dims even when explicit `length` is given);
    /// computes `offset + min_storage_bytes` when `length` is omitted; rejects explicit
    /// `length < min_storage_bytes`, parse failures, or arithmetic overflow (marking
    /// `external_data_complete = false`). Performs no I/O and cannot fail.
    fn record_external_data(
        &mut self,
        location: &str,
        offset: Option<&str>,
        length: Option<&str>,
        min_storage_bytes: Option<u64>,
    ) {
        self.external_weights = true;
        if !is_safe_external_location(location) {
            self.external_data_complete = false;
            self.partial = true;
            if !self.unsafe_external_path_reported {
                self.unsafe_external_path_reported = true;
                self.push_warning(
                    "model_external_data_unsafe_path",
                    "ONNX external_data location contains an unsafe path component and was rejected",
                );
            }
            return;
        }

        let Some(min_bytes) = min_storage_bytes else {
            self.mark_external_data_invalid_range(
                "ONNX external_data references a tensor whose minimum storage size cannot be verified",
            );
            return;
        };

        let parsed_offset = match offset {
            None => 0u64,
            Some(raw) => match raw.trim().parse::<u64>() {
                Ok(val) => val,
                Err(_) => {
                    self.mark_external_data_invalid_range(
                        "ONNX external_data offset is not a valid unsigned 64-bit integer",
                    );
                    return;
                }
            },
        };

        let required_bytes = match length {
            Some(raw) => {
                let Ok(parsed_len) = raw.trim().parse::<u64>() else {
                    self.mark_external_data_invalid_range(
                        "ONNX external_data length is not a valid unsigned 64-bit integer",
                    );
                    return;
                };
                if parsed_len < min_bytes {
                    self.mark_external_data_invalid_range(
                        "ONNX external_data length is smaller than minimum tensor storage size",
                    );
                    return;
                }
                parsed_len
            }
            None => min_bytes,
        };

        let Some(required_end) = parsed_offset.checked_add(required_bytes) else {
            self.mark_external_data_invalid_range(
                "ONNX external_data offset + required storage bytes overflowed u64",
            );
            return;
        };

        if let Some(existing) = self.external_data.get_mut(location) {
            if required_end > *existing {
                *existing = required_end;
            }
        } else if self.external_data.len() < ONNX_MAX_EXTERNAL_DATA_FILES {
            self.external_data.insert(location.to_owned(), required_end);
        } else {
            self.external_data_complete = false;
            if !self.external_data_overflowed {
                self.external_data_overflowed = true;
                self.partial = true;
                self.push_warning(
                    "metadata_cap_exceeded",
                    "ONNX external_data unique file limit (256) exceeded; additional sidecar paths omitted",
                );
            }
        }
    }
}

/// Parses ONNX graph metadata from a seekable reader while seek-skipping tensor weight payloads.
///
/// Accepts any `R: Read + Seek` positioned at offset `0` and its known `file_len`.
/// Returns a populated [`ModelParseResult`] on valid ONNX `ModelProto` streams,
/// or a typed [`ModelReaderError`] on malformed Protobuf wire data, unconfirmed
/// headers, or caps hit before `ModelProto` confirmation.
#[allow(dead_code)]
pub(crate) fn parse_onnx<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<ModelParseResult, ModelReaderError> {
    parse_onnx_with_external_data(reader, file_len).map(|out| out.parse)
}

/// Parses ONNX graph metadata together with deduplicated external `.onnx_data` sidecar requirements.
///
/// Accepts any `R: Read + Seek` positioned at offset `0` and its known `file_len`.
/// Returns an [`OnnxParseOutput`] containing the [`ModelParseResult`], sorted
/// deduplicated [`OnnxExternalDataRef`] sidecar requirements, and `external_data_complete`,
/// or a typed [`ModelReaderError`] on malformed Protobuf wire data, unconfirmed headers,
/// or caps hit before `ModelProto` confirmation.
pub(crate) fn parse_onnx_with_external_data<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<OnnxParseOutput, ModelReaderError> {
    parse_onnx_with_limits(reader, file_len, OnnxLimits::default())
}

/// Parses an ONNX Protobuf stream under explicit traversal budgets.
///
/// Accepts `reader`, `file_len`, and `limits`. Constructs an exact-read
/// [`BoundedSeekCursor`] (zero read-ahead) and walks `ModelProto` fields. Returns
/// [`OnnxParseOutput`] on valid confirmed streams (marking `partial = true` and
/// omitting incomplete totals on post-confirmation cap hits), or a typed
/// [`ModelReaderError`] on malformed streams, I/O errors, or pre-confirmation cap hits.
fn parse_onnx_with_limits<R: Read + Seek>(
    reader: R,
    file_len: u64,
    limits: OnnxLimits,
) -> Result<OnnxParseOutput, ModelReaderError> {
    if file_len == 0 {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "ONNX input file is empty",
        ));
    }

    let mut cursor =
        BoundedSeekCursor::new(reader, file_len, limits.max_read_bytes, limits.max_seeks);
    let mut state = OnnxState::new(limits);

    let walk_result = parse_model_proto(&mut cursor, &mut state);
    match walk_result {
        Ok(()) => {}
        Err(WalkError::CapExceeded(reason)) => {
            if !state.is_confirmed() {
                return Err(ModelReaderError::partial(
                    "model_header_cap_exceeded",
                    format!("ONNX traversal cap reached before ModelProto confirmation ({reason})"),
                ));
            }
            state.cap_hit = true;
            state.partial = true;
            state.params_unreliable = true;
            state.io_truncated = true;
            state.external_data_complete = false;
            state.consumer_roles_incomplete = true;
            state.push_warning(
                "metadata_cap_exceeded",
                format!(
                    "ONNX metadata traversal cap reached ({reason}); incomplete totals omitted"
                ),
            );
        }
        Err(WalkError::Malformed(detail)) => {
            return Err(ModelReaderError::fatal("model_header_malformed", detail));
        }
        Err(WalkError::Io(kind)) => {
            return Err(ModelReaderError::fatal(
                "model_io_error",
                format!("I/O error while reading ONNX stream: {kind}"),
            ));
        }
    }

    if !state.is_confirmed() {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "ONNX stream did not confirm a valid ModelProto (requires ir_version 1..=32 and graph or opset_import)",
        ));
    }

    let counters = ModelReadCounters {
        metadata_bytes_examined: cursor.bytes_examined(),
        seeks_issued: cursor.seeks_issued(),
    };
    Ok(finalize_onnx_output(state, counters))
}

/// Converts a [`ShapeIoError`] from [`BoundedSeekCursor`] into an internal [`WalkError`].
///
/// Accepts `err`. Returns `WalkError::CapExceeded` for byte/seek budget exhaustion,
/// `WalkError::Malformed` for bounds, submessage limit, varint, or unexpected-EOF errors,
/// and `WalkError::Io` for other underlying I/O errors. Performs no I/O.
fn map_io_error(err: ShapeIoError) -> WalkError {
    match err {
        ShapeIoError::SeekByteBudgetExceeded { .. } => {
            WalkError::CapExceeded("metadata read byte cap exceeded")
        }
        ShapeIoError::SeekCountBudgetExceeded { .. } => {
            WalkError::CapExceeded("explicit seek cap exceeded")
        }
        ShapeIoError::MalformedVarint => {
            WalkError::Malformed("malformed Protobuf varint in ONNX stream".to_owned())
        }
        ShapeIoError::OutOfBounds { .. } => {
            WalkError::Malformed("Protobuf length exceeds ONNX file bounds".to_owned())
        }
        ShapeIoError::LimitExceeded { .. } => {
            WalkError::Malformed("Protobuf field exceeds enclosing submessage boundary".to_owned())
        }
        ShapeIoError::Io(inner) if inner.kind() == io::ErrorKind::UnexpectedEof => {
            WalkError::Malformed("unexpected end of ONNX Protobuf stream".to_owned())
        }
        ShapeIoError::Io(inner) => WalkError::Io(inner.kind()),
        other => WalkError::Malformed(format!("ONNX reader error: {other}")),
    }
}

/// Reads and validates one Protobuf `(field_number, wire_type)` tag from `cursor`.
///
/// Accepts `cursor` and `state`. Increments the element cap counter, decodes a base-128
/// varint tag, and validates `field_number` (`1..=536_870_911`) and `wire_type` (`0..=5`).
/// Returns `Ok((field_number, wire_type))` or a [`WalkError`] on cap hit, malformed tag, or I/O error.
fn read_tag<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
) -> Result<(u32, u8), WalkError> {
    state.bump_element()?;
    let tag = cursor.read_varint_u64().map_err(map_io_error)?;
    let wire_type = (tag & 0x7) as u8;
    let field_number = tag >> 3;
    if field_number == 0 || field_number > PROTO_MAX_FIELD_NUMBER {
        return Err(WalkError::Malformed(
            "invalid Protobuf field number in ONNX stream".to_owned(),
        ));
    }
    if wire_type > 5 {
        return Err(WalkError::Malformed(format!(
            "invalid Protobuf wire type {wire_type} in ONNX stream"
        )));
    }
    Ok((field_number as u32, wire_type))
}

/// Reads a Protobuf wire-2 length prefix as `u64` and validates it fits within the active limit.
///
/// Accepts `cursor`. Returns the length in bytes or [`WalkError::Malformed`] / cap / I/O error.
fn read_length_prefix<R: Read + Seek>(cursor: &mut BoundedSeekCursor<R>) -> Result<u64, WalkError> {
    let len = cursor.read_varint_u64().map_err(map_io_error)?;
    if len > cursor.remaining_in_limit() {
        return Err(WalkError::Malformed(
            "Protobuf length-delimited field exceeds enclosing submessage boundary".to_owned(),
        ));
    }
    Ok(len)
}

/// Extends the cursor's safe prefetch window over a guaranteed weight-free submessage.
///
/// Accepts `cursor` (positioned at the start of the submessage inside `push_limit(len)`)
/// and `len`. Clamps prefetch to `min(len, remaining_read_budget, WEIGHT_FREE_PREFETCH_CAP)`
/// so weight-free submessages decode from a single `read()` syscall without exceeding budgets.
/// Performs no I/O and cannot fail.
fn extend_weight_free_window<R>(cursor: &mut BoundedSeekCursor<R>, len: u64) {
    let cap = len
        .min(WEIGHT_FREE_PREFETCH_CAP)
        .min(cursor.remaining_read_budget());
    if cap > 0 {
        cursor.extend_safe_buffer_end(cursor.position().saturating_add(cap));
    }
}

/// Extends the cursor's safe prefetch window by `bytes` ahead of the current position.
///
/// Accepts `cursor` and a schema-proven non-payload byte count `bytes`. Clamped to the active
/// submessage boundary by [`BoundedSeekCursor::extend_safe_buffer_end`]. Performs no I/O
/// and cannot fail.
fn extend_lookahead<R>(cursor: &mut BoundedSeekCursor<R>, bytes: u64) {
    if bytes > 0 {
        cursor.extend_safe_buffer_end(cursor.position().saturating_add(bytes));
    }
}

/// Proven non-payload lookahead bounds for a nested Protobuf submessage and its enclosing frames.
#[derive(Clone, Copy, Debug)]
struct LookaheadFrame {
    /// Minimum bytes before any tensor payload byte can start inside the current submessage.
    inner: u64,
    /// Minimum bytes before any tensor payload byte can start at the parent submessage boundary (`0` disables parent coalescing).
    parent: u64,
    /// Minimum bytes before any tensor payload byte can start at the grandparent submessage boundary (`0` disables grandparent coalescing).
    grandparent: u64,
}

/// Extends the cursor's safe prefetch window past a pure-metadata field of `field_bytes`,
/// coalescing into enclosing parent/grandparent proven non-payload windows when fewer than
/// `frame.inner` (or `frame.parent`) bytes remain before a submessage boundary.
///
/// Accepts `cursor`, `field_bytes` (known non-payload bytes starting at `cursor.position()`),
/// and [`LookaheadFrame`]. When `limit0 - field_end <= frame.inner`, no tensor payload byte
/// can start within `[field_end..limit0)`, so prefetch may safely coalesce up to `frame.parent`
/// bytes past `limit0` (and likewise into `limit2` when `limit1 - limit0 <= frame.parent`).
/// Performs no I/O and cannot fail.
fn extend_frame_lookahead<R>(
    cursor: &mut BoundedSeekCursor<R>,
    field_bytes: u64,
    frame: LookaheadFrame,
) {
    let limit0 = cursor.ancestor_limit(0);
    let Some(field_end) = cursor.position().checked_add(field_bytes) else {
        return;
    };
    if field_end > limit0 {
        return;
    }
    if field_end.saturating_add(frame.inner) < limit0 {
        cursor.extend_safe_buffer_end_within(field_end.saturating_add(frame.inner), limit0);
    } else if frame.parent > 0 {
        // At most `frame.inner` bytes remain in this submessage, so no tensor payload byte can
        // start inside `[field_end..limit0)`. Safely coalesce into the enclosing parent frame.
        let limit1 = cursor.ancestor_limit(1);
        if limit0.saturating_add(frame.parent) < limit1 {
            cursor.extend_safe_buffer_end_within(limit0.saturating_add(frame.parent), limit1);
        } else if frame.grandparent > 0 && limit0 <= limit1 {
            // At most `frame.parent` bytes remain in the parent submessage, so no tensor payload
            // byte can start inside `[limit0..limit1)`. Safely coalesce into the grandparent frame.
            let limit2 = cursor.ancestor_limit(2);
            cursor.extend_safe_buffer_end_within(limit1.saturating_add(frame.grandparent), limit2);
        } else {
            cursor.extend_safe_buffer_end_within(limit1, limit1);
        }
    } else {
        cursor.extend_safe_buffer_end_within(limit0, limit0);
    }
}

/// Reads a base-128 varint inside a known non-payload scalar field, extending the safe prefetch
/// window via [`extend_frame_lookahead`] on entry and on each continuation byte.
///
/// Accepts `cursor` and [`LookaheadFrame`]. Never reads past any proven non-payload boundary or
/// `max_read_bytes`. Returns the decoded `u64` or a [`WalkError`] on malformed varint, bounds,
/// cap, or I/O error.
fn read_varint_in_frame<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    frame: LookaheadFrame,
) -> Result<u64, WalkError> {
    extend_frame_lookahead(cursor, 1, frame);
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    for index in 0..10 {
        let byte = cursor.read_u8().map_err(map_io_error)?;
        if index == 9 && byte > 1 {
            return Err(WalkError::Malformed(
                "malformed Protobuf varint in ONNX stream".to_owned(),
            ));
        }
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        extend_frame_lookahead(cursor, 1, frame);
        shift += 7;
    }
    Err(WalkError::Malformed(
        "malformed Protobuf varint in ONNX stream".to_owned(),
    ))
}

/// Reads a bounded UTF-8 Protobuf string field when its length is within `max_len`, extending
/// the safe prefetch window via [`extend_frame_lookahead`], or seek-skips oversized strings.
///
/// Accepts `cursor`, `max_len`, and [`LookaheadFrame`]. Returns `Ok(Some(String))`,
/// `Ok(None)` when `len > max_len`, or a [`WalkError`].
fn read_bounded_string_in_frame<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    max_len: usize,
    frame: LookaheadFrame,
) -> Result<Option<String>, WalkError> {
    let len = read_length_prefix_with_lookahead(cursor, frame.inner)?;
    if len > max_len as u64 {
        cursor.skip_payload(len).map_err(map_io_error)?;
        return Ok(None);
    }
    extend_frame_lookahead(cursor, len, frame);
    let mut buf = vec![0u8; len as usize];
    cursor.read_exact(&mut buf).map_err(map_io_error)?;
    let text = String::from_utf8(buf).map_err(|_| {
        WalkError::Malformed("non-UTF-8 bytes in ONNX Protobuf string field".to_owned())
    })?;
    Ok(Some(text))
}

/// Discards a non-payload length-delimited metadata field in-buffer when `len <= max_inline`
/// (coalescing into enclosing frames via [`extend_frame_lookahead`]), or seek-skips it.
///
/// Accepts `cursor`, validated `len`, `max_inline`, and [`LookaheadFrame`].
/// Returns `Ok(())` or a [`WalkError`].
fn discard_or_skip_in_frame<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    len: u64,
    max_inline: u64,
    frame: LookaheadFrame,
) -> Result<(), WalkError> {
    if len <= max_inline {
        extend_frame_lookahead(cursor, len, frame);
        cursor.discard_metadata_exact(len).map_err(map_io_error)
    } else {
        cursor.skip_payload(len).map_err(map_io_error)
    }
}

/// Reads a base-128 varint inside a known non-payload scalar or length field, extending the
/// safe prefetch window by `1 + trailing_safe` bytes on entry and on each continuation byte.
///
/// Accepts `cursor` and proven non-payload `trailing_safe` bytes following the varint.
/// Never reads past `min(pos + 1 + trailing_safe, active_limit, max_read_bytes)`.
/// Returns the decoded `u64` or a [`WalkError`] on malformed varint, bounds, cap, or I/O error.
fn read_varint_with_lookahead<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    trailing_safe: u64,
) -> Result<u64, WalkError> {
    extend_lookahead(cursor, 1u64.saturating_add(trailing_safe));
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    for index in 0..10 {
        let byte = cursor.read_u8().map_err(map_io_error)?;
        if index == 9 && byte > 1 {
            return Err(WalkError::Malformed(
                "malformed Protobuf varint in ONNX stream".to_owned(),
            ));
        }
        result |= u64::from(byte & 0x7F) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        extend_lookahead(cursor, 1u64.saturating_add(trailing_safe));
        shift += 7;
    }
    Err(WalkError::Malformed(
        "malformed Protobuf varint in ONNX stream".to_owned(),
    ))
}

/// Reads a Protobuf wire-2 length prefix as `u64` with `trailing_safe` proven lookahead bytes
/// (must be `<= min(enclosing_safe, child_safe)`), validating it fits within the active limit.
///
/// Accepts `cursor` and `trailing_safe`. Returns the length in bytes or a [`WalkError`].
fn read_length_prefix_with_lookahead<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    trailing_safe: u64,
) -> Result<u64, WalkError> {
    let len = read_varint_with_lookahead(cursor, trailing_safe)?;
    if len > cursor.remaining_in_limit() {
        return Err(WalkError::Malformed(
            "Protobuf length-delimited field exceeds enclosing submessage boundary".to_owned(),
        ));
    }
    Ok(len)
}

/// Reads a bounded UTF-8 Protobuf string field when its length is within `max_len`, extending
/// the safe prefetch window by `len + trailing_safe` bytes, or seek-skips oversized strings.
///
/// Accepts `cursor` (positioned immediately after the field tag), `max_len` byte cap, and
/// `trailing_safe` proven non-payload lookahead bytes immediately following the string.
/// Returns `Ok(Some(String))` when `len <= max_len` and bytes are valid UTF-8, `Ok(None)`
/// when `len > max_len` (after `skip_payload(len)` with zero bytes read), or [`WalkError`]
/// on invalid UTF-8, bounds violation, cap hit, or I/O error.
fn read_bounded_string_with_lookahead<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    max_len: usize,
    trailing_safe: u64,
) -> Result<Option<String>, WalkError> {
    let len = read_length_prefix_with_lookahead(cursor, trailing_safe)?;
    if len > max_len as u64 {
        cursor.skip_payload(len).map_err(map_io_error)?;
        return Ok(None);
    }
    extend_lookahead(cursor, len.saturating_add(trailing_safe));
    let mut buf = vec![0u8; len as usize];
    cursor.read_exact(&mut buf).map_err(map_io_error)?;
    let text = String::from_utf8(buf).map_err(|_| {
        WalkError::Malformed("non-UTF-8 bytes in ONNX Protobuf string field".to_owned())
    })?;
    Ok(Some(text))
}

/// Reads a bounded UTF-8 Protobuf string field when its length is within `max_len`, otherwise seek-skips it.
///
/// Accepts `cursor` (positioned immediately after the field tag) and `max_len` byte cap.
/// Returns `Ok(Some(String))` when `len <= max_len` and bytes are valid UTF-8, `Ok(None)`
/// when `len > max_len` (after `skip_payload(len)` with zero bytes read), or [`WalkError`]
/// on invalid UTF-8, bounds violation, cap hit, or I/O error.
fn read_bounded_string<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    max_len: usize,
) -> Result<Option<String>, WalkError> {
    read_bounded_string_with_lookahead(cursor, max_len, 0)
}

/// Discards a non-payload length-delimited metadata string cheaply, using sequential discard when small and `skip_payload` when larger.
///
/// Accepts `cursor` and already-validated `len`. Uses `discard_metadata_exact` for
/// `len <= SMALL_METADATA_DISCARD_THRESHOLD` (`0` OS seeks, `0` heap allocation) and
/// `skip_payload` otherwise (`0` bytes read, `1` seek). Never called on tensor, sparse-tensor,
/// or opaque `AttributeProto` payloads. Returns `Ok(())` or a [`WalkError`].
fn skip_metadata_len<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    len: u64,
) -> Result<(), WalkError> {
    if len <= SMALL_METADATA_DISCARD_THRESHOLD {
        cursor.discard_metadata_exact(len).map_err(map_io_error)
    } else {
        cursor.skip_payload(len).map_err(map_io_error)
    }
}

/// Skips an unknown or ignored Protobuf field of any valid wire type, including balanced wire-3/4 groups.
///
/// Accepts `cursor`, `state`, `field_number`, `wire_type`, and current `depth`.
/// Validates nesting depth against `state.max_depth` before entering wire-3 groups,
/// requires a matching wire-4 end group with the same `field_number`, and rejects stray
/// wire-4 end groups. Uses `skip_payload` for all wire-1, wire-2, and wire-5 unknown payloads
/// so zero opaque payload bytes are read. Returns `Ok(())` or a [`WalkError`].
fn skip_unknown_field<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    field_number: u32,
    wire_type: u8,
    depth: usize,
) -> Result<(), WalkError> {
    match wire_type {
        0 => {
            let _ = cursor.read_varint_u64().map_err(map_io_error)?;
            Ok(())
        }
        1 => cursor.skip_payload(8).map_err(map_io_error),
        2 => {
            let len = read_length_prefix(cursor)?;
            cursor.skip_payload(len).map_err(map_io_error)
        }
        3 => {
            if depth >= state.max_depth {
                return Err(WalkError::Malformed(
                    "ONNX Protobuf group nesting depth exceeded maximum".to_owned(),
                ));
            }
            while cursor.remaining_in_limit() > 0 {
                let (inner_field, inner_wire) = read_tag(cursor, state)?;
                if inner_wire == 4 {
                    if inner_field == field_number {
                        return Ok(());
                    }
                    return Err(WalkError::Malformed(
                        "mismatched Protobuf end-group tag in ONNX stream".to_owned(),
                    ));
                }
                skip_unknown_field(cursor, state, inner_field, inner_wire, depth + 1)?;
            }
            Err(WalkError::Malformed(
                "unterminated Protobuf start-group in ONNX stream".to_owned(),
            ))
        }
        4 => Err(WalkError::Malformed(
            "unexpected Protobuf end-group tag outside group in ONNX stream".to_owned(),
        )),
        5 => cursor.skip_payload(4).map_err(map_io_error),
        _ => Err(WalkError::Malformed(format!(
            "invalid Protobuf wire type {wire_type} in ONNX stream"
        ))),
    }
}

/// Ensures a wire tag uses the expected Protobuf wire type, returning a malformed error otherwise.
///
/// Accepts `actual`, `expected`, and a static `field_label` for diagnostics.
/// Returns `Ok(())` on match or `Err(WalkError::Malformed)` on mismatch. Performs no I/O.
fn expect_wire_type(actual: u8, expected: u8, field_label: &str) -> Result<(), WalkError> {
    if actual != expected {
        return Err(WalkError::Malformed(format!(
            "unexpected Protobuf wire type {actual} for ONNX {field_label} (expected {expected})"
        )));
    }
    Ok(())
}

/// Walks top-level ONNX `ModelProto` wire fields until EOF or error.
///
/// Accepts `cursor` positioned at offset `0` and mutable `state`. Decodes `ir_version`,
/// producer metadata, `opset_import`, allowlisted `metadata_props`, root `graph`,
/// `training_info` (`20`), and `functions` (`25`, metadata-only walk for external data),
/// while seek-skipping `doc_string` (`6`) and `configuration` (`26`).
/// Returns `Ok(())` at EOF or a [`WalkError`].
fn parse_model_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
) -> Result<(), WalkError> {
    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 0, "ModelProto.ir_version")?;
                let raw = read_varint_with_lookahead(cursor, 1)? as i64;
                if !(1..=ONNX_MAX_IR_VERSION).contains(&raw) {
                    return Err(WalkError::Malformed(format!(
                        "ONNX ModelProto.ir_version ({raw}) outside valid range 1..={ONNX_MAX_IR_VERSION}"
                    )));
                }
                state.ir_version = Some(raw);
            }
            2 => {
                expect_wire_type(wire_type, 2, "ModelProto.producer_name")?;
                if let Some(name) = read_bounded_string_with_lookahead(cursor, 256, 1)? {
                    let trimmed = name.trim();
                    if !trimmed.is_empty() {
                        state.producer_name = Some(trimmed.to_owned());
                    }
                }
            }
            3 => {
                expect_wire_type(wire_type, 2, "ModelProto.producer_version")?;
                if let Some(ver) = read_bounded_string_with_lookahead(cursor, 128, 1)? {
                    let trimmed = ver.trim();
                    if !trimmed.is_empty() {
                        state.producer_version = Some(trimmed.to_owned());
                    }
                }
            }
            4 => {
                expect_wire_type(wire_type, 2, "ModelProto.domain")?;
                if let Some(domain) = read_bounded_string_with_lookahead(cursor, 256, 1)? {
                    let trimmed = domain.trim();
                    if !trimmed.is_empty() {
                        state.domain = Some(trimmed.to_owned());
                    }
                }
            }
            5 => {
                expect_wire_type(wire_type, 0, "ModelProto.model_version")?;
                let ver = read_varint_with_lookahead(cursor, 1)? as i64;
                state.model_version = Some(ver);
            }
            6 | 26 => {
                // doc_string (6), configuration (26)
                expect_wire_type(wire_type, 2, "ModelProto skipped payload field")?;
                let len = read_length_prefix(cursor)?;
                cursor.skip_payload(len).map_err(map_io_error)?;
            }
            7 => {
                expect_wire_type(wire_type, 2, "ModelProto.graph")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                state.saw_graph = true;
                if 1 > state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_graph_proto(cursor, state, 1, 0, GraphScope::Root);
                cursor.pop_limit(prev);
                res?;
            }
            8 => {
                expect_wire_type(wire_type, 2, "ModelProto.opset_import")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                state.saw_opset = true;
                if 1 > state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                extend_weight_free_window(cursor, len);
                let res = parse_opset_import(cursor, state, 1);
                cursor.pop_limit(prev);
                res?;
            }
            14 => {
                expect_wire_type(wire_type, 2, "ModelProto.metadata_props")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                if 1 > state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                if len <= INLINE_METADATA_PREFETCH_CAP {
                    extend_weight_free_window(cursor, len);
                }
                let res = parse_metadata_prop(cursor, state, 1);
                cursor.pop_limit(prev);
                res?;
            }
            20 => {
                // training_info (TrainingInfoProto): walk embedded graphs for external-data discovery.
                expect_wire_type(wire_type, 2, "ModelProto.training_info")?;
                let len = read_length_prefix(cursor)?;
                if 1 > state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_training_info_proto(cursor, state, 1);
                cursor.pop_limit(prev);
                res?;
            }
            25 => {
                // functions (FunctionProto): walk nodes and attribute_protos for external-data discovery.
                expect_wire_type(wire_type, 2, "ModelProto.functions")?;
                let len = read_length_prefix(cursor)?;
                if 1 > state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_function_proto(cursor, state, 1);
                cursor.pop_limit(prev);
                res?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, 0)?,
        }
    }
    Ok(())
}

/// Walks one `TrainingInfoProto` (`ModelProto.training_info` field `20`) for external-data references.
///
/// Accepts `cursor` scoped to the `TrainingInfoProto` limit, `state`, and `depth`.
/// Walks `initialization` (`1`, `GraphProto`) and `algorithm` (`2`, `GraphProto`) under
/// [`GraphScope::IsolatedExternalOnly`] while enforcing `max_subgraph_depth` and skipping
/// raw weight payloads. Returns `Ok(())` or a [`WalkError`].
fn parse_training_info_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<(), WalkError> {
    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 | 2 => {
                expect_wire_type(wire_type, 2, "TrainingInfoProto graph field")?;
                let len = read_length_prefix(cursor)?;
                if 1 >= state.max_subgraph_depth {
                    state.mark_subgraph_depth_exceeded();
                    cursor.skip_payload(len).map_err(map_io_error)?;
                    continue;
                }
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_graph_proto(
                    cursor,
                    state,
                    depth + 1,
                    1,
                    GraphScope::IsolatedExternalOnly,
                );
                cursor.pop_limit(prev);
                res?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }
    Ok(())
}

/// Walks one `FunctionProto` (`ModelProto.functions` field `25`) for nested external-data references.
///
/// Accepts `cursor` scoped to the `FunctionProto` limit, `state`, and `depth`.
/// Walks `node` (`7`, `repeated NodeProto`) and `attribute_proto` (`11`, `repeated AttributeProto`)
/// under [`GraphScope::IsolatedExternalOnly`] while seek-skipping all other fields and weight
/// payloads. Returns `Ok(())` or a [`WalkError`].
fn parse_function_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<(), WalkError> {
    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            7 => {
                // FunctionProto.node (repeated NodeProto per onnx.proto3)
                expect_wire_type(wire_type, 2, "FunctionProto.node")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_node_proto(
                    cursor,
                    state,
                    depth + 1,
                    1,
                    GraphScope::IsolatedExternalOnly,
                );
                cursor.pop_limit(prev);
                res?;
            }
            11 => {
                // FunctionProto.attribute_proto (repeated AttributeProto per onnx.proto3)
                expect_wire_type(wire_type, 2, "FunctionProto.attribute_proto")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_attribute_proto(
                    cursor,
                    state,
                    depth + 1,
                    1,
                    GraphScope::IsolatedExternalOnly,
                    false,
                );
                cursor.pop_limit(prev);
                let _ = res?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }
    Ok(())
}

/// Parses one `OperatorSetIdProto` submessage (`ModelProto.opset_import`).
///
/// Accepts `cursor` scoped to the submessage limit, `state`, and `depth`.
/// Normalizes empty or omitted `domain` to `"ai.onnx"` and stores `(domain, version)`
/// in `state.opsets` up to [`ONNX_MAX_OPSETS`]. Returns `Ok(())` or a [`WalkError`].
fn parse_opset_import<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<(), WalkError> {
    let mut domain: Option<String> = None;
    let mut domain_oversized = false;
    let mut version: Option<i64> = None;

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "OperatorSetIdProto.domain")?;
                match read_bounded_string(cursor, 128)? {
                    Some(s) => domain = Some(s),
                    None => domain_oversized = true,
                }
            }
            2 => {
                expect_wire_type(wire_type, 0, "OperatorSetIdProto.version")?;
                version = Some(cursor.read_varint_u64().map_err(map_io_error)? as i64);
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if !domain_oversized && let Some(ver) = version {
        let normalized_domain = match domain.as_deref().map(str::trim) {
            None | Some("") => "ai.onnx".to_owned(),
            Some(other) => other.to_owned(),
        };
        if state.opsets.contains_key(&normalized_domain) || state.opsets.len() < ONNX_MAX_OPSETS {
            state.opsets.insert(normalized_domain, ver);
        }
    }
    Ok(())
}

/// Parses one `StringStringEntryProto` inside `ModelProto.metadata_props` and applies allowlisted keys.
///
/// Accepts `cursor` scoped to the entry submessage, `state`, and `depth`.
/// Reads keys up to `128 B` and values up to `256 B`, seek-skipping oversized values
/// via `skip_payload`. Returns `Ok(())` or a [`WalkError`].
fn parse_metadata_prop<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<(), WalkError> {
    let mut key: Option<String> = None;
    let mut value: Option<String> = None;
    let mut value_oversized = false;

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "StringStringEntryProto.key")?;
                key = read_bounded_string(cursor, 128)?;
            }
            2 => {
                expect_wire_type(wire_type, 2, "StringStringEntryProto.value")?;
                // Skip oversized metadata values with skip_payload without retaining prose.
                match read_bounded_string(cursor, 256)? {
                    Some(v) => value = Some(v),
                    None => value_oversized = true,
                }
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if !value_oversized && let (Some(k), Some(v)) = (key, value) {
        apply_metadata_prop(state, &k, &v);
    }
    Ok(())
}

/// Parses one `StringStringEntryProto` inside `TensorProto.external_data`.
///
/// Accepts `cursor` scoped to the entry submessage, `state`, and `depth`.
/// Returns [`ExternalEntry::Pair`] for bounded entries (`key <= 64 B`, `value <= 512 B`),
/// [`ExternalEntry::Oversized`] when either string was seek-skipped for exceeding bounds,
/// [`ExternalEntry::Incomplete`] if key or value was omitted, or a [`WalkError`].
fn parse_external_data_entry<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<ExternalEntry, WalkError> {
    let mut key: Option<String> = None;
    let mut value: Option<String> = None;
    let mut oversized = false;

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "external_data.key")?;
                match read_bounded_string(cursor, 64)? {
                    Some(k) => key = Some(k),
                    None => oversized = true,
                }
            }
            2 => {
                expect_wire_type(wire_type, 2, "external_data.value")?;
                match read_bounded_string(cursor, 512)? {
                    Some(v) => value = Some(v),
                    None => oversized = true,
                }
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if oversized {
        Ok(ExternalEntry::Oversized)
    } else if let (Some(k), Some(v)) = (key, value) {
        if k.trim().is_empty() {
            Ok(ExternalEntry::Incomplete)
        } else {
            Ok(ExternalEntry::Pair(k, v))
        }
    } else {
        Ok(ExternalEntry::Incomplete)
    }
}

/// Walks an ONNX `GraphProto` submessage in order-independent fashion under `scope`.
///
/// Accepts `cursor` scoped to the `GraphProto` limit, `state`, Protobuf nesting `depth`,
/// `subgraph_depth`, and [`GraphScope`]. For [`GraphScope::Root`], records `node_count`,
/// `initializer_count`, `name`, dense/sparse initializers, buffered `input` (`11`), and `output`
/// (`12`). For nested subgraphs/training bodies, walks `node`, `initializer`, and
/// `sparse_initializer` to track consumer roles (for [`GraphScope::Subgraph`]) and discover
/// external-data references while seek-skipping every raw weight payload. Returns `Ok(())` or
/// a [`WalkError`].
fn parse_graph_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    subgraph_depth: usize,
    scope: GraphScope,
) -> Result<(), WalkError> {
    let is_root = scope == GraphScope::Root;
    while cursor.remaining_in_limit() > 0 {
        // Earliest possible TensorProto payload inside GraphProto is 3 bytes ahead:
        // init_tag(1) + init_len(1) + payload_field_tag(1).
        extend_lookahead(cursor, 3);
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "GraphProto.node")?;
                let len = read_length_prefix_with_lookahead(cursor, 3)?;
                if is_root {
                    state.node_count = state.node_count.saturating_add(1);
                }
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_node_proto(cursor, state, depth + 1, subgraph_depth, scope);
                cursor.pop_limit(prev);
                res?;
            }
            2 if is_root => {
                expect_wire_type(wire_type, 2, "GraphProto.name")?;
                if let Some(name) = read_bounded_string_with_lookahead(cursor, 256, 3)? {
                    let trimmed = name.trim();
                    if !trimmed.is_empty() && state.graph_name.is_none() {
                        state.graph_name = Some(trimmed.to_owned());
                    }
                }
            }
            5 => {
                expect_wire_type(wire_type, 2, "GraphProto.initializer")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let tensor_frame = LookaheadFrame {
                    inner: 1,
                    parent: 3,
                    grandparent: 0,
                };
                let res = if is_root {
                    state.initializer_count = state.initializer_count.saturating_add(1);
                    parse_dense_initializer(cursor, state, depth + 1, tensor_frame)
                } else {
                    parse_tensor_proto_fields(cursor, state, depth + 1, tensor_frame).map(|_| ())
                };
                cursor.pop_limit(prev);
                res?;
            }
            10 | 13 | 14 | 16 => {
                // doc_string (10), value_info (13), quantization_annotation (14), metadata_props (16)
                expect_wire_type(wire_type, 2, "GraphProto skipped field")?;
                let len = read_length_prefix_with_lookahead(cursor, 3)?;
                if len <= VALUE_INFO_INLINE_DISCARD_CAP
                    && cursor.remaining_read_budget() >= VALUE_INFO_DISCARD_MIN_BUDGET
                {
                    extend_lookahead(cursor, len.saturating_add(3));
                    cursor.discard_metadata_exact(len).map_err(map_io_error)?;
                } else {
                    cursor.skip_payload(len).map_err(map_io_error)?;
                }
            }
            11 if is_root => {
                expect_wire_type(wire_type, 2, "GraphProto.input")?;
                let len = read_length_prefix_with_lookahead(cursor, 3)?;
                if state.candidate_inputs.len() >= ONNX_MAX_CANDIDATE_INPUTS {
                    state.candidate_inputs_overflowed = true;
                    state.io_truncated = true;
                    cursor.skip_payload(len).map_err(map_io_error)?;
                    continue;
                }
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                if len <= WEIGHT_FREE_PREFETCH_CAP {
                    extend_lookahead(cursor, len.saturating_add(3));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                if len > WEIGHT_FREE_PREFETCH_CAP {
                    extend_weight_free_window(cursor, len);
                }
                let res = parse_value_info_proto(cursor, state, depth + 1);
                cursor.pop_limit(prev);
                if let Some(desc) = res? {
                    state.candidate_inputs.push(desc);
                } else {
                    state.io_truncated = true;
                }
            }
            12 if scope != GraphScope::IsolatedExternalOnly => {
                expect_wire_type(wire_type, 2, "GraphProto.output")?;
                let len = read_length_prefix_with_lookahead(cursor, 3)?;
                if is_root && state.outputs.len() < ONNX_MAX_IO_DESCRIPTORS {
                    if depth >= state.max_depth {
                        return Err(WalkError::Malformed(
                            "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                        ));
                    }
                    let prev = cursor.push_limit(len).map_err(map_io_error)?;
                    extend_weight_free_window(cursor, len);
                    let res = parse_value_info_proto(cursor, state, depth + 1);
                    cursor.pop_limit(prev);
                    if let Some(desc) = res? {
                        state.record_regular_consumer(&desc.name);
                        state.outputs.push(desc);
                    } else {
                        state.io_truncated = true;
                        state.consumer_roles_incomplete = true;
                    }
                } else {
                    if is_root {
                        state.io_truncated = true;
                    }
                    if state.consumer_roles_incomplete {
                        cursor.skip_payload(len).map_err(map_io_error)?;
                        continue;
                    }
                    if depth >= state.max_depth {
                        return Err(WalkError::Malformed(
                            "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                        ));
                    }
                    let prev = cursor.push_limit(len).map_err(map_io_error)?;
                    if len <= INLINE_METADATA_PREFETCH_CAP {
                        extend_weight_free_window(cursor, len);
                    }
                    let res = parse_value_info_name_only(cursor, state, depth + 1);
                    cursor.pop_limit(prev);
                    match res? {
                        Some(name) => state.record_regular_consumer(&name),
                        None => state.consumer_roles_incomplete = true,
                    }
                }
            }
            15 => {
                // GraphProto.sparse_initializer (field 15 per onnx.proto3)
                expect_wire_type(wire_type, 2, "GraphProto.sparse_initializer")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = if is_root {
                    state.initializer_count = state.initializer_count.saturating_add(1);
                    state.has_sparse_initializers = true;
                    parse_sparse_tensor_proto(cursor, state, depth + 1, true)
                } else {
                    parse_sparse_tensor_proto(cursor, state, depth + 1, false)
                };
                cursor.pop_limit(prev);
                res?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }
    Ok(())
}

/// Walks one `NodeProto` submessage to update op counts, operand consumer roles, `com.microsoft::MatMulNBits` metadata, and nested attribute external-data references.
///
/// Accepts `cursor` scoped to the `NodeProto` limit, `state`, Protobuf nesting `depth`,
/// `subgraph_depth`, and [`GraphScope`]. Strictly validates `domain == "com.microsoft"` and
/// `op_type == "MatMulNBits"` regardless of field order. Tracks regular operand consumer roles
/// across root and nested subgraph nodes so shared `MatMulNBits` bookkeeping initializers are
/// never dropped from `parameter_count`. Walks `AttributeProto` tensor/sparse/subgraph fields
/// (`5, 6, 10, 11, 22, 23`) to discover external weights while seek-skipping every raw payload
/// byte. Returns `Ok(())` or a [`WalkError`].
fn parse_node_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    subgraph_depth: usize,
    scope: GraphScope,
) -> Result<(), WalkError> {
    let track_roles = scope != GraphScope::IsolatedExternalOnly;
    let mut op_type: Option<String> = None;
    let mut domain: Option<String> = None;
    let mut inputs: Vec<Option<String>> = Vec::new();
    let mut inputs_truncated = false;
    let mut attr_k: Option<i64> = None;
    let mut attr_n: Option<i64> = None;
    let mut attr_bits: Option<i64> = None;
    let mut attr_k_conflict = false;
    let mut attr_n_conflict = false;

    let node_frame = LookaheadFrame {
        inner: 3,
        parent: if scope == GraphScope::IsolatedExternalOnly {
            0
        } else {
            3
        },
        grandparent: 0,
    };
    while cursor.remaining_in_limit() > 0 {
        // Earliest possible opaque AttributeProto value or TensorProto payload inside NodeProto
        // is 3 bytes ahead: attr_tag(1) + attr_len(1) + attr_field_tag(1).
        extend_frame_lookahead(cursor, 0, node_frame);
        let (field_number, wire_type) = read_tag(cursor, state)?;
        let may_be_ms_matmul_nbits = track_roles
            && op_type.as_deref().is_none_or(|op| op == "MatMulNBits")
            && domain
                .as_deref()
                .map(str::trim)
                .is_none_or(|d| d == "com.microsoft");
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "NodeProto.input")?;
                if track_roles && inputs.len() < ONNX_MAX_NODE_INPUTS_BUFFERED {
                    match read_bounded_string_in_frame(cursor, 256, node_frame)? {
                        Some(name) => inputs.push(Some(name)),
                        None => {
                            inputs.push(None);
                            inputs_truncated = true;
                        }
                    }
                } else {
                    if track_roles {
                        inputs_truncated = true;
                    }
                    let len = read_length_prefix_with_lookahead(cursor, 3)?;
                    discard_or_skip_in_frame(
                        cursor,
                        len,
                        INLINE_METADATA_PREFETCH_CAP,
                        node_frame,
                    )?;
                }
            }
            2 | 3 | 6 | 8 | 9 => {
                // output (2), name (3), doc_string (6), overload (8), metadata_props (9)
                expect_wire_type(wire_type, 2, "NodeProto skipped string/metadata field")?;
                let len = read_length_prefix_with_lookahead(cursor, 3)?;
                discard_or_skip_in_frame(cursor, len, INLINE_METADATA_PREFETCH_CAP, node_frame)?;
            }
            4 => {
                expect_wire_type(wire_type, 2, "NodeProto.op_type")?;
                if track_roles {
                    op_type = read_bounded_string_in_frame(cursor, 64, node_frame)?;
                } else {
                    let len = read_length_prefix_with_lookahead(cursor, 3)?;
                    discard_or_skip_in_frame(
                        cursor,
                        len,
                        INLINE_METADATA_PREFETCH_CAP,
                        node_frame,
                    )?;
                }
            }
            5 => {
                // [W2-R11] & [W2-B10]: Walk AttributeProto metadata-only to discover tensor/sparse/subgraph
                // external_data refs (fields 5, 6, 10, 11, 22, 23) and MatMulNBits int attrs (1, 3, 20)
                // while seek-skipping every opaque attribute value and raw weight payload with zero bytes read.
                expect_wire_type(wire_type, 2, "NodeProto.attribute")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_attribute_proto(
                    cursor,
                    state,
                    depth + 1,
                    subgraph_depth,
                    scope,
                    may_be_ms_matmul_nbits,
                );
                cursor.pop_limit(prev);
                if let Some((attr_name, attr_int)) = res? {
                    match attr_name.as_str() {
                        "K" => {
                            if let Some(prev_k) = attr_k
                                && prev_k != attr_int
                            {
                                attr_k_conflict = true;
                            }
                            attr_k = Some(attr_int);
                        }
                        "N" => {
                            if let Some(prev_n) = attr_n
                                && prev_n != attr_int
                            {
                                attr_n_conflict = true;
                            }
                            attr_n = Some(attr_int);
                        }
                        "bits" => attr_bits = Some(attr_int),
                        _ => {}
                    }
                }
            }
            7 => {
                expect_wire_type(wire_type, 2, "NodeProto.domain")?;
                if track_roles {
                    domain = read_bounded_string_in_frame(cursor, 128, node_frame)?;
                } else {
                    let len = read_length_prefix_with_lookahead(cursor, 3)?;
                    discard_or_skip_in_frame(
                        cursor,
                        len,
                        INLINE_METADATA_PREFETCH_CAP,
                        node_frame,
                    )?;
                }
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if !track_roles {
        return Ok(());
    }

    if inputs_truncated {
        state.consumer_roles_incomplete = true;
    }

    let domain_trimmed = domain.as_deref().map(str::trim);
    let is_ms_matmul_nbits =
        op_type.as_deref() == Some("MatMulNBits") && domain_trimmed == Some("com.microsoft");

    if is_ms_matmul_nbits {
        state.has_quant_ops = true;
        state.has_ms_matmul_nbits = true;
        if let Some(bits) = attr_bits.filter(|b| *b > 0) {
            match state.matmul_nbits_bits {
                None => state.matmul_nbits_bits = Some(bits),
                Some(prev) if prev != bits => state.matmul_nbits_bits_mixed = true,
                Some(_) => {}
            }
        }

        // Input[0] (A activation) and Input[5..] (bias / extra) are regular consumer operands.
        if let Some(Some(a_name)) = inputs.first() {
            state.record_regular_consumer(a_name);
        }
        for extra_name in inputs.iter().skip(5).flatten() {
            state.record_regular_consumer(extra_name);
        }

        let weight_input = inputs.get(1).and_then(|opt| opt.as_ref());
        let weight_missing_or_oversized = match inputs.get(1) {
            None | Some(None) => true,
            Some(Some(s)) => s.is_empty(),
        };
        let bookkeeping_oversized = inputs.iter().skip(2).take(3).any(|slot| slot.is_none());

        if weight_missing_or_oversized
            || bookkeeping_oversized
            || inputs_truncated
            || attr_k_conflict
            || attr_n_conflict
        {
            state.matmul_nbits_ambiguous = true;
        } else if let (Some(weight_name), Some(k), Some(n)) = (weight_input, attr_k, attr_n)
            && k > 0
            && n > 0
        {
            if let Some(logical_kn) = (k as u64).checked_mul(n as u64) {
                if let Some(&prev_kn) = state.matmul_nbits_weights.get(weight_name) {
                    if prev_kn != logical_kn {
                        state.matmul_nbits_ambiguous = true;
                    }
                } else if state.matmul_nbits_weights.len() < ONNX_MAX_INITIALIZER_NAMES {
                    state
                        .matmul_nbits_weights
                        .insert(weight_name.clone(), logical_kn);
                } else {
                    state.matmul_nbits_ambiguous = true;
                }
            } else {
                state.matmul_nbits_ambiguous = true;
            }

            for slot in inputs.iter().skip(2).take(3) {
                if let Some(aux) = slot
                    && !aux.is_empty()
                    && !state.matmul_nbits_bookkeeping.contains(aux)
                {
                    if state.matmul_nbits_bookkeeping.len() < ONNX_MAX_INITIALIZER_NAMES {
                        state.matmul_nbits_bookkeeping.insert(aux.clone());
                    } else {
                        state.matmul_nbits_ambiguous = true;
                    }
                }
            }
        } else {
            state.matmul_nbits_ambiguous = true;
        }
    } else {
        // Every non-MatMulNBits node input is a regular consumer operand ([W2-R10]).
        for name in inputs.iter().flatten() {
            state.record_regular_consumer(name);
        }
    }

    if let Some(op) = op_type.filter(|s| !s.is_empty()) {
        let is_standard_quant = is_standard_onnx_quant_op(&op)
            && domain_trimmed.is_none_or(|d| d.is_empty() || d == "ai.onnx");
        if is_standard_quant {
            state.has_quant_ops = true;
        }

        if scope == GraphScope::Root {
            if let Some(count) = state.op_counts.get_mut(&op) {
                *count = count.saturating_add(1);
            } else if state.op_counts.len() < ONNX_MAX_DISTINCT_OPS {
                state.op_counts.insert(op, 1);
            }
        }
    }

    Ok(())
}

/// Parses one `AttributeProto` submessage to extract optional integer attributes and discover nested external-data references or subgraph consumer roles.
///
/// Accepts `cursor` scoped to the attribute limit, `state`, Protobuf nesting `depth`,
/// `subgraph_depth`, [`GraphScope`], and `capture_int` (whether `name`/`i`/`type` should be
/// decoded for `MatMulNBits`). Walks nested `TensorProto` (`5`, `10`), `SparseTensorProto`
/// (`22`, `23`), and `GraphProto` (`6`, `11`) via bounded metadata-only walkers that
/// `skip_payload` every weight payload byte, while `skip_payload`-ing all opaque byte/numeric
/// attribute fields (`s`, `floats`, `ints`, `strings`, `doc_string`, etc.). Enforces
/// `max_subgraph_depth` on nested graphs. Returns `Ok(Some((name, i)))` when `capture_int` is
/// `true` and a valid integer attribute was decoded, `Ok(None)` otherwise, or a [`WalkError`].
fn parse_attribute_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    subgraph_depth: usize,
    scope: GraphScope,
    capture_int: bool,
) -> Result<Option<(String, i64)>, WalkError> {
    let mut name: Option<String> = None;
    let mut int_val: Option<i64> = None;
    let mut attr_type: Option<i64> = None;

    let attr_frame = LookaheadFrame {
        inner: 1,
        parent: if scope == GraphScope::IsolatedExternalOnly {
            0
        } else {
            3
        },
        grandparent: if scope == GraphScope::IsolatedExternalOnly {
            0
        } else {
            3
        },
    };
    while cursor.remaining_in_limit() > 0 {
        // Earliest possible opaque AttributeProto value (e.g. f wire-5 or unpacked ints wire-0)
        // is 1 byte ahead (field tag). Never prefetch past the next field tag inside AttributeProto.
        extend_frame_lookahead(cursor, 0, attr_frame);
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "AttributeProto.name")?;
                if capture_int {
                    name = read_bounded_string_in_frame(cursor, 64, attr_frame)?;
                } else {
                    let len = read_length_prefix_with_lookahead(cursor, 1)?;
                    discard_or_skip_in_frame(
                        cursor,
                        len,
                        INLINE_METADATA_PREFETCH_CAP,
                        attr_frame,
                    )?;
                }
            }
            2 => {
                // Opaque scalar float attribute (f, wire 5): seek-only, zero value bytes read.
                expect_wire_type(wire_type, 5, "AttributeProto.f")?;
                cursor.skip_payload(4).map_err(map_io_error)?;
            }
            3 => {
                expect_wire_type(wire_type, 0, "AttributeProto.i")?;
                let val = read_varint_in_frame(cursor, attr_frame)? as i64;
                if capture_int {
                    int_val = Some(val);
                }
            }
            4 | 9 | 13 | 21 => {
                // Opaque length-delimited attribute fields: s (4), strings (9), doc_string (13),
                // ref_attr_name (21). Seek-only via skip_payload with zero value bytes read.
                expect_wire_type(wire_type, 2, "AttributeProto opaque bytes/string field")?;
                let len = read_length_prefix(cursor)?;
                cursor.skip_payload(len).map_err(map_io_error)?;
            }
            7 => {
                // Opaque repeated float attribute (floats, packed wire 2 or unpacked wire 5): seek-only.
                match wire_type {
                    2 => {
                        let len = read_length_prefix(cursor)?;
                        cursor.skip_payload(len).map_err(map_io_error)?;
                    }
                    5 => {
                        cursor.skip_payload(4).map_err(map_io_error)?;
                    }
                    _ => {
                        return Err(WalkError::Malformed(format!(
                            "unexpected Protobuf wire type {wire_type} for ONNX AttributeProto.floats"
                        )));
                    }
                }
            }
            8 => {
                // Opaque repeated int64 attribute (ints, packed wire 2 or unpacked wire 0): seek-only.
                match wire_type {
                    2 => {
                        let len = read_length_prefix(cursor)?;
                        cursor.skip_payload(len).map_err(map_io_error)?;
                    }
                    0 => {
                        // Unpacked wire-0 varints have no length prefix; seek-skip the remainder of this
                        // AttributeProto without reading any opaque integer value bytes and withhold
                        // completeness so trailing nested external-data refs or consumer roles cannot
                        // be silently certified as complete.
                        state.partial = true;
                        state.external_data_complete = false;
                        state.consumer_roles_incomplete = true;
                        if !state.unpacked_payload_warning_reported {
                            state.unpacked_payload_warning_reported = true;
                            state.push_warning(
                                "onnx_unpacked_payload_unsupported",
                                "ONNX AttributeProto uses unpacked wire-0 ints; remainder skipped and external-data completeness withheld",
                            );
                        }
                        let rem = cursor.remaining_in_limit();
                        cursor.skip_payload(rem).map_err(map_io_error)?;
                        return Ok(None);
                    }
                    _ => {
                        return Err(WalkError::Malformed(format!(
                            "unexpected Protobuf wire type {wire_type} for ONNX AttributeProto.ints"
                        )));
                    }
                }
            }
            20 => {
                expect_wire_type(wire_type, 0, "AttributeProto.type")?;
                let val = read_varint_in_frame(cursor, attr_frame)? as i64;
                if capture_int {
                    attr_type = Some(val);
                }
            }
            5 | 10 => {
                // AttributeProto.t (5) and AttributeProto.tensors (10): TensorProto metadata-only walk.
                expect_wire_type(wire_type, 2, "AttributeProto tensor field")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let tensor_frame = LookaheadFrame {
                    inner: 1,
                    parent: 1,
                    grandparent: attr_frame.parent,
                };
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_tensor_proto_fields(cursor, state, depth + 1, tensor_frame);
                cursor.pop_limit(prev);
                let _ = res?;
            }
            6 | 11 => {
                // AttributeProto.g (6) and AttributeProto.graphs (11): nested GraphProto walk.
                expect_wire_type(wire_type, 2, "AttributeProto graph field")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                let next_sub_depth = subgraph_depth.saturating_add(1);
                if next_sub_depth >= state.max_subgraph_depth {
                    state.mark_subgraph_depth_exceeded();
                    cursor.skip_payload(len).map_err(map_io_error)?;
                    continue;
                }
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let nested_scope = match scope {
                    GraphScope::Root | GraphScope::Subgraph => GraphScope::Subgraph,
                    GraphScope::IsolatedExternalOnly => GraphScope::IsolatedExternalOnly,
                };
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_graph_proto(cursor, state, depth + 1, next_sub_depth, nested_scope);
                cursor.pop_limit(prev);
                res?;
            }
            22 | 23 => {
                // AttributeProto.sparse_tensor (22) and sparse_tensors (23): SparseTensorProto walk.
                expect_wire_type(wire_type, 2, "AttributeProto sparse_tensor field")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_sparse_tensor_proto(cursor, state, depth + 1, false);
                cursor.pop_limit(prev);
                res?;
            }
            _ => {
                // [W2-B10]: Never read opaque byte/numeric attribute payloads (s, floats, ints, strings, etc.).
                skip_unknown_field(cursor, state, field_number, wire_type, depth)?;
            }
        }
    }

    if !capture_int {
        return Ok(None);
    }
    // AttributeType::INT == 2 (0 == UNDEFINED / omitted in proto3).
    if attr_type.is_some_and(|t| t != 0 && t != 2) {
        return Ok(None);
    }
    Ok(name.zip(int_val))
}

/// Walks one dense root `GraphProto.initializer` (`TensorProto`) and records its dtype and parameter count.
///
/// Accepts `cursor` scoped to the `TensorProto` limit, `state`, `depth`, and [`LookaheadFrame`].
/// Delegates wire decoding to [`parse_tensor_proto_fields`] with zero weight payload reads,
/// updates `state.dtypes`, and registers the initializer name/count in `state`. Returns
/// `Ok(())` or a [`WalkError`].
fn parse_dense_initializer<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    tensor_frame: LookaheadFrame,
) -> Result<(), WalkError> {
    let parsed = parse_tensor_proto_fields(cursor, state, depth, tensor_frame)?;
    if let Some(dtype) = parsed.data_type {
        *state.dtypes.entry(dtype.to_owned()).or_insert(0) += 1;
        if let Some(elems) = parsed.elem_count {
            let entry = state.dtype_params.entry(dtype).or_insert(0);
            *entry = entry.saturating_add(elems);
        }
    }

    if parsed.name_oversized {
        state.initializer_names_saturated = true;
    }

    if parsed.unpacked_aborted {
        if let Some(n) = parsed.name.filter(|s| !s.is_empty()) {
            state.record_initializer(Some(n), None);
        } else {
            state.initializer_names_saturated = true;
        }
    } else if !parsed.name_oversized {
        state.record_initializer(parsed.name, parsed.elem_count);
    } else {
        state.record_initializer(None, parsed.elem_count);
    }
    Ok(())
}

/// Walks one `SparseTensorProto` (`GraphProto.sparse_initializer` field `15`, or nested attribute).
///
/// Accepts `cursor` scoped to the `SparseTensorProto` limit, `state`, `depth`, and `is_root_initializer`.
/// Walks `values` (`1`, `TensorProto`), `indices` (`2`, `TensorProto`), and `dims` (`3`,
/// packed or unpacked repeated int64) while seek-skipping every weight/index payload field
/// with zero bytes read and discovering all external-data references. When `is_root_initializer`
/// is `true`, registers ONLY `values.name` (per `onnx.proto` `[W2-R9]`, NEVER `indices.name`)
/// in `named_initializers` so genuine graph inputs sharing `indices.name` are not hidden, and
/// accounts for logical `product(dims)` (omitting `parameter_count` if logical `dims` are absent,
/// overflow, or unpacked payloads abort). Returns `Ok(())` or a [`WalkError`].
fn parse_sparse_tensor_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    is_root_initializer: bool,
) -> Result<(), WalkError> {
    let mut values_tensor: Option<ParsedTensor> = None;
    let mut indices_tensor: Option<ParsedTensor> = None;
    let mut dim_count: usize = 0;
    let mut logical_elem_count: Option<u64> = Some(1);
    let mut has_sparse_dims = false;

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "SparseTensorProto.values")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_tensor_proto_fields(
                    cursor,
                    state,
                    depth + 1,
                    LookaheadFrame {
                        inner: 1,
                        parent: 0,
                        grandparent: 0,
                    },
                );
                cursor.pop_limit(prev);
                values_tensor = Some(res?);
            }
            2 => {
                expect_wire_type(wire_type, 2, "SparseTensorProto.indices")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_tensor_proto_fields(
                    cursor,
                    state,
                    depth + 1,
                    LookaheadFrame {
                        inner: 1,
                        parent: 0,
                        grandparent: 0,
                    },
                );
                cursor.pop_limit(prev);
                indices_tensor = Some(res?);
            }
            3 => match wire_type {
                0 => {
                    has_sparse_dims = true;
                    let dim = cursor.read_varint_u64().map_err(map_io_error)? as i64;
                    apply_tensor_dim(dim, &mut dim_count, &mut logical_elem_count)?;
                }
                2 => {
                    has_sparse_dims = true;
                    let len = read_length_prefix(cursor)?;
                    let prev = cursor.push_limit(len).map_err(map_io_error)?;
                    extend_weight_free_window(cursor, len);
                    let res = (|| -> Result<(), WalkError> {
                        while cursor.remaining_in_limit() > 0 {
                            state.bump_element()?;
                            let dim = cursor.read_varint_u64().map_err(map_io_error)? as i64;
                            apply_tensor_dim(dim, &mut dim_count, &mut logical_elem_count)?;
                        }
                        Ok(())
                    })();
                    cursor.pop_limit(prev);
                    res?;
                }
                _ => {
                    return Err(WalkError::Malformed(format!(
                        "unexpected Protobuf wire type {wire_type} for SparseTensorProto.dims"
                    )));
                }
            },
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if !is_root_initializer {
        return Ok(());
    }

    let values_unpacked = values_tensor.as_ref().is_some_and(|t| t.unpacked_aborted);
    let indices_unpacked = indices_tensor.as_ref().is_some_and(|t| t.unpacked_aborted);
    let effective_elems = if has_sparse_dims && !values_unpacked && !indices_unpacked {
        logical_elem_count
    } else {
        state.params_unreliable = true;
        None
    };

    if let Some(ref val) = values_tensor
        && let Some(dtype) = val.data_type
    {
        *state.dtypes.entry(dtype.to_owned()).or_insert(0) += 1;
        if let Some(elems) = effective_elems {
            let entry = state.dtype_params.entry(dtype).or_insert(0);
            *entry = entry.saturating_add(elems);
        }
    }

    // [W2-R9]: Per onnx.proto, ONLY SparseTensorProto.values.name names the sparse initializer.
    let values_name = values_tensor
        .as_ref()
        .and_then(|t| t.name.clone())
        .filter(|s| !s.is_empty());

    if values_tensor.as_ref().is_some_and(|t| t.name_oversized)
        || (values_unpacked && values_name.is_none())
    {
        state.initializer_names_saturated = true;
    }

    state.record_initializer(values_name, effective_elems);
    Ok(())
}

/// Walks one `TensorProto` submessage while seek-skipping every weight payload field with zero payload reads.
///
/// Accepts `cursor` scoped to the `TensorProto` limit, `state`, `depth`, and [`LookaheadFrame`].
/// Decodes `dims` (packed wire-2 and unpacked wire-0), `data_type`, `name`, `external_data`,
/// and `data_location`. Uses `skip_payload` on `raw_data` (field `9`), `string_data` (field `6`),
/// and packed numeric fields (`4, 5, 7, 10, 11` wire-2). Computes minimum tensor storage bytes
/// from `dims` and `data_type` to validate or synthesize external sidecar ranges (`[W2-R11]`).
/// If an unpacked numeric payload field (`wire_type` in `{0, 1, 5}` on `4, 5, 7, 10, 11`) is
/// encountered, stops parsing this tensor immediately without reading payload values, emits
/// `onnx_unpacked_payload_unsupported`, marks `partial`, unreliable totals, and incomplete
/// external-data certification, and seek-skips the remainder of the `TensorProto`.
/// Returns [`ParsedTensor`] or a [`WalkError`].
fn parse_tensor_proto_fields<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    tensor_frame: LookaheadFrame,
) -> Result<ParsedTensor, WalkError> {
    let mut dim_count: usize = 0;
    let mut elem_count: Option<u64> = Some(1);
    let mut data_type_code: Option<i32> = None;
    let mut data_type: Option<&'static str> = None;
    let mut name: Option<String> = None;
    let mut name_oversized = false;
    let mut data_location: i64 = 0;
    let mut ext_location: Option<String> = None;
    let mut ext_offset: Option<String> = None;
    let mut ext_length: Option<String> = None;
    let mut seen_location = false;
    let mut seen_offset = false;
    let mut seen_length = false;
    let mut seen_checksum = false;
    let mut ext_entry_invalid = false;
    let mut ext_duplicate_key = false;
    let mut unpacked_aborted = false;

    while cursor.remaining_in_limit() > 0 {
        // Earliest possible payload byte inside TensorProto (even unpacked wire-0/5) is 1 byte ahead (field tag).
        extend_frame_lookahead(cursor, 0, tensor_frame);
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => match wire_type {
                0 => {
                    let dim = read_varint_in_frame(cursor, tensor_frame)? as i64;
                    apply_tensor_dim(dim, &mut dim_count, &mut elem_count)?;
                }
                2 => {
                    let len = read_length_prefix_with_lookahead(cursor, 1)?;
                    if len <= WEIGHT_FREE_PREFETCH_CAP {
                        extend_frame_lookahead(cursor, len, tensor_frame);
                    }
                    let prev = cursor.push_limit(len).map_err(map_io_error)?;
                    if len > WEIGHT_FREE_PREFETCH_CAP {
                        extend_weight_free_window(cursor, len);
                    }
                    let res = (|| -> Result<(), WalkError> {
                        while cursor.remaining_in_limit() > 0 {
                            state.bump_element()?;
                            let dim = cursor.read_varint_u64().map_err(map_io_error)? as i64;
                            apply_tensor_dim(dim, &mut dim_count, &mut elem_count)?;
                        }
                        Ok(())
                    })();
                    cursor.pop_limit(prev);
                    res?;
                }
                _ => {
                    return Err(WalkError::Malformed(format!(
                        "unexpected Protobuf wire type {wire_type} for TensorProto.dims"
                    )));
                }
            },
            2 => {
                expect_wire_type(wire_type, 0, "TensorProto.data_type")?;
                let code = read_varint_in_frame(cursor, tensor_frame)? as i32;
                data_type_code = Some(code);
                data_type = onnx_dtype_name(code);
            }
            3 | 6 | 9 | 16 => {
                // segment (3), string_data (6), raw_data (9), metadata_props (16): NEVER prefetch payload.
                expect_wire_type(wire_type, 2, "TensorProto payload/bytes field")?;
                let len = read_length_prefix(cursor)?;
                cursor.skip_payload(len).map_err(map_io_error)?;
            }
            12 => {
                // doc_string (12): pure metadata string; inline-discard when small, else seek-skip.
                expect_wire_type(wire_type, 2, "TensorProto.doc_string")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                discard_or_skip_in_frame(cursor, len, INLINE_METADATA_PREFETCH_CAP, tensor_frame)?;
            }
            4 | 5 | 7 | 10 | 11 => {
                // float_data (4), int32_data (5), int64_data (7), double_data (10), uint64_data (11)
                if wire_type == 2 {
                    let len = read_length_prefix(cursor)?;
                    cursor.skip_payload(len).map_err(map_io_error)?;
                } else if matches!(wire_type, 0 | 1 | 5) {
                    // Unpacked numeric payload: do NOT read payload values; skip rest of TensorProto.
                    unpacked_aborted = true;
                    state.partial = true;
                    state.params_unreliable = true;
                    state.io_truncated = true;
                    state.external_data_complete = false;
                    state.unpacked_payload_seen = true;
                    if !state.unpacked_payload_warning_reported {
                        state.unpacked_payload_warning_reported = true;
                        state.push_warning(
                            "onnx_unpacked_payload_unsupported",
                            "ONNX TensorProto uses unpacked numeric payload fields; payload skipped and parameter totals omitted",
                        );
                    }
                    let rem = cursor.remaining_in_limit();
                    cursor.skip_payload(rem).map_err(map_io_error)?;
                    break;
                } else {
                    return Err(WalkError::Malformed(format!(
                        "unexpected Protobuf wire type {wire_type} for TensorProto numeric payload field {field_number}"
                    )));
                }
            }
            8 => {
                expect_wire_type(wire_type, 2, "TensorProto.name")?;
                match read_bounded_string_in_frame(cursor, 256, tensor_frame)? {
                    Some(s) => name = Some(s),
                    None => name_oversized = true,
                }
            }
            13 => {
                expect_wire_type(wire_type, 2, "TensorProto.external_data")?;
                let len = read_length_prefix_with_lookahead(cursor, 1)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                if len <= INLINE_METADATA_PREFETCH_CAP {
                    extend_frame_lookahead(cursor, len, tensor_frame);
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_external_data_entry(cursor, state, depth + 1);
                cursor.pop_limit(prev);
                match res? {
                    ExternalEntry::Pair(k, v) => match k.as_str() {
                        "location" => {
                            if seen_location {
                                ext_duplicate_key = true;
                            }
                            seen_location = true;
                            ext_location = Some(v);
                        }
                        "offset" => {
                            if seen_offset {
                                ext_duplicate_key = true;
                            }
                            seen_offset = true;
                            ext_offset = Some(v);
                        }
                        "length" => {
                            if seen_length {
                                ext_duplicate_key = true;
                            }
                            seen_length = true;
                            ext_length = Some(v);
                        }
                        "checksum" => {
                            if seen_checksum {
                                ext_duplicate_key = true;
                            }
                            seen_checksum = true;
                        }
                        _ => {}
                    },
                    ExternalEntry::Oversized | ExternalEntry::Incomplete => {
                        ext_entry_invalid = true;
                    }
                }
            }
            14 => {
                expect_wire_type(wire_type, 0, "TensorProto.data_location")?;
                data_location = read_varint_in_frame(cursor, tensor_frame)? as i64;
                if data_location == 1 {
                    state.external_weights = true;
                }
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if data_location == 1 || ext_location.is_some() || ext_entry_invalid || ext_duplicate_key {
        state.external_weights = true;
        if ext_entry_invalid {
            state.mark_external_data_invalid_range(
                "ONNX external_data entry was missing key/value or exceeded bounded length cap",
            );
        } else if ext_duplicate_key {
            state.mark_external_data_invalid_range(
                "ONNX external_data contains duplicate location/offset/length/checksum keys",
            );
        } else if let Some(loc) = ext_location.as_deref() {
            let min_storage_bytes = min_tensor_storage_bytes(elem_count, data_type_code);
            state.record_external_data(
                loc,
                ext_offset.as_deref(),
                ext_length.as_deref(),
                min_storage_bytes,
            );
        } else if data_location == 1 {
            state.mark_external_data_invalid_range(
                "ONNX external tensor declares EXTERNAL data_location without a location entry",
            );
        }
    }

    Ok(ParsedTensor {
        name,
        name_oversized,
        elem_count,
        data_type_code,
        data_type,
        unpacked_aborted,
    })
}

/// Computes the minimum storage bytes required by an ONNX tensor from its element count and `TensorProto.DataType` code.
///
/// Accepts `elem_count` (product of non-negative `dims`) and `data_type_code`.
/// Handles 2-bit packed (`UINT2=25`, `INT2=26` -> `ceil(elems / 4)`), 4-bit packed
/// (`UINT4=21`, `INT4=22`, `FLOAT4E2M1=23` -> `ceil(elems / 2)`), 6-bit packed
/// (`FLOAT6E2M3=27`, `FLOAT6E3M2=28` -> `ceil(elems * 6 / 8)`), and 8/16/32/64/128-bit
/// numeric/bool/complex types. Returns `None` for `UNDEFINED` (`0`), `STRING` (`8`),
/// unknown dtype codes, missing `elem_count`, or `u64` arithmetic overflow. Performs no I/O.
fn min_tensor_storage_bytes(elem_count: Option<u64>, data_type_code: Option<i32>) -> Option<u64> {
    let elems = elem_count?;
    let code = data_type_code?;
    match code {
        // 2-bit packed types: UINT2 (25), INT2 (26) -> ceil(elems * 2 / 8)
        25 | 26 => Some(elems.div_ceil(4)),
        // 4-bit packed types: UINT4 (21), INT4 (22), FLOAT4E2M1 (23) -> ceil(elems * 4 / 8)
        21..=23 => Some(elems.div_ceil(2)),
        // 6-bit packed types: FLOAT6E2M3 (27), FLOAT6E3M2 (28) -> ceil(elems * 6 / 8)
        27 | 28 => u64::try_from((u128::from(elems) * 6).div_ceil(8)).ok(),
        // 8-bit types: UINT8 (2), INT8 (3), BOOL (9), FLOAT8* (17, 18, 19, 20, 24)
        2 | 3 | 9 | 17 | 18 | 19 | 20 | 24 => Some(elems),
        // 16-bit types: UINT16 (4), INT16 (5), FLOAT16 (10), BFLOAT16 (16)
        4 | 5 | 10 | 16 => elems.checked_mul(2),
        // 32-bit types: FLOAT (1), INT32 (6), UINT32 (12)
        1 | 6 | 12 => elems.checked_mul(4),
        // 64-bit types: INT64 (7), DOUBLE (11), UINT64 (13), COMPLEX64 (14)
        7 | 11 | 13 | 14 => elems.checked_mul(8),
        // 128-bit types: COMPLEX128 (15)
        15 => elems.checked_mul(16),
        // UNDEFINED (0), STRING (8), or unknown codes cannot determine fixed byte storage.
        _ => None,
    }
}

/// Validates and multiplies one `TensorProto` or `SparseTensorProto` dimension into the running element product.
///
/// Accepts signed `dim`, mutable `dim_count`, and mutable `elem_count`.
/// Rejects negative dimensions or tensor ranks exceeding [`ONNX_MAX_TENSOR_DIMS`] with
/// [`WalkError::Malformed`], and clears `elem_count` to `None` on `u64` overflow.
/// Performs no I/O.
fn apply_tensor_dim(
    dim: i64,
    dim_count: &mut usize,
    elem_count: &mut Option<u64>,
) -> Result<(), WalkError> {
    if dim < 0 {
        return Err(WalkError::Malformed(format!(
            "negative dimension ({dim}) in ONNX tensor dims"
        )));
    }
    *dim_count += 1;
    if *dim_count > ONNX_MAX_TENSOR_DIMS {
        return Err(WalkError::Malformed(
            "ONNX tensor rank exceeds maximum supported dimensions".to_owned(),
        ));
    }
    *elem_count = elem_count.and_then(|acc| acc.checked_mul(dim as u64));
    Ok(())
}

/// Parses one `ValueInfoProto` (`GraphProto.input` or `GraphProto.output`).
///
/// Accepts `cursor` scoped to the `ValueInfoProto` limit, `state`, and `depth`.
/// Extracts `name` (field `1`, `<= 256 B`) and `type.tensor_type` (`elem_type` and `shape`).
/// Returns `Ok(Some(OnnxTensorDesc))`, `Ok(None)` if the tensor name exceeded `256 B`,
/// or a [`WalkError`].
fn parse_value_info_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<Option<OnnxTensorDesc>, WalkError> {
    let mut name = String::new();
    let mut name_oversized = false;
    let mut dtype: Option<String> = None;
    let mut dims: Vec<String> = Vec::new();

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "ValueInfoProto.name")?;
                match read_bounded_string(cursor, 256)? {
                    Some(s) => name = s,
                    None => name_oversized = true,
                }
            }
            2 => {
                expect_wire_type(wire_type, 2, "ValueInfoProto.type")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_type_proto(cursor, state, depth + 1, &mut dtype, &mut dims);
                cursor.pop_limit(prev);
                res?;
            }
            3 | 4 => {
                expect_wire_type(wire_type, 2, "ValueInfoProto skipped field")?;
                let len = read_length_prefix(cursor)?;
                cursor.skip_payload(len).map_err(map_io_error)?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if name_oversized {
        return Ok(None);
    }
    Ok(Some(OnnxTensorDesc { name, dtype, dims }))
}

/// Extracts only `ValueInfoProto.name` (field `1`, `<= 256 B`) while skipping all type and metadata fields.
///
/// Accepts `cursor` scoped to the `ValueInfoProto` limit, `state`, and `depth`.
/// Used to track exported graph output names in `regular_consumers` beyond the 64-entry
/// presentation cap and inside nested subgraphs. Returns `Ok(Some(name))` (possibly empty if
/// omitted), `Ok(None)` if the name exceeded `256 B`, or a [`WalkError`].
fn parse_value_info_name_only<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<Option<String>, WalkError> {
    let mut name = String::new();
    let mut name_oversized = false;

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "ValueInfoProto.name")?;
                match read_bounded_string(cursor, 256)? {
                    Some(s) => name = s,
                    None => name_oversized = true,
                }
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    if name_oversized {
        return Ok(None);
    }
    Ok(Some(name))
}

/// Walks `TypeProto` (`ValueInfoProto.type`) to extract `tensor_type` (field `1`).
///
/// Accepts `cursor`, `state`, `depth`, and output slots `dtype` and `dims`.
/// Seek-skips non-tensor type variants (`sequence_type`, `map_type`, `sparse_tensor_type`,
/// `optional_type`). Returns `Ok(())` or a [`WalkError`].
fn parse_type_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    dtype: &mut Option<String>,
    dims: &mut Vec<String>,
) -> Result<(), WalkError> {
    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "TypeProto.tensor_type")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_tensor_type_proto(cursor, state, depth + 1, dtype, dims);
                cursor.pop_limit(prev);
                res?;
            }
            4 | 5 | 6 | 8 | 9 => {
                expect_wire_type(wire_type, 2, "TypeProto non-tensor field")?;
                let len = read_length_prefix(cursor)?;
                cursor.skip_payload(len).map_err(map_io_error)?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }
    Ok(())
}

/// Walks `TypeProto.Tensor` (`elem_type` field `1`, `shape` field `2`).
///
/// Accepts `cursor`, `state`, `depth`, and output slots `dtype` and `dims`.
/// Returns `Ok(())` or a [`WalkError`].
fn parse_tensor_type_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    dtype: &mut Option<String>,
    dims: &mut Vec<String>,
) -> Result<(), WalkError> {
    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 0, "TypeProto.Tensor.elem_type")?;
                let code = cursor.read_varint_u64().map_err(map_io_error)? as i32;
                *dtype = onnx_dtype_name(code).map(str::to_owned);
            }
            2 => {
                expect_wire_type(wire_type, 2, "TypeProto.Tensor.shape")?;
                let len = read_length_prefix(cursor)?;
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_tensor_shape_proto(cursor, state, depth + 1, dims);
                cursor.pop_limit(prev);
                res?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }
    Ok(())
}

/// Walks `TensorShapeProto` (`repeated Dimension dim` field `1`).
///
/// Accepts `cursor`, `state`, `depth`, and output vector `dims`.
/// Retains up to [`ONNX_MAX_TENSOR_DIMS`] dimensions and skips excess entries cleanly.
/// Returns `Ok(())` or a [`WalkError`].
fn parse_tensor_shape_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
    dims: &mut Vec<String>,
) -> Result<(), WalkError> {
    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 2, "TensorShapeProto.dim")?;
                let len = read_length_prefix(cursor)?;
                if dims.len() >= ONNX_MAX_TENSOR_DIMS {
                    cursor.skip_payload(len).map_err(map_io_error)?;
                    continue;
                }
                if depth >= state.max_depth {
                    return Err(WalkError::Malformed(
                        "ONNX Protobuf nesting depth exceeded maximum".to_owned(),
                    ));
                }
                let prev = cursor.push_limit(len).map_err(map_io_error)?;
                let res = parse_dimension_proto(cursor, state, depth + 1);
                cursor.pop_limit(prev);
                dims.push(res?);
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }
    Ok(())
}

/// Walks one `TensorShapeProto.Dimension` submessage (`dim_value` field `1` or `dim_param` field `2`).
///
/// Accepts `cursor`, `state`, and `depth`. Returns the formatted numeric dimension,
/// bounded symbolic `dim_param` (`<= 64 B`), or `"?"` for anonymous/oversized dynamic dims,
/// or a [`WalkError`].
fn parse_dimension_proto<R: Read + Seek>(
    cursor: &mut BoundedSeekCursor<R>,
    state: &mut OnnxState,
    depth: usize,
) -> Result<String, WalkError> {
    let mut dim_repr: Option<String> = None;

    while cursor.remaining_in_limit() > 0 {
        let (field_number, wire_type) = read_tag(cursor, state)?;
        match field_number {
            1 => {
                expect_wire_type(wire_type, 0, "Dimension.dim_value")?;
                let val = cursor.read_varint_u64().map_err(map_io_error)? as i64;
                dim_repr = Some(val.to_string());
            }
            2 => {
                expect_wire_type(wire_type, 2, "Dimension.dim_param")?;
                if let Some(param) = read_bounded_string(cursor, 64)? {
                    let trimmed = param.trim();
                    if !trimmed.is_empty() {
                        dim_repr = Some(trimmed.to_owned());
                    }
                }
            }
            3 => {
                expect_wire_type(wire_type, 2, "Dimension.denotation")?;
                let len = read_length_prefix(cursor)?;
                skip_metadata_len(cursor, len)?;
            }
            _ => skip_unknown_field(cursor, state, field_number, wire_type, depth)?,
        }
    }

    Ok(dim_repr.unwrap_or_else(|| "?".to_owned()))
}

/// Maps an ONNX `TensorProto.DataType` integer enum code to its normalized Glassbox dtype label.
///
/// Accepts `code` (`TensorProto.DataType` discriminant). Returns `Some(&'static str)` for
/// recognized ONNX data types (`1..=28`), or `None` for `UNDEFINED` (`0`) or unknown codes.
/// Performs no I/O and cannot fail.
fn onnx_dtype_name(code: i32) -> Option<&'static str> {
    match code {
        1 => Some("F32"),
        2 => Some("U8"),
        3 => Some("I8"),
        4 => Some("U16"),
        5 => Some("I16"),
        6 => Some("I32"),
        7 => Some("I64"),
        8 => Some("STRING"),
        9 => Some("BOOL"),
        10 => Some("F16"),
        11 => Some("F64"),
        12 => Some("U32"),
        13 => Some("U64"),
        14 => Some("COMPLEX64"),
        15 => Some("COMPLEX128"),
        16 => Some("BF16"),
        17 => Some("F8_E4M3"),
        18 => Some("F8_E4M3_FNUZ"),
        19 => Some("F8_E5M2"),
        20 => Some("F8_E5M2_FNUZ"),
        21 => Some("U4"),
        22 => Some("I4"),
        23 => Some("F4_E2M1"),
        24 => Some("F8_E8M0"),
        25 => Some("UINT2"),
        26 => Some("INT2"),
        27 => Some("FLOAT6E2M3"),
        28 => Some("FLOAT6E3M2"),
        _ => None,
    }
}

/// Reports whether an ONNX standard-domain operator type indicates quantized execution.
///
/// Accepts `op_type`. Returns `true` for `DequantizeLinear`, `QLinearConv`, `QLinearMatMul`,
/// and `DynamicQuantizeLinear`. Performs no I/O and cannot fail.
fn is_standard_onnx_quant_op(op_type: &str) -> bool {
    matches!(
        op_type,
        "DequantizeLinear" | "QLinearConv" | "QLinearMatMul" | "DynamicQuantizeLinear"
    )
}

/// Reports whether a normalized ONNX dtype represents low-bit quantized weight storage.
///
/// Accepts `dtype`. Returns `true` for 2-bit, 4-bit, 6-bit, and 8-bit floating/sub-byte storage types.
/// Performs no I/O and cannot fail.
fn is_quantized_dtype(dtype: &str) -> bool {
    matches!(
        dtype,
        "UINT2"
            | "INT2"
            | "I4"
            | "U4"
            | "F4_E2M1"
            | "FLOAT6E2M3"
            | "FLOAT6E3M2"
            | "F8_E4M3"
            | "F8_E4M3_FNUZ"
            | "F8_E5M2"
            | "F8_E5M2_FNUZ"
            | "F8_E8M0"
    )
}

/// Validates that an ONNX `external_data` `location` is a bare sibling filename without path traversal.
///
/// Accepts `location`. Returns `true` only when `location` is non-empty, not `.` or `..`,
/// does not contain `..`, does not start with `/` or `\`, and contains no `/`, `\`, or NUL bytes.
/// Performs no I/O and cannot fail.
fn is_safe_external_location(location: &str) -> bool {
    !location.is_empty()
        && location != "."
        && location != ".."
        && !location.contains("..")
        && !location.starts_with('/')
        && !location.starts_with('\\')
        && !location.contains('/')
        && !location.contains('\\')
        && !location.contains('\0')
}

/// Applies one allowlisted `ModelProto.metadata_props` `(key, value)` pair to `state`.
///
/// Accepts mutable `state`, `key`, and `value` (already length-bounded). Populates only
/// allowlisted structured fields (never raw prose) when not already set. Performs no I/O
/// and cannot fail.
fn apply_metadata_prop(state: &mut OnnxState, key: &str, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    let lower_key = key.trim().to_ascii_lowercase();
    match lower_key.as_str() {
        "license" if state.model_license.is_none() && trimmed.len() <= 128 => {
            state.model_license = Some(trimmed.to_owned());
        }
        "base_model" | "base_model_name_or_path" if state.model_base_model.is_none() => {
            state.model_base_model = Some(trimmed.to_owned());
        }
        "architecture" | "model_type" if state.model_architecture.is_none() => {
            state.model_architecture = Some(trimmed.to_ascii_lowercase());
        }
        "task" if state.model_task.is_none() => {
            if let Some(task) = normalize_closed_task(trimmed) {
                state.model_task = Some(task.to_owned());
            }
        }
        "huggingface_repo" if state.model_hf_repo.is_none() => {
            state.model_hf_repo = normalize_hf_repo(trimmed, true);
        }
        "repo_url" | "source_url" if state.model_hf_repo.is_none() => {
            state.model_hf_repo = normalize_hf_repo(trimmed, false);
        }
        "title" | "model_name" if state.desc_title.is_none() => {
            state.desc_title = Some(trimmed.to_owned());
        }
        "author" | "authors"
            if state.desc_authors.len() < 8 && !state.desc_authors.iter().any(|a| a == trimmed) =>
        {
            state.desc_authors.push(trimmed.to_owned());
        }
        "producer" if state.desc_producer.is_none() => {
            state.desc_producer = Some(trimmed.to_owned());
        }
        "quantization" if state.model_quantization.is_none() && trimmed.len() <= 64 => {
            state.model_quantization = Some(trimmed.to_owned());
        }
        _ => {}
    }
}

/// Normalizes a task token against Glassbox's closed schema v3 `structure.model.task` vocabulary.
///
/// Accepts `raw`. Returns the canonical lowercase task string when it matches the closed
/// ADR-001 vocabulary, or `None` otherwise. Performs no I/O and cannot fail.
fn normalize_closed_task(raw: &str) -> Option<&'static str> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "text_generation" => Some("text_generation"),
        "feature_extraction" => Some("feature_extraction"),
        "reranking" => Some("reranking"),
        "image_generation" => Some("image_generation"),
        "video_generation" => Some("video_generation"),
        "speech_recognition" => Some("speech_recognition"),
        "text_to_speech" => Some("text_to_speech"),
        "image_classification" => Some("image_classification"),
        "object_detection" => Some("object_detection"),
        "ocr" => Some("ocr"),
        "adapter" => Some("adapter"),
        "projector" => Some("projector"),
        _ => None,
    }
}

/// Normalizes a validated Hugging Face repository reference to `https://huggingface.co/<org>/<repo>`.
///
/// Accepts `raw` and `allow_bare_id` (whether `<org>/<repo>` without the `huggingface.co`
/// URL prefix is accepted). Validates exact 2-segment `[A-Za-z0-9._-]+` syntax with no
/// `.` or `..` components. Returns `Some(canonical_url)` or `None`. Performs no I/O.
fn normalize_hf_repo(raw: &str, allow_bare_id: bool) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = if let Some(after) = trimmed.strip_prefix("https://huggingface.co/") {
        after
    } else if let Some(after) = trimmed.strip_prefix("http://huggingface.co/") {
        after
    } else if allow_bare_id {
        trimmed
    } else {
        return None;
    };
    let rest = rest.strip_suffix(".git").unwrap_or(rest);
    let mut parts = rest.split('/');
    let org = parts.next()?;
    let repo = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if is_valid_hf_segment(org) && is_valid_hf_segment(repo) {
        Some(format!("https://huggingface.co/{org}/{repo}"))
    } else {
        None
    }
}

/// Validates a single Hugging Face `<org>` or `<repo>` path segment.
///
/// Accepts `segment`. Returns `true` iff non-empty, not `.` or `..`, contains no `..`,
/// and every byte is ASCII alphanumeric, `.`, `_`, or `-`. Performs no I/O and cannot fail.
fn is_valid_hf_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains("..")
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Derives the primary quantization or dominant weight precision label from ONNX signals.
///
/// Accepts `&OnnxState`. Prioritizes explicit `metadata_props` quantization, then
/// `com.microsoft::MatMulNBits` bit-width, then standard quant-op storage precision, then
/// dominant weight dtype (preferring floating/quant dtypes over integer shape/index tensors).
/// Returns `Option<String>`. Performs no I/O and cannot fail.
fn derive_onnx_quantization(state: &OnnxState) -> Option<String> {
    if let Some(explicit) = &state.model_quantization {
        return Some(explicit.clone());
    }
    if state.has_ms_matmul_nbits {
        if !state.matmul_nbits_bits_mixed
            && let Some(bits) = state.matmul_nbits_bits
        {
            return Some(format!("INT{bits}"));
        }
        return Some("MatMulNBits".to_owned());
    }
    if state.cap_hit {
        return None;
    }
    if state.has_quant_ops {
        for candidate in ["I4", "U4", "F8_E4M3", "F8_E5M2", "I8", "U8"] {
            if state.dtypes.contains_key(candidate) {
                return Some(match candidate {
                    "I4" | "U4" => "INT4".to_owned(),
                    "I8" | "U8" => "INT8".to_owned(),
                    "F8_E4M3" => "FP8_E4M3".to_owned(),
                    "F8_E5M2" => "FP8_E5M2".to_owned(),
                    other => other.to_owned(),
                });
            }
        }
    }
    let dominant_weight = state
        .dtype_params
        .iter()
        .filter(|(dt, _)| !matches!(**dt, "I64" | "I32" | "BOOL" | "STRING"))
        .max_by_key(|(dt, params)| (*params, *dt))
        .map(|(dt, _)| (*dt).to_owned());
    dominant_weight.or_else(|| {
        state
            .dtypes
            .iter()
            .max_by_key(|(dt, count)| (*count, dt.as_str()))
            .map(|(dt, _)| dt.clone())
    })
}

/// Computes the final logical parameter count across ONNX initializers with role-aware `com.microsoft::MatMulNBits` accounting.
///
/// Accepts `&OnnxState`. Returns `None` when a traversal cap, unpacked payload, ambiguous
/// `com.microsoft::MatMulNBits` mapping, shared packed-weight consumer, or consumer-role cap hit
/// (when `MatMulNBits` is active) prevents exact accounting, when arithmetic overflow occurred,
/// or when `initializer_count == 0`. Counts `K * N` once per exclusive `MatMulNBits` weight
/// initializer, excludes `MatMulNBits` bookkeeping tensors (`scales`, `zero_points`, `g_idx`)
/// ONLY when they have no regular consumers (`[W2-R10]`), and sums raw `product(dims)` for all
/// other initializers. Performs no I/O and cannot fail.
fn compute_logical_parameter_count(state: &OnnxState) -> Option<u64> {
    if state.cap_hit
        || state.params_unreliable
        || state.unpacked_payload_seen
        || state.matmul_nbits_ambiguous
        || state.initializer_count == 0
        || (state.has_ms_matmul_nbits
            && (state.initializer_names_saturated || state.consumer_roles_incomplete))
    {
        return None;
    }

    let mut total = state
        .unnamed_raw_params
        .checked_add(state.overflow_raw_params)?;
    for (name, raw_count) in &state.named_initializers {
        if let Some(logical_kn) = state.matmul_nbits_weights.get(name) {
            // If a packed MatMulNBits weight initializer is also consumed as a regular operand or
            // bookkeeping input, logical vs raw interpretation is ambiguous -> omit total.
            if state.regular_consumers.contains(name)
                || state.matmul_nbits_bookkeeping.contains(name)
            {
                return None;
            }
            total = total.checked_add(*logical_kn)?;
        } else if state.matmul_nbits_bookkeeping.contains(name) {
            // [W2-R10]: Exclude bookkeeping tensor ONLY when it has NO regular consumers.
            if state.regular_consumers.contains(name) {
                total = total.checked_add(*raw_count)?;
            }
        } else {
            total = total.checked_add(*raw_count)?;
        }
    }
    Some(total)
}

/// Finalizes accumulated [`OnnxState`] and [`ModelReadCounters`] into an [`OnnxParseOutput`].
///
/// Accepts `state` and `counters`. Performs post-graph filtering of dense and sparse (`values.name`)
/// initializers out of buffered `candidate_inputs` before applying [`ONNX_MAX_IO_DESCRIPTORS`],
/// sets provenance entries, omits incomplete `node_count` / `initializer_count` / `parameter_count`
/// on cap hits or unpacked payload aborts, and returns [`OnnxParseOutput`]. Performs no I/O and
/// cannot fail.
fn finalize_onnx_output(mut state: OnnxState, counters: ModelReadCounters) -> OnnxParseOutput {
    let mut model = ModelMetadata::new(ModelFormatKind::Onnx);

    if let Some(ir) = state.ir_version {
        model.format_version = Some(format!("ir_v{ir}"));
        model
            .sources
            .insert("format_version".to_owned(), ModelFactSource::BinaryHeader);
    }
    if let Some(arch) = state.model_architecture.take() {
        model.architecture = Some(arch);
        model
            .sources
            .insert("architecture".to_owned(), ModelFactSource::BinaryHeader);
    }
    if let Some(task) = state.model_task.take() {
        model.task = Some(task);
        model
            .sources
            .insert("task".to_owned(), ModelFactSource::BinaryHeader);
    }
    if let Some(license) = state.model_license.take() {
        model.license = Some(license);
        model
            .sources
            .insert("license".to_owned(), ModelFactSource::BinaryHeader);
    }
    if let Some(base) = state.model_base_model.take() {
        model.base_model = Some(base);
        model
            .sources
            .insert("base_model".to_owned(), ModelFactSource::BinaryHeader);
    }
    if let Some(hf) = state.model_hf_repo.take() {
        model.huggingface_repo = Some(hf);
        model
            .sources
            .insert("huggingface_repo".to_owned(), ModelFactSource::BinaryHeader);
    }

    let parameter_count = compute_logical_parameter_count(&state);
    if let Some(params) = parameter_count {
        model.parameter_count = Some(params);
        model
            .sources
            .insert("parameter_count".to_owned(), ModelFactSource::BinaryHeader);
    }

    let quantization = derive_onnx_quantization(&state);
    if let Some(quant) = quantization {
        model.quantization = Some(quant);
        model
            .sources
            .insert("quantization".to_owned(), ModelFactSource::BinaryHeader);
    }

    let mut caps = BTreeSet::new();
    if state.has_quant_ops || state.dtypes.keys().any(|dt| is_quantized_dtype(dt)) {
        caps.insert("quantized".to_owned());
    }
    if !caps.is_empty() {
        model.capabilities = caps.into_iter().collect();
        model
            .sources
            .insert("capabilities".to_owned(), ModelFactSource::BinaryHeader);
    }

    let counts_incomplete = state.cap_hit || state.unpacked_payload_seen;
    if !state.cap_hit {
        model.dtypes = std::mem::take(&mut state.dtypes);
    }

    // Order-independent input filtering: exclude dense + sparse (values.name) initializers BEFORE 64-input cap.
    let mut io_truncated = state.io_truncated
        || state.initializer_names_saturated
        || state.candidate_inputs_overflowed;
    let mut filtered_inputs = Vec::new();
    for candidate in state.candidate_inputs {
        if !candidate.name.is_empty() && state.named_initializers.contains_key(&candidate.name) {
            continue;
        }
        if filtered_inputs.len() >= ONNX_MAX_IO_DESCRIPTORS {
            io_truncated = true;
            break;
        }
        filtered_inputs.push(candidate);
    }

    // [W2-B14]: Omit node_count and initializer_count when traversal capped out or unpacked payload hit.
    let (node_count, initializer_count) = if counts_incomplete {
        (None, None)
    } else {
        (Some(state.node_count), Some(state.initializer_count))
    };

    model.onnx = Some(OnnxSummary {
        opsets: state.opsets,
        node_count,
        initializer_count,
        inputs: filtered_inputs,
        outputs: state.outputs,
        external_weights: state.external_weights,
        io_truncated,
    });

    let producer = match (state.producer_name, state.producer_version) {
        (Some(name), Some(ver)) => Some(format!("{name} {ver}")),
        (Some(name), None) => Some(name),
        (None, Some(ver)) => Some(ver),
        (None, None) => state.desc_producer,
    };
    let description = ModelEmbeddedDescription {
        title: state.desc_title.or(state.graph_name),
        authors: state.desc_authors,
        producer,
    };

    let tensor_count = if counts_incomplete {
        None
    } else {
        Some(state.initializer_count)
    };
    let external_data: Vec<OnnxExternalDataRef> = state
        .external_data
        .into_iter()
        .map(|(location, required_min_bytes)| OnnxExternalDataRef {
            location,
            required_min_bytes,
        })
        .collect();
    let external_data_complete = state.external_data_complete && !counts_incomplete;

    OnnxParseOutput {
        parse: ModelParseResult {
            model,
            tensor_count,
            description,
            diagnostics: state.diagnostics,
            partial: state.partial,
            counters,
        },
        external_data,
        external_data_complete,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::io::{self, Read, Seek, SeekFrom};
    use std::rc::Rc;

    /// Shared handle recording every `[start..end)` byte range read from [`TrackedRangeReader`].
    type ReadRanges = Rc<RefCell<Vec<(u64, u64)>>>;

    /// In-memory seekable reader that records every `[start..end)` byte range physically read.
    #[derive(Debug, Clone)]
    struct TrackedRangeReader {
        data: Vec<u8>,
        pos: u64,
        read_ranges: ReadRanges,
    }

    impl TrackedRangeReader {
        /// Creates a tracked reader over `data` together with a shared handle to observed read ranges.
        ///
        /// Accepts `data`. Returns `(reader, ranges_handle)`. Performs no I/O and cannot fail.
        fn new(data: Vec<u8>) -> (Self, ReadRanges) {
            let ranges = Rc::new(RefCell::new(Vec::new()));
            (
                Self {
                    data,
                    pos: 0,
                    read_ranges: Rc::clone(&ranges),
                },
                ranges,
            )
        }
    }

    impl Read for TrackedRangeReader {
        /// Reads bytes from the in-memory buffer and records the exact `[start..end)` span touched.
        ///
        /// Accepts `&mut self` and destination slice `buf`. Returns byte count read.
        /// Cannot fail on valid in-memory slices.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = usize::try_from(self.pos).unwrap_or(self.data.len());
            if start >= self.data.len() || buf.is_empty() {
                return Ok(0);
            }
            let avail = self.data.len() - start;
            let take = avail.min(buf.len());
            buf[..take].copy_from_slice(&self.data[start..start + take]);
            let end = self.pos + take as u64;
            self.read_ranges.borrow_mut().push((self.pos, end));
            self.pos = end;
            Ok(take)
        }
    }

    impl Seek for TrackedRangeReader {
        /// Updates the logical cursor position within the in-memory buffer.
        ///
        /// Accepts `&mut self` and [`SeekFrom`]. Returns the new position or `InvalidInput`
        /// if seeking before offset `0`.
        fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
            let next: i128 = match style {
                SeekFrom::Start(off) => i128::from(off),
                SeekFrom::End(off) => i128::from(self.data.len() as u64) + i128::from(off),
                SeekFrom::Current(off) => i128::from(self.pos) + i128::from(off),
            };
            if next < 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "seek before start of stream",
                ));
            }
            self.pos = u64::try_from(next).unwrap_or(u64::MAX);
            Ok(self.pos)
        }
    }

    /// Computes how many bytes across `ranges` overlap the half-open interval `[target_start..target_end)`.
    ///
    /// Accepts `ranges`, `target_start`, and `target_end`. Returns total overlapping byte count.
    /// Performs no I/O and cannot fail.
    fn overlap_bytes(ranges: &[(u64, u64)], target_start: u64, target_end: u64) -> u64 {
        ranges
            .iter()
            .map(|&(s, e)| {
                let lo = s.max(target_start);
                let hi = e.min(target_end);
                hi.saturating_sub(lo)
            })
            .sum()
    }

    /// Appends a base-128 Protobuf varint encoding of `value` onto `out`.
    ///
    /// Accepts mutable byte vector `out` and `value`. Performs no I/O and cannot fail.
    fn pb_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let mut byte = (value & 0x7F) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    /// Appends a Protobuf field tag `(field_number << 3) | wire_type` onto `out`.
    ///
    /// Accepts `out`, `field_number`, and `wire_type`. Performs no I/O and cannot fail.
    fn pb_tag(out: &mut Vec<u8>, field_number: u32, wire_type: u8) {
        pb_varint(out, (u64::from(field_number) << 3) | u64::from(wire_type));
    }

    /// Appends a varint field (wire type `0`) onto `out`.
    ///
    /// Accepts `out`, `field_number`, and `value`. Performs no I/O and cannot fail.
    fn pb_varint_field(out: &mut Vec<u8>, field_number: u32, value: u64) {
        pb_tag(out, field_number, 0);
        pb_varint(out, value);
    }

    /// Appends a length-delimited bytes/message field (wire type `2`) onto `out`.
    ///
    /// Accepts `out`, `field_number`, and `payload`. Performs no I/O and cannot fail.
    fn pb_bytes_field(out: &mut Vec<u8>, field_number: u32, payload: &[u8]) {
        pb_tag(out, field_number, 2);
        pb_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    /// Appends a length-delimited UTF-8 string field (wire type `2`) onto `out`.
    ///
    /// Accepts `out`, `field_number`, and `text`. Performs no I/O and cannot fail.
    fn pb_string_field(out: &mut Vec<u8>, field_number: u32, text: &str) {
        pb_bytes_field(out, field_number, text.as_bytes());
    }

    /// Encodes an `OperatorSetIdProto` message with `domain` and `version`.
    ///
    /// Accepts `domain` and `version`. Returns serialized bytes. Performs no I/O and cannot fail.
    fn encode_opset(domain: &str, version: i64) -> Vec<u8> {
        let mut msg = Vec::new();
        if !domain.is_empty() {
            pb_string_field(&mut msg, 1, domain);
        }
        pb_varint_field(&mut msg, 2, version as u64);
        msg
    }

    /// Encodes a `StringStringEntryProto` message with `key` and `value`.
    ///
    /// Accepts `key` and `value`. Returns serialized bytes. Performs no I/O and cannot fail.
    fn encode_kv(key: &str, value: &str) -> Vec<u8> {
        let mut msg = Vec::new();
        pb_string_field(&mut msg, 1, key);
        pb_string_field(&mut msg, 2, value);
        msg
    }

    /// Encodes a `ValueInfoProto` tensor descriptor with numeric or symbolic dimensions.
    ///
    /// Accepts `name`, `elem_type`, and `dims` (`Ok(n)` for static dim, `Err(sym)` for `dim_param`).
    /// Returns serialized bytes. Performs no I/O and cannot fail.
    fn encode_value_info(name: &str, elem_type: i32, dims: &[Result<i64, &str>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for dim in dims {
            let mut dim_msg = Vec::new();
            match dim {
                Ok(v) => pb_varint_field(&mut dim_msg, 1, *v as u64),
                Err(sym) => pb_string_field(&mut dim_msg, 2, sym),
            }
            pb_bytes_field(&mut shape, 1, &dim_msg);
        }
        let mut tensor_type = Vec::new();
        pb_varint_field(&mut tensor_type, 1, elem_type as u64);
        pb_bytes_field(&mut tensor_type, 2, &shape);
        let mut type_proto = Vec::new();
        pb_bytes_field(&mut type_proto, 1, &tensor_type);
        let mut vi = Vec::new();
        pb_string_field(&mut vi, 1, name);
        pb_bytes_field(&mut vi, 2, &type_proto);
        vi
    }

    /// Encodes a `TensorProto` with packed `dims`, `data_type`, `name`, and optional `raw_data`.
    ///
    /// Accepts `name`, `dims`, `data_type`, and optional `raw_data`. Returns serialized bytes.
    /// Performs no I/O and cannot fail.
    fn encode_tensor_proto(
        name: &str,
        dims: &[i64],
        data_type: i32,
        raw_data: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut t = Vec::new();
        let mut packed_dims = Vec::new();
        for &d in dims {
            pb_varint(&mut packed_dims, d as u64);
        }
        pb_bytes_field(&mut t, 1, &packed_dims);
        pb_varint_field(&mut t, 2, data_type as u64);
        pb_string_field(&mut t, 8, name);
        if let Some(raw) = raw_data {
            pb_bytes_field(&mut t, 9, raw);
        }
        t
    }

    /// Encodes an integer `AttributeProto` with `name` and `i` value.
    ///
    /// Accepts `name` and `value`. Returns serialized bytes. Performs no I/O and cannot fail.
    fn encode_int_attr(name: &str, value: i64) -> Vec<u8> {
        let mut attr = Vec::new();
        pb_string_field(&mut attr, 1, name);
        pb_varint_field(&mut attr, 3, value as u64);
        pb_varint_field(&mut attr, 20, 2); // AttributeType::INT
        attr
    }

    /// Encodes a `NodeProto` with inputs, `op_type`, optional `domain`, and integer attributes.
    ///
    /// Accepts `inputs`, `op_type`, optional `domain`, and `int_attrs`. Returns serialized bytes.
    /// Performs no I/O and cannot fail.
    fn encode_node(
        inputs: &[&str],
        op_type: &str,
        domain: Option<&str>,
        int_attrs: &[(&str, i64)],
    ) -> Vec<u8> {
        let mut node = Vec::new();
        for inp in inputs {
            pb_string_field(&mut node, 1, inp);
        }
        pb_string_field(&mut node, 4, op_type);
        for &(k, v) in int_attrs {
            let attr = encode_int_attr(k, v);
            pb_bytes_field(&mut node, 5, &attr);
        }
        if let Some(dom) = domain {
            pb_string_field(&mut node, 7, dom);
        }
        node
    }

    #[test]
    fn skips_multi_mb_raw_data_with_zero_payload_reads_and_recovers_trailing_fields() {
        let payload_len: usize = 4 * 1024 * 1024;
        let sentinel_payload = vec![0xABu8; payload_len];

        let mut tensor = Vec::new();
        pb_varint_field(&mut tensor, 1, 1024);
        pb_varint_field(&mut tensor, 1, 1024);
        pb_varint_field(&mut tensor, 2, 1); // F32
        pb_string_field(&mut tensor, 8, "fc.weight");
        pb_tag(&mut tensor, 9, 2);
        pb_varint(&mut tensor, sentinel_payload.len() as u64);
        let raw_in_tensor_start = tensor.len();
        tensor.extend_from_slice(&sentinel_payload);

        let mut graph = Vec::new();
        pb_string_field(&mut graph, 2, "big_weight_graph");
        pb_tag(&mut graph, 5, 2);
        pb_varint(&mut graph, tensor.len() as u64);
        let tensor_in_graph_start = graph.len();
        graph.extend_from_slice(&tensor);

        let trailing_output = encode_value_info("logits", 1, &[Err("batch"), Ok(1000)]);
        pb_bytes_field(&mut graph, 12, &trailing_output);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_string_field(&mut model_bytes, 2, "pytorch");
        pb_string_field(&mut model_bytes, 3, "2.4.0");
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_in_model_start = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let trailing_opset = encode_opset("", 17);
        pb_bytes_field(&mut model_bytes, 8, &trailing_opset);

        let raw_start = (graph_in_model_start + tensor_in_graph_start + raw_in_tensor_start) as u64;
        let raw_end = raw_start + payload_len as u64;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let parsed = parse_onnx(reader, file_len).expect("valid ONNX with 4 MiB raw_data");

        assert_eq!(
            overlap_bytes(&ranges.borrow(), raw_start, raw_end),
            0,
            "zero bytes inside raw_data payload range may be read"
        );
        assert!(parsed.counters.metadata_bytes_examined < 1024);
        assert!(parsed.counters.seeks_issued >= 1);
        assert!(!parsed.partial);
        assert_eq!(parsed.model.format, ModelFormatKind::Onnx);
        assert_eq!(parsed.model.format_version.as_deref(), Some("ir_v10"));
        assert_eq!(parsed.model.parameter_count, Some(1024 * 1024));
        assert_eq!(parsed.tensor_count, Some(1));
        assert_eq!(
            parsed.description.title.as_deref(),
            Some("big_weight_graph")
        );
        assert_eq!(
            parsed.description.producer.as_deref(),
            Some("pytorch 2.4.0")
        );

        let onnx = parsed.model.onnx.as_ref().expect("onnx summary present");
        assert_eq!(onnx.opsets.get("ai.onnx"), Some(&17));
        assert_eq!(onnx.node_count, Some(0));
        assert_eq!(onnx.initializer_count, Some(1));
        assert_eq!(onnx.outputs.len(), 1);
        assert_eq!(onnx.outputs[0].name, "logits");
        assert_eq!(onnx.outputs[0].dtype.as_deref(), Some("F32"));
        assert_eq!(onnx.outputs[0].dims, vec!["batch", "1000"]);
    }

    #[test]
    fn constant_node_attribute_tensor_payload_is_seek_skipped_with_zero_reads() {
        let small_payload = vec![0xDEu8; 64];
        let mut small_tensor = Vec::new();
        pb_varint_field(&mut small_tensor, 1, 16);
        pb_varint_field(&mut small_tensor, 2, 1);
        pb_tag(&mut small_tensor, 9, 2);
        pb_varint(&mut small_tensor, small_payload.len() as u64);
        let small_raw_in_tensor = small_tensor.len();
        small_tensor.extend_from_slice(&small_payload);

        let mut attr1 = Vec::new();
        pb_string_field(&mut attr1, 1, "value");
        pb_tag(&mut attr1, 5, 2); // AttributeProto.t (TensorProto)
        pb_varint(&mut attr1, small_tensor.len() as u64);
        let tensor_in_attr1 = attr1.len();
        attr1.extend_from_slice(&small_tensor);
        pb_varint_field(&mut attr1, 20, 4); // AttributeType::TENSOR

        let mut node1 = Vec::new();
        pb_string_field(&mut node1, 4, "Constant");
        pb_tag(&mut node1, 5, 2);
        pb_varint(&mut node1, attr1.len() as u64);
        let attr1_in_node1 = node1.len();
        node1.extend_from_slice(&attr1);

        let reordered_payload = vec![0xADu8; 128];
        let mut reordered_tensor = Vec::new();
        pb_varint_field(&mut reordered_tensor, 1, 32);
        pb_varint_field(&mut reordered_tensor, 2, 1);
        pb_tag(&mut reordered_tensor, 9, 2);
        pb_varint(&mut reordered_tensor, reordered_payload.len() as u64);
        let raw_in_reordered_tensor = reordered_tensor.len();
        reordered_tensor.extend_from_slice(&reordered_payload);

        let mut attr2 = Vec::new();
        pb_string_field(&mut attr2, 1, "value");
        pb_tag(&mut attr2, 5, 2);
        pb_varint(&mut attr2, reordered_tensor.len() as u64);
        let tensor_in_attr2 = attr2.len();
        attr2.extend_from_slice(&reordered_tensor);

        let mut node2 = Vec::new();
        pb_tag(&mut node2, 5, 2);
        pb_varint(&mut node2, attr2.len() as u64);
        let attr2_in_node2 = node2.len();
        node2.extend_from_slice(&attr2);
        pb_string_field(&mut node2, 4, "Constant");

        let mut graph = Vec::new();
        pb_tag(&mut graph, 1, 2);
        pb_varint(&mut graph, node1.len() as u64);
        let node1_in_graph = graph.len();
        graph.extend_from_slice(&node1);

        pb_tag(&mut graph, 1, 2);
        pb_varint(&mut graph, node2.len() as u64);
        let node2_in_graph = graph.len();
        graph.extend_from_slice(&node2);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_in_model = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let p1_start = (graph_in_model
            + node1_in_graph
            + attr1_in_node1
            + tensor_in_attr1
            + small_raw_in_tensor) as u64;
        let p1_end = p1_start + small_payload.len() as u64;

        let p2_start = (graph_in_model
            + node2_in_graph
            + attr2_in_node2
            + tensor_in_attr2
            + raw_in_reordered_tensor) as u64;
        let p2_end = p2_start + reordered_payload.len() as u64;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let parsed =
            parse_onnx(reader, file_len).expect("valid ONNX with Constant attribute tensors");

        assert_eq!(
            overlap_bytes(&ranges.borrow(), p1_start, p1_end),
            0,
            "zero bytes may be read from normal-order Constant AttributeProto.t payload"
        );
        assert_eq!(
            overlap_bytes(&ranges.borrow(), p2_start, p2_end),
            0,
            "zero bytes may be read from reordered Constant AttributeProto.t payload"
        );
        assert_eq!(
            parsed.model.onnx.as_ref().expect("onnx").node_count,
            Some(2)
        );
    }

    #[test]
    fn sparse_initializer_field_15_only_values_name_excluded_from_inputs_with_zero_payload_reads() {
        let val_payload = vec![0x11u8; 4096];
        let mut values = Vec::new();
        pb_varint_field(&mut values, 1, 1024);
        pb_varint_field(&mut values, 2, 1); // F32
        pb_string_field(&mut values, 8, "sparse_w");
        pb_tag(&mut values, 9, 2);
        pb_varint(&mut values, val_payload.len() as u64);
        let val_raw_in_values = values.len();
        values.extend_from_slice(&val_payload);

        let idx_payload = vec![0x22u8; 2048];
        let mut indices = Vec::new();
        pb_varint_field(&mut indices, 1, 256);
        pb_varint_field(&mut indices, 2, 7); // I64
        pb_string_field(&mut indices, 8, "sparse_w_indices");
        pb_tag(&mut indices, 9, 2);
        pb_varint(&mut indices, idx_payload.len() as u64);
        let idx_raw_in_indices = indices.len();
        indices.extend_from_slice(&idx_payload);

        let mut sparse = Vec::new();
        pb_tag(&mut sparse, 1, 2); // values
        pb_varint(&mut sparse, values.len() as u64);
        let values_in_sparse = sparse.len();
        sparse.extend_from_slice(&values);

        pb_tag(&mut sparse, 2, 2); // indices
        pb_varint(&mut sparse, indices.len() as u64);
        let indices_in_sparse = sparse.len();
        sparse.extend_from_slice(&indices);

        // SparseTensorProto.dims (field 3): logical dense shape [16, 32] = 512 params
        pb_varint_field(&mut sparse, 3, 16);
        pb_varint_field(&mut sparse, 3, 32);

        let mut graph = Vec::new();
        // [W2-R9]: `sparse_w` matches values.name -> MUST be filtered out.
        // `sparse_w_indices` matches indices.name -> MUST NOT be hidden from graph inputs!
        pb_bytes_field(
            &mut graph,
            11,
            &encode_value_info("sparse_w", 1, &[Ok(16), Ok(32)]),
        );
        pb_bytes_field(
            &mut graph,
            11,
            &encode_value_info("sparse_w_indices", 7, &[Ok(256)]),
        );
        pb_bytes_field(
            &mut graph,
            11,
            &encode_value_info("real_input", 1, &[Ok(16)]),
        );
        pb_tag(&mut graph, 15, 2); // GraphProto.sparse_initializer == field 15
        pb_varint(&mut graph, sparse.len() as u64);
        let sparse_in_graph = graph.len();
        graph.extend_from_slice(&sparse);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_in_model = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let val_start =
            (graph_in_model + sparse_in_graph + values_in_sparse + val_raw_in_values) as u64;
        let val_end = val_start + val_payload.len() as u64;
        let idx_start =
            (graph_in_model + sparse_in_graph + indices_in_sparse + idx_raw_in_indices) as u64;
        let idx_end = idx_start + idx_payload.len() as u64;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let parsed = parse_onnx(reader, file_len).expect("valid ONNX with sparse_initializer");

        assert_eq!(overlap_bytes(&ranges.borrow(), val_start, val_end), 0);
        assert_eq!(overlap_bytes(&ranges.borrow(), idx_start, idx_end), 0);

        let onnx = parsed.model.onnx.as_ref().expect("onnx summary");
        assert_eq!(onnx.initializer_count, Some(1));
        let input_names: Vec<&str> = onnx.inputs.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(input_names, vec!["sparse_w_indices", "real_input"]);
        assert_eq!(parsed.model.parameter_count, Some(16 * 32));
        assert_eq!(parsed.tensor_count, Some(1));
    }

    #[test]
    fn reordered_inputs_before_initializers_exclude_initializers_before_64_cap() {
        let mut graph = Vec::new();
        for i in 0..50 {
            let vi = encode_value_info(&format!("w_{i}"), 10, &[Ok(4), Ok(4)]);
            pb_bytes_field(&mut graph, 11, &vi);
        }
        for i in 0..30 {
            let vi = encode_value_info(&format!("x_{i}"), 7, &[Err("seq")]);
            pb_bytes_field(&mut graph, 11, &vi);
        }
        for i in 0..50 {
            let t = encode_tensor_proto(&format!("w_{i}"), &[4, 4], 10, None);
            pb_bytes_field(&mut graph, 5, &t);
        }

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 9);
        pb_bytes_field(&mut model_bytes, 7, &graph);

        let file_len = model_bytes.len() as u64;
        let (reader, _) = TrackedRangeReader::new(model_bytes);
        let parsed = parse_onnx(reader, file_len).expect("valid reordered ONNX");
        let onnx = parsed.model.onnx.as_ref().expect("onnx summary");

        assert_eq!(onnx.initializer_count, Some(50));
        assert_eq!(onnx.inputs.len(), 30);
        assert!(!onnx.io_truncated);
        assert!(onnx.inputs.iter().all(|inp| inp.name.starts_with("x_")));

        let mut graph_over = Vec::new();
        for i in 0..10 {
            let vi = encode_value_info(&format!("init_{i}"), 1, &[Ok(2)]);
            pb_bytes_field(&mut graph_over, 11, &vi);
        }
        for i in 0..70 {
            let vi = encode_value_info(&format!("in_{i}"), 1, &[Ok(1)]);
            pb_bytes_field(&mut graph_over, 11, &vi);
        }
        for i in 0..10 {
            let t = encode_tensor_proto(&format!("init_{i}"), &[2], 1, None);
            pb_bytes_field(&mut graph_over, 5, &t);
        }
        let mut model_over = Vec::new();
        pb_varint_field(&mut model_over, 1, 9);
        pb_bytes_field(&mut model_over, 7, &graph_over);
        let file_len_over = model_over.len() as u64;
        let (reader_over, _) = TrackedRangeReader::new(model_over);
        let parsed_over = parse_onnx(reader_over, file_len_over).expect("valid capped I/O ONNX");
        let onnx_over = parsed_over.model.onnx.as_ref().expect("onnx summary");
        assert_eq!(onnx_over.inputs.len(), ONNX_MAX_IO_DESCRIPTORS);
        assert!(onnx_over.io_truncated);
        assert!(
            onnx_over
                .inputs
                .iter()
                .all(|inp| inp.name.starts_with("in_"))
        );
    }

    #[test]
    fn matmul_nbits_counts_logical_k_times_n_once_per_referenced_weight_initializer() {
        let mut graph = Vec::new();

        let n1 = encode_node(
            &["hidden", "q_proj.weight", "q_proj.scales", "q_proj.zp"],
            "MatMulNBits",
            Some("com.microsoft"),
            &[("K", 128), ("N", 64), ("bits", 4)],
        );
        let n2 = encode_node(
            &["hidden2", "q_proj.weight", "q_proj.scales", "q_proj.zp"],
            "MatMulNBits",
            Some("com.microsoft"),
            &[("K", 128), ("N", 64), ("bits", 4)],
        );
        pb_bytes_field(&mut graph, 1, &n1);
        pb_bytes_field(&mut graph, 1, &n2);

        let packed_w = encode_tensor_proto("q_proj.weight", &[64, 4, 20], 2, None);
        let scales = encode_tensor_proto("q_proj.scales", &[256], 10, None);
        let zp = encode_tensor_proto("q_proj.zp", &[128], 2, None);
        let bias = encode_tensor_proto("q_proj.bias", &[64], 10, None);
        pb_bytes_field(&mut graph, 5, &packed_w);
        pb_bytes_field(&mut graph, 5, &scales);
        pb_bytes_field(&mut graph, 5, &zp);
        pb_bytes_field(&mut graph, 5, &bias);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 7, &graph);
        pb_bytes_field(&mut model_bytes, 8, &encode_opset("com.microsoft", 1));

        let file_len = model_bytes.len() as u64;
        let (reader, _) = TrackedRangeReader::new(model_bytes);
        let parsed = parse_onnx(reader, file_len).expect("valid MatMulNBits ONNX");

        assert_eq!(parsed.model.parameter_count, Some(128 * 64 + 64));
        assert_eq!(parsed.model.quantization.as_deref(), Some("INT4"));
        assert!(parsed.model.capabilities.contains(&"quantized".to_owned()));
        let onnx = parsed.model.onnx.as_ref().expect("onnx summary");
        assert_eq!(onnx.node_count, Some(2));
        assert_eq!(onnx.initializer_count, Some(4));
        assert_eq!(onnx.opsets.get("com.microsoft"), Some(&1));
    }

    #[test]
    fn matmul_nbits_strict_domain_reordered_attributes_and_ambiguous_omission() {
        // (a) Empty-domain MatMulNBits must be ignored.
        let mut g_empty_dom = Vec::new();
        let node_empty_dom = encode_node(
            &["x", "w"],
            "MatMulNBits",
            None,
            &[("K", 128), ("N", 64), ("bits", 4)],
        );
        pb_bytes_field(&mut g_empty_dom, 1, &node_empty_dom);
        pb_bytes_field(
            &mut g_empty_dom,
            5,
            &encode_tensor_proto("w", &[10, 10], 1, None),
        );
        let mut m_empty_dom = Vec::new();
        pb_varint_field(&mut m_empty_dom, 1, 10);
        pb_bytes_field(&mut m_empty_dom, 7, &g_empty_dom);
        let len_ed = m_empty_dom.len() as u64;
        let (r_ed, _) = TrackedRangeReader::new(m_empty_dom);
        let p_ed = parse_onnx(r_ed, len_ed).expect("empty-domain MatMulNBits parses normally");
        assert_eq!(p_ed.model.parameter_count, Some(100));
        assert_eq!(p_ed.model.quantization.as_deref(), Some("F32"));
        assert!(p_ed.model.capabilities.is_empty());

        // (b) Reordered com.microsoft::MatMulNBits (attribute arrives BEFORE op_type and domain).
        let mut reordered_node = Vec::new();
        pb_bytes_field(&mut reordered_node, 5, &encode_int_attr("K", 64));
        pb_bytes_field(&mut reordered_node, 5, &encode_int_attr("N", 32));
        pb_bytes_field(&mut reordered_node, 5, &encode_int_attr("bits", 4));
        pb_string_field(&mut reordered_node, 1, "x");
        pb_string_field(&mut reordered_node, 1, "w_reordered");
        pb_string_field(&mut reordered_node, 7, "com.microsoft");
        pb_string_field(&mut reordered_node, 4, "MatMulNBits");

        let mut g_reord = Vec::new();
        pb_bytes_field(&mut g_reord, 1, &reordered_node);
        pb_bytes_field(
            &mut g_reord,
            5,
            &encode_tensor_proto("w_reordered", &[32, 2, 16], 2, None),
        );
        let mut m_reord = Vec::new();
        pb_varint_field(&mut m_reord, 1, 10);
        pb_bytes_field(&mut m_reord, 7, &g_reord);
        let len_reord = m_reord.len() as u64;
        let (r_reord, _) = TrackedRangeReader::new(m_reord);
        let p_reord = parse_onnx(r_reord, len_reord).expect("reordered MatMulNBits parses");
        assert_eq!(p_reord.model.parameter_count, Some(64 * 32));
        assert_eq!(p_reord.model.quantization.as_deref(), Some("INT4"));

        // (c) Conflicting (K, N) for the same weight initializer omits parameter_count.
        let mut g_conflict = Vec::new();
        pb_bytes_field(
            &mut g_conflict,
            1,
            &encode_node(
                &["x", "shared_w"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("K", 128), ("N", 64), ("bits", 4)],
            ),
        );
        pb_bytes_field(
            &mut g_conflict,
            1,
            &encode_node(
                &["x2", "shared_w"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("K", 256), ("N", 64), ("bits", 4)],
            ),
        );
        pb_bytes_field(
            &mut g_conflict,
            5,
            &encode_tensor_proto("shared_w", &[64, 4, 16], 2, None),
        );
        let mut m_conflict = Vec::new();
        pb_varint_field(&mut m_conflict, 1, 10);
        pb_bytes_field(&mut m_conflict, 7, &g_conflict);
        let len_conf = m_conflict.len() as u64;
        let (r_conf, _) = TrackedRangeReader::new(m_conflict);
        let p_conf = parse_onnx(r_conf, len_conf).expect("conflicting MatMulNBits parses");
        assert_eq!(p_conf.model.parameter_count, None);

        // (d) Missing K/N on com.microsoft::MatMulNBits omits parameter_count.
        let mut g_missing = Vec::new();
        pb_bytes_field(
            &mut g_missing,
            1,
            &encode_node(
                &["x", "w_missing_kn"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("bits", 4)],
            ),
        );
        pb_bytes_field(
            &mut g_missing,
            5,
            &encode_tensor_proto("w_missing_kn", &[64, 4, 16], 2, None),
        );
        let mut m_missing = Vec::new();
        pb_varint_field(&mut m_missing, 1, 10);
        pb_bytes_field(&mut m_missing, 7, &g_missing);
        let len_miss = m_missing.len() as u64;
        let (r_miss, _) = TrackedRangeReader::new(m_missing);
        let p_miss = parse_onnx(r_miss, len_miss).expect("missing K/N MatMulNBits parses");
        assert_eq!(p_miss.model.parameter_count, None);
    }

    #[test]
    fn matmul_nbits_shared_bookkeeping_retained_and_consumer_role_cap_omits_params() {
        // [W2-R10]:
        // (a) `exclusive_zp` is ONLY used as MatMulNBits zero_points -> excluded (0 params).
        // (b) `shared_scales` is used as MatMulNBits scales AND as an input to `Mul` -> RETAINED (256 params)!
        let mut graph = Vec::new();
        pb_bytes_field(
            &mut graph,
            1,
            &encode_node(
                &["x", "qweight", "shared_scales", "exclusive_zp"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("K", 128), ("N", 64), ("bits", 4)],
            ),
        );
        pb_bytes_field(
            &mut graph,
            1,
            &encode_node(&["act", "shared_scales"], "Mul", None, &[]),
        );
        pb_bytes_field(
            &mut graph,
            5,
            &encode_tensor_proto("qweight", &[64, 4, 16], 2, None),
        );
        pb_bytes_field(
            &mut graph,
            5,
            &encode_tensor_proto("shared_scales", &[256], 10, None),
        );
        pb_bytes_field(
            &mut graph,
            5,
            &encode_tensor_proto("exclusive_zp", &[128], 2, None),
        );

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 7, &graph);

        let file_len = model_bytes.len() as u64;
        let (reader, _) = TrackedRangeReader::new(model_bytes.clone());
        let parsed = parse_onnx(reader, file_len).expect("shared scales MatMulNBits parses");
        // Logical params = 128 * 64 (qweight) + 256 (shared_scales retained!) + 0 (exclusive_zp excluded).
        assert_eq!(parsed.model.parameter_count, Some(128 * 64 + 256));

        // (c) Hitting the consumer-role cap omits parameter_count as ambiguous when MatMulNBits is present.
        let (r_cap, _) = TrackedRangeReader::new(model_bytes);
        let out_cap = parse_onnx_with_limits(
            r_cap,
            file_len,
            OnnxLimits {
                max_regular_consumers: 1,
                ..OnnxLimits::default()
            },
        )
        .expect("consumer-role cap hit still succeeds");
        assert_eq!(out_cap.parse.model.parameter_count, None);

        // (d) Packed weight B ALSO consumed by a regular node (`Cast`) -> ambiguous -> parameter_count omitted.
        let mut g_shared_b = Vec::new();
        pb_bytes_field(
            &mut g_shared_b,
            1,
            &encode_node(
                &["x", "qweight"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("K", 128), ("N", 64), ("bits", 4)],
            ),
        );
        pb_bytes_field(
            &mut g_shared_b,
            1,
            &encode_node(&["qweight"], "Cast", None, &[]),
        );
        pb_bytes_field(
            &mut g_shared_b,
            5,
            &encode_tensor_proto("qweight", &[64, 4, 16], 2, None),
        );
        let mut m_shared_b = Vec::new();
        pb_varint_field(&mut m_shared_b, 1, 10);
        pb_bytes_field(&mut m_shared_b, 7, &g_shared_b);
        let len_sb = m_shared_b.len() as u64;
        let (r_sb, _) = TrackedRangeReader::new(m_shared_b);
        let p_sb = parse_onnx(r_sb, len_sb).expect("shared B weight parses");
        assert_eq!(p_sb.model.parameter_count, None);
    }

    #[test]
    fn external_data_deduplicates_locations_tracks_max_end_and_rejects_unsafe_or_invalid_ranges() {
        let mut clean_graph = Vec::new();
        let mut c1 = encode_tensor_proto("w1", &[32, 32], 1, None);
        pb_bytes_field(&mut c1, 13, &encode_kv("location", "model.onnx_data"));
        pb_bytes_field(&mut c1, 13, &encode_kv("offset", "0"));
        pb_bytes_field(&mut c1, 13, &encode_kv("length", "4096"));
        pb_varint_field(&mut c1, 14, 1);
        pb_bytes_field(&mut clean_graph, 5, &c1);

        let mut c2 = encode_tensor_proto("w2", &[64, 32], 1, None);
        pb_bytes_field(&mut c2, 13, &encode_kv("location", "model.onnx_data"));
        pb_bytes_field(&mut c2, 13, &encode_kv("offset", "4096"));
        pb_bytes_field(&mut c2, 13, &encode_kv("length", "8192"));
        pb_varint_field(&mut c2, 14, 1);
        pb_bytes_field(&mut clean_graph, 5, &c2);

        let mut clean_model = Vec::new();
        pb_varint_field(&mut clean_model, 1, 9);
        pb_bytes_field(&mut clean_model, 7, &clean_graph);
        let clean_len = clean_model.len() as u64;
        let (clean_r, _) = TrackedRangeReader::new(clean_model);
        let clean_out = parse_onnx_with_external_data(clean_r, clean_len)
            .expect("valid external_data parses cleanly");
        assert!(clean_out.external_data_complete);
        assert!(!clean_out.parse.partial);
        assert_eq!(
            clean_out.external_data,
            vec![OnnxExternalDataRef {
                location: "model.onnx_data".to_owned(),
                required_min_bytes: 12_288,
            }]
        );

        let mut bad_graph = Vec::new();
        pb_bytes_field(&mut bad_graph, 5, &c1);

        let mut t_escape = encode_tensor_proto("w_esc", &[4], 1, None);
        pb_bytes_field(
            &mut t_escape,
            13,
            &encode_kv("location", "../escape.onnx_data"),
        );
        pb_varint_field(&mut t_escape, 14, 1);
        pb_bytes_field(&mut bad_graph, 5, &t_escape);

        let mut t_overflow = encode_tensor_proto("w_ovf", &[4], 1, None);
        pb_bytes_field(&mut t_overflow, 13, &encode_kv("location", "ovf.onnx_data"));
        pb_bytes_field(
            &mut t_overflow,
            13,
            &encode_kv("offset", &u64::MAX.to_string()),
        );
        pb_bytes_field(&mut t_overflow, 13, &encode_kv("length", "16"));
        pb_varint_field(&mut t_overflow, 14, 1);
        pb_bytes_field(&mut bad_graph, 5, &t_overflow);

        let mut t_bad_num = encode_tensor_proto("w_nan", &[4], 1, None);
        pb_bytes_field(&mut t_bad_num, 13, &encode_kv("location", "nan.onnx_data"));
        pb_bytes_field(&mut t_bad_num, 13, &encode_kv("offset", "-12"));
        pb_varint_field(&mut t_bad_num, 14, 1);
        pb_bytes_field(&mut bad_graph, 5, &t_bad_num);

        let mut bad_model = Vec::new();
        pb_varint_field(&mut bad_model, 1, 9);
        pb_bytes_field(&mut bad_model, 7, &bad_graph);
        let bad_len = bad_model.len() as u64;
        let (bad_r, _) = TrackedRangeReader::new(bad_model);
        let bad_out = parse_onnx_with_external_data(bad_r, bad_len)
            .expect("ONNX with unsafe/overflow external_data returns partial with warnings");

        assert!(bad_out.parse.partial);
        assert!(!bad_out.external_data_complete);
        assert_eq!(
            bad_out.external_data,
            vec![OnnxExternalDataRef {
                location: "model.onnx_data".to_owned(),
                required_min_bytes: 4096,
            }]
        );
        assert!(
            bad_out
                .parse
                .diagnostics
                .iter()
                .any(|d| d.code == "model_external_data_unsafe_path")
        );
        assert!(
            bad_out
                .parse
                .diagnostics
                .iter()
                .any(|d| d.code == "model_external_data_invalid_range")
        );
    }

    #[test]
    fn external_data_omitted_length_computes_min_storage_bytes_and_rejects_string_or_short_length()
    {
        // [W2-R11a]: Omitted `length` computes `offset + min_storage_bytes` across F32, INT4 (odd count), and COMPLEX128.
        let mut graph = Vec::new();
        let mut t_f32 = encode_tensor_proto("w_f32", &[16, 8], 1, None); // 128 * 4 = 512 B
        pb_bytes_field(&mut t_f32, 13, &encode_kv("location", "a.onnx_data"));
        pb_bytes_field(&mut t_f32, 13, &encode_kv("offset", "100"));
        pb_varint_field(&mut t_f32, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_f32);

        let mut t_i4 = encode_tensor_proto("w_i4", &[5], 22, None); // ceil(5 * 4 / 8) = 3 B
        pb_bytes_field(&mut t_i4, 13, &encode_kv("location", "b.onnx_data"));
        pb_bytes_field(&mut t_i4, 13, &encode_kv("offset", "10"));
        pb_varint_field(&mut t_i4, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_i4);

        let mut t_c128 = encode_tensor_proto("w_c128", &[4], 15, None); // 4 * 16 = 64 B
        pb_bytes_field(&mut t_c128, 13, &encode_kv("location", "c.onnx_data"));
        pb_varint_field(&mut t_c128, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_c128);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 7, &graph);
        let len = model_bytes.len() as u64;
        let (r, _) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(r, len).expect("omitted length computes exact end");
        assert!(out.external_data_complete);
        assert_eq!(
            out.external_data,
            vec![
                OnnxExternalDataRef {
                    location: "a.onnx_data".to_owned(),
                    required_min_bytes: 612,
                },
                OnnxExternalDataRef {
                    location: "b.onnx_data".to_owned(),
                    required_min_bytes: 13,
                },
                OnnxExternalDataRef {
                    location: "c.onnx_data".to_owned(),
                    required_min_bytes: 64,
                },
            ]
        );

        // STRING external tensor with omitted length -> cannot determine storage size -> external_data_complete == false.
        let mut g_str = Vec::new();
        let mut t_str = encode_tensor_proto("w_str", &[4], 8, None); // STRING (8)
        pb_bytes_field(&mut t_str, 13, &encode_kv("location", "str.onnx_data"));
        pb_varint_field(&mut t_str, 14, 1);
        pb_bytes_field(&mut g_str, 5, &t_str);
        let mut m_str = Vec::new();
        pb_varint_field(&mut m_str, 1, 10);
        pb_bytes_field(&mut m_str, 7, &g_str);
        let len_str = m_str.len() as u64;
        let (r_str, _) = TrackedRangeReader::new(m_str);
        let out_str =
            parse_onnx_with_external_data(r_str, len_str).expect("STRING external parses partial");
        assert!(!out_str.external_data_complete);
        assert!(out_str.parse.partial);

        // Explicit length smaller than min_storage_bytes -> external_data_complete == false.
        let mut g_short = Vec::new();
        let mut t_short = encode_tensor_proto("w_short", &[10], 1, None); // needs 40 B
        pb_bytes_field(&mut t_short, 13, &encode_kv("location", "short.onnx_data"));
        pb_bytes_field(&mut t_short, 13, &encode_kv("length", "12"));
        pb_varint_field(&mut t_short, 14, 1);
        pb_bytes_field(&mut g_short, 5, &t_short);
        let mut m_short = Vec::new();
        pb_varint_field(&mut m_short, 1, 10);
        pb_bytes_field(&mut m_short, 7, &g_short);
        let len_short = m_short.len() as u64;
        let (r_short, _) = TrackedRangeReader::new(m_short);
        let out_short = parse_onnx_with_external_data(r_short, len_short)
            .expect("short explicit length parses partial");
        assert!(!out_short.external_data_complete);
        assert!(out_short.parse.partial);
    }

    #[test]
    fn nested_constant_attribute_subgraph_and_function_external_data_discovered_with_zero_payload_reads()
     {
        // [W2-R11b]:
        // 1. Constant node `AttributeProto.t` (field 5) referencing `const_attr.onnx_data`
        let mut const_tensor = encode_tensor_proto("const_val", &[8, 8], 1, None); // 256 B
        pb_bytes_field(
            &mut const_tensor,
            13,
            &encode_kv("location", "const_attr.onnx_data"),
        );
        pb_bytes_field(&mut const_tensor, 13, &encode_kv("offset", "64"));
        pb_varint_field(&mut const_tensor, 14, 1);
        let mut const_attr = Vec::new();
        pb_string_field(&mut const_attr, 1, "value");
        pb_bytes_field(&mut const_attr, 5, &const_tensor);
        let mut const_node = Vec::new();
        pb_string_field(&mut const_node, 4, "Constant");
        pb_bytes_field(&mut const_node, 5, &const_attr);

        // 2. If node `AttributeProto.g` (field 6) subgraph containing BOTH an inline raw_data tensor
        // (must read 0 payload bytes!) AND an external initializer `subgraph.onnx_data`.
        let sub_raw_payload = vec![0x77u8; 2048];
        let mut sub_raw_tensor = Vec::new();
        pb_varint_field(&mut sub_raw_tensor, 1, 512);
        pb_varint_field(&mut sub_raw_tensor, 2, 1);
        pb_string_field(&mut sub_raw_tensor, 8, "sub_inline");
        pb_tag(&mut sub_raw_tensor, 9, 2);
        pb_varint(&mut sub_raw_tensor, sub_raw_payload.len() as u64);
        let raw_in_sub_tensor = sub_raw_tensor.len();
        sub_raw_tensor.extend_from_slice(&sub_raw_payload);

        let mut sub_ext_tensor = encode_tensor_proto("sub_ext", &[10], 1, None); // 40 B
        pb_bytes_field(
            &mut sub_ext_tensor,
            13,
            &encode_kv("location", "subgraph.onnx_data"),
        );
        pb_bytes_field(&mut sub_ext_tensor, 13, &encode_kv("offset", "0"));
        pb_bytes_field(&mut sub_ext_tensor, 13, &encode_kv("length", "40"));
        pb_varint_field(&mut sub_ext_tensor, 14, 1);

        let mut sub_graph = Vec::new();
        pb_tag(&mut sub_graph, 5, 2);
        pb_varint(&mut sub_graph, sub_raw_tensor.len() as u64);
        let sub_raw_in_subgraph = sub_graph.len();
        sub_graph.extend_from_slice(&sub_raw_tensor);
        pb_bytes_field(&mut sub_graph, 5, &sub_ext_tensor);

        let mut if_attr = Vec::new();
        pb_string_field(&mut if_attr, 1, "then_branch");
        pb_tag(&mut if_attr, 6, 2); // AttributeProto.g (GraphProto)
        pb_varint(&mut if_attr, sub_graph.len() as u64);
        let subgraph_in_attr = if_attr.len();
        if_attr.extend_from_slice(&sub_graph);

        let mut if_node = Vec::new();
        pb_string_field(&mut if_node, 1, "cond");
        pb_string_field(&mut if_node, 4, "If");
        pb_tag(&mut if_node, 5, 2);
        pb_varint(&mut if_node, if_attr.len() as u64);
        let attr_in_if_node = if_node.len();
        if_node.extend_from_slice(&if_attr);

        // 3. ModelProto.functions (field 25) FunctionProto containing a Constant node referencing `func.onnx_data`.
        let mut func_tensor = encode_tensor_proto("fn_const", &[4], 10, None); // 8 B
        pb_bytes_field(
            &mut func_tensor,
            13,
            &encode_kv("location", "func.onnx_data"),
        );
        pb_varint_field(&mut func_tensor, 14, 1);
        let mut func_attr = Vec::new();
        pb_string_field(&mut func_attr, 1, "value");
        pb_bytes_field(&mut func_attr, 5, &func_tensor);
        let mut func_node = Vec::new();
        pb_string_field(&mut func_node, 4, "Constant");
        pb_bytes_field(&mut func_node, 5, &func_attr);
        let mut func_proto = Vec::new();
        pb_string_field(&mut func_proto, 1, "custom_fn");
        pb_bytes_field(&mut func_proto, 7, &func_node); // FunctionProto.node == field 7

        let mut root_graph = Vec::new();
        pb_bytes_field(&mut root_graph, 1, &const_node);
        pb_tag(&mut root_graph, 1, 2);
        pb_varint(&mut root_graph, if_node.len() as u64);
        let if_node_in_root = root_graph.len();
        root_graph.extend_from_slice(&if_node);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, root_graph.len() as u64);
        let root_in_model = model_bytes.len();
        model_bytes.extend_from_slice(&root_graph);
        pb_bytes_field(&mut model_bytes, 25, &func_proto);

        let raw_start = (root_in_model
            + if_node_in_root
            + attr_in_if_node
            + subgraph_in_attr
            + sub_raw_in_subgraph
            + raw_in_sub_tensor) as u64;
        let raw_end = raw_start + sub_raw_payload.len() as u64;

        let len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(reader, len)
            .expect("nested external_data discovered cleanly");

        assert_eq!(
            overlap_bytes(&ranges.borrow(), raw_start, raw_end),
            0,
            "zero bytes may be read from subgraph inline raw_data payload"
        );
        assert!(out.external_data_complete);
        assert_eq!(
            out.external_data,
            vec![
                OnnxExternalDataRef {
                    location: "const_attr.onnx_data".to_owned(),
                    required_min_bytes: 320,
                },
                OnnxExternalDataRef {
                    location: "func.onnx_data".to_owned(),
                    required_min_bytes: 8,
                },
                OnnxExternalDataRef {
                    location: "subgraph.onnx_data".to_owned(),
                    required_min_bytes: 40,
                },
            ]
        );
        // Root node_count counts only root graph's 2 nodes (Constant + If), not function/subgraph nodes.
        assert_eq!(
            out.parse.model.onnx.as_ref().expect("onnx").node_count,
            Some(2)
        );
    }

    #[test]
    fn exceeding_subgraph_depth_cap_marks_external_data_incomplete() {
        // Nest 5 levels of If subgraphs (> ONNX_MAX_SUBGRAPH_DEPTH = 4).
        let mut inner_graph = Vec::new();
        pb_string_field(&mut inner_graph, 2, "leaf_subgraph");
        for level in 0..5 {
            let mut attr = Vec::new();
            pb_string_field(&mut attr, 1, "then_branch");
            pb_bytes_field(&mut attr, 6, &inner_graph);
            let mut node = Vec::new();
            pb_string_field(&mut node, 4, "If");
            pb_bytes_field(&mut node, 5, &attr);
            let mut next_graph = Vec::new();
            pb_string_field(&mut next_graph, 2, &format!("level_{level}"));
            pb_bytes_field(&mut next_graph, 1, &node);
            inner_graph = next_graph;
        }

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 7, &inner_graph);

        let len = model_bytes.len() as u64;
        let (reader, _) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(reader, len)
            .expect("exceeding subgraph depth cap degrades cleanly instead of failing");

        assert!(!out.external_data_complete);
        assert!(out.parse.partial);
        assert!(
            out.parse
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
    }

    #[test]
    fn unpacked_numeric_payload_stops_cleanly_without_reading_payload_and_omits_params() {
        let mut t_float = Vec::new();
        pb_varint_field(&mut t_float, 1, 1024);
        pb_varint_field(&mut t_float, 2, 1);
        pb_string_field(&mut t_float, 8, "legacy_floats");
        pb_tag(&mut t_float, 4, 5);
        let payload_in_tensor_start = t_float.len();
        for i in 0..1024u32 {
            if i > 0 {
                pb_tag(&mut t_float, 4, 5);
            }
            t_float.extend_from_slice(&(i as f32).to_le_bytes());
        }
        let payload_in_tensor_end = t_float.len();

        let mut graph = Vec::new();
        pb_tag(&mut graph, 5, 2);
        pb_varint(&mut graph, t_float.len() as u64);
        let tensor_in_graph_start = graph.len();
        graph.extend_from_slice(&t_float);

        let out_vi = encode_value_info("y", 1, &[Ok(1024)]);
        pb_bytes_field(&mut graph, 12, &out_vi);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 8);
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_in_model_start = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let payload_start =
            (graph_in_model_start + tensor_in_graph_start + payload_in_tensor_start) as u64;
        let payload_end =
            (graph_in_model_start + tensor_in_graph_start + payload_in_tensor_end) as u64;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(reader, file_len)
            .expect("unpacked payload yields partial result");

        assert_eq!(
            overlap_bytes(&ranges.borrow(), payload_start, payload_end),
            0,
            "unpacked float_data payload bytes must not be read"
        );
        assert!(out.parse.partial);
        assert!(!out.external_data_complete);
        assert_eq!(out.parse.model.parameter_count, None);
        assert_eq!(out.parse.tensor_count, None);
        assert!(
            out.parse
                .diagnostics
                .iter()
                .any(|d| d.code == "onnx_unpacked_payload_unsupported")
        );
        let onnx = out.parse.model.onnx.as_ref().expect("onnx summary");
        assert_eq!(onnx.node_count, None);
        assert_eq!(onnx.initializer_count, None);
        assert_eq!(onnx.outputs.len(), 1);
        assert_eq!(onnx.outputs[0].name, "y");

        let mut t_int = Vec::new();
        pb_varint_field(&mut t_int, 1, 64);
        pb_varint_field(&mut t_int, 2, 6);
        for v in 0..64u64 {
            pb_varint_field(&mut t_int, 5, v);
        }
        let mut g2 = Vec::new();
        pb_bytes_field(&mut g2, 5, &t_int);
        let mut m2 = Vec::new();
        pb_varint_field(&mut m2, 1, 8);
        pb_bytes_field(&mut m2, 7, &g2);
        let len2 = m2.len() as u64;
        let (r2, _) = TrackedRangeReader::new(m2);
        let p2 = parse_onnx(r2, len2).expect("unpacked int32_data yields partial result");
        assert!(p2.partial);
        assert_eq!(p2.model.parameter_count, None);
        assert_eq!(p2.model.onnx.as_ref().expect("onnx").node_count, None);
        assert_eq!(
            p2.model.onnx.as_ref().expect("onnx").initializer_count,
            None
        );
        assert!(
            p2.diagnostics
                .iter()
                .any(|d| d.code == "onnx_unpacked_payload_unsupported")
        );
    }

    #[test]
    fn early_cap_hit_after_confirmation_marks_partial_and_omits_incomplete_totals() {
        let mut graph = Vec::new();
        for i in 0..20 {
            let t =
                encode_tensor_proto(&format!("layer_{i}.weight"), &[16, 16], 1, Some(&[0u8; 32]));
            pb_bytes_field(&mut graph, 5, &t);
        }
        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 8, &encode_opset("", 17));
        pb_bytes_field(&mut model_bytes, 7, &graph);

        let file_len = model_bytes.len() as u64;
        let (reader, _) = TrackedRangeReader::new(model_bytes.clone());
        let out = parse_onnx_with_limits(
            reader,
            file_len,
            OnnxLimits {
                max_seeks: 3,
                ..OnnxLimits::default()
            },
        )
        .expect("post-confirmation cap hit returns partial result");

        assert!(out.parse.partial);
        assert!(!out.external_data_complete);
        assert_eq!(out.parse.model.parameter_count, None);
        assert_eq!(out.parse.tensor_count, None);
        assert!(out.parse.model.dtypes.is_empty());
        assert!(
            out.parse
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
        let onnx = out.parse.model.onnx.as_ref().expect("onnx");
        assert!(onnx.io_truncated);
        assert_eq!(onnx.node_count, None);
        assert_eq!(onnx.initializer_count, None);

        let (reader_el, _) = TrackedRangeReader::new(model_bytes);
        let out_el = parse_onnx_with_limits(
            reader_el,
            file_len,
            OnnxLimits {
                max_elements: 25,
                ..OnnxLimits::default()
            },
        )
        .expect("element cap hit returns partial result");
        assert!(out_el.parse.partial);
        assert!(!out_el.external_data_complete);
        assert_eq!(out_el.parse.model.parameter_count, None);
        assert_eq!(out_el.parse.tensor_count, None);
        let onnx_el = out_el.parse.model.onnx.as_ref().expect("onnx");
        assert_eq!(onnx_el.node_count, None);
        assert_eq!(onnx_el.initializer_count, None);
        assert!(
            out_el
                .parse
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
    }

    #[test]
    fn cap_hit_before_confirmation_returns_header_cap_exceeded_error() {
        let mut model_bytes = Vec::new();
        pb_string_field(
            &mut model_bytes,
            2,
            "a_very_long_producer_name_exceeding_cap",
        );
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 8, &encode_opset("", 17));

        let file_len = model_bytes.len() as u64;
        let (reader, _) = TrackedRangeReader::new(model_bytes);
        let err = parse_onnx_with_limits(
            reader,
            file_len,
            OnnxLimits {
                max_read_bytes: 8,
                ..OnnxLimits::default()
            },
        )
        .expect_err("cap before confirmation must return HeaderCapExceeded");

        assert_eq!(err.code, "model_header_cap_exceeded");
        assert!(err.partial);
    }

    #[test]
    fn packed_numeric_payloads_and_unknown_groups_and_metadata_props_work_cleanly() {
        let mut tensor = Vec::new();
        pb_varint_field(&mut tensor, 1, 8);
        pb_varint_field(&mut tensor, 2, 1); // F32
        pb_string_field(&mut tensor, 8, "packed_f");
        let packed_floats = vec![0x42u8; 4096];
        pb_tag(&mut tensor, 4, 2);
        pb_varint(&mut tensor, packed_floats.len() as u64);
        let packed_start_in_tensor = tensor.len();
        tensor.extend_from_slice(&packed_floats);

        let mut graph = Vec::new();
        pb_tag(&mut graph, 5, 2);
        pb_varint(&mut graph, tensor.len() as u64);
        let tensor_start_in_graph = graph.len();
        graph.extend_from_slice(&tensor);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_tag(&mut model_bytes, 99, 3);
        pb_varint_field(&mut model_bytes, 1, 12345);
        pb_string_field(&mut model_bytes, 2, "ignored_group_inner");
        pb_tag(&mut model_bytes, 99, 4);
        pb_string_field(
            &mut model_bytes,
            6,
            "prose doc string must never be retained",
        );
        pb_bytes_field(&mut model_bytes, 14, &encode_kv("license", "apache-2.0"));
        pb_bytes_field(&mut model_bytes, 14, &encode_kv("architecture", "Whisper"));
        pb_bytes_field(
            &mut model_bytes,
            14,
            &encode_kv("task", "speech-recognition"),
        );
        pb_bytes_field(
            &mut model_bytes,
            14,
            &encode_kv("huggingface_repo", "openai/whisper-small"),
        );
        pb_bytes_field(
            &mut model_bytes,
            14,
            &encode_kv("base_model", &"x".repeat(300)),
        );
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_start_in_model = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let payload_start =
            (graph_start_in_model + tensor_start_in_graph + packed_start_in_tensor) as u64;
        let payload_end = payload_start + 4096;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let parsed = parse_onnx(reader, file_len).expect("valid ONNX with groups & metadata_props");

        assert_eq!(
            overlap_bytes(&ranges.borrow(), payload_start, payload_end),
            0
        );
        assert_eq!(parsed.model.license.as_deref(), Some("apache-2.0"));
        assert_eq!(parsed.model.architecture.as_deref(), Some("whisper"));
        assert_eq!(parsed.model.task.as_deref(), Some("speech_recognition"));
        assert_eq!(
            parsed.model.huggingface_repo.as_deref(),
            Some("https://huggingface.co/openai/whisper-small")
        );
        assert_eq!(parsed.model.base_model, None);
    }

    #[test]
    fn rejects_empty_invalid_ir_unterminated_group_and_excessive_depth() {
        let (r_empty, _) = TrackedRangeReader::new(Vec::new());
        let err = parse_onnx(r_empty, 0).expect_err("empty file must fail");
        assert_eq!(err.code, "model_header_malformed");

        let mut bad_ir = Vec::new();
        pb_varint_field(&mut bad_ir, 1, 99);
        pb_bytes_field(&mut bad_ir, 8, &encode_opset("", 17));
        let len_ir = bad_ir.len() as u64;
        let (r_ir, _) = TrackedRangeReader::new(bad_ir);
        assert_eq!(
            parse_onnx(r_ir, len_ir).expect_err("ir=99 must fail").code,
            "model_header_malformed"
        );

        let mut no_confirm = Vec::new();
        pb_varint_field(&mut no_confirm, 1, 10);
        let len_nc = no_confirm.len() as u64;
        let (r_nc, _) = TrackedRangeReader::new(no_confirm);
        assert_eq!(
            parse_onnx(r_nc, len_nc)
                .expect_err("missing graph/opset must fail")
                .code,
            "model_header_malformed"
        );

        let mut bad_group = Vec::new();
        pb_varint_field(&mut bad_group, 1, 10);
        pb_tag(&mut bad_group, 50, 3);
        pb_varint_field(&mut bad_group, 1, 7);
        let len_bg = bad_group.len() as u64;
        let (r_bg, _) = TrackedRangeReader::new(bad_group);
        assert_eq!(
            parse_onnx(r_bg, len_bg)
                .expect_err("unterminated group must fail")
                .code,
            "model_header_malformed"
        );

        let mut deep_group = Vec::new();
        pb_varint_field(&mut deep_group, 1, 10);
        for d in 0..=ONNX_MAX_DEPTH {
            pb_tag(&mut deep_group, 40 + d as u32, 3);
        }
        for d in (0..=ONNX_MAX_DEPTH).rev() {
            pb_tag(&mut deep_group, 40 + d as u32, 4);
        }
        let len_dg = deep_group.len() as u64;
        let (r_dg, _) = TrackedRangeReader::new(deep_group);
        assert_eq!(
            parse_onnx(r_dg, len_dg)
                .expect_err("depth > 16 must fail")
                .code,
            "model_header_malformed"
        );
    }

    #[test]
    fn exported_graph_output_retains_matmul_nbits_scale_beyond_64_output_cap_and_role_cap_omits_params()
     {
        // Build a graph with a MatMulNBits node (`qweight`, `exported_scales`, `exclusive_zp`)
        // AND 70 graph outputs where output #69 (beyond the 64-descriptor presentation cap!)
        // exports `exported_scales`.
        let mut graph = Vec::new();
        pb_bytes_field(
            &mut graph,
            1,
            &encode_node(
                &["x", "qweight", "exported_scales", "exclusive_zp"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("K", 128), ("N", 64), ("bits", 4)],
            ),
        );
        pb_bytes_field(
            &mut graph,
            5,
            &encode_tensor_proto("qweight", &[64, 4, 16], 2, None),
        );
        pb_bytes_field(
            &mut graph,
            5,
            &encode_tensor_proto("exported_scales", &[256], 10, None),
        );
        pb_bytes_field(
            &mut graph,
            5,
            &encode_tensor_proto("exclusive_zp", &[128], 2, None),
        );
        for i in 0..69 {
            pb_bytes_field(
                &mut graph,
                12,
                &encode_value_info(&format!("y_{i}"), 1, &[Ok(1)]),
            );
        }
        // Output #70 (index 69, past ONNX_MAX_IO_DESCRIPTORS = 64) exports `exported_scales`!
        pb_bytes_field(
            &mut graph,
            12,
            &encode_value_info("exported_scales", 10, &[Ok(256)]),
        );

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 7, &graph);

        let len = model_bytes.len() as u64;
        let (r, _) = TrackedRangeReader::new(model_bytes.clone());
        let parsed = parse_onnx(r, len).expect("graph with >64 outputs exporting scales parses");
        let onnx = parsed.model.onnx.as_ref().expect("onnx summary");
        assert_eq!(onnx.outputs.len(), ONNX_MAX_IO_DESCRIPTORS);
        assert!(onnx.io_truncated);
        // `exported_scales` (256) MUST be retained; `exclusive_zp` (128) is excluded; `qweight` = 128 * 64.
        assert_eq!(parsed.model.parameter_count, Some(128 * 64 + 256));

        // Hitting consumer-role cap while scanning exported outputs omits parameter_count.
        let (r_cap, _) = TrackedRangeReader::new(model_bytes);
        let out_cap = parse_onnx_with_limits(
            r_cap,
            len,
            OnnxLimits {
                max_regular_consumers: 10,
                ..OnnxLimits::default()
            },
        )
        .expect("role-capped exported outputs still parse");
        assert_eq!(out_cap.parse.model.parameter_count, None);

        // Nested subgraph output exporting a MatMulNBits scale also retains it in parameter_count.
        let mut sub_g = Vec::new();
        pb_bytes_field(
            &mut sub_g,
            12,
            &encode_value_info("sub_exported_scales", 10, &[Ok(64)]),
        );
        let mut if_attr = Vec::new();
        pb_string_field(&mut if_attr, 1, "then_branch");
        pb_bytes_field(&mut if_attr, 6, &sub_g);
        let mut if_node = Vec::new();
        pb_string_field(&mut if_node, 1, "cond");
        pb_string_field(&mut if_node, 4, "If");
        pb_bytes_field(&mut if_node, 5, &if_attr);

        let mut g_sub = Vec::new();
        pb_bytes_field(
            &mut g_sub,
            1,
            &encode_node(
                &["x", "qweight", "sub_exported_scales"],
                "MatMulNBits",
                Some("com.microsoft"),
                &[("K", 64), ("N", 32), ("bits", 4)],
            ),
        );
        pb_bytes_field(&mut g_sub, 1, &if_node);
        pb_bytes_field(
            &mut g_sub,
            5,
            &encode_tensor_proto("qweight", &[32, 2, 16], 2, None),
        );
        pb_bytes_field(
            &mut g_sub,
            5,
            &encode_tensor_proto("sub_exported_scales", &[64], 10, None),
        );
        let mut m_sub = Vec::new();
        pb_varint_field(&mut m_sub, 1, 10);
        pb_bytes_field(&mut m_sub, 7, &g_sub);
        let len_sub = m_sub.len() as u64;
        let (r_sub, _) = TrackedRangeReader::new(m_sub);
        let p_sub = parse_onnx(r_sub, len_sub).expect("subgraph-exported scale parses");
        assert_eq!(p_sub.model.parameter_count, Some(64 * 32 + 64));
    }

    #[test]
    fn external_data_rejects_string_with_explicit_length_missing_kv_and_duplicate_keys() {
        // (a) STRING external tensor WITH explicit `length` -> still forbidden -> external_data_complete == false.
        let mut g_str = Vec::new();
        let mut t_str = encode_tensor_proto("w_str", &[4], 8, None); // STRING (8)
        pb_bytes_field(&mut t_str, 13, &encode_kv("location", "str.onnx_data"));
        pb_bytes_field(&mut t_str, 13, &encode_kv("offset", "0"));
        pb_bytes_field(&mut t_str, 13, &encode_kv("length", "64"));
        pb_varint_field(&mut t_str, 14, 1);
        pb_bytes_field(&mut g_str, 5, &t_str);
        let mut m_str = Vec::new();
        pb_varint_field(&mut m_str, 1, 10);
        pb_bytes_field(&mut m_str, 7, &g_str);
        let len_str = m_str.len() as u64;
        let (r_str, _) = TrackedRangeReader::new(m_str);
        let out_str =
            parse_onnx_with_external_data(r_str, len_str).expect("STRING external parses partial");
        assert!(!out_str.external_data_complete);
        assert!(out_str.external_data.is_empty());
        assert!(out_str.parse.partial);

        // (b1) external_data entry missing `value` (field 2 omitted) -> external_data_complete == false.
        let mut g_miss_val = Vec::new();
        let mut t_mv = encode_tensor_proto("w_mv", &[4], 1, None);
        pb_bytes_field(&mut t_mv, 13, &encode_kv("location", "ok.onnx_data"));
        let mut only_key = Vec::new();
        pb_string_field(&mut only_key, 1, "offset");
        pb_bytes_field(&mut t_mv, 13, &only_key);
        pb_varint_field(&mut t_mv, 14, 1);
        pb_bytes_field(&mut g_miss_val, 5, &t_mv);
        let mut m_mv = Vec::new();
        pb_varint_field(&mut m_mv, 1, 10);
        pb_bytes_field(&mut m_mv, 7, &g_miss_val);
        let len_mv = m_mv.len() as u64;
        let (r_mv, _) = TrackedRangeReader::new(m_mv);
        let out_mv =
            parse_onnx_with_external_data(r_mv, len_mv).expect("missing value parses partial");
        assert!(!out_mv.external_data_complete);
        assert!(out_mv.external_data.is_empty());

        // (b2) external_data entry missing `key` (field 1 omitted) -> external_data_complete == false.
        let mut g_miss_key = Vec::new();
        let mut t_mk = encode_tensor_proto("w_mk", &[4], 1, None);
        pb_bytes_field(&mut t_mk, 13, &encode_kv("location", "ok.onnx_data"));
        let mut only_val = Vec::new();
        pb_string_field(&mut only_val, 2, "16");
        pb_bytes_field(&mut t_mk, 13, &only_val);
        pb_varint_field(&mut t_mk, 14, 1);
        pb_bytes_field(&mut g_miss_key, 5, &t_mk);
        let mut m_mk = Vec::new();
        pb_varint_field(&mut m_mk, 1, 10);
        pb_bytes_field(&mut m_mk, 7, &g_miss_key);
        let len_mk = m_mk.len() as u64;
        let (r_mk, _) = TrackedRangeReader::new(m_mk);
        let out_mk =
            parse_onnx_with_external_data(r_mk, len_mk).expect("missing key parses partial");
        assert!(!out_mk.external_data_complete);
        assert!(out_mk.external_data.is_empty());

        // (b3) external_data entry with empty `key` -> external_data_complete == false.
        let mut g_empty_key = Vec::new();
        let mut t_ek = encode_tensor_proto("w_ek", &[4], 1, None);
        pb_bytes_field(&mut t_ek, 13, &encode_kv("location", "ok.onnx_data"));
        pb_bytes_field(&mut t_ek, 13, &encode_kv("", "16"));
        pb_varint_field(&mut t_ek, 14, 1);
        pb_bytes_field(&mut g_empty_key, 5, &t_ek);
        let mut m_ek = Vec::new();
        pb_varint_field(&mut m_ek, 1, 10);
        pb_bytes_field(&mut m_ek, 7, &g_empty_key);
        let len_ek = m_ek.len() as u64;
        let (r_ek, _) = TrackedRangeReader::new(m_ek);
        let out_ek = parse_onnx_with_external_data(r_ek, len_ek).expect("empty key parses partial");
        assert!(!out_ek.external_data_complete);
        assert!(out_ek.external_data.is_empty());

        // (c) Duplicate `offset` / `length` / `location` keys -> external_data_complete == false.
        for dup_key in ["location", "offset", "length", "checksum"] {
            let mut g_dup = Vec::new();
            let mut t_dup = encode_tensor_proto("w_dup", &[4], 1, None);
            pb_bytes_field(&mut t_dup, 13, &encode_kv("location", "ok.onnx_data"));
            pb_bytes_field(&mut t_dup, 13, &encode_kv("offset", "0"));
            pb_bytes_field(&mut t_dup, 13, &encode_kv("length", "16"));
            pb_bytes_field(&mut t_dup, 13, &encode_kv("checksum", "abc"));
            let dup_val = match dup_key {
                "location" => "other.onnx_data",
                "offset" => "64",
                "length" => "32",
                _ => "def",
            };
            pb_bytes_field(&mut t_dup, 13, &encode_kv(dup_key, dup_val));
            pb_varint_field(&mut t_dup, 14, 1);
            pb_bytes_field(&mut g_dup, 5, &t_dup);

            let mut m_dup = Vec::new();
            pb_varint_field(&mut m_dup, 1, 10);
            pb_bytes_field(&mut m_dup, 7, &g_dup);
            let len_dup = m_dup.len() as u64;
            let (r_dup, _) = TrackedRangeReader::new(m_dup);
            let out_dup = parse_onnx_with_external_data(r_dup, len_dup)
                .expect("duplicate key parses partial");
            assert!(
                !out_dup.external_data_complete,
                "duplicate `{dup_key}` key must mark external_data_complete = false"
            );
            assert!(out_dup.external_data.is_empty());
        }
    }

    #[test]
    fn external_data_supports_2bit_and_6bit_packed_dtypes_and_rejects_short_explicit_lengths() {
        // Verify ONNX TensorProto.DataType IDs 25..=28:
        // - UINT2 (25): 5 elems -> ceil(5 / 4) = 2 bytes (+ offset 10 = 12)
        // - INT2 (26): 8 elems -> ceil(8 / 4) = 2 bytes (explicit length 4 >= 2, offset 2 -> 6)
        // - FLOAT6E2M3 (27): 3 elems -> ceil(3 * 6 / 8) = 3 bytes (omitted length, offset 5 -> 8)
        // - FLOAT6E3M2 (28): 4 elems -> ceil(4 * 6 / 8) = 3 bytes (explicit length 3 >= 3, offset 0 -> 3)
        let mut graph = Vec::new();

        let mut t_u2 = encode_tensor_proto("w_u2", &[5], 25, None);
        pb_bytes_field(&mut t_u2, 13, &encode_kv("location", "u2.onnx_data"));
        pb_bytes_field(&mut t_u2, 13, &encode_kv("offset", "10"));
        pb_varint_field(&mut t_u2, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_u2);

        let mut t_i2 = encode_tensor_proto("w_i2", &[8], 26, None);
        pb_bytes_field(&mut t_i2, 13, &encode_kv("location", "i2.onnx_data"));
        pb_bytes_field(&mut t_i2, 13, &encode_kv("offset", "2"));
        pb_bytes_field(&mut t_i2, 13, &encode_kv("length", "4"));
        pb_varint_field(&mut t_i2, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_i2);

        let mut t_f6a = encode_tensor_proto("w_f6_e2m3", &[3], 27, None);
        pb_bytes_field(&mut t_f6a, 13, &encode_kv("location", "f6a.onnx_data"));
        pb_bytes_field(&mut t_f6a, 13, &encode_kv("offset", "5"));
        pb_varint_field(&mut t_f6a, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_f6a);

        let mut t_f6b = encode_tensor_proto("w_f6_e3m2", &[4], 28, None);
        pb_bytes_field(&mut t_f6b, 13, &encode_kv("location", "f6b.onnx_data"));
        pb_bytes_field(&mut t_f6b, 13, &encode_kv("length", "3"));
        pb_varint_field(&mut t_f6b, 14, 1);
        pb_bytes_field(&mut graph, 5, &t_f6b);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 7, &graph);

        let len = model_bytes.len() as u64;
        let (r, _) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(r, len)
            .expect("2-bit and 6-bit ONNX external tensors certify cleanly");

        assert!(out.external_data_complete);
        assert!(!out.parse.partial);
        assert_eq!(out.parse.model.dtypes.get("UINT2"), Some(&1));
        assert_eq!(out.parse.model.dtypes.get("INT2"), Some(&1));
        assert_eq!(out.parse.model.dtypes.get("FLOAT6E2M3"), Some(&1));
        assert_eq!(out.parse.model.dtypes.get("FLOAT6E3M2"), Some(&1));
        assert!(
            out.parse
                .model
                .capabilities
                .contains(&"quantized".to_owned())
        );
        assert_eq!(
            out.external_data,
            vec![
                OnnxExternalDataRef {
                    location: "f6a.onnx_data".to_owned(),
                    required_min_bytes: 8,
                },
                OnnxExternalDataRef {
                    location: "f6b.onnx_data".to_owned(),
                    required_min_bytes: 3,
                },
                OnnxExternalDataRef {
                    location: "i2.onnx_data".to_owned(),
                    required_min_bytes: 6,
                },
                OnnxExternalDataRef {
                    location: "u2.onnx_data".to_owned(),
                    required_min_bytes: 12,
                },
            ]
        );

        // Explicit length smaller than exact packed minimum must mark external_data_complete = false.
        for (dtype_code, elems, short_len) in
            [(25, 5, "1"), (26, 5, "1"), (27, 3, "2"), (28, 4, "2")]
        {
            let mut g_short = Vec::new();
            let mut t_short = encode_tensor_proto("w_short", &[elems], dtype_code, None);
            pb_bytes_field(&mut t_short, 13, &encode_kv("location", "short.onnx_data"));
            pb_bytes_field(&mut t_short, 13, &encode_kv("length", short_len));
            pb_varint_field(&mut t_short, 14, 1);
            pb_bytes_field(&mut g_short, 5, &t_short);

            let mut m_short = Vec::new();
            pb_varint_field(&mut m_short, 1, 10);
            pb_bytes_field(&mut m_short, 7, &g_short);
            let len_short = m_short.len() as u64;
            let (r_short, _) = TrackedRangeReader::new(m_short);
            let out_short = parse_onnx_with_external_data(r_short, len_short)
                .expect("short explicit length on 2-bit/6-bit parses partial");
            assert!(
                !out_short.external_data_complete,
                "short length for dtype {dtype_code} must mark external_data_complete = false"
            );
            assert!(out_short.external_data.is_empty());
        }
    }

    #[test]
    fn provable_lookahead_reduces_read_calls_with_zero_weight_payload_reads() {
        // Build a 1,000-node ONNX graph + 2 MiB initializer raw_data + inline Constant node with
        // a tiny 16-byte raw_data weight payload to verify BOTH dramatic read()-call reduction
        // (<= 6 reads per node instead of ~30) AND strictly 0 bytes read in BOTH weight payloads.
        let mut graph = Vec::new();
        for i in 0..1_000usize {
            let mut node = Vec::new();
            pb_string_field(&mut node, 1, &format!("act_{i}"));
            pb_string_field(&mut node, 1, &format!("bias_{i}"));
            pb_string_field(&mut node, 2, &format!("act_{}", i + 1));
            pb_string_field(&mut node, 3, &format!("layer_{i}_add"));
            pb_string_field(&mut node, 4, "Add");
            let mut attr = Vec::new();
            pb_string_field(&mut attr, 1, "axis");
            pb_varint_field(&mut attr, 3, 1);
            pb_varint_field(&mut attr, 20, 2);
            pb_bytes_field(&mut node, 5, &attr);
            pb_bytes_field(&mut graph, 1, &node);
        }

        // Inline Constant node with tiny 16-byte raw_data payload.
        let const_payload = vec![0x5Au8; 16];
        let mut const_tensor = Vec::new();
        pb_varint_field(&mut const_tensor, 1, 4);
        pb_varint_field(&mut const_tensor, 2, 1);
        pb_tag(&mut const_tensor, 9, 2);
        pb_varint(&mut const_tensor, const_payload.len() as u64);
        let const_raw_in_tensor = const_tensor.len();
        const_tensor.extend_from_slice(&const_payload);

        let mut const_attr = Vec::new();
        pb_string_field(&mut const_attr, 1, "value");
        pb_tag(&mut const_attr, 5, 2);
        pb_varint(&mut const_attr, const_tensor.len() as u64);
        let const_tensor_in_attr = const_attr.len();
        const_attr.extend_from_slice(&const_tensor);

        let mut const_node = Vec::new();
        pb_string_field(&mut const_node, 2, "const_out");
        pb_string_field(&mut const_node, 4, "Constant");
        pb_tag(&mut const_node, 5, 2);
        pb_varint(&mut const_node, const_attr.len() as u64);
        let const_attr_in_node = const_node.len();
        const_node.extend_from_slice(&const_attr);

        pb_tag(&mut graph, 1, 2);
        pb_varint(&mut graph, const_node.len() as u64);
        let const_node_in_graph = graph.len();
        graph.extend_from_slice(&const_node);

        // 2 MiB initializer raw_data payload.
        let big_payload_len = 2 * 1024 * 1024;
        let big_payload = vec![0xCCu8; big_payload_len];
        let mut big_tensor = Vec::new();
        pb_varint_field(&mut big_tensor, 1, 512);
        pb_varint_field(&mut big_tensor, 1, 1024);
        pb_varint_field(&mut big_tensor, 2, 1);
        pb_string_field(&mut big_tensor, 8, "big_weight");
        pb_tag(&mut big_tensor, 9, 2);
        pb_varint(&mut big_tensor, big_payload.len() as u64);
        let big_raw_in_tensor = big_tensor.len();
        big_tensor.extend_from_slice(&big_payload);

        pb_tag(&mut graph, 5, 2);
        pb_varint(&mut graph, big_tensor.len() as u64);
        let big_tensor_in_graph = graph.len();
        graph.extend_from_slice(&big_tensor);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 8, &encode_opset("", 17));
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_in_model = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let const_raw_start = (graph_in_model
            + const_node_in_graph
            + const_attr_in_node
            + const_tensor_in_attr
            + const_raw_in_tensor) as u64;
        let const_raw_end = const_raw_start + const_payload.len() as u64;

        let big_raw_start = (graph_in_model + big_tensor_in_graph + big_raw_in_tensor) as u64;
        let big_raw_end = big_raw_start + big_payload_len as u64;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let parsed = parse_onnx(reader, file_len).expect("1000-node ONNX graph parses cleanly");

        let recorded = ranges.borrow();
        assert_eq!(
            overlap_bytes(&recorded, big_raw_start, big_raw_end),
            0,
            "zero bytes may be read inside 2 MiB initializer raw_data"
        );
        assert_eq!(
            overlap_bytes(&recorded, const_raw_start, const_raw_end),
            0,
            "zero bytes may be read inside 16-byte inline Constant raw_data"
        );
        // 1,001 nodes + 1 initializer: provable lookahead (tightened to +3 NodeProto / +1 AttributeProto
        // so opaque AttributeProto values are never read) keeps total read() calls far below ~30,000 unbuffered.
        assert!(
            recorded.len() <= 12_000,
            "expected <= 12,000 read() calls across 1,001 nodes (vs ~30,000 unbuffered), got {}",
            recorded.len()
        );
        assert_eq!(
            parsed.model.onnx.as_ref().expect("onnx").node_count,
            Some(1_001)
        );
        assert_eq!(parsed.model.parameter_count, Some(512 * 1024));
    }

    #[test]
    fn zero_physical_bytes_read_inside_opaque_attribute_values_and_nested_if_subgraph() {
        // Every opaque AttributeProto value (f, s, floats packed/unpacked, ints packed/unpacked,
        // strings), inline Constant TensorProto.raw_data, and nested If subgraph payloads must
        // record EXACTLY 0 physical bytes read — even when placed at byte 0 of AttributeProto
        // (worst-case for NodeProto -> AttributeProto lookahead) or immediately after a nested
        // TensorProto (worst-case for TensorProto -> AttributeProto coalescing).
        let mut forbidden: Vec<(&'static str, usize, usize)> = Vec::new();
        let mut graph = Vec::new();

        // Helper closure-style pattern: track exact byte offset inside `graph`.
        // 1) Constant node with f (field 2, wire 5) as the VERY FIRST field of AttributeProto.
        {
            let mut attr = Vec::new();
            pb_tag(&mut attr, 2, 5);
            let f_off_in_attr = attr.len();
            attr.extend_from_slice(&42.5f32.to_le_bytes());
            pb_string_field(&mut attr, 1, "value_float");
            pb_varint_field(&mut attr, 20, 1);

            let mut node = Vec::new();
            pb_string_field(&mut node, 2, "c_f");
            pb_string_field(&mut node, 4, "Constant");
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr.len() as u64);
            let attr_off_in_node = node.len();
            node.extend_from_slice(&attr);

            pb_tag(&mut graph, 1, 2);
            pb_varint(&mut graph, node.len() as u64);
            let node_off = graph.len();
            graph.extend_from_slice(&node);
            let s = node_off + attr_off_in_node + f_off_in_attr;
            forbidden.push(("Constant.AttributeProto.f", s, s + 4));
        }

        // 2) Constant node with s (field 4, wire 2), strings (field 9, wire 2),
        //    floats packed (field 7, wire 2) & unpacked (field 7, wire 5),
        //    ints packed (field 8, wire 2) & unpacked (field 8, wire 0).
        {
            let mut node = Vec::new();
            pb_string_field(&mut node, 2, "c_opaque");
            pb_string_field(&mut node, 4, "Constant");
            let mut local_forbidden: Vec<(&'static str, usize, usize)> = Vec::new();

            // 2a: s (field 4, wire 2)
            let mut attr_s = Vec::new();
            pb_string_field(&mut attr_s, 1, "value_string");
            let s_val = b"SECRET_S";
            pb_tag(&mut attr_s, 4, 2);
            pb_varint(&mut attr_s, s_val.len() as u64);
            let s_off = attr_s.len();
            attr_s.extend_from_slice(s_val);
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr_s.len() as u64);
            let a_off = node.len();
            node.extend_from_slice(&attr_s);
            local_forbidden.push((
                "Constant.AttributeProto.s",
                a_off + s_off,
                a_off + s_off + s_val.len(),
            ));

            // 2b: strings (field 9, wire 2)
            let mut attr_strs = Vec::new();
            let str_val = b"SECRET";
            pb_tag(&mut attr_strs, 9, 2);
            pb_varint(&mut attr_strs, str_val.len() as u64);
            let str_off = attr_strs.len();
            attr_strs.extend_from_slice(str_val);
            pb_string_field(&mut attr_strs, 1, "value_strings");
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr_strs.len() as u64);
            let a_off = node.len();
            node.extend_from_slice(&attr_strs);
            local_forbidden.push((
                "Constant.AttributeProto.strings",
                a_off + str_off,
                a_off + str_off + str_val.len(),
            ));

            // 2c: floats packed (field 7, wire 2)
            let mut attr_fp = Vec::new();
            pb_string_field(&mut attr_fp, 1, "value_floats_packed");
            let mut fp_bytes = Vec::new();
            fp_bytes.extend_from_slice(&1.5f32.to_le_bytes());
            fp_bytes.extend_from_slice(&2.5f32.to_le_bytes());
            pb_tag(&mut attr_fp, 7, 2);
            pb_varint(&mut attr_fp, fp_bytes.len() as u64);
            let fp_off = attr_fp.len();
            attr_fp.extend_from_slice(&fp_bytes);
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr_fp.len() as u64);
            let a_off = node.len();
            node.extend_from_slice(&attr_fp);
            local_forbidden.push((
                "Constant.AttributeProto.floats_packed",
                a_off + fp_off,
                a_off + fp_off + fp_bytes.len(),
            ));

            // 2d: floats unpacked (field 7, wire 5)
            let mut attr_fu = Vec::new();
            pb_tag(&mut attr_fu, 7, 5);
            let fu_off = attr_fu.len();
            attr_fu.extend_from_slice(&3.5f32.to_le_bytes());
            pb_string_field(&mut attr_fu, 1, "value_floats_unpacked");
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr_fu.len() as u64);
            let a_off = node.len();
            node.extend_from_slice(&attr_fu);
            local_forbidden.push((
                "Constant.AttributeProto.floats_unpacked",
                a_off + fu_off,
                a_off + fu_off + 4,
            ));

            // 2e: ints packed (field 8, wire 2)
            let mut attr_ip = Vec::new();
            pb_string_field(&mut attr_ip, 1, "value_ints_packed");
            let mut ip_bytes = Vec::new();
            pb_varint(&mut ip_bytes, 11);
            pb_varint(&mut ip_bytes, 22);
            pb_tag(&mut attr_ip, 8, 2);
            pb_varint(&mut attr_ip, ip_bytes.len() as u64);
            let ip_off = attr_ip.len();
            attr_ip.extend_from_slice(&ip_bytes);
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr_ip.len() as u64);
            let a_off = node.len();
            node.extend_from_slice(&attr_ip);
            local_forbidden.push((
                "Constant.AttributeProto.ints_packed",
                a_off + ip_off,
                a_off + ip_off + ip_bytes.len(),
            ));

            pb_tag(&mut graph, 1, 2);
            pb_varint(&mut graph, node.len() as u64);
            let node_off = graph.len();
            graph.extend_from_slice(&node);
            for (label, s, e) in local_forbidden {
                forbidden.push((label, node_off + s, node_off + e));
            }
        }

        // 3) Constant node with tiny 8-byte raw_data in AttributeProto.t IMMEDIATELY followed by
        //    AttributeProto.f (verifies TensorProto -> AttributeProto coalescing stops at +1).
        {
            let mut tensor = Vec::new();
            pb_varint_field(&mut tensor, 1, 2);
            pb_varint_field(&mut tensor, 2, 1);
            pb_tag(&mut tensor, 9, 2);
            pb_varint(&mut tensor, 8);
            let raw_off_in_tensor = tensor.len();
            tensor.extend_from_slice(&[0xEEu8; 8]);
            pb_string_field(&mut tensor, 8, "tiny_t");

            let mut attr = Vec::new();
            pb_string_field(&mut attr, 1, "value");
            pb_tag(&mut attr, 5, 2);
            pb_varint(&mut attr, tensor.len() as u64);
            let tensor_off_in_attr = attr.len();
            attr.extend_from_slice(&tensor);
            pb_tag(&mut attr, 2, 5);
            let trailing_f_off_in_attr = attr.len();
            attr.extend_from_slice(&9.25f32.to_le_bytes());

            let mut node = Vec::new();
            pb_string_field(&mut node, 2, "c_t");
            pb_string_field(&mut node, 4, "Constant");
            pb_tag(&mut node, 5, 2);
            pb_varint(&mut node, attr.len() as u64);
            let attr_off_in_node = node.len();
            node.extend_from_slice(&attr);

            pb_tag(&mut graph, 1, 2);
            pb_varint(&mut graph, node.len() as u64);
            let node_off = graph.len();
            graph.extend_from_slice(&node);

            let raw_s = node_off + attr_off_in_node + tensor_off_in_attr + raw_off_in_tensor;
            forbidden.push(("Constant.AttributeProto.t.raw_data", raw_s, raw_s + 8));
            let f_s = node_off + attr_off_in_node + trailing_f_off_in_attr;
            forbidden.push(("Constant.AttributeProto.trailing_f_after_t", f_s, f_s + 4));
        }

        // 4) Nested If subgraph (AttributeProto.g field 6) containing a tiny Constant with opaque
        //    f/s/raw_data PLUS an external-data initializer (sub.onnx_data).
        {
            let mut sub_graph = Vec::new();
            let mut sub_forbidden: Vec<(&'static str, usize, usize)> = Vec::new();

            // Subgraph Constant node
            let mut sub_t = Vec::new();
            pb_varint_field(&mut sub_t, 1, 2);
            pb_varint_field(&mut sub_t, 2, 1);
            pb_tag(&mut sub_t, 9, 2);
            pb_varint(&mut sub_t, 8);
            let sub_raw_off = sub_t.len();
            sub_t.extend_from_slice(&[0xDDu8; 8]);

            let mut sub_attr_t = Vec::new();
            pb_string_field(&mut sub_attr_t, 1, "value");
            pb_tag(&mut sub_attr_t, 5, 2);
            pb_varint(&mut sub_attr_t, sub_t.len() as u64);
            let sub_t_off = sub_attr_t.len();
            sub_attr_t.extend_from_slice(&sub_t);

            let mut sub_attr_s = Vec::new();
            let sub_s_val = b"SUB_SEC";
            pb_tag(&mut sub_attr_s, 4, 2);
            pb_varint(&mut sub_attr_s, sub_s_val.len() as u64);
            let sub_s_off = sub_attr_s.len();
            sub_attr_s.extend_from_slice(sub_s_val);

            let mut sub_node = Vec::new();
            pb_string_field(&mut sub_node, 2, "sub_c");
            pb_string_field(&mut sub_node, 4, "Constant");
            pb_tag(&mut sub_node, 5, 2);
            pb_varint(&mut sub_node, sub_attr_t.len() as u64);
            let sub_at_off = sub_node.len();
            sub_node.extend_from_slice(&sub_attr_t);
            pb_tag(&mut sub_node, 5, 2);
            pb_varint(&mut sub_node, sub_attr_s.len() as u64);
            let sub_as_off = sub_node.len();
            sub_node.extend_from_slice(&sub_attr_s);

            pb_tag(&mut sub_graph, 1, 2);
            pb_varint(&mut sub_graph, sub_node.len() as u64);
            let sub_node_off = sub_graph.len();
            sub_graph.extend_from_slice(&sub_node);
            sub_forbidden.push((
                "If.subgraph.Constant.t.raw_data",
                sub_node_off + sub_at_off + sub_t_off + sub_raw_off,
                sub_node_off + sub_at_off + sub_t_off + sub_raw_off + 8,
            ));
            sub_forbidden.push((
                "If.subgraph.Constant.s",
                sub_node_off + sub_as_off + sub_s_off,
                sub_node_off + sub_as_off + sub_s_off + sub_s_val.len(),
            ));

            // Subgraph external-data initializer (must be discovered!)
            let mut ext_init = Vec::new();
            pb_varint_field(&mut ext_init, 1, 4);
            pb_varint_field(&mut ext_init, 2, 1); // F32 -> 16 bytes
            pb_string_field(&mut ext_init, 8, "sub_ext_w");
            pb_bytes_field(&mut ext_init, 13, &encode_kv("location", "sub.onnx_data"));
            pb_bytes_field(&mut ext_init, 13, &encode_kv("offset", "0"));
            pb_bytes_field(&mut ext_init, 13, &encode_kv("length", "16"));
            pb_varint_field(&mut ext_init, 14, 1);
            pb_bytes_field(&mut sub_graph, 5, &ext_init);

            let mut if_attr = Vec::new();
            pb_string_field(&mut if_attr, 1, "then_branch");
            pb_tag(&mut if_attr, 6, 2);
            pb_varint(&mut if_attr, sub_graph.len() as u64);
            let sub_g_off = if_attr.len();
            if_attr.extend_from_slice(&sub_graph);
            // Trailing opaque f immediately after nested GraphProto inside AttributeProto!
            pb_tag(&mut if_attr, 2, 5);
            let if_trailing_f_off = if_attr.len();
            if_attr.extend_from_slice(&7.75f32.to_le_bytes());

            let mut if_node = Vec::new();
            pb_string_field(&mut if_node, 1, "cond");
            pb_string_field(&mut if_node, 2, "if_out");
            pb_string_field(&mut if_node, 4, "If");
            pb_tag(&mut if_node, 5, 2);
            pb_varint(&mut if_node, if_attr.len() as u64);
            let if_attr_off = if_node.len();
            if_node.extend_from_slice(&if_attr);

            pb_tag(&mut graph, 1, 2);
            pb_varint(&mut graph, if_node.len() as u64);
            let if_node_off = graph.len();
            graph.extend_from_slice(&if_node);

            for (label, s, e) in sub_forbidden {
                let base = if_node_off + if_attr_off + sub_g_off;
                forbidden.push((label, base + s, base + e));
            }
            let trailing_f_s = if_node_off + if_attr_off + if_trailing_f_off;
            forbidden.push((
                "If.AttributeProto.trailing_f_after_g",
                trailing_f_s,
                trailing_f_s + 4,
            ));
        }

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 8, &encode_opset("", 17));
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_off = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(reader, file_len)
            .expect("ONNX with opaque AttributeProto values and nested If subgraph parses cleanly");

        assert!(out.external_data_complete);
        assert_eq!(out.external_data.len(), 1);
        assert_eq!(out.external_data[0].location, "sub.onnx_data");
        assert_eq!(out.external_data[0].required_min_bytes, 16);

        let recorded = ranges.borrow();
        for (label, rel_s, rel_e) in forbidden {
            let abs_s = (graph_off + rel_s) as u64;
            let abs_e = (graph_off + rel_e) as u64;
            assert_eq!(
                overlap_bytes(&recorded, abs_s, abs_e),
                0,
                "zero physical bytes may be read inside {label} [{abs_s}..{abs_e})"
            );
        }
    }

    #[test]
    fn attribute_unpacked_wire0_ints_skips_with_zero_reads_and_withholds_external_data_completeness()
     {
        // An AttributeProto with unpacked wire-0 ints followed by a trailing external TensorProto
        // `t` (field 5) in the same AttributeProto must:
        // 1) read 0 physical bytes inside the unpacked ints payload (and skipped tail),
        // 2) set parse.partial == true,
        // 3) set external_data_complete == false (never certify completeness over skipped tail),
        // 4) emit the typed Warning diagnostic "onnx_unpacked_payload_unsupported".
        let mut hidden_ext_tensor = Vec::new();
        pb_varint_field(&mut hidden_ext_tensor, 1, 4);
        pb_varint_field(&mut hidden_ext_tensor, 2, 1); // F32 -> 16 bytes
        pb_string_field(&mut hidden_ext_tensor, 8, "hidden_ext_w");
        pb_bytes_field(
            &mut hidden_ext_tensor,
            13,
            &encode_kv("location", "hidden.onnx_data"),
        );
        pb_bytes_field(&mut hidden_ext_tensor, 13, &encode_kv("offset", "0"));
        pb_bytes_field(&mut hidden_ext_tensor, 13, &encode_kv("length", "16"));
        pb_varint_field(&mut hidden_ext_tensor, 14, 1);

        let mut attr = Vec::new();
        pb_string_field(&mut attr, 1, "perm");
        pb_tag(&mut attr, 8, 0);
        let unpacked_start_in_attr = attr.len();
        pb_varint(&mut attr, 0);
        pb_varint_field(&mut attr, 8, 2);
        pb_varint_field(&mut attr, 8, 1);
        pb_bytes_field(&mut attr, 5, &hidden_ext_tensor);
        pb_varint_field(&mut attr, 20, 7);
        let unpacked_end_in_attr = attr.len();

        let mut node = Vec::new();
        pb_string_field(&mut node, 1, "x");
        pb_string_field(&mut node, 2, "y");
        pb_string_field(&mut node, 4, "Transpose");
        pb_tag(&mut node, 5, 2);
        pb_varint(&mut node, attr.len() as u64);
        let attr_off_in_node = node.len();
        node.extend_from_slice(&attr);

        let mut graph = Vec::new();
        pb_tag(&mut graph, 1, 2);
        pb_varint(&mut graph, node.len() as u64);
        let node_off_in_graph = graph.len();
        graph.extend_from_slice(&node);

        let mut model_bytes = Vec::new();
        pb_varint_field(&mut model_bytes, 1, 10);
        pb_bytes_field(&mut model_bytes, 8, &encode_opset("", 17));
        pb_tag(&mut model_bytes, 7, 2);
        pb_varint(&mut model_bytes, graph.len() as u64);
        let graph_off_in_model = model_bytes.len();
        model_bytes.extend_from_slice(&graph);

        let abs_start =
            (graph_off_in_model + node_off_in_graph + attr_off_in_node + unpacked_start_in_attr)
                as u64;
        let abs_end =
            (graph_off_in_model + node_off_in_graph + attr_off_in_node + unpacked_end_in_attr)
                as u64;

        let file_len = model_bytes.len() as u64;
        let (reader, ranges) = TrackedRangeReader::new(model_bytes);
        let out = parse_onnx_with_external_data(reader, file_len)
            .expect("unpacked wire-0 AttributeProto.ints parses partial cleanly");

        assert!(out.parse.partial, "expected parse.partial == true");
        assert!(
            !out.external_data_complete,
            "expected external_data_complete == false when AttributeProto tail is skipped"
        );
        assert!(
            out.parse
                .diagnostics
                .iter()
                .any(|d| d.code == "onnx_unpacked_payload_unsupported"
                    && d.severity == DiagnosticSeverity::Warning),
            "expected onnx_unpacked_payload_unsupported Warning diagnostic, got {:?}",
            out.parse.diagnostics
        );
        let recorded = ranges.borrow();
        assert_eq!(
            overlap_bytes(&recorded, abs_start, abs_end),
            0,
            "zero physical bytes may be read inside unpacked wire-0 ints and skipped tail [{abs_start}..{abs_end})"
        );
    }
}
