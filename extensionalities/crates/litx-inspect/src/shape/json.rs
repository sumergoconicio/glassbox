//! Module: glassbox-inspect streaming JSON and JSONL/NDJSON shape profiler.
//! File: shape/json.rs.
//! Responsibility: Stream JSON and JSONL inputs into bounded zero-content ShapeProfile ASTs without DOM construction or value retention.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    AstBudget, CanonicalType, CapHit, MAX_RETAINED_KEY_BYTES, NodeAcc, ShapeProfile, ShapeResult,
    finalize, merge_node, project_json_pointers,
};
use crate::shape::io::{
    BoundedReader, STREAM_SCAN_CAP_BYTES, is_scan_cap_error, open_regular_readonly,
};
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use std::fmt::{self, Write as _};
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

/// Internal sentinel error message signaling clean early stop on an [`AstBudget`] cap.
const CAP_ABORT_SENTINEL: &str = "shape ast budget cap reached";

/// Maximum bytes buffered for a single JSONL line to prevent single-line OOM (16 MiB).
const MAX_JSONL_LINE_BYTES: usize = 16 << 20;

/// Crate-internal output returned by JSON and JSONL shape profilers.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct JsonShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) total_scalars: u64,
    pub(crate) record_count: Option<u64>,
    pub(crate) json_pointers: Vec<String>,
    pub(crate) pointers_truncated: bool,
}

/// Profiles a JSON regular file from disk under the default 256 MiB streaming scan cap.
///
/// Accepts a file `path`. Opens the file read-only via [`open_regular_readonly`]
/// without any physical file-size cap and delegates to [`profile_json_reader`].
/// Returns [`JsonShapeOutput`] with `record_count: None` or an error on I/O or
/// uncapped syntax failure.
pub(crate) fn profile_json(path: &Path) -> Result<JsonShapeOutput, Box<dyn std::error::Error>> {
    let (file, _file_len) = open_regular_readonly(path)?;
    profile_json_reader(file, STREAM_SCAN_CAP_BYTES)
}

/// Profiles a JSON stream from any [`Read`] source under an explicit byte `scan_cap`.
///
/// Accepts `reader` and `scan_cap` in bytes. Streams directly through
/// `serde_json::Deserializer::from_reader` into a [`NodeAcc`] accumulator without
/// building a DOM or retaining scalar values. Stops cleanly on scan-cap or AST-cap
/// hits and returns the valid observed prefix with `truncated = true`. Genuine
/// syntax errors on uncapped input return `Err`.
pub(crate) fn profile_json_reader<R: Read>(
    reader: R,
    scan_cap: u64,
) -> Result<JsonShapeOutput, Box<dyn std::error::Error>> {
    let mut buf_reader = BufReader::new(BoundedReader::new(reader, scan_cap));
    let mut budget = AstBudget::new();
    let mut root_slot: Option<NodeAcc> = None;
    let mut aborted = false;

    let mut de = serde_json::Deserializer::from_reader(&mut buf_reader);
    let parse_res = ShapeSeed {
        slot: &mut root_slot,
        budget: &mut budget,
        depth: 0,
        aborted: &mut aborted,
    }
    .deserialize(&mut de);
    let final_res = match parse_res {
        Ok(()) => de.end(),
        Err(err) => Err(err),
    };

    let scan_hit = buf_reader.get_ref().cap_hit();
    if scan_hit {
        budget.record_cap(CapHit::ScanBytes);
    }

    if let Err(err) = final_res
        && !scan_hit
        && !aborted
    {
        return Err(Box::new(err));
    }

    let root_node = root_slot.unwrap_or_else(NodeAcc::null);
    Ok(finalize_tree_output(root_node, &budget))
}

/// Profiles a JSONL / NDJSON regular file from disk under the default 256 MiB scan cap.
///
/// Accepts a file `path`. Opens the file read-only via [`open_regular_readonly`]
/// without any physical file-size cap and delegates to [`profile_jsonl_reader`].
/// Returns [`JsonShapeOutput`] with `record_count: Some(n)` or an error on I/O
/// or malformed JSON lines.
pub(crate) fn profile_jsonl(path: &Path) -> Result<JsonShapeOutput, Box<dyn std::error::Error>> {
    let (file, _file_len) = open_regular_readonly(path)?;
    profile_jsonl_reader(file, STREAM_SCAN_CAP_BYTES)
}

/// Profiles a JSONL / NDJSON stream from any [`Read`] source under an explicit byte `scan_cap`.
///
/// Accepts `reader` and `scan_cap` in bytes. Reads lines through a bounded
/// [`BufReader<BoundedReader<R>>`], skips blank whitespace-only lines, parses each
/// non-blank line via `serde_json::Deserializer::from_slice`, and folds into a
/// running root [`NodeAcc`]. Tracks exact `record_count` and structural `uniform`
/// status. Empty or whitespace-only streams return a valid 0-record `RecordStream`.
/// Malformed lines on uncapped input return `Err`.
pub(crate) fn profile_jsonl_reader<R: Read>(
    reader: R,
    scan_cap: u64,
) -> Result<JsonShapeOutput, Box<dyn std::error::Error>> {
    let max_line_bytes = usize::try_from(scan_cap)
        .unwrap_or(MAX_JSONL_LINE_BYTES)
        .min(MAX_JSONL_LINE_BYTES);
    let mut buf_reader = BufReader::new(BoundedReader::new(reader, scan_cap));
    let mut line_buf = Vec::new();

    let mut budget = AstBudget::new();
    let mut root: Option<NodeAcc> = None;
    let mut first_sig: Option<u64> = None;
    let mut record_count: u64 = 0;
    let mut uniform = true;

    loop {
        match read_bounded_line(&mut buf_reader, &mut line_buf, max_line_bytes)? {
            LineReadOutcome::Eof => break,
            LineReadOutcome::ScanCapHit => {
                budget.record_cap(CapHit::ScanBytes);
                if record_count == 0 && !is_json_whitespace_only(&line_buf) {
                    let mut line_budget = child_budget(&budget);
                    let mut line_slot: Option<NodeAcc> = None;
                    let mut line_aborted = false;
                    let _ = parse_json_slice(
                        &line_buf,
                        &mut line_slot,
                        &mut line_budget,
                        &mut line_aborted,
                    );
                    absorb_sub_budget(&mut budget, &line_budget);
                    if let Some(node) = line_slot {
                        root = Some(node.into_budgeted_root(&mut budget));
                        record_count = 1;
                    }
                }
                break;
            }
            LineReadOutcome::Line => {
                if is_json_whitespace_only(&line_buf) {
                    continue;
                }
                let mut line_budget = child_budget(&budget);
                let mut line_slot: Option<NodeAcc> = None;
                let mut line_aborted = false;
                let parse_res = parse_json_slice(
                    &line_buf,
                    &mut line_slot,
                    &mut line_budget,
                    &mut line_aborted,
                );
                absorb_sub_budget(&mut budget, &line_budget);
                if let Err(err) = parse_res
                    && !line_aborted
                {
                    return Err(Box::new(err));
                }

                let line_node = line_slot.unwrap_or_else(NodeAcc::null);
                let line_sig = line_node.structural_signature();
                record_count = record_count.saturating_add(1);

                match &mut root {
                    None => {
                        let budgeted = line_node.into_budgeted_root(&mut budget);
                        first_sig = Some(budgeted.structural_signature());
                        root = Some(budgeted);
                    }
                    Some(existing) => {
                        merge_node(existing, line_node, &mut budget);
                        if uniform
                            && let Some(expected_sig) = first_sig
                            && (line_sig != expected_sig
                                || existing.structural_signature() != expected_sig)
                        {
                            uniform = false;
                        }
                    }
                }

                if line_aborted || budget.truncated() {
                    break;
                }
            }
        }
    }

    let root_node = root.unwrap_or_else(NodeAcc::null);
    Ok(finalize_record_stream_output(
        root_node,
        record_count,
        uniform,
        &budget,
    ))
}

/// Parses one JSON byte slice into `slot` via streaming [`ShapeSeed`] without DOM allocation.
///
/// Accepts `bytes`, mutable destination `slot`, `budget`, and `aborted` flag.
/// Enforces no trailing non-whitespace bytes via `Deserializer::end`. Returns
/// `Ok(())` or the underlying `serde_json::Error`.
fn parse_json_slice(
    bytes: &[u8],
    slot: &mut Option<NodeAcc>,
    budget: &mut AstBudget,
    aborted: &mut bool,
) -> Result<(), serde_json::Error> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    ShapeSeed {
        slot,
        budget,
        depth: 0,
        aborted,
    }
    .deserialize(&mut de)?;
    de.end()
}

/// Finalizes a [`NodeAcc`] tree and [`AstBudget`] into a [`JsonShapeOutput`] with `ShapeProfile::Tree`.
///
/// Accepts the finalized root accumulator and budget. Projects wildcarded RFC 6901
/// `json_pointers` under [`MAX_RETAINED_KEY_BYTES`]. Performs no I/O and cannot fail.
fn finalize_tree_output(root_node: NodeAcc, budget: &AstBudget) -> JsonShapeOutput {
    let finalized_root = finalize(root_node);
    let (json_pointers, pointers_truncated) =
        project_json_pointers(&finalized_root, MAX_RETAINED_KEY_BYTES);
    let profile = ShapeProfile::Tree {
        root: finalized_root,
        truncated: budget.truncated(),
    };
    let shape = ShapeResult::from_budget(profile, budget);
    JsonShapeOutput {
        shape,
        total_scalars: budget.total_scalars(),
        record_count: None,
        json_pointers,
        pointers_truncated,
    }
}

/// Finalizes a [`NodeAcc`] record stream and [`AstBudget`] into a [`JsonShapeOutput`].
///
/// Accepts the folded root accumulator, `record_count`, `uniform` flag, and budget.
/// Projects wildcarded RFC 6901 `json_pointers` under [`MAX_RETAINED_KEY_BYTES`].
/// Performs no I/O and cannot fail.
fn finalize_record_stream_output(
    root_node: NodeAcc,
    record_count: u64,
    uniform: bool,
    budget: &AstBudget,
) -> JsonShapeOutput {
    let finalized_root = finalize(root_node);
    let (json_pointers, pointers_truncated) =
        project_json_pointers(&finalized_root, MAX_RETAINED_KEY_BYTES);
    let profile = ShapeProfile::RecordStream {
        record_count,
        uniform,
        root: finalized_root,
        truncated: budget.truncated(),
    };
    let shape = ShapeResult::from_budget(profile, budget);
    JsonShapeOutput {
        shape,
        total_scalars: budget.total_scalars(),
        record_count: Some(record_count),
        json_pointers,
        pointers_truncated,
    }
}

/// Outcome of reading a single bounded line from a JSONL stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineReadOutcome {
    /// A complete line (without trailing `\n` or `\r\n`) was placed in `buf`.
    Line,
    /// Clean end-of-stream reached with no remaining bytes.
    Eof,
    /// Streaming byte scan cap or per-line buffer cap was reached; `buf` holds the read prefix.
    ScanCapHit,
}

/// Single-chunk step result returned by [`read_bounded_line_chunk`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineChunkStep {
    /// More bytes are required before the line terminates.
    Continue,
    /// Line reading terminated with the attached [`LineReadOutcome`].
    Done(LineReadOutcome),
}

/// Consumes one buffered chunk toward a single bounded JSONL line.
///
/// Accepts `reader`, destination `buf`, and `max_line_bytes`. Isolates the
/// mutable borrow of `reader.fill_buf()` so the caller can inspect `cap_hit()`
/// cleanly after any I/O error.
fn read_bounded_line_chunk<R: Read>(
    reader: &mut BufReader<BoundedReader<R>>,
    buf: &mut Vec<u8>,
    max_line_bytes: usize,
) -> io::Result<LineChunkStep> {
    let available = reader.fill_buf()?;
    if available.is_empty() {
        if buf.is_empty() {
            return Ok(LineChunkStep::Done(LineReadOutcome::Eof));
        }
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
        return Ok(LineChunkStep::Done(LineReadOutcome::Line));
    }

    if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
        let chunk = &available[..nl_pos];
        if buf.len().saturating_add(chunk.len()) > max_line_bytes {
            let take = max_line_bytes.saturating_sub(buf.len());
            buf.extend_from_slice(&chunk[..take]);
            reader.consume(take);
            return Ok(LineChunkStep::Done(LineReadOutcome::ScanCapHit));
        }
        buf.extend_from_slice(chunk);
        reader.consume(nl_pos + 1);
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
        return Ok(LineChunkStep::Done(LineReadOutcome::Line));
    }

    if buf.len().saturating_add(available.len()) > max_line_bytes {
        let take = max_line_bytes.saturating_sub(buf.len());
        buf.extend_from_slice(&available[..take]);
        reader.consume(take);
        return Ok(LineChunkStep::Done(LineReadOutcome::ScanCapHit));
    }
    let chunk_len = available.len();
    buf.extend_from_slice(available);
    reader.consume(chunk_len);
    Ok(LineChunkStep::Continue)
}

/// Reads at most `max_line_bytes` for one line from a bounded buffered reader.
///
/// Accepts a mutable `BufReader<BoundedReader<R>>`, reusable `buf`, and per-line
/// ceiling `max_line_bytes`. Distinguishes clean EOF, complete line delivery,
/// scan-cap hits, and underlying I/O errors without unbounded buffer growth.
fn read_bounded_line<R: Read>(
    reader: &mut BufReader<BoundedReader<R>>,
    buf: &mut Vec<u8>,
    max_line_bytes: usize,
) -> io::Result<LineReadOutcome> {
    buf.clear();
    loop {
        match read_bounded_line_chunk(reader, buf, max_line_bytes) {
            Ok(LineChunkStep::Continue) => {}
            Ok(LineChunkStep::Done(outcome)) => return Ok(outcome),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) if is_scan_cap_error(&err) || reader.get_ref().cap_hit() => {
                return Ok(LineReadOutcome::ScanCapHit);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Returns `true` when `bytes` contains only RFC 8259 JSON whitespace characters.
///
/// Accepts a byte slice. Returns `true` for empty slices or slices composed solely
/// of space, tab, carriage return, or line feed. Performs no I/O and cannot fail.
fn is_json_whitespace_only(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

/// Creates a fresh child [`AstBudget`] inheriting all policy limits from `parent`.
///
/// Accepts a reference to `parent`. Returns a zero-usage [`AstBudget`] with the
/// same depth, node, key-byte, object-key, and map-collapse thresholds. Cannot fail.
fn child_budget(parent: &AstBudget) -> AstBudget {
    let mut child = AstBudget::new().with_max_depth(parent.max_depth);
    child.max_unique_nodes = parent.max_unique_nodes;
    child.max_retained_key_bytes = parent.max_retained_key_bytes;
    child.max_object_keys = parent.max_object_keys;
    child.map_collapse_key_threshold = parent.map_collapse_key_threshold;
    child
}

/// Transfers scalar counts and cap hits from a finished `child` budget into `parent`.
///
/// Accepts mutable `parent` and immutable `child` budgets. Preserves exact scalar
/// totals and deduplicated cap-hit diagnostics without double-charging nodes or keys.
fn absorb_sub_budget(parent: &mut AstBudget, child: &AstBudget) {
    parent.add_scalars(child.total_scalars());
    for &cap in child.caps_hit() {
        parent.record_cap(cap);
    }
}

/// Computes the exact base-10 byte length of an unsigned 64-bit integer without allocation.
///
/// Accepts `value`. Returns at least `1`. Performs no allocation or I/O and cannot fail.
fn decimal_len_u64(mut value: u64) -> u64 {
    let mut len = 1u64;
    while value >= 10 {
        value /= 10;
        len += 1;
    }
    len
}

/// Computes the exact base-10 byte length of a signed 64-bit integer without allocation.
///
/// Accepts `value` (including `i64::MIN` safely via `unsigned_abs`). Returns the
/// formatted byte count including any leading minus sign. Cannot fail.
fn decimal_len_i64(value: i64) -> u64 {
    if value < 0 {
        1 + decimal_len_u64(value.unsigned_abs())
    } else {
        decimal_len_u64(value as u64)
    }
}

/// Computes the exact base-10 byte length of an unsigned 128-bit integer without allocation.
///
/// Accepts `value`. Returns at least `1`. Performs no allocation or I/O and cannot fail.
fn decimal_len_u128(mut value: u128) -> u64 {
    let mut len = 1u64;
    while value >= 10 {
        value /= 10;
        len += 1;
    }
    len
}

/// Computes the exact base-10 byte length of a signed 128-bit integer without allocation.
///
/// Accepts `value` (including `i128::MIN` safely via `unsigned_abs`). Returns the
/// formatted byte count including any leading minus sign. Cannot fail.
fn decimal_len_i128(value: i128) -> u64 {
    if value < 0 {
        1 + decimal_len_u128(value.unsigned_abs())
    } else {
        decimal_len_u128(value as u128)
    }
}

/// Zero-allocation [`fmt::Write`] sink that counts formatted UTF-8 bytes and discards text.
struct ByteLenSink(u64);

impl fmt::Write for ByteLenSink {
    /// Accumulates `s.len()` into the byte counter and discards `s`.
    ///
    /// Accepts `&mut self` and formatted slice `s`. Returns `Ok(())`. Cannot fail.
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0 = self.0.saturating_add(s.len() as u64);
        Ok(())
    }
}

/// Computes the formatted byte length of a floating-point number without heap allocation.
///
/// Accepts `value`. Formats into a discarding [`ByteLenSink`] and returns the byte
/// count without retaining the numeric representation. Cannot fail.
fn formatted_float_len(value: f64) -> u64 {
    let mut sink = ByteLenSink(0);
    let _ = write!(&mut sink, "{value}");
    sink.0
}

/// Bounded JSON object-key seed rejecting single keys exceeding `max_key_bytes`.
struct BoundedKeySeed<'a> {
    max_key_bytes: usize,
    budget: &'a mut AstBudget,
    aborted: &'a mut bool,
}

impl<'de> DeserializeSeed<'de> for BoundedKeySeed<'_> {
    type Value = String;

    /// Deserializes one JSON object key string bounded by `max_key_bytes`.
    ///
    /// Accepts `self` and a Serde `deserializer`. Delegates to [`Visitor`] to avoid
    /// allocating keys that exceed `max_key_bytes`.
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<String, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for BoundedKeySeed<'_> {
    type Value = String;

    /// Describes the expected JSON object key token for Serde diagnostics.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object key string")
    }

    /// Validates borrowed key length against `max_key_bytes` before cloning into `String`.
    ///
    /// Accepts borrowed key `v`. Records [`CapHit::RetainedKeyBytes`] and sets
    /// `*self.aborted = true` if `v.len() > self.max_key_bytes`.
    fn visit_str<E: de::Error>(self, v: &str) -> Result<String, E> {
        if v.len() > self.max_key_bytes {
            self.budget.record_cap(CapHit::RetainedKeyBytes);
            *self.aborted = true;
            return Err(E::custom(CAP_ABORT_SENTINEL));
        }
        Ok(v.to_owned())
    }

    /// Validates owned key length against `max_key_bytes` before returning `v`.
    ///
    /// Accepts owned key `v`. Records [`CapHit::RetainedKeyBytes`] and sets
    /// `*self.aborted = true` if `v.len() > self.max_key_bytes`.
    fn visit_string<E: de::Error>(self, v: String) -> Result<String, E> {
        if v.len() > self.max_key_bytes {
            self.budget.record_cap(CapHit::RetainedKeyBytes);
            *self.aborted = true;
            return Err(E::custom(CAP_ABORT_SENTINEL));
        }
        Ok(v)
    }
}

/// Streaming Serde `DeserializeSeed` building a bounded [`NodeAcc`] in place without DOM retention.
struct ShapeSeed<'a> {
    slot: &'a mut Option<NodeAcc>,
    budget: &'a mut AstBudget,
    depth: usize,
    aborted: &'a mut bool,
}

impl ShapeSeed<'_> {
    /// Records one scalar leaf into `self.slot` and increments `budget` scalar and node counters.
    ///
    /// Accepts `value_type` and `byte_len` (discarded for `Null`). Records a node
    /// charge and returns a cap-abort error if `max_unique_nodes` is exceeded.
    fn record_scalar<E: de::Error>(
        self,
        value_type: CanonicalType,
        byte_len: u64,
    ) -> Result<(), E> {
        if !self.budget.charge_node() {
            *self.aborted = true;
            return Err(E::custom(CAP_ABORT_SENTINEL));
        }
        self.budget.record_scalar();
        *self.slot = Some(NodeAcc::scalar(value_type, byte_len));
        Ok(())
    }

    /// Inserts one completed or partial `child_node` into a `Map` slot.
    ///
    /// Accepts `child_node` (uncharged). Increments `Map.key_count` and folds
    /// `child_node` into `Map.value_shape` via [`merge_node`]. Cannot fail.
    fn merge_map_entry(&mut self, child_node: NodeAcc) {
        if let Some(NodeAcc::Map {
            key_count,
            value_shape,
            ..
        }) = self.slot.as_mut()
        {
            *key_count = key_count.saturating_add(1);
            merge_node(value_shape, child_node, self.budget);
        }
    }

    /// Inserts one completed or partial `child_node` under `key` into an `Object` or `Map` slot.
    ///
    /// Accepts `key` and uncharged `child_node`. Delegates to [`NodeAcc::insert_field`]
    /// so map collapse, `MAX_OBJECT_KEYS`, and key-byte caps stay unified with `ast.rs`.
    fn insert_object_entry(&mut self, key: String, child_node: NodeAcc) {
        if let Some(container) = self.slot.as_mut() {
            container.insert_field(key, child_node, 1, self.budget);
        }
    }

    /// Appends one completed or partial `elem_node` into an `Array` slot.
    ///
    /// Accepts uncharged `elem_node`. Updates `element_count`, `min_length`,
    /// `max_length`, and folds into `element_shape` via `into_budgeted_root` or
    /// [`merge_node`]. Cannot fail.
    fn push_array_element(&mut self, elem_node: NodeAcc) {
        if let Some(NodeAcc::Array {
            element_count,
            min_length,
            max_length,
            element_shape,
            ..
        }) = self.slot.as_mut()
        {
            *element_count = element_count.saturating_add(1);
            *min_length = *element_count;
            *max_length = *element_count;
            match element_shape {
                None => {
                    let budgeted = elem_node.into_budgeted_root(self.budget);
                    *element_shape = Some(Box::new(budgeted));
                }
                Some(existing) => {
                    merge_node(existing, elem_node, self.budget);
                }
            }
        }
    }
}

impl<'de> DeserializeSeed<'de> for ShapeSeed<'_> {
    type Value = ();

    /// Enforces `max_depth` before delegating one JSON value to `deserialize_any`.
    ///
    /// Accepts `self` and a Serde `deserializer`. Aborts cleanly when nesting
    /// exceeds `budget.max_depth`.
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        if !self.budget.check_depth(self.depth) {
            *self.aborted = true;
            return Err(de::Error::custom(CAP_ABORT_SENTINEL));
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ShapeSeed<'_> {
    type Value = ();

    /// Describes the expected JSON token for Serde diagnostics.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any valid JSON value")
    }

    /// Profiles a JSON boolean (`"true"` = 4 bytes, `"false"` = 5 bytes) without retaining its value.
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<(), E> {
        let byte_len = if v { 4 } else { 5 };
        self.record_scalar(CanonicalType::Boolean, byte_len)
    }

    /// Profiles a signed 64-bit JSON integer without retaining its value.
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<(), E> {
        self.record_scalar(CanonicalType::Integer, decimal_len_i64(v))
    }

    /// Profiles an unsigned 64-bit JSON integer without retaining its value.
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<(), E> {
        self.record_scalar(CanonicalType::Integer, decimal_len_u64(v))
    }

    /// Profiles a signed 128-bit integer without retaining its value.
    fn visit_i128<E: de::Error>(self, v: i128) -> Result<(), E> {
        self.record_scalar(CanonicalType::Integer, decimal_len_i128(v))
    }

    /// Profiles an unsigned 128-bit integer without retaining its value.
    fn visit_u128<E: de::Error>(self, v: u128) -> Result<(), E> {
        self.record_scalar(CanonicalType::Integer, decimal_len_u128(v))
    }

    /// Profiles a JSON floating-point number without retaining its value.
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<(), E> {
        self.record_scalar(CanonicalType::Float, formatted_float_len(v))
    }

    /// Profiles a borrowed JSON string by its UTF-8 byte length only.
    fn visit_str<E: de::Error>(self, v: &str) -> Result<(), E> {
        self.record_scalar(CanonicalType::String, v.len() as u64)
    }

    /// Profiles an owned JSON string by its UTF-8 byte length and immediately drops it.
    fn visit_string<E: de::Error>(self, v: String) -> Result<(), E> {
        let len = v.len() as u64;
        drop(v);
        self.record_scalar(CanonicalType::String, len)
    }

    /// Profiles a JSON `null` scalar.
    fn visit_unit<E: de::Error>(self) -> Result<(), E> {
        self.record_scalar(CanonicalType::Null, 0)
    }

    /// Profiles a `None` scalar as JSON `null`.
    fn visit_none<E: de::Error>(self) -> Result<(), E> {
        self.record_scalar(CanonicalType::Null, 0)
    }

    /// Streams a JSON array directly into a [`NodeAcc::Array`] slot, preserving prefixes on cap hits.
    fn visit_seq<A: SeqAccess<'de>>(mut self, mut seq: A) -> Result<(), A::Error> {
        if !self.budget.charge_node() {
            *self.aborted = true;
            return Err(de::Error::custom(CAP_ABORT_SENTINEL));
        }
        *self.slot = Some(NodeAcc::empty_array());

        loop {
            let mut sub_budget = child_budget(self.budget);
            let mut elem_slot: Option<NodeAcc> = None;
            let elem_res = seq.next_element_seed(ShapeSeed {
                slot: &mut elem_slot,
                budget: &mut sub_budget,
                depth: self.depth + 1,
                aborted: self.aborted,
            });
            absorb_sub_budget(self.budget, &sub_budget);

            if let Some(elem_node) = elem_slot {
                self.push_array_element(elem_node);
            }

            match elem_res {
                Ok(Some(())) => {
                    if *self.aborted || self.budget.metadata_cap_hit() {
                        *self.aborted = true;
                        return Err(de::Error::custom(CAP_ABORT_SENTINEL));
                    }
                }
                Ok(None) => break,
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    /// Streams a JSON object into a [`NodeAcc::Object`] (or collapsed [`NodeAcc::Map`]) slot.
    ///
    /// Once an object collapses one-way into a `Map`, subsequent keys are skipped via
    /// `de::IgnoredAny` without allocating key strings. Preserves any partial child
    /// prefix when unwinding from a scan-cap or AST-cap abort.
    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<(), A::Error> {
        if !self.budget.charge_node() {
            *self.aborted = true;
            return Err(de::Error::custom(CAP_ABORT_SENTINEL));
        }
        *self.slot = Some(NodeAcc::empty_object());

        loop {
            if matches!(self.slot, Some(NodeAcc::Map { .. })) {
                match map.next_key::<de::IgnoredAny>()? {
                    None => break,
                    Some(_) => {
                        let mut sub_budget = child_budget(self.budget);
                        let mut child_slot: Option<NodeAcc> = None;
                        let val_res = map.next_value_seed(ShapeSeed {
                            slot: &mut child_slot,
                            budget: &mut sub_budget,
                            depth: self.depth + 1,
                            aborted: self.aborted,
                        });
                        absorb_sub_budget(self.budget, &sub_budget);

                        if let Some(child_node) = child_slot {
                            self.merge_map_entry(child_node);
                        }
                        val_res?;

                        if *self.aborted || self.budget.metadata_cap_hit() {
                            *self.aborted = true;
                            return Err(de::Error::custom(CAP_ABORT_SENTINEL));
                        }
                    }
                }
            } else {
                let max_key_bytes = self.budget.max_retained_key_bytes;
                let key_opt = map.next_key_seed(BoundedKeySeed {
                    max_key_bytes,
                    budget: self.budget,
                    aborted: self.aborted,
                })?;
                let Some(key) = key_opt else {
                    break;
                };

                let mut sub_budget = child_budget(self.budget);
                let mut child_slot: Option<NodeAcc> = None;
                let val_res = map.next_value_seed(ShapeSeed {
                    slot: &mut child_slot,
                    budget: &mut sub_budget,
                    depth: self.depth + 1,
                    aborted: self.aborted,
                });
                absorb_sub_budget(self.budget, &sub_budget);

                if let Some(child_node) = child_slot {
                    self.insert_object_entry(key, child_node);
                }
                val_res?;

                if *self.aborted || self.budget.metadata_cap_hit() {
                    *self.aborted = true;
                    return Err(de::Error::custom(CAP_ABORT_SENTINEL));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::ast::{MAX_OBJECT_KEYS, MagnitudeBand, ShapeNode};
    use std::io::Cursor;

    /// Verifies nested objects, polymorphic arrays, sparse late fields, integer+float widening, and deterministic field_order.
    #[test]
    fn json_nested_polymorphic_sparse_widening_and_field_order() {
        let input = br#"{
            "zeta": 1,
            "alpha": [
                {"id": 10, "score": 1, "note": null},
                {"id": 20, "score": 2.5, "note": "present", "late_flag": true}
            ],
            "mixed_arr": [1, "two", false]
        }"#;

        let out = profile_json_reader(Cursor::new(input), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert!(out.shape.diagnostics.is_empty());
        assert_eq!(out.record_count, None);
        assert_eq!(out.total_scalars, 11);
        assert!(!out.pointers_truncated);
        assert_eq!(
            out.json_pointers,
            vec![
                "/alpha/*/id",
                "/alpha/*/late_flag",
                "/alpha/*/note",
                "/alpha/*/score",
                "/mixed_arr/*",
                "/zeta",
            ]
        );

        let ShapeProfile::Tree { root, truncated } = &out.shape.profile else {
            panic!("expected Tree profile, got {:?}", out.shape.profile);
        };
        assert!(!truncated);

        let ShapeNode::Object {
            field_order,
            fields,
            total_instances,
            ..
        } = root
        else {
            panic!("expected root Object, got {root:?}");
        };
        assert_eq!(*total_instances, 1);
        assert_eq!(field_order, &vec!["zeta", "alpha", "mixed_arr"]);

        let ShapeNode::Array {
            element_count,
            min_length,
            max_length,
            element_shape: Some(elem),
            ..
        } = &fields["alpha"].shape
        else {
            panic!("expected alpha Array");
        };
        assert_eq!(*element_count, 2);
        assert_eq!(*min_length, 2);
        assert_eq!(*max_length, 2);

        let ShapeNode::Object {
            field_order: elem_order,
            fields: elem_fields,
            total_instances: elem_instances,
            ..
        } = elem.as_ref()
        else {
            panic!("expected Object element_shape");
        };
        assert_eq!(*elem_instances, 2);
        assert_eq!(elem_order, &vec!["id", "score", "note", "late_flag"]);
        assert_eq!(elem_fields["id"].presence_count, 2);
        assert_eq!(elem_fields["late_flag"].presence_count, 1);

        // score widened from Integer (1) + Float (2.5) -> Float.
        assert!(matches!(
            elem_fields["score"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));
        // note observed Null + String -> stays String with null_count = 1.
        match &elem_fields["note"].shape {
            ShapeNode::Scalar {
                value_type,
                telemetry,
            } => {
                assert_eq!(*value_type, CanonicalType::String);
                assert_eq!(telemetry.count, 2);
                assert_eq!(telemetry.null_count, 1);
            }
            other => panic!("expected String scalar with null_count=1, got {other:?}"),
        }

        // mixed_arr folded Integer + String + Boolean -> Mixed.
        let ShapeNode::Array {
            element_shape: Some(mixed_elem),
            ..
        } = &fields["mixed_arr"].shape
        else {
            panic!("expected mixed_arr Array");
        };
        match mixed_elem.as_ref() {
            ShapeNode::Mixed {
                observed_types,
                telemetry: Some(tel),
            } => {
                assert_eq!(
                    observed_types,
                    &vec![
                        CanonicalType::String,
                        CanonicalType::Integer,
                        CanonicalType::Boolean,
                    ]
                );
                assert_eq!(tel.count, 3);
            }
            other => panic!("expected Mixed element_shape, got {other:?}"),
        }
    }

    /// Verifies a synthetic 50,000-key homogeneous map collapses into Map with wildcard `*` pointers and bounded retained key bytes.
    #[test]
    fn json_50k_homogeneous_map_collapses_with_wildcard_pointers() {
        let mut payload = String::with_capacity(1_800_000);
        payload.push_str(r#"{"users":{"#);
        for i in 0..50_000_u32 {
            if i > 0 {
                payload.push(',');
            }
            let _ = write!(
                &mut payload,
                r#""user_{i:05}":{{"score":{i},"active":true}}"#
            );
        }
        payload.push_str("}}");

        let out = profile_json_reader(Cursor::new(payload.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .expect("50k homogeneous map should succeed");
        assert!(!out.shape.truncated);
        assert!(!out.shape.metadata_cap_hit);
        assert!(!out.shape.scan_cap_hit);
        assert_eq!(out.total_scalars, 100_000);
        assert!(!out.pointers_truncated);
        assert_eq!(out.json_pointers, vec!["/users/*/active", "/users/*/score"]);

        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(
            serialized.len() < 4096,
            "collapsed 50k map AST must remain compact, got {} bytes",
            serialized.len()
        );
        assert!(!serialized.contains("user_00000"));
        assert!(!serialized.contains("user_49999"));

        let ShapeProfile::Tree {
            root: ShapeNode::Object { fields, .. },
            ..
        } = &out.shape.profile
        else {
            panic!("expected root Object");
        };
        match &fields["users"].shape {
            ShapeNode::Map {
                key_count,
                total_instances,
                value_shape,
            } => {
                assert_eq!(*key_count, 50_000);
                assert_eq!(*total_instances, 1);
                assert!(matches!(value_shape.as_ref(), ShapeNode::Object { .. }));
            }
            other => panic!("expected collapsed Map for users, got {other:?}"),
        }
    }

    /// Verifies a synthetic 2,000-key heterogeneous object stops at 1024 keys with truncation and metadata_cap_hit.
    #[test]
    fn json_2k_heterogeneous_object_caps_at_1024_keys() {
        let mut payload = String::with_capacity(64_000);
        payload.push('{');
        for i in 0..2_000_u32 {
            if i > 0 {
                payload.push(',');
            }
            let _ = write!(&mut payload, r#""k{i}":{{"u{i}":"v"}}"#);
        }
        payload.push('}');

        let out = profile_json_reader(Cursor::new(payload.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .expect("heterogeneous 2k object should return bounded partial prefix");
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(!out.shape.scan_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        let ShapeProfile::Tree {
            root:
                ShapeNode::Object {
                    fields,
                    field_order,
                    truncated: obj_truncated,
                    ..
                },
            truncated,
        } = &out.shape.profile
        else {
            panic!("expected truncated Object");
        };
        assert!(*truncated);
        assert!(*obj_truncated);
        assert_eq!(fields.len(), MAX_OBJECT_KEYS);
        assert_eq!(field_order.len(), MAX_OBJECT_KEYS);
    }

    /// Verifies contiguous magnitude bands (<=32, 33..=512, >512) and byte-identical determinism across runs.
    #[test]
    fn json_magnitude_bands_and_byte_identical_determinism() {
        let s32 = "a".repeat(32);
        let s33 = "b".repeat(33);
        let s512 = "c".repeat(512);
        let s513 = "d".repeat(513);

        let mut payload = String::new();
        payload.push_str(r#"{"short_max":""#);
        payload.push_str(&s32);
        payload.push_str(r#"","med_min":""#);
        payload.push_str(&s33);
        payload.push_str(r#"","med_max":""#);
        payload.push_str(&s512);
        payload.push_str(r#"","dump_min":""#);
        payload.push_str(&s513);
        payload.push_str(r#"","samples":["#);
        for i in 0..200_usize {
            if i > 0 {
                payload.push(',');
            }
            let val = "x".repeat((i * 19) % 600);
            let _ = write!(&mut payload, r#""{val}""#);
        }
        payload.push_str("]}");

        let run1 = profile_json_reader(Cursor::new(payload.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .expect("run 1 should succeed");
        let run2 = profile_json_reader(Cursor::new(payload.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .expect("run 2 should succeed");

        let json1 = serde_json::to_string(&run1.shape.profile).unwrap();
        let json2 = serde_json::to_string(&run2.shape.profile).unwrap();
        assert_eq!(json1, json2, "repeated runs must be byte-identical");

        let ShapeProfile::Tree {
            root: ShapeNode::Object { fields, .. },
            ..
        } = &run1.shape.profile
        else {
            panic!("expected root Object");
        };

        let band_of = |name: &str| match &fields[name].shape {
            ShapeNode::Scalar { telemetry, .. } => telemetry.magnitude,
            other => panic!("expected scalar for {name}, got {other:?}"),
        };
        assert_eq!(band_of("short_max"), MagnitudeBand::Short);
        assert_eq!(band_of("med_min"), MagnitudeBand::Medium);
        assert_eq!(band_of("med_max"), MagnitudeBand::Medium);
        assert_eq!(band_of("dump_min"), MagnitudeBand::TextDump);
    }

    /// Verifies JSONL uniform vs polymorphic streams, blank-line skipping, and empty/malformed handling.
    #[test]
    fn jsonl_uniform_polymorphic_blank_lines_and_errors() {
        let uniform_input = b"\n  \t \n{\"id\": 1, \"name\": \"a\"}\n\r\n{\"name\": \"b\", \"id\": 2}\n  \n{\"id\": 3, \"name\": \"c\"}\n";
        let uniform_out =
            profile_jsonl_reader(Cursor::new(uniform_input), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(!uniform_out.shape.truncated);
        assert_eq!(uniform_out.record_count, Some(3));
        assert_eq!(uniform_out.total_scalars, 6);
        assert_eq!(uniform_out.json_pointers, vec!["/id", "/name"]);
        match &uniform_out.shape.profile {
            ShapeProfile::RecordStream {
                record_count,
                uniform,
                truncated,
                ..
            } => {
                assert_eq!(*record_count, 3);
                assert!(*uniform);
                assert!(!*truncated);
            }
            other => panic!("expected RecordStream, got {other:?}"),
        }

        // Polymorphic JSONL (extra field + numeric widening -> uniform == false).
        let poly_input = b"{\"id\": 1, \"val\": 10}\n{\"id\": 2, \"val\": 10.5, \"extra\": true}\n";
        let poly_out =
            profile_jsonl_reader(Cursor::new(poly_input), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(poly_out.record_count, Some(2));
        match &poly_out.shape.profile {
            ShapeProfile::RecordStream {
                record_count,
                uniform,
                root: ShapeNode::Object { fields, .. },
                ..
            } => {
                assert_eq!(*record_count, 2);
                assert!(!*uniform);
                assert_eq!(fields["extra"].presence_count, 1);
                assert!(matches!(
                    fields["val"].shape,
                    ShapeNode::Scalar {
                        value_type: CanonicalType::Float,
                        ..
                    }
                ));
            }
            other => panic!("expected polymorphic RecordStream, got {other:?}"),
        }

        // Empty / whitespace-only JSONL returns clean 0-record RecordStream.
        let empty_out =
            profile_jsonl_reader(Cursor::new(b"   \n\t\r\n"), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(empty_out.record_count, Some(0));
        assert_eq!(empty_out.total_scalars, 0);
        assert!(empty_out.json_pointers.is_empty());
        assert!(matches!(
            empty_out.shape.profile,
            ShapeProfile::RecordStream {
                record_count: 0,
                uniform: true,
                truncated: false,
                ..
            }
        ));

        // Malformed JSONL line returns Err.
        let bad_jsonl = b"{\"id\": 1}\n{not_json}\n";
        assert!(profile_jsonl_reader(Cursor::new(bad_jsonl), STREAM_SCAN_CAP_BYTES).is_err());

        // Trailing non-whitespace tokens on a JSONL line return Err.
        let trailing_jsonl = b"{\"id\": 1} {\"id\": 2}\n";
        assert!(profile_jsonl_reader(Cursor::new(trailing_jsonl), STREAM_SCAN_CAP_BYTES).is_err());
    }

    /// Verifies reduced scan cap (256 bytes) triggers scan_cap_hit with a valid observed prefix on JSON and JSONL.
    #[test]
    fn reduced_scan_cap_returns_partial_prefix_for_json_and_jsonl() {
        let mut big_json = String::from(r#"{"header":1,"tag":"ok","items":["#);
        for i in 0..200_u32 {
            if i > 0 {
                big_json.push(',');
            }
            let _ = write!(&mut big_json, r#"{{"x":{i}}}"#);
        }
        big_json.push_str("]}");

        let json_out = profile_json_reader(Cursor::new(big_json.as_bytes()), 256)
            .expect("scan cap hit should return valid prefix");
        assert!(json_out.shape.truncated);
        assert!(json_out.shape.scan_cap_hit);
        assert!(!json_out.shape.metadata_cap_hit);
        assert!(
            json_out
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        assert!(json_out.json_pointers.contains(&"/header".to_owned()));
        assert!(json_out.json_pointers.contains(&"/tag".to_owned()));
        assert!(json_out.json_pointers.contains(&"/items/*/x".to_owned()));

        // Multi-line JSONL hitting 256-byte scan cap mid-stream.
        let mut big_jsonl = String::new();
        for i in 0..50_u32 {
            let _ = writeln!(&mut big_jsonl, r#"{{"seq":{i},"kind":"event"}}"#);
        }
        let jsonl_out = profile_jsonl_reader(Cursor::new(big_jsonl.as_bytes()), 256)
            .expect("JSONL scan cap hit should return valid prefix");
        assert!(jsonl_out.shape.truncated);
        assert!(jsonl_out.shape.scan_cap_hit);
        assert!(
            jsonl_out
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );
        let seen = jsonl_out.record_count.unwrap();
        assert!(
            seen > 0 && seen < 50,
            "expected partial record count, got {seen}"
        );
        assert_eq!(jsonl_out.json_pointers, vec!["/kind", "/seq"]);
    }

    /// Verifies zero sentinel payload leakage across serialized ShapeProfile and json_pointers for JSON and JSONL.
    #[test]
    fn zero_sentinel_payload_leakage_in_json_and_jsonl() {
        let sentinel_a = "TOP_SECRET_SENTINEL_ALPHA_9f3c7e";
        let sentinel_b = "CONFIDENTIAL_TOKEN_BETA_4a8d21";
        let sentinel_num = "987654321012345";

        let json_doc = format!(
            r#"{{"secret":"{sentinel_a}","nested":{{"token":"{sentinel_b}","pin":{sentinel_num}}}}}"#
        );
        let json_out =
            profile_json_reader(Cursor::new(json_doc.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        let dumped_json = format!(
            "{} {:?}",
            serde_json::to_string(&json_out.shape.profile).unwrap(),
            json_out.json_pointers
        );
        assert!(!dumped_json.contains(sentinel_a));
        assert!(!dumped_json.contains(sentinel_b));
        assert!(!dumped_json.contains(sentinel_num));

        let jsonl_doc = format!(
            "{{\"secret\":\"{sentinel_a}\",\"pin\":{sentinel_num}}}\n{{\"secret\":\"{sentinel_b}\",\"pin\":{sentinel_num}}}\n"
        );
        let jsonl_out =
            profile_jsonl_reader(Cursor::new(jsonl_doc.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        let dumped_jsonl = format!(
            "{} {:?}",
            serde_json::to_string(&jsonl_out.shape.profile).unwrap(),
            jsonl_out.json_pointers
        );
        assert!(!dumped_jsonl.contains(sentinel_a));
        assert!(!dumped_jsonl.contains(sentinel_b));
        assert!(!dumped_jsonl.contains(sentinel_num));
    }

    /// Verifies empty containers, deep nesting (>64) clean stop, genuine syntax errors, and file-path entrypoints.
    #[test]
    fn json_boundaries_empty_deep_nesting_syntax_errors_and_files() {
        // Empty object and empty array.
        let empty_obj = profile_json_reader(Cursor::new(b"{}"), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(!empty_obj.shape.truncated);
        assert_eq!(empty_obj.total_scalars, 0);
        assert!(empty_obj.json_pointers.is_empty());

        let empty_arr = profile_json_reader(Cursor::new(b"[]"), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(!empty_arr.shape.truncated);
        assert_eq!(empty_arr.total_scalars, 0);
        assert!(empty_arr.json_pointers.is_empty());

        // Deep nesting (>64, even >128 serde_json default recursion limit) stops cleanly at depth cap.
        let deep = format!("{}{}", "[".repeat(150), "]".repeat(150));
        let deep_out = profile_json_reader(Cursor::new(deep.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .expect("deep nesting must stop cleanly at depth cap");
        assert!(deep_out.shape.truncated);
        assert!(deep_out.shape.metadata_cap_hit);
        assert!(!deep_out.shape.scan_cap_hit);
        assert!(
            deep_out
                .shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );

        // Genuine uncapped syntax errors return Err.
        assert!(profile_json_reader(Cursor::new(b""), STREAM_SCAN_CAP_BYTES).is_err());
        assert!(profile_json_reader(Cursor::new(b"{broken"), STREAM_SCAN_CAP_BYTES).is_err());
        assert!(
            profile_json_reader(Cursor::new(b"{\"a\":1} trailing"), STREAM_SCAN_CAP_BYTES).is_err()
        );

        // Regular file entrypoints via open_regular_readonly.
        let dir = crate::shape::io::canonical_temp_dir()
            .join(format!("glassbox_shape_json_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let json_path = dir.join("sample.json");
        let jsonl_path = dir.join("sample.ndjson");
        std::fs::write(&json_path, br#"{"ok":true,"n":42}"#).unwrap();
        std::fs::write(&jsonl_path, b"{\"ok\":true}\n{\"ok\":false}\n").unwrap();

        let file_json = profile_json(&json_path).unwrap();
        assert_eq!(file_json.total_scalars, 2);
        assert_eq!(file_json.record_count, None);

        let file_jsonl = profile_jsonl(&jsonl_path).unwrap();
        assert_eq!(file_jsonl.total_scalars, 2);
        assert_eq!(file_jsonl.record_count, Some(2));

        let _ = std::fs::remove_file(&json_path);
        let _ = std::fs::remove_file(&jsonl_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
