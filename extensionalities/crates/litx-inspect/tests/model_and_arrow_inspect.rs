//! Module: glassbox-inspect end-to-end AI model and Arrow/Feather integration tests.
//! File: model_and_arrow_inspect.rs.
//! Responsibility: Verify end-to-end inspection, companion enrichment, HF snapshot symlink confinement, packed-quantization parameter synthesis, Arrow IPC/Feather profiling, schema v3 parity, extract early-stop, and summary rendering across GGUF, Safetensors, ONNX, and Arrow/Feather artifacts.

use glassbox_inspect::metadata::{summary_markdown, summary_text};
use glassbox_inspect::models::{DirCompanionCache, ModelFactSource};
use glassbox_inspect::reports::{
    ConsistencyStatus, ExtractOptions, InspectOptions, OmissionStatus, OperationStatus,
    SupportStatus,
};
use glassbox_inspect::reports_v3::ALL_FORMAT_TYPES;
use glassbox_inspect::shape::{CanonicalType, ShapeProfile};
use glassbox_inspect::{Inspector, extract, inspect};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Creates a unique scratch directory inside `extensionalities/target/tests`.
///
/// Accepts a short descriptive `label`. Returns the created [`PathBuf`]. Panics
/// if directory creation fails.
fn scratch_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "model-arrow-inspect-{label}-{}-{seq}",
            std::process::id()
        ));
    fs::create_dir_all(&dir).expect("scratch dir created");
    fs::canonicalize(&dir).expect("scratch dir canonicalized")
}

/// Writes `bytes` to `dir.join(name)` and returns the written path.
///
/// Accepts destination directory, filename, and byte slice. Returns the written
/// [`PathBuf`]. Panics on filesystem write errors.
fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("parent dir created");
    }
    fs::write(&path, bytes).expect("fixture written");
    path
}

// ============================================================================
// Minimal GGUF v2/v3 (LE & BE) fixture builder
// ============================================================================

/// Encodes one GGUF string (u64 length + UTF-8 bytes) in the requested endianness.
///
/// Accepts destination buffer, string slice, and `big_endian` flag. Returns unit.
/// Performs no I/O and cannot fail.
fn push_gguf_str(buf: &mut Vec<u8>, s: &str, big_endian: bool) {
    let len = s.len() as u64;
    if big_endian {
        buf.extend_from_slice(&len.to_be_bytes());
    } else {
        buf.extend_from_slice(&len.to_le_bytes());
    }
    buf.extend_from_slice(s.as_bytes());
}

/// Encodes one u32 in little-endian or big-endian byte order.
///
/// Accepts destination buffer, value, and `big_endian` flag. Returns unit. Cannot fail.
fn push_u32(buf: &mut Vec<u8>, val: u32, big_endian: bool) {
    if big_endian {
        buf.extend_from_slice(&val.to_be_bytes());
    } else {
        buf.extend_from_slice(&val.to_le_bytes());
    }
}

/// Encodes one u64 in little-endian or big-endian byte order.
///
/// Accepts destination buffer, value, and `big_endian` flag. Returns unit. Cannot fail.
fn push_u64(buf: &mut Vec<u8>, val: u64, big_endian: bool) {
    if big_endian {
        buf.extend_from_slice(&val.to_be_bytes());
    } else {
        buf.extend_from_slice(&val.to_le_bytes());
    }
}

/// Represents one GGUF KV entry for synthetic test fixtures.
enum GgufKv<'a> {
    U32(&'a str, u32),
    Str(&'a str, &'a str),
    StrArray(&'a str, Vec<String>),
}

/// Builds a valid aligned GGUF v2/v3 (LE or BE) byte vector with KVs and F32/Q4_K tensors.
///
/// Accepts GGUF `version` (`2` or `3`), `big_endian` flag, KV entries, and tensor
/// specs `(name, dims, ggml_type_id, payload_byte_len)`. Returns the complete GGUF
/// bytes with 32-byte aligned tensor data section. Cannot fail.
fn build_gguf(
    version: u32,
    big_endian: bool,
    kvs: &[GgufKv<'_>],
    tensors: &[(&str, &[u64], u32, u64)],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    push_u32(&mut buf, version, big_endian);
    push_u64(&mut buf, tensors.len() as u64, big_endian);
    push_u64(&mut buf, kvs.len() as u64, big_endian);

    for kv in kvs {
        match kv {
            GgufKv::U32(k, v) => {
                push_gguf_str(&mut buf, k, big_endian);
                push_u32(&mut buf, 4, big_endian); // UINT32
                push_u32(&mut buf, *v, big_endian);
            }
            GgufKv::Str(k, v) => {
                push_gguf_str(&mut buf, k, big_endian);
                push_u32(&mut buf, 8, big_endian); // STRING
                push_gguf_str(&mut buf, v, big_endian);
            }
            GgufKv::StrArray(k, items) => {
                push_gguf_str(&mut buf, k, big_endian);
                push_u32(&mut buf, 9, big_endian); // ARRAY
                push_u32(&mut buf, 8, big_endian); // elem type STRING
                push_u64(&mut buf, items.len() as u64, big_endian);
                for item in items {
                    push_gguf_str(&mut buf, item, big_endian);
                }
            }
        }
    }

    let mut offset = 0u64;
    let mut total_payload = 0u64;
    for &(name, dims, ggml_type, byte_len) in tensors {
        push_gguf_str(&mut buf, name, big_endian);
        push_u32(&mut buf, dims.len() as u32, big_endian);
        for &d in dims {
            push_u64(&mut buf, d, big_endian);
        }
        push_u32(&mut buf, ggml_type, big_endian);
        push_u64(&mut buf, offset, big_endian);
        let padded = byte_len.div_ceil(32) * 32;
        offset += padded;
        total_payload = offset;
    }

    // Align tensor data start to 32 bytes.
    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad, 0);
    buf.resize(buf.len() + total_payload as usize, 0x5A);
    buf
}

// ============================================================================
// Minimal Safetensors fixture builder
// ============================================================================

/// Builds a valid Safetensors binary from a JSON header object and payload length.
///
/// Accepts `header_json` (UTF-8 JSON object) and `payload_len`. Returns the exact
/// `[u64 header_len][header_json][zero payload]` byte buffer. Cannot fail.
fn build_safetensors(header_json: &str, payload_len: usize) -> Vec<u8> {
    let header_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload_len);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.resize(out.len() + payload_len, 0x33);
    out
}

// ============================================================================
// Minimal ONNX Protobuf wire fixture builder
// ============================================================================

/// Appends a Protobuf base-128 unsigned varint to `out`.
///
/// Accepts mutable `out` and `val`. Returns unit. Cannot fail.
fn pb_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Appends a Protobuf tag + varint field (wire type 0).
///
/// Accepts `out`, `field`, and `val`. Returns unit. Cannot fail.
fn pb_varint_field(out: &mut Vec<u8>, field: u64, val: u64) {
    pb_varint(out, field << 3);
    pb_varint(out, val);
}

/// Appends a Protobuf tag + length-delimited payload (wire type 2).
///
/// Accepts `out`, `field`, and byte slice `bytes`. Returns unit. Cannot fail.
fn pb_bytes_field(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
    pb_varint(out, (field << 3) | 2);
    pb_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// Builds a Protobuf `ValueInfoProto` describing a named tensor input or output.
///
/// Accepts tensor `name`, ONNX element type (`1` = FLOAT), and static dimensions.
/// Returns encoded `ValueInfoProto` bytes. Cannot fail.
fn pb_value_info(name: &str, elem_type: u64, dims: &[u64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim_msg = Vec::new();
        pb_varint_field(&mut dim_msg, 1, d);
        pb_bytes_field(&mut shape, 1, &dim_msg);
    }
    let mut tensor_type = Vec::new();
    pb_varint_field(&mut tensor_type, 1, elem_type);
    pb_bytes_field(&mut tensor_type, 2, &shape);
    let mut type_proto = Vec::new();
    pb_bytes_field(&mut type_proto, 1, &tensor_type);
    let mut vi = Vec::new();
    pb_bytes_field(&mut vi, 1, name.as_bytes());
    pb_bytes_field(&mut vi, 2, &type_proto);
    vi
}

/// Builds a Protobuf `StringStringEntryProto` (`key`, `value`).
///
/// Accepts `key` and `value`. Returns encoded bytes. Cannot fail.
fn pb_kv(key: &str, value: &str) -> Vec<u8> {
    let mut kv = Vec::new();
    pb_bytes_field(&mut kv, 1, key.as_bytes());
    pb_bytes_field(&mut kv, 2, value.as_bytes());
    kv
}

// ============================================================================
// Minimal FlatBuffers builder for Arrow IPC File, Stream, and Feather v1
// ============================================================================

/// Minimal forward-layout FlatBuffers builder for synthetic Arrow/Feather test fixtures.
struct MiniFb {
    buf: Vec<u8>,
}

impl MiniFb {
    /// Creates a new builder reserving 4 bytes for the root uoffset.
    ///
    /// Accepts no parameters. Returns [`MiniFb`]. Cannot fail.
    fn new() -> Self {
        Self { buf: vec![0u8; 4] }
    }

    /// Pads `self.buf` to a multiple of `align` bytes.
    ///
    /// Accepts `align` (power of two). Returns unit. Cannot fail.
    fn align(&mut self, align: usize) {
        let rem = self.buf.len() % align;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (align - rem), 0);
        }
    }

    /// Writes a FlatBuffers table and its vtable, returning `(table_pos, field_positions)`.
    ///
    /// Accepts total `num_fields` and `(field_index, raw_bytes)` slice. Returns the table
    /// byte offset and optional byte offsets of each written field slot. Cannot fail.
    fn write_table(
        &mut self,
        num_fields: usize,
        fields: &[(usize, &[u8])],
    ) -> (usize, Vec<Option<usize>>) {
        self.align(4);
        let vtable_pos = self.buf.len();
        let vtable_len = 4 + 2 * num_fields;
        self.buf.resize(vtable_pos + vtable_len, 0);
        self.align(4);
        let table_pos = self.buf.len();
        let soff = (table_pos as i32) - (vtable_pos as i32);
        self.buf.extend_from_slice(&soff.to_le_bytes());

        let mut field_positions = vec![None; num_fields];
        let mut rel_offsets = vec![0u16; num_fields];
        for &(idx, data) in fields {
            let field_align = match data.len() {
                1 => 1,
                2 => 2,
                4 => 4,
                _ => 8,
            };
            self.align(field_align);
            let pos = self.buf.len();
            rel_offsets[idx] = (pos - table_pos) as u16;
            field_positions[idx] = Some(pos);
            self.buf.extend_from_slice(data);
        }
        let table_len = (self.buf.len() - table_pos) as u16;
        self.buf[vtable_pos..vtable_pos + 2].copy_from_slice(&(vtable_len as u16).to_le_bytes());
        self.buf[vtable_pos + 2..vtable_pos + 4].copy_from_slice(&table_len.to_le_bytes());
        for (idx, rel) in rel_offsets.into_iter().enumerate() {
            let slot = vtable_pos + 4 + idx * 2;
            self.buf[slot..slot + 2].copy_from_slice(&rel.to_le_bytes());
        }
        (table_pos, field_positions)
    }

    /// Writes a FlatBuffers UTF-8 string and returns its vector start offset.
    ///
    /// Accepts string slice `s`. Returns byte offset of the string length prefix. Cannot fail.
    fn write_string(&mut self, s: &str) -> usize {
        self.align(4);
        let pos = self.buf.len();
        self.buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        pos
    }

    /// Reserves a FlatBuffers vector of `len` forward-patched table uoffsets.
    ///
    /// Accepts `len`. Returns `(vec_pos, elem_slot_positions)` so child tables written
    /// afterward can be patched forward via [`Self::patch_uoff`]. Cannot fail.
    fn reserve_table_vec(&mut self, len: usize) -> (usize, Vec<usize>) {
        self.align(4);
        let pos = self.buf.len();
        self.buf.extend_from_slice(&(len as u32).to_le_bytes());
        let mut slots = Vec::with_capacity(len);
        for _ in 0..len {
            slots.push(self.buf.len());
            self.buf.extend_from_slice(&0u32.to_le_bytes());
        }
        (pos, slots)
    }

    /// Writes a FlatBuffers vector of Arrow `Block` structs `(offset, meta_len, body_len)`.
    ///
    /// Accepts block tuples. Returns vector start offset. Cannot fail.
    fn write_blocks_vec(&mut self, blocks: &[(i64, i32, i64)]) -> usize {
        self.align(8);
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        let vec_len_pos = self.buf.len();
        self.buf
            .extend_from_slice(&(blocks.len() as u32).to_le_bytes());
        for &(offset, meta_len, body_len) in blocks {
            self.buf.extend_from_slice(&offset.to_le_bytes());
            self.buf.extend_from_slice(&meta_len.to_le_bytes());
            self.buf.extend_from_slice(&[0u8; 4]);
            self.buf.extend_from_slice(&body_len.to_le_bytes());
        }
        vec_len_pos
    }

    /// Patches a 4-byte uoffset at `slot` to point to `target`.
    ///
    /// Accepts field `slot` and `target` byte offsets. Returns unit. Cannot fail.
    fn patch_uoff(&mut self, slot: usize, target: usize) {
        let rel = (target - slot) as u32;
        self.buf[slot..slot + 4].copy_from_slice(&rel.to_le_bytes());
    }

    /// Finalizes the FlatBuffer with root table `root_pos` and pads to 8 bytes.
    ///
    /// Accepts `root_pos`. Returns owned byte vector. Cannot fail.
    fn finish(mut self, root_pos: usize) -> Vec<u8> {
        self.buf[0..4].copy_from_slice(&(root_pos as u32).to_le_bytes());
        self.align(8);
        self.buf
    }
}

/// Writes an Arrow `Schema` table with simple Int64/Utf8 columns inside `fb`.
///
/// Accepts mutable `fb` and `(name, arrow_type_id)` pairs (`2` = Int64, `5` = Utf8).
/// Returns the `Schema` table offset. Cannot fail.
fn write_arrow_schema(fb: &mut MiniFb, cols: &[(&str, u8)]) -> usize {
    let (spos, sslots) = fb.write_table(2, &[(1, &[0u8; 4])]);
    let (fvec, felems) = fb.reserve_table_vec(cols.len());
    for (idx, &(name, type_id)) in cols.iter().enumerate() {
        let (fpos, fslots) = fb.write_table(
            5,
            &[
                (0, &[0u8; 4]),  // name
                (1, &[1u8]),     // nullable = true
                (2, &[type_id]), // type_type
                (3, &[0u8; 4]),  // type table
            ],
        );
        let npos = fb.write_string(name);
        let tpos = if type_id == 2 {
            // Int { bitWidth: 64, is_signed: true }
            let bw = 64i32.to_le_bytes();
            fb.write_table(2, &[(0, &bw), (1, &[1u8])]).0
        } else {
            // Utf8 {}
            fb.write_table(0, &[]).0
        };
        fb.patch_uoff(fslots[0].unwrap(), npos);
        fb.patch_uoff(fslots[3].unwrap(), tpos);
        fb.patch_uoff(felems[idx], fpos);
    }
    fb.patch_uoff(sslots[1].unwrap(), fvec);
    spos
}

/// Builds a FlatBuffers Arrow IPC `Message` wrapping a `Schema`.
///
/// Accepts `(name, arrow_type_id)` pairs. Returns FlatBuffer bytes. Cannot fail.
fn build_arrow_schema_message(cols: &[(&str, u8)]) -> Vec<u8> {
    let mut fb = MiniFb::new();
    let ver = 4i16.to_le_bytes();
    let body = 0i64.to_le_bytes();
    let (mpos, slots) = fb.write_table(4, &[(0, &ver), (1, &[1u8]), (2, &[0u8; 4]), (3, &body)]);
    let spos = write_arrow_schema(&mut fb, cols);
    fb.patch_uoff(slots[2].unwrap(), spos);
    fb.finish(mpos)
}

/// Builds a FlatBuffers Arrow IPC `Message` wrapping a `RecordBatch`.
///
/// Accepts row count `length` and `body_len`. Returns FlatBuffer bytes. Cannot fail.
fn build_arrow_record_batch_message(length: i64, body_len: i64) -> Vec<u8> {
    let mut fb = MiniFb::new();
    let ver = 4i16.to_le_bytes();
    let body = body_len.to_le_bytes();
    let (mpos, slots) = fb.write_table(4, &[(0, &ver), (1, &[3u8]), (2, &[0u8; 4]), (3, &body)]);
    let len_bytes = length.to_le_bytes();
    let (rb_pos, _) = fb.write_table(1, &[(0, &len_bytes)]);
    fb.patch_uoff(slots[2].unwrap(), rb_pos);
    fb.finish(mpos)
}

/// Builds a FlatBuffers Arrow IPC `Message` wrapping a `DictionaryBatch`.
///
/// Accepts `dict_id`, `dict_rows`, and `body_len`. Returns FlatBuffer bytes. Cannot fail.
fn build_arrow_dict_batch_message(dict_id: i64, dict_rows: i64, body_len: i64) -> Vec<u8> {
    let mut fb = MiniFb::new();
    let ver = 4i16.to_le_bytes();
    let body = body_len.to_le_bytes();
    let (mpos, slots) = fb.write_table(4, &[(0, &ver), (1, &[2u8]), (2, &[0u8; 4]), (3, &body)]);
    let id_bytes = dict_id.to_le_bytes();
    let (db_pos, dslots) = fb.write_table(3, &[(0, &id_bytes), (1, &[0u8; 4]), (2, &[0u8])]);
    let len_bytes = dict_rows.to_le_bytes();
    let (rb_pos, _) = fb.write_table(1, &[(0, &len_bytes)]);
    fb.patch_uoff(dslots[1].unwrap(), rb_pos);
    fb.patch_uoff(slots[2].unwrap(), db_pos);
    fb.finish(mpos)
}

/// Builds a complete Apache Arrow IPC File (`ARROW1`) with optional dictionary blocks and record batches.
///
/// Accepts column specs, dictionary `(id, rows, body_len)` list, and record batch `(rows, body_len)` list.
/// Returns the complete Arrow IPC File bytes. Cannot fail.
fn build_arrow_ipc_file(
    cols: &[(&str, u8)],
    dicts: &[(i64, i64, usize)],
    batches: &[(i64, usize)],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"ARROW1\0\0");

    let schema_msg = build_arrow_schema_message(cols);
    out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    out.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
    out.extend_from_slice(&schema_msg);

    let mut dict_blocks = Vec::new();
    for &(dict_id, dict_rows, body_len) in dicts {
        let offset = out.len() as i64;
        let msg = build_arrow_dict_batch_message(dict_id, dict_rows, body_len as i64);
        out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        let meta_len = (out.len() as i64 - offset) as i32;
        out.resize(out.len() + body_len, 0xCC);
        dict_blocks.push((offset, meta_len, body_len as i64));
    }

    let mut rb_blocks = Vec::new();
    for &(rows, body_len) in batches {
        let offset = out.len() as i64;
        let msg = build_arrow_record_batch_message(rows, body_len as i64);
        out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        let meta_len = (out.len() as i64 - offset) as i32;
        out.resize(out.len() + body_len, 0xDD);
        rb_blocks.push((offset, meta_len, body_len as i64));
    }

    out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0]);

    let mut fb = MiniFb::new();
    let ver = 4i16.to_le_bytes();
    let (fpos, slots) = fb.write_table(
        4,
        &[(0, &ver), (1, &[0u8; 4]), (2, &[0u8; 4]), (3, &[0u8; 4])],
    );
    let spos = write_arrow_schema(&mut fb, cols);
    let dvec = fb.write_blocks_vec(&dict_blocks);
    let bvec = fb.write_blocks_vec(&rb_blocks);
    fb.patch_uoff(slots[1].unwrap(), spos);
    fb.patch_uoff(slots[2].unwrap(), dvec);
    fb.patch_uoff(slots[3].unwrap(), bvec);
    let footer = fb.finish(fpos);

    out.extend_from_slice(&footer);
    out.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    out.extend_from_slice(b"ARROW1");
    out
}

/// Builds an Apache Arrow IPC Stream containing `Schema`, optional `DictionaryBatch`es, `RecordBatch`es, and EOS.
///
/// Accepts column specs, dictionary `(id, rows, body_len)` list, and batch `(rows, body_len)` list.
/// Returns the complete IPC Stream bytes. Cannot fail.
fn build_arrow_ipc_stream(
    cols: &[(&str, u8)],
    dicts: &[(i64, i64, usize)],
    batches: &[(i64, usize)],
) -> Vec<u8> {
    let mut out = Vec::new();
    let schema_msg = build_arrow_schema_message(cols);
    out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    out.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
    out.extend_from_slice(&schema_msg);

    for &(dict_id, dict_rows, body_len) in dicts {
        let msg = build_arrow_dict_batch_message(dict_id, dict_rows, body_len as i64);
        out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        out.resize(out.len() + body_len, 0xAA);
    }

    for &(rows, body_len) in batches {
        let msg = build_arrow_record_batch_message(rows, body_len as i64);
        out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        out.resize(out.len() + body_len, 0xBB);
    }

    out.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0]);
    out
}

/// Builds a legacy pre-0.15 Apache Arrow IPC Stream framed with 4-byte LE metadata lengths
/// (no `0xFFFFFFFF` continuation prefix), optional `DictionaryBatch`es, `RecordBatch`es, and 4-byte `0` EOS.
///
/// Accepts column specs, dictionary `(id, rows, body_len)` list, and batch `(rows, body_len)` list.
/// Returns the complete legacy IPC Stream bytes. Cannot fail.
fn build_legacy_arrow_ipc_stream(
    cols: &[(&str, u8)],
    dicts: &[(i64, i64, usize)],
    batches: &[(i64, usize)],
) -> Vec<u8> {
    let mut out = Vec::new();
    let schema_msg = build_arrow_schema_message(cols);
    assert_eq!(schema_msg.len() % 8, 0);
    out.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
    out.extend_from_slice(&schema_msg);

    for &(dict_id, dict_rows, body_len) in dicts {
        let msg = build_arrow_dict_batch_message(dict_id, dict_rows, body_len as i64);
        assert_eq!(msg.len() % 8, 0);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        out.resize(out.len() + body_len, 0xAA);
    }

    for &(rows, body_len) in batches {
        let msg = build_arrow_record_batch_message(rows, body_len as i64);
        assert_eq!(msg.len() % 8, 0);
        out.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        out.extend_from_slice(&msg);
        out.resize(out.len() + body_len, 0xBB);
    }

    out.extend_from_slice(&0u32.to_le_bytes());
    out
}

/// Builds a valid Apache Feather v1 (`FEA1`) file with `num_rows` and `(name, feather_type_id)` columns.
///
/// Accepts `num_rows` and column specs (`4` = INT64, `11` = UTF8, `10` = DOUBLE).
/// Returns complete Feather v1 bytes. Cannot fail.
fn build_feather_v1(num_rows: i64, cols: &[(&str, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"FEA1");
    out.extend_from_slice(&[0u8; 32]); // dummy column payload

    let mut fb = MiniFb::new();
    let ver = 2i32.to_le_bytes();
    let rows_bytes = num_rows.to_le_bytes();
    let (tpos, tslots) = fb.write_table(4, &[(1, &rows_bytes), (2, &[0u8; 4]), (3, &ver)]);
    let (cvec, celems) = fb.reserve_table_vec(cols.len());
    for (idx, &(name, ftype)) in cols.iter().enumerate() {
        let (cpos, cslots) = fb.write_table(2, &[(0, &[0u8; 4]), (1, &[0u8; 4])]);
        let npos = fb.write_string(name);
        let (arr_pos, _) = fb.write_table(
            4,
            &[
                (0, &[ftype]),                // PrimitiveArray.type
                (2, &8i64.to_le_bytes()),     // offset
                (3, &num_rows.to_le_bytes()), // length
            ],
        );
        fb.patch_uoff(cslots[0].unwrap(), npos);
        fb.patch_uoff(cslots[1].unwrap(), arr_pos);
        fb.patch_uoff(celems[idx], cpos);
    }
    fb.patch_uoff(tslots[2].unwrap(), cvec);
    let meta = fb.finish(tpos);

    out.extend_from_slice(&meta);
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(b"FEA1");
    out
}

// ============================================================================
// End-to-end integration tests (V-MAI-01 .. V-MAI-08)
// ============================================================================

/// Verifies GGUF v2, LE v3, BE v3, extensionless Ollama blobs, 150k vocab skip, split shards,
/// and disguised `.txt` mismatch end-to-end through `inspect()` and v3 projection (`V-MAI-03`).
///
/// Accepts no parameters. Panics if GGUF classification, taxonomy synthesis, vocab counting,
/// shard normalization, description mapping, or summary output diverges from contract.
#[test]
fn gguf_v2_v3_be_ollama_150k_vocab_and_split_shards_inspect_end_to_end() {
    let dir = scratch_dir("gguf");

    // 1. GGUF v3 LE with rich metadata, tags, and F32 + Q4_K tensors.
    let v3_bytes = build_gguf(
        3,
        false,
        &[
            GgufKv::Str("general.architecture", "qwen3"),
            GgufKv::Str("general.name", "Qwen3-8B-Test"),
            GgufKv::Str("general.author", "Qwen Team"),
            GgufKv::Str("general.quantized_by", "llama.cpp"),
            GgufKv::U32("general.file_type", 15), // Q4_K_M
            GgufKv::U32("qwen3.context_length", 32_768),
            GgufKv::Str("general.license", "apache-2.0"),
            GgufKv::Str("general.repo_url", "https://huggingface.co/Qwen/Qwen3-8B"),
            GgufKv::StrArray(
                "general.tags",
                vec!["reasoning".to_owned(), "tool-use".to_owned()],
            ),
        ],
        &[
            ("blk.0.attn_q.weight", &[256, 4], 12, 144 * 4), // Q4_K (blck=256, type_size=144)
            ("output_norm.weight", &[64], 0, 64 * 4),        // F32
        ],
    );
    let gguf_v3 = write_file(&dir, "qwen3.gguf", &v3_bytes);
    let report = inspect(&gguf_v3, &InspectOptions::default());
    let v3 = report.to_v3(true);
    assert_eq!(v3.status, OperationStatus::Complete);
    assert_eq!(v3.format.format_type, "ai_models");
    assert_eq!(v3.format.mime.as_deref(), Some("application/x-gguf"));
    assert_eq!(v3.readiness.extractable, "identification_only");
    assert_eq!(v3.readiness.encrypted, "none");
    assert_eq!(v3.readiness.ocr, "not_needed");
    assert_eq!(v3.description.title.as_deref(), Some("Qwen3-8B-Test"));
    assert_eq!(v3.description.authors, vec!["Qwen Team".to_owned()]);
    assert_eq!(
        v3.description
            .software
            .as_ref()
            .and_then(|s| s.producer.as_deref()),
        Some("llama.cpp")
    );
    assert_eq!(v3.structure.counts.get("tensors"), Some(&2));
    let model = v3.structure.model.as_ref().expect("model block present");
    assert_eq!(model.format, "gguf");
    assert_eq!(model.format_version.as_deref(), Some("v3"));
    assert_eq!(model.architecture.as_deref(), Some("qwen3"));
    assert_eq!(model.task.as_deref(), Some("text_generation"));
    assert_eq!(
        model.modalities.as_ref().map(|m| (&m.inputs, &m.outputs)),
        Some((&vec!["text".to_owned()], &vec!["text".to_owned()]))
    );
    assert_eq!(
        model.capabilities,
        vec![
            "quantized".to_owned(),
            "reasoning".to_owned(),
            "tool_use".to_owned()
        ]
    );
    assert_eq!(model.parameter_count, Some(256 * 4 + 64));
    assert_eq!(model.quantization.as_deref(), Some("Q4_K_M"));
    assert_eq!(model.context_length, Some(32_768));
    assert_eq!(model.license.as_deref(), Some("apache-2.0"));
    assert_eq!(
        model.huggingface_repo.as_deref(),
        Some("https://huggingface.co/Qwen/Qwen3-8B")
    );
    assert!(model.sources.is_some());
    assert!(
        report
            .to_v3(false)
            .structure
            .model
            .unwrap()
            .sources
            .is_none()
    );

    // 2. GGUF v2 LE & GGUF v3 Big-Endian.
    let v2_bytes = build_gguf(
        2,
        false,
        &[GgufKv::Str("general.architecture", "llama")],
        &[("w", &[16, 4], 0, 16 * 4 * 4)],
    );
    let gguf_v2 = write_file(&dir, "v2.gguf", &v2_bytes);
    let v2_rep = inspect(&gguf_v2, &InspectOptions::default()).to_v3(false);
    assert_eq!(v2_rep.status, OperationStatus::Complete);
    let v2_model = v2_rep.structure.model.as_ref().unwrap();
    assert_eq!(v2_model.format_version.as_deref(), Some("v2"));
    assert_eq!(v2_model.parameter_count, Some(64));

    let be_bytes = build_gguf(
        3,
        true,
        &[GgufKv::Str("general.architecture", "llama")],
        &[("w", &[8, 4], 0, 8 * 4 * 4)],
    );
    let gguf_be = write_file(&dir, "be.gguf", &be_bytes);
    let be_rep = inspect(&gguf_be, &InspectOptions::default()).to_v3(false);
    assert_eq!(be_rep.status, OperationStatus::Complete);
    assert_eq!(
        be_rep.structure.model.as_ref().unwrap().parameter_count,
        Some(32)
    );

    // 3. Extensionless Ollama blob (`sha256-*`) + disguised `.txt`.
    let ollama_blob = write_file(&dir, "sha256-9a8b7c6d5e4f", &v3_bytes);
    let ollama_v3 = inspect(&ollama_blob, &InspectOptions::default()).to_v3(false);
    assert_eq!(ollama_v3.status, OperationStatus::Complete);
    assert_eq!(ollama_v3.format.format_type, "ai_models");
    assert_eq!(ollama_v3.format.extension, None);
    assert_eq!(ollama_v3.format.extension_mismatch, None);

    let disguised = write_file(&dir, "not_really_text.txt", &v3_bytes);
    let disguised_v3 = inspect(&disguised, &InspectOptions::default()).to_v3(false);
    assert_eq!(disguised_v3.format.format_type, "ai_models");
    assert_eq!(disguised_v3.format.extension_mismatch, Some(true));

    // 4. 150,000-token GGUF vocab array skipped without retaining token strings.
    let tokens: Vec<String> = (0..150_000).map(|i| format!("TOK_{i}")).collect();
    let vocab_bytes = build_gguf(
        3,
        false,
        &[
            GgufKv::Str("general.architecture", "llama"),
            GgufKv::StrArray("tokenizer.ggml.tokens", tokens),
        ],
        &[("w", &[4], 0, 16)],
    );
    let vocab_path = write_file(&dir, "vocab150k.gguf", &vocab_bytes);
    let vocab_report = inspect(&vocab_path, &InspectOptions::default());
    let vocab_v3 = vocab_report.to_v3(false);
    assert_eq!(vocab_v3.status, OperationStatus::Complete);
    assert_eq!(
        vocab_v3.structure.model.as_ref().unwrap().vocab_size,
        Some(150_000)
    );
    let serialized = serde_json::to_string(&vocab_v3).unwrap();
    assert!(!serialized.contains("TOK_42"));

    // 5. Split GGUF shards (`split.no = 0`, `split.count = 2` -> published 1-based `index = 1`).
    let shard_dir = dir.join("split-model");
    let shard1_bytes = build_gguf(
        3,
        false,
        &[
            GgufKv::Str("general.architecture", "llama"),
            GgufKv::U32("split.no", 0),
            GgufKv::U32("split.count", 2),
        ],
        &[("w1", &[8], 0, 32)],
    );
    let shard2_bytes = build_gguf(
        3,
        false,
        &[
            GgufKv::Str("general.architecture", "llama"),
            GgufKv::U32("split.no", 1),
            GgufKv::U32("split.count", 2),
        ],
        &[("w2", &[8], 0, 32)],
    );
    let shard1 = write_file(&shard_dir, "demo-00001-of-00002.gguf", &shard1_bytes);
    let _shard2 = write_file(&shard_dir, "demo-00002-of-00002.gguf", &shard2_bytes);

    let split_v3 = inspect(&shard1, &InspectOptions::default()).to_v3(false);
    assert_eq!(split_v3.status, OperationStatus::Complete);
    assert_eq!(split_v3.structure.counts.get("shards"), Some(&2));
    let split_model = split_v3.structure.model.as_ref().unwrap();
    assert_eq!(
        split_model
            .shard
            .as_ref()
            .map(|s| (s.index, s.count, s.complete)),
        Some((1, 2, true))
    );
    assert_eq!(
        split_model.package_bytes,
        Some((shard1_bytes.len() + shard2_bytes.len()) as u64)
    );

    let no_comp_v3 = inspect(
        &shard1,
        &InspectOptions {
            allow_companions: false,
            ..InspectOptions::default()
        },
    )
    .to_v3(false);
    let no_comp_model = no_comp_v3.structure.model.as_ref().unwrap();
    assert_eq!(
        no_comp_model.shard.as_ref().map(|s| s.complete),
        Some(false)
    );
    assert_eq!(no_comp_model.package_bytes, None);
    assert!(no_comp_model.companion_files.is_empty());

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies Safetensors standalone, sharded + `index.json` + `README.md` frontmatter (no prose
/// leak), AWQ/GPTQ packed-quant parameter unpacking, ambiguous 3-bit omission, HF 1-hop snapshot
/// symlink vs. 2-hop Xet rejection, `allow_companions: false`, and shared `DirCompanionCache`
/// (`V-MAI-02`, `V-MAI-04`, `V-MAI-05`).
///
/// Accepts no parameters. Panics if Safetensors parsing, companion precedence, cache sharing,
/// HF symlink confinement, or packed parameter accounting fails.
#[test]
fn safetensors_sharded_packed_quant_readme_hf_symlinks_and_cache_end_to_end() {
    let dir = scratch_dir("safetensors");

    // 1. Standalone BF16 Safetensors.
    let bf16_header = r#"{"__metadata__":{"modelspec.title":"Tiny BF16","license":"mit"},"weight":{"dtype":"BF16","shape":[8,16],"data_offsets":[0,256]}}"#;
    let bf16_bytes = build_safetensors(bf16_header, 256);
    let standalone = write_file(&dir, "standalone.safetensors", &bf16_bytes);
    let st_v3 = inspect(&standalone, &InspectOptions::default()).to_v3(false);
    assert_eq!(st_v3.status, OperationStatus::Complete);
    assert_eq!(st_v3.format.format_type, "ai_models");
    assert_eq!(
        st_v3.format.mime.as_deref(),
        Some("application/x-safetensors")
    );
    assert_eq!(st_v3.description.title.as_deref(), Some("Tiny BF16"));
    let st_model = st_v3.structure.model.as_ref().unwrap();
    assert_eq!(st_model.parameter_count, Some(128));
    assert_eq!(st_model.quantization.as_deref(), Some("BF16"));
    assert_eq!(st_model.license.as_deref(), Some("mit"));
    assert_eq!(st_model.package_bytes, Some(bf16_bytes.len() as u64));

    // 2. Sharded Safetensors + config.json + README.md + model.safetensors.index.json + shared cache.
    let repo_dir = dir
        .join("models--acme--demo-llm")
        .join("snapshots")
        .join("rev42");
    let blobs_dir = dir.join("models--acme--demo-llm").join("blobs");
    fs::create_dir_all(&repo_dir).unwrap();
    fs::create_dir_all(&blobs_dir).unwrap();

    let s1_header = r#"{"layer0.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]}}"#;
    let s2_header = r#"{"layer1.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]}}"#;
    let s1_bytes = build_safetensors(s1_header, 64);
    let s2_bytes = build_safetensors(s2_header, 64);

    let config_json = r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936,"max_position_embeddings":40960}"#;
    let readme_md = "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3-8B\npipeline_tag: text-generation\ntags:\n  - reasoning\n---\n# Secret Model Card\nSENTINEL_README_PROSE_NEVER_LEAK\n";
    let index_json = r#"{"metadata":{"total_size":128},"weight_map":{"layer0.weight":"model-00001-of-00002.safetensors","layer1.weight":"model-00002-of-00002.safetensors"}}"#;

    write_file(&blobs_dir, "blob_s1", &s1_bytes);
    write_file(&blobs_dir, "blob_s2", &s2_bytes);
    write_file(&blobs_dir, "blob_cfg", config_json.as_bytes());
    write_file(&blobs_dir, "blob_readme", readme_md.as_bytes());
    write_file(&blobs_dir, "blob_idx", index_json.as_bytes());

    let s1_path = repo_dir.join("model-00001-of-00002.safetensors");
    let s2_path = repo_dir.join("model-00002-of-00002.safetensors");
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink("../../blobs/blob_s1", &s1_path).unwrap();
        symlink("../../blobs/blob_s2", &s2_path).unwrap();
        symlink("../../blobs/blob_cfg", repo_dir.join("config.json")).unwrap();
        symlink("../../blobs/blob_readme", repo_dir.join("README.md")).unwrap();
        symlink(
            "../../blobs/blob_idx",
            repo_dir.join("model.safetensors.index.json"),
        )
        .unwrap();
    }
    #[cfg(not(unix))]
    {
        fs::write(&s1_path, &s1_bytes).unwrap();
        fs::write(&s2_path, &s2_bytes).unwrap();
        fs::write(repo_dir.join("config.json"), config_json).unwrap();
        fs::write(repo_dir.join("README.md"), readme_md).unwrap();
        fs::write(repo_dir.join("model.safetensors.index.json"), index_json).unwrap();
    }

    let shared_cache = Arc::new(DirCompanionCache::new());
    let shared_opts = InspectOptions {
        allow_companions: true,
        companion_cache: Some(Arc::clone(&shared_cache)),
        ..InspectOptions::default()
    };

    let rep1 = inspect(&s1_path, &shared_opts);
    let opened_after_first = shared_cache.files_opened();
    let rep2 = inspect(&s2_path, &shared_opts);
    assert_eq!(
        shared_cache.files_opened(),
        opened_after_first,
        "second shard in same directory must reuse cached companions without re-opening them"
    );
    assert!(shared_cache.cache_hits() > 0);

    let v3_1 = rep1.to_v3(true);
    assert_eq!(v3_1.status, OperationStatus::Complete);
    assert_eq!(v3_1.file.path, s1_path.to_string_lossy());
    assert_eq!(v3_1.file.name, "model-00001-of-00002.safetensors");
    let m1 = v3_1.structure.model.as_ref().unwrap();
    assert_eq!(m1.architecture.as_deref(), Some("qwen3"));
    assert_eq!(m1.task.as_deref(), Some("text_generation"));
    assert_eq!(m1.vocab_size, Some(151_936));
    assert_eq!(m1.context_length, Some(40_960));
    assert_eq!(m1.license.as_deref(), Some("apache-2.0"));
    assert_eq!(m1.base_model.as_deref(), Some("Qwen/Qwen3-8B"));
    assert_eq!(
        m1.huggingface_repo.as_deref(),
        Some("https://huggingface.co/acme/demo-llm")
    );
    assert!(m1.capabilities.contains(&"reasoning".to_owned()));
    assert_eq!(
        m1.shard.as_ref().map(|s| (s.index, s.count, s.complete)),
        Some((1, 2, true))
    );
    assert_eq!(
        m1.package_bytes,
        Some((s1_bytes.len() + s2_bytes.len()) as u64)
    );
    assert!(m1.companion_files.contains(&"config.json".to_owned()));
    assert!(m1.companion_files.contains(&"README.md".to_owned()));
    assert!(
        m1.companion_files
            .contains(&"model.safetensors.index.json".to_owned())
    );

    let json_1 = serde_json::to_string(&v3_1).unwrap();
    let md_1 = summary_markdown(&rep1, true);
    let txt_1 = summary_text(&rep1, true);
    for rendered in [&json_1, &md_1, &txt_1] {
        assert!(!rendered.contains("SENTINEL_README_PROSE_NEVER_LEAK"));
    }

    let v3_2 = rep2.to_v3(false);
    assert_eq!(
        v3_2.structure
            .model
            .as_ref()
            .and_then(|m| m.shard.as_ref())
            .map(|s| (s.index, s.count, s.complete)),
        Some((2, 2, true))
    );

    // 3. `allow_companions: false` opens zero companions while retaining HF path hint.
    let fresh_cache = Arc::new(DirCompanionCache::new());
    let no_comp_rep = inspect(
        &s1_path,
        &InspectOptions {
            allow_companions: false,
            companion_cache: Some(Arc::clone(&fresh_cache)),
            ..InspectOptions::default()
        },
    )
    .to_v3(false);
    assert_eq!(fresh_cache.files_opened(), 0);
    let ncm = no_comp_rep.structure.model.as_ref().unwrap();
    assert!(ncm.companion_files.is_empty());
    assert_eq!(
        ncm.huggingface_repo.as_deref(),
        Some("https://huggingface.co/acme/demo-llm")
    );
    assert_eq!(ncm.shard.as_ref().map(|s| s.complete), Some(false));
    assert_eq!(ncm.package_bytes, None);

    // 4. 2-hop external Xet symlink inside HF blobs/ MUST be rejected!
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let xet_dir = dir.join("xet");
        fs::create_dir_all(&xet_dir).unwrap();
        write_file(&xet_dir, "external_blob", &s1_bytes);
        symlink("../../xet/external_blob", blobs_dir.join("xet_hop")).unwrap();
        let xet_leaf = repo_dir.join("xet.safetensors");
        symlink("../../blobs/xet_hop", &xet_leaf).unwrap();
        let xet_v3 = inspect(&xet_leaf, &InspectOptions::default()).to_v3(false);
        assert_eq!(xet_v3.status, OperationStatus::Failed);
        assert!(
            xet_v3
                .diagnostics
                .iter()
                .any(|d| d.code == "input_symlink_rejected")
        );
    }

    // 5. Packed 4-bit AWQ & GPTQ parameter unpacking vs. ambiguous 3-bit omission.
    let awq_dir = dir.join("awq4");
    let awq_header = concat!(
        r#"{"layer.qweight":{"dtype":"I32","shape":[16,4],"data_offsets":[0,256]},"#,
        r#""layer.scales":{"dtype":"F16","shape":[1,32],"data_offsets":[256,320]},"#,
        r#""layer.qzeros":{"dtype":"I32","shape":[1,4],"data_offsets":[320,336]},"#,
        r#""norm.weight":{"dtype":"F16","shape":[32],"data_offsets":[336,400]}}"#
    );
    let awq_path = write_file(
        &awq_dir,
        "model.safetensors",
        &build_safetensors(awq_header, 400),
    );
    write_file(
        &awq_dir,
        "config.json",
        br#"{"model_type":"llama","quantization_config":{"quant_method":"awq","bits":4,"group_size":128}}"#,
    );
    let awq_v3 = inspect(&awq_path, &InspectOptions::default()).to_v3(true);
    assert_eq!(awq_v3.status, OperationStatus::Complete);
    let awq_model = awq_v3.structure.model.as_ref().unwrap();
    // AWQ 4-bit: qweight [16, 4] I32 -> 16 * (4 * 8) = 512 logical params + 32 norm = 544!
    assert_eq!(awq_model.parameter_count, Some(544));
    assert_eq!(awq_model.quantization.as_deref(), Some("AWQ_INT4"));
    assert!(awq_model.capabilities.contains(&"quantized".to_owned()));

    let gptq_dir = dir.join("gptq4");
    let gptq_header = concat!(
        r#"{"layer.qweight":{"dtype":"I32","shape":[2,32],"data_offsets":[0,256]},"#,
        r#""layer.g_idx":{"dtype":"I32","shape":[16],"data_offsets":[256,320]},"#,
        r#""layer.scales":{"dtype":"F16","shape":[1,32],"data_offsets":[320,384]},"#,
        r#""layer.qzeros":{"dtype":"I32","shape":[1,4],"data_offsets":[384,400]},"#,
        r#""norm.weight":{"dtype":"F16","shape":[16],"data_offsets":[400,432]}}"#
    );
    let gptq_path = write_file(
        &gptq_dir,
        "model.safetensors",
        &build_safetensors(gptq_header, 432),
    );
    write_file(
        &gptq_dir,
        "config.json",
        br#"{"model_type":"llama","quantization_config":{"quant_method":"gptq","bits":4,"group_size":128}}"#,
    );
    let gptq_v3 = inspect(&gptq_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(gptq_v3.status, OperationStatus::Complete);
    // GPTQ 4-bit: qweight [2, 32] I32 with g_idx [16] -> 16 * 32 = 512 logical params + 16 norm = 528!
    assert_eq!(
        gptq_v3.structure.model.as_ref().unwrap().parameter_count,
        Some(528)
    );
    assert_eq!(
        gptq_v3
            .structure
            .model
            .as_ref()
            .unwrap()
            .quantization
            .as_deref(),
        Some("GPTQ_INT4")
    );

    // Ambiguous 3-bit packed layout must omit parameter_count (`None`).
    let bit3_dir = dir.join("gptq3");
    let bit3_path = write_file(
        &bit3_dir,
        "model.safetensors",
        &build_safetensors(gptq_header, 432),
    );
    write_file(
        &bit3_dir,
        "config.json",
        br#"{"model_type":"llama","quantization_config":{"quant_method":"gptq","bits":3,"group_size":128}}"#,
    );
    let bit3_v3 = inspect(&bit3_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(bit3_v3.status, OperationStatus::Complete);
    assert_eq!(
        bit3_v3.structure.model.as_ref().unwrap().parameter_count,
        None
    );

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies self-contained ONNX, external `.onnx_data` present/missing, `com.microsoft::MatMulNBits`
/// logical `K * N` accounting, and malformed ONNX failure handling (`V-MAI-06`).
///
/// Accepts no parameters. Panics if ONNX graph inspection, external-weight validation,
/// `MatMulNBits` parameter counts, or malformed-file rejection fails.
#[test]
fn onnx_self_contained_external_data_matmul_nbits_and_malformed_end_to_end() {
    let dir = scratch_dir("onnx");

    // 1. Self-contained ONNX with embedded raw_data weight, reordered initializer, trailing output & opset.
    let mut tensor_w = Vec::new();
    pb_varint_field(&mut tensor_w, 1, 4); // dims = [4, 8]
    pb_varint_field(&mut tensor_w, 1, 8);
    pb_varint_field(&mut tensor_w, 2, 1); // FLOAT
    pb_bytes_field(&mut tensor_w, 8, b"w"); // name = "w"
    pb_bytes_field(&mut tensor_w, 9, &[0u8; 128]); // raw_data (128 bytes)

    let mut node = Vec::new();
    pb_bytes_field(&mut node, 1, b"x");
    pb_bytes_field(&mut node, 1, b"w");
    pb_bytes_field(&mut node, 2, b"y");
    pb_bytes_field(&mut node, 4, b"MatMul");

    let mut graph = Vec::new();
    pb_bytes_field(&mut graph, 2, b"demo_graph");
    // Input includes both real input `x` and initializer `w` BEFORE initializer is declared!
    pb_bytes_field(&mut graph, 11, &pb_value_info("x", 1, &[1, 4]));
    pb_bytes_field(&mut graph, 11, &pb_value_info("w", 1, &[4, 8]));
    pb_bytes_field(&mut graph, 1, &node);
    pb_bytes_field(&mut graph, 5, &tensor_w);
    pb_bytes_field(&mut graph, 12, &pb_value_info("y", 1, &[1, 8]));

    let mut opset = Vec::new();
    pb_varint_field(&mut opset, 2, 17);

    let mut model_bytes = Vec::new();
    pb_varint_field(&mut model_bytes, 1, 10); // ir_version = 10
    pb_bytes_field(&mut model_bytes, 2, b"pytorch");
    pb_bytes_field(&mut model_bytes, 3, b"2.6");
    pb_bytes_field(&mut model_bytes, 7, &graph);
    pb_bytes_field(&mut model_bytes, 8, &opset);

    let onnx_path = write_file(&dir, "self_contained.onnx", &model_bytes);
    let onnx_v3 = inspect(&onnx_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(onnx_v3.status, OperationStatus::Complete);
    assert_eq!(onnx_v3.format.format_type, "ai_models");
    assert_eq!(onnx_v3.format.mime.as_deref(), Some("application/x-onnx"));
    assert_eq!(onnx_v3.description.title.as_deref(), Some("demo_graph"));
    assert_eq!(
        onnx_v3
            .description
            .software
            .as_ref()
            .and_then(|s| s.producer.as_deref()),
        Some("pytorch 2.6")
    );
    let om = onnx_v3.structure.model.as_ref().unwrap();
    assert_eq!(om.format, "onnx");
    assert_eq!(om.format_version.as_deref(), Some("ir_v10"));
    assert_eq!(om.parameter_count, Some(32));
    let osum = om.onnx.as_ref().unwrap();
    assert_eq!(osum.node_count, Some(1));
    assert_eq!(osum.initializer_count, Some(1));
    assert!(!osum.external_weights);
    assert_eq!(osum.inputs.len(), 1);
    assert_eq!(osum.inputs[0].name, "x");
    assert_eq!(osum.outputs.len(), 1);
    assert_eq!(osum.outputs[0].name, "y");

    // 2. External `.onnx_data` present vs. missing.
    let ext_dir = dir.join("ext-onnx");
    let mut ext_tensor = Vec::new();
    pb_varint_field(&mut ext_tensor, 1, 16);
    pb_varint_field(&mut ext_tensor, 2, 1);
    pb_bytes_field(&mut ext_tensor, 8, b"ext_w");
    pb_bytes_field(&mut ext_tensor, 13, &pb_kv("location", "model.onnx_data"));
    pb_bytes_field(&mut ext_tensor, 13, &pb_kv("offset", "0"));
    pb_bytes_field(&mut ext_tensor, 13, &pb_kv("length", "64"));
    pb_varint_field(&mut ext_tensor, 14, 1); // EXTERNAL

    let mut ext_graph = Vec::new();
    pb_bytes_field(&mut ext_graph, 5, &ext_tensor);
    let mut ext_model = Vec::new();
    pb_varint_field(&mut ext_model, 1, 10);
    pb_bytes_field(&mut ext_model, 7, &ext_graph);
    pb_bytes_field(&mut ext_model, 8, &opset);

    let ext_onnx_path = write_file(&ext_dir, "model.onnx", &ext_model);
    let sidecar_path = write_file(&ext_dir, "model.onnx_data", &[0u8; 64]);

    let ok_ext = inspect(&ext_onnx_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(ok_ext.status, OperationStatus::Complete);
    let ok_om = ok_ext.structure.model.as_ref().unwrap();
    assert!(ok_om.onnx.as_ref().unwrap().external_weights);
    assert_eq!(ok_om.package_bytes, Some((ext_model.len() + 64) as u64));

    fs::remove_file(&sidecar_path).unwrap();
    let missing_ext = inspect(&ext_onnx_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(missing_ext.status, OperationStatus::Partial);
    assert!(
        missing_ext
            .diagnostics
            .iter()
            .any(|d| d.code == "model_external_weights_missing")
    );
    assert_eq!(
        missing_ext.structure.model.as_ref().unwrap().package_bytes,
        None
    );

    // 3. `com.microsoft::MatMulNBits` logical `K * N` parameter accounting.
    let mut q_weight = Vec::new();
    pb_varint_field(&mut q_weight, 1, 64); // N=64
    pb_varint_field(&mut q_weight, 1, 2); // n_blocks_per_col=2
    pb_varint_field(&mut q_weight, 1, 16); // blob_size=16 -> raw 2048 U8
    pb_varint_field(&mut q_weight, 2, 2); // UINT8
    pb_bytes_field(&mut q_weight, 8, b"q_w");
    pb_bytes_field(&mut q_weight, 9, &[0u8; 2048]);

    let mut q_scales = Vec::new();
    pb_varint_field(&mut q_scales, 1, 128);
    pb_varint_field(&mut q_scales, 2, 1);
    pb_bytes_field(&mut q_scales, 8, b"q_s");
    pb_bytes_field(&mut q_scales, 9, &[0u8; 512]);

    let make_int_attr = |name: &str, v: u64| {
        let mut a = Vec::new();
        pb_bytes_field(&mut a, 1, name.as_bytes());
        pb_varint_field(&mut a, 3, v); // i
        pb_varint_field(&mut a, 20, 2); // INT
        a
    };
    let mut nbits_node = Vec::new();
    pb_bytes_field(&mut nbits_node, 1, b"x");
    pb_bytes_field(&mut nbits_node, 1, b"q_w");
    pb_bytes_field(&mut nbits_node, 1, b"q_s");
    pb_bytes_field(&mut nbits_node, 2, b"y");
    pb_bytes_field(&mut nbits_node, 4, b"MatMulNBits");
    pb_bytes_field(&mut nbits_node, 7, b"com.microsoft");
    pb_bytes_field(&mut nbits_node, 5, &make_int_attr("K", 64));
    pb_bytes_field(&mut nbits_node, 5, &make_int_attr("N", 64));
    pb_bytes_field(&mut nbits_node, 5, &make_int_attr("bits", 4));
    pb_bytes_field(&mut nbits_node, 5, &make_int_attr("block_size", 32));

    let mut ms_opset = Vec::new();
    pb_bytes_field(&mut ms_opset, 1, b"com.microsoft");
    pb_varint_field(&mut ms_opset, 2, 1);

    let mut nbits_graph = Vec::new();
    pb_bytes_field(&mut nbits_graph, 1, &nbits_node);
    pb_bytes_field(&mut nbits_graph, 5, &q_weight);
    pb_bytes_field(&mut nbits_graph, 5, &q_scales);

    let mut nbits_model = Vec::new();
    pb_varint_field(&mut nbits_model, 1, 10);
    pb_bytes_field(&mut nbits_model, 7, &nbits_graph);
    pb_bytes_field(&mut nbits_model, 8, &opset);
    pb_bytes_field(&mut nbits_model, 8, &ms_opset);

    let nbits_path = write_file(&dir, "matmul_nbits.onnx", &nbits_model);
    let nbits_v3 = inspect(&nbits_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(nbits_v3.status, OperationStatus::Complete);
    let nbits_m = nbits_v3.structure.model.as_ref().unwrap();
    assert_eq!(nbits_m.parameter_count, Some(64 * 64));
    assert!(nbits_m.capabilities.contains(&"quantized".to_owned()));

    // 4. Malformed `.onnx` fails closed on both `inspect` and `extract` (`V-MAI-01`).
    let corrupt_onnx = write_file(&dir, "corrupt.onnx", &[0x08, 0x0A]);
    let corrupt_rep = inspect(&corrupt_onnx, &InspectOptions::default()).to_v3(false);
    assert_eq!(corrupt_rep.status, OperationStatus::Failed);
    assert!(
        corrupt_rep
            .diagnostics
            .iter()
            .any(|d| d.code == "model_header_malformed")
    );
    let corrupt_ext = extract(&corrupt_onnx, &ExtractOptions::default());
    assert_eq!(corrupt_ext.status, OperationStatus::Failed);

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies Arrow IPC File (<=5 batches, >5 batches, 5 batches + 1 dict), Arrow IPC Stream
/// (`DictionaryBatch` skipped), Feather v1, and malformed Arrow failure (`V-MAI-07`).
///
/// Accepts no parameters. Panics if tabular shape profiling, counts, cap diagnostics,
/// or malformed Arrow rejection fails.
#[test]
fn arrow_ipc_file_stream_and_feather_v1_profile_end_to_end() {
    let dir = scratch_dir("arrow");
    let cols = [("id", 2u8), ("label", 5u8)];

    // 1. Arrow IPC File with 3 batches (<= 5): exact rows & record_batches.
    let arrow3 = write_file(
        &dir,
        "three.arrow",
        &build_arrow_ipc_file(&cols, &[], &[(10, 64), (20, 64), (15, 64)]),
    );
    let a3_v3 = inspect(&arrow3, &InspectOptions::default()).to_v3(false);
    assert_eq!(a3_v3.status, OperationStatus::Complete);
    assert_eq!(a3_v3.format.format_type, "tabular_data");
    assert_eq!(a3_v3.readiness.extractable, "identification_only");
    assert_eq!(a3_v3.structure.counts.get("columns"), Some(&2));
    assert_eq!(a3_v3.structure.counts.get("record_batches"), Some(&3));
    assert_eq!(a3_v3.structure.counts.get("rows"), Some(&45));
    match a3_v3.structure.shape.as_ref().expect("shape present") {
        ShapeProfile::Table { table, truncated } => {
            assert!(!truncated);
            assert_eq!(table.column_count, 2);
            assert_eq!(table.rows, Some(45));
            assert_eq!(table.columns[0].canonical_type, CanonicalType::Integer);
            assert_eq!(table.columns[1].canonical_type, CanonicalType::String);
        }
        other => panic!("expected Table shape, got {other:?}"),
    }

    // 2. Arrow IPC File with 8 batches (> 5): exact columns & record_batches, rows omitted, partial + cap diag.
    let batches_8: Vec<(i64, usize)> = (0..8).map(|_| (10, 32)).collect();
    let arrow8 = write_file(
        &dir,
        "eight.arrow",
        &build_arrow_ipc_file(&cols, &[], &batches_8),
    );
    let a8_v3 = inspect(&arrow8, &InspectOptions::default()).to_v3(false);
    assert_eq!(a8_v3.status, OperationStatus::Partial);
    assert_eq!(a8_v3.structure.counts.get("columns"), Some(&2));
    assert_eq!(a8_v3.structure.counts.get("record_batches"), Some(&8));
    assert_eq!(a8_v3.structure.counts.get("rows"), None);
    assert!(
        a8_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "shape_scan_cap_exceeded")
    );

    // 3. Arrow IPC File with 5 batches + 1 dictionary block: exact rows within 8-seek budget!
    let batches_5: Vec<(i64, usize)> = (0..5).map(|_| (7, 32)).collect();
    let arrow5d = write_file(
        &dir,
        "five_plus_dict.arrow",
        &build_arrow_ipc_file(&cols, &[(0, 4, 32)], &batches_5),
    );
    let a5d_v3 = inspect(&arrow5d, &InspectOptions::default()).to_v3(false);
    assert_eq!(a5d_v3.status, OperationStatus::Complete);
    assert_eq!(a5d_v3.structure.counts.get("record_batches"), Some(&5));
    assert_eq!(a5d_v3.structure.counts.get("rows"), Some(&35));

    // 4. Arrow IPC Stream with DictionaryBatch + 2 RecordBatches: DictionaryBatch skipped in count.
    let stream_path = write_file(
        &dir,
        "events.arrows",
        &build_arrow_ipc_stream(&cols, &[(0, 5, 32)], &[(12, 64), (8, 64)]),
    );
    let st_v3 = inspect(&stream_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(st_v3.status, OperationStatus::Complete);
    assert_eq!(st_v3.format.format_type, "tabular_data");
    assert_eq!(
        st_v3.format.mime.as_deref(),
        Some("application/vnd.apache.arrow.stream")
    );
    assert_eq!(st_v3.structure.counts.get("columns"), Some(&2));
    assert_eq!(st_v3.structure.counts.get("record_batches"), Some(&2));
    assert_eq!(st_v3.structure.counts.get("rows"), Some(&20));

    // 5. Feather v1 (`FEA1`): exact columns & CTable.num_rows.
    let feather_path = write_file(
        &dir,
        "legacy.feather",
        &build_feather_v1(123, &[("id", 4), ("name", 11)]),
    );
    let f_v3 = inspect(&feather_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(f_v3.status, OperationStatus::Complete);
    assert_eq!(f_v3.format.format_type, "tabular_data");
    assert_eq!(
        f_v3.format.mime.as_deref(),
        Some("application/vnd.apache.arrow.feather")
    );
    assert_eq!(f_v3.structure.counts.get("columns"), Some(&2));
    assert_eq!(f_v3.structure.counts.get("rows"), Some(&123));

    // 6. Malformed Arrow IPC File footer fails closed with `arrow_footer_malformed` on `inspect` and `extract` (`V-MAI-01`).
    let corrupt_arrow = write_file(&dir, "bad.arrow", b"ARROW1\0\0broken-no-trailer");
    let bad_v3 = inspect(&corrupt_arrow, &InspectOptions::default()).to_v3(false);
    assert_eq!(bad_v3.status, OperationStatus::Failed);
    assert!(
        bad_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "arrow_footer_malformed"),
        "expected arrow_footer_malformed, got {:?}",
        bad_v3.diagnostics
    );
    assert_eq!(
        extract(&corrupt_arrow, &ExtractOptions::default()).status,
        OperationStatus::Failed
    );

    // 7. Arrow IPC File declaring footer > 4 MiB fails closed with `metadata_cap_exceeded`.
    let mut oversized_footer_arrow = Vec::new();
    oversized_footer_arrow.extend_from_slice(b"ARROW1\0\0");
    oversized_footer_arrow.extend_from_slice(&[0u8; 64]);
    oversized_footer_arrow.extend_from_slice(&((5u32 << 20).to_le_bytes()));
    oversized_footer_arrow.extend_from_slice(b"ARROW1");
    let oversized_path = write_file(&dir, "oversized_footer.arrow", &oversized_footer_arrow);
    let oversized_v3 = inspect(&oversized_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(oversized_v3.status, OperationStatus::Failed);
    assert!(
        oversized_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded"),
        "expected metadata_cap_exceeded, got {:?}",
        oversized_v3.diagnostics
    );

    // 8. Corrupt Feather v1 footer fails closed with `arrow_footer_malformed`.
    let corrupt_feather = write_file(&dir, "bad.feather", b"FEA1\x01\x02\x03\x04bad-trailer");
    let bad_f_v3 = inspect(&corrupt_feather, &InspectOptions::default()).to_v3(false);
    assert_eq!(bad_f_v3.status, OperationStatus::Failed);
    assert!(
        bad_f_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "arrow_footer_malformed"),
        "expected arrow_footer_malformed for corrupt Feather v1, got {:?}",
        bad_f_v3.diagnostics
    );

    // 9. Corrupt Arrow IPC Stream (valid schema followed by truncated batch message) fails closed with `arrow_ipc_malformed`.
    let mut corrupt_stream = Vec::new();
    let schema_msg = build_arrow_schema_message(&cols);
    corrupt_stream.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    corrupt_stream.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
    corrupt_stream.extend_from_slice(&schema_msg);
    // Truncated continuation + message claiming 64 bytes when only 8 remain.
    corrupt_stream.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    corrupt_stream.extend_from_slice(&64u32.to_le_bytes());
    corrupt_stream.extend_from_slice(&[0xAB; 8]);
    let corrupt_stream_path = write_file(&dir, "corrupt.arrows", &corrupt_stream);
    let bad_st_v3 = inspect(&corrupt_stream_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(bad_st_v3.status, OperationStatus::Failed);
    assert!(
        bad_st_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "arrow_ipc_malformed"),
        "expected arrow_ipc_malformed for corrupt IPC stream, got {:?}",
        bad_st_v3.diagnostics
    );

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies 24-type taxonomy parity across ALL 23 pre-existing non-model `format.type` families
/// (`structure.model` omitted, exact v3 schema keys preserved) and `extract` returning
/// `status = unsupported` across all 6 new inspect-only formats (`V-MAI-01`).
///
/// Accepts no parameters. Panics if `ALL_FORMAT_TYPES` diverges from the 23 legacy families plus
/// `"ai_models"`, if any of the 23 non-model families emits `structure.model` or wrong
/// `format.type`, or if `extract` fails to stop early as `Unsupported`.
#[test]
fn non_model_v3_parity_and_extract_unsupported_across_all_new_formats() {
    use std::collections::BTreeSet;

    const LEGACY_23_TYPES: [&str; 23] = [
        "pdf",
        "office_docs",
        "presentations",
        "spreadsheets",
        "text",
        "tabular_data",
        "structured_data",
        "images",
        "vector_graphics",
        "ebooks",
        "comics",
        "audio",
        "video",
        "archives",
        "source_code",
        "web",
        "databases",
        "personal_info",
        "subtitles",
        "fonts",
        "3d_cad",
        "applications",
        "other",
    ];
    assert_eq!(ALL_FORMAT_TYPES.len(), 25);
    assert!(ALL_FORMAT_TYPES.contains(&"ai_models"));
    assert!(ALL_FORMAT_TYPES.contains(&"geospatial"));
    let all_set: BTreeSet<&str> = ALL_FORMAT_TYPES.iter().copied().collect();
    let expected_set: BTreeSet<&str> = LEGACY_23_TYPES
        .iter()
        .copied()
        .chain(["ai_models", "geospatial"])
        .collect();
    assert_eq!(all_set, expected_set);

    let dir = scratch_dir("parity");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");

    // Minimal valid 44-byte RIFF/WAVE header (`audio`).
    let mut wav_bytes = Vec::with_capacity(44);
    wav_bytes.extend_from_slice(b"RIFF");
    wav_bytes.extend_from_slice(&36u32.to_le_bytes());
    wav_bytes.extend_from_slice(b"WAVEfmt ");
    wav_bytes.extend_from_slice(&16u32.to_le_bytes());
    wav_bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav_bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav_bytes.extend_from_slice(&16_000u32.to_le_bytes());
    wav_bytes.extend_from_slice(&32_000u32.to_le_bytes());
    wav_bytes.extend_from_slice(&2u16.to_le_bytes());
    wav_bytes.extend_from_slice(&16u16.to_le_bytes());
    wav_bytes.extend_from_slice(b"data");
    wav_bytes.extend_from_slice(&0u32.to_le_bytes());

    // Minimal ISO BMFF MP4 header (`video`).
    let mp4_bytes: &[u8] = &[
        0, 0, 0, 24, b'f', b't', b'y', b'p', b'i', b's', b'o', b'm', 0, 0, 2, 0, b'i', b's', b'o',
        b'm', b'm', b'p', b'4', b'1',
    ];

    // Minimal valid 1-page SQLite 3 database (`databases`, 4096 bytes with empty leaf table b-tree).
    let mut sqlite_bytes = vec![0u8; 4096];
    sqlite_bytes[0..16].copy_from_slice(b"SQLite format 3\0");
    sqlite_bytes[16..18].copy_from_slice(&4096u16.to_be_bytes());
    sqlite_bytes[18] = 1;
    sqlite_bytes[19] = 1;
    sqlite_bytes[21] = 64;
    sqlite_bytes[22] = 32;
    sqlite_bytes[23] = 32;
    sqlite_bytes[28..32].copy_from_slice(&1u32.to_be_bytes());
    sqlite_bytes[44..48].copy_from_slice(&4u32.to_be_bytes());
    sqlite_bytes[56..60].copy_from_slice(&1u32.to_be_bytes());
    sqlite_bytes[100] = 0x0d; // leaf table B-tree page

    // Minimal ELF header (`applications`).
    let mut elf_bytes = vec![0u8; 64];
    elf_bytes[0..4].copy_from_slice(b"\x7fELF");
    elf_bytes[4] = 2; // 64-bit
    elf_bytes[5] = 1; // little-endian
    elf_bytes[6] = 1; // ELF version 1

    let representative_non_model_cases: Vec<(&str, PathBuf)> = vec![
        ("pdf", fixtures.join("native.pdf")),
        ("office_docs", fixtures.join("notes.docx")),
        ("presentations", fixtures.join("deck.pptx")),
        ("spreadsheets", fixtures.join("grid.xlsx")),
        ("text", write_file(&dir, "plain.txt", b"hello\nworld\n")),
        ("tabular_data", write_file(&dir, "rows.csv", b"a,b\n1,2\n")),
        (
            "structured_data",
            write_file(&dir, "obj.json", br#"{"key":1}"#),
        ),
        ("images", fixtures.join("image.png")),
        (
            "vector_graphics",
            write_file(
                &dir,
                "vec.svg",
                b"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10\" height=\"10\"></svg>",
            ),
        ),
        ("ebooks", fixtures.join("native.epub")),
        ("comics", fixtures.join("pages.cbz")),
        ("audio", write_file(&dir, "clip.wav", &wav_bytes)),
        ("video", write_file(&dir, "clip.mp4", mp4_bytes)),
        ("archives", fixtures.join("listing.zip")),
        (
            "source_code",
            write_file(&dir, "main.rs", b"fn main() {}\n"),
        ),
        (
            "web",
            write_file(
                &dir,
                "page.html",
                b"<!doctype html><html><body>hi</body></html>",
            ),
        ),
        ("databases", write_file(&dir, "app.sqlite", &sqlite_bytes)),
        (
            "personal_info",
            write_file(
                &dir,
                "card.vcf",
                b"BEGIN:VCARD\nVERSION:3.0\nFN:Ada\nEND:VCARD\n",
            ),
        ),
        (
            "subtitles",
            write_file(&dir, "caps.srt", b"1\n00:00:00,000 --> 00:00:01,000\nHi\n"),
        ),
        (
            "fonts",
            write_file(&dir, "font.otf", b"OTTO\x00\x01\x00\x00\x00\x00\x00\x00"),
        ),
        (
            "3d_cad",
            write_file(&dir, "mesh.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"),
        ),
        ("applications", write_file(&dir, "prog.elf", &elf_bytes)),
        (
            "other",
            write_file(&dir, "opaque.bin", b"\x13\x37\xCA\xFE\xBA\xBE\x00\x01"),
        ),
    ];

    let mut covered_types = BTreeSet::new();
    for (expected_type, sample_path) in &representative_non_model_cases {
        let report = inspect(sample_path, &InspectOptions::default());
        let v3 = report.to_v3(false);
        let json = serde_json::to_value(&v3).expect("serialize v3");
        assert_eq!(json["schema_version"], 3, "type={expected_type}");
        assert_eq!(json["kind"], "inspect", "type={expected_type}");
        assert_eq!(
            v3.format.format_type,
            *expected_type,
            "fixture {} classified as {} instead of {expected_type}",
            sample_path.display(),
            v3.format.format_type
        );
        assert!(
            json["structure"].get("model").is_none(),
            "non-model family {expected_type} must omit structure.model: {json}"
        );
        assert!(json.get("file").is_some(), "type={expected_type}");
        assert!(json.get("status").is_some(), "type={expected_type}");
        assert!(json.get("format").is_some(), "type={expected_type}");
        assert!(json.get("description").is_some(), "type={expected_type}");
        assert!(json.get("readiness").is_some(), "type={expected_type}");
        assert!(json.get("structure").is_some(), "type={expected_type}");
        assert!(
            json.get("provenance").is_none(),
            "non-verbose omits provenance"
        );
        let obj = json.as_object().expect("v3 report is JSON object");
        for key in obj.keys() {
            assert!(
                matches!(
                    key.as_str(),
                    "schema_version"
                        | "kind"
                        | "status"
                        | "file"
                        | "format"
                        | "description"
                        | "structure"
                        | "readiness"
                        | "diagnostics"
                        | "artifacts"
                ),
                "unexpected v3 top-level key {key:?} for {expected_type}"
            );
        }
        covered_types.insert(*expected_type);
    }
    let expected_legacy_set: BTreeSet<&str> = LEGACY_23_TYPES.iter().copied().collect();
    assert_eq!(
        covered_types, expected_legacy_set,
        "all 23 legacy format.type families must be exercised"
    );

    // Valid fixtures across all 6 new formats stop early in `extract` with `Unsupported`.
    let gguf = write_file(
        &dir,
        "m.gguf",
        &build_gguf(
            3,
            false,
            &[GgufKv::Str("general.architecture", "llama")],
            &[("w", &[4], 0, 16)],
        ),
    );
    let st = write_file(
        &dir,
        "m.safetensors",
        &build_safetensors(
            r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            16,
        ),
    );
    let mut opset = Vec::new();
    pb_varint_field(&mut opset, 2, 17);
    let mut onnx_bytes = Vec::new();
    pb_varint_field(&mut onnx_bytes, 1, 10);
    pb_bytes_field(&mut onnx_bytes, 8, &opset);
    let onnx = write_file(&dir, "m.onnx", &onnx_bytes);
    let arrow = write_file(
        &dir,
        "d.arrow",
        &build_arrow_ipc_file(&[("x", 2)], &[], &[(5, 16)]),
    );
    let arrows = write_file(
        &dir,
        "d.arrows",
        &build_arrow_ipc_stream(&[("x", 2)], &[], &[(5, 16)]),
    );
    let feather = write_file(&dir, "d.feather", &build_feather_v1(5, &[("x", 4)]));

    for path in [&gguf, &st, &onnx, &arrow, &arrows, &feather] {
        let extracted = extract(path, &ExtractOptions::default());
        assert_eq!(
            extracted.status,
            OperationStatus::Unsupported,
            "expected Unsupported for {}",
            path.display()
        );
        assert_eq!(extracted.selection.omitted, OmissionStatus::Unsupported);
        assert!(extracted.content.units.is_empty());
        assert_eq!(
            extracted.metadata.extraction_support,
            SupportStatus::IdentificationOnly
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies byte-first detection of a modern `0xFFFFFFFF` Arrow IPC Stream disguised as `.onnx`
/// (with a 5 MiB batch body > 4 MiB scan cap) classifies as `tabular_data` / `arrow.stream` with
/// `extension_mismatch: true` and `0` batch body bytes read, while genuine `.onnx` files still
/// inspect cleanly as `ai_models`.
///
/// Accepts no parameters. Panics if `.onnx` suppresses Tier A-4 Arrow detection, omits
/// `extension_mismatch`, reads batch bodies, or breaks genuine `.onnx` classification.
#[test]
fn arrow_ipc_stream_named_onnx_detects_byte_first_while_real_onnx_stays_ai_models() {
    let dir = scratch_dir("arrow-disguised-onnx");
    let cols = [("id", 2u8), ("label", 5u8)];
    // 5 MiB batch body exceeds ARROW_MAX_SCAN_BYTES (4 MiB), proving 0 batch body bytes are read.
    let stream_bytes = build_arrow_ipc_stream(&cols, &[], &[(40, 5 << 20), (10, 64)]);
    let disguised_onnx = write_file(&dir, "disguised.onnx", &stream_bytes);

    let report = inspect(&disguised_onnx, &InspectOptions::default());
    let v3 = report.to_v3(false);
    assert_eq!(v3.status, OperationStatus::Complete);
    assert_eq!(v3.format.format_type, "tabular_data");
    assert_eq!(
        v3.format.mime.as_deref(),
        Some("application/vnd.apache.arrow.stream")
    );
    assert_eq!(v3.format.extension.as_deref(), Some("onnx"));
    assert_eq!(v3.format.extension_mismatch, Some(true));
    assert_eq!(v3.readiness.extractable, "identification_only");
    assert!(v3.structure.model.is_none());
    assert_eq!(v3.structure.counts.get("columns"), Some(&2));
    assert_eq!(v3.structure.counts.get("record_batches"), Some(&2));
    assert_eq!(v3.structure.counts.get("rows"), Some(&50));
    assert_eq!(
        extract(&disguised_onnx, &ExtractOptions::default()).status,
        OperationStatus::Unsupported
    );

    // Genuine `.onnx` continues to classify and inspect cleanly as `ai_models`.
    let mut opset = Vec::new();
    pb_varint_field(&mut opset, 2, 17);
    let mut onnx_bytes = Vec::new();
    pb_varint_field(&mut onnx_bytes, 1, 10);
    pb_bytes_field(&mut onnx_bytes, 8, &opset);
    let real_onnx = write_file(&dir, "real.onnx", &onnx_bytes);
    let real_v3 = inspect(&real_onnx, &InspectOptions::default()).to_v3(false);
    assert_eq!(real_v3.status, OperationStatus::Complete);
    assert_eq!(real_v3.format.format_type, "ai_models");
    assert_eq!(real_v3.format.mime.as_deref(), Some("application/x-onnx"));
    assert_eq!(real_v3.format.extension_mismatch, None);
    assert!(real_v3.structure.model.is_some());

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies legacy pre-0.15 length-prefixed `.arrows` and `.ipc` stream detection and dispatch
/// end-to-end while skipping batch bodies exceeding the 4 MiB metadata scan cap (`V-MAI-07`).
///
/// Accepts no parameters. Constructs a legacy stream containing a 5 MiB garbage batch body
/// (larger than `ARROW_MAX_SCAN_BYTES` = 4 MiB) so any read into the batch body would exhaust
/// the scan budget. Panics if detection, dispatch, column/row/batch counts, or status fail.
#[test]
fn legacy_arrow_ipc_stream_detects_and_skips_oversized_batch_bodies() {
    let dir = scratch_dir("legacy-arrow-stream");
    let cols = [("user_id", 2u8), ("event_name", 5u8)];
    // 5 MiB body exceeds ARROW_MAX_SCAN_BYTES (4 MiB), proving 0 batch body bytes are read
    // during detection and shape profiling.
    let legacy_bytes =
        build_legacy_arrow_ipc_stream(&cols, &[(0, 4, 64)], &[(100, 5 << 20), (50, 128)]);

    for filename in ["legacy_events.arrows", "legacy_events.ipc"] {
        let path = write_file(&dir, filename, &legacy_bytes);
        let report = inspect(&path, &InspectOptions::default());
        let v3 = report.to_v3(false);
        assert_eq!(v3.status, OperationStatus::Complete, "{filename}");
        assert_eq!(v3.format.format_type, "tabular_data", "{filename}");
        assert_eq!(
            v3.format.mime.as_deref(),
            Some("application/vnd.apache.arrow.stream"),
            "{filename}"
        );
        assert_eq!(
            v3.readiness.extractable, "identification_only",
            "{filename}"
        );
        assert_eq!(v3.structure.counts.get("columns"), Some(&2), "{filename}");
        assert_eq!(
            v3.structure.counts.get("record_batches"),
            Some(&2),
            "{filename}"
        );
        assert_eq!(v3.structure.counts.get("rows"), Some(&150), "{filename}");
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies packed bitsandbytes Safetensors checkpoints omit `parameter_count` and retain the
/// `quantized` capability both with and without companion `config.json`.
///
/// Accepts no parameters. Panics if raw packed `U8` storage + `*.absmax` / `*.quant_state.*`
/// bookkeeping is misreported as logical `parameter_count` or if `quantized` is missing.
#[test]
fn safetensors_bitsandbytes_omits_parameter_count_and_preserves_quantized_capability() {
    let dir = scratch_dir("st-bnb");
    let st_header = r#"{
        "model.layers.0.self_attn.q_proj.weight":{"dtype":"U8","shape":[512,1],"data_offsets":[0,512]},
        "model.layers.0.self_attn.q_proj.weight.absmax":{"dtype":"F32","shape":[8],"data_offsets":[512,544]},
        "model.layers.0.self_attn.q_proj.weight.quant_state.bitsandbytes__nf4":{"dtype":"U8","shape":[16],"data_offsets":[544,560]}
    }"#;
    let st_bytes = build_safetensors(st_header, 560);

    // 1. With bitsandbytes config.json companion.
    let with_cfg_dir = dir.join("with_cfg");
    let st_path = write_file(&with_cfg_dir, "model.safetensors", &st_bytes);
    write_file(
        &with_cfg_dir,
        "config.json",
        br#"{"architectures":["LlamaForCausalLM"],"quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true}}"#,
    );
    let r_cfg = inspect(&st_path, &InspectOptions::default());
    let m_cfg = r_cfg.metadata.model.as_ref().expect("model metadata");
    assert_eq!(
        m_cfg.parameter_count, None,
        "bitsandbytes packed storage + quant_state must never report raw element count as parameter_count"
    );
    assert!(!m_cfg.sources.contains_key("parameter_count"));
    assert!(m_cfg.capabilities.iter().any(|c| c == "quantized"));

    // 2. Without config.json (header-only auxiliary tensors still trigger fail-closed omission).
    let no_cfg_dir = dir.join("no_cfg");
    let st_only = write_file(&no_cfg_dir, "model.safetensors", &st_bytes);
    let r_only = inspect(&st_only, &InspectOptions::default());
    let m_only = r_only.metadata.model.as_ref().expect("model metadata");
    assert_eq!(m_only.parameter_count, None);
    assert!(!m_only.sources.contains_key("parameter_count"));
    assert!(m_only.capabilities.iter().any(|c| c == "quantized"));

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies source-precedence ordering (`binary_header > sibling_config > readme_frontmatter`)
/// prevents weaker README or sibling facts from overwriting or polluting stronger `task` and
/// `modalities` facts.
///
/// Accepts no parameters. Panics if `README.md` `pipeline_tag: text-to-image` overwrites or
/// unions `image` into a causal-LM `config.json` or GGUF `binary_header` model.
#[test]
fn model_taxonomy_precedence_preserves_binary_header_and_sibling_config_over_readme() {
    let dir = scratch_dir("precedence");

    // 1. Safetensors: sibling `config.json` (Qwen3ForCausalLM) beats `README.md` (text-to-image).
    let st_dir = dir.join("st_conflict");
    let st_path = write_file(
        &st_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[16,8],"data_offsets":[0,256]}}"#,
            256,
        ),
    );
    write_file(
        &st_dir,
        "config.json",
        br#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","max_position_embeddings":32768}"#,
    );
    write_file(
        &st_dir,
        "README.md",
        b"---\npipeline_tag: text-to-image\nlicense: apache-2.0\n---\n# Conflicting card\n",
    );
    let st_report = inspect(&st_path, &InspectOptions::default());
    let st_model = st_report.metadata.model.as_ref().expect("model metadata");
    assert_eq!(st_model.task.as_deref(), Some("text_generation"));
    let st_mod = st_model.modalities.as_ref().expect("modalities");
    assert_eq!(st_mod.inputs, vec!["text"]);
    assert_eq!(st_mod.outputs, vec!["text"]);
    assert_eq!(
        st_model.sources.get("task"),
        Some(&ModelFactSource::SiblingConfig)
    );
    assert_eq!(
        st_model.sources.get("modalities"),
        Some(&ModelFactSource::SiblingConfig)
    );

    // 2. GGUF: `binary_header` (qwen3) beats conflicting `config.json` (CLIPModel) AND `README.md` (text-to-image).
    let gguf_dir = dir.join("gguf_conflict");
    let gguf_path = write_file(
        &gguf_dir,
        "qwen3.gguf",
        &build_gguf(
            3,
            false,
            &[GgufKv::Str("general.architecture", "qwen3")],
            &[("tok_embd.weight", &[8, 4], 0, 128)],
        ),
    );
    write_file(
        &gguf_dir,
        "config.json",
        br#"{"architectures":["CLIPModel"],"model_type":"clip"}"#,
    );
    write_file(
        &gguf_dir,
        "README.md",
        b"---\npipeline_tag: text-to-image\n---\n",
    );
    let gguf_report = inspect(&gguf_path, &InspectOptions::default());
    let gguf_model = gguf_report.metadata.model.as_ref().expect("model metadata");
    assert_eq!(gguf_model.task.as_deref(), Some("text_generation"));
    let gguf_mod = gguf_model.modalities.as_ref().expect("modalities");
    assert_eq!(gguf_mod.inputs, vec!["text"]);
    assert_eq!(gguf_mod.outputs, vec!["text"]);
    assert_eq!(
        gguf_model.sources.get("task"),
        Some(&ModelFactSource::BinaryHeader)
    );
    assert_eq!(
        gguf_model.sources.get("modalities"),
        Some(&ModelFactSource::BinaryHeader)
    );

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies `summary_markdown` and `summary_text` escape hostile newlines, control characters,
/// Markdown links/headings, and HTML tags across source paths, description metadata, Model fields,
/// Arrow column names, and diagnostic messages.
///
/// Accepts no parameters. Panics if any injected heading line, raw link, raw HTML tag, or
/// unescaped control character leaks into rendered summary output.
#[test]
fn render_summary_escapes_hostile_markdown_html_and_newlines_across_all_fields() {
    let dir = scratch_dir("summary-escape");

    // 1. Hostile GGUF metadata + hostile filename.
    let hostile_gguf = write_file(
        &dir,
        "evil_[link](https://bad.test)_<tag>.gguf",
        &build_gguf(
            3,
            false,
            &[
                GgufKv::Str("general.architecture", "llama"),
                GgufKv::Str(
                    "general.name",
                    "EvilModel\n## Injected Heading [click](https://evil.test) <script>alert(1)</script>",
                ),
                GgufKv::Str("general.author", "Author\r\n*bold* `code`"),
                GgufKv::Str("general.quantized_by", "Prod|Cell\x07"),
            ],
            &[("blk.0.weight", &[4], 0, 16)],
        ),
    );
    let g_report = inspect(&hostile_gguf, &InspectOptions::default());
    let g_md = summary_markdown(&g_report, true);
    let g_txt = summary_text(&g_report, true);

    assert!(!g_md.contains("\n## Injected Heading"));
    assert!(!g_txt.contains("\n## Injected Heading"));
    assert!(!g_md.contains("[click](https://evil.test)"));
    assert!(!g_md.contains("<script>"));
    assert!(!g_md.contains("[link](https://bad.test)"));
    assert!(!g_md.contains("<tag>"));
    assert!(g_md.contains(r"\[click\]\(https://evil.test\)"));
    assert!(g_md.contains(r"\<script\>"));
    assert!(!g_md.contains('\x07') && !g_txt.contains('\x07'));

    // 2. Hostile Arrow column names + hostile filename.
    let hostile_cols = [
        (
            "col\n## FakeSection [x](https://evil.test) <img src=x>",
            5u8,
        ),
        ("normal_id", 2u8),
    ];
    let hostile_arrow = write_file(
        &dir,
        "table_[bad](https://x).arrow",
        &build_arrow_ipc_file(&hostile_cols, &[], &[(3, 16)]),
    );
    let a_report = inspect(&hostile_arrow, &InspectOptions::default());
    let a_md = summary_markdown(&a_report, true);
    let a_txt = summary_text(&a_report, true);

    assert!(!a_md.contains("\n## FakeSection"));
    assert!(!a_txt.contains("\n## FakeSection"));
    assert!(!a_md.contains("[x](https://evil.test)"));
    assert!(!a_md.contains("<img src=x>"));
    assert!(a_md.contains(r"\[x\]\(https://evil.test\)"));
    assert!(a_md.contains(r"\<img src=x\>"));

    // 3. Hostile diagnostic path/message (corrupt Arrow with hostile filename).
    let hostile_bad = write_file(
        &dir,
        "corrupt_[evil](https://x)_<svg>.arrow",
        b"ARROW1\0\0broken",
    );
    let b_report = inspect(&hostile_bad, &InspectOptions::default());
    let b_md = summary_markdown(&b_report, true);
    assert!(!b_md.contains("[evil](https://x)"));
    assert!(!b_md.contains("<svg>"));

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies `Inspector::inspect_pinned_source` aborts before hashing (`source_changed_before_hash`),
/// withholds digest, and skips model/companion parsing when an admitted Hugging Face snapshot leaf
/// symlink is retargeted to another repo-local blob sharing the exact same inode (hardlink swap).
///
/// Accepts no parameters. Panics if same-inode symlink retargeting goes undetected, if any bytes
/// are hashed, or if any digest or model structure survives the swap.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn hf_snapshot_pinned_source_detects_same_inode_symlink_retargeting() {
    use std::os::unix::fs::{MetadataExt, symlink};

    let dir = scratch_dir("hf-same-inode-swap");
    let repo = dir.join("models--org--swaptest");
    let blobs = repo.join("blobs");
    let rev = repo.join("snapshots").join("rev123");
    fs::create_dir_all(&blobs).expect("blobs dir");
    fs::create_dir_all(&rev).expect("rev dir");

    let blob_a_name = "a".repeat(64);
    let blob_b_name = "b".repeat(64);
    let blob_a = write_file(
        &blobs,
        &blob_a_name,
        &build_safetensors(
            r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            16,
        ),
    );
    let blob_b = blobs.join(&blob_b_name);
    fs::hard_link(&blob_a, &blob_b).expect("hardlink same inode");
    assert_eq!(
        fs::metadata(&blob_a).unwrap().ino(),
        fs::metadata(&blob_b).unwrap().ino()
    );

    let snap_link = rev.join("model.safetensors");
    symlink(format!("../../blobs/{blob_a_name}"), &snap_link).expect("initial symlink");

    // Admit through the single-walk descriptor API used by inventory.
    let rev_dir_fd = fs::File::open(&rev).expect("open rev dir");
    let expected_mnt = glassbox_inspect::hashing::fd_mount_id(&rev_dir_fd);
    let expected_dev = Some(rev_dir_fd.metadata().expect("rev meta").dev());
    let pinned = glassbox_inspect::hashing::open_admitted_hf_snapshot_leaf(
        &rev_dir_fd,
        &rev,
        std::ffi::OsStr::new("model.safetensors"),
        expected_mnt,
        expected_dev,
    )
    .expect("open_admitted_hf_snapshot_leaf ok")
    .expect("snapshot leaf admitted");

    // Retarget the symlink to blob_b (same inode!) before inspecting the pinned source.
    fs::remove_file(&snap_link).expect("remove initial symlink");
    symlink(format!("../../blobs/{blob_b_name}"), &snap_link).expect("retargeted symlink");

    let mut inspector = Inspector::default();
    let report = inspector.inspect_pinned_source(pinned, &InspectOptions::default());
    assert_eq!(report.metadata.status, OperationStatus::Failed);
    assert_eq!(
        report.metadata.identity.consistency,
        ConsistencyStatus::SourceChanged
    );
    assert!(
        report.metadata.digest.digest.is_none(),
        "digest must be withheld when raw HF snapshot symlink target changed"
    );
    assert_eq!(
        report.metadata.digest.bytes_hashed.value,
        Some(0),
        "hashing must abort before reading bytes when HF symlink retargeted"
    );
    assert!(
        report.metadata.model.is_none(),
        "model/companion parsing must not run after source_changed_before_hash"
    );
    assert!(
        report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "source_changed_before_hash"),
        "expected source_changed_before_hash, got {:?}",
        report.metadata.diagnostics
    );

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies `Inspector::inspect_pinned_source` routes legacy formats (such as PDF and JSON)
/// strictly through the pinned file descriptor, and aborts BEFORE hashing or parsing when the
/// logical pathname on disk is replaced after admission (`source_changed_before_hash`).
///
/// Accepts no parameters. Tests both clean pinned inspection and post-admission replacement of a
/// minimal valid PDF and JSON file. Panics if replacement contents are parsed, if `bytes_hashed`
/// is non-zero, or if `source_changed_before_hash` is absent.
#[test]
fn pinned_source_never_reopens_replaced_pathname_for_legacy_formats() {
    let dir = scratch_dir("pinned-legacy-no-reopen");

    // Minimal valid 1-page PDF fixture.
    let mut pdf_bytes = Vec::new();
    pdf_bytes.extend_from_slice(b"%PDF-1.4\n");
    let o1 = pdf_bytes.len();
    pdf_bytes.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let o2 = pdf_bytes.len();
    pdf_bytes.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    let o3 = pdf_bytes.len();
    pdf_bytes.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    let xref = pdf_bytes.len();
    pdf_bytes.extend_from_slice(
        format!(
            "xref\n0 4\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n{o3:010} 00000 n \n\
             trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );

    // 1. Clean pinned inspection of PDF and JSON succeeds through descriptor-only readers.
    let clean_pdf = write_file(&dir, "clean.pdf", &pdf_bytes);
    let clean_pdf_src = glassbox_inspect::hashing::PinnedInspectSource::from_admitted_file(
        clean_pdf.clone(),
        fs::File::open(&clean_pdf).expect("open clean pdf"),
    )
    .expect("pin clean pdf");
    let mut inspector = Inspector::default();
    let clean_pdf_report =
        inspector.inspect_pinned_source(clean_pdf_src, &InspectOptions::default());
    assert_eq!(clean_pdf_report.metadata.status, OperationStatus::Complete);
    assert_eq!(
        clean_pdf_report.metadata.format.detected_mime.as_deref(),
        Some("application/pdf")
    );
    assert!(clean_pdf_report.metadata.pdf.is_some());

    let clean_json = write_file(&dir, "clean.json", br#"{"alpha":1,"beta":"ok"}"#);
    let clean_json_src = glassbox_inspect::hashing::PinnedInspectSource::from_admitted_file(
        clean_json.clone(),
        fs::File::open(&clean_json).expect("open clean json"),
    )
    .expect("pin clean json");
    let clean_json_report =
        inspector.inspect_pinned_source(clean_json_src, &InspectOptions::default());
    assert_eq!(clean_json_report.metadata.status, OperationStatus::Complete);
    assert!(clean_json_report.metadata.shape.is_some());

    // 2. Replace the pathname AFTER descriptor admission on both PDF and JSON:
    // `inspect_pinned_source` must abort BEFORE hashing (`bytes_hashed == 0`) and NEVER parse
    // the replacement file's contents.
    for (filename, original_bytes, replacement_bytes) in [
        (
            "swapped.pdf",
            pdf_bytes.as_slice(),
            b"{\"replacement\":\"should_never_be_read\"}".as_slice(),
        ),
        (
            "swapped.json",
            br#"{"original":true}"#.as_slice(),
            br#"{"evil_replacement":999,"extra_key":1}"#.as_slice(),
        ),
    ] {
        let path = write_file(&dir, filename, original_bytes);
        let pinned = glassbox_inspect::hashing::PinnedInspectSource::from_admitted_file(
            path.clone(),
            fs::File::open(&path).expect("open admitted file"),
        )
        .expect("pin admitted file");

        // Atomically replace `path` with a distinct inode & content after admission.
        let replacement_tmp = write_file(&dir, &format!("{filename}.tmp"), replacement_bytes);
        fs::rename(&replacement_tmp, &path).expect("replace path");

        let report = inspector.inspect_pinned_source(pinned, &InspectOptions::default());
        assert_eq!(
            report.metadata.status,
            OperationStatus::Failed,
            "{filename}"
        );
        assert_eq!(
            report.metadata.identity.consistency,
            ConsistencyStatus::SourceChanged,
            "{filename}"
        );
        assert!(report.metadata.digest.digest.is_none(), "{filename}");
        assert_eq!(
            report.metadata.digest.bytes_hashed.value,
            Some(0),
            "must abort before hashing replacement bytes for {filename}"
        );
        assert!(
            report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "source_changed_before_hash"),
            "expected source_changed_before_hash for {filename}, got {:?}",
            report.metadata.diagnostics
        );
        assert!(
            report.metadata.shape.is_none()
                && report.metadata.counts.is_empty()
                && report.metadata.pdf.is_none(),
            "zero detection or parsing may occur after source_changed_before_hash for {filename}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies `model_type`-only `config.json` taxonomy precedence over conflicting `README.md`,
/// native per-element FP8 `parameter_count` retention, and `quantize_config.json` exclusion.
///
/// Accepts no parameters. Panics if `model_type`-only `config.json` loses to `README.md`, if
/// native per-element FP8 drops its exact parameter count, or if `quantize_config.json` is read.
#[test]
fn safetensors_model_type_only_precedence_native_fp8_and_quantize_config_ignored() {
    let dir = scratch_dir("st-taxonomy-fp8");

    // 1. `config.json` with ONLY `{"model_type": "qwen3"}` beats conflicting `README.md` (`text-to-image`).
    let mt_dir = dir.join("model_type_only");
    let mt_path = write_file(
        &mt_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[16,8],"data_offsets":[0,256]}}"#,
            256,
        ),
    );
    write_file(&mt_dir, "config.json", br#"{"model_type":"qwen3"}"#);
    write_file(
        &mt_dir,
        "README.md",
        b"---\npipeline_tag: text-to-image\n---\n# Conflicting card\n",
    );
    let mt_report = inspect(&mt_path, &InspectOptions::default());
    let mt_model = mt_report.metadata.model.as_ref().expect("model metadata");
    assert_eq!(mt_model.architecture.as_deref(), Some("qwen3"));
    assert_eq!(mt_model.task.as_deref(), Some("text_generation"));
    let mt_mod = mt_model.modalities.as_ref().expect("modalities");
    assert_eq!(mt_mod.inputs, vec!["text"]);
    assert_eq!(mt_mod.outputs, vec!["text"]);
    assert_eq!(
        mt_model.sources.get("task"),
        Some(&ModelFactSource::SiblingConfig)
    );
    assert_eq!(
        mt_model.sources.get("modalities"),
        Some(&ModelFactSource::SiblingConfig)
    );

    // 2. Native per-element FP8 (`F8_E4M3`, zero quant aux tensors) + `config.json` `quant_method: "fp8"`
    // retains its exact checked `parameter_count`.
    let fp8_dir = dir.join("native_fp8");
    let fp8_path = write_file(
        &fp8_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{"model.layers.0.mlp.weight":{"dtype":"F8_E4M3","shape":[32,16],"data_offsets":[0,512]}}"#,
            512,
        ),
    );
    write_file(
        &fp8_dir,
        "config.json",
        br#"{"architectures":["LlamaForCausalLM"],"quantization_config":{"quant_method":"fp8"}}"#,
    );
    let fp8_report = inspect(&fp8_path, &InspectOptions::default());
    let fp8_model = fp8_report.metadata.model.as_ref().expect("model metadata");
    assert_eq!(
        fp8_model.parameter_count,
        Some(512),
        "native per-element FP8 must retain exact checked parameter_count"
    );
    assert!(fp8_model.capabilities.iter().any(|c| c == "quantized"));

    // 3. `quantize_config.json` on disk is strictly ignored (absent from `companion_files` and
    // must not alter `parameter_count`).
    let qcfg_dir = dir.join("ignore_quantize_config");
    let qcfg_path = write_file(
        &qcfg_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{"layer.weight":{"dtype":"F32","shape":[10,4],"data_offsets":[0,160]}}"#,
            160,
        ),
    );
    write_file(
        &qcfg_dir,
        "quantize_config.json",
        br#"{"bits":4,"quant_method":"gptq","group_size":128}"#,
    );
    let qcfg_report = inspect(&qcfg_path, &InspectOptions::default());
    let qcfg_model = qcfg_report.metadata.model.as_ref().expect("model metadata");
    assert!(
        !qcfg_model
            .companion_files
            .iter()
            .any(|name| name == "quantize_config.json"),
        "quantize_config.json must be ignored: {:?}",
        qcfg_model.companion_files
    );
    assert_eq!(qcfg_model.parameter_count, Some(40));

    // 4. Unquantized F32 checkpoint with learned `layer.0.scale` and `layer.0.zeros` tensors and
    // NO `quantization_config` retains exact `parameter_count` and has NO `"quantized"` capability.
    let f32_scale_dir = dir.join("f32_learned_scale");
    let f32_scale_path = write_file(
        &f32_scale_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{
                "layer.0.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[0,512]},
                "layer.0.scale":{"dtype":"F32","shape":[16],"data_offsets":[512,576]},
                "layer.0.zeros":{"dtype":"F32","shape":[16],"data_offsets":[576,640]}
            }"#,
            640,
        ),
    );
    let f32_scale_report = inspect(&f32_scale_path, &InspectOptions::default());
    let f32_scale_model = f32_scale_report
        .metadata
        .model
        .as_ref()
        .expect("model metadata");
    assert_eq!(
        f32_scale_model.parameter_count,
        Some(160),
        "ordinary F32 model with learned scale/zeros must retain exact parameter_count"
    );
    assert!(
        !f32_scale_model
            .capabilities
            .iter()
            .any(|c| c == "quantized"),
        "ordinary F32 model with learned scale/zeros must not be tagged quantized: {:?}",
        f32_scale_model.capabilities
    );

    // 5. Same unquantized F32 checkpoint with learned `layer.0.scale` and `layer.0.zeros` PLUS
    // sibling `config.json` containing `{"torch_dtype": "float32"}` MUST still retain exact
    // `parameter_count == Some(160)`, report precision `F32`, and omit `"quantized"`.
    let f32_cfg_dir = dir.join("f32_learned_scale_with_torch_dtype");
    let f32_cfg_path = write_file(
        &f32_cfg_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{
                "layer.0.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[0,512]},
                "layer.0.scale":{"dtype":"F32","shape":[16],"data_offsets":[512,576]},
                "layer.0.zeros":{"dtype":"F32","shape":[16],"data_offsets":[576,640]}
            }"#,
            640,
        ),
    );
    write_file(&f32_cfg_dir, "config.json", br#"{"torch_dtype":"float32"}"#);
    let f32_cfg_report = inspect(&f32_cfg_path, &InspectOptions::default());
    let f32_cfg_model = f32_cfg_report
        .metadata
        .model
        .as_ref()
        .expect("model metadata");
    assert_eq!(
        f32_cfg_model.parameter_count,
        Some(160),
        "plain torch_dtype=float32 must not trigger quantization omission on learned scale/zeros"
    );
    assert_eq!(f32_cfg_model.quantization.as_deref(), Some("F32"));
    assert!(
        !f32_cfg_model.capabilities.iter().any(|c| c == "quantized"),
        "plain torch_dtype=float32 must not add quantized capability: {:?}",
        f32_cfg_model.capabilities
    );

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies reference-writer legacy pre-0.15 Arrow IPC streams where `(4 + legacy_len) % 8 == 0`
/// (`legacy_len % 8 == 4`) are detected and profiled end-to-end across `.arrows` and `.ipc`
/// while skipping a 5 MiB batch body exceeding the 4 MiB scan budget (`V-MAI-07`).
///
/// Accepts no parameters. Panics if `legacy_len % 8 == 4` streams fail detection, dispatch, or
/// exact column/batch/row accounting.
#[test]
fn reference_writer_legacy_arrow_ipc_stream_4_mod_8_end_to_end() {
    let dir = scratch_dir("legacy-arrow-4mod8");
    let cols = [("row_id", 2u8), ("payload_label", 5u8)];

    let mut bytes = Vec::new();
    let mut schema_msg = build_arrow_schema_message(&cols);
    // Reference pre-0.15 Arrow IPC writers pad (4-byte length + metadata) to an 8-byte boundary,
    // producing `metadata_len % 8 == 4`.
    schema_msg.extend_from_slice(&[0u8; 4]);
    assert_eq!(schema_msg.len() % 8, 4);
    assert_eq!((4 + schema_msg.len()) % 8, 0);
    bytes.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&schema_msg);

    let mut dict_msg = build_arrow_dict_batch_message(0, 6, 64);
    dict_msg.extend_from_slice(&[0u8; 4]);
    assert_eq!(dict_msg.len() % 8, 4);
    bytes.extend_from_slice(&(dict_msg.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&dict_msg);
    bytes.resize(bytes.len() + 64, 0xAA);

    // 5 MiB batch body exceeds ARROW_MAX_SCAN_BYTES (4 MiB), proving 0 batch body bytes are read.
    for &(rows, body_len) in &[(75i64, 5usize << 20), (25i64, 128usize)] {
        let mut rb_msg = build_arrow_record_batch_message(rows, body_len as i64);
        rb_msg.extend_from_slice(&[0u8; 4]);
        assert_eq!(rb_msg.len() % 8, 4);
        bytes.extend_from_slice(&(rb_msg.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&rb_msg);
        bytes.resize(bytes.len() + body_len, 0xBB);
    }
    bytes.extend_from_slice(&0u32.to_le_bytes());

    for filename in ["ref_legacy.arrows", "ref_legacy.ipc"] {
        let path = write_file(&dir, filename, &bytes);
        let v3 = inspect(&path, &InspectOptions::default()).to_v3(false);
        assert_eq!(v3.status, OperationStatus::Complete, "{filename}");
        assert_eq!(v3.format.format_type, "tabular_data", "{filename}");
        assert_eq!(
            v3.format.mime.as_deref(),
            Some("application/vnd.apache.arrow.stream"),
            "{filename}"
        );
        assert_eq!(
            v3.readiness.extractable, "identification_only",
            "{filename}"
        );
        assert_eq!(v3.structure.counts.get("columns"), Some(&2), "{filename}");
        assert_eq!(
            v3.structure.counts.get("record_batches"),
            Some(&2),
            "{filename}"
        );
        assert_eq!(v3.structure.counts.get("rows"), Some(&100), "{filename}");
    }

    let _ = fs::remove_dir_all(&dir);
}
