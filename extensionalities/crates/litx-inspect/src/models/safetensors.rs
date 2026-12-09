//! Module: glassbox-inspect pure-Rust Safetensors header reader.
//! File: models/safetensors.rs.
//! Responsibility: Validate the 8-byte little-endian header length, stream-parse the RFC 8259 JSON tensor directory under a unified memory budget without `serde_json` error amplification, enforce contiguous payload coverage and exact sub-byte alignment, and compute honest packed-quantization layout summaries without reading tensor weight payloads.

use crate::models::{
    ModelEmbeddedDescription, ModelFactSource, ModelFormatKind, ModelMetadata, ModelParseResult,
    ModelReadCounters, ModelReaderError,
};
use crate::shape::io::BoundedReader;
use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::{self, Read, Seek};

/// Maximum JSON header byte length accepted for Safetensors inspection (32 MiB).
pub(crate) const SAFETENSORS_MAX_HEADER_BYTES: u64 = 32 << 20;
/// Maximum tensor entries admitted in a single Safetensors header.
pub(crate) const SAFETENSORS_MAX_TENSORS: usize = 262_144;
/// Maximum UTF-8 byte length permitted for any JSON key in a Safetensors header (4 KiB).
pub(crate) const MAX_SAFETENSORS_KEY_BYTES: usize = 4_096;
/// Maximum key/value entries permitted inside the Safetensors `__metadata__` object.
pub(crate) const MAX_METADATA_ENTRIES: usize = 1_024;
/// Combined retained heap budget across key arenas, quantization tables, and span lists (24 MiB).
pub(crate) const MAX_RETAINED_MEMORY_BYTES: usize = 24 << 20;

/// Minimum physical Safetensors file length (`8` length bytes + `2` bytes `{}`).
const SAFETENSORS_MIN_FILE_LEN: u64 = 10;
/// Maximum permitted tensor rank (`shape.len()`) in a Safetensors tensor entry.
const SAFETENSORS_MAX_RANK: usize = 16;
/// Maximum UTF-8 byte length retained for allowlisted `__metadata__` values.
const SAFETENSORS_MAX_META_VALUE_LEN: usize = 256;
/// Maximum UTF-8 byte length retained for `license` / `modelspec.license` values.
const SAFETENSORS_MAX_LICENSE_LEN: usize = 128;
/// Fixed streaming input buffer size for RFC 8259 JSON scanning (32 KiB).
const SAFETENSORS_STREAM_BUF_SIZE: usize = 32 * 1024;

/// Unified retained-memory accounting guard shared by all Safetensors header data structures.
#[derive(Debug, Clone, Copy)]
struct MemoryBudget {
    used: usize,
    max: usize,
}

impl MemoryBudget {
    /// Creates a new memory budget with ceiling `max` bytes.
    ///
    /// Accepts `max` byte limit. Returns a zero-used [`MemoryBudget`]. Performs no I/O.
    fn new(max: usize) -> Self {
        Self { used: 0, max }
    }

    /// Charges `bytes` against the combined budget before growing a heap structure.
    ///
    /// Accepts `&mut self` and `bytes`. Returns `Ok(())` when `used + bytes <= max`, or
    /// `model_header_cap_exceeded` before allocation occurs. Performs no I/O.
    fn charge(&mut self, bytes: usize) -> Result<(), ModelReaderError> {
        let next = self.used.checked_add(bytes).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_cap_exceeded",
                "safetensors retained memory accounting overflowed usize",
            )
        })?;
        if next > self.max {
            return Err(ModelReaderError::fatal(
                "model_header_cap_exceeded",
                format!(
                    "safetensors retained memory budget ({} bytes) exceeded",
                    self.max
                ),
            ));
        }
        self.used = next;
        Ok(())
    }

    /// Releases `bytes` back to the budget when a temporary table is dropped or replaced.
    ///
    /// Accepts `&mut self` and `bytes`. Saturates at zero. Performs no I/O and cannot fail.
    fn release(&mut self, bytes: usize) {
        self.used = self.used.saturating_sub(bytes);
    }
}

/// Bounded per-checkpoint summary of packed quantization layout consistency (zero strings retained).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct PackedWeightLayoutSummary {
    /// True when every `*.qweight` tensor matches exact GPTQ layout (with `g_idx`) for 2-bit packing.
    pub(crate) gptq_2bit_exact: bool,
    /// True when every `*.qweight` tensor matches exact GPTQ layout (with `g_idx`) for 4-bit packing.
    pub(crate) gptq_4bit_exact: bool,
    /// True when every `*.qweight` tensor matches exact GPTQ layout for 8-bit packing.
    pub(crate) gptq_8bit_exact: bool,
    /// True when every `*.qweight` tensor matches exact AWQ layout (with `scales` or `bias`) for 2-bit packing.
    pub(crate) awq_2bit_exact: bool,
    /// True when every `*.qweight` tensor matches exact AWQ layout (with `scales` or `bias`) for 4-bit packing.
    pub(crate) awq_4bit_exact: bool,
    /// True when every `*.qweight` tensor matches exact AWQ layout (with `scales` or `bias`) for 8-bit packing.
    pub(crate) awq_8bit_exact: bool,
    /// Exact verified logical `in_features * out_features` sum across all `qweight` layers per scheme.
    pub(crate) gptq_2bit_logical_qweight_params: Option<u64>,
    pub(crate) gptq_4bit_logical_qweight_params: Option<u64>,
    pub(crate) gptq_8bit_logical_qweight_params: Option<u64>,
    pub(crate) awq_2bit_logical_qweight_params: Option<u64>,
    pub(crate) awq_4bit_logical_qweight_params: Option<u64>,
    pub(crate) awq_8bit_logical_qweight_params: Option<u64>,
    /// True when any packed weight tensor used a non-GPTQ/AWQ suffix (such as `*.weight_packed`).
    pub(crate) has_non_standard_packed: bool,
    /// True when every `*.qweight` tensor had rank-2 shape and an independent dimension witness.
    pub(crate) all_qweights_have_witness: bool,
}

/// Lightweight packed-quantization element breakdown captured without retaining tensor names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct SafetensorsPackedQuantStats {
    /// Checked sum of raw elements across all tensors in this file.
    pub(crate) raw_parameter_count: u64,
    /// Raw total elements across all tensors (`Some(n)` when `tensor_count > 0`, `None` when empty).
    pub(crate) raw_total_elements: Option<u64>,
    /// Sum of elements in `*.qweight` / `*.weight_packed` tensors stored in 32-bit integer dtypes.
    pub(crate) qweight_32bit_elements: u64,
    /// Sum of elements in `*.qweight` / `*.weight_packed` tensors stored in 16-bit integer dtypes.
    pub(crate) qweight_16bit_elements: u64,
    /// Sum of elements in `*.qweight` / `*.weight_packed` tensors stored in 8-bit integer dtypes.
    pub(crate) qweight_8bit_elements: u64,
    /// Sum of elements in `*.qweight` / `*.weight_packed` tensors stored in non-standard dtypes.
    pub(crate) qweight_other_elements: u64,
    /// Sum of elements in quantization bookkeeping tensors (`*.qzeros`, `*.scales`, `*.g_idx`, `*.absmax`, etc.).
    pub(crate) quant_aux_elements: u64,
    /// Sum of elements in regular non-quantized tensors (embeddings, norms, biases, dense weights).
    pub(crate) regular_elements: u64,
    /// Count of `*.qweight` / `*.weight_packed` tensors observed in this file.
    pub(crate) qweight_tensor_count: u64,
    /// True when any tensor has an unambiguous quantization-specific auxiliary name (`.qweight`, `.qzeros`, `.g_idx`, `.absmax`, `.quant_map`, `.quant_state*`, `.weight_packed`, `.weight_scale_inv`, `.weight_zero_point`).
    pub(crate) has_unambiguous_quant_aux_tensors: bool,
    /// True when any tensor has a generic/ambiguous auxiliary name (`.scale`, `.scales`, `.zeros`, `.zero_point`, `.weight_scale`, `.input_scale`, `.[kvqo]_scale`, `.act_scale`, `.weight_shape`).
    pub(crate) has_generic_quant_aux_tensors: bool,
    /// True when any tensor has a quantized dtype (`F4`, `F6_*`, `F8_*`) or integer weight tensor (`U8`/`I8`/`U16`/`I16`/`U32`/`I32` on `.weight`/`.qweight`/`.weight_packed`/`.B`).
    pub(crate) has_quantized_dtype_tensors: bool,
    /// Header-only effective quantization-auxiliary flag (`has_effective_quant_aux_tensors(false)`).
    pub(crate) has_quant_aux_tensors: bool,
    /// True when any tensor has a sub-byte dtype (`F4`/`F6_*`) or integer dtype on a weight tensor.
    pub(crate) has_packed_or_integer_weight_tensors: bool,
    /// True when any quantization auxiliary or packed/integer weight exists outside proven GPTQ/AWQ layers.
    pub(crate) has_non_gptq_awq_quant_tensors: bool,
    /// Verified layout consistency summary and exact per-layer logical sums.
    pub(crate) layout: PackedWeightLayoutSummary,
}

impl SafetensorsPackedQuantStats {
    /// Reports whether quantization-auxiliary tensors are corroborated (unambiguous, or generic paired with quantized evidence).
    ///
    /// Accepts `has_any_quant_config` (`true` when companion manifests declare any quantization
    /// configuration). Returns `true` when unambiguous quantization auxiliaries exist OR when
    /// generic auxiliary names (`.scale`, `.zeros`, etc.) are corroborated by quantized tensor
    /// dtypes, companion quantization config, or `*.qweight` tensors. Ordinary float checkpoints
    /// with learned `.scale`/`.zeros` tensors and no quant evidence return `false`. Performs no I/O.
    pub(crate) fn has_effective_quant_aux_tensors(&self, has_any_quant_config: bool) -> bool {
        self.has_unambiguous_quant_aux_tensors
            || (self.has_generic_quant_aux_tensors
                && (self.has_quantized_dtype_tensors
                    || has_any_quant_config
                    || self.qweight_tensor_count > 0))
    }

    /// Reports whether genuine corroborated quantization evidence exists for `"quantized"` capability tagging.
    ///
    /// Accepts `has_any_quant_config`. Returns `true` when [`Self::has_effective_quant_aux_tensors`]
    /// or [`Self::has_quantized_dtype_tensors`] is `true`. Prevents unquantized float checkpoints
    /// with generic learned `.scale`/`.zeros` parameters from gaining a false `"quantized"` tag.
    /// Performs no I/O and cannot fail.
    pub(crate) fn has_corroborated_quant_evidence(&self, has_any_quant_config: bool) -> bool {
        self.has_effective_quant_aux_tensors(has_any_quant_config)
            || self.has_quantized_dtype_tensors
    }

    /// Computes exact logical parameter count for packed GPTQ/AWQ quantization when independently proven.
    ///
    /// Accepts `quant_bits` (`2`, `4`, or `8`) and `quant_method` (`"gptq"` or `"awq"`,
    /// ASCII case-insensitive) declared by companion `config.json`. Requires independent
    /// unpadded dimension witnesses (`g_idx` for packed GPTQ when `pack_factor > 1`; `scales`
    /// or `bias` for AWQ) on every `*.qweight` layer and zero unaccounted quantization
    /// tensors outside proven GPTQ/AWQ layers so padded or mixed checkpoints never leak
    /// inflated counts. Returns `Some(logical_count)` on exact proof, or `None` otherwise.
    /// Performs no I/O and cannot fail.
    pub(crate) fn compute_logical_parameter_count(
        &self,
        quant_bits: u8,
        quant_method: &str,
    ) -> Option<u64> {
        if self.qweight_tensor_count == 0
            || self.qweight_other_elements > 0
            || self.has_non_gptq_awq_quant_tensors
            || self.layout.has_non_standard_packed
        {
            return None;
        }

        let method = quant_method.trim().to_ascii_lowercase();
        let logical_qweight_params = match (method.as_str(), quant_bits) {
            ("gptq", 2) => self.layout.gptq_2bit_logical_qweight_params,
            ("gptq", 4) => self.layout.gptq_4bit_logical_qweight_params,
            ("gptq", 8) => self.layout.gptq_8bit_logical_qweight_params,
            ("awq", 2) => self.layout.awq_2bit_logical_qweight_params,
            ("awq", 4) => self.layout.awq_4bit_logical_qweight_params,
            ("awq", 8) => self.layout.awq_8bit_logical_qweight_params,
            _ => None,
        }?;

        self.regular_elements.checked_add(logical_qweight_params)
    }

    /// Resolves the honest logical parameter count after companion quantization inspection.
    ///
    /// Accepts an optional `(bits, quant_method)` hint from companion `config.json`,
    /// `has_packed_quant_config` (`true` when companion metadata declares a packed weight
    /// layout such as bitsandbytes, compressed-tensors, GPTQ, AWQ, or Marlin), and
    /// `has_any_quant_config` (`true` when companion metadata declares any quantization scheme,
    /// corroborating generic `.scale`/`.zeros` tensor names). Returns:
    /// - `Some(exact_gptq_or_awq)` when `qweight_tensor_count > 0`, `!has_non_gptq_awq_quant_tensors`,
    ///   and `(bits, method)` proves exact unpadded GPTQ/AWQ dimensions;
    /// - `None` whenever [`Self::has_effective_quant_aux_tensors`] or `has_packed_quant_config`
    ///   is true outside a fully proven GPTQ/AWQ layout;
    /// - `self.raw_total_elements` for unquantized checkpoints (including those with learned
    ///   `.scale`/`.zeros` float parameters) AND native per-element quantized checkpoints
    ///   (`F8_*`, `F4`, `F6_*`, non-packed `I8`/`U8`) with zero corroborated quant auxiliaries
    ///   and `has_packed_quant_config == false` per ADR-003.
    ///
    /// Performs no I/O and cannot fail.
    pub(crate) fn resolve_logical_parameter_count(
        &self,
        quant_hint: Option<(u32, &str)>,
        has_packed_quant_config: bool,
        has_any_quant_config: bool,
    ) -> Option<u64> {
        if self.qweight_tensor_count > 0 && !self.has_non_gptq_awq_quant_tensors {
            let (bits_u32, method) = quant_hint?;
            let bits = u8::try_from(bits_u32).ok()?;
            return self.compute_logical_parameter_count(bits, method);
        }
        if self.has_effective_quant_aux_tensors(has_any_quant_config) || has_packed_quant_config {
            return None;
        }
        self.raw_total_elements
    }
}

/// Detailed Safetensors header parse output pairing canonical [`ModelParseResult`] with quant stats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SafetensorsDetailedParse {
    pub(crate) result: ModelParseResult,
    pub(crate) quant_stats: SafetensorsPackedQuantStats,
}

/// Canonical Safetensors dtype classification with exact bit width and quantization traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SafetensorsDtype {
    label: &'static str,
    bits: u64,
    is_integer_storage: bool,
    is_quantized_dtype: bool,
}

/// Stack-only summary of a tensor's `shape` array (avoiding heap `Vec<u64>` per tensor).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TensorShapeInfo {
    elem_count: u64,
    rank: u8,
    dim0: u64,
    dim1: u64,
}

/// Per-module quantized tensor group observed while streaming Safetensors headers.
#[derive(Debug, Clone, Copy, Default)]
struct PrefixQuantRecord {
    has_qweight: bool,
    qweight_storage_bits: u16,
    qweight_rank: u8,
    qweight_dim0: u64,
    qweight_dim1: u64,
    has_scales: bool,
    scales_rank: u8,
    scales_dim0: u64,
    scales_dim1: u64,
    has_qzeros: bool,
    qzeros_rank: u8,
    qzeros_dim0: u64,
    qzeros_dim1: u64,
    has_g_idx: bool,
    g_idx_rank: u8,
    g_idx_dim0: u64,
    has_bias: bool,
    bias_rank: u8,
    bias_dim0: u64,
}

/// Quantized tensor suffix role and module prefix byte length inside a tensor name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantTensorRole {
    QWeight { prefix_len: u32 },
    WeightPacked,
    Scales { prefix_len: u32 },
    QZeros { prefix_len: u32 },
    GIdx { prefix_len: u32 },
    Bias { prefix_len: u32 },
    UnambiguousOtherAux,
    GenericOtherAux,
    Regular,
}

/// Contiguous byte-arena hash set charging all storage against a shared [`MemoryBudget`].
struct KeyArena {
    bytes: Vec<u8>,
    entries: Vec<(u32, u32)>,
    buckets: Vec<u32>,
    charged_bytes: usize,
    hasher: RandomState,
}

impl KeyArena {
    /// Creates an empty key arena charging its initial bucket allocation to `budget`.
    ///
    /// Accepts `initial_buckets` (minimum 16, rounded up to a power of two) and mutable
    /// `budget`. Returns a fresh [`KeyArena`] or `model_header_cap_exceeded`. Performs no I/O.
    fn new(initial_buckets: usize, budget: &mut MemoryBudget) -> Result<Self, ModelReaderError> {
        let cap = initial_buckets.max(16).next_power_of_two();
        let initial_bytes = cap * std::mem::size_of::<u32>();
        budget.charge(initial_bytes)?;
        Ok(Self {
            bytes: Vec::new(),
            entries: Vec::new(),
            buckets: vec![0u32; cap],
            charged_bytes: initial_bytes,
            hasher: RandomState::new(),
        })
    }

    /// Inserts `key` into the contiguous arena, charging the shared `budget` before growth.
    ///
    /// Accepts `&mut self`, UTF-8 `key`, and mutable `budget`. Rejects keys longer than
    /// [`MAX_SAFETENSORS_KEY_BYTES`]. Returns `Ok(Some((offset, len)))` when newly inserted,
    /// `Ok(None)` when `key` is a duplicate, or `model_header_cap_exceeded` on cap violation.
    fn insert(
        &mut self,
        key: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Option<(u32, u32)>, ModelReaderError> {
        let key_bytes = key.as_bytes();
        if key_bytes.len() > MAX_SAFETENSORS_KEY_BYTES {
            return Err(ModelReaderError::fatal(
                "model_header_cap_exceeded",
                format!(
                    "safetensors JSON key length ({} bytes) exceeds cap ({MAX_SAFETENSORS_KEY_BYTES} bytes)",
                    key_bytes.len()
                ),
            ));
        }

        let hash = self.hasher.hash_one(key_bytes);
        let mask = self.buckets.len() - 1;
        let mut slot = (hash as usize) & mask;

        loop {
            let entry_plus_one = self.buckets[slot];
            if entry_plus_one == 0 {
                break;
            }
            let (off, len) = self.entries[(entry_plus_one - 1) as usize];
            let existing = &self.bytes[off as usize..(off as usize + len as usize)];
            if existing == key_bytes {
                return Ok(None);
            }
            slot = (slot + 1) & mask;
        }

        if (self.entries.len() + 1) * 10 >= self.buckets.len() * 7 {
            self.grow_buckets(budget)?;
            let new_mask = self.buckets.len() - 1;
            slot = (hash as usize) & new_mask;
            while self.buckets[slot] != 0 {
                slot = (slot + 1) & new_mask;
            }
        }

        let entry_cost = key_bytes
            .len()
            .saturating_add(std::mem::size_of::<(u32, u32)>());
        budget.charge(entry_cost)?;
        self.charged_bytes = self.charged_bytes.saturating_add(entry_cost);

        let off = u32::try_from(self.bytes.len()).map_err(|_| {
            ModelReaderError::fatal(
                "model_header_cap_exceeded",
                "safetensors key arena exceeded 4 GiB offset range",
            )
        })?;
        let len = u32::try_from(key_bytes.len()).map_err(|_| {
            ModelReaderError::fatal(
                "model_header_cap_exceeded",
                "safetensors key length exceeded u32 range",
            )
        })?;

        self.bytes.extend_from_slice(key_bytes);
        self.entries.push((off, len));
        let entry_idx = u32::try_from(self.entries.len()).map_err(|_| {
            ModelReaderError::fatal(
                "model_header_cap_exceeded",
                "safetensors key count exceeded u32 range",
            )
        })?;
        self.buckets[slot] = entry_idx;
        Ok(Some((off, len)))
    }

    /// Returns the stored byte slice at `(offset, len)` inside the contiguous arena.
    ///
    /// Accepts `&self`, byte `offset`, and byte `len`. Returns `&[u8]`. Performs no I/O.
    fn slice(&self, offset: u32, len: u32) -> &[u8] {
        &self.bytes[offset as usize..(offset as usize + len as usize)]
    }

    /// Doubles the hash bucket table after charging the incremental bucket bytes to `budget`.
    ///
    /// Accepts `&mut self` and mutable `budget`. Returns `Ok(())` or `model_header_cap_exceeded`.
    fn grow_buckets(&mut self, budget: &mut MemoryBudget) -> Result<(), ModelReaderError> {
        let old_cap = self.buckets.len();
        let new_cap = old_cap.saturating_mul(2).max(16);
        let delta_bytes = new_cap
            .saturating_sub(old_cap)
            .saturating_mul(std::mem::size_of::<u32>());
        budget.charge(delta_bytes)?;
        self.charged_bytes = self.charged_bytes.saturating_add(delta_bytes);

        let mut new_buckets = vec![0u32; new_cap];
        let mask = new_cap - 1;
        for (idx, &(off, len)) in self.entries.iter().enumerate() {
            let slice = &self.bytes[off as usize..(off as usize + len as usize)];
            let hash = self.hasher.hash_one(slice);
            let mut slot = (hash as usize) & mask;
            while new_buckets[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            new_buckets[slot] = (idx + 1) as u32;
        }
        self.buckets = new_buckets;
        Ok(())
    }

    /// Releases all memory charged by this arena back into `budget` before dropping.
    ///
    /// Accepts `self` and mutable `budget`. Performs no I/O and cannot fail.
    fn release_into(self, budget: &mut MemoryBudget) {
        budget.release(self.charged_bytes);
    }
}

/// Arena-backed map grouping `*.qweight`/`*.scales`/`*.qzeros`/`*.g_idx`/`*.bias` under `MemoryBudget`.
struct PrefixQuantTable {
    records: Vec<((u32, u32), PrefixQuantRecord)>,
    buckets: Vec<u32>,
    hasher: RandomState,
}

impl PrefixQuantTable {
    /// Creates an empty prefix grouping table charging its initial buckets to `budget`.
    ///
    /// Accepts mutable `budget`. Returns a fresh [`PrefixQuantTable`] or `model_header_cap_exceeded`.
    fn new(budget: &mut MemoryBudget) -> Result<Self, ModelReaderError> {
        let initial_cap = 32usize;
        budget.charge(initial_cap * std::mem::size_of::<u32>())?;
        Ok(Self {
            records: Vec::new(),
            buckets: vec![0u32; initial_cap],
            hasher: RandomState::new(),
        })
    }

    /// Looks up or inserts the [`PrefixQuantRecord`] for `(prefix_off, prefix_len)` under `budget`.
    ///
    /// Accepts `&mut self`, immutable `arena`, `prefix_off`, `prefix_len`, and mutable `budget`.
    /// Charges the shared `budget` before adding any new record or growing hash buckets.
    /// Returns `&mut PrefixQuantRecord` or `model_header_cap_exceeded`. Performs no I/O.
    fn get_or_insert_mut(
        &mut self,
        arena: &KeyArena,
        prefix_off: u32,
        prefix_len: u32,
        budget: &mut MemoryBudget,
    ) -> Result<&mut PrefixQuantRecord, ModelReaderError> {
        let prefix_bytes = arena.slice(prefix_off, prefix_len);
        let hash = self.hasher.hash_one(prefix_bytes);
        let mask = self.buckets.len() - 1;
        let mut slot = (hash as usize) & mask;

        loop {
            let entry_plus_one = self.buckets[slot];
            if entry_plus_one == 0 {
                break;
            }
            let idx = (entry_plus_one - 1) as usize;
            let (existing_off, existing_len) = self.records[idx].0;
            if arena.slice(existing_off, existing_len) == prefix_bytes {
                return Ok(&mut self.records[idx].1);
            }
            slot = (slot + 1) & mask;
        }

        if (self.records.len() + 1) * 10 >= self.buckets.len() * 7 {
            self.grow_buckets(arena, budget)?;
            let new_mask = self.buckets.len() - 1;
            slot = (hash as usize) & new_mask;
            while self.buckets[slot] != 0 {
                slot = (slot + 1) & new_mask;
            }
        }

        budget.charge(std::mem::size_of::<((u32, u32), PrefixQuantRecord)>())?;
        let idx = self.records.len();
        self.records
            .push(((prefix_off, prefix_len), PrefixQuantRecord::default()));
        self.buckets[slot] = (idx + 1) as u32;
        Ok(&mut self.records[idx].1)
    }

    /// Doubles the hash table capacity after charging incremental bytes to `budget`.
    ///
    /// Accepts `&mut self`, immutable `arena`, and mutable `budget`. Returns `Ok(())` or cap error.
    fn grow_buckets(
        &mut self,
        arena: &KeyArena,
        budget: &mut MemoryBudget,
    ) -> Result<(), ModelReaderError> {
        let old_cap = self.buckets.len();
        let new_cap = old_cap.saturating_mul(2).max(32);
        let delta = new_cap
            .saturating_sub(old_cap)
            .saturating_mul(std::mem::size_of::<u32>());
        budget.charge(delta)?;

        let mut new_buckets = vec![0u32; new_cap];
        let mask = new_cap - 1;
        for (idx, &((off, len), _)) in self.records.iter().enumerate() {
            let hash = self.hasher.hash_one(arena.slice(off, len));
            let mut slot = (hash as usize) & mask;
            while new_buckets[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            new_buckets[slot] = (idx + 1) as u32;
        }
        self.buckets = new_buckets;
        Ok(())
    }

    /// Reports whether any `scales`, `qzeros`, or `g_idx` entry lacks a matching `qweight`.
    ///
    /// Accepts `&self`. Returns `true` when an orphan quantization-auxiliary tensor exists
    /// outside any `*.qweight` module group. Performs no I/O and cannot fail.
    fn has_orphan_quant_aux(&self) -> bool {
        self.records.iter().any(|&(_, rec)| {
            !rec.has_qweight && (rec.has_scales || rec.has_qzeros || rec.has_g_idx)
        })
    }

    /// Summarizes all observed quantized module groups into a fixed-size [`PackedWeightLayoutSummary`].
    ///
    /// Accepts `&self` and `has_non_standard_packed`. Computes exact per-layer logical parameter
    /// sums across all `*.qweight` layers for GPTQ (requiring `g_idx` when `pack_factor > 1`)
    /// and AWQ (requiring `scales` or `bias`) across `2 | 4 | 8` bits. Returns
    /// [`PackedWeightLayoutSummary`]. Performs no I/O and cannot fail.
    fn summarize(&self, has_non_standard_packed: bool) -> PackedWeightLayoutSummary {
        let mut any_qweight = false;
        let mut all_have_witness = true;

        let mut gptq_2: Option<u64> = Some(0);
        let mut gptq_4: Option<u64> = Some(0);
        let mut gptq_8: Option<u64> = Some(0);
        let mut awq_2: Option<u64> = Some(0);
        let mut awq_4: Option<u64> = Some(0);
        let mut awq_8: Option<u64> = Some(0);

        for &(_, rec) in &self.records {
            if !rec.has_qweight {
                continue;
            }
            any_qweight = true;
            let has_witness =
                rec.qweight_rank == 2 && (rec.has_g_idx || rec.has_scales || rec.has_bias);
            if !has_witness {
                all_have_witness = false;
            }

            gptq_2 = accumulate_opt_sum(gptq_2, layer_logical_params_gptq(&rec, 2));
            gptq_4 = accumulate_opt_sum(gptq_4, layer_logical_params_gptq(&rec, 4));
            gptq_8 = accumulate_opt_sum(gptq_8, layer_logical_params_gptq(&rec, 8));
            awq_2 = accumulate_opt_sum(awq_2, layer_logical_params_awq(&rec, 2));
            awq_4 = accumulate_opt_sum(awq_4, layer_logical_params_awq(&rec, 4));
            awq_8 = accumulate_opt_sum(awq_8, layer_logical_params_awq(&rec, 8));
        }

        if !any_qweight || has_non_standard_packed {
            return PackedWeightLayoutSummary {
                has_non_standard_packed,
                ..PackedWeightLayoutSummary::default()
            };
        }

        PackedWeightLayoutSummary {
            gptq_2bit_exact: gptq_2.is_some(),
            gptq_4bit_exact: gptq_4.is_some(),
            gptq_8bit_exact: gptq_8.is_some(),
            awq_2bit_exact: awq_2.is_some(),
            awq_4bit_exact: awq_4.is_some(),
            awq_8bit_exact: awq_8.is_some(),
            gptq_2bit_logical_qweight_params: gptq_2,
            gptq_4bit_logical_qweight_params: gptq_4,
            gptq_8bit_logical_qweight_params: gptq_8,
            awq_2bit_logical_qweight_params: awq_2,
            awq_4bit_logical_qweight_params: awq_4,
            awq_8bit_logical_qweight_params: awq_8,
            has_non_standard_packed: false,
            all_qweights_have_witness: all_have_witness,
        }
    }
}

/// Checked optional accumulator helper combining a running sum with a layer's verified parameter count.
///
/// Accepts `acc` and `layer`. Returns `Some(a + b)` only when both are `Some` and addition
/// does not overflow `u64`. Performs no I/O and cannot fail.
fn accumulate_opt_sum(acc: Option<u64>, layer: Option<u64>) -> Option<u64> {
    acc.and_then(|a| layer.and_then(|b| a.checked_add(b)))
}

/// Verifies one quantized module record against exact GPTQ geometry and returns logical `in * out`.
///
/// Accepts `rec` and `bits` (`2`, `4`, or `8`). When `pack_factor > 1`, REQUIRES an independent
/// 1D `g_idx` tensor (`len > 0`, `len.div_ceil(pack_factor) == qweight_dim0`) so padded input
/// dimensions are never miscounted; omits (`None`) when `g_idx` is absent. Validates matching
/// `scales` (`scales_dim1 == qweight_dim1`), optional `qzeros`, and optional `bias`. Returns
/// `Some(in_features * out_features)` on exact proof, or `None` otherwise. Performs no I/O.
fn layer_logical_params_gptq(rec: &PrefixQuantRecord, bits: u8) -> Option<u64> {
    let storage_bits = u64::from(rec.qweight_storage_bits);
    let qbits = u64::from(bits);
    if !matches!(rec.qweight_storage_bits, 8 | 16 | 32) || !storage_bits.is_multiple_of(qbits) {
        return None;
    }
    let pack_factor = storage_bits / qbits;
    if rec.qweight_rank != 2 || rec.qweight_dim0 == 0 || rec.qweight_dim1 == 0 {
        return None;
    }
    let out_features = rec.qweight_dim1;

    let in_features = if pack_factor > 1 {
        if !rec.has_g_idx || rec.g_idx_rank != 1 || rec.g_idx_dim0 == 0 {
            return None;
        }
        if rec.g_idx_dim0.div_ceil(pack_factor) != rec.qweight_dim0 {
            return None;
        }
        rec.g_idx_dim0
    } else {
        if rec.has_g_idx && (rec.g_idx_rank != 1 || rec.g_idx_dim0 != rec.qweight_dim0) {
            return None;
        }
        rec.qweight_dim0
    };

    if !rec.has_scales || rec.scales_rank != 2 || rec.scales_dim0 == 0 {
        return None;
    }
    if rec.scales_dim1 != out_features || rec.scales_dim0 > in_features {
        return None;
    }
    if rec.has_qzeros {
        if rec.qzeros_rank != 2 || rec.qzeros_dim0 != rec.scales_dim0 {
            return None;
        }
        if rec.qzeros_dim1 != out_features.div_ceil(pack_factor) {
            return None;
        }
    }
    if rec.has_bias && (rec.bias_rank != 1 || rec.bias_dim0 != out_features) {
        return None;
    }
    in_features.checked_mul(out_features)
}

/// Verifies one quantized module record against exact AWQ geometry and returns logical `in * out`.
///
/// Accepts `rec` and `bits` (`2`, `4`, or `8`). REQUIRES an independent unpadded output dimension
/// witness from `scales[1]` or `bias[0]` (and requires equality when both exist) satisfying
/// `out.div_ceil(pack_factor) == qweight_dim1`, plus consistent optional `qzeros` and `g_idx`.
/// Returns `Some(in_features * out_features)` on exact proof, or `None` when absent or inconsistent.
fn layer_logical_params_awq(rec: &PrefixQuantRecord, bits: u8) -> Option<u64> {
    let storage_bits = u64::from(rec.qweight_storage_bits);
    let qbits = u64::from(bits);
    if !matches!(rec.qweight_storage_bits, 8 | 16 | 32) || !storage_bits.is_multiple_of(qbits) {
        return None;
    }
    let pack_factor = storage_bits / qbits;
    if rec.qweight_rank != 2 || rec.qweight_dim0 == 0 || rec.qweight_dim1 == 0 {
        return None;
    }
    let in_features = rec.qweight_dim0;

    let scales_out = if rec.has_scales {
        if rec.scales_rank != 2
            || rec.scales_dim0 == 0
            || rec.scales_dim1 == 0
            || rec.scales_dim0 > in_features
        {
            return None;
        }
        Some(rec.scales_dim1)
    } else {
        None
    };

    let bias_out = if rec.has_bias {
        if rec.bias_rank != 1 || rec.bias_dim0 == 0 {
            return None;
        }
        Some(rec.bias_dim0)
    } else {
        None
    };

    let out_features = match (scales_out, bias_out) {
        (Some(s), Some(b)) if s == b => s,
        (Some(_), Some(_)) => return None,
        (Some(s), None) => s,
        (None, Some(b)) => b,
        (None, None) => return None,
    };

    if out_features.div_ceil(pack_factor) != rec.qweight_dim1 {
        return None;
    }
    if rec.has_qzeros {
        if rec.qzeros_rank != 2 || rec.qzeros_dim1 != rec.qweight_dim1 {
            return None;
        }
        if rec.has_scales && rec.qzeros_dim0 != rec.scales_dim0 {
            return None;
        }
    }
    if rec.has_g_idx && (rec.g_idx_rank != 1 || rec.g_idx_dim0 != in_features) {
        return None;
    }
    in_features.checked_mul(out_features)
}

/// Streaming byte source bounded strictly to the declared Safetensors JSON `header_len`.
struct JsonByteStream<R> {
    reader: BoundedReader<R>,
    remaining_declared: u64,
    buf: Box<[u8]>,
    pos: usize,
    len: usize,
}

impl<R: Read> JsonByteStream<R> {
    /// Creates a streaming reader bounded to exactly `header_len` bytes from `reader`.
    ///
    /// Accepts `reader` positioned at byte 8 and validated `header_len`. Allocates one
    /// fixed 32 KiB stream buffer and never reads past byte `8 + header_len`. Cannot fail.
    fn new(reader: R, header_len: u64) -> Self {
        Self {
            reader: BoundedReader::new(reader, header_len),
            remaining_declared: header_len,
            buf: vec![0u8; SAFETENSORS_STREAM_BUF_SIZE].into_boxed_slice(),
            pos: 0,
            len: 0,
        }
    }

    /// Refills the 32 KiB stream buffer without ever requesting bytes past `remaining_declared`.
    ///
    /// Accepts `&mut self`. Returns `Ok(true)` when at least one byte is buffered, `Ok(false)`
    /// at exact `header_len` end, or `model_header_malformed`/`model_read_failed` on truncation
    /// or OS I/O error.
    fn fill_buf(&mut self) -> Result<bool, ModelReaderError> {
        if self.pos < self.len {
            return Ok(true);
        }
        if self.remaining_declared == 0 {
            return Ok(false);
        }
        let to_read = self
            .buf
            .len()
            .min(usize::try_from(self.remaining_declared).unwrap_or(self.buf.len()));
        let n = self
            .reader
            .read(&mut self.buf[..to_read])
            .map_err(map_read_error)?;
        if n == 0 {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors header ended before declared header_len",
            ));
        }
        self.remaining_declared -= n as u64;
        self.pos = 0;
        self.len = n;
        Ok(true)
    }

    /// Peeks at the next byte in the JSON header without consuming it.
    ///
    /// Accepts `&mut self`. Returns `Ok(Some(byte))`, `Ok(None)` at exact header end, or error.
    fn peek_byte(&mut self) -> Result<Option<u8>, ModelReaderError> {
        if self.pos < self.len || self.fill_buf()? {
            Ok(Some(self.buf[self.pos]))
        } else {
            Ok(None)
        }
    }

    /// Consumes and returns the next byte in the JSON header.
    ///
    /// Accepts `&mut self`. Returns `Ok(Some(byte))`, `Ok(None)` at exact header end, or error.
    fn next_byte(&mut self) -> Result<Option<u8>, ModelReaderError> {
        if self.pos < self.len || self.fill_buf()? {
            let b = self.buf[self.pos];
            self.pos += 1;
            Ok(Some(b))
        } else {
            Ok(None)
        }
    }

    /// Consumes the next byte or returns `model_header_malformed` on unexpected EOF.
    ///
    /// Accepts `&mut self`. Returns the next byte or `model_header_malformed` / I/O error.
    fn require_byte(&mut self) -> Result<u8, ModelReaderError> {
        self.next_byte()?.ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "unexpected end of safetensors JSON header",
            )
        })
    }

    /// Advances past RFC 8259 JSON whitespace (`' '`, `'\t'`, `'\r'`, `'\n'`).
    ///
    /// Accepts `&mut self`. Returns `Ok(())` or a read/truncation [`ModelReaderError`].
    fn skip_ws(&mut self) -> Result<(), ModelReaderError> {
        while let Some(b) = self.peek_byte()? {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Consumes all remaining bytes in `header_len`, rejecting any non-whitespace trailing tokens.
    ///
    /// Accepts `&mut self`. Returns `Ok(())` when only RFC 8259 whitespace remains through exact
    /// `header_len`, or `model_header_malformed` on trailing garbage or premature stream EOF.
    fn drain_trailing_whitespace(&mut self) -> Result<(), ModelReaderError> {
        self.skip_ws()?;
        if self.peek_byte()?.is_some() {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "trailing non-whitespace bytes inside safetensors JSON header",
            ));
        }
        Ok(())
    }

    /// Consumes a literal ASCII token (such as `"null"`) or fails with `model_header_malformed`.
    ///
    /// Accepts `&mut self` and `expected` ASCII bytes. Returns `Ok(())` or error.
    fn expect_literal(&mut self, expected: &[u8]) -> Result<(), ModelReaderError> {
        for &want in expected {
            if self.require_byte()? != want {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "unexpected token in safetensors JSON header",
                ));
            }
        }
        Ok(())
    }

    /// Parses one strict RFC 8259 non-negative `u64` integer (rejecting signs, leading zeros, and floats).
    ///
    /// Accepts `&mut self`. Returns the parsed `u64` or `model_header_malformed`.
    fn read_json_u64(&mut self) -> Result<u64, ModelReaderError> {
        self.skip_ws()?;
        let first = self.require_byte()?;
        if !first.is_ascii_digit() {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "expected non-negative integer in safetensors JSON header",
            ));
        }
        let mut value = u64::from(first - b'0');
        if first == b'0' {
            if let Some(next) = self.peek_byte()?
                && (next.is_ascii_digit() || matches!(next, b'.' | b'e' | b'E'))
            {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "invalid number format in safetensors JSON header",
                ));
            }
            return Ok(0);
        }

        while let Some(b) = self.peek_byte()? {
            if b.is_ascii_digit() {
                self.pos += 1;
                value = value
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u64::from(b - b'0')))
                    .ok_or_else(|| {
                        ModelReaderError::fatal(
                            "model_header_malformed",
                            "integer overflow in safetensors JSON header",
                        )
                    })?;
            } else if matches!(b, b'.' | b'e' | b'E') {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "expected integer, got floating-point number in safetensors JSON",
                ));
            } else {
                break;
            }
        }
        Ok(value)
    }

    /// Parses 4 ASCII hex digits into a `u16` code unit for RFC 8259 `\uXXXX` escapes.
    ///
    /// Accepts `&mut self`. Returns `u16` or `model_header_malformed`.
    fn read_hex_u16(&mut self) -> Result<u16, ModelReaderError> {
        let mut acc = 0u16;
        for _ in 0..4 {
            let b = self.require_byte()?;
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "invalid hex escape in safetensors JSON string",
                    ));
                }
            };
            acc = (acc << 4) | digit;
        }
        Ok(acc)
    }

    /// Decodes one RFC 8259 JSON escape sequence (after `'\'`) into a valid Unicode scalar value.
    ///
    /// Accepts `&mut self`. Validates UTF-16 surrogate pairs (`\uD800..=\uDBFF` followed by
    /// `\uDC00..=\uDFFF`) and rejects lone surrogates or invalid escapes. Returns `char` or error.
    fn read_json_escape(&mut self) -> Result<char, ModelReaderError> {
        match self.require_byte()? {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let first = self.read_hex_u16()?;
                if (0xD800..=0xDBFF).contains(&first) {
                    if self.require_byte()? != b'\\' || self.require_byte()? != b'u' {
                        return Err(ModelReaderError::fatal(
                            "model_header_malformed",
                            "unpaired high surrogate in safetensors JSON string",
                        ));
                    }
                    let second = self.read_hex_u16()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return Err(ModelReaderError::fatal(
                            "model_header_malformed",
                            "invalid low surrogate in safetensors JSON string",
                        ));
                    }
                    let cp =
                        0x10000 + ((u32::from(first - 0xD800) << 10) | u32::from(second - 0xDC00));
                    char::from_u32(cp).ok_or_else(|| {
                        ModelReaderError::fatal(
                            "model_header_malformed",
                            "invalid Unicode scalar value in safetensors JSON string",
                        )
                    })
                } else if (0xDC00..=0xDFFF).contains(&first) {
                    Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "unpaired low surrogate in safetensors JSON string",
                    ))
                } else {
                    char::from_u32(u32::from(first)).ok_or_else(|| {
                        ModelReaderError::fatal(
                            "model_header_malformed",
                            "invalid Unicode scalar value in safetensors JSON string",
                        )
                    })
                }
            }
            _ => Err(ModelReaderError::fatal(
                "model_header_malformed",
                "invalid escape sequence in safetensors JSON string",
            )),
        }
    }

    /// Reads and validates one multi-byte UTF-8 character starting with lead byte `first >= 0x80`.
    ///
    /// Accepts `&mut self`, lead byte `first`, and 4-byte stack buffer `out`. Returns the
    /// validated byte length (`2..=4`) written into `out`, or `model_header_malformed`.
    fn read_utf8_multibyte(
        &mut self,
        first: u8,
        out: &mut [u8; 4],
    ) -> Result<usize, ModelReaderError> {
        let seq_len = match first {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "invalid UTF-8 lead byte in safetensors JSON string",
                ));
            }
        };
        out[0] = first;
        for slot in out.iter_mut().take(seq_len).skip(1) {
            *slot = self.require_byte()?;
        }
        if std::str::from_utf8(&out[..seq_len]).is_err() {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "invalid UTF-8 sequence in safetensors JSON string",
            ));
        }
        Ok(seq_len)
    }

    /// Scans a strict RFC 8259 JSON string with cap-mode (`Reject` vs `Truncate`) into `out`.
    ///
    /// Accepts `&mut self`, optional destination `out` with byte ceiling `cap`, and `reject_on_cap`
    /// (`true` for keys/identifiers that must abort immediately upon exceeding `cap`, `false` for
    /// allowlisted/ignored metadata strings that keep validating remaining bytes with zero allocation).
    /// Returns `Ok(())` or a static [`ModelReaderError`] without ever formatting untrusted content.
    fn scan_json_string(
        &mut self,
        mut out: Option<&mut String>,
        cap: usize,
        reject_on_cap: bool,
        cap_error_code: &'static str,
    ) -> Result<(), ModelReaderError> {
        self.skip_ws()?;
        if self.require_byte()? != b'"' {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "expected JSON string in safetensors header",
            ));
        }
        if let Some(buf) = out.as_deref_mut() {
            buf.clear();
        }

        let mut utf8_tmp = [0u8; 4];
        loop {
            let b = self.require_byte()?;
            match b {
                b'"' => return Ok(()),
                0x00..=0x1F => {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "unescaped control character in safetensors JSON string",
                    ));
                }
                b'\\' => {
                    let ch = self.read_json_escape()?;
                    let encoded = ch.encode_utf8(&mut utf8_tmp);
                    if let Some(buf) = out.as_deref_mut() {
                        if buf.len() + encoded.len() <= cap {
                            buf.push_str(encoded);
                        } else if reject_on_cap {
                            return Err(ModelReaderError::fatal(
                                cap_error_code,
                                "safetensors JSON string token exceeds maximum permitted length",
                            ));
                        }
                    }
                }
                0x20..=0x7F => {
                    if let Some(buf) = out.as_deref_mut() {
                        if buf.len() < cap {
                            buf.push(b as char);
                        } else if reject_on_cap {
                            return Err(ModelReaderError::fatal(
                                cap_error_code,
                                "safetensors JSON string token exceeds maximum permitted length",
                            ));
                        }
                    }
                }
                _ => {
                    let seq_len = self.read_utf8_multibyte(b, &mut utf8_tmp)?;
                    if let Some(buf) = out.as_deref_mut() {
                        if buf.len() + seq_len <= cap {
                            if let Ok(s) = std::str::from_utf8(&utf8_tmp[..seq_len]) {
                                buf.push_str(s);
                            }
                        } else if reject_on_cap {
                            return Err(ModelReaderError::fatal(
                                cap_error_code,
                                "safetensors JSON string token exceeds maximum permitted length",
                            ));
                        }
                    }
                }
            }
        }
    }
}

/// Mutable accumulator shared across the streaming Safetensors header parser.
struct SafetensorsParseState {
    payload_len: u64,
    budget: MemoryBudget,
    key_arena: KeyArena,
    prefix_table: PrefixQuantTable,
    has_non_standard_packed: bool,
    spans: Vec<(u64, u64)>,
    dtypes: BTreeMap<String, u64>,
    tensor_count: usize,
    quant_stats: SafetensorsPackedQuantStats,
    producer: Option<String>,
    title: Option<String>,
    architecture: Option<String>,
    license: Option<String>,
    modelspec_license: Option<String>,
    base_model: Option<String>,
}

impl SafetensorsParseState {
    /// Initializes an empty Safetensors header accumulator under [`MAX_RETAINED_MEMORY_BYTES`].
    ///
    /// Accepts `payload_len` (`file_len - 8 - header_len`). Returns a fresh state or
    /// `model_header_cap_exceeded`. Performs no I/O.
    fn new(payload_len: u64) -> Result<Self, ModelReaderError> {
        let mut budget = MemoryBudget::new(MAX_RETAINED_MEMORY_BYTES);
        let key_arena = KeyArena::new(128, &mut budget)?;
        let prefix_table = PrefixQuantTable::new(&mut budget)?;
        Ok(Self {
            payload_len,
            budget,
            key_arena,
            prefix_table,
            has_non_standard_packed: false,
            spans: Vec::new(),
            dtypes: BTreeMap::new(),
            tensor_count: 0,
            quant_stats: SafetensorsPackedQuantStats::default(),
            producer: None,
            title: None,
            architecture: None,
            license: None,
            modelspec_license: None,
            base_model: None,
        })
    }
}

/// Parses and validates a Safetensors JSON header from a seekable reader.
///
/// Accepts any `R: Read + Seek` positioned at offset `0` and its known `file_len`.
/// Returns a populated [`ModelParseResult`] on valid Safetensors headers, or a
/// typed [`ModelReaderError`] on oversized headers, duplicate keys, invalid
/// dtypes, non-byte-aligned sub-byte tensors, non-string `__metadata__` values, or
/// non-contiguous/overlapping `data_offsets`. Never reads byte `8 + header_len` or beyond.
#[allow(dead_code)]
pub(crate) fn parse_safetensors<R: Read + Seek>(
    reader: R,
    file_len: u64,
) -> Result<ModelParseResult, ModelReaderError> {
    parse_safetensors_detailed(reader, file_len).map(|detailed| detailed.result)
}

/// Parses a Safetensors header and returns both canonical metadata and packed-quant breakdown.
///
/// Accepts any `R: Read + Seek` positioned at offset `0` and its known `file_len`.
/// Uses a zero-DOM streaming RFC 8259 parser with unified retained-memory budgeting, zero
/// payload reads past `8 + header_len`, strict `__metadata__` string validation, all 22
/// official Safetensors dtypes, exact sub-byte alignment, and contiguous `[0..payload_len]`
/// span coverage. Leaves `result.model.parameter_count = None` whenever packed weight
/// tensors are present until exact logical dimensions are verified.
pub(crate) fn parse_safetensors_detailed<R: Read + Seek>(
    mut reader: R,
    file_len: u64,
) -> Result<SafetensorsDetailedParse, ModelReaderError> {
    if file_len < SAFETENSORS_MIN_FILE_LEN {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!(
                "safetensors file length ({file_len}) is below minimum {SAFETENSORS_MIN_FILE_LEN} bytes"
            ),
        ));
    }

    let mut len_bytes = [0u8; 8];
    {
        let mut len_reader = BoundedReader::new(&mut reader, 8);
        len_reader
            .read_exact(&mut len_bytes)
            .map_err(map_read_error)?;
    }
    let header_len = u64::from_le_bytes(len_bytes);

    if header_len < 2 {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            format!("safetensors header length ({header_len}) is below minimum 2 bytes"),
        ));
    }
    if header_len > SAFETENSORS_MAX_HEADER_BYTES {
        return Err(ModelReaderError::fatal(
            "model_header_cap_exceeded",
            format!(
                "safetensors header length ({header_len} bytes) exceeds cap ({SAFETENSORS_MAX_HEADER_BYTES} bytes)"
            ),
        ));
    }
    let header_end = 8u64.checked_add(header_len).ok_or_else(|| {
        ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors header offset overflow",
        )
    })?;
    if header_end > file_len {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors declared header extends past end of file",
        ));
    }

    let payload_len = file_len - header_end;
    let mut stream = JsonByteStream::new(reader, header_len);
    // Safetensors spec requires byte 8 (first header byte) to be `{`.
    if stream.require_byte()? != b'{' {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors header must begin with '{'",
        ));
    }

    let mut state = SafetensorsParseState::new(payload_len)?;
    parse_root_object_body(&mut stream, &mut state)?;
    stream.drain_trailing_whitespace()?;

    verify_contiguous_spans(&mut state.spans, payload_len)?;
    if state.tensor_count > 0 {
        state.quant_stats.raw_total_elements = Some(state.quant_stats.raw_parameter_count);
    }
    if state.prefix_table.has_orphan_quant_aux() {
        state.quant_stats.has_non_gptq_awq_quant_tensors = true;
    }
    state.quant_stats.has_quant_aux_tensors =
        state.quant_stats.has_effective_quant_aux_tensors(false);
    state.quant_stats.layout = state.prefix_table.summarize(state.has_non_standard_packed);

    let (model, description) = finalize_safetensors_metadata(&state);
    let result = ModelParseResult {
        model,
        tensor_count: Some(state.tensor_count as u64),
        description,
        diagnostics: Vec::new(),
        partial: false,
        counters: ModelReadCounters {
            metadata_bytes_examined: header_end,
            seeks_issued: 0,
        },
    };

    Ok(SafetensorsDetailedParse {
        result,
        quant_stats: state.quant_stats,
    })
}

/// Streams the contents of the root Safetensors JSON object after its opening `'{'`.
///
/// Accepts mutable `stream` and `state`. Enforces strict RFC 8259 object grammar, unique
/// keys via `state.key_arena`, [`MAX_SAFETENSORS_KEY_BYTES`], [`SAFETENSORS_MAX_TENSORS`],
/// and unified memory budgeting. Returns `Ok(())` or a static [`ModelReaderError`].
fn parse_root_object_body<R: Read>(
    stream: &mut JsonByteStream<R>,
    state: &mut SafetensorsParseState,
) -> Result<(), ModelReaderError> {
    let mut key_buf = String::with_capacity(128);
    let mut small_buf = String::with_capacity(64);
    stream.skip_ws()?;
    if stream.peek_byte()? == Some(b'}') {
        stream.pos += 1;
        return Ok(());
    }

    loop {
        stream.scan_json_string(
            Some(&mut key_buf),
            MAX_SAFETENSORS_KEY_BYTES,
            true,
            "model_header_cap_exceeded",
        )?;
        let Some((key_off, key_len)) = state.key_arena.insert(&key_buf, &mut state.budget)? else {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "duplicate key in safetensors JSON header",
            ));
        };

        stream.skip_ws()?;
        if stream.require_byte()? != b':' {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "expected ':' after key in safetensors JSON header",
            ));
        }

        if key_buf == "__metadata__" {
            parse_metadata_value(stream, state, &mut key_buf, &mut small_buf)?;
        } else {
            if state.tensor_count >= SAFETENSORS_MAX_TENSORS {
                return Err(ModelReaderError::fatal(
                    "model_header_cap_exceeded",
                    format!("safetensors tensor count exceeds cap ({SAFETENSORS_MAX_TENSORS})"),
                ));
            }
            parse_tensor_entry(stream, state, key_off, key_len, &mut small_buf)?;
        }

        stream.skip_ws()?;
        match stream.require_byte()? {
            b',' => continue,
            b'}' => return Ok(()),
            _ => {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "expected ',' or '}' in safetensors JSON header",
                ));
            }
        }
    }
}

/// Parses the Safetensors `__metadata__` value (`null` or strict `{ string: string }` map).
///
/// Accepts `stream`, `state`, and reused bounded scratch buffers `key_buf` and `val_buf`.
/// Enforces [`MAX_METADATA_ENTRIES`], [`MAX_SAFETENSORS_KEY_BYTES`], duplicate-key rejection,
/// and strict RFC 8259 string validation on EVERY metadata value (including unrecognized keys,
/// validated in O(1) memory without heap retention). Releases temporary key-arena memory back
/// into `state.budget` on exit. Returns `Ok(())` or a static [`ModelReaderError`].
fn parse_metadata_value<R: Read>(
    stream: &mut JsonByteStream<R>,
    state: &mut SafetensorsParseState,
    key_buf: &mut String,
    val_buf: &mut String,
) -> Result<(), ModelReaderError> {
    stream.skip_ws()?;
    match stream.peek_byte()? {
        Some(b'n') => {
            stream.expect_literal(b"null")?;
            return Ok(());
        }
        Some(b'{') => {
            stream.pos += 1;
        }
        _ => {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors __metadata__ must be null or a JSON object",
            ));
        }
    }

    stream.skip_ws()?;
    if stream.peek_byte()? == Some(b'}') {
        stream.pos += 1;
        return Ok(());
    }

    let mut meta_keys = KeyArena::new(16, &mut state.budget)?;
    let mut entry_count = 0usize;
    let parse_res = (|| -> Result<(), ModelReaderError> {
        loop {
            if entry_count >= MAX_METADATA_ENTRIES {
                return Err(ModelReaderError::fatal(
                    "model_header_cap_exceeded",
                    format!(
                        "safetensors __metadata__ entry count exceeds cap ({MAX_METADATA_ENTRIES})"
                    ),
                ));
            }
            entry_count += 1;

            stream.scan_json_string(
                Some(key_buf),
                MAX_SAFETENSORS_KEY_BYTES,
                true,
                "model_header_cap_exceeded",
            )?;
            if meta_keys.insert(key_buf, &mut state.budget)?.is_none() {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "duplicate key in safetensors __metadata__",
                ));
            }

            stream.skip_ws()?;
            if stream.require_byte()? != b':' {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "expected ':' after __metadata__ key",
                ));
            }

            match key_buf.as_str() {
                "format" => {
                    stream.scan_json_string(
                        Some(val_buf),
                        SAFETENSORS_MAX_META_VALUE_LEN,
                        false,
                        "model_header_malformed",
                    )?;
                    state.producer = trim_non_empty(val_buf);
                }
                "license" => {
                    stream.scan_json_string(
                        Some(val_buf),
                        SAFETENSORS_MAX_LICENSE_LEN,
                        false,
                        "model_header_malformed",
                    )?;
                    state.license = trim_non_empty(val_buf);
                }
                "modelspec.license" => {
                    stream.scan_json_string(
                        Some(val_buf),
                        SAFETENSORS_MAX_LICENSE_LEN,
                        false,
                        "model_header_malformed",
                    )?;
                    state.modelspec_license = trim_non_empty(val_buf);
                }
                "base_model" => {
                    stream.scan_json_string(
                        Some(val_buf),
                        SAFETENSORS_MAX_META_VALUE_LEN,
                        false,
                        "model_header_malformed",
                    )?;
                    state.base_model = trim_non_empty(val_buf);
                }
                "modelspec.title" => {
                    stream.scan_json_string(
                        Some(val_buf),
                        SAFETENSORS_MAX_META_VALUE_LEN,
                        false,
                        "model_header_malformed",
                    )?;
                    state.title = trim_non_empty(val_buf);
                }
                "modelspec.architecture" => {
                    stream.scan_json_string(
                        Some(val_buf),
                        SAFETENSORS_MAX_META_VALUE_LEN,
                        false,
                        "model_header_malformed",
                    )?;
                    state.architecture = trim_non_empty(val_buf);
                }
                _ => {
                    // Strictly validate RFC 8259 string syntax with O(1) memory and 0 retention!
                    stream.scan_json_string(None, 0, false, "model_header_malformed")?;
                }
            }

            stream.skip_ws()?;
            match stream.require_byte()? {
                b',' => continue,
                b'}' => return Ok(()),
                _ => {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "expected ',' or '}' in safetensors __metadata__",
                    ));
                }
            }
        }
    })();

    meta_keys.release_into(&mut state.budget);
    parse_res
}

/// Parses and validates one Safetensors tensor entry object (`dtype`, `shape`, `data_offsets`).
///
/// Accepts `stream`, `state`, arena key coordinates `(key_off, key_len)`, and a small scratch
/// string buffer `field_buf`. Rejects non-object values immediately on byte 0, rejects unknown,
/// missing, or duplicate fields, enforces exact dtype byte widths and sub-byte alignment,
/// charges the `spans` entry to `state.budget`, and records quant stats. Returns `Ok(())` or error.
fn parse_tensor_entry<R: Read>(
    stream: &mut JsonByteStream<R>,
    state: &mut SafetensorsParseState,
    key_off: u32,
    key_len: u32,
    field_buf: &mut String,
) -> Result<(), ModelReaderError> {
    stream.skip_ws()?;
    if stream.require_byte()? != b'{' {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor descriptor must be a JSON object",
        ));
    }

    let mut dtype: Option<SafetensorsDtype> = None;
    let mut shape: Option<TensorShapeInfo> = None;
    let mut offsets: Option<(u64, u64)> = None;

    stream.skip_ws()?;
    if stream.peek_byte()? == Some(b'}') {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor descriptor is empty",
        ));
    }

    loop {
        stream.scan_json_string(Some(field_buf), 32, true, "model_header_malformed")?;
        stream.skip_ws()?;
        if stream.require_byte()? != b':' {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "expected ':' after tensor field name",
            ));
        }

        match field_buf.as_str() {
            "dtype" => {
                if dtype.is_some() {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "duplicate dtype field in safetensors tensor entry",
                    ));
                }
                stream.scan_json_string(Some(field_buf), 32, true, "model_header_malformed")?;
                let parsed = parse_safetensors_dtype(field_buf).ok_or_else(|| {
                    ModelReaderError::fatal(
                        "model_header_malformed",
                        "unsupported safetensors dtype",
                    )
                })?;
                dtype = Some(parsed);
            }
            "shape" => {
                if shape.is_some() {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "duplicate shape field in safetensors tensor entry",
                    ));
                }
                shape = Some(parse_shape_array(stream)?);
            }
            "data_offsets" => {
                if offsets.is_some() {
                    return Err(ModelReaderError::fatal(
                        "model_header_malformed",
                        "duplicate data_offsets field in safetensors tensor entry",
                    ));
                }
                offsets = Some(parse_data_offsets_array(stream)?);
            }
            _ => {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "unexpected field in safetensors tensor entry",
                ));
            }
        }

        stream.skip_ws()?;
        match stream.require_byte()? {
            b',' => continue,
            b'}' => break,
            _ => {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "expected ',' or '}' in safetensors tensor entry",
                ));
            }
        }
    }

    let dtype = dtype.ok_or_else(|| {
        ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor entry missing dtype",
        )
    })?;
    let shape = shape.ok_or_else(|| {
        ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor entry missing shape",
        )
    })?;
    let (start, end) = offsets.ok_or_else(|| {
        ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor entry missing data_offsets",
        )
    })?;

    if start > end || end > state.payload_len {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor data_offsets out of payload bounds",
        ));
    }

    let expected = expected_tensor_bytes(shape.elem_count, dtype)?;
    if end - start != expected {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor data_offsets span does not match shape and dtype width",
        ));
    }

    record_quant_stats(state, key_off, key_len, dtype, shape)?;

    state.budget.charge(std::mem::size_of::<(u64, u64)>())?;
    state.spans.push((start, end));
    state.tensor_count += 1;
    *state.dtypes.entry(dtype.label.to_string()).or_insert(0) += 1;
    Ok(())
}

/// Parses a JSON `shape` array of up to 16 `u64` dimensions into [`TensorShapeInfo`].
///
/// Accepts mutable `stream`. Returns `elem_count = 1` for 0-rank scalar `[]`, `0` when any
/// dimension is `0`, and checked product plus leading two dims. Rejects rank > 16, negative
/// values, trailing commas, or overflow. Returns [`TensorShapeInfo`] or `model_header_malformed`.
fn parse_shape_array<R: Read>(
    stream: &mut JsonByteStream<R>,
) -> Result<TensorShapeInfo, ModelReaderError> {
    stream.skip_ws()?;
    if stream.require_byte()? != b'[' {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors shape must be a JSON array",
        ));
    }
    stream.skip_ws()?;
    if stream.peek_byte()? == Some(b']') {
        stream.pos += 1;
        return Ok(TensorShapeInfo {
            elem_count: 1,
            rank: 0,
            dim0: 0,
            dim1: 0,
        });
    }

    let mut rank = 0usize;
    let mut product = 1u64;
    let mut dim0 = 0u64;
    let mut dim1 = 0u64;
    loop {
        let dim = stream.read_json_u64()?;
        if rank == 0 {
            dim0 = dim;
        } else if rank == 1 {
            dim1 = dim;
        }
        rank += 1;
        if rank > SAFETENSORS_MAX_RANK {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors tensor rank exceeds 16",
            ));
        }
        product = product.checked_mul(dim).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors shape product overflowed u64",
            )
        })?;

        stream.skip_ws()?;
        match stream.require_byte()? {
            b',' => continue,
            b']' => {
                return Ok(TensorShapeInfo {
                    elem_count: product,
                    rank: rank as u8,
                    dim0,
                    dim1,
                });
            }
            _ => {
                return Err(ModelReaderError::fatal(
                    "model_header_malformed",
                    "expected ',' or ']' in safetensors shape array",
                ));
            }
        }
    }
}

/// Parses an exact 2-element JSON `data_offsets: [start, end]` array.
///
/// Accepts mutable `stream`. Rejects fewer or more than 2 elements, trailing commas, or
/// non-integer entries. Returns `(start, end)` or `model_header_malformed`.
fn parse_data_offsets_array<R: Read>(
    stream: &mut JsonByteStream<R>,
) -> Result<(u64, u64), ModelReaderError> {
    stream.skip_ws()?;
    if stream.require_byte()? != b'[' {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors data_offsets must be a JSON array",
        ));
    }
    let start = stream.read_json_u64()?;
    stream.skip_ws()?;
    if stream.require_byte()? != b',' {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors data_offsets must have exactly 2 elements",
        ));
    }
    let end = stream.read_json_u64()?;
    stream.skip_ws()?;
    if stream.require_byte()? != b']' {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors data_offsets must have exactly 2 elements",
        ));
    }
    Ok((start, end))
}

/// Maps a raw [`io::Error`] from header framing reads into a typed [`ModelReaderError`].
///
/// Accepts `err`. Returns `model_header_malformed` on `UnexpectedEof` or `model_read_failed`
/// for other I/O errors. Performs no I/O and cannot fail.
fn map_read_error(err: io::Error) -> ModelReaderError {
    if err.kind() == io::ErrorKind::UnexpectedEof {
        ModelReaderError::fatal("model_header_malformed", "safetensors header is truncated")
    } else {
        ModelReaderError::fatal("model_read_failed", "failed reading safetensors header")
    }
}

/// Verifies sorted tensor `[start, end]` spans form exact contiguous zero-gap coverage of `0..payload_len`.
///
/// Accepts mutable `spans` slice and exact `payload_len`. Matches the reference Hugging Face
/// `safetensors` invariant: first span starts at `0`, every subsequent span satisfies
/// `cur.start == prev_end`, and final `prev_end == payload_len` (when `spans` is empty,
/// requires `payload_len == 0`). Returns `Ok(())` or `model_header_malformed`. Performs no I/O.
fn verify_contiguous_spans(
    spans: &mut [(u64, u64)],
    payload_len: u64,
) -> Result<(), ModelReaderError> {
    spans.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut expected_start: u64 = 0;
    for &(start, end) in spans.iter() {
        if start != expected_start {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors tensor data_offsets are overlapping or non-contiguous",
            ));
        }
        expected_start = end;
    }
    if expected_start != payload_len {
        return Err(ModelReaderError::fatal(
            "model_header_malformed",
            "safetensors tensor data_offsets do not cover exact payload length",
        ));
    }
    Ok(())
}

/// Resolves all 22 official Safetensors wire `dtype` strings to exact bit widths and traits.
///
/// Accepts raw JSON string `raw`. Covers every dtype in `safetensors/src/tensor.rs` (`F4`,
/// `F6_E2M3`, `F6_E3M2`, `BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `F8_E8M0`, `F8_E4M3FNUZ`,
/// `F8_E5M2FNUZ`, `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `C64`, `F64`, `I64`, `U64`).
/// Returns `Some(SafetensorsDtype)` or `None` for unknown dtypes. Performs no I/O.
fn parse_safetensors_dtype(raw: &str) -> Option<SafetensorsDtype> {
    let (label, bits, is_integer_storage, is_quantized_dtype) = match raw {
        "F4" => ("F4", 4, false, true),
        "F6_E2M3" => ("F6_E2M3", 6, false, true),
        "F6_E3M2" => ("F6_E3M2", 6, false, true),
        "BOOL" => ("BOOL", 8, false, false),
        "U8" => ("U8", 8, true, false),
        "I8" => ("I8", 8, true, false),
        "F8_E5M2" => ("F8_E5M2", 8, false, true),
        "F8_E4M3" => ("F8_E4M3", 8, false, true),
        "F8_E8M0" => ("F8_E8M0", 8, false, true),
        "F8_E4M3FNUZ" => ("F8_E4M3FNUZ", 8, false, true),
        "F8_E5M2FNUZ" => ("F8_E5M2FNUZ", 8, false, true),
        "I16" => ("I16", 16, true, false),
        "U16" => ("U16", 16, true, false),
        "F16" => ("F16", 16, false, false),
        "BF16" => ("BF16", 16, false, false),
        "I32" => ("I32", 32, true, false),
        "U32" => ("U32", 32, true, false),
        "F32" => ("F32", 32, false, false),
        "C64" => ("C64", 64, false, false),
        "F64" => ("F64", 64, false, false),
        "I64" => ("I64", 64, true, false),
        "U64" => ("U64", 64, true, false),
        _ => return None,
    };
    Some(SafetensorsDtype {
        label,
        bits,
        is_integer_storage,
        is_quantized_dtype,
    })
}

/// Computes the exact expected payload byte size for `elem_count` elements of `dtype`.
///
/// Accepts `elem_count` and validated `dtype`. Uses overflow-checked `elem_count * (bits / 8)`
/// for byte-aligned dtypes, and requires `(elem_count * bits) % 8 == 0` (exact byte alignment
/// without rounding up) for sub-byte dtypes (`F4`, `F6_E2M3`, `F6_E3M2`). Returns
/// `Ok(expected_bytes)` or `model_header_malformed` on overflow or unaligned bit width.
fn expected_tensor_bytes(
    elem_count: u64,
    dtype: SafetensorsDtype,
) -> Result<u64, ModelReaderError> {
    if dtype.bits.is_multiple_of(8) {
        elem_count.checked_mul(dtype.bits / 8).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors tensor byte length overflowed u64",
            )
        })
    } else {
        let total_bits = elem_count.checked_mul(dtype.bits).ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors sub-byte tensor bit length overflowed u64",
            )
        })?;
        if !total_bits.is_multiple_of(8) {
            return Err(ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors sub-byte tensor bit length is not divisible by 8",
            ));
        }
        Ok(total_bits / 8)
    }
}

/// Trims surrounding whitespace and returns `Some(String)` only when non-empty.
///
/// Accepts `value` string slice. Returns `Option<String>`. Performs no I/O and cannot fail.
fn trim_non_empty(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Checks whether a tensor name uses a recognized weight-tensor leaf suffix (`weight`, `qweight`, `weight_packed`, `B`).
///
/// Accepts UTF-8 tensor `name`. Returns `true` for weight-like leaf suffixes. Performs no I/O.
fn is_weight_like_tensor_name(name: &str) -> bool {
    matches!(name, "weight" | "qweight" | "weight_packed" | "B")
        || name.ends_with(".weight")
        || name.ends_with(".qweight")
        || name.ends_with(".weight_packed")
        || name.ends_with(".B")
}

/// Checks whether a tensor name carries an unambiguous quantization-specific auxiliary suffix or component.
///
/// Accepts UTF-8 tensor `name`. Matches `.absmax`, `.nested_absmax`, `.quant_map`,
/// `.nested_quant_map`, `.quant_state` (including `.quant_state.bitsandbytes__*`),
/// `.weight_scale_inv`, and `.weight_zero_point` (while `.qweight`, `.qzeros`, `.g_idx`,
/// and `.weight_packed` are handled as dedicated roles). Returns `bool`. Performs no I/O.
fn is_unambiguous_quant_aux_name(name: &str) -> bool {
    if name.starts_with("quant_state.") || name.contains(".quant_state.") {
        return true;
    }
    let leaf = name.rsplit('.').next().unwrap_or(name);
    matches!(
        leaf,
        "absmax"
            | "nested_absmax"
            | "quant_map"
            | "nested_quant_map"
            | "quant_state"
            | "weight_scale_inv"
            | "weight_zero_point"
    )
}

/// Checks whether a tensor name carries a generic/ambiguous auxiliary suffix that requires corroboration.
///
/// Accepts UTF-8 tensor `name`. Matches `.scale`, `.zeros`, `.zero_point`, `.weight_scale`,
/// `.input_scale`, `.k_scale`, `.v_scale`, `.q_scale`, `.o_scale`, `.act_scale`, and
/// `.weight_shape` (while `.scales` is handled as [`QuantTensorRole::Scales`]). These names
/// can occur in ordinary unquantized float models (for example learned normalization scales)
/// and only indicate quantization when corroborated by quantized dtypes, `*.qweight`, or
/// companion quantization config. Returns `bool`. Performs no I/O.
fn is_generic_quant_aux_name(name: &str) -> bool {
    let leaf = name.rsplit('.').next().unwrap_or(name);
    matches!(
        leaf,
        "scale"
            | "zeros"
            | "zero_point"
            | "weight_scale"
            | "input_scale"
            | "k_scale"
            | "v_scale"
            | "q_scale"
            | "o_scale"
            | "act_scale"
            | "weight_shape"
    )
}

/// Classifies a tensor name by quantization suffix and extracts its module prefix length.
///
/// Accepts UTF-8 tensor `name` slice. Recognizes `qweight`, `weight_packed`, `scales`,
/// `qzeros`, `g_idx`, `bias`, unambiguous quantization auxiliaries, and generic/ambiguous
/// auxiliaries without allocating. Returns [`QuantTensorRole`]. Performs no I/O.
fn classify_quant_tensor_role(name: &str) -> QuantTensorRole {
    if let Some(prefix) = name.strip_suffix(".qweight") {
        return QuantTensorRole::QWeight {
            prefix_len: prefix.len() as u32,
        };
    }
    if name == "qweight" {
        return QuantTensorRole::QWeight { prefix_len: 0 };
    }
    if name == "weight_packed" || name.ends_with(".weight_packed") {
        return QuantTensorRole::WeightPacked;
    }
    if let Some(prefix) = name.strip_suffix(".scales") {
        return QuantTensorRole::Scales {
            prefix_len: prefix.len() as u32,
        };
    }
    if name == "scales" {
        return QuantTensorRole::Scales { prefix_len: 0 };
    }
    if let Some(prefix) = name.strip_suffix(".qzeros") {
        return QuantTensorRole::QZeros {
            prefix_len: prefix.len() as u32,
        };
    }
    if name == "qzeros" {
        return QuantTensorRole::QZeros { prefix_len: 0 };
    }
    if let Some(prefix) = name.strip_suffix(".g_idx") {
        return QuantTensorRole::GIdx {
            prefix_len: prefix.len() as u32,
        };
    }
    if name == "g_idx" {
        return QuantTensorRole::GIdx { prefix_len: 0 };
    }
    if let Some(prefix) = name.strip_suffix(".bias") {
        return QuantTensorRole::Bias {
            prefix_len: prefix.len() as u32,
        };
    }
    if name == "bias" {
        return QuantTensorRole::Bias { prefix_len: 0 };
    }
    if is_unambiguous_quant_aux_name(name) {
        return QuantTensorRole::UnambiguousOtherAux;
    }
    if is_generic_quant_aux_name(name) {
        return QuantTensorRole::GenericOtherAux;
    }
    QuantTensorRole::Regular
}

/// Records packed-quantization counters and module-level layout geometry for one tensor.
///
/// Accepts mutable `state`, arena key location `(key_off, key_len)`, validated `dtype`,
/// and `shape`. Tracks unambiguous vs generic auxiliary flags, quantized dtype evidence,
/// packed/integer weight flags, and module geometry inside `state.prefix_table` under
/// `state.budget`. Returns `Ok(())` or error.
fn record_quant_stats(
    state: &mut SafetensorsParseState,
    key_off: u32,
    key_len: u32,
    dtype: SafetensorsDtype,
    shape: TensorShapeInfo,
) -> Result<(), ModelReaderError> {
    let elem_count = shape.elem_count;
    state.quant_stats.raw_parameter_count = state
        .quant_stats
        .raw_parameter_count
        .checked_add(elem_count)
        .ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors cumulative parameter count overflowed u64",
            )
        })?;

    let (role, is_packed_or_int_weight) = {
        let name_bytes = state.key_arena.slice(key_off, key_len);
        let name = std::str::from_utf8(name_bytes).unwrap_or("");
        let role = classify_quant_tensor_role(name);
        let packed_or_int = dtype.bits < 8
            || (dtype.is_integer_storage && dtype.bits <= 32 && is_weight_like_tensor_name(name));
        (role, packed_or_int)
    };

    if dtype.is_quantized_dtype || is_packed_or_int_weight {
        state.quant_stats.has_quantized_dtype_tensors = true;
    }
    if is_packed_or_int_weight {
        state.quant_stats.has_packed_or_integer_weight_tensors = true;
        if !matches!(role, QuantTensorRole::QWeight { .. }) {
            state.quant_stats.has_non_gptq_awq_quant_tensors = true;
        }
    }

    match role {
        QuantTensorRole::QWeight { prefix_len } => {
            state.quant_stats.has_unambiguous_quant_aux_tensors = true;
            state.quant_stats.qweight_tensor_count += 1;
            let bucket = match (dtype.is_integer_storage, dtype.bits) {
                (true, 32) => &mut state.quant_stats.qweight_32bit_elements,
                (true, 16) => &mut state.quant_stats.qweight_16bit_elements,
                (true, 8) => &mut state.quant_stats.qweight_8bit_elements,
                _ => &mut state.quant_stats.qweight_other_elements,
            };
            *bucket = bucket.checked_add(elem_count).ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "safetensors packed weight element count overflowed u64",
                )
            })?;

            let rec = state.prefix_table.get_or_insert_mut(
                &state.key_arena,
                key_off,
                prefix_len,
                &mut state.budget,
            )?;
            rec.has_qweight = true;
            rec.qweight_storage_bits = if dtype.is_integer_storage {
                dtype.bits as u16
            } else {
                0
            };
            rec.qweight_rank = shape.rank;
            rec.qweight_dim0 = shape.dim0;
            rec.qweight_dim1 = shape.dim1;
        }
        QuantTensorRole::WeightPacked => {
            state.has_non_standard_packed = true;
            state.quant_stats.has_unambiguous_quant_aux_tensors = true;
            state.quant_stats.has_non_gptq_awq_quant_tensors = true;
            state.quant_stats.qweight_tensor_count += 1;
            let bucket = match (dtype.is_integer_storage, dtype.bits) {
                (true, 32) => &mut state.quant_stats.qweight_32bit_elements,
                (true, 16) => &mut state.quant_stats.qweight_16bit_elements,
                (true, 8) => &mut state.quant_stats.qweight_8bit_elements,
                _ => &mut state.quant_stats.qweight_other_elements,
            };
            *bucket = bucket.checked_add(elem_count).ok_or_else(|| {
                ModelReaderError::fatal(
                    "model_header_malformed",
                    "safetensors packed weight element count overflowed u64",
                )
            })?;
        }
        QuantTensorRole::Scales { prefix_len } => {
            state.quant_stats.has_generic_quant_aux_tensors = true;
            add_quant_aux_elements(&mut state.quant_stats, elem_count)?;
            let rec = state.prefix_table.get_or_insert_mut(
                &state.key_arena,
                key_off,
                prefix_len,
                &mut state.budget,
            )?;
            rec.has_scales = true;
            rec.scales_rank = shape.rank;
            rec.scales_dim0 = shape.dim0;
            rec.scales_dim1 = shape.dim1;
        }
        QuantTensorRole::QZeros { prefix_len } => {
            state.quant_stats.has_unambiguous_quant_aux_tensors = true;
            add_quant_aux_elements(&mut state.quant_stats, elem_count)?;
            let rec = state.prefix_table.get_or_insert_mut(
                &state.key_arena,
                key_off,
                prefix_len,
                &mut state.budget,
            )?;
            rec.has_qzeros = true;
            rec.qzeros_rank = shape.rank;
            rec.qzeros_dim0 = shape.dim0;
            rec.qzeros_dim1 = shape.dim1;
        }
        QuantTensorRole::GIdx { prefix_len } => {
            state.quant_stats.has_unambiguous_quant_aux_tensors = true;
            add_quant_aux_elements(&mut state.quant_stats, elem_count)?;
            let rec = state.prefix_table.get_or_insert_mut(
                &state.key_arena,
                key_off,
                prefix_len,
                &mut state.budget,
            )?;
            rec.has_g_idx = true;
            rec.g_idx_rank = shape.rank;
            rec.g_idx_dim0 = shape.dim0;
        }
        QuantTensorRole::Bias { prefix_len } => {
            add_regular_elements(&mut state.quant_stats, elem_count)?;
            let rec = state.prefix_table.get_or_insert_mut(
                &state.key_arena,
                key_off,
                prefix_len,
                &mut state.budget,
            )?;
            rec.has_bias = true;
            rec.bias_rank = shape.rank;
            rec.bias_dim0 = shape.dim0;
        }
        QuantTensorRole::UnambiguousOtherAux => {
            state.quant_stats.has_unambiguous_quant_aux_tensors = true;
            state.quant_stats.has_non_gptq_awq_quant_tensors = true;
            add_quant_aux_elements(&mut state.quant_stats, elem_count)?;
        }
        QuantTensorRole::GenericOtherAux => {
            state.quant_stats.has_generic_quant_aux_tensors = true;
            state.quant_stats.has_non_gptq_awq_quant_tensors = true;
            add_quant_aux_elements(&mut state.quant_stats, elem_count)?;
        }
        QuantTensorRole::Regular => {
            add_regular_elements(&mut state.quant_stats, elem_count)?;
        }
    }
    Ok(())
}

/// Adds `elem_count` to `stats.quant_aux_elements` with checked overflow handling.
///
/// Accepts mutable `stats` and `elem_count`. Returns `Ok(())` or `model_header_malformed`
/// on `u64` overflow. Performs no I/O.
fn add_quant_aux_elements(
    stats: &mut SafetensorsPackedQuantStats,
    elem_count: u64,
) -> Result<(), ModelReaderError> {
    stats.quant_aux_elements = stats
        .quant_aux_elements
        .checked_add(elem_count)
        .ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors quantization auxiliary count overflowed u64",
            )
        })?;
    Ok(())
}

/// Adds `elem_count` to `stats.regular_elements` with checked overflow handling.
///
/// Accepts mutable `stats` and `elem_count`. Returns `Ok(())` or `model_header_malformed`
/// on `u64` overflow. Performs no I/O.
fn add_regular_elements(
    stats: &mut SafetensorsPackedQuantStats,
    elem_count: u64,
) -> Result<(), ModelReaderError> {
    stats.regular_elements = stats
        .regular_elements
        .checked_add(elem_count)
        .ok_or_else(|| {
            ModelReaderError::fatal(
                "model_header_malformed",
                "safetensors regular tensor element count overflowed u64",
            )
        })?;
    Ok(())
}

/// Builds final [`ModelMetadata`] and [`ModelEmbeddedDescription`] from accumulated header state.
///
/// Accepts immutable reference to completed `state`. Emits `parameter_count = Some(raw)` ONLY
/// when no packed quantization weight tensors (`*.qweight` / `*.weight_packed`) are present;
/// when packed weight tensors exist, omits `parameter_count` (`None`) so raw storage counts
/// are never published as logical parameters. Returns `(model, description)`. Performs no I/O.
fn finalize_safetensors_metadata(
    state: &SafetensorsParseState,
) -> (ModelMetadata, ModelEmbeddedDescription) {
    let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);

    if let Some(arch) = &state.architecture {
        model.architecture = Some(arch.clone());
        model
            .sources
            .insert("architecture".to_string(), ModelFactSource::BinaryHeader);
    }
    if let Some(license) = state.license.as_ref().or(state.modelspec_license.as_ref()) {
        model.license = Some(license.clone());
        model
            .sources
            .insert("license".to_string(), ModelFactSource::BinaryHeader);
    }
    if let Some(base_model) = &state.base_model {
        model.base_model = Some(base_model.clone());
        model
            .sources
            .insert("base_model".to_string(), ModelFactSource::BinaryHeader);
    }
    if state.tensor_count > 0 && !state.quant_stats.has_effective_quant_aux_tensors(false) {
        model.parameter_count = Some(state.quant_stats.raw_parameter_count);
        model
            .sources
            .insert("parameter_count".to_string(), ModelFactSource::BinaryHeader);
    }
    if !state.dtypes.is_empty() {
        model.dtypes = state.dtypes.clone();
        model
            .sources
            .insert("dtypes".to_string(), ModelFactSource::BinaryHeader);
    }
    if state.quant_stats.has_corroborated_quant_evidence(false) {
        model.capabilities.push("quantized".to_string());
        model
            .sources
            .insert("capabilities".to_string(), ModelFactSource::BinaryHeader);
    }

    let description = ModelEmbeddedDescription {
        title: state.title.clone(),
        authors: Vec::new(),
        producer: state.producer.clone(),
    };

    (model, description)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::io::{Cursor, SeekFrom};
    use std::rc::Rc;

    /// Read+Seek wrapper recording the highest byte offset touched during Safetensors parsing.
    struct TrackedReader {
        inner: Cursor<Vec<u8>>,
        max_read_end: Rc<RefCell<u64>>,
        seek_calls: Rc<RefCell<usize>>,
    }

    impl TrackedReader {
        /// Wraps `bytes` in a tracked reader with shared byte-range and seek counters.
        ///
        /// Accepts owned `bytes`. Returns `(TrackedReader, max_read_end, seek_calls)`.
        /// Performs no I/O and cannot fail.
        fn new(bytes: Vec<u8>) -> (Self, Rc<RefCell<u64>>, Rc<RefCell<usize>>) {
            let max_read_end = Rc::new(RefCell::new(0u64));
            let seek_calls = Rc::new(RefCell::new(0usize));
            (
                Self {
                    inner: Cursor::new(bytes),
                    max_read_end: Rc::clone(&max_read_end),
                    seek_calls: Rc::clone(&seek_calls),
                },
                max_read_end,
                seek_calls,
            )
        }
    }

    impl Read for TrackedReader {
        /// Reads from the inner buffer and records the furthest byte offset read.
        ///
        /// Accepts `&mut self` and destination `buf`. Returns bytes read or I/O error.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            if n > 0 {
                let end = start + n as u64;
                let mut high = self.max_read_end.borrow_mut();
                if end > *high {
                    *high = end;
                }
            }
            Ok(n)
        }
    }

    impl Seek for TrackedReader {
        /// Seeks the inner cursor while counting every OS seek call.
        ///
        /// Accepts `&mut self` and `pos`. Returns new offset or I/O error.
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            *self.seek_calls.borrow_mut() += 1;
            self.inner.seek(pos)
        }
    }

    /// Frames a raw JSON header string with an 8-byte LE length prefix and dummy payload bytes.
    ///
    /// Accepts `header_json` and `payload_len`. Returns `(full_bytes, header_end_offset)`.
    /// Performs no I/O and cannot fail.
    fn build_safetensors(header_json: &str, payload_len: usize) -> (Vec<u8>, u64) {
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload_len);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        let header_end = out.len() as u64;
        out.resize(out.len() + payload_len, 0xCC);
        (out, header_end)
    }

    /// Verifies standard BF16/F32 Safetensors parsing, `__metadata__` (including escapes), and zero payload reads.
    ///
    /// Accepts no arguments. Panics if `max_read_end` exceeds `8 + header_len` or fields mismatch.
    #[test]
    fn safetensors_parses_header_metadata_and_reads_zero_payload_bytes() {
        let header = r#"{
            "__metadata__": {
                "format": "pt",
                "license": "apache-2.0",
                "base_model": "Qwen\/Qwen3-8B",
                "modelspec.title": "Qwen3 \u0038B \uD83D\uDE80",
                "modelspec.architecture": "qwen3",
                "ignored_prompt": "DO_NOT_EMIT_THIS_SECRET"
            },
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [16, 8],
                "data_offsets": [0, 256]
            },
            "model.norm.weight": {
                "dtype": "F32",
                "shape": [8],
                "data_offsets": [256, 288]
            }
        }   "#;

        let (bytes, header_end) = build_safetensors(header, 288);
        let file_len = bytes.len() as u64;
        let (tracked, max_read_end, seek_calls) = TrackedReader::new(bytes);

        let parsed = parse_safetensors(tracked, file_len).expect("valid safetensors should parse");
        assert_eq!(*max_read_end.borrow(), header_end);
        assert_eq!(*seek_calls.borrow(), 0);
        assert_eq!(parsed.counters.metadata_bytes_examined, header_end);
        assert_eq!(parsed.counters.seeks_issued, 0);

        assert_eq!(parsed.model.format, ModelFormatKind::Safetensors);
        assert_eq!(parsed.model.architecture.as_deref(), Some("qwen3"));
        assert_eq!(parsed.model.license.as_deref(), Some("apache-2.0"));
        assert_eq!(parsed.model.base_model.as_deref(), Some("Qwen/Qwen3-8B"));
        assert_eq!(parsed.tensor_count, Some(2));
        assert_eq!(parsed.model.parameter_count, Some(16 * 8 + 8));
        assert_eq!(parsed.model.dtypes.get("BF16"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("F32"), Some(&1));
        assert_eq!(parsed.description.producer.as_deref(), Some("pt"));
        assert_eq!(parsed.description.title.as_deref(), Some("Qwen3 8B 🚀"));

        let json = serde_json::to_string(&parsed.model).expect("serialize model");
        assert!(!json.contains("DO_NOT_EMIT_THIS_SECRET"));
    }

    /// Verifies 0-rank scalars, empty tensors, sub-byte `F4`, and newly added official dtypes (`F8_E8M0`, `F8_E4M3FNUZ`, `F8_E5M2FNUZ`, `C64`).
    ///
    /// Accepts no arguments. Panics if any official dtype width or scalar/empty accounting fails.
    #[test]
    fn safetensors_handles_scalars_empty_and_all_new_official_dtypes() {
        let header = r#"{
            "scalar_bias": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "empty_tensor": {"dtype": "BF16", "shape": [4, 0, 8], "data_offsets": [4, 4]},
            "fp4_block": {"dtype": "F4", "shape": [2, 4], "data_offsets": [4, 8]},
            "e8m0_scales": {"dtype": "F8_E8M0", "shape": [4], "data_offsets": [8, 12]},
            "fp8_fnuz_1": {"dtype": "F8_E4M3FNUZ", "shape": [2], "data_offsets": [12, 14]},
            "fp8_fnuz_2": {"dtype": "F8_E5M2FNUZ", "shape": [2], "data_offsets": [14, 16]},
            "complex64": {"dtype": "C64", "shape": [2], "data_offsets": [16, 32]}
        }"#;
        let (bytes, header_end) = build_safetensors(header, 32);
        let file_len = bytes.len() as u64;
        let (tracked, max_read_end, _) = TrackedReader::new(bytes);

        let parsed = parse_safetensors(tracked, file_len)
            .expect("all official safetensors dtypes should parse");
        assert_eq!(*max_read_end.borrow(), header_end);
        assert_eq!(parsed.tensor_count, Some(7));
        // 1 + 0 + 8 + 4 + 2 + 2 + 2 = 19 elements.
        assert_eq!(parsed.model.parameter_count, Some(19));
        assert_eq!(parsed.model.dtypes.get("F8_E8M0"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("F8_E4M3FNUZ"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("F8_E5M2FNUZ"), Some(&1));
        assert_eq!(parsed.model.dtypes.get("C64"), Some(&1));
        assert_eq!(parsed.model.capabilities, vec!["quantized"]);
    }

    /// Verifies GPTQ requires `g_idx` when `pack_factor > 1`, AWQ requires `scales` or `bias`, and raw parse omits `parameter_count`.
    ///
    /// Accepts no arguments. Panics if GPTQ without `g_idx` emits a count, or valid GPTQ/AWQ counts mismatch.
    #[test]
    fn safetensors_gptq_requires_g_idx_and_awq_requires_scales_or_bias() {
        let qweight_bytes = 4096u64 * 512 * 4;
        let qzeros_bytes = 32u64 * 512 * 4;
        let scales_bytes = 32u64 * 4096 * 2;
        let norm_bytes = 4096u64 * 2;
        let g_idx_bytes = 4096u64 * 4;

        let o1 = qweight_bytes;
        let o2 = o1 + qzeros_bytes;
        let o3 = o2 + scales_bytes;
        let o4 = o3 + norm_bytes;
        let o5 = o4 + g_idx_bytes;

        // 1. GPTQ WITHOUT g_idx MUST omit logical parameter count (padding ambiguity!).
        let gptq_no_gidx = format!(
            r#"{{
                "layers.0.mlp.gate_proj.qweight": {{"dtype": "I32", "shape": [512, 4096], "data_offsets": [0, {o1}]}},
                "layers.0.mlp.gate_proj.qzeros": {{"dtype": "I32", "shape": [32, 512], "data_offsets": [{o1}, {o2}]}},
                "layers.0.mlp.gate_proj.scales": {{"dtype": "F16", "shape": [32, 4096], "data_offsets": [{o2}, {o3}]}},
                "layers.0.post_norm.weight": {{"dtype": "F16", "shape": [4096], "data_offsets": [{o3}, {o4}]}}
            }}"#
        );
        let gb = gptq_no_gidx.as_bytes();
        let mut gp = Vec::with_capacity(8 + gb.len());
        gp.extend_from_slice(&(gb.len() as u64).to_le_bytes());
        gp.extend_from_slice(gb);
        let gd_no_gidx = parse_safetensors_detailed(Cursor::new(gp.clone()), gp.len() as u64 + o4)
            .expect("GPTQ header without g_idx should parse");
        assert_eq!(gd_no_gidx.result.model.parameter_count, None);
        assert_eq!(
            gd_no_gidx
                .quant_stats
                .compute_logical_parameter_count(4, "gptq"),
            None
        );

        // 2. GPTQ WITH valid g_idx (including padded 4095 input dim!) computes exact logical count `4095 * 4096 + 4096`!
        let g_idx_padded_bytes = 4095u64 * 4;
        let o5_padded = o4 + g_idx_padded_bytes;
        let gptq_with_gidx = format!(
            r#"{{
                "layers.0.mlp.gate_proj.qweight": {{"dtype": "I32", "shape": [512, 4096], "data_offsets": [0, {o1}]}},
                "layers.0.mlp.gate_proj.qzeros": {{"dtype": "I32", "shape": [32, 512], "data_offsets": [{o1}, {o2}]}},
                "layers.0.mlp.gate_proj.scales": {{"dtype": "F16", "shape": [32, 4096], "data_offsets": [{o2}, {o3}]}},
                "layers.0.post_norm.weight": {{"dtype": "F16", "shape": [4096], "data_offsets": [{o3}, {o4}]}},
                "layers.0.mlp.gate_proj.g_idx": {{"dtype": "I32", "shape": [4095], "data_offsets": [{o4}, {o5_padded}]}}
            }}"#
        );
        let gwb = gptq_with_gidx.as_bytes();
        let mut gwp = Vec::with_capacity(8 + gwb.len());
        gwp.extend_from_slice(&(gwb.len() as u64).to_le_bytes());
        gwp.extend_from_slice(gwb);
        let gd_padded =
            parse_safetensors_detailed(Cursor::new(gwp.clone()), gwp.len() as u64 + o5_padded)
                .expect("GPTQ header with padded g_idx should parse");
        assert_eq!(gd_padded.result.model.parameter_count, None);
        assert_eq!(
            gd_padded
                .quant_stats
                .compute_logical_parameter_count(4, "gptq"),
            Some(4095 * 4096 + 4096)
        );
        assert_eq!(
            gd_padded
                .quant_stats
                .compute_logical_parameter_count(3, "gptq"),
            None
        );

        // 3. AWQ WITH scales (`[32, 4096]`) proves exact logical count; AWQ with `bias` only also works; AWQ with neither omits!
        let awq_with_scales = format!(
            r#"{{
                "layers.0.self_attn.q_proj.qweight": {{"dtype": "I32", "shape": [4096, 512], "data_offsets": [0, {o1}]}},
                "layers.0.self_attn.q_proj.qzeros": {{"dtype": "I32", "shape": [32, 512], "data_offsets": [{o1}, {o2}]}},
                "layers.0.self_attn.q_proj.scales": {{"dtype": "F16", "shape": [32, 4096], "data_offsets": [{o2}, {o3}]}},
                "layers.0.input_layernorm.weight": {{"dtype": "F16", "shape": [4096], "data_offsets": [{o3}, {o4}]}}
            }}"#
        );
        let ab = awq_with_scales.as_bytes();
        let mut ap = Vec::with_capacity(8 + ab.len());
        ap.extend_from_slice(&(ab.len() as u64).to_le_bytes());
        ap.extend_from_slice(ab);
        let (tracked, max_read_end, _) = TrackedReader::new(ap.clone());
        let ad = parse_safetensors_detailed(tracked, ap.len() as u64 + o4)
            .expect("AWQ with scales should parse");
        assert_eq!(*max_read_end.borrow(), ap.len() as u64);
        assert_eq!(ad.result.model.parameter_count, None);
        assert_eq!(
            ad.quant_stats.compute_logical_parameter_count(4, "awq"),
            Some(4096 * 4096 + 4096)
        );

        // AWQ with bias witness only (`qweight [16, 4] I32`, `bias [32] F16` -> 32.div_ceil(8) == 4).
        let awq_bias_only = r#"{
            "proj.qweight": {"dtype": "I32", "shape": [16, 4], "data_offsets": [0, 256]},
            "proj.bias": {"dtype": "F16", "shape": [32], "data_offsets": [256, 320]}
        }"#;
        let (bb, _) = build_safetensors(awq_bias_only, 320);
        let bd = parse_safetensors_detailed(Cursor::new(bb.clone()), bb.len() as u64)
            .expect("AWQ with bias witness should parse");
        assert_eq!(bd.result.model.parameter_count, None);
        assert_eq!(
            bd.quant_stats.compute_logical_parameter_count(4, "awq"),
            Some(16 * 32 + 32)
        );

        // AWQ without scales or bias omits parameter count.
        let awq_no_witness =
            r#"{"proj.qweight": {"dtype": "I32", "shape": [16, 4], "data_offsets": [0, 256]}}"#;
        let (nb, _) = build_safetensors(awq_no_witness, 256);
        let nd = parse_safetensors_detailed(Cursor::new(nb.clone()), nb.len() as u64)
            .expect("orphan qweight header parses");
        assert_eq!(nd.result.model.parameter_count, None);
        assert_eq!(
            nd.quant_stats.compute_logical_parameter_count(4, "awq"),
            None
        );
        let _ = o5;
    }

    /// Verifies gap rejection, unindexed trailing payload rejection, and non-byte-aligned sub-byte rejection.
    ///
    /// Accepts no arguments. Panics if any non-contiguous or unaligned input succeeds.
    #[test]
    fn safetensors_rejects_gaps_trailing_payload_and_unaligned_sub_byte_dtypes() {
        let gap = r#"{
            "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}
        }"#;
        let (bytes, _) = build_safetensors(gap, 12);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        let trailing = r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#;
        let (bytes, _) = build_safetensors(trailing, 8);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        let (bytes, _) = build_safetensors("{}", 4);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        let unaligned_f4 = r#"{"a": {"dtype": "F4", "shape": [3], "data_offsets": [0, 2]}}"#;
        let (bytes, _) = build_safetensors(unaligned_f4, 2);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        let unaligned_f6 = r#"{"a": {"dtype": "F6_E2M3", "shape": [3], "data_offsets": [0, 3]}}"#;
        let (bytes, _) = build_safetensors(unaligned_f6, 3);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
    }

    /// Verifies non-string unrecognized `__metadata__` values, huge malformed string amplification, duplicates, and caps.
    ///
    /// Accepts no arguments. Panics if any adversarial input succeeds, leaks content in errors, or misreports codes.
    #[test]
    fn safetensors_rejects_non_string_metadata_huge_malformed_strings_duplicates_and_caps() {
        // Unrecognized __metadata__ key with non-string value (number / object / array / bool / null) rejected!
        for bad_meta in [
            r#"{"__metadata__": {"custom_num": 123}}"#,
            r#"{"__metadata__": {"custom_obj": {"nested": "x"}}}"#,
            r#"{"__metadata__": {"custom_arr": ["a"]}}"#,
            r#"{"__metadata__": {"custom_bool": true}}"#,
            r#"{"__metadata__": {"custom_null": null}}"#,
        ] {
            let (bytes, _) = build_safetensors(bad_meta, 0);
            let err =
                parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
            assert_eq!(err.code, "model_header_malformed");
        }

        // Huge malformed string where tensor descriptor map is expected fails cleanly with zero amplification!
        let huge_str = "A".repeat(2 * 1024 * 1024);
        let huge_malformed = format!(r#"{{"t": "{huge_str}"}}"#);
        let (bytes, _) = build_safetensors(&huge_malformed, 0);
        let (tracked, max_read_end, _) = TrackedReader::new(bytes.clone());
        let err = parse_safetensors(tracked, bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");
        assert!(err.message.len() < 128, "error message must remain static");
        assert!(!err.message.contains("AAAA"));
        // Fails at the opening `"` without streaming the entire 2 MiB string!
        assert!(*max_read_end.borrow() <= (8 + SAFETENSORS_STREAM_BUF_SIZE) as u64);

        // Duplicate tensor key rejected.
        let dup_tensor = r#"{
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}
        }"#;
        let (bytes, _) = build_safetensors(dup_tensor, 8);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Duplicate __metadata__ key rejected.
        let dup_meta = r#"{
            "__metadata__": {"format": "pt"},
            "__metadata__": {"format": "flax"}
        }"#;
        let (bytes, _) = build_safetensors(dup_meta, 0);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Overlapping data_offsets rejected.
        let overlap = r#"{
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}
        }"#;
        let (bytes, _) = build_safetensors(overlap, 12);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Out-of-bounds data_offsets rejected.
        let oob = r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#;
        let (bytes, _) = build_safetensors(oob, 4);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Byte-width mismatch rejected.
        let bad_width = r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#;
        let (bytes, _) = build_safetensors(bad_width, 4);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Unknown dtype rejected.
        let bad_dtype = r#"{"a": {"dtype": "BOGUS", "shape": [1], "data_offsets": [0, 4]}}"#;
        let (bytes, _) = build_safetensors(bad_dtype, 4);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_malformed");

        // Header > 32 MiB and u64::MAX rejected with model_header_cap_exceeded.
        let mut oversized = Vec::new();
        oversized.extend_from_slice(&(SAFETENSORS_MAX_HEADER_BYTES + 1).to_le_bytes());
        oversized.extend_from_slice(b"{}");
        let err = parse_safetensors(Cursor::new(oversized), SAFETENSORS_MAX_HEADER_BYTES + 1024)
            .unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        let mut max_len = Vec::new();
        max_len.extend_from_slice(&u64::MAX.to_le_bytes());
        max_len.extend_from_slice(b"{}");
        let err = parse_safetensors(Cursor::new(max_len), 1024).unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        // Oversized > 4 KiB key rejected DURING scanning with model_header_cap_exceeded.
        let big_key = "k".repeat(MAX_SAFETENSORS_KEY_BYTES + 1);
        let over_key =
            format!(r#"{{"{big_key}": {{"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}}}"#);
        let (bytes, _) = build_safetensors(&over_key, 1);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        // > 1,024 __metadata__ entries rejected with model_header_cap_exceeded.
        let meta_entries: Vec<String> = (0..=MAX_METADATA_ENTRIES)
            .map(|i| format!(r#""k{i}":"v""#))
            .collect();
        let over_meta = format!(r#"{{"__metadata__":{{{}}}}}"#, meta_entries.join(","));
        let (bytes, _) = build_safetensors(&over_meta, 0);
        let err = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap_err();
        assert_eq!(err.code, "model_header_cap_exceeded");

        // Short file, trailing garbage, duplicate tensor field, rank > 16, lone surrogate rejected.
        assert_eq!(
            parse_safetensors(Cursor::new(vec![0u8; 9]), 9)
                .unwrap_err()
                .code,
            "model_header_malformed"
        );
        let (bytes, _) = build_safetensors("{}XX", 0);
        assert_eq!(
            parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64)
                .unwrap_err()
                .code,
            "model_header_malformed"
        );
        let dup_field =
            r#"{"a": {"dtype": "F32", "dtype": "F16", "shape": [1], "data_offsets": [0, 4]}}"#;
        let (bytes, _) = build_safetensors(dup_field, 4);
        assert_eq!(
            parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64)
                .unwrap_err()
                .code,
            "model_header_malformed"
        );
        let deep_rank = r#"{"a": {"dtype": "U8", "shape": [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1], "data_offsets": [0, 1]}}"#;
        let (bytes, _) = build_safetensors(deep_rank, 1);
        assert_eq!(
            parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64)
                .unwrap_err()
                .code,
            "model_header_malformed"
        );
        let lone_surrogate = r#"{"__metadata__": {"bad": "\uD800"}}"#;
        let (bytes, _) = build_safetensors(lone_surrogate, 0);
        assert_eq!(
            parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64)
                .unwrap_err()
                .code,
            "model_header_malformed"
        );
    }

    /// Verifies `KeyArena` rehashing across 1,200 tensors and `modelspec.license` fallback.
    ///
    /// Accepts no arguments. Panics if arena rehashing drops keys, miscounts tensors, or fails license fallback.
    #[test]
    fn safetensors_arena_handles_many_tensors_and_modelspec_license_fallback() {
        let mut entries = vec![r#""__metadata__":{"modelspec.license":"mit"}"#.to_string()];
        let count = 1_200usize;
        for i in 0..count {
            let start = i * 4;
            let end = start + 4;
            entries.push(format!(
                r#""layer.{i}.weight":{{"dtype":"F32","shape":[1],"data_offsets":[{start},{end}]}}"#
            ));
        }
        let header = format!("{{{}}}", entries.join(","));
        let header_bytes = header.as_bytes();
        let mut prefix = Vec::with_capacity(8 + header_bytes.len());
        prefix.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        prefix.extend_from_slice(header_bytes);
        let virtual_file_len = (prefix.len() as u64) + (count as u64 * 4);
        let (tracked, max_read_end, _) = TrackedReader::new(prefix.clone());

        let parsed = parse_safetensors(tracked, virtual_file_len)
            .expect("1200-tensor safetensors should parse");
        assert_eq!(*max_read_end.borrow(), prefix.len() as u64);
        assert_eq!(parsed.tensor_count, Some(count as u64));
        assert_eq!(parsed.model.parameter_count, Some(count as u64));
        assert_eq!(parsed.model.license.as_deref(), Some("mit"));
    }

    /// Verifies bitsandbytes NF4, packed-quant config, unquantized BF16, and mixed GPTQ+absmax resolution.
    ///
    /// Accepts no arguments. Panics if raw packed storage or quant auxiliaries leak as `parameter_count`.
    #[test]
    fn safetensors_resolve_logical_parameter_count_guards_bitsandbytes_and_mixed_quant_layouts() {
        // 1. bitsandbytes NF4 (`U8` weight + `absmax` + `quant_state.bitsandbytes__nf4`) omits parameter_count.
        let bnb_header = r#"{
            "layer.0.weight": {"dtype": "U8", "shape": [2048, 1], "data_offsets": [0, 2048]},
            "layer.0.weight.absmax": {"dtype": "F32", "shape": [32], "data_offsets": [2048, 2176]},
            "layer.0.weight.quant_state.bitsandbytes__nf4": {"dtype": "U8", "shape": [64], "data_offsets": [2176, 2240]}
        }"#;
        let (bytes, _) = build_safetensors(bnb_header, 2240);
        let standalone = parse_safetensors(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("bnb header parses");
        assert_eq!(standalone.model.parameter_count, None);
        assert_eq!(standalone.model.capabilities, vec!["quantized"]);

        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("bnb detailed parses");
        assert!(detailed.quant_stats.has_quant_aux_tensors);
        assert!(detailed.quant_stats.has_packed_or_integer_weight_tensors);
        assert!(detailed.quant_stats.has_non_gptq_awq_quant_tensors);
        assert_eq!(
            detailed.quant_stats.resolve_logical_parameter_count(
                Some((4, "bitsandbytes")),
                true,
                true
            ),
            None
        );
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            None
        );

        // 2. Unquantized BF16 `layer.0.weight` + `layer.0.bias` keeps exact parameter_count.
        let bf16_header = r#"{
            "layer.0.weight": {"dtype": "BF16", "shape": [16, 8], "data_offsets": [0, 256]},
            "layer.0.bias": {"dtype": "BF16", "shape": [16], "data_offsets": [256, 288]}
        }"#;
        let (bytes, _) = build_safetensors(bf16_header, 288);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("bf16 header parses");
        assert!(!detailed.quant_stats.has_quant_aux_tensors);
        assert!(!detailed.quant_stats.has_packed_or_integer_weight_tensors);
        assert_eq!(detailed.result.model.parameter_count, Some(16 * 8 + 16));
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            Some(16 * 8 + 16)
        );

        // 3. Unquantized-looking `U8` `layer.0.weight` omits parameter_count when companion declares packed config.
        let u8_weight = r#"{
            "layer.0.weight": {"dtype": "U8", "shape": [16, 8], "data_offsets": [0, 128]}
        }"#;
        let (bytes, _) = build_safetensors(u8_weight, 128);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("u8 header parses");
        assert!(!detailed.quant_stats.has_quant_aux_tensors);
        assert!(detailed.quant_stats.has_packed_or_integer_weight_tensors);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, true, true),
            None
        );

        // 4. Proven GPTQ with g_idx returns exact logical count, while GPTQ + extra unmodeled `*.absmax` returns None!
        let gptq_clean = r#"{
            "layers.0.proj.qweight": {"dtype": "I32", "shape": [4, 16], "data_offsets": [0, 256]},
            "layers.0.proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [256, 288]},
            "layers.0.proj.g_idx": {"dtype": "I32", "shape": [32], "data_offsets": [288, 416]},
            "layers.0.norm.weight": {"dtype": "F16", "shape": [16], "data_offsets": [416, 448]}
        }"#;
        let (bytes, _) = build_safetensors(gptq_clean, 448);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("clean gptq parses");
        assert_eq!(detailed.result.model.parameter_count, None);
        assert!(detailed.quant_stats.has_quant_aux_tensors);
        assert!(!detailed.quant_stats.has_non_gptq_awq_quant_tensors);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(Some((4, "gptq")), true, true),
            Some(32 * 16 + 16)
        );

        let gptq_mixed_absmax = r#"{
            "layers.0.proj.qweight": {"dtype": "I32", "shape": [4, 16], "data_offsets": [0, 256]},
            "layers.0.proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [256, 288]},
            "layers.0.proj.g_idx": {"dtype": "I32", "shape": [32], "data_offsets": [288, 416]},
            "layers.1.weight.absmax": {"dtype": "F32", "shape": [8], "data_offsets": [416, 448]}
        }"#;
        let (bytes, _) = build_safetensors(gptq_mixed_absmax, 448);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("mixed gptq+absmax parses");
        assert!(detailed.quant_stats.has_non_gptq_awq_quant_tensors);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(Some((4, "gptq")), true, true),
            None
        );
        assert_eq!(
            detailed
                .quant_stats
                .compute_logical_parameter_count(4, "gptq"),
            None
        );
    }

    /// Verifies native per-element FP8/F4/I8 retention vs block-scaled FP8 (`weight_scale_inv`) and packed `U8` omission.
    ///
    /// Accepts no arguments. Panics if native per-element quantized checkpoints drop exact counts or aux-bearing checkpoints leak raw counts.
    #[test]
    fn safetensors_native_per_element_fp8_and_f4_retain_exact_count_while_aux_or_packed_omits() {
        // 1. Pure native per-element F8_E4M3 (zero quant aux tensors) with `has_packed_quant_config == false` retains exact count.
        let fp8_pure = r#"{
            "layer.0.weight": {"dtype": "F8_E4M3", "shape": [32, 16], "data_offsets": [0, 512]},
            "layer.0.bias": {"dtype": "BF16", "shape": [32], "data_offsets": [512, 576]}
        }"#;
        let (bytes, _) = build_safetensors(fp8_pure, 576);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("pure native FP8 header parses");
        assert!(!detailed.quant_stats.has_quant_aux_tensors);
        assert_eq!(detailed.result.model.parameter_count, Some(32 * 16 + 32));
        assert_eq!(detailed.result.model.capabilities, vec!["quantized"]);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            Some(32 * 16 + 32)
        );

        // Native F4 / F6_E2M3 with zero quant aux tensors and `has_packed_quant_config == false` retains exact logical count.
        let f4_pure = r#"{
            "layer.0.weight": {"dtype": "F4", "shape": [8, 4], "data_offsets": [0, 16]},
            "layer.1.weight": {"dtype": "F6_E2M3", "shape": [4, 2], "data_offsets": [16, 22]}
        }"#;
        let (bytes, _) = build_safetensors(f4_pure, 22);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("pure native F4/F6 header parses");
        assert!(!detailed.quant_stats.has_quant_aux_tensors);
        assert_eq!(detailed.result.model.parameter_count, Some(32 + 8));
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            Some(40)
        );

        // 2. F8_E4M3 WITH `layer.0.weight_scale_inv` aux tensor omits parameter_count (`None`).
        let fp8_scaled = r#"{
            "layer.0.weight": {"dtype": "F8_E4M3", "shape": [32, 16], "data_offsets": [0, 512]},
            "layer.0.weight_scale_inv": {"dtype": "F32", "shape": [2, 1], "data_offsets": [512, 520]}
        }"#;
        let (bytes, _) = build_safetensors(fp8_scaled, 520);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("block-scaled FP8 header parses");
        assert!(detailed.quant_stats.has_quant_aux_tensors);
        assert_eq!(detailed.result.model.parameter_count, None);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            None
        );

        // 3. Packed `U8` with `*.absmax` OR `has_packed_quant_config == true` omits parameter_count (`None`),
        //    whereas pure per-element `U8` with zero aux tensors and `has_packed_quant_config == false` keeps exact count.
        let u8_plain = r#"{
            "layer.0.weight": {"dtype": "U8", "shape": [16, 16], "data_offsets": [0, 256]}
        }"#;
        let (bytes, _) = build_safetensors(u8_plain, 256);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("plain U8 header parses");
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            Some(256)
        );
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, true, true),
            None
        );

        let u8_absmax = r#"{
            "layer.0.weight": {"dtype": "U8", "shape": [16, 16], "data_offsets": [0, 256]},
            "layer.0.weight.absmax": {"dtype": "F32", "shape": [4], "data_offsets": [256, 272]}
        }"#;
        let (bytes, _) = build_safetensors(u8_absmax, 272);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("absmax U8 header parses");
        assert_eq!(detailed.result.model.parameter_count, None);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            None
        );
    }

    /// Verifies ordinary F32 models with learned `.scale`/`.zeros` keep exact counts and no false `"quantized"` tag, while corroborated `.scale` triggers omission and `"quantized"`.
    ///
    /// Accepts no arguments. Panics if uncorroborated generic names drop counts or corroborated ones fail to trigger.
    #[test]
    fn ordinary_f32_scale_and_zeros_tensors_preserve_exact_count_and_no_quantized_capability() {
        // 1. Ordinary F32 checkpoint with learned `layer.0.scale` and `layer.0.zeros` and NO quant config.
        let f32_learned = r#"{
            "layer.0.weight": {"dtype": "F32", "shape": [16, 8], "data_offsets": [0, 512]},
            "layer.0.scale": {"dtype": "F32", "shape": [16], "data_offsets": [512, 576]},
            "layer.0.zeros": {"dtype": "F32", "shape": [16], "data_offsets": [576, 640]}
        }"#;
        let (bytes, _) = build_safetensors(f32_learned, 640);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("ordinary F32 model with learned scale/zeros parses");
        assert!(!detailed.quant_stats.has_unambiguous_quant_aux_tensors);
        assert!(detailed.quant_stats.has_generic_quant_aux_tensors);
        assert!(!detailed.quant_stats.has_quantized_dtype_tensors);
        assert!(!detailed.quant_stats.has_effective_quant_aux_tensors(false));
        assert!(!detailed.quant_stats.has_corroborated_quant_evidence(false));
        assert_eq!(
            detailed.result.model.parameter_count,
            Some(16 * 8 + 16 + 16)
        );
        assert!(detailed.result.model.capabilities.is_empty());
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            Some(16 * 8 + 16 + 16)
        );

        // 2. Same `layer.0.scale` corroborated by `has_any_quant_config == true` omits count and marks quantized!
        assert!(detailed.quant_stats.has_effective_quant_aux_tensors(true));
        assert!(detailed.quant_stats.has_corroborated_quant_evidence(true));
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, true),
            None
        );

        // 3. Same `layer.0.scale` paired with F8_E4M3 weights omits count and marks quantized even without config!
        let fp8_with_scale = r#"{
            "layer.0.weight": {"dtype": "F8_E4M3", "shape": [16, 8], "data_offsets": [0, 128]},
            "layer.0.scale": {"dtype": "F32", "shape": [16], "data_offsets": [128, 192]}
        }"#;
        let (bytes, _) = build_safetensors(fp8_with_scale, 192);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("FP8 with scale parses");
        assert!(detailed.quant_stats.has_quantized_dtype_tensors);
        assert!(detailed.quant_stats.has_effective_quant_aux_tensors(false));
        assert!(detailed.quant_stats.has_corroborated_quant_evidence(false));
        assert_eq!(detailed.result.model.parameter_count, None);
        assert_eq!(detailed.result.model.capabilities, vec!["quantized"]);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            None
        );

        // 4. Pure native F8_E4M3 WITHOUT `scale` or `weight_scale_inv` still retains exact count and `"quantized"`.
        let fp8_pure = r#"{
            "layer.0.weight": {"dtype": "F8_E4M3", "shape": [16, 8], "data_offsets": [0, 128]}
        }"#;
        let (bytes, _) = build_safetensors(fp8_pure, 128);
        let detailed = parse_safetensors_detailed(Cursor::new(bytes.clone()), bytes.len() as u64)
            .expect("pure FP8 parses");
        assert!(!detailed.quant_stats.has_effective_quant_aux_tensors(false));
        assert!(detailed.quant_stats.has_corroborated_quant_evidence(false));
        assert_eq!(detailed.result.model.parameter_count, Some(128));
        assert_eq!(detailed.result.model.capabilities, vec!["quantized"]);
        assert_eq!(
            detailed
                .quant_stats
                .resolve_logical_parameter_count(None, false, false),
            Some(128)
        );
    }
}
