//! Module: glassbox-inspect unified zero-content structural shape AST.
//! File: shape/ast.rs.
//! Responsibility: Define canonical shape types, deterministic reservoir telemetry, bounded AST accumulation with one-way map collapse, and RFC 6901 wildcard pointer projection.

use crate::reports::{Diagnostic, DiagnosticSeverity, DiagnosticStage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Default maximum nesting depth for structured documents (JSON, JSONL, YAML, TOML).
pub const MAX_DEPTH: usize = 64;
/// Maximum nesting depth for XML documents.
pub const XML_MAX_DEPTH: usize = 128;
/// Maximum number of retained unique AST nodes per profiled document.
pub const MAX_UNIQUE_NODES: usize = 16_384;
/// Maximum cumulative bytes of retained field/key names per profiled document (1 MiB).
pub const MAX_RETAINED_KEY_BYTES: usize = 1 << 20;
/// Distinct-key threshold above which a homogeneous object collapses into a `Map`.
pub const MAP_COLLAPSE_KEY_THRESHOLD: usize = 64;
/// Numerator for the 90% structural homogeneity threshold (`9 / 10`).
pub const MAP_COLLAPSE_HOMOGENEITY_NUM: usize = 9;
/// Denominator for the 90% structural homogeneity threshold (`9 / 10`).
pub const MAP_COLLAPSE_HOMOGENEITY_DEN: usize = 10;
/// Hard ceiling on distinct retained keys in a heterogeneous object.
pub const MAX_OBJECT_KEYS: usize = 1_024;
/// Fixed sample capacity for Algorithm R reservoir telemetry.
pub const RESERVOIR_CAPACITY: usize = 64;
/// Fixed deterministic seed (`"SHAPE_V1"`) for [`SplitMix64`] reservoir sampling.
pub const RESERVOIR_SEED: u64 = 0x5348_4150_455F_5631;
/// Upper bound in bytes (inclusive) for [`MagnitudeBand::Short`].
pub const MAGNITUDE_SHORT_MAX_BYTES: u64 = 32;
/// Upper bound in bytes (inclusive) for [`MagnitudeBand::Medium`].
pub const MAGNITUDE_MEDIUM_MAX_BYTES: u64 = 512;

/// FNV-1a 64-bit offset basis for deterministic structural signatures.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime multiplier for deterministic structural signatures.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Helper for serde to omit zero counts during serialization.
///
/// Accepts a reference to a `u64` counter. Returns `true` when `*value == 0`.
/// Performs no I/O and cannot fail.
fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Helper for serde to omit `false` truncation flags during serialization.
///
/// Accepts a reference to a boolean flag. Returns `true` when `!*value`.
/// Performs no I/O and cannot fail.
fn is_false(value: &bool) -> bool {
    !*value
}

/// Canonical data type assigned to leaf values, containers, and tabular columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalType {
    String,
    Integer,
    Float,
    Boolean,
    Null,
    Object,
    Array,
    Map,
    Mixed,
}

impl CanonicalType {
    /// Widens two scalar canonical types according to ADR-001 rules.
    ///
    /// Accepts two [`CanonicalType`] values. Identical types stay unchanged;
    /// `Null` never overwrites a non-null type; `Integer` + `Float` widens to
    /// `Float` in either order; any other combination widens to `Mixed`.
    /// Performs no I/O and cannot fail.
    pub fn widen_scalar(a: CanonicalType, b: CanonicalType) -> CanonicalType {
        if a == b {
            return a;
        }
        if a == CanonicalType::Null {
            return b;
        }
        if b == CanonicalType::Null {
            return a;
        }
        match (a, b) {
            (CanonicalType::Integer, CanonicalType::Float)
            | (CanonicalType::Float, CanonicalType::Integer) => CanonicalType::Float,
            _ => CanonicalType::Mixed,
        }
    }

    /// Returns a stable, platform-independent tag byte for structural hashing.
    ///
    /// Accepts `self`. Returns a unique byte per enum variant. Cannot fail.
    const fn tag_byte(self) -> u8 {
        match self {
            Self::String => 1,
            Self::Integer => 2,
            Self::Float => 3,
            Self::Boolean => 4,
            Self::Null => 5,
            Self::Object => 6,
            Self::Array => 7,
            Self::Map => 8,
            Self::Mixed => 9,
        }
    }
}

/// Contiguous byte-length magnitude band for observed scalar values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MagnitudeBand {
    Short,
    Medium,
    TextDump,
}

impl MagnitudeBand {
    /// Classifies a byte length into contiguous magnitude bands (`<= 32`, `33..=512`, `> 512`).
    ///
    /// Accepts an observed byte length. Returns [`MagnitudeBand::Short`],
    /// [`MagnitudeBand::Medium`], or [`MagnitudeBand::TextDump`]. Cannot fail.
    pub fn from_bytes(bytes: u64) -> Self {
        if bytes <= MAGNITUDE_SHORT_MAX_BYTES {
            Self::Short
        } else if bytes <= MAGNITUDE_MEDIUM_MAX_BYTES {
            Self::Medium
        } else {
            Self::TextDump
        }
    }
}

/// Zero-content byte-length and cardinality telemetry for a scalar leaf or column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeafTelemetry {
    pub count: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub null_count: u64,
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub median_bytes: u64,
    pub magnitude: MagnitudeBand,
}

/// Recursive zero-content structural AST node shared across hierarchical formats.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ShapeNode {
    Scalar {
        value_type: CanonicalType,
        telemetry: LeafTelemetry,
    },
    Object {
        field_order: Vec<String>,
        fields: BTreeMap<String, FieldEntry>,
        total_instances: u64,
        #[serde(default, skip_serializing_if = "is_false")]
        truncated: bool,
    },
    Map {
        key_count: u64,
        value_shape: Box<ShapeNode>,
        total_instances: u64,
    },
    Array {
        element_count: u64,
        min_length: u64,
        max_length: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        element_shape: Option<Box<ShapeNode>>,
        total_instances: u64,
    },
    Mixed {
        observed_types: Vec<CanonicalType>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        telemetry: Option<LeafTelemetry>,
    },
}

/// One named field inside a [`ShapeNode::Object`] with sparsity and child shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldEntry {
    pub presence_count: u64,
    pub shape: ShapeNode,
}

/// Container object kind for tabular and multi-table profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TabObjectKind {
    Sheet,
    Table,
    View,
    File,
}

/// Workbook sheet visibility for spreadsheet formats (XLSX/XLSM/ODS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SheetVisibility {
    Visible,
    Hidden,
    VeryHidden,
}

/// Zero-content column schema entry for delimited, spreadsheet, Parquet, and SQLite tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnShape {
    pub name: String,
    pub canonical_type: CanonicalType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nullable: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<LeafTelemetry>,
}

/// Zero-content schema for one table, worksheet, view, or flat tabular file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TabShape {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_kind: Option<TabObjectKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility: Option<SheetVisibility>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_groups: Option<u64>,
    pub column_count: usize,
    pub columns: Vec<ColumnShape>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<ShapeNode>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
}

/// Top-level zero-content structural profile emitted under `structure.shape` in schema v3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShapeProfile {
    Tree {
        root: ShapeNode,
        #[serde(default, skip_serializing_if = "is_false")]
        truncated: bool,
    },
    RecordStream {
        record_count: u64,
        uniform: bool,
        root: ShapeNode,
        #[serde(default, skip_serializing_if = "is_false")]
        truncated: bool,
    },
    MultiDoc {
        document_count: u64,
        uniform: bool,
        documents: Vec<ShapeNode>,
        #[serde(default, skip_serializing_if = "is_false")]
        truncated: bool,
    },
    Table {
        table: TabShape,
        #[serde(default, skip_serializing_if = "is_false")]
        truncated: bool,
    },
    MultiTable {
        tables: Vec<TabShape>,
        #[serde(default, skip_serializing_if = "is_false")]
        truncated: bool,
    },
}

/// Fixed-seed SplitMix64 generator used exclusively for deterministic reservoir sampling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new generator initialized with `seed`.
    ///
    /// Accepts a 64-bit seed. Returns a deterministic [`SplitMix64`] instance.
    /// Performs no allocation or I/O and cannot fail.
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next pseudo-random `u64`.
    ///
    /// Accepts `&mut self`. Returns a deterministically mixed 64-bit integer.
    /// Performs no I/O and cannot fail.
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a pseudo-random `u128` composed of two consecutive `next_u64` draws.
    ///
    /// Accepts `&mut self`. Returns a deterministic 128-bit integer for
    /// overflow-free weighted reservoir merges. Cannot fail.
    fn next_u128(&mut self) -> u128 {
        let hi = u128::from(self.next_u64());
        let lo = u128::from(self.next_u64());
        (hi << 64) | lo
    }
}

/// Deterministic 64-sample Algorithm R byte-length reservoir for leaf telemetry.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Reservoir64 {
    count: u64,
    null_count: u64,
    min_bytes: u64,
    max_bytes: u64,
    samples: Vec<u64>,
    rng: SplitMix64,
}

impl Default for Reservoir64 {
    /// Creates an empty reservoir seeded with [`RESERVOIR_SEED`].
    ///
    /// Accepts no parameters. Returns an empty [`Reservoir64`]. Cannot fail.
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
impl Reservoir64 {
    /// Creates an empty deterministic 64-sample reservoir.
    ///
    /// Accepts no parameters. Returns a [`Reservoir64`] seeded with [`RESERVOIR_SEED`].
    /// Performs no I/O and cannot fail.
    pub(crate) fn new() -> Self {
        Self {
            count: 0,
            null_count: 0,
            min_bytes: 0,
            max_bytes: 0,
            samples: Vec::new(),
            rng: SplitMix64::new(RESERVOIR_SEED),
        }
    }

    /// Creates a reservoir initialized with a single non-null byte-length observation.
    ///
    /// Accepts `bytes`, the byte length of the observed scalar. Returns a populated
    /// [`Reservoir64`]. Performs no I/O and cannot fail.
    pub(crate) fn with_sample(bytes: u64) -> Self {
        let mut r = Self::new();
        r.observe(bytes);
        r
    }

    /// Creates a reservoir initialized with a single null observation.
    ///
    /// Accepts no parameters. Returns a [`Reservoir64`] with `count = 1` and
    /// `null_count = 1`. Performs no I/O and cannot fail.
    pub(crate) fn with_null() -> Self {
        let mut r = Self::new();
        r.observe_null();
        r
    }

    /// Returns the number of non-null scalar observations recorded so far.
    ///
    /// Accepts `&self`. Returns `count - null_count` saturating at zero. Cannot fail.
    pub(crate) fn non_null_count(&self) -> u64 {
        self.count.saturating_sub(self.null_count)
    }

    /// Records one non-null scalar observation of `bytes` bytes using Algorithm R.
    ///
    /// Accepts `&mut self` and the UTF-8 or formatted byte length of a scalar
    /// value (never the value itself). Updates exact `count`, `min_bytes`,
    /// `max_bytes`, and the 64-sample reservoir deterministically. Cannot fail.
    pub(crate) fn observe(&mut self, bytes: u64) {
        let prev_non_null = self.non_null_count();
        self.count = self.count.saturating_add(1);
        let non_null = prev_non_null.saturating_add(1);
        if prev_non_null == 0 {
            self.min_bytes = bytes;
            self.max_bytes = bytes;
        } else {
            self.min_bytes = self.min_bytes.min(bytes);
            self.max_bytes = self.max_bytes.max(bytes);
        }
        if self.samples.len() < RESERVOIR_CAPACITY {
            self.samples.push(bytes);
        } else {
            let slot = (self.rng.next_u64() % non_null) as usize;
            if slot < RESERVOIR_CAPACITY {
                self.samples[slot] = bytes;
            }
        }
    }

    /// Records one null observation without perturbing non-null byte-length statistics.
    ///
    /// Accepts `&mut self`. Increments both `count` and `null_count`. Cannot fail.
    pub(crate) fn observe_null(&mut self) {
        self.count = self.count.saturating_add(1);
        self.null_count = self.null_count.saturating_add(1);
    }

    /// Deterministically merges another reservoir into `self`.
    ///
    /// Accepts `&mut self` and `other: &Reservoir64`. Preserves exact `count`,
    /// `null_count`, `min_bytes`, and `max_bytes`. When combined samples fit
    /// within [`RESERVOIR_CAPACITY`], takes the exact union; otherwise draws a
    /// weight-proportional sample of 64 entries using `self.rng`. Cannot fail.
    pub(crate) fn merge(&mut self, other: &Reservoir64) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let n1 = self.non_null_count();
        let n2 = other.non_null_count();
        self.count = self.count.saturating_add(other.count);
        self.null_count = self.null_count.saturating_add(other.null_count);

        if n2 == 0 {
            return;
        }
        if n1 == 0 {
            self.min_bytes = other.min_bytes;
            self.max_bytes = other.max_bytes;
            self.samples = other.samples.clone();
            return;
        }

        self.min_bytes = self.min_bytes.min(other.min_bytes);
        self.max_bytes = self.max_bytes.max(other.max_bytes);

        let k1 = self.samples.len();
        let k2 = other.samples.len();
        if k1 + k2 <= RESERVOIR_CAPACITY {
            self.samples.extend_from_slice(&other.samples);
            return;
        }

        let target = (k1 + k2).min(RESERVOIR_CAPACITY);
        let mut pool1 = self.samples.clone();
        let mut pool2 = other.samples.clone();
        let mut merged = Vec::with_capacity(target);
        let k1_u128 = k1.max(1) as u128;
        let k2_u128 = k2.max(1) as u128;

        for _ in 0..target {
            let rem1 = pool1.len();
            let rem2 = pool2.len();
            let take_first = if rem1 == 0 {
                false
            } else if rem2 == 0 {
                true
            } else {
                let w1 = u128::from(n1)
                    .saturating_mul(rem1 as u128)
                    .saturating_mul(k2_u128);
                let w2 = u128::from(n2)
                    .saturating_mul(rem2 as u128)
                    .saturating_mul(k1_u128);
                let total = w1.saturating_add(w2);
                if total == 0 {
                    true
                } else {
                    (self.rng.next_u128() % total) < w1
                }
            };

            if take_first {
                let idx = (self.rng.next_u64() as usize) % rem1;
                merged.push(pool1.swap_remove(idx));
            } else {
                let idx = (self.rng.next_u64() as usize) % rem2;
                merged.push(pool2.swap_remove(idx));
            }
        }
        self.samples = merged;
    }

    /// Finalizes the reservoir into serializable [`LeafTelemetry`].
    ///
    /// Accepts `&self`. Computes the lower-median byte length from sorted
    /// reservoir samples (`sorted[(len - 1) / 2]`) and maps `max_bytes` into
    /// [`MagnitudeBand`]. Returns zeroed byte lengths and `Short` when only
    /// nulls or zero observations were recorded. Cannot fail.
    pub(crate) fn finalize(&self) -> LeafTelemetry {
        if self.samples.is_empty() {
            return LeafTelemetry {
                count: self.count,
                null_count: self.null_count,
                min_bytes: 0,
                max_bytes: 0,
                median_bytes: 0,
                magnitude: MagnitudeBand::Short,
            };
        }
        let mut sorted = self.samples.clone();
        sorted.sort_unstable();
        let median_bytes = sorted[(sorted.len() - 1) / 2];
        LeafTelemetry {
            count: self.count,
            null_count: self.null_count,
            min_bytes: self.min_bytes,
            max_bytes: self.max_bytes,
            median_bytes,
            magnitude: MagnitudeBand::from_bytes(self.max_bytes),
        }
    }
}

/// Deterministic FNV-1a 64-bit hasher for canonical structural signatures.
struct Fnv64 {
    hash: u64,
}

impl Fnv64 {
    /// Starts a new FNV-1a 64-bit hash accumulator.
    ///
    /// Accepts no parameters. Returns an initialized [`Fnv64`]. Cannot fail.
    const fn new() -> Self {
        Self {
            hash: FNV_OFFSET_BASIS,
        }
    }

    /// Mixes one byte into the hash state.
    ///
    /// Accepts `&mut self` and one byte. Updates the FNV-1a state. Cannot fail.
    fn write_u8(&mut self, byte: u8) {
        self.hash ^= u64::from(byte);
        self.hash = self.hash.wrapping_mul(FNV_PRIME);
    }

    /// Mixes a byte slice into the hash state.
    ///
    /// Accepts `&mut self` and a byte slice. Updates the FNV-1a state. Cannot fail.
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    /// Mixes a little-endian `u64` into the hash state.
    ///
    /// Accepts `&mut self` and a 64-bit integer. Updates the FNV-1a state. Cannot fail.
    fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    /// Returns the finalized 64-bit FNV-1a digest.
    ///
    /// Accepts `self`. Returns the accumulated hash value. Cannot fail.
    const fn finish(self) -> u64 {
        self.hash
    }
}

/// Hashes a finalized [`ShapeNode`] structure into `hasher` ignoring counts and telemetry.
///
/// Accepts a finalized [`ShapeNode`] and mutable [`Fnv64`] hasher. Feeds only
/// structural discriminants, sorted field names, and child signatures. Cannot fail.
fn hash_shape_node(node: &ShapeNode, hasher: &mut Fnv64) {
    match node {
        ShapeNode::Scalar { value_type, .. } => {
            hasher.write_u8(0x01);
            hasher.write_u8(value_type.tag_byte());
        }
        ShapeNode::Object { fields, .. } => {
            hasher.write_u8(0x02);
            hasher.write_u64(fields.len() as u64);
            for (key, entry) in fields {
                hasher.write_u64(key.len() as u64);
                hasher.write_bytes(key.as_bytes());
                hash_shape_node(&entry.shape, hasher);
            }
        }
        ShapeNode::Map { value_shape, .. } => {
            hasher.write_u8(0x03);
            hash_shape_node(value_shape, hasher);
        }
        ShapeNode::Array { element_shape, .. } => {
            hasher.write_u8(0x04);
            match element_shape {
                Some(inner) => {
                    hasher.write_u8(1);
                    hash_shape_node(inner, hasher);
                }
                None => hasher.write_u8(0),
            }
        }
        ShapeNode::Mixed { observed_types, .. } => {
            hasher.write_u8(0x05);
            let sorted: BTreeSet<CanonicalType> = observed_types.iter().copied().collect();
            hasher.write_u64(sorted.len() as u64);
            for ty in sorted {
                hasher.write_u8(ty.tag_byte());
            }
        }
    }
}

/// Computes a deterministic canonical structural fingerprint for a finalized [`ShapeNode`].
///
/// Accepts a [`ShapeNode`] reference. Returns a platform-independent 64-bit
/// FNV-1a signature capturing node kinds, canonical types, and sorted object
/// field names while ignoring counts, truncation flags, and byte telemetry.
/// Performs no I/O and cannot fail.
pub fn structural_signature(node: &ShapeNode) -> u64 {
    let mut hasher = Fnv64::new();
    hash_shape_node(node, &mut hasher);
    hasher.finish()
}

/// Safety cap categories that can bound AST accumulation or streaming scans.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum CapHit {
    MaxDepth,
    UniqueNodes,
    RetainedKeyBytes,
    ObjectKeyCap,
    ScanBytes,
    AliasExpansions,
    AnchorCount,
    MultiDocCap,
}

impl CapHit {
    /// Returns the stable v3 diagnostic code associated with this cap.
    ///
    /// Accepts `self`. Returns `"shape_scan_cap_exceeded"` for scan byte limits
    /// and `"metadata_cap_exceeded"` for structural AST limits. Cannot fail.
    pub(crate) const fn diagnostic_code(self) -> &'static str {
        match self {
            Self::ScanBytes => "shape_scan_cap_exceeded",
            Self::MaxDepth
            | Self::UniqueNodes
            | Self::RetainedKeyBytes
            | Self::ObjectKeyCap
            | Self::AliasExpansions
            | Self::AnchorCount
            | Self::MultiDocCap => "metadata_cap_exceeded",
        }
    }

    /// Returns a content-free human-readable description of the cap that triggered.
    ///
    /// Accepts `self`. Returns a static diagnostic message. Cannot fail.
    pub(crate) const fn diagnostic_message(self) -> &'static str {
        match self {
            Self::ScanBytes => "streaming shape scan stopped at the configured byte limit",
            Self::MaxDepth => "structural shape profiling reached maximum nesting depth",
            Self::UniqueNodes => "structural shape profiling reached maximum unique AST nodes",
            Self::RetainedKeyBytes => {
                "structural shape profiling reached maximum retained key bytes"
            }
            Self::ObjectKeyCap => {
                "heterogeneous object reached maximum retained key count without collapsing to a map"
            }
            Self::AliasExpansions => "YAML alias expansion stopped at maximum expansion limit",
            Self::AnchorCount => "YAML anchor table reached maximum retained anchor count",
            Self::MultiDocCap => {
                "multi-document stream exceeded maximum distinct document shapes and folded remaining documents"
            }
        }
    }
}

/// Shared resource and safety-cap tracker for building bounded [`NodeAcc`] trees.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
#[derive(Debug, Clone)]
pub(crate) struct AstBudget {
    pub(crate) max_depth: usize,
    pub(crate) max_unique_nodes: usize,
    pub(crate) max_retained_key_bytes: usize,
    pub(crate) max_object_keys: usize,
    pub(crate) map_collapse_key_threshold: usize,
    unique_nodes: usize,
    retained_key_bytes: usize,
    total_scalars: u64,
    metadata_cap_hit: bool,
    scan_cap_hit: bool,
    caps_hit: BTreeSet<CapHit>,
}

impl Default for AstBudget {
    /// Creates an [`AstBudget`] pinned to all ADR-001/ADR-002 production caps.
    ///
    /// Accepts no parameters. Returns a budget with `max_depth = 64`,
    /// `max_unique_nodes = 16_384`, `max_retained_key_bytes = 1 MiB`,
    /// `max_object_keys = 1_024`, and `map_collapse_key_threshold = 64`.
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
impl AstBudget {
    /// Creates an [`AstBudget`] with default structured-format limits.
    ///
    /// Accepts no parameters. Returns a fresh budget initialized at zero usage.
    /// Performs no I/O and cannot fail.
    pub(crate) fn new() -> Self {
        Self {
            max_depth: MAX_DEPTH,
            max_unique_nodes: MAX_UNIQUE_NODES,
            max_retained_key_bytes: MAX_RETAINED_KEY_BYTES,
            max_object_keys: MAX_OBJECT_KEYS,
            map_collapse_key_threshold: MAP_COLLAPSE_KEY_THRESHOLD,
            unique_nodes: 0,
            retained_key_bytes: 0,
            total_scalars: 0,
            metadata_cap_hit: false,
            scan_cap_hit: false,
            caps_hit: BTreeSet::new(),
        }
    }

    /// Creates an [`AstBudget`] configured with the XML nesting cap (`128`).
    ///
    /// Accepts no parameters. Returns a budget whose `max_depth` is [`XML_MAX_DEPTH`].
    /// Performs no I/O and cannot fail.
    pub(crate) fn for_xml() -> Self {
        Self::new().with_max_depth(XML_MAX_DEPTH)
    }

    /// Overrides the maximum nesting depth on this budget.
    ///
    /// Accepts `max_depth` (clamped at most to [`XML_MAX_DEPTH`]). Returns the
    /// updated budget. Performs no I/O and cannot fail.
    pub(crate) fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.min(XML_MAX_DEPTH);
        self
    }

    /// Checks whether `depth` is within the configured maximum nesting depth.
    ///
    /// Accepts `&mut self` and the current 0-based or 1-based depth. Returns
    /// `true` when `depth <= self.max_depth`; otherwise records [`CapHit::MaxDepth`]
    /// and returns `false`. Cannot fail.
    pub(crate) fn check_depth(&mut self, depth: usize) -> bool {
        if depth <= self.max_depth {
            true
        } else {
            self.record_cap(CapHit::MaxDepth);
            false
        }
    }

    /// Charges one retained AST node against `max_unique_nodes`.
    ///
    /// Accepts `&mut self`. Returns `true` when the node fits within the cap;
    /// otherwise records [`CapHit::UniqueNodes`] and returns `false`. Cannot fail.
    pub(crate) fn charge_node(&mut self) -> bool {
        if self.unique_nodes < self.max_unique_nodes {
            self.unique_nodes += 1;
            true
        } else {
            self.record_cap(CapHit::UniqueNodes);
            false
        }
    }

    /// Releases `count` AST nodes reclaimed by map collapse or mixed conversion.
    ///
    /// Accepts `&mut self` and `count`. Subtracts saturating at zero. Cannot fail.
    pub(crate) fn release_nodes(&mut self, count: usize) {
        self.unique_nodes = self.unique_nodes.saturating_sub(count);
    }

    /// Charges `bytes` of retained object field names against `max_retained_key_bytes`.
    ///
    /// Accepts `&mut self` and key byte length. Returns `true` when the charge
    /// fits within the budget; otherwise records [`CapHit::RetainedKeyBytes`]
    /// and returns `false`. Cannot fail.
    pub(crate) fn charge_key_bytes(&mut self, bytes: usize) -> bool {
        match self.retained_key_bytes.checked_add(bytes) {
            Some(next) if next <= self.max_retained_key_bytes => {
                self.retained_key_bytes = next;
                true
            }
            _ => {
                self.record_cap(CapHit::RetainedKeyBytes);
                false
            }
        }
    }

    /// Releases `bytes` of retained field names reclaimed by map collapse or mixed conversion.
    ///
    /// Accepts `&mut self` and byte length. Subtracts saturating at zero. Cannot fail.
    pub(crate) fn release_key_bytes(&mut self, bytes: usize) {
        self.retained_key_bytes = self.retained_key_bytes.saturating_sub(bytes);
    }

    /// Records that a specific [`CapHit`] limit was reached.
    ///
    /// Accepts `&mut self` and `cap`. Marks `scan_cap_hit` for [`CapHit::ScanBytes`]
    /// and `metadata_cap_hit` for all structural/AST limits. Cannot fail.
    pub(crate) fn record_cap(&mut self, cap: CapHit) {
        self.caps_hit.insert(cap);
        if cap == CapHit::ScanBytes {
            self.scan_cap_hit = true;
        } else {
            self.metadata_cap_hit = true;
        }
    }

    /// Increments the total scalar observation counter.
    ///
    /// Accepts `&mut self`. Saturates on overflow. Cannot fail.
    pub(crate) fn record_scalar(&mut self) {
        self.total_scalars = self.total_scalars.saturating_add(1);
    }

    /// Adds `delta` to the total scalar observation counter.
    ///
    /// Accepts `&mut self` and `delta`. Saturates on overflow. Cannot fail.
    pub(crate) fn add_scalars(&mut self, delta: u64) {
        self.total_scalars = self.total_scalars.saturating_add(delta);
    }

    /// Returns the current retained unique node count.
    pub(crate) fn unique_nodes(&self) -> usize {
        self.unique_nodes
    }

    /// Returns the current retained key byte count.
    pub(crate) fn retained_key_bytes(&self) -> usize {
        self.retained_key_bytes
    }

    /// Returns the cumulative scalar count recorded against this budget.
    pub(crate) fn total_scalars(&self) -> u64 {
        self.total_scalars
    }

    /// Returns `true` if any structural/AST metadata cap was hit.
    pub(crate) fn metadata_cap_hit(&self) -> bool {
        self.metadata_cap_hit
    }

    /// Returns `true` if the streaming scan byte cap was hit.
    pub(crate) fn scan_cap_hit(&self) -> bool {
        self.scan_cap_hit
    }

    /// Returns `true` if either a scan cap or a metadata cap truncated profiling.
    pub(crate) fn truncated(&self) -> bool {
        self.metadata_cap_hit || self.scan_cap_hit
    }

    /// Returns the ordered set of all caps hit during profiling.
    pub(crate) fn caps_hit(&self) -> &BTreeSet<CapHit> {
        &self.caps_hit
    }

    /// Builds deduplicated, content-free warning diagnostics for all recorded cap hits.
    ///
    /// Accepts `&self`. Returns one [`Diagnostic`] per recorded [`CapHit`] in
    /// deterministic order. Performs no I/O and cannot fail.
    pub(crate) fn build_diagnostics(&self) -> Vec<Diagnostic> {
        self.caps_hit
            .iter()
            .map(|cap| shape_warning(cap.diagnostic_code(), cap.diagnostic_message()))
            .collect()
    }
}

/// Constructs a content-free warning diagnostic at [`DiagnosticStage::Metadata`].
///
/// Accepts a stable diagnostic code and human-readable message. Returns a
/// [`Diagnostic`] with `unit_index: None`. Cannot fail.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
pub(crate) fn shape_warning(code: &str, message: impl Into<String>) -> Diagnostic {
    Diagnostic {
        stage: DiagnosticStage::Metadata,
        severity: DiagnosticSeverity::Warning,
        code: code.to_owned(),
        message: message.into(),
        unit_index: None,
    }
}

/// Constructs a content-free info diagnostic at [`DiagnosticStage::Metadata`].
///
/// Accepts a stable diagnostic code and human-readable message. Returns a
/// [`Diagnostic`] with `unit_index: None`. Cannot fail.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
pub(crate) fn shape_info(code: &str, message: impl Into<String>) -> Diagnostic {
    Diagnostic {
        stage: DiagnosticStage::Metadata,
        severity: DiagnosticSeverity::Info,
        code: code.to_owned(),
        message: message.into(),
        unit_index: None,
    }
}

/// Uniform structured output returned by Wave 2 format profilers.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShapeResult {
    pub(crate) profile: ShapeProfile,
    pub(crate) truncated: bool,
    pub(crate) scan_cap_hit: bool,
    pub(crate) metadata_cap_hit: bool,
    pub(crate) diagnostics: Vec<Diagnostic>,
}

#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
impl ShapeResult {
    /// Constructs a [`ShapeResult`] from a finalized profile and its [`AstBudget`].
    ///
    /// Accepts a [`ShapeProfile`] and the [`AstBudget`] used while building it.
    /// Automatically populates `truncated`, `scan_cap_hit`, `metadata_cap_hit`,
    /// and cap-hit diagnostics. Performs no I/O and cannot fail.
    pub(crate) fn from_budget(profile: ShapeProfile, budget: &AstBudget) -> Self {
        Self {
            profile,
            truncated: budget.truncated(),
            scan_cap_hit: budget.scan_cap_hit(),
            metadata_cap_hit: budget.metadata_cap_hit(),
            diagnostics: budget.build_diagnostics(),
        }
    }

    /// Constructs a clean, non-truncated [`ShapeResult`] with no diagnostics.
    ///
    /// Accepts a finalized [`ShapeProfile`]. Returns a complete [`ShapeResult`].
    /// Performs no I/O and cannot fail.
    pub(crate) fn complete(profile: ShapeProfile) -> Self {
        Self {
            profile,
            truncated: false,
            scan_cap_hit: false,
            metadata_cap_hit: false,
            diagnostics: Vec::new(),
        }
    }
}

/// Mutable field accumulator holding presence count, cached signature, and child shape.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
#[derive(Debug, Clone)]
pub(crate) struct FieldAcc {
    pub(crate) presence_count: u64,
    pub(crate) signature: u64,
    pub(crate) shape: NodeAcc,
}

/// Mutable AST accumulator shared by streaming profilers (JSON, JSONL, XML, YAML, TOML).
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
#[derive(Debug, Clone)]
pub(crate) enum NodeAcc {
    Scalar {
        value_type: CanonicalType,
        telemetry: Reservoir64,
    },
    Object {
        field_order: Vec<String>,
        fields: BTreeMap<String, FieldAcc>,
        total_instances: u64,
        truncated: bool,
    },
    Map {
        key_count: u64,
        value_shape: Box<NodeAcc>,
        total_instances: u64,
    },
    Array {
        element_count: u64,
        min_length: u64,
        max_length: u64,
        element_shape: Option<Box<NodeAcc>>,
        total_instances: u64,
    },
    Mixed {
        observed_types: BTreeSet<CanonicalType>,
        telemetry: Option<Reservoir64>,
    },
}

#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
impl NodeAcc {
    /// Creates a scalar accumulator for one observed value of `value_type` and `byte_len`.
    ///
    /// Accepts a [`CanonicalType`] and byte length. For [`CanonicalType::Null`],
    /// records a null observation instead of a byte-length sample. Cannot fail.
    pub(crate) fn scalar(value_type: CanonicalType, byte_len: u64) -> Self {
        let telemetry = if value_type == CanonicalType::Null {
            Reservoir64::with_null()
        } else {
            Reservoir64::with_sample(byte_len)
        };
        Self::Scalar {
            value_type,
            telemetry,
        }
    }

    /// Creates a null scalar accumulator (`count = 1`, `null_count = 1`).
    ///
    /// Accepts no parameters. Returns a `Null` [`NodeAcc::Scalar`]. Cannot fail.
    pub(crate) fn null() -> Self {
        Self::scalar(CanonicalType::Null, 0)
    }

    /// Creates an empty object accumulator representing one object instance.
    ///
    /// Accepts no parameters. Returns an empty [`NodeAcc::Object`]. Cannot fail.
    pub(crate) fn empty_object() -> Self {
        Self::Object {
            field_order: Vec::new(),
            fields: BTreeMap::new(),
            total_instances: 1,
            truncated: false,
        }
    }

    /// Creates an empty array accumulator representing one empty array instance.
    ///
    /// Accepts no parameters. Returns an empty [`NodeAcc::Array`]. Cannot fail.
    pub(crate) fn empty_array() -> Self {
        Self::Array {
            element_count: 0,
            min_length: 0,
            max_length: 0,
            element_shape: None,
            total_instances: 1,
        }
    }

    /// Creates an array accumulator for one array instance of length `element_count`.
    ///
    /// Accepts `element_count` and an optional folded element shape. Returns a
    /// [`NodeAcc::Array`] with `min_length == max_length == element_count`. Cannot fail.
    pub(crate) fn array_of(element_count: u64, element_shape: Option<NodeAcc>) -> Self {
        Self::Array {
            element_count,
            min_length: element_count,
            max_length: element_count,
            element_shape: element_shape.map(Box::new),
            total_instances: 1,
        }
    }

    /// Returns the canonical type tag of this accumulator node.
    ///
    /// Accepts `&self`. Returns the matching [`CanonicalType`]. Cannot fail.
    pub(crate) fn canonical_type(&self) -> CanonicalType {
        match self {
            Self::Scalar { value_type, .. } => *value_type,
            Self::Object { .. } => CanonicalType::Object,
            Self::Map { .. } => CanonicalType::Map,
            Self::Array { .. } => CanonicalType::Array,
            Self::Mixed { .. } => CanonicalType::Mixed,
        }
    }

    /// Counts the total number of AST nodes in this subtree (including `self`).
    ///
    /// Accepts `&self`. Returns at least `1`. Performs no I/O and cannot fail.
    pub(crate) fn node_count(&self) -> usize {
        match self {
            Self::Scalar { .. } | Self::Mixed { .. } => 1,
            Self::Object { fields, .. } => {
                1usize.saturating_add(fields.values().map(|f| f.shape.node_count()).sum::<usize>())
            }
            Self::Map { value_shape, .. } => 1usize.saturating_add(value_shape.node_count()),
            Self::Array { element_shape, .. } => {
                1usize.saturating_add(element_shape.as_deref().map_or(0, Self::node_count))
            }
        }
    }

    /// Counts the total retained field-key bytes in this subtree.
    ///
    /// Accepts `&self`. Returns cumulative UTF-8 byte lengths of all keys stored
    /// in `Object` nodes within this subtree. Cannot fail.
    pub(crate) fn retained_key_bytes(&self) -> usize {
        match self {
            Self::Scalar { .. } | Self::Mixed { .. } => 0,
            Self::Object { fields, .. } => fields
                .iter()
                .map(|(k, f)| k.len().saturating_add(f.shape.retained_key_bytes()))
                .sum(),
            Self::Map { value_shape, .. } => value_shape.retained_key_bytes(),
            Self::Array { element_shape, .. } => {
                element_shape.as_deref().map_or(0, Self::retained_key_bytes)
            }
        }
    }

    /// Computes the deterministic canonical structural fingerprint matching [`structural_signature`].
    ///
    /// Accepts `&self`. Returns a 64-bit FNV-1a signature identical to calling
    /// [`structural_signature`] on [`finalize`]`(self.clone())`. Cannot fail.
    pub(crate) fn structural_signature(&self) -> u64 {
        let mut hasher = Fnv64::new();
        hash_node_acc(self, &mut hasher);
        hasher.finish()
    }

    /// Inserts or merges one named field into an `Object` or collapsed `Map` accumulator.
    ///
    /// Accepts `&mut self` (must be `Object` or `Map`), `key`, an uncharged
    /// `child` shape, `presence_delta` (`1` for a single instance), and the
    /// shared [`AstBudget`]. Enforces:
    /// - One-way collapse into [`NodeAcc::Map`] once `> 64` distinct keys are
    ///   reached and `>= 90%` share an identical structural signature (reclaiming
    ///   collapsed key bytes and excess nodes from `budget`).
    /// - Hard heterogeneous cap at [`AstBudget::max_object_keys`] (`1_024`),
    ///   setting `truncated = true` and recording [`CapHit::ObjectKeyCap`].
    /// - Node and retained-key-byte budgets before retaining any new key.
    ///
    /// Performs no I/O and never panics.
    pub(crate) fn insert_field(
        &mut self,
        key: String,
        child: NodeAcc,
        presence_delta: u64,
        budget: &mut AstBudget,
    ) {
        match self {
            Self::Map {
                key_count,
                value_shape,
                ..
            } => {
                *key_count = key_count.saturating_add(1);
                merge_node(value_shape, child, budget);
            }
            Self::Object {
                field_order,
                fields,
                total_instances,
                truncated,
            } => {
                if let Some(entry) = fields.get_mut(&key) {
                    entry.presence_count = entry.presence_count.saturating_add(presence_delta);
                    merge_node(&mut entry.shape, child, budget);
                    entry.signature = entry.shape.structural_signature();
                    return;
                }

                let child_sig = child.structural_signature();
                if fields.len() >= budget.map_collapse_key_threshold
                    && should_collapse_to_map(fields, child_sig)
                {
                    let instances = *total_instances;
                    let collapsed = collapse_object_fields_to_map(
                        field_order,
                        fields,
                        Some(child),
                        instances,
                        budget,
                    );
                    *self = collapsed;
                    return;
                }

                if fields.len() >= budget.max_object_keys {
                    *truncated = true;
                    budget.record_cap(CapHit::ObjectKeyCap);
                    return;
                }

                if !budget.charge_key_bytes(key.len()) {
                    *truncated = true;
                    return;
                }

                let Some(grafted) = graft_node(child, budget, false) else {
                    budget.release_key_bytes(key.len());
                    *truncated = true;
                    return;
                };
                let sig = grafted.structural_signature();
                field_order.push(key.clone());
                fields.insert(
                    key,
                    FieldAcc {
                        presence_count: presence_delta,
                        signature: sig,
                        shape: grafted,
                    },
                );
            }
            _ => {}
        }
    }

    /// Charges a newly constructed root accumulator's nodes and key bytes to `budget`.
    ///
    /// Accepts `self` and `&mut AstBudget`. Returns the grafted root node bounded
    /// by `budget`. Used when adopting a standalone root node as the primary AST.
    pub(crate) fn into_budgeted_root(self, budget: &mut AstBudget) -> Self {
        match graft_node(self, budget, false) {
            Some(node) => node,
            None => Self::null(),
        }
    }
}

/// Hashes a [`NodeAcc`] structure into `hasher` using the exact encoding as [`hash_shape_node`].
///
/// Accepts a [`NodeAcc`] and mutable [`Fnv64`] hasher. Cannot fail.
fn hash_node_acc(node: &NodeAcc, hasher: &mut Fnv64) {
    match node {
        NodeAcc::Scalar { value_type, .. } => {
            hasher.write_u8(0x01);
            hasher.write_u8(value_type.tag_byte());
        }
        NodeAcc::Object { fields, .. } => {
            hasher.write_u8(0x02);
            hasher.write_u64(fields.len() as u64);
            for (key, entry) in fields {
                hasher.write_u64(key.len() as u64);
                hasher.write_bytes(key.as_bytes());
                hash_node_acc(&entry.shape, hasher);
            }
        }
        NodeAcc::Map { value_shape, .. } => {
            hasher.write_u8(0x03);
            hash_node_acc(value_shape, hasher);
        }
        NodeAcc::Array { element_shape, .. } => {
            hasher.write_u8(0x04);
            match element_shape {
                Some(inner) => {
                    hasher.write_u8(1);
                    hash_node_acc(inner, hasher);
                }
                None => hasher.write_u8(0),
            }
        }
        NodeAcc::Mixed { observed_types, .. } => {
            hasher.write_u8(0x05);
            hasher.write_u64(observed_types.len() as u64);
            for ty in observed_types {
                hasher.write_u8(ty.tag_byte());
            }
        }
    }
}

/// Evaluates whether an object's fields plus one incoming field satisfy `>= 90%` homogeneity.
///
/// Accepts the current `fields` map and the structural signature of the incoming
/// key's value. Uses exact integer arithmetic (`max_freq * 10 >= total * 9`) to
/// avoid floating-point rounding drift. Cannot fail.
fn should_collapse_to_map(fields: &BTreeMap<String, FieldAcc>, incoming_sig: u64) -> bool {
    let total = fields.len().saturating_add(1);
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for entry in fields.values() {
        *counts.entry(entry.signature).or_insert(0) += 1;
    }
    *counts.entry(incoming_sig).or_insert(0) += 1;
    let max_freq = counts.into_values().max().unwrap_or(0);
    (max_freq as u128).saturating_mul(MAP_COLLAPSE_HOMOGENEITY_DEN as u128)
        >= (total as u128).saturating_mul(MAP_COLLAPSE_HOMOGENEITY_NUM as u128)
}

/// Permanently collapses an object's accumulated fields (and an optional incoming child) into a `Map`.
///
/// Accepts mutable `field_order` and `fields` being drained, an optional uncharged
/// `incoming` child, `total_instances`, and the shared [`AstBudget`]. Releases all
/// reclaimed key bytes and merged child nodes from `budget` before folding values
/// in deterministic `field_order` order. Cannot fail.
fn collapse_object_fields_to_map(
    field_order: &mut Vec<String>,
    fields: &mut BTreeMap<String, FieldAcc>,
    incoming: Option<NodeAcc>,
    total_instances: u64,
    budget: &mut AstBudget,
) -> NodeAcc {
    let old_key_count = fields.len() as u64;
    let before_key_bytes: usize = fields
        .iter()
        .map(|(k, f)| k.len().saturating_add(f.shape.retained_key_bytes()))
        .sum();
    let before_child_nodes: usize = fields.values().map(|f| f.shape.node_count()).sum();

    budget.release_key_bytes(before_key_bytes);
    budget.release_nodes(before_child_nodes);

    let drained_order = std::mem::take(field_order);
    let mut drained_fields = std::mem::take(fields);
    let mut folded: Option<NodeAcc> = None;

    for key in drained_order {
        if let Some(entry) = drained_fields.remove(&key) {
            match &mut folded {
                None => {
                    folded = graft_node(entry.shape, budget, false);
                }
                Some(acc) => {
                    merge_node(acc, entry.shape, budget);
                }
            }
        }
    }
    for (_, entry) in drained_fields {
        match &mut folded {
            None => {
                folded = graft_node(entry.shape, budget, false);
            }
            Some(acc) => {
                merge_node(acc, entry.shape, budget);
            }
        }
    }

    let extra_keys = u64::from(incoming.is_some());
    if let Some(child) = incoming {
        match &mut folded {
            None => {
                folded = graft_node(child, budget, false);
            }
            Some(acc) => {
                merge_node(acc, child, budget);
            }
        }
    }

    let value_shape = folded.unwrap_or_else(NodeAcc::null);
    NodeAcc::Map {
        key_count: old_key_count.saturating_add(extra_keys),
        value_shape: Box::new(value_shape),
        total_instances,
    }
}

/// Transfers an uncharged [`NodeAcc`] subtree into `budget`, enforcing node and key-byte caps.
///
/// Accepts an uncharged `node`, the target [`AstBudget`], and `root_already_charged`
/// (`true` when the caller is replacing an existing 1-node slot). Returns
/// `Some(bounded_node)` or `None` if even the root node exceeds `max_unique_nodes`.
fn graft_node(
    node: NodeAcc,
    budget: &mut AstBudget,
    root_already_charged: bool,
) -> Option<NodeAcc> {
    if !root_already_charged && !budget.charge_node() {
        return None;
    }
    match node {
        NodeAcc::Scalar { .. } | NodeAcc::Mixed { .. } => Some(node),
        NodeAcc::Object {
            field_order,
            mut fields,
            total_instances,
            truncated,
        } => {
            let mut out = NodeAcc::Object {
                field_order: Vec::new(),
                fields: BTreeMap::new(),
                total_instances,
                truncated,
            };
            for key in field_order {
                if let Some(entry) = fields.remove(&key) {
                    out.insert_field(key, entry.shape, entry.presence_count, budget);
                }
            }
            for (key, entry) in fields {
                out.insert_field(key, entry.shape, entry.presence_count, budget);
            }
            Some(out)
        }
        NodeAcc::Map {
            key_count,
            value_shape,
            total_instances,
        } => {
            let grafted_value =
                graft_node(*value_shape, budget, false).unwrap_or_else(NodeAcc::null);
            Some(NodeAcc::Map {
                key_count,
                value_shape: Box::new(grafted_value),
                total_instances,
            })
        }
        NodeAcc::Array {
            element_count,
            min_length,
            max_length,
            element_shape,
            total_instances,
        } => {
            let grafted_elem = element_shape
                .and_then(|elem| graft_node(*elem, budget, false))
                .map(Box::new);
            Some(NodeAcc::Array {
                element_count,
                min_length,
                max_length,
                element_shape: grafted_elem,
                total_instances,
            })
        }
    }
}

/// Extracts observed canonical types and optional leaf telemetry from a [`NodeAcc`] being merged into `Mixed`.
///
/// Accepts a [`NodeAcc`]. Returns `(types, telemetry)` without retaining container
/// field names or values. Cannot fail.
fn into_mixed_parts(node: NodeAcc) -> (BTreeSet<CanonicalType>, Option<Reservoir64>) {
    match node {
        NodeAcc::Scalar {
            value_type,
            telemetry,
        } => {
            let mut types = BTreeSet::new();
            if value_type != CanonicalType::Null {
                types.insert(value_type);
            }
            (types, Some(telemetry))
        }
        NodeAcc::Mixed {
            observed_types,
            telemetry,
        } => (observed_types, telemetry),
        NodeAcc::Object { .. } => (BTreeSet::from([CanonicalType::Object]), None),
        NodeAcc::Map { .. } => (BTreeSet::from([CanonicalType::Map]), None),
        NodeAcc::Array { .. } => (BTreeSet::from([CanonicalType::Array]), None),
    }
}

/// Merges two optional [`Reservoir64`] telemetry accumulators.
///
/// Accepts two optional reservoirs. Returns the merged reservoir when at least
/// one side is `Some`. Cannot fail.
fn merge_optional_telemetry(
    left: Option<Reservoir64>,
    right: Option<Reservoir64>,
) -> Option<Reservoir64> {
    match (left, right) {
        (Some(mut a), Some(b)) => {
            a.merge(&b);
            Some(a)
        }
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Folds an uncharged `incoming` [`NodeAcc`] into an already-budgeted `target` [`NodeAcc`].
///
/// Accepts `&mut NodeAcc` (tracked by `budget`), an uncharged `incoming: NodeAcc`,
/// and `&mut AstBudget`. Preserves every ADR-001 widening and collapse invariant:
/// - `Integer + Float -> Float`; identical scalars stay identical; mismatched
///   scalars become `Mixed`.
/// - `Null` records `null_count` on scalars/mixed nodes and never poisons a
///   single non-null type or container into `Mixed`.
/// - `Object + Object` merges fields in deterministic order and triggers one-way
///   collapse into `Map` above 64 keys at >= 90% homogeneity.
/// - `Object + Map` and `Map + Object` collapse one-way into `Map`.
/// - Incompatible types transition to `Mixed` while reclaiming discarded container
///   keys and nodes from `budget`.
///
/// Performs no I/O and never panics.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
pub(crate) fn merge_node(target: &mut NodeAcc, incoming: NodeAcc, budget: &mut AstBudget) {
    // Handle Null non-poisoning when one side is Scalar(Null) and the other is a container or Mixed.
    if matches!(
        incoming,
        NodeAcc::Scalar {
            value_type: CanonicalType::Null,
            ..
        }
    ) {
        match target {
            NodeAcc::Scalar { telemetry: r1, .. } => {
                if let NodeAcc::Scalar { telemetry: r2, .. } = incoming {
                    r1.merge(&r2);
                }
                return;
            }
            NodeAcc::Mixed { telemetry, .. } => {
                if let NodeAcc::Scalar { telemetry: r2, .. } = incoming {
                    match telemetry {
                        Some(r1) => r1.merge(&r2),
                        None => *telemetry = Some(r2),
                    }
                }
                return;
            }
            NodeAcc::Object { .. } | NodeAcc::Map { .. } | NodeAcc::Array { .. } => {
                // Keep container schema intact; Null never poisons a container into Mixed.
                return;
            }
        }
    }

    if matches!(
        target,
        NodeAcc::Scalar {
            value_type: CanonicalType::Null,
            ..
        }
    ) {
        match incoming {
            NodeAcc::Scalar {
                value_type: t2,
                telemetry: r2,
            } => {
                if let NodeAcc::Scalar {
                    value_type: t1,
                    telemetry: r1,
                } = target
                {
                    *t1 = CanonicalType::widen_scalar(*t1, t2);
                    r1.merge(&r2);
                }
                return;
            }
            NodeAcc::Mixed {
                observed_types,
                telemetry: r2,
            } => {
                let r1 = match std::mem::replace(target, NodeAcc::null()) {
                    NodeAcc::Scalar { telemetry, .. } => Some(telemetry),
                    _ => None,
                };
                *target = NodeAcc::Mixed {
                    observed_types,
                    telemetry: merge_optional_telemetry(r1, r2),
                };
                return;
            }
            container => {
                if let Some(grafted) = graft_node(container, budget, true) {
                    *target = grafted;
                }
                return;
            }
        }
    }

    match (target, incoming) {
        (
            target @ NodeAcc::Scalar { .. },
            NodeAcc::Scalar {
                value_type: t2,
                telemetry: r2,
            },
        ) => {
            if let NodeAcc::Scalar {
                value_type: t1,
                telemetry: r1,
            } = target
            {
                let widened = CanonicalType::widen_scalar(*t1, t2);
                if widened == CanonicalType::Mixed {
                    let mut observed_types = BTreeSet::new();
                    if *t1 != CanonicalType::Null && *t1 != CanonicalType::Mixed {
                        observed_types.insert(*t1);
                    }
                    if t2 != CanonicalType::Null && t2 != CanonicalType::Mixed {
                        observed_types.insert(t2);
                    }
                    let mut merged_tel = std::mem::take(r1);
                    merged_tel.merge(&r2);
                    *target = NodeAcc::Mixed {
                        observed_types,
                        telemetry: Some(merged_tel),
                    };
                } else {
                    *t1 = widened;
                    r1.merge(&r2);
                }
            }
        }
        (
            target @ NodeAcc::Object { .. },
            NodeAcc::Object {
                field_order: in_order,
                fields: mut in_fields,
                total_instances: in_instances,
                truncated: in_truncated,
            },
        ) => {
            if let NodeAcc::Object {
                total_instances,
                truncated,
                ..
            } = target
            {
                *total_instances = total_instances.saturating_add(in_instances);
                if in_truncated {
                    *truncated = true;
                }
            }
            for key in in_order {
                if let Some(entry) = in_fields.remove(&key) {
                    target.insert_field(key, entry.shape, entry.presence_count, budget);
                }
            }
            for (key, entry) in in_fields {
                target.insert_field(key, entry.shape, entry.presence_count, budget);
            }
        }
        (
            NodeAcc::Map {
                key_count: k1,
                value_shape: v1,
                total_instances: i1,
            },
            NodeAcc::Map {
                key_count: k2,
                value_shape: v2,
                total_instances: i2,
            },
        ) => {
            *k1 = k1.saturating_add(k2);
            *i1 = i1.saturating_add(i2);
            merge_node(v1, *v2, budget);
        }
        (
            NodeAcc::Map {
                key_count,
                value_shape,
                total_instances,
            },
            NodeAcc::Object {
                field_order,
                mut fields,
                total_instances: in_instances,
                ..
            },
        ) => {
            *total_instances = total_instances.saturating_add(in_instances);
            for key in field_order {
                if let Some(entry) = fields.remove(&key) {
                    *key_count = key_count.saturating_add(1);
                    merge_node(value_shape, entry.shape, budget);
                }
            }
            for (_, entry) in fields {
                *key_count = key_count.saturating_add(1);
                merge_node(value_shape, entry.shape, budget);
            }
        }
        (
            target @ NodeAcc::Object { .. },
            NodeAcc::Map {
                key_count: in_keys,
                value_shape: in_val,
                total_instances: in_instances,
            },
        ) => {
            if let NodeAcc::Object {
                field_order,
                fields,
                total_instances,
                ..
            } = target
            {
                let instances = total_instances.saturating_add(in_instances);
                let mut collapsed =
                    collapse_object_fields_to_map(field_order, fields, None, instances, budget);
                if let NodeAcc::Map {
                    key_count,
                    value_shape,
                    ..
                } = &mut collapsed
                {
                    *key_count = key_count.saturating_add(in_keys);
                    merge_node(value_shape, *in_val, budget);
                }
                *target = collapsed;
            }
        }
        (
            NodeAcc::Array {
                element_count: ec1,
                min_length: min1,
                max_length: max1,
                element_shape: es1,
                total_instances: ti1,
            },
            NodeAcc::Array {
                element_count: ec2,
                min_length: min2,
                max_length: max2,
                element_shape: es2,
                total_instances: ti2,
            },
        ) => {
            *ec1 = ec1.saturating_add(ec2);
            *min1 = (*min1).min(min2);
            *max1 = (*max1).max(max2);
            *ti1 = ti1.saturating_add(ti2);
            match (es1, es2) {
                (Some(s1), Some(s2)) => merge_node(s1, *s2, budget),
                (slot @ None, Some(s2)) => {
                    *slot = graft_node(*s2, budget, false).map(Box::new);
                }
                (_, None) => {}
            }
        }
        (target, incoming) => {
            // Incompatible shapes collapse into Mixed; reclaim discarded container resources.
            let reclaimed_keys = target.retained_key_bytes();
            let reclaimed_nodes = target.node_count().saturating_sub(1);
            budget.release_key_bytes(reclaimed_keys);
            budget.release_nodes(reclaimed_nodes);

            let prev = std::mem::replace(target, NodeAcc::null());
            let (mut types, left_tel) = into_mixed_parts(prev);
            let (right_types, right_tel) = into_mixed_parts(incoming);
            types.extend(right_types);
            *target = NodeAcc::Mixed {
                observed_types: types,
                telemetry: merge_optional_telemetry(left_tel, right_tel),
            };
        }
    }
}

/// Converts a mutable [`NodeAcc`] accumulator into a finalized serializable [`ShapeNode`].
///
/// Accepts an owned [`NodeAcc`]. Returns the finalized [`ShapeNode`] with all
/// reservoirs finalized into [`LeafTelemetry`] and `Mixed.observed_types` sorted
/// deterministically. Performs no I/O and cannot fail.
#[allow(dead_code)] // Consumed by Wave 2 format profilers (tasks 1.2.1-1.2.4).
pub(crate) fn finalize(node: NodeAcc) -> ShapeNode {
    match node {
        NodeAcc::Scalar {
            value_type,
            telemetry,
        } => ShapeNode::Scalar {
            value_type,
            telemetry: telemetry.finalize(),
        },
        NodeAcc::Object {
            field_order,
            fields,
            total_instances,
            truncated,
        } => ShapeNode::Object {
            field_order,
            fields: fields
                .into_iter()
                .map(|(k, v)| {
                    (
                        k,
                        FieldEntry {
                            presence_count: v.presence_count,
                            shape: finalize(v.shape),
                        },
                    )
                })
                .collect(),
            total_instances,
            truncated,
        },
        NodeAcc::Map {
            key_count,
            value_shape,
            total_instances,
        } => ShapeNode::Map {
            key_count,
            value_shape: Box::new(finalize(*value_shape)),
            total_instances,
        },
        NodeAcc::Array {
            element_count,
            min_length,
            max_length,
            element_shape,
            total_instances,
        } => ShapeNode::Array {
            element_count,
            min_length,
            max_length,
            element_shape: element_shape.map(|s| Box::new(finalize(*s))),
            total_instances,
        },
        NodeAcc::Mixed {
            observed_types,
            telemetry,
        } => ShapeNode::Mixed {
            observed_types: observed_types.into_iter().collect(),
            telemetry: telemetry.map(|r| r.finalize()),
        },
    }
}

/// Escapes one key token per RFC 6901 §3 (`~` -> `~0`, `/` -> `~1`).
///
/// Accepts a raw object field key. Returns the escaped RFC 6901 reference token.
/// Performs no I/O and cannot fail.
fn escape_rfc6901_token(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    for ch in token.chars() {
        match ch {
            '~' => out.push_str("~0"),
            '/' => out.push_str("~1"),
            _ => out.push(ch),
        }
    }
    out
}

/// Recursive walker collecting RFC 6901 schema pointers within a cumulative byte cap.
///
/// Accepts the current [`ShapeNode`], accumulated pointer prefix, output pointer
/// list, cumulative byte counter, byte cap, and truncation flag. Emits `*`
/// wildcards for both [`ShapeNode::Array`] and [`ShapeNode::Map`]. Cannot fail.
fn collect_json_pointers(
    node: &ShapeNode,
    prefix: &str,
    out: &mut Vec<String>,
    used_bytes: &mut usize,
    byte_cap: usize,
    truncated: &mut bool,
) {
    if *truncated {
        return;
    }
    match node {
        ShapeNode::Scalar { .. } | ShapeNode::Mixed { .. } => {
            if !prefix.is_empty() {
                push_bounded_pointer(prefix, out, used_bytes, byte_cap, truncated);
            }
        }
        ShapeNode::Object { fields, .. } => {
            if fields.is_empty() {
                if !prefix.is_empty() {
                    push_bounded_pointer(prefix, out, used_bytes, byte_cap, truncated);
                }
                return;
            }
            for (key, entry) in fields {
                if *truncated {
                    return;
                }
                let escaped = escape_rfc6901_token(key);
                let mut next = String::with_capacity(prefix.len() + 1 + escaped.len());
                next.push_str(prefix);
                next.push('/');
                next.push_str(&escaped);
                collect_json_pointers(&entry.shape, &next, out, used_bytes, byte_cap, truncated);
            }
        }
        ShapeNode::Map { value_shape, .. } => {
            let mut next = String::with_capacity(prefix.len() + 2);
            next.push_str(prefix);
            next.push_str("/*");
            collect_json_pointers(value_shape, &next, out, used_bytes, byte_cap, truncated);
        }
        ShapeNode::Array { element_shape, .. } => match element_shape {
            Some(elem) => {
                let mut next = String::with_capacity(prefix.len() + 2);
                next.push_str(prefix);
                next.push_str("/*");
                collect_json_pointers(elem, &next, out, used_bytes, byte_cap, truncated);
            }
            None => {
                if !prefix.is_empty() {
                    push_bounded_pointer(prefix, out, used_bytes, byte_cap, truncated);
                }
            }
        },
    }
}

/// Appends one RFC 6901 pointer if it fits inside `byte_cap`.
///
/// Accepts the candidate pointer string, output vector, cumulative byte count,
/// byte cap, and truncation flag. Sets `*truncated = true` when the pointer
/// would exceed `byte_cap`. Cannot fail.
fn push_bounded_pointer(
    pointer: &str,
    out: &mut Vec<String>,
    used_bytes: &mut usize,
    byte_cap: usize,
    truncated: &mut bool,
) {
    match used_bytes.checked_add(pointer.len()) {
        Some(next) if next <= byte_cap => {
            *used_bytes = next;
            out.push(pointer.to_owned());
        }
        _ => {
            *truncated = true;
        }
    }
}

/// Projects a finalized [`ShapeNode`] into sorted RFC 6901 schema pointers within `byte_cap`.
///
/// Accepts a finalized [`ShapeNode`] and maximum cumulative pointer byte budget
/// (typically `1 MiB`). Escapes `~` as `~0` and `/` as `~1`, and projects `*`
/// wildcards for both [`ShapeNode::Array`] and collapsed [`ShapeNode::Map`]
/// nodes (for example `/users/*/score`). Returns `(sorted_pointers, truncated)`.
/// Performs no I/O and cannot fail.
pub fn project_json_pointers(node: &ShapeNode, byte_cap: usize) -> (Vec<String>, bool) {
    let mut pointers = Vec::new();
    let mut used_bytes = 0usize;
    let mut truncated = false;
    collect_json_pointers(
        node,
        "",
        &mut pointers,
        &mut used_bytes,
        byte_cap,
        &mut truncated,
    );
    pointers.sort();
    pointers.dedup();
    (pointers, truncated)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies contiguous magnitude band boundaries with zero gap.
    #[test]
    fn magnitude_bands_are_contiguous_across_boundaries() {
        assert_eq!(MagnitudeBand::from_bytes(0), MagnitudeBand::Short);
        assert_eq!(MagnitudeBand::from_bytes(32), MagnitudeBand::Short);
        assert_eq!(MagnitudeBand::from_bytes(33), MagnitudeBand::Medium);
        assert_eq!(MagnitudeBand::from_bytes(512), MagnitudeBand::Medium);
        assert_eq!(MagnitudeBand::from_bytes(513), MagnitudeBand::TextDump);
        assert_eq!(MagnitudeBand::from_bytes(10_000), MagnitudeBand::TextDump);
    }

    /// Verifies scalar type widening including integer+float->float and null non-poisoning.
    #[test]
    fn widen_scalar_rules_preserve_numeric_widening_and_null_non_poisoning() {
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::Integer, CanonicalType::Float),
            CanonicalType::Float
        );
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::Float, CanonicalType::Integer),
            CanonicalType::Float
        );
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::String, CanonicalType::Null),
            CanonicalType::String
        );
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::Null, CanonicalType::Boolean),
            CanonicalType::Boolean
        );
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::Null, CanonicalType::Null),
            CanonicalType::Null
        );
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::String, CanonicalType::Integer),
            CanonicalType::Mixed
        );
        assert_eq!(
            CanonicalType::widen_scalar(CanonicalType::Boolean, CanonicalType::Float),
            CanonicalType::Mixed
        );
    }

    /// Verifies SplitMix64 Algorithm R reservoir produces byte-identical medians across runs.
    #[test]
    fn reservoir64_produces_deterministic_medians_and_merges() {
        let mut r1 = Reservoir64::new();
        let mut r2 = Reservoir64::new();
        for i in 1..=5_000_u64 {
            let bytes = (i * 37) % 1_000;
            r1.observe(bytes);
            r2.observe(bytes);
        }
        let t1 = r1.finalize();
        let t2 = r2.finalize();
        assert_eq!(t1, t2);
        assert_eq!(t1.count, 5_000);
        assert_eq!(t1.null_count, 0);
        assert_eq!(t1.min_bytes, 0);
        assert_eq!(t1.max_bytes, 999);
        assert_eq!(t1.magnitude, MagnitudeBand::TextDump);

        // Exact lower-median check for small sample counts.
        let mut small = Reservoir64::new();
        for &v in &[10_u64, 40, 20, 30] {
            small.observe(v);
        }
        let small_tel = small.finalize();
        assert_eq!(small_tel.median_bytes, 20);
        assert_eq!(small_tel.min_bytes, 10);
        assert_eq!(small_tel.max_bytes, 40);
        assert_eq!(small_tel.magnitude, MagnitudeBand::Medium);

        // Null observations increment null_count without altering min/max/median.
        small.observe_null();
        let with_null = small.finalize();
        assert_eq!(with_null.count, 5);
        assert_eq!(with_null.null_count, 1);
        assert_eq!(with_null.min_bytes, 10);
        assert_eq!(with_null.max_bytes, 40);
        assert_eq!(with_null.median_bytes, 20);

        // Merging two large reservoirs is deterministic and preserves exact min/max/count.
        let mut left_a = Reservoir64::new();
        let mut right_a = Reservoir64::new();
        let mut left_b = Reservoir64::new();
        let mut right_b = Reservoir64::new();
        for i in 1..=200_u64 {
            left_a.observe(i);
            left_b.observe(i);
            right_a.observe(i + 500);
            right_b.observe(i + 500);
        }
        left_a.merge(&right_a);
        left_b.merge(&right_b);
        let merged_a = left_a.finalize();
        let merged_b = left_b.finalize();
        assert_eq!(merged_a, merged_b);
        assert_eq!(merged_a.count, 400);
        assert_eq!(merged_a.min_bytes, 1);
        assert_eq!(merged_a.max_bytes, 700);
    }

    /// Verifies `LeafTelemetry` omits `null_count` when zero and emits it when non-zero.
    #[test]
    fn leaf_telemetry_skips_zero_null_count() {
        let mut r = Reservoir64::new();
        r.observe(12);
        let json = serde_json::to_value(r.finalize()).unwrap();
        assert!(json.get("null_count").is_none());
        assert_eq!(json["magnitude"], "short");

        r.observe_null();
        let json_with_null = serde_json::to_value(r.finalize()).unwrap();
        assert_eq!(json_with_null["null_count"], 1);
    }

    /// Verifies null never poisons a scalar or container into Mixed during `merge_node`.
    #[test]
    fn merge_node_null_does_not_poison_scalars_or_containers() {
        let mut budget = AstBudget::new();
        let mut scalar = NodeAcc::null().into_budgeted_root(&mut budget);
        merge_node(
            &mut scalar,
            NodeAcc::scalar(CanonicalType::Integer, 4),
            &mut budget,
        );
        merge_node(
            &mut scalar,
            NodeAcc::scalar(CanonicalType::Float, 6),
            &mut budget,
        );
        merge_node(&mut scalar, NodeAcc::null(), &mut budget);
        let finalized = finalize(scalar);
        match finalized {
            ShapeNode::Scalar {
                value_type,
                telemetry,
            } => {
                assert_eq!(value_type, CanonicalType::Float);
                assert_eq!(telemetry.count, 4);
                assert_eq!(telemetry.null_count, 2);
                assert_eq!(telemetry.min_bytes, 4);
                assert_eq!(telemetry.max_bytes, 6);
            }
            other => panic!("expected widened Float scalar, got {other:?}"),
        }

        // Null + Object keeps the Object schema intact.
        let mut obj = NodeAcc::empty_object();
        obj.insert_field(
            "id".to_owned(),
            NodeAcc::scalar(CanonicalType::Integer, 3),
            1,
            &mut AstBudget::new(),
        );
        let mut slot = NodeAcc::null().into_budgeted_root(&mut budget);
        merge_node(&mut slot, obj, &mut budget);
        merge_node(&mut slot, NodeAcc::null(), &mut budget);
        match finalize(slot) {
            ShapeNode::Object { fields, .. } => assert!(fields.contains_key("id")),
            other => panic!("expected Object to survive null merge, got {other:?}"),
        }
    }

    /// Verifies one-way >64-key >=90% map collapse, key-byte reclamation, and post-collapse merging.
    #[test]
    fn object_collapses_one_way_into_map_above_64_homogeneous_keys() {
        let mut budget = AstBudget::new();
        let mut root = NodeAcc::empty_object().into_budgeted_root(&mut budget);

        for i in 0..64 {
            let mut val = NodeAcc::empty_object();
            val.insert_field(
                "score".to_owned(),
                NodeAcc::scalar(CanonicalType::Integer, 2),
                1,
                &mut AstBudget::new(),
            );
            root.insert_field(format!("user_{i:05}"), val, 1, &mut budget);
        }
        assert!(matches!(root, NodeAcc::Object { .. }));
        assert!(budget.retained_key_bytes() > 64 * 10);

        // 65th homogeneous key triggers permanent collapse into Map and reclaims outer keys.
        let mut val65 = NodeAcc::empty_object();
        val65.insert_field(
            "score".to_owned(),
            NodeAcc::scalar(CanonicalType::Float, 4),
            1,
            &mut AstBudget::new(),
        );
        root.insert_field("user_00064".to_owned(), val65, 1, &mut budget);
        assert!(matches!(root, NodeAcc::Map { key_count: 65, .. }));
        // Only the inner `"score"` key (5 bytes) remains retained.
        assert_eq!(budget.retained_key_bytes(), "score".len());

        // Subsequent keys (even heterogeneous) stay in Map (one-way) and merge into value_shape.
        for i in 65..200 {
            let mut val = NodeAcc::empty_object();
            val.insert_field(
                "score".to_owned(),
                NodeAcc::scalar(CanonicalType::Integer, 3),
                1,
                &mut AstBudget::new(),
            );
            if i == 199 {
                val.insert_field(
                    "flag".to_owned(),
                    NodeAcc::scalar(CanonicalType::Boolean, 4),
                    1,
                    &mut AstBudget::new(),
                );
            }
            root.insert_field(format!("user_{i:05}"), val, 1, &mut budget);
        }

        assert!(!budget.metadata_cap_hit());
        assert_eq!(budget.retained_key_bytes(), "score".len() + "flag".len());
        let finalized = finalize(root);
        match &finalized {
            ShapeNode::Map {
                key_count,
                value_shape,
                total_instances,
            } => {
                assert_eq!(*key_count, 200);
                assert_eq!(*total_instances, 1);
                match value_shape.as_ref() {
                    ShapeNode::Object { fields, .. } => {
                        assert_eq!(fields["score"].presence_count, 200);
                        assert_eq!(fields["flag"].presence_count, 1);
                        assert!(matches!(
                            fields["score"].shape,
                            ShapeNode::Scalar {
                                value_type: CanonicalType::Float,
                                ..
                            }
                        ));
                    }
                    other => panic!("expected Object value_shape, got {other:?}"),
                }
            }
            other => panic!("expected collapsed Map, got {other:?}"),
        }
    }

    /// Verifies heterogeneous objects stop retaining new keys at MAX_OBJECT_KEYS (1024).
    #[test]
    fn heterogeneous_object_caps_at_1024_keys() {
        let mut budget = AstBudget::new();
        let mut root = NodeAcc::empty_object().into_budgeted_root(&mut budget);

        // Give every key a distinct nested object signature so homogeneity stays < 90%.
        for i in 0..1_200 {
            let mut child = NodeAcc::empty_object();
            child.insert_field(
                format!("u{i}"),
                NodeAcc::scalar(CanonicalType::String, 5),
                1,
                &mut AstBudget::new(),
            );
            root.insert_field(format!("k{i}"), child, 1, &mut budget);
        }

        assert!(budget.metadata_cap_hit());
        assert!(budget.caps_hit().contains(&CapHit::ObjectKeyCap));
        match finalize(root) {
            ShapeNode::Object {
                fields,
                field_order,
                truncated,
                ..
            } => {
                assert!(truncated);
                assert_eq!(fields.len(), MAX_OBJECT_KEYS);
                assert_eq!(field_order.len(), MAX_OBJECT_KEYS);
            }
            other => panic!("expected truncated Object, got {other:?}"),
        }
    }

    /// Verifies RFC 6901 escaping (`~0`/`~1`), wildcarding for Array and Map, and byte-cap truncation.
    #[test]
    fn project_json_pointers_emits_sorted_escaped_wildcards_under_cap() {
        let mut budget = AstBudget::new();
        let mut root = NodeAcc::empty_object().into_budgeted_root(&mut budget);

        let mut user_val = NodeAcc::empty_object();
        user_val.insert_field(
            "score".to_owned(),
            NodeAcc::scalar(CanonicalType::Float, 4),
            1,
            &mut AstBudget::new(),
        );
        let users_map = NodeAcc::Map {
            key_count: 500,
            value_shape: Box::new(user_val),
            total_instances: 1,
        };
        root.insert_field("users".to_owned(), users_map, 1, &mut budget);

        let mut item_obj = NodeAcc::empty_object();
        item_obj.insert_field(
            "k/s~t".to_owned(),
            NodeAcc::scalar(CanonicalType::String, 8),
            1,
            &mut AstBudget::new(),
        );
        root.insert_field(
            "items".to_owned(),
            NodeAcc::array_of(3, Some(item_obj)),
            1,
            &mut budget,
        );

        let sig_acc = root.structural_signature();
        let finalized = finalize(root);
        assert_eq!(sig_acc, structural_signature(&finalized));

        let (pointers, truncated) = project_json_pointers(&finalized, MAX_RETAINED_KEY_BYTES);
        assert!(!truncated);
        assert_eq!(
            pointers,
            vec!["/items/*/k~1s~0t".to_owned(), "/users/*/score".to_owned()]
        );

        let (capped, was_truncated) = project_json_pointers(&finalized, 16);
        assert!(was_truncated);
        assert_eq!(capped.len(), 1);
    }
}
