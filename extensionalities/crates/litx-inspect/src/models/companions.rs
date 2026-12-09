//! Module: glassbox-inspect bounded local companion enricher and directory cache.
//! File: models/companions.rs.
//! Responsibility: Provide the command-scoped `DirCompanionCache`, safe same-mount companion opening (including HF snapshot blobs), zero-DOM streaming JSON parsers, fence-exact `README.md` YAML frontmatter scanning, and cached shard/external-weight accounting for AI model artifacts.

#![forbid(unsafe_code)]

use crate::hashing::CompanionFileStat;
use crate::models::{
    ModelFactSource, ModelFormatKind, ModelMetadata, ModelModalities, ModelShard,
    OnnxExternalDataRef,
};
use crate::reports::{Diagnostic, DiagnosticSeverity, DiagnosticStage};
use crate::shape::io::BoundedReader;
use saphyr_parser::{Event, Parser, ScalarStyle};
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::mem::size_of;
use std::ops::Deref;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Maximum number of canonical parent directories retained in [`DirCompanionCache`].
pub const DIR_COMPANION_CACHE_MAX_DIRS: usize = 64;
/// Maximum aggregate live bytes (reserved + resident + detached-but-referenced) permitted across
/// all cached directories, index manifests, shard verification tables, and sidecar stats in one
/// [`DirCompanionCache`] (8 MiB).
pub const COMPANION_CACHE_MAX_TOTAL_BYTES: usize = 8 * 1024 * 1024;
/// Conservative pre-allocation byte reservation for one directory's [`DirCompanionFacts`] (20 KiB).
const DIR_FACTS_RESERVE_BYTES: usize = 20 * 1024;
/// Conservative pre-allocation byte reservation for one lazy [`TokenizerFallbackFacts`] (1 KiB).
const TOKENIZER_FALLBACK_RESERVE_BYTES: usize = 1024;
/// Conservative pre-allocation byte reservation for one [`ParsedIndexSlot`] (148 KiB).
const INDEX_SLOT_RESERVE_BYTES: usize = 148 * 1024;
/// Conservative per-shard pre-allocation byte budget for [`ShardVerification`] entries.
const SHARD_ENTRY_RESERVE_BYTES: usize = 384;
/// Maximum byte size accepted per allowlisted companion JSON manifest (4 MiB).
pub(crate) const COMPANION_JSON_MAX_BYTES: u64 = 4 << 20;
/// Maximum leading bytes scanned for `README.md` YAML frontmatter (64 KiB).
pub(crate) const COMPANION_README_MAX_BYTES: u64 = 64 * 1024;
/// Maximum sibling shard or external weight paths verified via `stat()`.
pub(crate) const COMPANION_MAX_SHARDS: usize = 512;

/// Maximum per-directory shard verification, index, or sidecar entries cached in one [`DirSlot`].
const MAX_CACHED_PACKAGES_PER_DIR: usize = 64;
/// Maximum UTF-8 byte length permitted for one shard or companion basename (`NAME_MAX`).
const MAX_SHARD_BASENAME_BYTES: usize = 255;
/// Maximum cumulative UTF-8 bytes retained across unique shard basenames in one `index.json` manifest (128 KiB).
const MAX_INDEX_RETAINED_BYTES: usize = 128 * 1024;
/// Maximum UTF-8 byte length retained for `license` identifiers.
const MAX_LICENSE_BYTES: usize = 128;
/// Maximum UTF-8 byte length retained for `base_model` identifiers.
const MAX_BASE_MODEL_BYTES: usize = 256;
/// Maximum UTF-8 byte length retained for short config string fields (`model_type`, `architecture`, tags).
const MAX_SHORT_TEXT_BYTES: usize = 128;
/// Maximum architecture entries retained from `config.json`.
const MAX_ARCHITECTURES: usize = 16;
/// Maximum YAML tags retained from `README.md` frontmatter.
const MAX_README_TAGS: usize = 64;
/// Maximum plausible `model_max_length` accepted from `tokenizer_config.json` (filters HF sentinel `1e30`).
const MAX_PLAUSIBLE_CONTEXT_LENGTH: u64 = 16 * 1024 * 1024;

/// Structured quantization configuration extracted from sibling `config.json`.
///
/// Passed back to callers so packed-integer Safetensors readers can compute exact
/// logical parameter counts when quantization layout is deterministic (ADR-003).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct QuantizationHint {
    pub(crate) quant_method: Option<String>,
    pub(crate) bits: Option<u64>,
    pub(crate) fmt: Option<String>,
    pub(crate) group_size: Option<u64>,
}

/// Inputs describing one inspected target model file for companion enrichment.
#[derive(Debug, Clone)]
pub(crate) struct CompanionEnrichRequest<'a> {
    /// Logical path to the target model file (preserves HF `snapshots/<rev>/<name>` paths).
    pub(crate) target_path: &'a Path,
    /// Verified byte length of the target model file itself.
    pub(crate) target_file_bytes: u64,
    /// Verified `(len, dev, ino)` observed on the SAME pinned primary file handle for alias deduplication ([W2-B3]).
    pub(crate) target_file_stat: Option<CompanionFileStat>,
    /// Whether sibling companion reads and shard `stat()` checks are permitted.
    pub(crate) allow_companions: bool,
    /// Optional command-scoped directory companion cache shared across worker threads.
    pub(crate) cache: Option<&'a DirCompanionCache>,
    /// Verified ONNX `external_data` sidecar references extracted by `models/onnx.rs`.
    pub(crate) onnx_external_data: Vec<OnnxExternalDataRef>,
    /// True iff `onnx.rs` enumerated all external-data entries completely without caps or unsafe paths.
    pub(crate) onnx_external_data_complete: bool,
}

/// Structured outcome of enriching one [`ModelMetadata`] with local companions and path hints.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct CompanionEnrichOutcome {
    /// Typed content-free diagnostics emitted during companion parsing or shard verification.
    pub(crate) diagnostics: Vec<Diagnostic>,
    /// True when any companion cap hit, parse error, conflict, or missing shard/external weight occurred.
    pub(crate) partial: bool,
    /// Structured quantization configuration extracted from `config.json`, if present.
    pub(crate) quantization_hint: Option<QuantizationHint>,
    /// True when `config.json` explicitly declares a `quantization_config` object or an
    /// explicitly quantized `torch_dtype` (`fp8`/`float8*`/`int8`/`int4`/`nf4`/`fp4`), and
    /// false for plain floating-point `torch_dtype` values (`float32`/`float16`/`bfloat16`/`float64`).
    pub(crate) has_quantization_config: bool,
    /// True when `config.json` `quantization_config` declares a packed, sub-byte, or unprovable
    /// quantization scheme (false for native per-element 8-bit FP8 checkpoints without sub-byte flags).
    pub(crate) has_packed_quant_config: bool,
}

/// Atomic live-byte tracker enforcing a hard ceiling across all reserved, resident, and
/// detached-but-still-referenced cache allocations.
#[derive(Debug)]
struct BudgetTracker {
    max_bytes: usize,
    live_bytes: AtomicUsize,
    peak_live_bytes: AtomicUsize,
}

impl BudgetTracker {
    /// Creates a new [`BudgetTracker`] enforcing `max_bytes`.
    ///
    /// Accepts `max_bytes`. Returns a tracker initialized at zero live and peak bytes.
    /// Performs no I/O and cannot fail.
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            live_bytes: AtomicUsize::new(0),
            peak_live_bytes: AtomicUsize::new(0),
        }
    }

    /// Attempts to atomically reserve `bytes` without ever exceeding `self.max_bytes`.
    ///
    /// Accepts `&self` and `bytes`. Uses a lock-free CAS loop so `live_bytes` and
    /// `peak_live_bytes` can never transiently exceed `self.max_bytes` even under concurrent
    /// reservations and drops. Returns `true` if reserved, or `false` if budget is full.
    fn try_reserve_now(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut current = self.live_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return false;
            };
            if next > self.max_bytes {
                return false;
            }
            match self.live_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_live_bytes.fetch_max(next, Ordering::Relaxed);
                    return true;
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Releases `bytes` back to the live byte counter.
    ///
    /// Accepts `&self` and `bytes`. Lock-free so dropping any [`BudgetPermit`] inside or
    /// outside cache locks can never deadlock. Cannot fail.
    fn release(&self, bytes: usize) {
        if bytes > 0 {
            self.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    /// Returns the instantaneous live byte count (reserved + resident + detached-live).
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Acquire)
    }

    /// Returns the peak live byte count ever observed across the lifetime of this tracker.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    #[cfg(test)]
    fn peak_live_bytes(&self) -> usize {
        self.peak_live_bytes.load(Ordering::Acquire)
    }
}

/// RAII memory-budget permit whose byte charge remains live until the last owning handle drops.
#[derive(Debug)]
struct BudgetPermit {
    tracker: Arc<BudgetTracker>,
    bytes: usize,
}

impl BudgetPermit {
    /// Shrinks this permit down to `actual_bytes`, immediately returning excess reserved bytes.
    ///
    /// Accepts `&mut self` and `actual_bytes`. When `actual_bytes < self.bytes`, atomically
    /// releases the difference back to [`BudgetTracker`]. Performs no I/O and cannot fail.
    fn shrink_to(&mut self, actual_bytes: usize) {
        if actual_bytes < self.bytes {
            self.tracker.release(self.bytes - actual_bytes);
            self.bytes = actual_bytes;
        }
    }

    /// Reconciles this permit to `actual_bytes`, shrinking on excess or reserving additional
    /// bytes (with idle LRU eviction) if `actual_bytes > self.bytes`.
    ///
    /// Accepts `&mut self`, `actual_bytes`, `cache`, and optional `protect_dir`. Returns `true`
    /// when `self.bytes == actual_bytes` within budget, or `false` if expansion could not fit.
    fn reconcile(
        &mut self,
        actual_bytes: usize,
        cache: &DirCompanionCache,
        protect_dir: Option<&Path>,
    ) -> bool {
        if actual_bytes <= self.bytes {
            self.shrink_to(actual_bytes);
            return true;
        }
        let extra = actual_bytes - self.bytes;
        if let Some(mut extra_permit) = cache.try_reserve_budget(extra, protect_dir) {
            self.bytes = actual_bytes;
            // Absorb `extra_permit`'s charge into `self` so dropping `extra_permit` releases 0.
            extra_permit.bytes = 0;
            true
        } else {
            false
        }
    }
}

impl Drop for BudgetPermit {
    /// Releases this permit's byte charge when the last owner drops.
    ///
    /// Accepts `&mut self`. Performs a lock-free atomic subtraction on [`BudgetTracker`].
    fn drop(&mut self) {
        self.tracker.release(self.bytes);
    }
}

/// Immutable `Arc`-shareable cached payload paired with its RAII [`BudgetPermit`].
///
/// Even if the owning directory is evicted from [`DirCompanionCache`], the byte charge stays
/// accounted in `live_bytes()` until the last caller drops its `Arc<Budgeted<T>>`.
#[derive(Debug)]
struct Budgeted<T> {
    value: T,
    _permit: BudgetPermit,
}

impl<T> Budgeted<T> {
    /// Wraps `value` together with its owning RAII [`BudgetPermit`].
    ///
    /// Accepts `value` and `permit`. Returns [`Budgeted<T>`]. Performs no I/O and cannot fail.
    fn new(value: T, permit: BudgetPermit) -> Self {
        Self {
            value,
            _permit: permit,
        }
    }
}

impl<T> Deref for Budgeted<T> {
    type Target = T;

    /// Exposes the inner cached value immutably without cloning.
    ///
    /// Accepts `&self`. Returns `&T`. Cannot fail.
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

/// Lock-free-read single-flight cache cell holding an immutable `Arc<Budgeted<T>>`.
///
/// Cache hits perform a single lock-free `OnceLock::get()` (`O(1)`). Cold misses serialize
/// only on this cell's private `init_lock` (never holding the global cache mutex during I/O),
/// reserve a conservative budget BEFORE allocating or loading, reconcile the permit to exact
/// size, and leave the cell cleanly uninitialized if the budget is saturated so later calls
/// can succeed once live references drop.
#[derive(Debug)]
struct SingleFlightCell<T> {
    value: OnceLock<Arc<Budgeted<T>>>,
    init_lock: Mutex<()>,
}

impl<T> Default for SingleFlightCell<T> {
    /// Creates an empty [`SingleFlightCell`].
    ///
    /// Accepts no parameters. Performs no I/O and cannot fail.
    fn default() -> Self {
        Self {
            value: OnceLock::new(),
            init_lock: Mutex::new(()),
        }
    }
}

/// Outcome of acquiring a single-flight budgeted payload from [`SingleFlightCell`].
enum CellOutcome<T> {
    /// Existing cached `Arc<Budgeted<T>>` returned via cache hit (`O(1)`).
    Hit(Arc<Budgeted<T>>),
    /// Newly initialized `Arc<Budgeted<T>>` published by this caller.
    Miss(Arc<Budgeted<T>>),
    /// Aggregate byte budget was saturated before allocation; zero I/O or retention occurred.
    Capped,
}

impl<T> SingleFlightCell<T> {
    /// Returns the cached `Arc<Budgeted<T>>` on hit or runs `load` under a pre-reserved budget.
    ///
    /// Accepts `&self`, `cache`, `protect_dir`, `reserve_bytes`, `load` (returning `None` if a
    /// transient parser input buffer hit budget saturation), and `estimate_actual`. Never holds
    /// `cache.inner` during `load()`. Leaves the cell cleanly uninitialized if budget saturation
    /// occurs so subsequent calls can retry once live reservations drop. Returns [`CellOutcome<T>`].
    fn get_or_try_init<L, E>(
        &self,
        cache: &DirCompanionCache,
        protect_dir: Option<&Path>,
        reserve_bytes: usize,
        load: L,
        estimate_actual: E,
    ) -> CellOutcome<T>
    where
        L: FnOnce() -> Option<T>,
        E: FnOnce(&T) -> usize,
    {
        if let Some(existing) = self.value.get() {
            return CellOutcome::Hit(Arc::clone(existing));
        }
        let _guard = self
            .init_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = self.value.get() {
            return CellOutcome::Hit(Arc::clone(existing));
        }
        let Some(mut permit) = cache.try_reserve_budget(reserve_bytes, protect_dir) else {
            return CellOutcome::Capped;
        };
        let Some(value) = load() else {
            return CellOutcome::Capped;
        };
        let actual = estimate_actual(&value);
        if !permit.reconcile(actual, cache, protect_dir) {
            return CellOutcome::Capped;
        }
        let shared = Arc::new(Budgeted::new(value, permit));
        let _ = self.value.set(Arc::clone(&shared));
        CellOutcome::Miss(shared)
    }
}

/// LRU cache entry associating one canonical directory path with its single-flight [`DirSlot`].
#[derive(Debug)]
struct CacheEntry {
    slot: Arc<DirSlot>,
    last_used: u64,
}

/// Inner state guarded briefly by [`DirCompanionCache::inner`] (never held across disk I/O).
#[derive(Debug, Default)]
struct CacheState {
    entries: HashMap<PathBuf, CacheEntry>,
    clock: u64,
}

/// Result of acquiring a single-flight directory slot from [`DirCompanionCache`] ([W2-R8]).
#[derive(Debug)]
enum CacheSlotLookup {
    /// Resident directory slot participating in single-flight sharing within `max_dirs`.
    Slot(Arc<DirSlot>),
    /// All `max_dirs` resident slots are simultaneously in flight or saturate the byte budget;
    /// zero direct I/O permitted.
    Capped,
}

/// Result of loading directory-level companion facts from [`DirSlot`].
#[derive(Debug)]
enum CachedDirFactsLookup {
    /// Immutable shared directory facts snapshot (`O(1)` Arc clone on hit).
    Loaded(Arc<Budgeted<DirCompanionFacts>>),
    /// Aggregate byte budget saturated before companion I/O; zero unshared I/O permitted.
    Capped,
}

/// Result of loading lazy `tokenizer.json` fallback facts from [`DirSlot`].
#[derive(Debug)]
enum CachedTokenizerLookup {
    /// Immutable shared tokenizer fallback snapshot (`O(1)` Arc clone on hit).
    Loaded(Arc<Budgeted<TokenizerFallbackFacts>>),
    /// Aggregate byte budget saturated before tokenizer I/O; zero unshared I/O permitted.
    Capped,
}

/// Result of looking up or loading one `*.safetensors.index.json` manifest in [`DirSlot`] ([W2-R8]).
#[derive(Debug, Clone)]
enum CachedIndexLookup {
    /// Immutable shared manifest snapshot from the single-flight slot (`O(1)` Arc clone on hit).
    Loaded(Arc<Budgeted<ParsedIndexSlot>>),
    /// Per-directory index cap or aggregate byte budget reached; zero direct I/O permitted.
    Capped,
}

/// Result of looking up or verifying a shard package in [`DirSlot`] ([W2-R8]).
#[derive(Debug, Clone)]
enum CachedShardLookup {
    /// Immutable shared shard stat summary with precomputed inode-deduplicated total (`O(1)` Arc clone on hit).
    Verified(Arc<Budgeted<ShardVerification>>),
    /// Per-directory shard cap or aggregate byte budget reached; zero direct I/O permitted.
    Capped,
}

/// Result of looking up or statting an ONNX external-data sidecar or target file in [`DirSlot`] ([W2-R8]).
#[derive(Debug, Clone, Copy)]
enum CachedSidecarLookup {
    /// Confined `stat_companion_pinned` result (`Some(CompanionFileStat)` or `None` when absent/rejected).
    Statted(Option<CompanionFileStat>),
    /// Per-directory sidecar cap or aggregate byte budget reached; zero direct I/O permitted.
    Capped,
}

/// Map entry pairing a single-flight cell with the RAII permit covering its map-key overhead.
#[derive(Debug)]
struct SubMapSlot<T> {
    cell: Arc<SingleFlightCell<T>>,
    _entry_permit: BudgetPermit,
}

/// Per-directory single-flight slot caching immutable `Arc`-shared budgeted companion facts, index
/// manifests, lazy tokenizer fallback, precomputed shard `stat()` verification, and ONNX sidecar `stat()` results.
#[derive(Debug)]
struct DirSlot {
    dir_key: PathBuf,
    max_packages: usize,
    _slot_permit: BudgetPermit,
    base_facts: SingleFlightCell<DirCompanionFacts>,
    tokenizer_fallback: SingleFlightCell<TokenizerFallbackFacts>,
    index_slots: Mutex<HashMap<String, SubMapSlot<ParsedIndexSlot>>>,
    shard_slots: Mutex<HashMap<String, SubMapSlot<ShardVerification>>>,
    sidecar_slots: Mutex<HashMap<String, SubMapSlot<Option<CompanionFileStat>>>>,
}

impl DirSlot {
    /// Creates an empty [`DirSlot`] keyed by `dir_key` with its owning RAII `slot_permit`.
    ///
    /// Accepts `dir_key`, `max_packages` (clamped to at least `1`), and `slot_permit`.
    /// Returns a fresh [`DirSlot`] with empty single-flight sub-maps. Performs no I/O and cannot fail.
    fn with_max_packages(dir_key: PathBuf, max_packages: usize, slot_permit: BudgetPermit) -> Self {
        Self {
            dir_key,
            max_packages: max_packages.max(1),
            _slot_permit: slot_permit,
            base_facts: SingleFlightCell::default(),
            tokenizer_fallback: SingleFlightCell::default(),
            index_slots: Mutex::new(HashMap::new()),
            shard_slots: Mutex::new(HashMap::new()),
            sidecar_slots: Mutex::new(HashMap::new()),
        }
    }

    /// Returns or creates the single-flight cell for a validated index filename under budget.
    ///
    /// Accepts `&self`, `cache`, and `index_name`. Returns `Some(Arc<SingleFlightCell<ParsedIndexSlot>>)`
    /// or `None` if `self.max_packages` or the aggregate byte budget is full for an unseen key.
    /// Reserves map-entry overhead BEFORE inserting into the map. Never holds `cache.inner` while
    /// holding `self.index_slots`.
    fn get_or_create_index_slot(
        &self,
        cache: &DirCompanionCache,
        index_name: &str,
    ) -> Option<Arc<SingleFlightCell<ParsedIndexSlot>>> {
        {
            let map = self
                .index_slots
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(existing) = map.get(index_name) {
                return Some(Arc::clone(&existing.cell));
            }
            if map.len() >= self.max_packages {
                return None;
            }
        }
        let entry_cost = estimate_submap_entry_bytes::<ParsedIndexSlot>(index_name);
        let permit = cache.try_reserve_budget(entry_cost, Some(&self.dir_key))?;
        let mut map = self
            .index_slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = map.get(index_name) {
            return Some(Arc::clone(&existing.cell));
        }
        if map.len() >= self.max_packages {
            return None;
        }
        let cell = Arc::new(SingleFlightCell::default());
        map.insert(
            index_name.to_owned(),
            SubMapSlot {
                cell: Arc::clone(&cell),
                _entry_permit: permit,
            },
        );
        Some(cell)
    }

    /// Returns or creates the single-flight cell for a shard `package_id` under budget.
    ///
    /// Accepts `&self`, `cache`, and `package_id`. Returns `Some(Arc<SingleFlightCell<ShardVerification>>)`
    /// or `None` if `self.max_packages` or the aggregate byte budget is full for an unseen key.
    /// Never holds `cache.inner` while holding `self.shard_slots`.
    fn get_or_create_shard_slot(
        &self,
        cache: &DirCompanionCache,
        package_id: &str,
    ) -> Option<Arc<SingleFlightCell<ShardVerification>>> {
        {
            let map = self
                .shard_slots
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(existing) = map.get(package_id) {
                return Some(Arc::clone(&existing.cell));
            }
            if map.len() >= self.max_packages {
                return None;
            }
        }
        let entry_cost = estimate_submap_entry_bytes::<ShardVerification>(package_id);
        let permit = cache.try_reserve_budget(entry_cost, Some(&self.dir_key))?;
        let mut map = self
            .shard_slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = map.get(package_id) {
            return Some(Arc::clone(&existing.cell));
        }
        if map.len() >= self.max_packages {
            return None;
        }
        let cell = Arc::new(SingleFlightCell::default());
        map.insert(
            package_id.to_owned(),
            SubMapSlot {
                cell: Arc::clone(&cell),
                _entry_permit: permit,
            },
        );
        Some(cell)
    }

    /// Returns or creates the single-flight cell for a pinned stat entry filename under budget.
    ///
    /// Accepts `&self`, `cache`, and `sidecar_name`. Returns
    /// `Some(Arc<SingleFlightCell<Option<CompanionFileStat>>>)` or `None` if `self.max_packages`
    /// or the aggregate byte budget is full for an unseen key. Never holds `cache.inner` while
    /// holding `self.sidecar_slots`.
    fn get_or_create_sidecar_slot(
        &self,
        cache: &DirCompanionCache,
        sidecar_name: &str,
    ) -> Option<Arc<SingleFlightCell<Option<CompanionFileStat>>>> {
        {
            let map = self
                .sidecar_slots
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(existing) = map.get(sidecar_name) {
                return Some(Arc::clone(&existing.cell));
            }
            if map.len() >= self.max_packages {
                return None;
            }
        }
        let entry_cost = estimate_submap_entry_bytes::<Option<CompanionFileStat>>(sidecar_name);
        let permit = cache.try_reserve_budget(entry_cost, Some(&self.dir_key))?;
        let mut map = self
            .sidecar_slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = map.get(sidecar_name) {
            return Some(Arc::clone(&existing.cell));
        }
        if map.len() >= self.max_packages {
            return None;
        }
        let cell = Arc::new(SingleFlightCell::default());
        map.insert(
            sidecar_name.to_owned(),
            SubMapSlot {
                cell: Arc::clone(&cell),
                _entry_permit: permit,
            },
        );
        Some(cell)
    }
}

/// Bounded command-scoped cache of parsed allowlisted model companion files and shard `stat()` checks.
///
/// Shared via `Arc<DirCompanionCache>` across single-file, `--batch`, and directory
/// inventory inspections so inspecting multi-shard checkpoints parses shared
/// `config.json`, `README.md`, and `*.safetensors.index.json` companions and verifies
/// shard `stat()` sizes once per canonical parent directory (capped at both
/// [`DIR_COMPANION_CACHE_MAX_DIRS`] entries and [`COMPANION_CACHE_MAX_TOTAL_BYTES`]
/// aggregate live bytes). Reserves conservative byte budgets BEFORE allocation/parsing,
/// retains every byte charge via RAII [`BudgetPermit`]s until the last `Arc` reference
/// drops, returns immutable `Arc` snapshots on cache hit for `O(1)` multi-shard reuse,
/// never holds the global cache mutex during filesystem I/O, and never falls back to
/// unshared direct I/O on cache saturation.
#[derive(Debug)]
pub struct DirCompanionCache {
    max_dirs: usize,
    max_packages_per_dir: usize,
    budget: Arc<BudgetTracker>,
    inner: Mutex<CacheState>,
    hits: AtomicU64,
    files_opened: AtomicU64,
    shard_stat_checks: AtomicU64,
    shard_cache_hits: AtomicU64,
    shard_aggregations: AtomicU64,
}

impl Default for DirCompanionCache {
    /// Creates an empty [`DirCompanionCache`] configured with [`DIR_COMPANION_CACHE_MAX_DIRS`]
    /// and [`COMPANION_CACHE_MAX_TOTAL_BYTES`].
    ///
    /// Accepts no parameters. Returns a fresh cache with zero observed hits or opens.
    /// Performs no I/O and cannot fail.
    fn default() -> Self {
        Self::with_limits_and_budget(
            DIR_COMPANION_CACHE_MAX_DIRS,
            MAX_CACHED_PACKAGES_PER_DIR,
            COMPANION_CACHE_MAX_TOTAL_BYTES,
        )
    }
}

impl DirCompanionCache {
    /// Creates an empty directory companion cache with zero observed hits or opens.
    ///
    /// Accepts no parameters. Returns a fresh [`DirCompanionCache`] capped at
    /// [`DIR_COMPANION_CACHE_MAX_DIRS`] canonical directories and [`COMPANION_CACHE_MAX_TOTAL_BYTES`]
    /// live bytes, ready to wrap in `Arc` and attach to
    /// [`crate::reports::InspectOptions::companion_cache`]. Performs no filesystem I/O and cannot fail.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty directory companion cache with an explicit maximum directory capacity.
    ///
    /// Accepts `max_dirs` (clamped to at least `1`). Returns a fresh [`DirCompanionCache`]
    /// with default per-directory package slot cap [`MAX_CACHED_PACKAGES_PER_DIR`] and
    /// default aggregate byte budget [`COMPANION_CACHE_MAX_TOTAL_BYTES`]. Performs no I/O
    /// and cannot fail.
    #[cfg(test)]
    pub(crate) fn with_capacity(max_dirs: usize) -> Self {
        Self::with_limits_and_budget(
            max_dirs,
            MAX_CACHED_PACKAGES_PER_DIR,
            COMPANION_CACHE_MAX_TOTAL_BYTES,
        )
    }

    /// Creates an empty directory companion cache with explicit directory and per-directory sub-map limits.
    ///
    /// Accepts `max_dirs` and `max_packages_per_dir` (both clamped to at least `1`).
    /// Returns a fresh [`DirCompanionCache`] using [`COMPANION_CACHE_MAX_TOTAL_BYTES`].
    /// Performs no I/O and cannot fail.
    #[cfg(test)]
    pub(crate) fn with_limits(max_dirs: usize, max_packages_per_dir: usize) -> Self {
        Self::with_limits_and_budget(
            max_dirs,
            max_packages_per_dir,
            COMPANION_CACHE_MAX_TOTAL_BYTES,
        )
    }

    /// Creates an empty directory companion cache with explicit directory, sub-map, and byte budget limits.
    ///
    /// Accepts `max_dirs`, `max_packages_per_dir` (clamped to at least `1`), and `max_total_bytes`
    /// (clamped to at least `512` bytes). Returns a fresh [`DirCompanionCache`]. Performs no I/O
    /// and cannot fail.
    pub(crate) fn with_limits_and_budget(
        max_dirs: usize,
        max_packages_per_dir: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            max_dirs: max_dirs.max(1),
            max_packages_per_dir: max_packages_per_dir.max(1),
            budget: Arc::new(BudgetTracker::new(max_total_bytes.max(512))),
            inner: Mutex::new(CacheState::default()),
            hits: AtomicU64::new(0),
            files_opened: AtomicU64::new(0),
            shard_stat_checks: AtomicU64::new(0),
            shard_cache_hits: AtomicU64::new(0),
            shard_aggregations: AtomicU64::new(0),
        }
    }

    /// Returns the total number of directory-companion cache hits recorded so far.
    ///
    /// Accepts `&self`. Returns a monotonically non-decreasing hit counter.
    /// Performs no I/O and cannot fail.
    pub fn cache_hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Returns the total number of companion files physically opened through this cache.
    ///
    /// Accepts `&self`. Returns a monotonically non-decreasing open counter.
    /// Performs no I/O and cannot fail.
    pub fn companion_files_opened(&self) -> u64 {
        self.files_opened.load(Ordering::Relaxed)
    }

    /// Returns the total number of companion files physically opened through this cache.
    ///
    /// Accepts `&self`. Alias for [`Self::companion_files_opened`]. Performs no I/O
    /// and cannot fail.
    pub fn files_opened(&self) -> u64 {
        self.companion_files_opened()
    }

    /// Returns the instantaneous live bytes (reserved + resident + detached-but-still-referenced)
    /// currently held across this cache and any live callers holding `Arc` snapshots.
    ///
    /// Accepts `&self`. Lock-free atomic read; guaranteed never to exceed the configured byte
    /// budget (`COMPANION_CACHE_MAX_TOTAL_BYTES` by default). Cannot fail.
    pub fn live_bytes(&self) -> usize {
        self.budget.live_bytes()
    }

    /// Returns the instantaneous live bytes currently held across this cache.
    ///
    /// Accepts `&self`. Alias for [`Self::live_bytes`]. Performs no I/O and cannot fail.
    pub fn retained_bytes(&self) -> usize {
        self.live_bytes()
    }

    /// Returns the peak live byte count ever observed across all concurrent reservations.
    ///
    /// Accepts `&self`. Guaranteed `<= max_total_bytes` at every instant. Performs no I/O.
    #[cfg(test)]
    pub(crate) fn peak_live_bytes(&self) -> usize {
        self.budget.peak_live_bytes()
    }

    /// Returns a handle to the underlying [`BudgetTracker`] so tests can verify `live_bytes() == 0`
    /// after dropping both the cache and all external `Arc` references.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    #[cfg(test)]
    fn budget_tracker(&self) -> Arc<BudgetTracker> {
        Arc::clone(&self.budget)
    }

    /// Returns the total number of individual shard `stat()` probes executed through this cache.
    ///
    /// Accepts `&self`. Returns a monotonically non-decreasing counter. Performs no I/O
    /// and cannot fail.
    #[cfg(test)]
    pub(crate) fn shard_stat_checks(&self) -> u64 {
        self.shard_stat_checks.load(Ordering::Relaxed)
    }

    /// Returns the total number of cached shard-verification hits served without re-statting.
    ///
    /// Accepts `&self`. Returns a monotonically non-decreasing counter. Performs no I/O
    /// and cannot fail.
    #[cfg(test)]
    pub(crate) fn shard_cache_hits(&self) -> u64 {
        self.shard_cache_hits.load(Ordering::Relaxed)
    }

    /// Returns the total number of full shard-package inode-deduplication aggregations computed.
    ///
    /// Accepts `&self`. Increments once per shard-package verification miss (zero times on `O(1)`
    /// cache hits). Performs no I/O and cannot fail.
    #[cfg(test)]
    pub(crate) fn shard_aggregations(&self) -> u64 {
        self.shard_aggregations.load(Ordering::Relaxed)
    }

    /// Returns the number of canonical directory slots currently resident in the cache.
    ///
    /// Accepts `&self`. Acquires the cache map mutex briefly without performing I/O.
    /// Cannot fail.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .len()
    }

    /// Records one physical companion file open on the observable atomic counter.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    fn record_file_opened(&self) {
        self.files_opened.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one shard `stat()` verification probe on the observable atomic counter.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    fn record_shard_stat(&self) {
        self.shard_stat_checks.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one shard-package byte-aggregation pass on the observable atomic counter.
    ///
    /// Accepts `&self`. Performs no I/O and cannot fail.
    fn record_shard_aggregation(&self) {
        self.shard_aggregations.fetch_add(1, Ordering::Relaxed);
    }

    /// Reserves `bytes` against [`Self::budget`] BEFORE allocating or parsing, evicting oldest
    /// idle resident directories under `self.inner` if needed.
    ///
    /// Accepts `&self`, `bytes`, and optional `protect_dir` (never evicted during its own load).
    /// Fast-path succeeds lock-free via atomic CAS when headroom exists. On contention/pressure,
    /// evicts oldest idle directories (`Arc::strong_count == 1`), dropping their [`BudgetPermit`]s
    /// immediately (lock-free `fetch_sub`) while leaving any detached live caller `Arc` permits
    /// charged. Returns `Some(BudgetPermit)` or `None` if the byte budget is saturated.
    fn try_reserve_budget(&self, bytes: usize, protect_dir: Option<&Path>) -> Option<BudgetPermit> {
        if self.budget.try_reserve_now(bytes) {
            return Some(BudgetPermit {
                tracker: Arc::clone(&self.budget),
                bytes,
            });
        }
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if self.budget.try_reserve_now(bytes) {
                return Some(BudgetPermit {
                    tracker: Arc::clone(&self.budget),
                    bytes,
                });
            }
            let victim = state
                .entries
                .iter()
                .filter(|(key, entry)| {
                    protect_dir != Some(key.as_path()) && Arc::strong_count(&entry.slot) == 1
                })
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone());
            let key = victim?;
            // Dropping `removed` immediately releases unreferenced `BudgetPermit`s lock-free.
            let removed = state.entries.remove(&key);
            drop(removed);
        }
    }

    /// Looks up or inserts the single-flight [`DirSlot`] for `canonical_dir` under hard LRU and
    /// pre-reserved aggregate byte-budget caps ([W2-R8]).
    ///
    /// Accepts `&self` and a lexical directory key `canonical_dir`. Enforces both
    /// `self.max_dirs` total resident slots and `self.budget.max_bytes` total live bytes:
    /// evicts oldest **idle** slots (`Arc::strong_count == 1`) when full and reserves the
    /// slot's base RAII [`BudgetPermit`] BEFORE allocating [`DirSlot`]. If all resident slots
    /// are simultaneously in flight or live callers saturate the byte budget, returns
    /// [`CacheSlotLookup::Capped`] without allocating transient slots or permitting unshared
    /// direct I/O. Releases the global mutex immediately before returning. Cannot fail.
    fn get_or_insert_slot(&self, canonical_dir: PathBuf) -> CacheSlotLookup {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.clock = state.clock.saturating_add(1);
        let tick = state.clock;
        if let Some(entry) = state.entries.get_mut(&canonical_dir) {
            entry.last_used = tick;
            return CacheSlotLookup::Slot(Arc::clone(&entry.slot));
        }

        let base_cost = estimate_dir_slot_base_bytes(&canonical_dir);
        while state.entries.len() >= self.max_dirs {
            let victim = state
                .entries
                .iter()
                .filter(|(_, entry)| Arc::strong_count(&entry.slot) == 1)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone());
            match victim {
                Some(key) => {
                    let removed = state.entries.remove(&key);
                    drop(removed);
                }
                None => {
                    return CacheSlotLookup::Capped;
                }
            }
        }

        // Reserve base slot budget BEFORE constructing `DirSlot`, evicting idle dirs if needed.
        let slot_permit = loop {
            if self.budget.try_reserve_now(base_cost) {
                break BudgetPermit {
                    tracker: Arc::clone(&self.budget),
                    bytes: base_cost,
                };
            }
            let victim = state
                .entries
                .iter()
                .filter(|(_, entry)| Arc::strong_count(&entry.slot) == 1)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone());
            match victim {
                Some(key) => {
                    let removed = state.entries.remove(&key);
                    drop(removed);
                }
                None => return CacheSlotLookup::Capped,
            }
        };

        let slot = Arc::new(DirSlot::with_max_packages(
            canonical_dir.clone(),
            self.max_packages_per_dir,
            slot_permit,
        ));
        state.entries.insert(
            canonical_dir,
            CacheEntry {
                slot: Arc::clone(&slot),
                last_used: tick,
            },
        );
        CacheSlotLookup::Slot(slot)
    }

    /// Retrieves or initializes cached directory companion facts without holding the global mutex during I/O.
    ///
    /// Accepts `&self`, the verified `parent_dir`, and `slot`. Reserves [`DIR_FACTS_RESERVE_BYTES`]
    /// BEFORE opening or parsing any companion file, shrinks the RAII [`BudgetPermit`] to the exact
    /// retained footprint after loading, and increments [`Self::cache_hits`] on lock-free `O(1)`
    /// cache hits. Returns [`CachedDirFactsLookup`]. Cannot fail.
    fn get_or_load_dir_facts(
        &self,
        parent_dir: &Path,
        slot: &Arc<DirSlot>,
    ) -> CachedDirFactsLookup {
        match slot.base_facts.get_or_try_init(
            self,
            Some(&slot.dir_key),
            DIR_FACTS_RESERVE_BYTES,
            || load_dir_companion_facts(parent_dir, self, Some(&slot.dir_key)),
            estimate_dir_facts_bytes,
        ) {
            CellOutcome::Hit(facts) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                CachedDirFactsLookup::Loaded(facts)
            }
            CellOutcome::Miss(facts) => CachedDirFactsLookup::Loaded(facts),
            CellOutcome::Capped => CachedDirFactsLookup::Capped,
        }
    }

    /// Retrieves or lazily parses fallback `tokenizer.json` vocabulary size for `slot`.
    ///
    /// Accepts `&self`, `parent_dir`, and `slot`. Reserves [`TOKENIZER_FALLBACK_RESERVE_BYTES`]
    /// BEFORE opening `tokenizer.json`, budgets transient JSON read buffers against [`Self::budget`],
    /// and reconciles the RAII permit down to exact size after loading. Returns
    /// [`CachedTokenizerLookup`]. Cannot fail.
    fn get_or_load_tokenizer_fallback(
        &self,
        parent_dir: &Path,
        slot: &Arc<DirSlot>,
    ) -> CachedTokenizerLookup {
        match slot.tokenizer_fallback.get_or_try_init(
            self,
            Some(&slot.dir_key),
            TOKENIZER_FALLBACK_RESERVE_BYTES,
            || load_tokenizer_json_fallback(parent_dir, self, Some(&slot.dir_key)),
            estimate_tokenizer_bytes,
        ) {
            CellOutcome::Hit(tok) | CellOutcome::Miss(tok) => CachedTokenizerLookup::Loaded(tok),
            CellOutcome::Capped => CachedTokenizerLookup::Capped,
        }
    }

    /// Retrieves or parses one allowlisted `*.safetensors.index.json` file for `slot` ([W2-R8]).
    ///
    /// Accepts `&self`, `parent_dir`, `slot`, and validated `index_name`. Reserves
    /// [`INDEX_SLOT_RESERVE_BYTES`] BEFORE opening or parsing the index file, budgets the
    /// transient JSON read buffer against [`Self::budget`], reconciles the RAII permit to exact
    /// retained size, and returns an immutable `Arc<Budgeted<ParsedIndexSlot>>` (`O(1)` lock-free
    /// on hit). Returns [`CachedIndexLookup::Capped`] when the per-directory sub-map cap or
    /// aggregate byte budget is saturated, without falling back to uncached I/O.
    fn get_or_load_index(
        &self,
        parent_dir: &Path,
        slot: &Arc<DirSlot>,
        index_name: &str,
    ) -> CachedIndexLookup {
        let Some(cell) = slot.get_or_create_index_slot(self, index_name) else {
            return CachedIndexLookup::Capped;
        };
        match cell.get_or_try_init(
            self,
            Some(&slot.dir_key),
            INDEX_SLOT_RESERVE_BYTES,
            || load_safetensors_index(parent_dir, index_name, self, Some(&slot.dir_key)),
            estimate_index_payload_bytes,
        ) {
            CellOutcome::Hit(idx) | CellOutcome::Miss(idx) => CachedIndexLookup::Loaded(idx),
            CellOutcome::Capped => CachedIndexLookup::Capped,
        }
    }

    /// Retrieves or executes bounded `stat()` verification for a shard set keyed by `package_id` ([W2-R8]).
    ///
    /// Accepts `&self`, `parent_dir`, `slot`, `package_id`, `expected_count`, and a lazy closure
    /// `build_expected` that produces the expected shard basename list ONLY on cache miss.
    /// Reserves a conservative byte budget proportional to `expected_count` BEFORE building or
    /// statting, reconciles the RAII permit down to exact retained size, and returns an immutable
    /// `Arc<Budgeted<ShardVerification>>` (`O(1)` lock-free on hit). Returns
    /// [`CachedShardLookup::Capped`] when the per-directory cap or aggregate byte budget is saturated.
    fn get_or_verify_shards<'a, F>(
        &self,
        parent_dir: &Path,
        slot: &Arc<DirSlot>,
        package_id: &str,
        expected_count: usize,
        build_expected: F,
    ) -> CachedShardLookup
    where
        F: FnOnce() -> Cow<'a, [String]>,
    {
        let Some(cell) = slot.get_or_create_shard_slot(self, package_id) else {
            return CachedShardLookup::Capped;
        };
        let reserve = estimate_shard_reserve_bytes(expected_count);
        match cell.get_or_try_init(
            self,
            Some(&slot.dir_key),
            reserve,
            || {
                let expected = build_expected();
                Some(verify_shard_files_on_disk(parent_dir, &expected, self))
            },
            estimate_shard_payload_bytes,
        ) {
            CellOutcome::Hit(ver) => {
                self.shard_cache_hits.fetch_add(1, Ordering::Relaxed);
                CachedShardLookup::Verified(ver)
            }
            CellOutcome::Miss(ver) => CachedShardLookup::Verified(ver),
            CellOutcome::Capped => CachedShardLookup::Capped,
        }
    }

    /// Retrieves or executes confined `stat_companion_pinned` for one ONNX external-data sidecar ([W2-R8]).
    ///
    /// Accepts `&self`, `parent_dir`, `slot`, and validated `sidecar_name`. Reserves sidecar
    /// payload bytes BEFORE calling `stat_safe_companion`. Returns [`CachedSidecarLookup::Capped`]
    /// when the per-directory cap or aggregate byte budget is saturated, without direct I/O.
    fn get_or_stat_onnx_sidecar(
        &self,
        parent_dir: &Path,
        slot: &Arc<DirSlot>,
        sidecar_name: &str,
    ) -> CachedSidecarLookup {
        let Some(cell) = slot.get_or_create_sidecar_slot(self, sidecar_name) else {
            return CachedSidecarLookup::Capped;
        };
        let reserve = size_of::<Budgeted<Option<CompanionFileStat>>>();
        match cell.get_or_try_init(
            self,
            Some(&slot.dir_key),
            reserve,
            || {
                self.record_shard_stat();
                Some(stat_safe_companion(parent_dir, sidecar_name))
            },
            |_| size_of::<Budgeted<Option<CompanionFileStat>>>(),
        ) {
            CellOutcome::Hit(stat) => {
                self.shard_cache_hits.fetch_add(1, Ordering::Relaxed);
                CachedSidecarLookup::Statted(**stat)
            }
            CellOutcome::Miss(stat) => CachedSidecarLookup::Statted(**stat),
            CellOutcome::Capped => CachedSidecarLookup::Capped,
        }
    }
}

/// Estimates the base retained byte footprint of one [`DirSlot`] + [`CacheEntry`] map slot.
///
/// Accepts `dir_key`. Returns the deterministic byte estimate. Performs no I/O and cannot fail.
fn estimate_dir_slot_base_bytes(dir_key: &Path) -> usize {
    dir_key.as_os_str().len()
        + size_of::<PathBuf>()
        + size_of::<CacheEntry>()
        + size_of::<DirSlot>()
}

/// Estimates the map-entry overhead for inserting one `key` + [`SubMapSlot<T>`] into a per-directory map.
///
/// Accepts `key`. Returns the deterministic map-entry byte cost. Performs no I/O and cannot fail.
fn estimate_submap_entry_bytes<T>(key: &str) -> usize {
    key.len() + size_of::<String>() + size_of::<SubMapSlot<T>>() + size_of::<SingleFlightCell<T>>()
}

/// Estimates the retained heap byte footprint of an optional string field.
///
/// Accepts `opt`. Returns `opt.as_ref().map_or(0, String::len)`. Performs no I/O and cannot fail.
fn estimate_opt_string_bytes(opt: &Option<String>) -> usize {
    opt.as_ref().map_or(0, String::len)
}

/// Estimates the retained byte footprint of a [`Diagnostic`] slice.
///
/// Accepts `diags`. Returns the sum of struct sizes and message/code string lengths.
/// Performs no I/O and cannot fail.
fn estimate_diagnostics_bytes(diags: &[Diagnostic]) -> usize {
    diags
        .iter()
        .map(|d| size_of::<Diagnostic>() + d.code.len() + d.message.len())
        .sum()
}

/// Estimates the retained byte footprint of one cached [`DirCompanionFacts`] snapshot.
///
/// Accepts `facts`. Accounts for all retained config, adapter, model_index, readme, path hint,
/// consulted filename, and diagnostic allocations. Performs no I/O and cannot fail.
fn estimate_dir_facts_bytes(facts: &DirCompanionFacts) -> usize {
    let mut bytes = size_of::<Budgeted<DirCompanionFacts>>();
    if let Some(ref cfg) = facts.config {
        bytes += estimate_opt_string_bytes(&cfg.model_type)
            + estimate_opt_string_bytes(&cfg.name_or_path)
            + estimate_opt_string_bytes(&cfg.torch_dtype)
            + cfg
                .architectures
                .iter()
                .map(|a| size_of::<String>() + a.len())
                .sum::<usize>();
        if let Some(ref q) = cfg.quantization_config {
            bytes += estimate_opt_string_bytes(&q.quant_method) + estimate_opt_string_bytes(&q.fmt);
        }
    }
    if let Some(ref adapter) = facts.adapter_config {
        bytes += estimate_opt_string_bytes(&adapter.peft_type)
            + estimate_opt_string_bytes(&adapter.base_model_name_or_path);
    }
    if let Some(ref idx) = facts.model_index {
        bytes += estimate_opt_string_bytes(&idx.class_name);
    }
    if let Some(ref readme) = facts.readme {
        bytes += estimate_opt_string_bytes(&readme.license)
            + estimate_opt_string_bytes(&readme.base_model)
            + estimate_opt_string_bytes(&readme.pipeline_tag)
            + estimate_opt_string_bytes(&readme.library_name)
            + readme
                .tags
                .iter()
                .map(|t| size_of::<String>() + t.len())
                .sum::<usize>();
    }
    if let Some((ref org, ref repo)) = facts.hf_cache_repo {
        bytes += org.len() + repo.len();
    }
    bytes += facts
        .consulted_base_files
        .iter()
        .map(|f| size_of::<String>() + f.len())
        .sum::<usize>();
    bytes + estimate_diagnostics_bytes(&facts.diagnostics)
}

/// Estimates the retained byte footprint of one cached [`TokenizerFallbackFacts`] snapshot.
///
/// Accepts `tok`. Accounts for struct and diagnostic allocations. Performs no I/O and cannot fail.
fn estimate_tokenizer_bytes(tok: &TokenizerFallbackFacts) -> usize {
    size_of::<Budgeted<TokenizerFallbackFacts>>() + estimate_diagnostics_bytes(&tok.diagnostics)
}

/// Estimates the retained byte footprint of one cached [`ParsedIndexSlot`] payload.
///
/// Accepts `parsed`. Accounts for struct size, all retained unique shard basenames, and diagnostics.
/// Performs no I/O and cannot fail.
fn estimate_index_payload_bytes(parsed: &ParsedIndexSlot) -> usize {
    size_of::<Budgeted<ParsedIndexSlot>>()
        + parsed
            .unique_shards
            .iter()
            .map(|s| size_of::<String>() + s.len())
            .sum::<usize>()
        + estimate_diagnostics_bytes(&parsed.diagnostics)
}

/// Computes the conservative pre-allocation reservation for verifying `expected_count` shards.
///
/// Accepts `expected_count`. Clamps to [`COMPANION_MAX_SHARDS`] and returns a byte upper bound
/// guaranteed `>= estimate_shard_payload_bytes` for any valid shard verification result.
/// Performs no I/O and cannot fail.
fn estimate_shard_reserve_bytes(expected_count: usize) -> usize {
    size_of::<Budgeted<ShardVerification>>()
        + expected_count.min(COMPANION_MAX_SHARDS) * SHARD_ENTRY_RESERVE_BYTES
}

/// Estimates the retained byte footprint of one cached [`ShardVerification`] payload.
///
/// Accepts `verify`. Accounts for struct size, per-shard basename/stat map entries, and
/// deduplicated inode map entries. Performs no I/O and cannot fail.
fn estimate_shard_payload_bytes(verify: &ShardVerification) -> usize {
    let entries_bytes: usize = verify
        .verified_entries
        .keys()
        .map(|name| size_of::<String>() + name.len() + size_of::<CompanionFileStat>() + 16)
        .sum();
    let inodes_bytes =
        verify.unique_inodes.len() * (size_of::<(u64, u64)>() + size_of::<u64>() + 8);
    size_of::<Budgeted<ShardVerification>>() + entries_bytes + inodes_bytes
}

/// Parsed fields retained from sibling `config.json` (bounded, zero DOM retention).
#[derive(Debug, Clone, Default)]
struct ParsedConfigJson {
    model_type: Option<String>,
    architectures: Vec<String>,
    vocab_size: Option<u64>,
    context_length: Option<u64>,
    has_text_config: bool,
    has_vision_config: bool,
    has_audio_config: bool,
    has_video_config: bool,
    quantization_config: Option<QuantizationHint>,
    name_or_path: Option<String>,
    torch_dtype: Option<String>,
}

/// Parsed fields retained from sibling `adapter_config.json`.
#[derive(Debug, Clone, Default)]
struct ParsedAdapterConfig {
    peft_type: Option<String>,
    base_model_name_or_path: Option<String>,
}

/// Parsed fields retained from sibling Diffusers `model_index.json`.
#[derive(Debug, Clone, Default)]
struct ParsedModelIndex {
    class_name: Option<String>,
}

/// Parsed fields retained from sibling `tokenizer_config.json`.
#[derive(Debug, Clone, Default)]
struct ParsedTokenizerConfig {
    vocab_size: Option<u64>,
    model_max_length: Option<u64>,
    has_tool_chat_template: bool,
}

/// Parsed fields retained from fenced `README.md` YAML frontmatter.
#[derive(Debug, Clone, Default)]
struct ParsedReadmeFrontmatter {
    license: Option<String>,
    base_model: Option<String>,
    pipeline_tag: Option<String>,
    tags: Vec<String>,
    library_name: Option<String>,
}

/// Cached result of lazy fallback `tokenizer.json` vocab-entry streaming.
#[derive(Debug, Clone, Default)]
struct TokenizerFallbackFacts {
    consulted: bool,
    vocab_size: Option<u64>,
    diagnostics: Vec<Diagnostic>,
    partial: bool,
}

/// Cached result of streaming one `*.safetensors.index.json` manifest.
#[derive(Debug, Clone, Default)]
struct ParsedIndexSlot {
    present: bool,
    /// True whenever the index exists on disk (or failed to open/read) but shard membership
    /// could not be completely resolved (exceeded 4 MiB cap, malformed JSON, unreadable file,
    /// shard count/byte cap hit, or unsafe `weight_map` entry).
    unresolved: bool,
    total_size: Option<u64>,
    unique_shards: Vec<String>,
    shard_cap_exceeded: bool,
    invalid_shard_entry: bool,
    diagnostics: Vec<Diagnostic>,
    partial: bool,
}

/// Cached immutable result of bounded `stat()` verification across all expected shards in one package.
///
/// Precomputes the `(dev, ino)`-deduplicated byte total once on miss so every subsequent shard
/// inspection in a multi-shard checkpoint resolves `package_bytes` and primary-file replacement
/// consistency in `O(1)` time without cloning or looping over all `N` shards.
#[derive(Debug, Clone, Default)]
struct ShardVerification {
    complete: bool,
    verified_count: usize,
    /// Verified `(len, dev, ino)` stats keyed by unique logical shard basename (`<= 512`, `O(1)` lookup).
    verified_entries: HashMap<String, CompanionFileStat>,
    /// Deduplicated `(dev, ino) -> len` map precomputed once during verification (`O(1)` lookup).
    unique_inodes: HashMap<(u64, u64), u64>,
    /// True if two shard entries sharing `(dev, ino)` observed disagreeing lengths.
    inode_len_conflict: bool,
    /// Precomputed checked sum of `len` across all distinct `(dev, ino)` in `unique_inodes`.
    precomputed_total_bytes: Option<u64>,
    /// True iff `precomputed_total_bytes` overflowed `u64`.
    precomputed_overflow: bool,
}

/// Directory-level allowlisted companion facts cached once per canonical parent directory.
#[derive(Debug, Clone, Default)]
struct DirCompanionFacts {
    config: Option<ParsedConfigJson>,
    adapter_config: Option<ParsedAdapterConfig>,
    model_index: Option<ParsedModelIndex>,
    tokenizer_config: Option<ParsedTokenizerConfig>,
    readme: Option<ParsedReadmeFrontmatter>,
    has_license_file: bool,
    hf_cache_repo: Option<(String, String)>,
    consulted_base_files: Vec<String>,
    diagnostics: Vec<Diagnostic>,
    partial: bool,
}

/// Parsed canonical shard filename pattern `<prefix>-<5digit>-of-<5digit>.<ext>`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FilenameShardPattern {
    prefix: String,
    index: u32,
    count: u32,
    ext: String,
}

/// Constructs a content-free [`Diagnostic`] at [`DiagnosticStage::Metadata`].
///
/// Accepts `severity`, stable `code`, and content-free `message`. Returns a
/// [`Diagnostic`] with `unit_index: None`. Performs no I/O and cannot fail.
fn metadata_diagnostic(
    severity: DiagnosticSeverity,
    code: &str,
    message: impl Into<String>,
) -> Diagnostic {
    Diagnostic {
        stage: DiagnosticStage::Metadata,
        severity,
        code: code.to_owned(),
        message: message.into(),
        unit_index: None,
    }
}

/// Returns `true` when `name` is a safe single basename with no path separators, traversal, or oversize length.
///
/// Accepts a string slice `name`. Returns `true` only when non-empty, `<= MAX_SHARD_BASENAME_BYTES`
/// (255 bytes), not `"."`, not `".."`, and free of `'/'`, `'\\'`, and `'\0'`.
/// Performs no I/O and cannot fail.
fn is_safe_single_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SHARD_BASENAME_BYTES
        && name != "."
        && name != ".."
        && !name.bytes().any(|b| b == b'/' || b == b'\\' || b == 0)
}

/// Returns `true` when `segment` is a valid Hugging Face `<org>` or `<repo>` token.
///
/// Accepts a string slice `segment`. Returns `true` iff non-empty, not `.` or `..`,
/// and composed solely of `[A-Za-z0-9._-]`. Performs no I/O and cannot fail.
fn is_safe_hf_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Truncates `text` cleanly to at most `max_bytes` UTF-8 bytes without splitting characters.
///
/// Accepts `text` and `max_bytes`. Returns a trimmed clean `Option<String>` rejecting
/// empty strings or strings containing ASCII control characters (`< 0x20` or `0x7F`).
/// Performs no I/O and cannot fail.
fn sanitize_bounded_text(text: &str, max_bytes: usize) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return None;
    }
    if trimmed.len() <= max_bytes {
        return Some(trimmed.to_owned());
    }
    let mut end = max_bytes;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    if end == 0 {
        None
    } else {
        Some(trimmed[..end].to_owned())
    }
}

/// Converts one ASCII hex digit byte into its numeric nibble value (`0..=15`).
///
/// Accepts `byte`. Returns `Some(0..=15)` for `0-9`, `a-f`, `A-F`, or `None` otherwise.
/// Performs no I/O and cannot fail.
fn ascii_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Validates one path segment inside an allowed Hugging Face `/tree/`, `/blob/`, or `/resolve/` tail ([W2-R7]).
///
/// Accepts `segment` (one `/`-delimited component). Rejects empty segments, `.` or `..`
/// (raw or percent-decoded), backslashes, `?`, `#`, ASCII control/whitespace bytes, malformed
/// `%` escapes, double-encoding (`%25`), and any percent-decoded `/`, `\`, `%`, `?`, `#`,
/// NUL, or ASCII control/whitespace byte. Returns `true` iff safe. Performs no I/O and cannot panic.
fn is_safe_hf_url_tail_segment(segment: &str) -> bool {
    if segment.is_empty() || segment == "." || segment == ".." {
        return false;
    }
    let bytes = segment.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b == b'%' {
            let Some(&h1) = bytes.get(idx + 1) else {
                return false;
            };
            let Some(&h2) = bytes.get(idx + 2) else {
                return false;
            };
            let (Some(hi), Some(lo)) = (ascii_hex_nibble(h1), ascii_hex_nibble(h2)) else {
                return false;
            };
            let ch = (hi << 4) | lo;
            // Reject encoded separators, double-encoding `%25`, query/fragment, NUL, and control/space bytes.
            if ch <= 0x20 || ch == 0x7F || matches!(ch, b'/' | b'\\' | b'%' | b'?' | b'#') {
                return false;
            }
            decoded.push(ch);
            idx += 3;
        } else {
            if b <= 0x20 || b == 0x7F || matches!(b, b'/' | b'\\' | b'?' | b'#') {
                return false;
            }
            decoded.push(b);
            idx += 1;
        }
    }
    if decoded.is_empty() || decoded == b"." || decoded == b".." {
        return false;
    }
    if let Ok(decoded_str) = std::str::from_utf8(&decoded)
        && decoded_str
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    true
}

/// Parses an explicit Hugging Face model URL into normalized `(org, repo)` segments ([W2-B6], [W2-B7], [W2-R7]).
///
/// Accepts `raw`. Uses UTF-8 boundary-safe ASCII scheme matching (`http://` or `https://`),
/// validates host `huggingface.co` (or `www.huggingface.co`), rejects queries (`?`), fragments
/// (`#`), backslashes (`\`), and whitespace/control characters anywhere in the URL, validates
/// two `[A-Za-z0-9._-]+` path segments (excluding `datasets`, `spaces`, and `docs`), and
/// validates the entire URL tail allowing ONLY `""`, `"/"`, `".git"`, `"/tree/<safe>"`,
/// `"/blob/<safe>"`, or `"/resolve/<safe>"` (rejecting percent-encoded traversal, separators,
/// double-encoding, and malformed `%` escapes). Returns `Some((org, repo))` or `None`.
/// Performs no I/O and cannot panic.
pub(crate) fn parse_hf_repo_url(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7F || matches!(b, b'?' | b'#' | b'\\'))
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    let after_scheme = if trimmed
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
    {
        trimmed.get(8..)?
    } else if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
    {
        trimmed.get(7..)?
    } else {
        return None;
    };
    let slash_idx = after_scheme.find('/')?;
    let host = after_scheme.get(..slash_idx)?;
    if !host.eq_ignore_ascii_case("huggingface.co")
        && !host.eq_ignore_ascii_case("www.huggingface.co")
    {
        return None;
    }
    let rest = after_scheme.get(slash_idx + 1..)?;
    let org_slash = rest.find('/')?;
    let org = rest.get(..org_slash)?;
    if org.eq_ignore_ascii_case("datasets")
        || org.eq_ignore_ascii_case("spaces")
        || org.eq_ignore_ascii_case("docs")
    {
        return None;
    }
    let after_org = rest.get(org_slash + 1..)?;
    let (raw_repo, tail) = match after_org.find('/') {
        Some(idx) => (after_org.get(..idx)?, after_org.get(idx..)?),
        None => (after_org, ""),
    };
    let repo = if let Some(stripped) = raw_repo.strip_suffix(".git") {
        if !tail.is_empty() {
            return None;
        }
        stripped
    } else {
        raw_repo
    };
    if !is_safe_hf_segment(org) || !is_safe_hf_segment(repo) {
        return None;
    }

    // Validate the ENTIRE URL path remainder strictly ([W2-B7], [W2-R7]).
    let tail_valid = if tail.is_empty() || tail == "/" {
        true
    } else if let Some(sub) = tail
        .strip_prefix("/tree/")
        .or_else(|| tail.strip_prefix("/blob/"))
        .or_else(|| tail.strip_prefix("/resolve/"))
    {
        let sub_no_trailing = sub.strip_suffix('/').unwrap_or(sub);
        !sub_no_trailing.is_empty() && sub_no_trailing.split('/').all(is_safe_hf_url_tail_segment)
    } else {
        false
    };
    if !tail_valid {
        return None;
    }
    Some((org.to_owned(), repo.to_owned()))
}

/// Validates and canonicalizes an explicit Hugging Face repository URL to `"https://huggingface.co/<org>/<repo>"` ([W2-R7]).
///
/// Accepts `raw`. Shared single-source-of-truth validator called by both companion enrichment
/// and binary header readers (such as `models/gguf.rs`). Returns `Some(canonical_url)` when
/// `raw` passes [`parse_hf_repo_url`], or `None` for non-HF, malformed, or unsafe URLs.
/// Performs no I/O and cannot panic.
pub(crate) fn canonicalize_hf_repo_url(raw: &str) -> Option<String> {
    let (org, repo) = parse_hf_repo_url(raw)?;
    Some(format_hf_repo_url(&org, &repo))
}

/// Formats a canonical Hugging Face model repository URL from validated `(org, repo)`.
///
/// Accepts `org` and `repo`. Returns `"https://huggingface.co/<org>/<repo>"`.
/// Performs no I/O and cannot fail.
fn format_hf_repo_url(org: &str, repo: &str) -> String {
    format!("https://huggingface.co/{org}/{repo}")
}

/// Parses a bare two-segment `<org>/<repo>` identifier (rejecting relative/local paths).
///
/// Accepts `raw`. Returns `Some((org, repo))` only when `raw` splits into exactly two
/// safe `[A-Za-z0-9._-]+` segments without leading path prefixes, schemes, or backslashes.
/// Performs no I/O and cannot fail.
fn parse_bare_hf_repo_id(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('.')
        || trimmed.starts_with('~')
        || trimmed.contains('\\')
        || trimmed.contains(':')
    {
        return None;
    }
    let mut parts = trimmed.split('/');
    let org = parts.next()?;
    let raw_repo = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let repo = raw_repo.strip_suffix(".git").unwrap_or(raw_repo);
    if !is_safe_hf_segment(org) || !is_safe_hf_segment(repo) {
        return None;
    }
    Some((org.to_owned(), repo.to_owned()))
}

/// Parses an ancestor directory component matching `models--<org>--<repo>` from `path`.
///
/// Accepts any file or directory `path`. Scans components from innermost to outermost
/// and returns `Some((org, repo))` for the nearest `models--<org>--<repo>` segment with
/// exactly two validated `[A-Za-z0-9._-]+` parts. Performs no I/O and cannot fail.
pub(crate) fn parse_hf_cache_path_hint(path: &Path) -> Option<(String, String)> {
    for component in path.components().rev() {
        let Component::Normal(part) = component else {
            continue;
        };
        let Some(name) = part.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_prefix("models--") else {
            continue;
        };
        let mut parts = rest.split("--");
        let Some(org) = parts.next() else {
            continue;
        };
        let Some(repo) = parts.next() else {
            continue;
        };
        if parts.next().is_none() && is_safe_hf_segment(org) && is_safe_hf_segment(repo) {
            return Some((org.to_owned(), repo.to_owned()));
        }
    }
    None
}

/// Produces a lexical absolute directory key for [`DirCompanionCache`] without following symlinks.
///
/// Accepts `parent_dir`. Joins with `std::env::current_dir()` when relative and folds `.`
/// and `..` lexically without calling `canonicalize` or touching the filesystem for symlink
/// resolution. Returns the normalized [`PathBuf`]. Cannot fail.
fn lexical_dir_key(parent_dir: &Path) -> PathBuf {
    let supplied = if parent_dir.is_absolute() {
        parent_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(parent_dir))
            .unwrap_or_else(|_| parent_dir.to_path_buf())
    };
    let mut normalized = PathBuf::new();
    for component in supplied.components() {
        match component {
            Component::RootDir | Component::Prefix(_) => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let _ = normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    normalized
}

/// Parses an explicit `base_model` string into normalized `<org>/<repo>` or clean bounded text.
///
/// Accepts `raw`. Rejects empty strings, control characters, and local filesystem paths
/// (`/path`, `./path`, `../path`, `~/path`, Windows drive paths). Normalizes Hugging Face
/// URLs to `<org>/<repo>` and caps clean identifiers at [`MAX_BASE_MODEL_BYTES`].
/// Performs no I/O and cannot fail.
fn normalize_base_model(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| b < 0x20 || b == 0x7F)
        || trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || trimmed.starts_with('~')
        || trimmed.contains('\\')
    {
        return None;
    }
    // Reject Windows drive-letter local paths such as `C:/models/foo`.
    if trimmed.len() >= 2
        && trimmed.as_bytes()[0].is_ascii_alphabetic()
        && trimmed.as_bytes()[1] == b':'
    {
        return None;
    }
    if let Some((org, repo)) = parse_hf_repo_url(trimmed) {
        return Some(format!("{org}/{repo}"));
    }
    if let Some((org, repo)) = parse_bare_hf_repo_id(trimmed) {
        return Some(format!("{org}/{repo}"));
    }
    sanitize_bounded_text(trimmed, MAX_BASE_MODEL_BYTES)
}

/// Outcome of attempting to open one allowlisted companion file via pinned root-to-leaf `openat`.
enum SafeCompanionOpen {
    /// Regular same-mount file (or admitted 1-hop symlink) opened cleanly with observed byte length.
    Opened(File, u64),
    /// Companion entry is genuinely absent or silently rejected (e.g. unsupported platform or disallowed link).
    AbsentOrRejected,
    /// Companion entry is a dangling 1-hop symbolic link whose target is missing (`ErrorKind::NotFound`).
    DanglingSymlink,
}

/// Safely opens one allowlisted companion file inside `parent_dir` via root-to-leaf pinned `openat` ([W2-B5]).
///
/// Accepts `parent_dir` and a validated single filename `basename`. Delegates exclusively to
/// [`crate::hashing::open_companion_pinned`], which walks every ancestor from `"/"` with
/// `O_DIRECTORY | O_NOFOLLOW`, enforces same-`st_dev` confinement for regular files, 1-hop
/// same-directory symlinks, and exact `../../blobs/<blob>` HF snapshot links, returns `Ok(None)`
/// when genuinely absent, returns `Err(ErrorKind::NotFound)` on dangling 1-hop symlinks, and
/// fails closed on unverified platforms. Returns [`SafeCompanionOpen`]. Never panics.
fn open_safe_companion(parent_dir: &Path, basename: &str) -> SafeCompanionOpen {
    if !is_safe_single_filename(basename) {
        return SafeCompanionOpen::AbsentOrRejected;
    }
    match crate::hashing::open_companion_pinned(parent_dir, basename) {
        Ok(Some(file)) => match file.metadata() {
            Ok(meta) => SafeCompanionOpen::Opened(file, meta.len()),
            Err(_) => SafeCompanionOpen::DanglingSymlink,
        },
        Ok(None) => SafeCompanionOpen::AbsentOrRejected,
        Err(err) if err.kind() == io::ErrorKind::NotFound => SafeCompanionOpen::DanglingSymlink,
        Err(_) => SafeCompanionOpen::AbsentOrRejected,
    }
}

/// Safely `stat()`-verifies one allowlisted companion, shard, or ONNX sidecar via pinned `openat` ([W2-B5]).
///
/// Accepts `parent_dir` and a validated single filename `basename`. Delegates exclusively to
/// [`crate::hashing::stat_companion_pinned`], enforcing the exact root-to-leaf confinement
/// boundary without reading payload bytes. Returns `Some(CompanionFileStat)` carrying
/// `(len, dev, ino)` when admitted, or `None` when absent or rejected. Never panics.
fn stat_safe_companion(parent_dir: &Path, basename: &str) -> Option<CompanionFileStat> {
    if !is_safe_single_filename(basename) {
        return None;
    }
    crate::hashing::stat_companion_pinned(parent_dir, basename).ok()?
}

/// Outcome of streaming a bounded JSON companion file (`<= 4 MiB`).
enum BoundedJsonOutcome<T> {
    Parsed(T),
    CapExceeded,
    /// Shared cache byte budget could not reserve the transient read buffer before allocation.
    BudgetExceeded,
    /// Content-free JSON parse error location (never retains raw rejected tokens).
    ParseFailed {
        line: usize,
        column: usize,
    },
}

/// Deserializes a bounded companion JSON file via a streaming [`DeserializeSeed`] without DOM allocation,
/// budgeting the transient read buffer against `cache` BEFORE allocating or growing the input `Vec<u8>`.
///
/// Accepts an opened `file`, its observed `file_len`, a [`DeserializeSeed`] `seed`, `cache`, and
/// optional `protect_dir`. Rejects files exceeding [`COMPANION_JSON_MAX_BYTES`] before reading any
/// bytes, reserves a transient [`BudgetPermit`] for `file_len` BEFORE calling `Vec::with_capacity`,
/// reads through [`BoundedReader`] in fixed stack chunks while reserving any concurrent growth via
/// `io_permit.reconcile` + `reserve_exact` BEFORE extending `bytes`, then runs zero-DOM slice lexing
/// via `serde_json::Deserializer::from_slice` and checks trailing garbage via `Deserializer::end()`.
/// Drops both `bytes` and `io_permit` immediately on return. Returns [`BoundedJsonOutcome`] carrying
/// ONLY numeric `(line, column)` on parse failure (never raw Serde error text).
fn parse_bounded_json_seed<T, S>(
    file: File,
    file_len: u64,
    seed: S,
    cache: &DirCompanionCache,
    protect_dir: Option<&Path>,
) -> BoundedJsonOutcome<T>
where
    S: for<'de> DeserializeSeed<'de, Value = T>,
{
    if file_len > COMPANION_JSON_MAX_BYTES {
        return BoundedJsonOutcome::CapExceeded;
    }
    let initial_cap = usize::try_from(file_len).unwrap_or(usize::MAX);
    let Some(mut io_permit) = cache.try_reserve_budget(initial_cap.max(1), protect_dir) else {
        return BoundedJsonOutcome::BudgetExceeded;
    };
    let mut reader = BoundedReader::new(file, COMPANION_JSON_MAX_BYTES);
    let mut bytes = Vec::with_capacity(initial_cap);
    let mut chunk = [0u8; 8 * 1024];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let needed = bytes.len().saturating_add(n);
                if needed > io_permit.bytes {
                    if !io_permit.reconcile(needed, cache, protect_dir) {
                        return BoundedJsonOutcome::BudgetExceeded;
                    }
                    if bytes.capacity() < needed {
                        bytes.reserve_exact(needed - bytes.len());
                    }
                }
                bytes.extend_from_slice(&chunk[..n]);
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return if reader.cap_hit() {
                    BoundedJsonOutcome::CapExceeded
                } else {
                    BoundedJsonOutcome::ParseFailed { line: 0, column: 0 }
                };
            }
        }
    }
    if reader.cap_hit() || (bytes.len() as u64) > COMPANION_JSON_MAX_BYTES {
        return BoundedJsonOutcome::CapExceeded;
    }
    let mut de = serde_json::Deserializer::from_slice(&bytes);
    match seed
        .deserialize(&mut de)
        .and_then(|value| de.end().map(|()| value))
    {
        Ok(value) => BoundedJsonOutcome::Parsed(value),
        Err(err) => BoundedJsonOutcome::ParseFailed {
            line: err.line(),
            column: err.column(),
        },
    }
}

/// Lenient visitor decoding an optional `u64` from JSON integer or numeric string (ignoring other types).
struct OptionalU64Seed;

impl<'de> DeserializeSeed<'de> for OptionalU64Seed {
    type Value = Option<u64>;

    /// Deserializes an optional `u64` without failing on unrelated JSON types.
    ///
    /// Accepts `self` and any serde `Deserializer`. Returns `Ok(Some(v))` for non-negative
    /// integers or numeric strings, `Ok(None)` for null or mismatched scalar/container types,
    /// or a JSON syntax error if the stream is malformed.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(OptionalU64Visitor)
    }
}

/// Visitor backing [`OptionalU64Seed`].
struct OptionalU64Visitor;

impl<'de> Visitor<'de> for OptionalU64Visitor {
    type Value = Option<u64>;

    /// Writes the expected type description for serde error messages.
    ///
    /// Accepts `&self` and a formatter. Returns `fmt::Result`.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an optional non-negative integer or numeric string")
    }

    /// Accepts an unsigned integer directly.
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    /// Accepts a non-negative signed integer and ignores negative numbers.
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(u64::try_from(v).ok())
    }

    /// Ignores floating-point values (such as HF `1e30` `model_max_length` sentinels).
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Accepts numeric strings like `"14000000000"` found in `safetensors.index.json`.
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(v.trim().parse::<u64>().ok())
    }

    /// Ignores booleans cleanly.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores null cleanly.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Consumes and ignores unexpected sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    /// Consumes and ignores unexpected objects.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Lenient seed decoding an optional bounded clean string while ignoring non-string JSON values.
struct OptionalBoundedStringSeed(usize);

impl<'de> DeserializeSeed<'de> for OptionalBoundedStringSeed {
    type Value = Option<String>;

    /// Deserializes a bounded clean string, returning `None` on non-string values.
    ///
    /// Accepts `self` and any serde `Deserializer`. Returns `Ok(Some(s))` when a clean
    /// non-empty string is found, `Ok(None)` otherwise, or an error on JSON syntax failure.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(OptionalBoundedStringVisitor(self.0))
    }
}

/// Visitor backing [`OptionalBoundedStringSeed`].
struct OptionalBoundedStringVisitor(usize);

impl<'de> Visitor<'de> for OptionalBoundedStringVisitor {
    type Value = Option<String>;

    /// Writes the expected type description for serde error messages.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an optional string")
    }

    /// Sanitizes and bounds the string value.
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(sanitize_bounded_text(v, self.0))
    }

    /// Ignores null cleanly.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores booleans cleanly.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores integers cleanly.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores unsigned integers cleanly.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores floats cleanly.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Consumes and ignores unexpected sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    /// Consumes and ignores unexpected objects.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Lenient seed decoding an optional boolean while ignoring non-boolean JSON values.
struct OptionalBoolSeed;

impl<'de> DeserializeSeed<'de> for OptionalBoolSeed {
    type Value = Option<bool>;

    /// Deserializes an optional boolean without failing on mismatched JSON value types.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(OptionalBoolVisitor)
    }
}

/// Visitor backing [`OptionalBoolSeed`].
struct OptionalBoolVisitor;

impl<'de> Visitor<'de> for OptionalBoolVisitor {
    type Value = Option<bool>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an optional boolean")
    }

    /// Returns the boolean value.
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Some(v))
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores strings.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Consumes and ignores unexpected sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    /// Consumes and ignores unexpected objects.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Seed checking whether a JSON value is a non-null JSON object without retaining its contents.
struct NonNullObjectPresenceSeed;

impl<'de> DeserializeSeed<'de> for NonNullObjectPresenceSeed {
    type Value = bool;

    /// Returns `true` iff the next JSON value is an object, discarding all inner contents.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(NonNullObjectPresenceVisitor)
    }
}

/// Visitor backing [`NonNullObjectPresenceSeed`].
struct NonNullObjectPresenceVisitor;

impl<'de> Visitor<'de> for NonNullObjectPresenceVisitor {
    type Value = bool;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }

    /// Consumes an object and returns `true`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(true)
    }

    /// Returns `false` on null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Returns `false` on boolean.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Returns `false` on signed integer.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Returns `false` on unsigned integer.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Returns `false` on float.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Returns `false` on string.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Consumes a sequence and returns `false`.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(false)
    }
}

/// Seed extracting bounded string arrays (`architectures`) from `config.json`.
struct BoundedStringVecSeed {
    max_items: usize,
    max_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for BoundedStringVecSeed {
    type Value = Vec<String>;

    /// Deserializes a bounded list of clean strings, ignoring extra elements or non-array types.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(BoundedStringVecVisitor {
            max_items: self.max_items,
            max_bytes: self.max_bytes,
        })
    }
}

/// Visitor backing [`BoundedStringVecSeed`].
struct BoundedStringVecVisitor {
    max_items: usize,
    max_bytes: usize,
}

impl<'de> Visitor<'de> for BoundedStringVecVisitor {
    type Value = Vec<String>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a sequence of strings")
    }

    /// Streams elements while capping retained items at `self.max_items`.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut items = Vec::new();
        while let Some(opt) = seq.next_element_seed(OptionalBoundedStringSeed(self.max_bytes))? {
            if items.len() < self.max_items
                && let Some(val) = opt
            {
                items.push(val);
            }
        }
        Ok(items)
    }

    /// Allows a single string fallback when a non-standard config emits a scalar.
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(sanitize_bounded_text(v, self.max_bytes)
            .into_iter()
            .collect())
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    /// Consumes and ignores objects.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Vec::new())
    }
}

/// Seed streaming nested `text_config` inside `config.json`.
struct TextSubConfigSeed;

/// Extracted fields from nested `config.json` `text_config` object.
#[derive(Debug, Default)]
struct TextSubConfig {
    present: bool,
    model_type: Option<String>,
    vocab_size: Option<u64>,
    context_length: Option<u64>,
}

impl<'de> DeserializeSeed<'de> for TextSubConfigSeed {
    type Value = TextSubConfig;

    /// Deserializes selected scalar fields from `text_config`, skipping unknown keys.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(TextSubConfigVisitor)
    }
}

/// Visitor backing [`TextSubConfigSeed`].
struct TextSubConfigVisitor;

impl<'de> Visitor<'de> for TextSubConfigVisitor {
    type Value = TextSubConfig;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a nested text_config JSON object")
    }

    /// Extracts `model_type`, `vocab_size`, and context-length keys from `text_config`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = TextSubConfig {
            present: true,
            ..TextSubConfig::default()
        };
        let mut max_pos = None;
        let mut seq_len = None;
        let mut n_pos = None;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            match key.as_ref() {
                "model_type" => {
                    out.model_type =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
                }
                "vocab_size" => {
                    out.vocab_size = map.next_value_seed(OptionalU64Seed)?;
                }
                "max_position_embeddings" => {
                    max_pos = map.next_value_seed(OptionalU64Seed)?;
                }
                "seq_length" => {
                    seq_len = map.next_value_seed(OptionalU64Seed)?;
                }
                "n_positions" => {
                    n_pos = map.next_value_seed(OptionalU64Seed)?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        out.context_length = max_pos.or(seq_len).or(n_pos).filter(|&v| v > 0);
        Ok(out)
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(TextSubConfig::default())
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(TextSubConfig::default())
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(TextSubConfig::default())
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(TextSubConfig::default())
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(TextSubConfig::default())
    }

    /// Ignores strings.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(TextSubConfig::default())
    }

    /// Consumes and ignores sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(TextSubConfig::default())
    }
}

/// Seed streaming `quantization_config` from `config.json`.
struct QuantConfigSeed;

impl<'de> DeserializeSeed<'de> for QuantConfigSeed {
    type Value = Option<QuantizationHint>;

    /// Deserializes bounded `quantization_config` fields, skipping unknown keys.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(QuantConfigVisitor)
    }
}

/// Visitor backing [`QuantConfigSeed`].
struct QuantConfigVisitor;

impl<'de> Visitor<'de> for QuantConfigVisitor {
    type Value = Option<QuantizationHint>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a quantization_config JSON object")
    }

    /// Extracts `quant_method`, `bits`, `fmt`, `group_size`, and `load_in_{4,8}bit`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut hint = QuantizationHint::default();
        let mut load_in_4bit = false;
        let mut load_in_8bit = false;
        let mut saw_any_key = false;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            saw_any_key = true;
            match key.as_ref() {
                "quant_method" | "quant_algo" => {
                    let val =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
                    if hint.quant_method.is_none() {
                        hint.quant_method = val;
                    }
                }
                "bits" | "w_bit" => {
                    let val = map.next_value_seed(OptionalU64Seed)?;
                    if hint.bits.is_none() {
                        hint.bits = val;
                    }
                }
                "fmt" | "format" => {
                    let val =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
                    if hint.fmt.is_none() {
                        hint.fmt = val;
                    }
                }
                "group_size" | "q_group_size" => {
                    let val = map.next_value_seed(OptionalU64Seed)?;
                    if hint.group_size.is_none() {
                        hint.group_size = val;
                    }
                }
                "load_in_4bit" => {
                    load_in_4bit = map.next_value_seed(OptionalBoolSeed)?.unwrap_or(false);
                }
                "load_in_8bit" => {
                    load_in_8bit = map.next_value_seed(OptionalBoolSeed)?.unwrap_or(false);
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        if load_in_4bit {
            hint.bits = Some(hint.bits.map_or(4, |b| b.min(4)));
        } else if hint.bits.is_none() && load_in_8bit {
            hint.bits = Some(8);
        }
        if saw_any_key && (hint.quant_method.is_some() || hint.bits.is_some() || hint.fmt.is_some())
        {
            Ok(Some(hint))
        } else {
            Ok(None)
        }
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores strings.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Consumes and ignores sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Zero-DOM streaming seed for `config.json`.
struct ConfigJsonSeed;

impl<'de> DeserializeSeed<'de> for ConfigJsonSeed {
    type Value = ParsedConfigJson;

    /// Deserializes allowlisted `config.json` keys without building a DOM tree.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(ConfigJsonVisitor)
    }
}

/// Visitor backing [`ConfigJsonSeed`].
struct ConfigJsonVisitor;

impl<'de> Visitor<'de> for ConfigJsonVisitor {
    type Value = ParsedConfigJson;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a config.json JSON object")
    }

    /// Streams top-level `config.json` keys and extracts bounded metadata fields.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = ParsedConfigJson::default();
        let mut max_pos = None;
        let mut seq_len = None;
        let mut n_pos = None;
        let mut max_seq = None;
        let mut text_sub = TextSubConfig::default();

        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            match key.as_ref() {
                "model_type" => {
                    out.model_type =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
                }
                "architectures" => {
                    out.architectures = map.next_value_seed(BoundedStringVecSeed {
                        max_items: MAX_ARCHITECTURES,
                        max_bytes: MAX_SHORT_TEXT_BYTES,
                    })?;
                }
                "vocab_size" => {
                    out.vocab_size = map.next_value_seed(OptionalU64Seed)?.filter(|&v| v > 0);
                }
                "max_position_embeddings" => {
                    max_pos = map.next_value_seed(OptionalU64Seed)?.filter(|&v| v > 0);
                }
                "seq_length" => {
                    seq_len = map.next_value_seed(OptionalU64Seed)?.filter(|&v| v > 0);
                }
                "n_positions" => {
                    n_pos = map.next_value_seed(OptionalU64Seed)?.filter(|&v| v > 0);
                }
                "max_sequence_length" => {
                    max_seq = map.next_value_seed(OptionalU64Seed)?.filter(|&v| v > 0);
                }
                "text_config" => {
                    text_sub = map.next_value_seed(TextSubConfigSeed)?;
                    out.has_text_config = text_sub.present;
                }
                "vision_config" => {
                    out.has_vision_config = map.next_value_seed(NonNullObjectPresenceSeed)?;
                }
                "audio_config" => {
                    out.has_audio_config = map.next_value_seed(NonNullObjectPresenceSeed)?;
                }
                "video_config" => {
                    out.has_video_config = map.next_value_seed(NonNullObjectPresenceSeed)?;
                }
                "quantization_config" => {
                    out.quantization_config = map.next_value_seed(QuantConfigSeed)?;
                }
                "_name_or_path" => {
                    out.name_or_path =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_BASE_MODEL_BYTES))?;
                }
                "torch_dtype" | "dtype" => {
                    let val =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
                    if out.torch_dtype.is_none() {
                        out.torch_dtype = val;
                    }
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if out.model_type.is_none() {
            out.model_type = text_sub.model_type;
        }
        if out.vocab_size.is_none() {
            out.vocab_size = text_sub.vocab_size.filter(|&v| v > 0);
        }
        out.context_length = max_pos
            .or(seq_len)
            .or(n_pos)
            .or(max_seq)
            .or(text_sub.context_length);
        Ok(out)
    }
}

/// Zero-DOM streaming seed for `adapter_config.json`.
struct AdapterConfigSeed;

impl<'de> DeserializeSeed<'de> for AdapterConfigSeed {
    type Value = ParsedAdapterConfig;

    /// Deserializes `peft_type` and `base_model_name_or_path` from `adapter_config.json`.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(AdapterConfigVisitor)
    }
}

/// Visitor backing [`AdapterConfigSeed`].
struct AdapterConfigVisitor;

impl<'de> Visitor<'de> for AdapterConfigVisitor {
    type Value = ParsedAdapterConfig;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an adapter_config.json JSON object")
    }

    /// Streams `adapter_config.json` keys and discards unknown entries.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = ParsedAdapterConfig::default();
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            match key.as_ref() {
                "peft_type" => {
                    out.peft_type =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
                }
                "base_model_name_or_path" => {
                    out.base_model_name_or_path =
                        map.next_value_seed(OptionalBoundedStringSeed(MAX_BASE_MODEL_BYTES))?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(out)
    }
}

/// Zero-DOM streaming seed for Diffusers `model_index.json`.
struct ModelIndexSeed;

impl<'de> DeserializeSeed<'de> for ModelIndexSeed {
    type Value = ParsedModelIndex;

    /// Deserializes `_class_name` from `model_index.json`, skipping all other entries.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(ModelIndexVisitor)
    }
}

/// Visitor backing [`ModelIndexSeed`].
struct ModelIndexVisitor;

impl<'de> Visitor<'de> for ModelIndexVisitor {
    type Value = ParsedModelIndex;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a model_index.json JSON object")
    }

    /// Streams `model_index.json` keys and extracts `_class_name`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = ParsedModelIndex::default();
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key.as_ref() == "_class_name" {
                out.class_name =
                    map.next_value_seed(OptionalBoundedStringSeed(MAX_SHORT_TEXT_BYTES))?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(out)
    }
}

/// Seed scanning a `chat_template` string (or list of template entries) for tool-use markers
/// without retaining any template text.
struct ChatTemplateToolSignalSeed;

impl<'de> DeserializeSeed<'de> for ChatTemplateToolSignalSeed {
    type Value = bool;

    /// Scans `chat_template` for tool-calling indicators without retaining template prose.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(ChatTemplateToolSignalVisitor)
    }
}

/// Visitor backing [`ChatTemplateToolSignalSeed`].
struct ChatTemplateToolSignalVisitor;

impl<'de> Visitor<'de> for ChatTemplateToolSignalVisitor {
    type Value = bool;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a chat_template string or array")
    }

    /// Checks a template slice for tool-calling markers without cloning the string.
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(v.contains("tool_call")
            || v.contains("<tools>")
            || v.contains("tools")
            || v.contains("function_call"))
    }

    /// Scans array-of-templates entries without storing template strings.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut found = false;
        while let Some(hit) = seq.next_element_seed(ChatTemplateToolSignalSeed)? {
            found |= hit;
        }
        Ok(found)
    }

    /// Scans object-form template entries (`{"name": ..., "template": ...}`).
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut found = false;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key.as_ref() == "template" {
                found |= map.next_value_seed(ChatTemplateToolSignalSeed)?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(found)
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(false)
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(false)
    }
}

/// Zero-DOM streaming seed for `tokenizer_config.json`.
struct TokenizerConfigSeed;

impl<'de> DeserializeSeed<'de> for TokenizerConfigSeed {
    type Value = ParsedTokenizerConfig;

    /// Deserializes `vocab_size`, plausible `model_max_length`, and `chat_template` tool signal.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(TokenizerConfigVisitor)
    }
}

/// Visitor backing [`TokenizerConfigSeed`].
struct TokenizerConfigVisitor;

impl<'de> Visitor<'de> for TokenizerConfigVisitor {
    type Value = ParsedTokenizerConfig;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tokenizer_config.json JSON object")
    }

    /// Streams `tokenizer_config.json` keys while skipping token tables with `IgnoredAny`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = ParsedTokenizerConfig::default();
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            match key.as_ref() {
                "vocab_size" => {
                    out.vocab_size = map.next_value_seed(OptionalU64Seed)?.filter(|&v| v > 0);
                }
                "model_max_length" => {
                    out.model_max_length = map
                        .next_value_seed(OptionalU64Seed)?
                        .filter(|&v| v > 0 && v <= MAX_PLAUSIBLE_CONTEXT_LENGTH);
                }
                "chat_template" => {
                    out.has_tool_chat_template = map.next_value_seed(ChatTemplateToolSignalSeed)?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(out)
    }
}

/// Zero-DOM streaming accumulator for `*.safetensors.index.json` `weight_map` values.
#[derive(Default)]
struct IndexWeightMapState {
    seen: BTreeSet<String>,
    retained_bytes: usize,
    shard_cap_exceeded: bool,
    invalid_shard_entry: bool,
}

/// Seed interning unique validated shard filenames from `weight_map` values with zero tensor-key allocation.
struct InternShardValueSeed<'a> {
    state: &'a mut IndexWeightMapState,
}

impl<'de> DeserializeSeed<'de> for InternShardValueSeed<'_> {
    type Value = ();

    /// Deserializes one `weight_map` value and interns it only if unseen, safe, and within cap.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(InternShardValueVisitor { state: self.state })
    }
}

/// Visitor backing [`InternShardValueSeed`].
struct InternShardValueVisitor<'a> {
    state: &'a mut IndexWeightMapState,
}

impl<'de> Visitor<'de> for InternShardValueVisitor<'_> {
    type Value = ();

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a shard filename string inside weight_map")
    }

    /// Validates and interns a single shard basename directly from the deserializer's scratch slice.
    ///
    /// Enforces [`MAX_SHARD_BASENAME_BYTES`] (via [`is_safe_single_filename`]),
    /// [`COMPANION_MAX_SHARDS`] (512), and [`MAX_INDEX_RETAINED_BYTES`] (128 KiB) so retained
    /// cache memory stays strictly bounded ([W2-B8]).
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if !is_safe_single_filename(value) {
            self.state.invalid_shard_entry = true;
            return Ok(());
        }
        if !self.state.seen.contains(value) {
            let next_bytes = self.state.retained_bytes.saturating_add(value.len());
            if self.state.seen.len() >= COMPANION_MAX_SHARDS
                || next_bytes > MAX_INDEX_RETAINED_BYTES
            {
                self.state.shard_cap_exceeded = true;
            } else {
                self.state.retained_bytes = next_bytes;
                self.state.seen.insert(value.to_owned());
            }
        }
        Ok(())
    }

    /// Marks non-string `weight_map` values as invalid entries without panicking.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.state.invalid_shard_entry = true;
        Ok(())
    }

    /// Marks booleans as invalid shard entries.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        self.state.invalid_shard_entry = true;
        Ok(())
    }

    /// Marks integers as invalid shard entries.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        self.state.invalid_shard_entry = true;
        Ok(())
    }

    /// Marks unsigned integers as invalid shard entries.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        self.state.invalid_shard_entry = true;
        Ok(())
    }

    /// Marks floats as invalid shard entries.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        self.state.invalid_shard_entry = true;
        Ok(())
    }

    /// Consumes unexpected sequences and marks them invalid.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        self.state.invalid_shard_entry = true;
        Ok(())
    }

    /// Consumes unexpected maps and marks them invalid.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        self.state.invalid_shard_entry = true;
        Ok(())
    }
}

/// Seed streaming the `weight_map` object in `*.safetensors.index.json` without allocating tensor keys.
struct IndexWeightMapSeed;

impl<'de> DeserializeSeed<'de> for IndexWeightMapSeed {
    type Value = IndexWeightMapState;

    /// Streams `weight_map` entries using `IgnoredAny` for tensor keys and [`InternShardValueSeed`] for values.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(IndexWeightMapVisitor)
    }
}

/// Visitor backing [`IndexWeightMapSeed`].
struct IndexWeightMapVisitor;

impl<'de> Visitor<'de> for IndexWeightMapVisitor {
    type Value = IndexWeightMapState;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a weight_map JSON object")
    }

    /// Iterates every `(tensor_name, shard_filename)` entry with zero tensor-key allocations.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut state = IndexWeightMapState::default();
        while map.next_key::<IgnoredAny>()?.is_some() {
            map.next_value_seed(InternShardValueSeed { state: &mut state })?;
        }
        Ok(state)
    }
}

/// Seed extracting `metadata.total_size` from `*.safetensors.index.json`.
struct IndexMetadataSeed;

impl<'de> DeserializeSeed<'de> for IndexMetadataSeed {
    type Value = Option<u64>;

    /// Extracts optional `total_size` from the `metadata` sub-object.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(IndexMetadataVisitor)
    }
}

/// Visitor backing [`IndexMetadataSeed`].
struct IndexMetadataVisitor;

impl<'de> Visitor<'de> for IndexMetadataVisitor {
    type Value = Option<u64>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an optional index metadata JSON object")
    }

    /// Extracts `total_size` while skipping every other key in `metadata`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut total_size = None;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key.as_ref() == "total_size" {
                total_size = map.next_value_seed(OptionalU64Seed)?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(total_size)
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores strings.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Consumes and ignores sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Zero-DOM streaming result for `*.safetensors.index.json`.
#[derive(Default)]
struct RawIndexJson {
    total_size: Option<u64>,
    saw_weight_map: bool,
    weight_map: IndexWeightMapState,
}

/// Zero-DOM streaming seed for top-level `*.safetensors.index.json`.
struct SafetensorsIndexSeed;

impl<'de> DeserializeSeed<'de> for SafetensorsIndexSeed {
    type Value = RawIndexJson;

    /// Deserializes `metadata.total_size` and streams `weight_map` without DOM allocation.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(SafetensorsIndexVisitor)
    }
}

/// Visitor backing [`SafetensorsIndexSeed`].
struct SafetensorsIndexVisitor;

impl<'de> Visitor<'de> for SafetensorsIndexVisitor {
    type Value = RawIndexJson;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safetensors.index.json JSON object")
    }

    /// Streams `metadata` and `weight_map` while ignoring all other top-level keys.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = RawIndexJson::default();
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            match key.as_ref() {
                "metadata" => {
                    out.total_size = map.next_value_seed(IndexMetadataSeed)?;
                }
                "weight_map" => {
                    out.saw_weight_map = true;
                    out.weight_map = map.next_value_seed(IndexWeightMapSeed)?;
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(out)
    }
}

/// Zero-DOM streaming seed counting entries in `tokenizer.json` `model.vocab` (map or array).
struct TokenizerVocabCountSeed;

impl<'de> DeserializeSeed<'de> for TokenizerVocabCountSeed {
    type Value = Option<u64>;

    /// Counts entries inside `model.vocab` with zero token-string allocations.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(TokenizerVocabCountVisitor)
    }
}

/// Visitor backing [`TokenizerVocabCountSeed`].
struct TokenizerVocabCountVisitor;

impl<'de> Visitor<'de> for TokenizerVocabCountVisitor {
    type Value = Option<u64>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tokenizer model.vocab JSON map or array")
    }

    /// Counts BPE/WordPiece `vocab` object entries using `IgnoredAny`.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut count: u64 = 0;
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {
            count = count.saturating_add(1);
        }
        Ok((count > 0).then_some(count))
    }

    /// Counts Unigram `vocab` array entries using `IgnoredAny`.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut count: u64 = 0;
        while seq.next_element::<IgnoredAny>()?.is_some() {
            count = count.saturating_add(1);
        }
        Ok((count > 0).then_some(count))
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores strings.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// Seed streaming `model` sub-object inside `tokenizer.json` to count `model.vocab`.
struct TokenizerModelSectionSeed;

impl<'de> DeserializeSeed<'de> for TokenizerModelSectionSeed {
    type Value = Option<u64>;

    /// Extracts the entry count of `vocab` inside `tokenizer.json`'s `model` object.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(TokenizerModelSectionVisitor)
    }
}

/// Visitor backing [`TokenizerModelSectionSeed`].
struct TokenizerModelSectionVisitor;

impl<'de> Visitor<'de> for TokenizerModelSectionVisitor {
    type Value = Option<u64>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tokenizer.json model object")
    }

    /// Streams `model` keys and counts `vocab` entries without allocating token strings.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut vocab_size = None;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key.as_ref() == "vocab" {
                vocab_size = map.next_value_seed(TokenizerVocabCountSeed)?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(vocab_size)
    }

    /// Ignores null.
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores booleans.
    fn visit_bool<E: de::Error>(self, _v: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores integers.
    fn visit_i64<E: de::Error>(self, _v: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores unsigned integers.
    fn visit_u64<E: de::Error>(self, _v: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores floats.
    fn visit_f64<E: de::Error>(self, _v: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Ignores strings.
    fn visit_str<E: de::Error>(self, _v: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    /// Consumes and ignores sequences.
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }
}

/// Zero-DOM streaming seed for top-level `tokenizer.json`.
struct TokenizerJsonSeed;

impl<'de> DeserializeSeed<'de> for TokenizerJsonSeed {
    type Value = Option<u64>;

    /// Streams `tokenizer.json` to count `model.vocab` entries with zero token allocations.
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(TokenizerJsonVisitor)
    }
}

/// Visitor backing [`TokenizerJsonSeed`].
struct TokenizerJsonVisitor;

impl<'de> Visitor<'de> for TokenizerJsonVisitor {
    type Value = Option<u64>;

    /// Writes the expected type description.
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tokenizer.json JSON object")
    }

    /// Streams top-level keys, inspecting only `model` and skipping everything else.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut vocab_size = None;
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            if key.as_ref() == "model" {
                vocab_size = map.next_value_seed(TokenizerModelSectionSeed)?;
            } else {
                let _ = map.next_value::<IgnoredAny>()?;
            }
        }
        Ok(vocab_size)
    }
}

/// Outcome of fence-exact unbuffered scanning of a `README.md` prefix.
#[derive(Debug, PartialEq, Eq)]
enum FrontmatterScan {
    /// File does not begin with `---\n` or `---\r\n` (aborted after <= 5 bytes, 0 parser setup).
    Absent,
    /// Closing `---` or `...` fence was found within [`COMPANION_README_MAX_BYTES`] with zero body read-ahead.
    Fenced(Vec<u8>),
    /// Opening fence was present, but no closing fence appeared within [`COMPANION_README_MAX_BYTES`].
    CapExceeded,
    /// Opening fence was present, but EOF occurred before a closing fence or I/O failed.
    Malformed(String),
}

/// Returns `true` when `line` (without trailing `\r`/`\n`) is a column-0 closing YAML fence (`---` or `...`).
///
/// Accepts `line` bytes with trailing CR/LF already stripped. Allows optional trailing
/// ASCII spaces or tabs after `---` or `...`. Performs no I/O and cannot fail.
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

/// Reads exactly `buf.len()` bytes from `reader` or stops early at EOF without buffering ahead.
///
/// Accepts `&mut R` and destination `buf`. Retries on `ErrorKind::Interrupted`. Returns
/// total bytes read (`<= buf.len()`) or an [`io::Error`].
fn read_up_to_exact<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<usize> {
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

/// Reads `README.md` frontmatter directly from an unbuffered `reader` with zero body read-ahead.
///
/// Accepts any unbuffered `R: Read` (such as `std::fs::File`). Reads the first **4 bytes**
/// first; if they do not begin `---\n` or `---\r\n`, aborts immediately with zero further
/// reads and zero YAML parser setup. Otherwise reads single bytes directly from `reader`
/// up to the exact closing column-0 `\n---` or `\n...` fence (capped at
/// [`COMPANION_README_MAX_BYTES`]), guaranteeing zero Markdown body prose bytes are ever
/// read. Returns [`FrontmatterScan`].
fn scan_readme_frontmatter_unbuffered<R: Read>(reader: &mut R) -> FrontmatterScan {
    let mut first4 = [0u8; 4];
    let n = match read_up_to_exact(reader, &mut first4) {
        Ok(n) => n,
        Err(_) => {
            return FrontmatterScan::Malformed("failed to read README.md frontmatter".to_owned());
        }
    };
    if n < 4 {
        return FrontmatterScan::Absent;
    }

    let mut total_read: u64 = 4;
    if first4 == *b"---\n" {
        // Opening LF fence consumed.
    } else if first4 == *b"---\r" {
        let mut b5 = [0u8; 1];
        match read_up_to_exact(reader, &mut b5) {
            Ok(1) if b5[0] == b'\n' => {
                total_read = 5;
            }
            Ok(_) => return FrontmatterScan::Absent,
            Err(_) => {
                return FrontmatterScan::Malformed(
                    "failed to read README.md frontmatter".to_owned(),
                );
            }
        }
    } else {
        return FrontmatterScan::Absent;
    }

    let mut yaml_buf = Vec::with_capacity(512);
    let mut line_buf = Vec::with_capacity(128);
    let mut byte = [0u8; 1];

    loop {
        if total_read >= COMPANION_README_MAX_BYTES {
            return FrontmatterScan::CapExceeded;
        }
        match reader.read(&mut byte) {
            Ok(0) => {
                if !line_buf.is_empty() && is_closing_frontmatter_fence(&line_buf) {
                    return FrontmatterScan::Fenced(yaml_buf);
                }
                return FrontmatterScan::Malformed(
                    "unterminated README.md YAML frontmatter".to_owned(),
                );
            }
            Ok(_) => {
                let ch = byte[0];
                total_read += 1;
                if ch == b'\n' {
                    if is_closing_frontmatter_fence(&line_buf) {
                        // Stop immediately at the closing fence newline: zero body bytes read!
                        return FrontmatterScan::Fenced(yaml_buf);
                    }
                    yaml_buf.extend_from_slice(&line_buf);
                    yaml_buf.push(b'\n');
                    line_buf.clear();
                } else {
                    line_buf.push(ch);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return FrontmatterScan::Malformed(
                    "failed to read README.md frontmatter".to_owned(),
                );
            }
        }
    }
}

/// Allowlisted top-level YAML keys extracted from `README.md` frontmatter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadmeYamlKey {
    License,
    BaseModel,
    PipelineTag,
    Tags,
    LibraryName,
    Skip,
}

/// Returns `true` when a plain YAML scalar represents YAML null.
///
/// Accepts scalar `value` and [`ScalarStyle`]. Returns `true` for unquoted `""`, `null`,
/// `Null`, `NULL`, or `~`. Performs no I/O and cannot fail.
fn is_yaml_null(value: &str, style: ScalarStyle) -> bool {
    style == ScalarStyle::Plain && matches!(value, "" | "null" | "Null" | "NULL" | "~")
}

/// Parses a fenced `README.md` YAML frontmatter slice with `saphyr-parser`, rejecting anchors and aliases.
///
/// Accepts `yaml_bytes` extracted strictly between opening and closing fences. Validates UTF-8,
/// rejects any YAML `&anchor` or `*alias` token, and extracts ONLY allowlisted scalar/string-list
/// keys (`license`, `base_model`, `pipeline_tag`, `tags`, `library_name`). Returns
/// `Ok(ParsedReadmeFrontmatter)` or an error description on invalid UTF-8, malformed YAML,
/// or disallowed anchors/aliases.
fn parse_readme_frontmatter_yaml(yaml_bytes: &[u8]) -> Result<ParsedReadmeFrontmatter, String> {
    let yaml_str = std::str::from_utf8(yaml_bytes)
        .map_err(|_| "README.md YAML frontmatter is not valid UTF-8".to_owned())?;
    let mut out = ParsedReadmeFrontmatter::default();
    if yaml_str.trim().is_empty() {
        return Ok(out);
    }

    let mut parser = Parser::new_from_str(yaml_str);
    let mut container_depth: usize = 0;
    let mut in_root_mapping = false;
    let mut expecting_root_key = false;
    let mut active_key: Option<ReadmeYamlKey> = None;
    let mut active_seq_key: Option<ReadmeYamlKey> = None;

    while let Some(item) = parser.next_event() {
        let (event, _span) = item.map_err(|scan_err| {
            let marker = scan_err.marker();
            format!(
                "failed to parse README.md YAML frontmatter at line {}, column {}",
                marker.line(),
                marker.col()
            )
        })?;

        // Reject all YAML anchors and aliases inside frontmatter.
        match &event {
            Event::Alias(_) => {
                return Err("YAML alias rejected in README.md frontmatter".to_owned());
            }
            Event::Scalar(_, _, anchor_id, _)
            | Event::MappingStart(anchor_id, _)
            | Event::SequenceStart(anchor_id, _)
                if *anchor_id != 0 =>
            {
                return Err("YAML anchor rejected in README.md frontmatter".to_owned());
            }
            _ => {}
        }

        match event {
            Event::Nothing
            | Event::StreamStart
            | Event::StreamEnd
            | Event::DocumentStart(_)
            | Event::DocumentEnd => {}
            Event::MappingStart(_, _) => {
                container_depth += 1;
                if container_depth == 1 {
                    in_root_mapping = true;
                    expecting_root_key = true;
                } else if container_depth == 2 && in_root_mapping && !expecting_root_key {
                    // Nested mapping value for a root key: ignore its contents.
                    active_key = None;
                }
            }
            Event::MappingEnd => {
                if container_depth == 2 && in_root_mapping {
                    expecting_root_key = true;
                    active_key = None;
                } else if container_depth == 1 {
                    in_root_mapping = false;
                    expecting_root_key = false;
                    active_key = None;
                }
                container_depth = container_depth.saturating_sub(1);
            }
            Event::SequenceStart(_, _) => {
                container_depth += 1;
                if container_depth == 2 && in_root_mapping && !expecting_root_key {
                    active_seq_key = active_key.take();
                }
            }
            Event::SequenceEnd => {
                if container_depth == 2 && in_root_mapping {
                    active_seq_key = None;
                    expecting_root_key = true;
                }
                container_depth = container_depth.saturating_sub(1);
            }
            Event::Scalar(value, style, _, _) => {
                if container_depth == 1 && in_root_mapping {
                    if expecting_root_key {
                        active_key = Some(match value.as_ref() {
                            "license" => ReadmeYamlKey::License,
                            "base_model" => ReadmeYamlKey::BaseModel,
                            "pipeline_tag" => ReadmeYamlKey::PipelineTag,
                            "tags" => ReadmeYamlKey::Tags,
                            "library_name" => ReadmeYamlKey::LibraryName,
                            _ => ReadmeYamlKey::Skip,
                        });
                        expecting_root_key = false;
                    } else {
                        if !is_yaml_null(value.as_ref(), style)
                            && let Some(key) = active_key.take()
                        {
                            apply_readme_scalar(&mut out, key, value.as_ref());
                        }
                        active_key = None;
                        expecting_root_key = true;
                    }
                } else if container_depth == 2
                    && in_root_mapping
                    && !is_yaml_null(value.as_ref(), style)
                    && let Some(seq_key) = active_seq_key
                {
                    apply_readme_seq_scalar(&mut out, seq_key, value.as_ref());
                }
            }
            Event::Alias(_) => unreachable!("aliases rejected above"),
        }
    }

    Ok(out)
}

/// Applies one scalar value for an allowlisted top-level `README.md` frontmatter key.
///
/// Accepts mutable `out`, `key`, and raw scalar `value`. Sanitizes and bounds strings
/// without retaining unallowlisted keys. Performs no I/O and cannot fail.
fn apply_readme_scalar(out: &mut ParsedReadmeFrontmatter, key: ReadmeYamlKey, value: &str) {
    match key {
        ReadmeYamlKey::License => {
            if out.license.is_none() {
                out.license = sanitize_bounded_text(value, MAX_LICENSE_BYTES);
            }
        }
        ReadmeYamlKey::BaseModel => {
            if out.base_model.is_none() {
                out.base_model = normalize_base_model(value);
            }
        }
        ReadmeYamlKey::PipelineTag => {
            if out.pipeline_tag.is_none() {
                out.pipeline_tag = sanitize_bounded_text(value, MAX_SHORT_TEXT_BYTES)
                    .map(|s| s.to_ascii_lowercase());
            }
        }
        ReadmeYamlKey::Tags => {
            if out.tags.len() < MAX_README_TAGS
                && let Some(tag) = sanitize_bounded_text(value, MAX_SHORT_TEXT_BYTES)
            {
                out.tags.push(tag.to_ascii_lowercase());
            }
        }
        ReadmeYamlKey::LibraryName => {
            if out.library_name.is_none() {
                out.library_name = sanitize_bounded_text(value, MAX_SHORT_TEXT_BYTES)
                    .map(|s| s.to_ascii_lowercase());
            }
        }
        ReadmeYamlKey::Skip => {}
    }
}

/// Applies one sequence element scalar for an allowlisted `README.md` frontmatter key.
///
/// Accepts mutable `out`, `key`, and raw element `value`. Captures the first valid element
/// for `base_model` and `license`, and up to [`MAX_README_TAGS`] entries for `tags`.
/// Performs no I/O and cannot fail.
fn apply_readme_seq_scalar(out: &mut ParsedReadmeFrontmatter, key: ReadmeYamlKey, value: &str) {
    match key {
        ReadmeYamlKey::BaseModel => {
            if out.base_model.is_none() {
                out.base_model = normalize_base_model(value);
            }
        }
        ReadmeYamlKey::License => {
            if out.license.is_none() {
                out.license = sanitize_bounded_text(value, MAX_LICENSE_BYTES);
            }
        }
        ReadmeYamlKey::Tags => {
            if out.tags.len() < MAX_README_TAGS
                && let Some(tag) = sanitize_bounded_text(value, MAX_SHORT_TEXT_BYTES)
            {
                out.tags.push(tag.to_ascii_lowercase());
            }
        }
        ReadmeYamlKey::PipelineTag | ReadmeYamlKey::LibraryName | ReadmeYamlKey::Skip => {}
    }
}

/// Loads all non-lazy directory-level companion files once for a verified `parent_dir`.
///
/// Accepts `parent_dir`, `cache` (for recording opens and budgeting transient JSON/YAML read
/// buffers), and optional `protect_dir`. Probes ONLY ADR-004 allowlisted basenames (`config.json`,
/// `adapter_config.json`, `model_index.json`, `tokenizer_config.json`, `README.md`, `LICENSE`
/// stat-only) without ever calling `readdir`. Never opens `tokenizer.json` (which remains strictly
/// lazy). Returns `Some(DirCompanionFacts)` on completion or `None` if transient parser buffer
/// reservation hit the aggregate byte budget. Cannot fail.
fn load_dir_companion_facts(
    parent_dir: &Path,
    cache: &DirCompanionCache,
    protect_dir: Option<&Path>,
) -> Option<DirCompanionFacts> {
    let mut facts = DirCompanionFacts {
        hf_cache_repo: parse_hf_cache_path_hint(parent_dir),
        ..DirCompanionFacts::default()
    };

    // 1. config.json
    match open_safe_companion(parent_dir, "config.json") {
        SafeCompanionOpen::Opened(file, len) => {
            cache.record_file_opened();
            facts.consulted_base_files.push("config.json".to_owned());
            match parse_bounded_json_seed(file, len, ConfigJsonSeed, cache, protect_dir) {
                BoundedJsonOutcome::Parsed(parsed) => facts.config = Some(parsed),
                BoundedJsonOutcome::BudgetExceeded => return None,
                BoundedJsonOutcome::CapExceeded => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "config.json exceeded 4 MiB companion JSON limit and was skipped",
                    ));
                }
                BoundedJsonOutcome::ParseFailed { line, column } => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_parse_failed",
                        format!("failed to parse config.json at line {line}, column {column}"),
                    ));
                }
            }
        }
        SafeCompanionOpen::DanglingSymlink => {
            facts.partial = true;
            facts.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                "config.json symbolic link target is missing",
            ));
        }
        SafeCompanionOpen::AbsentOrRejected => {}
    }

    // 2. adapter_config.json
    match open_safe_companion(parent_dir, "adapter_config.json") {
        SafeCompanionOpen::Opened(file, len) => {
            cache.record_file_opened();
            facts
                .consulted_base_files
                .push("adapter_config.json".to_owned());
            match parse_bounded_json_seed(file, len, AdapterConfigSeed, cache, protect_dir) {
                BoundedJsonOutcome::Parsed(parsed) => facts.adapter_config = Some(parsed),
                BoundedJsonOutcome::BudgetExceeded => return None,
                BoundedJsonOutcome::CapExceeded => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "adapter_config.json exceeded 4 MiB companion JSON limit and was skipped",
                    ));
                }
                BoundedJsonOutcome::ParseFailed { line, column } => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_parse_failed",
                        format!(
                            "failed to parse adapter_config.json at line {line}, column {column}"
                        ),
                    ));
                }
            }
        }
        SafeCompanionOpen::DanglingSymlink => {
            facts.partial = true;
            facts.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                "adapter_config.json symbolic link target is missing",
            ));
        }
        SafeCompanionOpen::AbsentOrRejected => {}
    }

    // 3. model_index.json (Diffusers pipelines)
    match open_safe_companion(parent_dir, "model_index.json") {
        SafeCompanionOpen::Opened(file, len) => {
            cache.record_file_opened();
            facts
                .consulted_base_files
                .push("model_index.json".to_owned());
            match parse_bounded_json_seed(file, len, ModelIndexSeed, cache, protect_dir) {
                BoundedJsonOutcome::Parsed(parsed) => facts.model_index = Some(parsed),
                BoundedJsonOutcome::BudgetExceeded => return None,
                BoundedJsonOutcome::CapExceeded => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "model_index.json exceeded 4 MiB companion JSON limit and was skipped",
                    ));
                }
                BoundedJsonOutcome::ParseFailed { line, column } => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_parse_failed",
                        format!("failed to parse model_index.json at line {line}, column {column}"),
                    ));
                }
            }
        }
        SafeCompanionOpen::DanglingSymlink => {
            facts.partial = true;
            facts.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                "model_index.json symbolic link target is missing",
            ));
        }
        SafeCompanionOpen::AbsentOrRejected => {}
    }

    // 4. tokenizer_config.json
    match open_safe_companion(parent_dir, "tokenizer_config.json") {
        SafeCompanionOpen::Opened(file, len) => {
            cache.record_file_opened();
            facts
                .consulted_base_files
                .push("tokenizer_config.json".to_owned());
            match parse_bounded_json_seed(file, len, TokenizerConfigSeed, cache, protect_dir) {
                BoundedJsonOutcome::Parsed(parsed) => facts.tokenizer_config = Some(parsed),
                BoundedJsonOutcome::BudgetExceeded => return None,
                BoundedJsonOutcome::CapExceeded => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "tokenizer_config.json exceeded 4 MiB companion JSON limit and was skipped",
                    ));
                }
                BoundedJsonOutcome::ParseFailed { line, column } => {
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_parse_failed",
                        format!(
                            "failed to parse tokenizer_config.json at line {line}, column {column}"
                        ),
                    ));
                }
            }
        }
        SafeCompanionOpen::DanglingSymlink => {
            facts.partial = true;
            facts.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                "tokenizer_config.json symbolic link target is missing",
            ));
        }
        SafeCompanionOpen::AbsentOrRejected => {}
    }

    // 5. README.md YAML frontmatter (strictly unbuffered, zero body read-ahead, budgeted)
    match open_safe_companion(parent_dir, "README.md") {
        SafeCompanionOpen::Opened(mut file, len) => {
            cache.record_file_opened();
            let readme_reserve = usize::try_from(len.min(COMPANION_README_MAX_BYTES))
                .unwrap_or(COMPANION_README_MAX_BYTES as usize)
                .saturating_add(640);
            let _readme_permit = cache.try_reserve_budget(readme_reserve, protect_dir)?;
            match scan_readme_frontmatter_unbuffered(&mut file) {
                FrontmatterScan::Absent => {
                    // Aborted at <= 5 bytes with 0 parser setup and 0 body reads.
                }
                FrontmatterScan::Fenced(yaml_bytes) => {
                    facts.consulted_base_files.push("README.md".to_owned());
                    match parse_readme_frontmatter_yaml(&yaml_bytes) {
                        Ok(parsed) => facts.readme = Some(parsed),
                        Err(msg) => {
                            facts.partial = true;
                            facts.diagnostics.push(metadata_diagnostic(
                                DiagnosticSeverity::Warning,
                                "companion_parse_failed",
                                msg,
                            ));
                        }
                    }
                }
                FrontmatterScan::CapExceeded => {
                    facts.consulted_base_files.push("README.md".to_owned());
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "README.md YAML frontmatter was not closed within 64 KiB and was skipped",
                    ));
                }
                FrontmatterScan::Malformed(msg) => {
                    facts.consulted_base_files.push("README.md".to_owned());
                    facts.partial = true;
                    facts.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_parse_failed",
                        msg,
                    ));
                }
            }
        }
        SafeCompanionOpen::DanglingSymlink => {
            facts.partial = true;
            facts.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                "README.md symbolic link target is missing",
            ));
        }
        SafeCompanionOpen::AbsentOrRejected => {}
    }

    // 6. LICENSE (stat-only presence check)
    if stat_safe_companion(parent_dir, "LICENSE").is_some() {
        facts.has_license_file = true;
    }

    Some(facts)
}

/// Lazily opens and streams `tokenizer.json` to count `model.vocab` entries with zero token allocations.
///
/// Accepts `parent_dir`, `cache`, and optional `protect_dir`. Invoked ONLY when `vocab_size`
/// remains unknown after binary header, `config.json`, and `tokenizer_config.json`. Enforces the
/// 4 MiB JSON cap and budgets the transient read buffer against `cache`. Returns
/// `Some(TokenizerFallbackFacts)` or `None` if transient read-buffer reservation hit budget saturation.
fn load_tokenizer_json_fallback(
    parent_dir: &Path,
    cache: &DirCompanionCache,
    protect_dir: Option<&Path>,
) -> Option<TokenizerFallbackFacts> {
    let mut out = TokenizerFallbackFacts::default();
    let (file, len) = match open_safe_companion(parent_dir, "tokenizer.json") {
        SafeCompanionOpen::Opened(file, len) => (file, len),
        SafeCompanionOpen::DanglingSymlink => {
            out.partial = true;
            out.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                "tokenizer.json symbolic link target is missing",
            ));
            return Some(out);
        }
        SafeCompanionOpen::AbsentOrRejected => return Some(out),
    };
    cache.record_file_opened();
    out.consulted = true;
    match parse_bounded_json_seed(file, len, TokenizerJsonSeed, cache, protect_dir) {
        BoundedJsonOutcome::Parsed(vocab_size) => {
            out.vocab_size = vocab_size;
        }
        BoundedJsonOutcome::BudgetExceeded => return None,
        BoundedJsonOutcome::CapExceeded => {
            out.partial = true;
            out.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                "tokenizer.json exceeded 4 MiB companion JSON limit and was skipped",
            ));
        }
        BoundedJsonOutcome::ParseFailed { line, column } => {
            out.partial = true;
            out.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                format!("failed to parse tokenizer.json at line {line}, column {column}"),
            ));
        }
    }
    Some(out)
}

/// Opens and zero-DOM streams one `*.safetensors.index.json` manifest inside `parent_dir`.
///
/// Accepts `parent_dir`, validated `index_name`, `cache`, and optional `protect_dir`. Interns
/// only unique validated shard basenames (`<= 512`), skipping tensor keys with `IgnoredAny`, and
/// budgets the transient JSON read buffer against `cache` BEFORE allocating. Marks
/// `unresolved = true` whenever a candidate index exists on disk but fails to open/read, exceeds
/// the 4 MiB JSON cap, fails JSON parsing, lacks a non-empty `weight_map`, or encounters
/// unsafe/capped `weight_map` entries so callers never fall back to publishing a single shard's
/// byte length as the full package size. Returns `Some(ParsedIndexSlot)` or `None` if transient
/// read-buffer reservation hit budget saturation. Cannot fail.
fn load_safetensors_index(
    parent_dir: &Path,
    index_name: &str,
    cache: &DirCompanionCache,
    protect_dir: Option<&Path>,
) -> Option<ParsedIndexSlot> {
    let mut out = ParsedIndexSlot::default();
    if !is_safe_single_filename(index_name) {
        return Some(out);
    }
    let file = match crate::hashing::open_companion_pinned(parent_dir, index_name) {
        Ok(Some(file)) => file,
        Ok(None) => return Some(out),
        Err(err) if err.kind() == io::ErrorKind::Unsupported => return Some(out),
        Err(_) => {
            out.present = true;
            out.unresolved = true;
            out.partial = true;
            out.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                format!("failed to read {index_name}"),
            ));
            return Some(out);
        }
    };
    cache.record_file_opened();
    out.present = true;
    let Ok(len) = file.metadata().map(|m| m.len()) else {
        out.unresolved = true;
        out.partial = true;
        out.diagnostics.push(metadata_diagnostic(
            DiagnosticSeverity::Warning,
            "companion_parse_failed",
            format!("failed to inspect metadata for {index_name}"),
        ));
        return Some(out);
    };
    match parse_bounded_json_seed(file, len, SafetensorsIndexSeed, cache, protect_dir) {
        BoundedJsonOutcome::Parsed(raw) => {
            out.total_size = raw.total_size;
            out.unique_shards = raw.weight_map.seen.into_iter().collect();
            out.shard_cap_exceeded = raw.weight_map.shard_cap_exceeded;
            out.invalid_shard_entry = raw.weight_map.invalid_shard_entry;
            if out.shard_cap_exceeded {
                out.unresolved = true;
                out.partial = true;
                out.diagnostics.push(metadata_diagnostic(
                    DiagnosticSeverity::Warning,
                    "companion_cap_exceeded",
                    format!(
                        "{index_name} exceeded shard count ({COMPANION_MAX_SHARDS}) or retained basename byte cap ({MAX_INDEX_RETAINED_BYTES} B)"
                    ),
                ));
            }
            if out.invalid_shard_entry {
                out.unresolved = true;
                out.partial = true;
                out.diagnostics.push(metadata_diagnostic(
                    DiagnosticSeverity::Warning,
                    "companion_parse_failed",
                    format!("{index_name} contained an unsafe or non-basename weight_map entry"),
                ));
            }
            if !raw.saw_weight_map
                || (out.unique_shards.is_empty()
                    && !out.invalid_shard_entry
                    && !out.shard_cap_exceeded)
            {
                out.unresolved = true;
                out.partial = true;
                out.diagnostics.push(metadata_diagnostic(
                    DiagnosticSeverity::Warning,
                    "companion_parse_failed",
                    format!("{index_name} is missing a non-empty weight_map"),
                ));
            }
        }
        BoundedJsonOutcome::BudgetExceeded => return None,
        BoundedJsonOutcome::CapExceeded => {
            out.unresolved = true;
            out.partial = true;
            out.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                format!("{index_name} exceeded 4 MiB companion JSON limit and was skipped"),
            ));
        }
        BoundedJsonOutcome::ParseFailed { line, column } => {
            out.unresolved = true;
            out.partial = true;
            out.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_parse_failed",
                format!("failed to parse {index_name} at line {line}, column {column}"),
            ));
        }
    }
    Some(out)
}

/// Verifies every unique expected shard filename in `parent_dir` via bounded `stat()` calls (`<= 512`)
/// and precomputes the `(dev, ino)`-deduplicated package byte total once.
///
/// Accepts `parent_dir`, `expected_shards`, and `cache`. Deduplicates shard basenames, retains
/// each verified [`CompanionFileStat`] (`len`, `dev`, `ino`) in a hash map for `O(1)` hit-time
/// primary-replacement verification, and sums unique `(dev, ino)` byte lengths once with
/// `checked_add` so subsequent shard inspections resolve `package_bytes` in `O(1)` time. Never
/// reads weight bytes. Returns [`ShardVerification`]. Cannot fail.
fn verify_shard_files_on_disk(
    parent_dir: &Path,
    expected_shards: &[String],
    cache: &DirCompanionCache,
) -> ShardVerification {
    let unique_shards: BTreeSet<&str> = expected_shards.iter().map(String::as_str).collect();
    if unique_shards.is_empty() || unique_shards.len() > COMPANION_MAX_SHARDS {
        return ShardVerification::default();
    }
    cache.record_shard_aggregation();
    let mut verified_entries = HashMap::with_capacity(unique_shards.len());
    let mut unique_inodes: HashMap<(u64, u64), u64> = HashMap::with_capacity(unique_shards.len());
    let mut inode_len_conflict = false;
    let mut precomputed_total: Option<u64> = Some(0);
    for shard_name in &unique_shards {
        cache.record_shard_stat();
        if let Some(stat) = stat_safe_companion(parent_dir, shard_name) {
            verified_entries.insert((*shard_name).to_owned(), stat);
            match unique_inodes.entry((stat.dev, stat.ino)) {
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(stat.len);
                    precomputed_total = precomputed_total.and_then(|acc| acc.checked_add(stat.len));
                }
                std::collections::hash_map::Entry::Occupied(existing) => {
                    if *existing.get() != stat.len {
                        inode_len_conflict = true;
                    }
                }
            }
        }
    }
    let verified_count = verified_entries.len();
    ShardVerification {
        complete: verified_count == unique_shards.len(),
        verified_count,
        verified_entries,
        unique_inodes,
        inode_len_conflict,
        precomputed_total_bytes: precomputed_total,
        precomputed_overflow: precomputed_total.is_none(),
    }
}

/// Parses a canonical `<prefix>-<5digit>-of-<5digit>.<ext>` shard filename.
///
/// Accepts `filename` (basename only). Requires exact 5-digit ASCII decimal index and count
/// with `1 <= index <= count` and `count >= 2`, checking ASCII byte predicates before slicing
/// to stay UTF-8 panic-free on multibyte filenames. Returns `Some(FilenameShardPattern)` on
/// match or `None` otherwise. Performs no I/O and cannot fail.
fn parse_canonical_shard_filename(filename: &str) -> Option<FilenameShardPattern> {
    if !is_safe_single_filename(filename) {
        return None;
    }
    let dot_idx = filename.rfind('.')?;
    let stem = filename.get(..dot_idx)?;
    let ext = filename.get(dot_idx + 1..)?;
    if ext.is_empty() || stem.len() < 16 {
        return None;
    }
    // Suffix format: `-DDDDD-of-DDDDD` (15 ASCII bytes).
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
        || !bytes[1..6].iter().all(|b| b.is_ascii_digit())
        || !bytes[10..15].iter().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let idx_str = suffix.get(1..6)?;
    let cnt_str = suffix.get(10..15)?;
    let index: u32 = idx_str.parse().ok()?;
    let count: u32 = cnt_str.parse().ok()?;
    if index == 0 || count < 2 || index > count {
        return None;
    }
    Some(FilenameShardPattern {
        prefix: prefix.to_owned(),
        index,
        count,
        ext: ext.to_owned(),
    })
}

/// Computes the ordered allowlisted `*.safetensors.index.json` candidate filenames for `target_name`.
///
/// Accepts `target_name` (the inspected `.safetensors` basename) and optional parsed
/// [`FilenameShardPattern`]. Returns at most two validated index filenames without calling
/// `readdir`. Performs no I/O and cannot fail.
fn candidate_safetensors_index_names(
    target_name: &str,
    shard_pat: Option<&FilenameShardPattern>,
) -> Vec<String> {
    let mut names = Vec::with_capacity(2);
    if let Some(pat) = shard_pat {
        let primary = format!("{}.safetensors.index.json", pat.prefix);
        if is_safe_single_filename(&primary) {
            names.push(primary);
        }
    } else if let Some(stem) = target_name
        .strip_suffix(".safetensors")
        .or_else(|| target_name.strip_suffix(".SAFETENSORS"))
        && !stem.is_empty()
    {
        let primary = format!("{stem}.safetensors.index.json");
        if is_safe_single_filename(&primary) {
            names.push(primary);
        }
    }
    let default_name = "model.safetensors.index.json".to_owned();
    if !names.contains(&default_name) {
        names.push(default_name);
    }
    names
}

/// Sets `slot` and records `sources[field_name]` only when `source` outranks existing provenance.
///
/// Accepts mutable `slot`, `sources`, `field_name`, `value`, and `source`. Treats any
/// pre-existing `Some(_)` value without an explicit `sources` entry as [`ModelFactSource::BinaryHeader`]
/// so companions never overwrite binary header facts. Performs no I/O and cannot fail.
fn set_field_if_stronger<T>(
    slot: &mut Option<T>,
    sources: &mut BTreeMap<String, ModelFactSource>,
    field_name: &str,
    value: T,
    source: ModelFactSource,
) {
    let existing_prec = if slot.is_some() {
        sources
            .get(field_name)
            .map(|s| s.precedence())
            .unwrap_or_else(|| ModelFactSource::BinaryHeader.precedence())
    } else {
        0
    };
    if source.precedence() > existing_prec {
        *slot = Some(value);
        sources.insert(field_name.to_owned(), source);
    }
}

/// Formats a normalized quantization scheme string from [`QuantizationHint`].
///
/// Accepts `hint`. Maps common `quant_method`, `bits`, and `fmt` combinations to canonical
/// tokens (e.g. `"AWQ_INT4"`, `"GPTQ_INT4"`, `"FP8_E4M3"`, `"BNB_INT4"`). Returns `None`
/// when no descriptive quantization label can be constructed. Performs no I/O and cannot fail.
fn format_quantization_label(hint: &QuantizationHint) -> Option<String> {
    let method = hint
        .quant_method
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());
    let fmt = hint.fmt.as_deref().map(|s| s.trim().to_ascii_uppercase());
    match method.as_deref() {
        Some("awq") => Some(match hint.bits {
            Some(bits) => format!("AWQ_INT{bits}"),
            None => "AWQ".to_owned(),
        }),
        Some("gptq") => Some(match hint.bits {
            Some(bits) => format!("GPTQ_INT{bits}"),
            None => "GPTQ".to_owned(),
        }),
        Some("bitsandbytes") | Some("bnb") => Some(match hint.bits {
            Some(bits) => format!("BNB_INT{bits}"),
            None => "BNB".to_owned(),
        }),
        Some("fp8") | Some("fbgemm_fp8") | Some("finegrained_fp8") | Some("float8") => {
            Some(match fmt.as_deref() {
                Some(f) if f.contains("E4M3") => "FP8_E4M3".to_owned(),
                Some(f) if f.contains("E5M2") => "FP8_E5M2".to_owned(),
                _ => "FP8".to_owned(),
            })
        }
        Some("f8_e4m3") => Some("FP8_E4M3".to_owned()),
        Some("f8_e5m2") => Some("FP8_E5M2".to_owned()),
        Some("mlx") => Some(match hint.bits {
            Some(bits) => format!("MLX_INT{bits}"),
            None => "MLX".to_owned(),
        }),
        Some("mxfp4") => Some("MXFP4".to_owned()),
        Some(other) if !other.is_empty() => {
            let upper = other
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect::<String>();
            let label = match hint.bits {
                Some(bits) => format!("{upper}_INT{bits}"),
                None => upper,
            };
            sanitize_bounded_text(&label, 64)
        }
        _ => match (fmt.as_deref(), hint.bits) {
            (Some(f), _) if f.contains("E4M3") => Some("FP8_E4M3".to_owned()),
            (Some(f), _) if f.contains("E5M2") => Some("FP8_E5M2".to_owned()),
            (_, Some(bits)) => Some(format!("INT{bits}")),
            _ => None,
        },
    }
}

/// Reports whether a `config.json` `quantization_config` denotes packed, sub-byte, or
/// unprovable quantization that could distort raw Safetensors element counts.
///
/// Accepts `hint`. Returns `false` ONLY for proven native per-element 8-bit floating-point
/// schemes (`"fp8"`, `"fbgemm_fp8"`, `"finegrained_fp8"`, `"float8"`, `"f8_e4m3"`, `"f8_e5m2"`)
/// when no sub-byte `bits < 8` (including `load_in_4bit: true`) and no sub-byte `fmt` token
/// are declared. Returns `true` for all packed, sub-byte, or unknown quantization schemes.
/// Performs no I/O and cannot fail.
fn is_packed_or_ambiguous_quant_config(hint: &QuantizationHint) -> bool {
    if hint.bits.is_some_and(|bits| bits < 8) {
        return true;
    }
    if hint.fmt.as_deref().is_some_and(|fmt| {
        let lower = fmt.trim().to_ascii_lowercase();
        lower.contains("fp4")
            || lower.contains("nf4")
            || lower.contains("int4")
            || lower.contains("e2m1")
            || lower.contains("4bit")
    }) {
        return true;
    }
    let Some(method) = hint.quant_method.as_deref() else {
        return true;
    };
    let normalized = method.trim().to_ascii_lowercase();
    !matches!(
        normalized.as_str(),
        "fp8" | "fbgemm_fp8" | "finegrained_fp8" | "float8" | "f8_e4m3" | "f8_e5m2"
    )
}

/// Normalizes a `config.json` `torch_dtype` string into a canonical dtype token.
///
/// Accepts `raw`. Maps `"bfloat16"` -> `"BF16"`, `"float16"` -> `"F16"`, `"float32"` -> `"F32"`,
/// `"float8_e4m3fn"` -> `"FP8_E4M3"`, `"fp8"` -> `"FP8"`, `"int8"` -> `"INT8"`, `"int4"` -> `"INT4"`,
/// `"nf4"` -> `"NF4"`, `"fp4"` -> `"FP4"`, etc. Returns `None` if unrecognized. Cannot fail.
fn normalize_torch_dtype(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bfloat16" | "bf16" => Some("BF16".to_owned()),
        "float16" | "fp16" | "f16" => Some("F16".to_owned()),
        "float32" | "fp32" | "f32" => Some("F32".to_owned()),
        "float64" | "fp64" | "f64" => Some("F64".to_owned()),
        "float8" | "fp8" => Some("FP8".to_owned()),
        "float8_e4m3fn" | "fp8_e4m3" => Some("FP8_E4M3".to_owned()),
        "float8_e5m2" | "fp8_e5m2" => Some("FP8_E5M2".to_owned()),
        "int8" => Some("INT8".to_owned()),
        "int4" => Some("INT4".to_owned()),
        "nf4" => Some("NF4".to_owned()),
        "fp4" => Some("FP4".to_owned()),
        _ => None,
    }
}

/// Reports whether a normalized `torch_dtype` token denotes an explicitly quantized dtype.
///
/// Accepts `label` produced by [`normalize_torch_dtype`]. Returns `false` for plain floating-point
/// storage labels (`"BF16"`, `"F16"`, `"F32"`, `"F64"`) and `true` for explicitly quantized tokens
/// (`"FP8"`, `"FP8_E4M3"`, `"FP8_E5M2"`, `"INT8"`, `"INT4"`, `"NF4"`, `"FP4"`). Performs no I/O
/// and cannot fail.
fn is_quantized_torch_dtype_label(label: &str) -> bool {
    !matches!(label, "BF16" | "F16" | "F32" | "F64")
}

/// Derives a normalized lowercase architecture family name from a Hugging Face class name.
///
/// Accepts `class_name` (such as `"Qwen3ForCausalLM"` or `"WhisperForConditionalGeneration"`).
/// Returns `Some(family)` when a clean non-generic stem is extracted, or `None`. Cannot fail.
fn architecture_from_class_name(class_name: &str) -> Option<String> {
    let trimmed = class_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stem = trimmed
        .split("For")
        .next()
        .unwrap_or(trimmed)
        .trim_end_matches("LMHeadModel")
        .trim_end_matches("Model")
        .trim_end_matches("Pipeline");
    if stem.is_empty() || stem.eq_ignore_ascii_case("Auto") {
        return None;
    }
    sanitize_bounded_text(&stem.to_ascii_lowercase(), MAX_SHORT_TEXT_BYTES)
}

/// Infers Diffusers pipeline `(architecture, task, inputs, outputs)` hints from `model_index.json` `_class_name`.
///
/// Accepts `class_name`. Returns optional normalized architecture, closed ADR-001 `task`,
/// and atomic input/output modality slices. Performs no I/O and cannot fail.
fn infer_diffusers_hints(
    class_name: &str,
) -> (
    Option<&'static str>,
    Option<&'static str>,
    &'static [&'static str],
    &'static [&'static str],
) {
    let lower = class_name.to_ascii_lowercase();
    let arch = if lower.contains("stablediffusionxl") || lower.contains("sdxl") {
        Some("sdxl")
    } else if lower.contains("stablediffusion3") || lower.contains("sd3") {
        Some("sd3")
    } else if lower.contains("flux") {
        Some("flux")
    } else if lower.contains("cogvideo") {
        Some("cogvideox")
    } else if lower.contains("wan") {
        Some("wan")
    } else if lower.contains("ltx") {
        Some("ltx")
    } else if lower.contains("stablediffusion") {
        Some("sd")
    } else {
        None
    };

    if lower.contains("video")
        || lower.contains("cogvideo")
        || lower.contains("wan")
        || lower.contains("mochi")
        || lower.contains("ltx")
    {
        let inputs: &'static [&'static str] = if lower.contains("image") || lower.contains("i2v") {
            &["image", "text"]
        } else {
            &["text"]
        };
        return (arch, Some("video_generation"), inputs, &["video"]);
    }
    if lower.contains("audioldm") || lower.contains("musicgen") || lower.contains("stableaudio") {
        return (arch, Some("text_to_speech"), &["text"], &["audio"]);
    }
    if lower.contains("diffusion")
        || lower.contains("flux")
        || lower.contains("pixart")
        || lower.contains("kandinsky")
        || lower.contains("controlnet")
        || lower.contains("inpaint")
        || lower.contains("img2img")
        || lower.contains("image")
    {
        let inputs: &'static [&'static str] = if lower.contains("img2img")
            || lower.contains("inpaint")
            || lower.contains("controlnet")
            || lower.contains("edit")
        {
            &["image", "text"]
        } else {
            &["text"]
        };
        return (arch, Some("image_generation"), inputs, &["image"]);
    }
    (arch, None, &[], &[])
}

/// Maps a known normalized architecture or `model_type` family to deterministic ADR-001
/// default `(task, inputs, outputs)`.
///
/// Accepts an architecture identifier (case-insensitive). Returns `(Some(task), inputs, outputs)`
/// using only closed ADR-001 canonical `task` and modality tokens for unambiguous well-known
/// architecture families, or `(None, &[], &[])` when architecture alone does not determine a task.
/// Performs no I/O and cannot fail.
pub(crate) fn infer_taxonomy_from_architecture(
    architecture: &str,
) -> (
    Option<&'static str>,
    &'static [&'static str],
    &'static [&'static str],
) {
    let arch = architecture.trim().to_ascii_lowercase();
    match arch.as_str() {
        "llama" | "llama4" | "qwen" | "qwen2" | "qwen2moe" | "qwen2_moe" | "qwen3" | "qwen3moe"
        | "qwen3_moe" | "mistral" | "mixtral" | "gemma" | "gemma2" | "gemma3" | "gemma3_text"
        | "phi" | "phi2" | "phi3" | "phi4" | "deepseek" | "deepseek2" | "deepseek3"
        | "deepseek_v2" | "deepseek_v3" | "gpt2" | "gptj" | "gpt_j" | "gptneox" | "gpt_neox"
        | "falcon" | "mpt" | "starcoder" | "starcoder2" | "command-r" | "command_r" | "cohere"
        | "cohere2" | "internlm" | "internlm2" | "baichuan" | "chatglm" | "granite" | "olmo"
        | "olmo2" | "smollm" | "smollm2" | "smollm3" | "yi" | "mamba" | "rwkv6" | "bloom"
        | "opt" | "openelm" | "arctic" | "dbrx" | "jamba" => {
            (Some("text_generation"), &["text"], &["text"])
        }
        "qwen2vl" | "qwen2_vl" | "qwen2_5_vl" | "qwen2_5vl" | "qwen3_vl" | "llava"
        | "llava_next" | "pixtral" | "internvl" | "internvl_chat" | "paligemma" | "idefics"
        | "idefics2" | "idefics3" | "mllama" => {
            (Some("text_generation"), &["image", "text"], &["text"])
        }
        "bert"
        | "nomic-bert"
        | "nomic_bert"
        | "jina"
        | "jina-bert-v2"
        | "jina_bert"
        | "roberta"
        | "xlm-roberta"
        | "xlm_roberta"
        | "deberta"
        | "deberta-v2"
        | "deberta_v2"
        | "mpnet"
        | "modernbert"
        | "albert"
        | "electra"
        | "distilbert"
        | "bge"
        | "e5"
        | "gte"
        | "snowflake-arctic-embed" => (Some("feature_extraction"), &["text"], &["embedding"]),
        "clip" | "siglip" | "siglip2" | "open_clip" => (
            Some("feature_extraction"),
            &["image", "text"],
            &["embedding"],
        ),
        "whisper" | "wav2vec2" | "hubert" | "parakeet" => {
            (Some("speech_recognition"), &["audio"], &["text"])
        }
        "vits" | "bark" | "parler_tts" | "kokoro" => {
            (Some("text_to_speech"), &["text"], &["audio"])
        }
        "sdxl" | "sd15" | "sd3" | "flux" | "stable-diffusion" | "stable_diffusion" | "dit"
        | "pixart" | "kandinsky" => (Some("image_generation"), &["text"], &["image"]),
        _ => (None, &[], &[]),
    }
}

/// Infers closed ADR-001 `task` and atomic modality hints from `config.json` metadata.
///
/// Accepts `cfg`. Inspects explicit `architectures` class suffixes first (higher specificity
/// within `SiblingConfig`), then falls back to [`infer_taxonomy_from_architecture`] using
/// `model_type` (or class stem) before combining nested multimodal sub-config presence
/// (`text_config`, `vision_config`, `audio_config`, `video_config`). Returns
/// `(optional_task, inputs, outputs)`. Performs no I/O and cannot fail.
fn infer_config_task_and_modalities(
    cfg: &ParsedConfigJson,
) -> (Option<&'static str>, Vec<&'static str>, Vec<&'static str>) {
    let mut task: Option<&'static str> = None;
    let mut inputs: Vec<&'static str> = Vec::new();
    let mut outputs: Vec<&'static str> = Vec::new();

    if cfg.has_text_config {
        inputs.push("text");
    }
    if cfg.has_vision_config {
        inputs.push("image");
    }
    if cfg.has_audio_config {
        inputs.push("audio");
    }
    if cfg.has_video_config {
        inputs.push("video");
    }

    let model_type = cfg
        .model_type
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let first_arch = cfg
        .architectures
        .first()
        .map(|s| s.as_str())
        .unwrap_or_default();
    let arch_lower = first_arch.to_ascii_lowercase();

    if arch_lower.contains("whisper")
        || model_type == "whisper"
        || arch_lower.contains("forctc")
        || arch_lower.contains("forspeechseq2seq")
    {
        task = Some("speech_recognition");
        inputs.push("audio");
        outputs.push("text");
    } else if arch_lower.contains("fortexttospeech")
        || matches!(
            model_type.as_str(),
            "vits" | "bark" | "parler_tts" | "kokoro"
        )
    {
        task = Some("text_to_speech");
        inputs.push("text");
        outputs.push("audio");
    } else if arch_lower.contains("forimageclassification") {
        task = Some("image_classification");
        inputs.push("image");
        outputs.push("text");
    } else if arch_lower.contains("forobjectdetection") {
        task = Some("object_detection");
        inputs.push("image");
        outputs.push("text");
    } else if arch_lower.contains("forcausallm")
        || arch_lower.contains("lmheadmodel")
        || arch_lower.contains("forconditionalgeneration")
    {
        task = Some("text_generation");
        inputs.push("text");
        outputs.push("text");
        if arch_lower.contains("vl")
            || arch_lower.contains("llava")
            || arch_lower.contains("mllama")
            || arch_lower.contains("paligemma")
            || arch_lower.contains("idefics")
            || arch_lower.contains("pixtral")
            || arch_lower.contains("internvl")
            || model_type.contains("_vl")
            || model_type.contains("vision")
        {
            inputs.push("image");
        }
    } else if arch_lower.ends_with("model")
        && matches!(
            model_type.as_str(),
            "bert"
                | "roberta"
                | "xlm-roberta"
                | "xlm_roberta"
                | "deberta"
                | "deberta-v2"
                | "deberta_v2"
                | "mpnet"
                | "nomic-bert"
                | "nomic_bert"
                | "jina"
                | "jina-bert-v2"
                | "jina_bert"
                | "modernbert"
                | "albert"
                | "electra"
                | "distilbert"
                | "bge"
                | "e5"
                | "gte"
                | "snowflake-arctic-embed"
        )
    {
        task = Some("feature_extraction");
        inputs.push("text");
        outputs.push("embedding");
    } else if model_type == "clip"
        || model_type == "siglip"
        || model_type == "siglip2"
        || arch_lower.contains("clip")
        || arch_lower.contains("siglip")
    {
        task = Some("feature_extraction");
        inputs.push("image");
        inputs.push("text");
        outputs.push("embedding");
    } else {
        // Explicit classifier/QA/MLM head classes should not fall back to generic encoder defaults.
        let has_specialized_head = arch_lower.contains("forsequenceclassification")
            || arch_lower.contains("fortokenclassification")
            || arch_lower.contains("forquestionanswering")
            || arch_lower.contains("formaskedlm")
            || arch_lower.contains("formultiplechoice");
        if !has_specialized_head {
            let derived_arch = if !model_type.is_empty() {
                Some(model_type.as_str())
            } else {
                None
            };
            let class_stem = if derived_arch.is_none() {
                architecture_from_class_name(first_arch)
            } else {
                None
            };
            if let Some(arch_key) = derived_arch.or(class_stem.as_deref()) {
                let (arch_task, arch_in, arch_out) = infer_taxonomy_from_architecture(arch_key);
                if let Some(t) = arch_task {
                    task = Some(t);
                    inputs.extend_from_slice(arch_in);
                    outputs.extend_from_slice(arch_out);
                }
            }
        }
    }

    (task, inputs, outputs)
}

/// Maps a Hugging Face `README.md` `pipeline_tag` (and tags) to closed ADR-001 `task` and modalities.
///
/// Accepts `pipeline_tag` (lowercased) and `tags` (lowercased). Returns `(task, inputs, outputs)`.
/// Performs no I/O and cannot fail.
fn infer_readme_pipeline_hints(
    pipeline_tag: &str,
    tags: &[String],
) -> (
    Option<&'static str>,
    &'static [&'static str],
    &'static [&'static str],
) {
    let has_ocr_tag = tags.iter().any(|t| t == "ocr");
    match pipeline_tag {
        "text-generation" | "conversational" | "text2text-generation" => {
            (Some("text_generation"), &["text"], &["text"])
        }
        "image-text-to-text" | "visual-question-answering" => {
            let task = if has_ocr_tag {
                "ocr"
            } else {
                "text_generation"
            };
            (Some(task), &["image", "text"], &["text"])
        }
        "audio-text-to-text" => (Some("text_generation"), &["audio", "text"], &["text"]),
        "video-text-to-text" => (Some("text_generation"), &["text", "video"], &["text"]),
        "any-to-any" => (
            Some("text_generation"),
            &["audio", "image", "text", "video"],
            &["text"],
        ),
        "feature-extraction" | "sentence-similarity" => {
            (Some("feature_extraction"), &["text"], &["embedding"])
        }
        "text-ranking" | "reranking" => (Some("reranking"), &["text"], &["embedding"]),
        "text-to-image" => (Some("image_generation"), &["text"], &["image"]),
        "image-to-image" => (Some("image_generation"), &["image", "text"], &["image"]),
        "text-to-video" => (Some("video_generation"), &["text"], &["video"]),
        "image-to-video" => (Some("video_generation"), &["image", "text"], &["video"]),
        "automatic-speech-recognition" => (Some("speech_recognition"), &["audio"], &["text"]),
        "text-to-speech" | "text-to-audio" => (Some("text_to_speech"), &["text"], &["audio"]),
        "image-classification" => (Some("image_classification"), &["image"], &["text"]),
        "object-detection" => (Some("object_detection"), &["image"], &["text"]),
        "document-question-answering" => (Some("ocr"), &["image", "text"], &["text"]),
        "image-to-text" => {
            let task = if has_ocr_tag {
                "ocr"
            } else {
                "text_generation"
            };
            (Some(task), &["image"], &["text"])
        }
        _ => (None, &[], &[]),
    }
}

/// Merges atomic modality tokens into `model.modalities` under strict source-precedence ordering.
///
/// Accepts mutable `model`, `inputs`, `outputs`, and `source`. Enforces
/// `BinaryHeader (4) > SiblingConfig (3) > ReadmeFrontmatter (2) > PathHint (1)`:
/// - Strictly weaker sources (`source.precedence() < existing_prec`) are ignored so
///   `README.md` `pipeline_tag` never mutates or pollutes `binary_header` or `sibling_config`
///   modalities, and `sibling_config` never mutates `binary_header` modalities.
/// - Equal-precedence sources union sorted deduplicated atomic tokens within the same tier.
/// - Strictly stronger sources replace weaker modalities and stamp `sources["modalities"]`
///   with `source`. Performs no I/O and cannot fail.
fn merge_modalities(
    model: &mut ModelMetadata,
    new_inputs: &[&str],
    new_outputs: &[&str],
    source: ModelFactSource,
) {
    if new_inputs.is_empty() && new_outputs.is_empty() {
        return;
    }
    let existing_prec = if model.modalities.as_ref().is_some_and(|m| !m.is_empty()) {
        model
            .sources
            .get("modalities")
            .map(|s| s.precedence())
            .unwrap_or_else(|| ModelFactSource::BinaryHeader.precedence())
    } else {
        0
    };
    if source.precedence() < existing_prec {
        return;
    }

    let (mut inputs, mut outputs): (BTreeSet<String>, BTreeSet<String>) =
        if source.precedence() == existing_prec {
            (
                model
                    .modalities
                    .as_ref()
                    .map(|m| m.inputs.iter().cloned().collect())
                    .unwrap_or_default(),
                model
                    .modalities
                    .as_ref()
                    .map(|m| m.outputs.iter().cloned().collect())
                    .unwrap_or_default(),
            )
        } else {
            (BTreeSet::new(), BTreeSet::new())
        };

    for &tok in new_inputs {
        if matches!(tok, "audio" | "embedding" | "image" | "text" | "video") {
            inputs.insert(tok.to_owned());
        }
    }
    for &tok in new_outputs {
        if matches!(tok, "audio" | "embedding" | "image" | "text" | "video") {
            outputs.insert(tok.to_owned());
        }
    }
    if !inputs.is_empty() || !outputs.is_empty() {
        model.modalities = Some(ModelModalities {
            inputs: inputs.into_iter().collect(),
            outputs: outputs.into_iter().collect(),
        });
        model.sources.insert("modalities".to_owned(), source);
    }
}

/// Inserts an evidenced ADR-001 capability flag into `model.capabilities` (sorted, unique).
///
/// Accepts mutable `model`, closed capability `flag`, and contributing `source`. Updates
/// `sources["capabilities"]` if `source` has higher precedence than recorded. Cannot fail.
fn add_capability(model: &mut ModelMetadata, flag: &str, source: ModelFactSource) {
    if !matches!(
        flag,
        "lora_adapter" | "quantized" | "reasoning" | "tool_use" | "vision_projector"
    ) {
        return;
    }
    if !model.capabilities.iter().any(|existing| existing == flag) {
        model.capabilities.push(flag.to_owned());
        model.capabilities.sort();
    }
    let existing_prec = model
        .sources
        .get("capabilities")
        .map(|s| s.precedence())
        .unwrap_or(0);
    if source.precedence() > existing_prec {
        model.sources.insert("capabilities".to_owned(), source);
    }
}

/// Resolves and normalizes `huggingface_repo` from binary header, `_name_or_path`, and HF cache path hints.
///
/// Accepts mutable `model`, optional `_name_or_path` from `config.json`, and optional
/// `hf_cache_repo` parsed from `models--<org>--<repo>`. Normalizes explicit HF URLs strictly
/// to `"https://huggingface.co/<org>/<repo>"` and ignores ambiguous relative `_name_or_path`
/// strings (such as `"checkpoints/foo"`) unless corroborated by an explicit HF URL or matching
/// HF cache path. Performs no I/O and cannot fail.
fn apply_huggingface_repo(
    model: &mut ModelMetadata,
    name_or_path: Option<&str>,
    hf_cache_repo: Option<&(String, String)>,
) {
    // Normalize any pre-existing binary-header repo URL (dropping non-HF URLs cleanly).
    if let Some(existing) = model.huggingface_repo.clone() {
        if let Some((org, repo)) = parse_hf_repo_url(&existing) {
            model.huggingface_repo = Some(format_hf_repo_url(&org, &repo));
            model
                .sources
                .entry("huggingface_repo".to_owned())
                .or_insert(ModelFactSource::BinaryHeader);
        } else {
            model.huggingface_repo = None;
            model.sources.remove("huggingface_repo");
        }
    }

    if let Some(raw_name) = name_or_path {
        if let Some((org, repo)) = parse_hf_repo_url(raw_name) {
            set_field_if_stronger(
                &mut model.huggingface_repo,
                &mut model.sources,
                "huggingface_repo",
                format_hf_repo_url(&org, &repo),
                ModelFactSource::SiblingConfig,
            );
        } else if let Some((org, repo)) = parse_bare_hf_repo_id(raw_name) {
            // Bare `<org>/<repo>` in `_name_or_path` requires HF URL or HF cache corroboration.
            let corroborated_by_cache = hf_cache_repo.is_some_and(|(c_org, c_repo)| {
                c_org.eq_ignore_ascii_case(&org) && c_repo.eq_ignore_ascii_case(&repo)
            });
            if corroborated_by_cache {
                set_field_if_stronger(
                    &mut model.huggingface_repo,
                    &mut model.sources,
                    "huggingface_repo",
                    format_hf_repo_url(&org, &repo),
                    ModelFactSource::SiblingConfig,
                );
            }
        }
    }

    if let Some((org, repo)) = hf_cache_repo {
        set_field_if_stronger(
            &mut model.huggingface_repo,
            &mut model.sources,
            "huggingface_repo",
            format_hf_repo_url(org, repo),
            ModelFactSource::PathHint,
        );
    }
}

/// Enriches `model` with path hints and shard metadata when `allow_companions == false` (`--no-companions`).
///
/// Accepts mutable `model` and `request`. Performs **zero** sibling filesystem opens or
/// `stat()` calls. Still parses ancestor `models--<org>--<repo>` path hints, keeps evidenced
/// `shard.index`/`shard.count` with `complete: false`, checks GGUF header-vs.-filename shard
/// conflicts, and omits unverified multi-file `package_bytes`. Returns [`CompanionEnrichOutcome`].
fn enrich_without_companions(
    model: &mut ModelMetadata,
    request: &CompanionEnrichRequest<'_>,
) -> CompanionEnrichOutcome {
    let mut outcome = CompanionEnrichOutcome::default();
    let hf_cache_repo = parse_hf_cache_path_hint(request.target_path);
    apply_huggingface_repo(model, None, hf_cache_repo.as_ref());

    let target_name = request
        .target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let filename_shard = parse_canonical_shard_filename(target_name);

    if let Some(ref mut header_shard) = model.shard {
        if let Some(ref pat) = filename_shard
            && (pat.index != header_shard.index || pat.count != header_shard.count)
        {
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "model_shard_mismatch",
                format!(
                    "model header shard {}/{} disagrees with filename shard {}/{}",
                    header_shard.index, header_shard.count, pat.index, pat.count
                ),
            ));
        }
        header_shard.complete = false;
        model.package_bytes = None;
    } else if let Some(pat) = filename_shard {
        model.shard = Some(ModelShard {
            index: pat.index,
            count: pat.count,
            complete: false,
        });
        model
            .sources
            .insert("shard".to_owned(), ModelFactSource::PathHint);
        model.package_bytes = None;
    } else if !request.onnx_external_data.is_empty()
        || !request.onnx_external_data_complete
        || model.onnx.as_ref().is_some_and(|o| o.external_weights)
    {
        if !request.onnx_external_data_complete {
            outcome.partial = true;
        }
        model.package_bytes = None;
    } else if validated_primary_stat(request.target_file_bytes, request.target_file_stat).is_some()
    {
        set_field_if_stronger(
            &mut model.package_bytes,
            &mut model.sources,
            "package_bytes",
            request.target_file_bytes,
            ModelFactSource::BinaryHeader,
        );
    } else {
        model.package_bytes = None;
        model.sources.remove("package_bytes");
    }

    model.companion_files.clear();
    outcome
}

/// Applies parsed directory companion facts (`config.json`, `adapter_config.json`, `model_index.json`,
/// `tokenizer_config.json`, `README.md`, `LICENSE`) onto `model` in strict precedence order.
///
/// Accepts mutable `model`, `facts`, `consulted_files` accumulator, and `outcome`.
/// Returns any extracted [`QuantizationHint`]. Performs no I/O and cannot fail.
fn apply_dir_companion_facts(
    model: &mut ModelMetadata,
    facts: &DirCompanionFacts,
    consulted_files: &mut BTreeSet<String>,
    outcome: &mut CompanionEnrichOutcome,
) {
    for name in &facts.consulted_base_files {
        consulted_files.insert(name.clone());
    }
    outcome
        .diagnostics
        .extend(facts.diagnostics.iter().cloned());
    outcome.partial |= facts.partial;

    // Normalize binary-header base_model if present.
    if let Some(existing_base) = model.base_model.clone() {
        if let Some(norm) = normalize_base_model(&existing_base) {
            model.base_model = Some(norm);
        } else {
            model.base_model = None;
            model.sources.remove("base_model");
        }
    }

    // 1. config.json (SiblingConfig)
    if let Some(ref cfg) = facts.config {
        if let Some(ref model_type) = cfg.model_type {
            set_field_if_stronger(
                &mut model.architecture,
                &mut model.sources,
                "architecture",
                model_type.to_ascii_lowercase(),
                ModelFactSource::SiblingConfig,
            );
        } else if let Some(first_arch) = cfg.architectures.first()
            && let Some(family) = architecture_from_class_name(first_arch)
        {
            set_field_if_stronger(
                &mut model.architecture,
                &mut model.sources,
                "architecture",
                family,
                ModelFactSource::SiblingConfig,
            );
        }

        if let Some(vocab) = cfg.vocab_size {
            set_field_if_stronger(
                &mut model.vocab_size,
                &mut model.sources,
                "vocab_size",
                vocab,
                ModelFactSource::SiblingConfig,
            );
        }
        if let Some(ctx) = cfg.context_length {
            set_field_if_stronger(
                &mut model.context_length,
                &mut model.sources,
                "context_length",
                ctx,
                ModelFactSource::SiblingConfig,
            );
        }
        if let Some(ref quant) = cfg.quantization_config {
            outcome.quantization_hint = Some(quant.clone());
            outcome.has_quantization_config = true;
            outcome.has_packed_quant_config = is_packed_or_ambiguous_quant_config(quant);
            add_capability(model, "quantized", ModelFactSource::SiblingConfig);
            if let Some(label) = format_quantization_label(quant) {
                set_field_if_stronger(
                    &mut model.quantization,
                    &mut model.sources,
                    "quantization",
                    label,
                    ModelFactSource::SiblingConfig,
                );
            }
        } else if let Some(ref torch_dtype) = cfg.torch_dtype
            && let Some(label) = normalize_torch_dtype(torch_dtype)
        {
            if is_quantized_torch_dtype_label(&label) {
                outcome.has_quantization_config = true;
            }
            set_field_if_stronger(
                &mut model.quantization,
                &mut model.sources,
                "quantization",
                label,
                ModelFactSource::SiblingConfig,
            );
        }

        let (cfg_task, cfg_inputs, cfg_outputs) = infer_config_task_and_modalities(cfg);
        if let Some(task) = cfg_task {
            set_field_if_stronger(
                &mut model.task,
                &mut model.sources,
                "task",
                task.to_owned(),
                ModelFactSource::SiblingConfig,
            );
        }
        merge_modalities(
            model,
            &cfg_inputs,
            &cfg_outputs,
            ModelFactSource::SiblingConfig,
        );
    }

    // 2. adapter_config.json (SiblingConfig)
    if let Some(ref adapter) = facts.adapter_config {
        set_field_if_stronger(
            &mut model.task,
            &mut model.sources,
            "task",
            "adapter".to_owned(),
            ModelFactSource::SiblingConfig,
        );
        let is_lora = adapter
            .peft_type
            .as_deref()
            .is_none_or(|p| p.to_ascii_lowercase().contains("lora"));
        if is_lora {
            add_capability(model, "lora_adapter", ModelFactSource::SiblingConfig);
        }
        if let Some(ref raw_base) = adapter.base_model_name_or_path {
            // Treat bare 2-segment relative paths in `adapter_config.json` strictly like
            // `config.json` `_name_or_path`: require explicit HF URL, HF cache path, or
            // explicit `README.md` `base_model` corroboration ([W2-B7]).
            if let Some((org, repo)) = parse_hf_repo_url(raw_base) {
                set_field_if_stronger(
                    &mut model.base_model,
                    &mut model.sources,
                    "base_model",
                    format!("{org}/{repo}"),
                    ModelFactSource::SiblingConfig,
                );
            } else if let Some((org, repo)) = parse_bare_hf_repo_id(raw_base) {
                let candidate = format!("{org}/{repo}");
                let corroborated_by_readme = facts
                    .readme
                    .as_ref()
                    .and_then(|r| r.base_model.as_deref())
                    .is_some_and(|rb| rb.eq_ignore_ascii_case(&candidate));
                let corroborated_by_cache =
                    facts.hf_cache_repo.as_ref().is_some_and(|(c_org, c_repo)| {
                        c_org.eq_ignore_ascii_case(&org) && c_repo.eq_ignore_ascii_case(&repo)
                    });
                let corroborated_by_config_url = facts
                    .config
                    .as_ref()
                    .and_then(|c| c.name_or_path.as_deref())
                    .and_then(parse_hf_repo_url)
                    .is_some_and(|(u_org, u_repo)| {
                        u_org.eq_ignore_ascii_case(&org) && u_repo.eq_ignore_ascii_case(&repo)
                    });
                if corroborated_by_readme || corroborated_by_cache || corroborated_by_config_url {
                    set_field_if_stronger(
                        &mut model.base_model,
                        &mut model.sources,
                        "base_model",
                        candidate,
                        ModelFactSource::SiblingConfig,
                    );
                }
            }
        }
    }

    // 3. model_index.json (Diffusers, SiblingConfig)
    if let Some(ref index) = facts.model_index
        && let Some(ref class_name) = index.class_name
    {
        let (arch, task, inputs, outputs) = infer_diffusers_hints(class_name);
        if let Some(arch_name) = arch {
            set_field_if_stronger(
                &mut model.architecture,
                &mut model.sources,
                "architecture",
                arch_name.to_owned(),
                ModelFactSource::SiblingConfig,
            );
        }
        if let Some(task_name) = task {
            set_field_if_stronger(
                &mut model.task,
                &mut model.sources,
                "task",
                task_name.to_owned(),
                ModelFactSource::SiblingConfig,
            );
        }
        merge_modalities(model, inputs, outputs, ModelFactSource::SiblingConfig);
    }

    // 4. tokenizer_config.json (SiblingConfig)
    if let Some(ref tok_cfg) = facts.tokenizer_config {
        if let Some(vocab) = tok_cfg.vocab_size {
            set_field_if_stronger(
                &mut model.vocab_size,
                &mut model.sources,
                "vocab_size",
                vocab,
                ModelFactSource::SiblingConfig,
            );
        }
        if let Some(max_len) = tok_cfg.model_max_length {
            set_field_if_stronger(
                &mut model.context_length,
                &mut model.sources,
                "context_length",
                max_len,
                ModelFactSource::SiblingConfig,
            );
        }
        if tok_cfg.has_tool_chat_template {
            add_capability(model, "tool_use", ModelFactSource::SiblingConfig);
        }
    }

    // 5. README.md YAML frontmatter (ReadmeFrontmatter)
    if let Some(ref readme) = facts.readme {
        if let Some(ref lic) = readme.license {
            set_field_if_stronger(
                &mut model.license,
                &mut model.sources,
                "license",
                lic.clone(),
                ModelFactSource::ReadmeFrontmatter,
            );
        }
        if let Some(ref base) = readme.base_model {
            set_field_if_stronger(
                &mut model.base_model,
                &mut model.sources,
                "base_model",
                base.clone(),
                ModelFactSource::ReadmeFrontmatter,
            );
        }
        if let Some(ref pipeline_tag) = readme.pipeline_tag {
            let (task, inputs, outputs) = infer_readme_pipeline_hints(pipeline_tag, &readme.tags);
            if let Some(task_name) = task {
                set_field_if_stronger(
                    &mut model.task,
                    &mut model.sources,
                    "task",
                    task_name.to_owned(),
                    ModelFactSource::ReadmeFrontmatter,
                );
            }
            merge_modalities(model, inputs, outputs, ModelFactSource::ReadmeFrontmatter);
        }
        if readme.library_name.as_deref() == Some("peft") {
            add_capability(model, "lora_adapter", ModelFactSource::ReadmeFrontmatter);
            set_field_if_stronger(
                &mut model.task,
                &mut model.sources,
                "task",
                "adapter".to_owned(),
                ModelFactSource::ReadmeFrontmatter,
            );
        }
        for tag in &readme.tags {
            match tag.as_str() {
                "lora" | "peft" | "qlora" => {
                    add_capability(model, "lora_adapter", ModelFactSource::ReadmeFrontmatter);
                }
                "reasoning" | "thinking" => {
                    add_capability(model, "reasoning", ModelFactSource::ReadmeFrontmatter);
                }
                "tool-use" | "tool_use" | "function-calling" | "function_calling" => {
                    add_capability(model, "tool_use", ModelFactSource::ReadmeFrontmatter);
                }
                "awq" | "gptq" | "fp8" | "bnb" | "4-bit" | "8-bit" | "quantized" | "exl2" => {
                    add_capability(model, "quantized", ModelFactSource::ReadmeFrontmatter);
                }
                "reranker" | "reranking" => {
                    set_field_if_stronger(
                        &mut model.task,
                        &mut model.sources,
                        "task",
                        "reranking".to_owned(),
                        ModelFactSource::ReadmeFrontmatter,
                    );
                }
                "ocr" => {
                    set_field_if_stronger(
                        &mut model.task,
                        &mut model.sources,
                        "task",
                        "ocr".to_owned(),
                        ModelFactSource::ReadmeFrontmatter,
                    );
                }
                _ => {}
            }
        }
    }

    // 6. LICENSE stat fallback (only when no explicit SPDX/declared license was established)
    if model.license.is_none() && facts.has_license_file {
        model.license = Some("present".to_owned());
        model
            .sources
            .insert("license".to_owned(), ModelFactSource::SiblingConfig);
        consulted_files.insert("LICENSE".to_owned());
    }

    // 7. Canonical HF repo URL (binary header > corroborated _name_or_path > path hint)
    let name_or_path = facts
        .config
        .as_ref()
        .and_then(|c| c.name_or_path.as_deref());
    apply_huggingface_repo(model, name_or_path, facts.hf_cache_repo.as_ref());
}

/// Validates that a caller-supplied pinned primary [`CompanionFileStat`] is present and matches `target_file_bytes` ([W2-B3]).
///
/// Accepts `target_file_bytes` and optional `target_file_stat` observed on the same pinned
/// primary handle. Returns `Some(stat)` only when present and `stat.len == target_file_bytes`,
/// or `None` otherwise (never falling back to an unpinned path stat). Performs no I/O and cannot fail.
fn validated_primary_stat(
    target_file_bytes: u64,
    target_file_stat: Option<CompanionFileStat>,
) -> Option<CompanionFileStat> {
    target_file_stat.filter(|stat| stat.len == target_file_bytes)
}

/// Result of computing `(dev, ino)`-deduplicated package bytes for a verified shard set.
enum ShardBytesOutcome {
    /// Complete unique-inode byte total ready for `model.package_bytes`.
    Exact(u64),
    /// Primary file stat was missing, inconsistent with `target_file_bytes`, or replaced on disk.
    IdentityUnavailable,
    /// Checked `u64` summation overflowed.
    Overflow,
}

/// Computes `(dev, ino)`-deduplicated total bytes across the pinned primary file and verified
/// shards in strict `O(1)` time using the precomputed [`ShardVerification`] summary ([W2-B3]).
///
/// Accepts `target_name`, `target_file_bytes`, pinned `target_file_stat`, and `verify`.
/// Never falls back to unpinned path-statting `target_name` and never clones or iterates over
/// all `N` shard entries. Rejects missing or length-mismatched `target_file_stat`, rejects
/// internal inode length conflicts, rejects any shard entry matching `target_name` whose observed
/// `(len, dev, ino)` disagrees with `primary_stat` (primary replacement on disk), and rejects
/// stale cached alias lengths sharing `(primary_stat.dev, primary_stat.ino)`. Returns
/// [`ShardBytesOutcome`]. Performs no I/O and cannot fail.
fn compute_deduplicated_shard_bytes(
    target_name: &str,
    target_file_bytes: u64,
    target_file_stat: Option<CompanionFileStat>,
    verify: &ShardVerification,
) -> ShardBytesOutcome {
    let Some(primary_stat) = validated_primary_stat(target_file_bytes, target_file_stat) else {
        return ShardBytesOutcome::IdentityUnavailable;
    };
    if verify.inode_len_conflict {
        return ShardBytesOutcome::IdentityUnavailable;
    }

    // O(1) lookup: if `target_name` is in the verified shard set, it MUST strictly match `primary_stat`.
    if let Some(observed_primary) = verify.verified_entries.get(target_name) {
        if *observed_primary != primary_stat {
            return ShardBytesOutcome::IdentityUnavailable;
        }
        if verify
            .unique_inodes
            .get(&(primary_stat.dev, primary_stat.ino))
            != Some(&primary_stat.len)
        {
            return ShardBytesOutcome::IdentityUnavailable;
        }
        return if verify.precomputed_overflow {
            ShardBytesOutcome::Overflow
        } else {
            ShardBytesOutcome::Exact(verify.precomputed_total_bytes.unwrap_or(0))
        };
    }

    // O(1) fallback when `target_name` is not keyed in `verified_entries`: check whether the
    // primary `(dev, ino)` already appears via an alias, or add its bytes once if distinct.
    if let Some(&cached_len) = verify
        .unique_inodes
        .get(&(primary_stat.dev, primary_stat.ino))
    {
        if cached_len != primary_stat.len {
            return ShardBytesOutcome::IdentityUnavailable;
        }
        return if verify.precomputed_overflow {
            ShardBytesOutcome::Overflow
        } else {
            ShardBytesOutcome::Exact(verify.precomputed_total_bytes.unwrap_or(0))
        };
    }

    if verify.precomputed_overflow {
        return ShardBytesOutcome::Overflow;
    }
    match verify
        .precomputed_total_bytes
        .and_then(|sum| sum.checked_add(primary_stat.len))
    {
        Some(sum) => ShardBytesOutcome::Exact(sum),
        None => ShardBytesOutcome::Overflow,
    }
}

/// Applies a [`ShardBytesOutcome`] onto `model.package_bytes`, `model.sources`, and `outcome`.
///
/// Accepts mutable `model`, mutable `outcome`, and `result`. Sets `model.package_bytes` only on
/// [`ShardBytesOutcome::Exact`], and omits `package_bytes` on identity mismatch/replacement or
/// `u64` overflow. Performs no I/O and cannot fail.
fn apply_shard_bytes_outcome(
    model: &mut ModelMetadata,
    outcome: &mut CompanionEnrichOutcome,
    result: ShardBytesOutcome,
) {
    match result {
        ShardBytesOutcome::Exact(sum) => {
            model.package_bytes = Some(sum);
            model
                .sources
                .insert("package_bytes".to_owned(), ModelFactSource::SiblingConfig);
        }
        ShardBytesOutcome::IdentityUnavailable => {
            model.package_bytes = None;
            model.sources.remove("package_bytes");
        }
        ShardBytesOutcome::Overflow => {
            model.package_bytes = None;
            model.sources.remove("package_bytes");
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                "multi-shard byte total overflowed u64",
            ));
        }
    }
}

/// Performs the 3-step shard resolution and ONNX external-weight verification for `model`.
///
/// Accepts mutable `model`, `parent_dir`, `target_name`, `target_file_bytes`,
/// `target_file_stat`, `onnx_external_data`, `onnx_external_data_complete`, `cache`, `slot`,
/// `consulted_files`, and `outcome`. Uses cached confined `(dir, package_id)` `stat()`
/// verification inside `slot`, pinned `(len, dev, ino)` alias deduplication, and checked `u64`
/// arithmetic for `package_bytes`. Cannot fail.
#[allow(clippy::too_many_arguments)]
fn resolve_shards_and_package_bytes(
    model: &mut ModelMetadata,
    parent_dir: &Path,
    target_name: &str,
    target_file_bytes: u64,
    target_file_stat: Option<CompanionFileStat>,
    onnx_external_data: &[OnnxExternalDataRef],
    onnx_external_data_complete: bool,
    cache: &DirCompanionCache,
    slot: &Arc<DirSlot>,
    consulted_files: &mut BTreeSet<String>,
    outcome: &mut CompanionEnrichOutcome,
) {
    let filename_shard = parse_canonical_shard_filename(target_name);
    let mut resolved_sharding = false;
    let mut index_cache_capped = false;
    let mut index_unresolved = false;

    // Step 1: Safetensors `*.safetensors.index.json` (requiring target_name in weight_map)
    if model.format == ModelFormatKind::Safetensors && is_safe_single_filename(target_name) {
        for index_name in candidate_safetensors_index_names(target_name, filename_shard.as_ref()) {
            let parsed = match cache.get_or_load_index(parent_dir, slot, &index_name) {
                CachedIndexLookup::Loaded(parsed) => parsed,
                CachedIndexLookup::Capped => {
                    index_cache_capped = true;
                    outcome.partial = true;
                    outcome.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "directory index manifest cache reached its per-directory limit; index lookup skipped",
                    ));
                    break;
                }
            };
            if !parsed.present {
                continue;
            }
            consulted_files.insert(index_name.clone());
            outcome
                .diagnostics
                .extend(parsed.diagnostics.iter().cloned());
            outcome.partial |= parsed.partial;
            if parsed.unresolved {
                index_unresolved = true;
            }

            if let Ok(pos) = parsed
                .unique_shards
                .binary_search_by(|s| s.as_str().cmp(target_name))
            {
                let count = parsed.unique_shards.len() as u32;
                if count > 1 {
                    let index = filename_shard
                        .as_ref()
                        .filter(|p| p.count == count)
                        .map(|p| p.index)
                        .unwrap_or((pos + 1) as u32);
                    let package_id = format!("index:{index_name}");
                    match cache.get_or_verify_shards(
                        parent_dir,
                        slot,
                        &package_id,
                        parsed.unique_shards.len(),
                        || Cow::Borrowed(parsed.unique_shards.as_slice()),
                    ) {
                        CachedShardLookup::Capped => {
                            model.shard = Some(ModelShard {
                                index,
                                count,
                                complete: false,
                            });
                            model
                                .sources
                                .insert("shard".to_owned(), ModelFactSource::SiblingConfig);
                            model.package_bytes = None;
                            outcome.partial = true;
                            outcome.diagnostics.push(metadata_diagnostic(
                                DiagnosticSeverity::Warning,
                                "companion_cap_exceeded",
                                "directory shard verification cache reached its per-directory limit; shard completeness unverified",
                            ));
                        }
                        CachedShardLookup::Verified(verify) => {
                            let complete = verify.complete
                                && !parsed.shard_cap_exceeded
                                && !parsed.invalid_shard_entry
                                && !parsed.unresolved;
                            model.shard = Some(ModelShard {
                                index,
                                count,
                                complete,
                            });
                            model
                                .sources
                                .insert("shard".to_owned(), ModelFactSource::SiblingConfig);
                            if complete {
                                let sum_outcome = compute_deduplicated_shard_bytes(
                                    target_name,
                                    target_file_bytes,
                                    target_file_stat,
                                    &verify,
                                );
                                apply_shard_bytes_outcome(model, outcome, sum_outcome);
                            } else {
                                model.package_bytes = None;
                                model.sources.remove("package_bytes");
                                outcome.partial = true;
                                outcome.diagnostics.push(metadata_diagnostic(
                                    DiagnosticSeverity::Warning,
                                    "model_shard_incomplete",
                                    format!(
                                        "verified {}/{} shards referenced by {index_name}",
                                        verify.verified_count, count
                                    ),
                                ));
                            }
                        }
                    }
                    resolved_sharding = true;
                    break;
                } else if !index_unresolved
                    && !parsed.unresolved
                    && validated_primary_stat(target_file_bytes, target_file_stat).is_some()
                {
                    model.package_bytes = Some(target_file_bytes);
                    model
                        .sources
                        .insert("package_bytes".to_owned(), ModelFactSource::SiblingConfig);
                    resolved_sharding = true;
                    break;
                } else {
                    model.package_bytes = None;
                    model.sources.remove("package_bytes");
                    if !index_unresolved {
                        resolved_sharding = true;
                        break;
                    }
                }
            }
        }
    }

    // Step 2: Binary-header GGUF `split.no`/`split.count` + canonical filename
    if !resolved_sharding
        && let Some(header_shard) = model.shard.clone()
        && header_shard.count > 1
    {
        resolved_sharding = true;
        if let Some(ref pat) = filename_shard
            && (pat.index != header_shard.index || pat.count != header_shard.count)
        {
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "model_shard_mismatch",
                format!(
                    "model header shard {}/{} disagrees with filename shard {}/{}",
                    header_shard.index, header_shard.count, pat.index, pat.count
                ),
            ));
        }

        if header_shard.count as usize > COMPANION_MAX_SHARDS {
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                format!(
                    "shard count {} exceeds {COMPANION_MAX_SHARDS}-shard stat() cap",
                    header_shard.count
                ),
            ));
            if let Some(ref mut shard) = model.shard {
                shard.complete = false;
            }
            model.package_bytes = None;
        } else if let Some(ref pat) = filename_shard {
            let package_id = format!("pattern:{}:{}:{}", pat.prefix, header_shard.count, pat.ext);
            match cache.get_or_verify_shards(
                parent_dir,
                slot,
                &package_id,
                header_shard.count as usize,
                || {
                    Cow::Owned(
                        (1..=header_shard.count)
                            .map(|i| {
                                format!(
                                    "{}-{i:05}-of-{:05}.{}",
                                    pat.prefix, header_shard.count, pat.ext
                                )
                            })
                            .collect(),
                    )
                },
            ) {
                CachedShardLookup::Capped => {
                    if let Some(ref mut shard) = model.shard {
                        shard.complete = false;
                    }
                    model.package_bytes = None;
                    outcome.partial = true;
                    outcome.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "directory shard verification cache reached its per-directory limit; shard completeness unverified",
                    ));
                }
                CachedShardLookup::Verified(verify) => {
                    if let Some(ref mut shard) = model.shard {
                        shard.complete = verify.complete;
                    }
                    if verify.complete {
                        if model.format == ModelFormatKind::Onnx {
                            model.package_bytes = None;
                            model.sources.remove("package_bytes");
                        } else {
                            let sum_outcome = compute_deduplicated_shard_bytes(
                                target_name,
                                target_file_bytes,
                                target_file_stat,
                                &verify,
                            );
                            apply_shard_bytes_outcome(model, outcome, sum_outcome);
                        }
                    } else {
                        model.package_bytes = None;
                        model.sources.remove("package_bytes");
                        outcome.partial = true;
                        outcome.diagnostics.push(metadata_diagnostic(
                            DiagnosticSeverity::Warning,
                            "model_shard_incomplete",
                            format!(
                                "verified {}/{} shards for multi-part model",
                                verify.verified_count, header_shard.count
                            ),
                        ));
                    }
                }
            }
        } else {
            // Extensionless or non-canonical GGUF split without enumerable sibling filenames.
            if let Some(ref mut shard) = model.shard {
                shard.complete = false;
            }
            model.package_bytes = None;
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "model_shard_incomplete",
                "multi-part model header lacks canonical shard filenames for sibling verification",
            ));
        }
    }

    // Step 3: Canonical filename `<prefix>-<5digit>-of-<5digit>.<ext>` fallback
    if !resolved_sharding && let Some(ref pat) = filename_shard {
        resolved_sharding = true;
        if index_cache_capped {
            model.shard = Some(ModelShard {
                index: pat.index,
                count: pat.count,
                complete: false,
            });
            model
                .sources
                .insert("shard".to_owned(), ModelFactSource::PathHint);
            model.package_bytes = None;
        } else if pat.count as usize > COMPANION_MAX_SHARDS {
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                format!(
                    "shard count {} exceeds {COMPANION_MAX_SHARDS}-shard stat() cap",
                    pat.count
                ),
            ));
            model.shard = Some(ModelShard {
                index: pat.index,
                count: pat.count,
                complete: false,
            });
            model
                .sources
                .insert("shard".to_owned(), ModelFactSource::PathHint);
            model.package_bytes = None;
        } else {
            let package_id = format!("pattern:{}:{}:{}", pat.prefix, pat.count, pat.ext);
            match cache.get_or_verify_shards(
                parent_dir,
                slot,
                &package_id,
                pat.count as usize,
                || {
                    Cow::Owned(
                        (1..=pat.count)
                            .map(|i| {
                                format!("{}-{i:05}-of-{:05}.{}", pat.prefix, pat.count, pat.ext)
                            })
                            .collect(),
                    )
                },
            ) {
                CachedShardLookup::Capped => {
                    model.shard = Some(ModelShard {
                        index: pat.index,
                        count: pat.count,
                        complete: false,
                    });
                    model
                        .sources
                        .insert("shard".to_owned(), ModelFactSource::PathHint);
                    model.package_bytes = None;
                    outcome.partial = true;
                    outcome.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "directory shard verification cache reached its per-directory limit; shard completeness unverified",
                    ));
                }
                CachedShardLookup::Verified(verify) => {
                    model.shard = Some(ModelShard {
                        index: pat.index,
                        count: pat.count,
                        complete: verify.complete,
                    });
                    model
                        .sources
                        .insert("shard".to_owned(), ModelFactSource::PathHint);
                    if verify.complete {
                        if model.format == ModelFormatKind::Onnx {
                            // Sibling ONNX shards may reference external weight files we must not
                            // open sibling headers to inspect; omit unverified package_bytes (ADR-004).
                            model.package_bytes = None;
                            model.sources.remove("package_bytes");
                        } else {
                            let sum_outcome = compute_deduplicated_shard_bytes(
                                target_name,
                                target_file_bytes,
                                target_file_stat,
                                &verify,
                            );
                            apply_shard_bytes_outcome(model, outcome, sum_outcome);
                        }
                    } else {
                        model.package_bytes = None;
                        model.sources.remove("package_bytes");
                        outcome.partial = true;
                        outcome.diagnostics.push(metadata_diagnostic(
                            DiagnosticSeverity::Warning,
                            "model_shard_incomplete",
                            format!(
                                "verified {}/{} shards matching canonical shard pattern",
                                verify.verified_count, pat.count
                            ),
                        ));
                    }
                }
            }
        }
    }

    // ONNX external `.onnx_data` weight verification ([W2-B13], [W2-R8], ADR-004)
    if !onnx_external_data.is_empty()
        || !onnx_external_data_complete
        || model.onnx.as_ref().is_some_and(|o| o.external_weights)
    {
        let mut unique_requirements: BTreeMap<String, u64> = BTreeMap::new();
        let mut missing_or_truncated = false;
        let mut capped = false;
        let mut sidecar_cache_capped = false;
        for ext_ref in onnx_external_data {
            if !is_safe_single_filename(&ext_ref.location) {
                missing_or_truncated = true;
                continue;
            }
            if let Some(existing_min) = unique_requirements.get_mut(&ext_ref.location) {
                *existing_min = (*existing_min).max(ext_ref.required_min_bytes);
            } else if unique_requirements.len() >= COMPANION_MAX_SHARDS {
                capped = true;
            } else {
                unique_requirements.insert(ext_ref.location.clone(), ext_ref.required_min_bytes);
            }
        }
        if capped {
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                format!(
                    "ONNX external_data references more than {COMPANION_MAX_SHARDS} sidecar files"
                ),
            ));
        }

        let primary_stat_opt = validated_primary_stat(target_file_bytes, target_file_stat);
        let mut verified_sidecars: Vec<(&str, CompanionFileStat)> =
            Vec::with_capacity(unique_requirements.len());
        for (loc, required_min_bytes) in &unique_requirements {
            match cache.get_or_stat_onnx_sidecar(parent_dir, slot, loc) {
                CachedSidecarLookup::Capped => {
                    sidecar_cache_capped = true;
                }
                CachedSidecarLookup::Statted(Some(stat)) => {
                    if loc != target_name {
                        consulted_files.insert(loc.clone());
                    }
                    // Any sidecar aliasing the primary `(dev, ino)` must match `primary_stat.len`
                    // and satisfy `required_min_bytes <= primary_stat.len` (rejects stale cache lengths).
                    let stale_or_short_primary_alias = primary_stat_opt.is_some_and(|primary| {
                        (stat.dev, stat.ino) == (primary.dev, primary.ino)
                            && (stat.len != primary.len || *required_min_bytes > primary.len)
                    });
                    if stat.len < *required_min_bytes || stale_or_short_primary_alias {
                        missing_or_truncated = true;
                    } else {
                        verified_sidecars.push((loc.as_str(), stat));
                    }
                }
                CachedSidecarLookup::Statted(None) => {
                    missing_or_truncated = true;
                }
            }
        }

        if sidecar_cache_capped {
            outcome.partial = true;
            model.package_bytes = None;
            model.sources.remove("package_bytes");
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                "directory ONNX sidecar stat cache reached its per-directory limit; package size unverified",
            ));
        }
        if !onnx_external_data_complete {
            outcome.partial = true;
            model.package_bytes = None;
            model.sources.remove("package_bytes");
        }
        if missing_or_truncated {
            model.package_bytes = None;
            model.sources.remove("package_bytes");
            outcome.partial = true;
            outcome.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "model_external_weights_missing",
                "one or more ONNX external weight sidecar files are missing, truncated, or unsafe",
            ));
        } else if capped
            || sidecar_cache_capped
            || !onnx_external_data_complete
            || model.shard.is_some()
        {
            // Sharded ONNX sibling sidecars are unknown (ADR-004); never publish shard-only sum.
            model.package_bytes = None;
            model.sources.remove("package_bytes");
        } else if let Some(primary_stat) = primary_stat_opt {
            // Reject replacement if any sidecar referencing `target_name` disagrees with pinned primary stat ([W2-B3]).
            let primary_replaced = verified_sidecars
                .iter()
                .any(|(loc, stat)| *loc == target_name && *stat != primary_stat);
            if primary_replaced {
                model.package_bytes = None;
                model.sources.remove("package_bytes");
            } else {
                let mut seen_ids = BTreeSet::new();
                seen_ids.insert((primary_stat.dev, primary_stat.ino));
                let mut total_bytes: Option<u64> = Some(primary_stat.len);
                for (loc, stat) in &verified_sidecars {
                    if *loc == target_name {
                        continue;
                    }
                    if seen_ids.insert((stat.dev, stat.ino)) {
                        total_bytes = total_bytes.and_then(|acc| acc.checked_add(stat.len));
                    }
                }
                if let Some(sum) = total_bytes {
                    model.package_bytes = Some(sum);
                    model
                        .sources
                        .insert("package_bytes".to_owned(), ModelFactSource::SiblingConfig);
                } else {
                    model.package_bytes = None;
                    model.sources.remove("package_bytes");
                    outcome.partial = true;
                    outcome.diagnostics.push(metadata_diagnostic(
                        DiagnosticSeverity::Warning,
                        "companion_cap_exceeded",
                        "ONNX external weight byte total overflowed u64",
                    ));
                }
            }
        } else {
            // Missing or length-mismatched pinned primary stat; omit unverified package_bytes ([W2-B3]).
            model.package_bytes = None;
            model.sources.remove("package_bytes");
        }
        return;
    }

    // Sharded ONNX models without primary external_data still have unknown sibling sidecars.
    if model.format == ModelFormatKind::Onnx && model.shard.is_some() {
        model.package_bytes = None;
        model.sources.remove("package_bytes");
        return;
    }

    // Standalone complete model file: omit `package_bytes` whenever primary stat is absent or
    // mismatched, index cache was capped, OR any candidate Safetensors index was unresolved
    // (oversized, malformed, unreadable, or capped) and no independent shard verification succeeded.
    if !resolved_sharding {
        if !index_cache_capped && !index_unresolved && model.package_bytes.is_none() {
            if validated_primary_stat(target_file_bytes, target_file_stat).is_some() {
                model.package_bytes = Some(target_file_bytes);
                model
                    .sources
                    .insert("package_bytes".to_owned(), ModelFactSource::BinaryHeader);
            } else {
                model.package_bytes = None;
                model.sources.remove("package_bytes");
            }
        } else if index_cache_capped || index_unresolved {
            model.package_bytes = None;
            model.sources.remove("package_bytes");
        }
    }
}

/// Enriches `model` in place with bounded local companions, shard verification, and path hints.
///
/// Accepts mutable `model` (populated by the primary binary reader) and a
/// [`CompanionEnrichRequest`]. When `request.allow_companions` is `false`, executes zero
/// sibling opens or `stat()` checks while still extracting ancestor `models--<org>--<repo>`
/// path hints and unverified shard counts. When `allow_companions` is `true`, uses the
/// supplied [`DirCompanionCache`] (or a temporary single-call cache) to perform lock-free
/// single-flight companion parsing, lazy `tokenizer.json` fallback, and cached confined
/// root-to-leaf `openat` shard/sidecar `stat()` checks, degrading cleanly with zero direct
/// I/O if all 64 resident directory slots are simultaneously in flight ([W2-R8]). Returns
/// [`CompanionEnrichOutcome`]. Never panics.
pub(crate) fn enrich_model_with_companions(
    model: &mut ModelMetadata,
    request: &CompanionEnrichRequest<'_>,
) -> CompanionEnrichOutcome {
    if !request.allow_companions {
        return enrich_without_companions(model, request);
    }

    let Some(parent_dir) = request
        .target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    else {
        return enrich_without_companions(model, request);
    };

    let dir_key = lexical_dir_key(parent_dir);
    let local_cache;
    let cache = match request.cache {
        Some(shared) => shared,
        None => {
            local_cache = DirCompanionCache::new();
            &local_cache
        }
    };

    let slot = match cache.get_or_insert_slot(dir_key) {
        CacheSlotLookup::Slot(slot) => slot,
        CacheSlotLookup::Capped => {
            let mut degraded = enrich_without_companions(model, request);
            degraded.partial = true;
            degraded.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                "directory companion cache reached its active directory limit; sibling enrichment skipped",
            ));
            return degraded;
        }
    };
    let facts = match cache.get_or_load_dir_facts(parent_dir, &slot) {
        CachedDirFactsLookup::Loaded(facts) => facts,
        CachedDirFactsLookup::Capped => {
            let mut degraded = enrich_without_companions(model, request);
            degraded.partial = true;
            degraded.diagnostics.push(metadata_diagnostic(
                DiagnosticSeverity::Warning,
                "companion_cap_exceeded",
                "directory companion cache byte budget saturated; sibling enrichment skipped",
            ));
            return degraded;
        }
    };

    let mut outcome = CompanionEnrichOutcome::default();
    let mut consulted_files: BTreeSet<String> = model.companion_files.iter().cloned().collect();

    apply_dir_companion_facts(model, &facts, &mut consulted_files, &mut outcome);

    // Strictly lazy `tokenizer.json` fallback: NEVER open if `vocab_size` is already known!
    if model.vocab_size.is_none() {
        match cache.get_or_load_tokenizer_fallback(parent_dir, &slot) {
            CachedTokenizerLookup::Loaded(tok_fallback) => {
                if tok_fallback.consulted {
                    consulted_files.insert("tokenizer.json".to_owned());
                }
                outcome
                    .diagnostics
                    .extend(tok_fallback.diagnostics.iter().cloned());
                outcome.partial |= tok_fallback.partial;
                if let Some(vocab) = tok_fallback.vocab_size {
                    set_field_if_stronger(
                        &mut model.vocab_size,
                        &mut model.sources,
                        "vocab_size",
                        vocab,
                        ModelFactSource::SiblingConfig,
                    );
                }
            }
            CachedTokenizerLookup::Capped => {
                outcome.partial = true;
                outcome.diagnostics.push(metadata_diagnostic(
                    DiagnosticSeverity::Warning,
                    "companion_cap_exceeded",
                    "directory companion cache byte budget saturated; tokenizer fallback skipped",
                ));
            }
        }
    }

    let target_name = request
        .target_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();

    resolve_shards_and_package_bytes(
        model,
        parent_dir,
        target_name,
        request.target_file_bytes,
        request.target_file_stat,
        &request.onnx_external_data,
        request.onnx_external_data_complete,
        cache,
        &slot,
        &mut consulted_files,
        &mut outcome,
    );

    model.companion_files = consulted_files.into_iter().collect();
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Cursor;
    use std::sync::Barrier;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Creates a unique temporary directory under canonicalized `std::env::temp_dir()` for isolated unit tests.
    ///
    /// Accepts a descriptive `prefix`. Canonicalizes the base temp directory so macOS
    /// `/var -> /private/var` symlinks never cause root-to-leaf no-follow companion rejection.
    /// Returns the created [`PathBuf`]. Panics only if directory creation fails.
    fn make_temp_dir(prefix: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = fs::canonicalize(std::env::temp_dir()).unwrap_or_else(|_| std::env::temp_dir());
        let dir = base.join(format!(
            "glassbox_companions_{prefix}_{}_{}_{}",
            std::process::id(),
            nanos,
            id
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    /// Removes a temporary test directory tree cleanly without panicking.
    ///
    /// Accepts `dir`. Best-effort cleanup for unit test isolation.
    fn remove_temp_dir(dir: &Path) {
        let _ = fs::remove_dir_all(dir);
    }

    /// Captures the pinned [`CompanionFileStat`] (`len`, `dev`, `ino`) of a test primary file.
    ///
    /// Accepts `path`. Follows leaf symlinks to the resolved regular blob (matching an already-pinned
    /// primary descriptor). Returns `Some(CompanionFileStat)` or `None` on I/O error.
    fn primary_file_stat(path: &Path) -> Option<CompanionFileStat> {
        let meta = fs::metadata(path).ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Some(CompanionFileStat {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(not(unix))]
        {
            Some(CompanionFileStat {
                len: meta.len(),
                dev: 0,
                ino: 0,
            })
        }
    }

    /// Read adapter tracking the exact number of bytes read from an underlying byte slice.
    struct TrackedReader<'a> {
        cursor: Cursor<&'a [u8]>,
        bytes_read: usize,
    }

    impl<'a> TrackedReader<'a> {
        /// Wraps `bytes` in a fresh [`TrackedReader`] starting at zero bytes read.
        ///
        /// Accepts `bytes`. Returns [`TrackedReader`]. Cannot fail.
        fn new(bytes: &'a [u8]) -> Self {
            Self {
                cursor: Cursor::new(bytes),
                bytes_read: 0,
            }
        }
    }

    impl Read for TrackedReader<'_> {
        /// Reads into `buf` and increments `self.bytes_read` by exact bytes delivered.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.cursor.read(buf)?;
            self.bytes_read += n;
            Ok(n)
        }
    }

    #[test]
    fn dir_companion_cache_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DirCompanionCache>();
    }

    #[test]
    fn readme_frontmatter_stops_at_closing_fence_with_zero_body_read_ahead() {
        let sentinel = "SENTINEL_PROSE_SECRET_NEVER_READ_OR_EMITTED_987654";
        let content = format!(
            "---\nlicense: apache-2.0\nbase_model:\n  - https://huggingface.co/Qwen/Qwen3-8B/tree/main\n  - ignored/second\npipeline_tag: image-text-to-text\ntags:\n  - reasoning\n  - tool-use\n---\n{sentinel}\n"
        );
        let fence_end = content.find(sentinel).expect("sentinel offset");
        let mut reader = TrackedReader::new(content.as_bytes());
        let scan = scan_readme_frontmatter_unbuffered(&mut reader);
        assert_eq!(
            reader.bytes_read, fence_end,
            "scanner must stop at the exact closing fence newline with zero body read-ahead"
        );
        let FrontmatterScan::Fenced(yaml_bytes) = scan else {
            panic!("expected Fenced scan result");
        };
        let yaml_text = std::str::from_utf8(&yaml_bytes).expect("utf8");
        assert!(
            !yaml_text.contains(sentinel),
            "sentinel prose must never enter YAML buffer"
        );

        let parsed = parse_readme_frontmatter_yaml(&yaml_bytes).expect("valid yaml");
        assert_eq!(parsed.license.as_deref(), Some("apache-2.0"));
        assert_eq!(parsed.base_model.as_deref(), Some("Qwen/Qwen3-8B"));
        assert_eq!(parsed.pipeline_tag.as_deref(), Some("image-text-to-text"));
        assert_eq!(parsed.tags, vec!["reasoning", "tool-use"]);

        // Also test full enrichment end-to-end ensures sentinel is never emitted anywhere.
        let dir = make_temp_dir("readme_sentinel");
        let model_path = dir.join("model.safetensors");
        fs::write(&model_path, b"dummy").expect("write model");
        fs::write(dir.join("README.md"), content.as_bytes()).expect("write readme");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &model_path,
                target_file_bytes: 5,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(model.license.as_deref(), Some("apache-2.0"));
        assert_eq!(model.base_model.as_deref(), Some("Qwen/Qwen3-8B"));
        assert_eq!(model.task.as_deref(), Some("text_generation"));
        assert_eq!(
            model.modalities,
            Some(ModelModalities {
                inputs: vec!["image".to_owned(), "text".to_owned()],
                outputs: vec!["text".to_owned()],
            })
        );
        assert_eq!(
            model.capabilities,
            vec!["reasoning".to_owned(), "tool_use".to_owned()]
        );
        let json = serde_json::to_string(&model).expect("serialize");
        assert!(!json.contains(sentinel));
        remove_temp_dir(&dir);
    }

    #[test]
    fn readme_without_frontmatter_aborts_at_four_bytes() {
        let content = b"# Plain Model Card\nNo YAML frontmatter here at all.\n";
        let mut reader = TrackedReader::new(content);
        let scan = scan_readme_frontmatter_unbuffered(&mut reader);
        assert_eq!(scan, FrontmatterScan::Absent);
        assert_eq!(
            reader.bytes_read, 4,
            "frontmatter-less README.md must abort after reading exactly 4 bytes"
        );
    }

    #[test]
    fn readme_unclosed_frontmatter_over_64kib_emits_cap_exceeded() {
        let dir = make_temp_dir("readme_cap");
        let model_path = dir.join("model.safetensors");
        fs::write(&model_path, b"1234").expect("write model");
        let mut huge = String::from("---\nlicense: mit\n");
        while huge.len() < (COMPANION_README_MAX_BYTES as usize) + 1024 {
            huge.push_str("# padding line without closing fence\n");
        }
        fs::write(dir.join("README.md"), huge.as_bytes()).expect("write readme");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &model_path,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(outcome.partial);
        assert!(outcome.diagnostics.iter().any(
            |d| d.code == "companion_cap_exceeded" && d.severity == DiagnosticSeverity::Warning
        ));
        assert!(model.license.is_none());
        remove_temp_dir(&dir);
    }

    #[test]
    fn concurrent_16_thread_dir_companion_cache_parses_and_stats_once() {
        let dir = make_temp_dir("concurrent_16");
        let shard_count = 16usize;
        let mut weight_entries = Vec::new();
        let mut expected_total_bytes = 0u64;

        for i in 1..=shard_count {
            let name = format!("model-{i:05}-of-{shard_count:05}.safetensors");
            let payload = vec![b'x'; 100 + i];
            expected_total_bytes += payload.len() as u64;
            fs::write(dir.join(&name), &payload).expect("write shard");
            weight_entries.push(format!("\"layer.{i}.weight\": \"{name}\""));
        }
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(
                "{{\"metadata\":{{\"total_size\":{expected_total_bytes}}},\"weight_map\":{{{}}}}}",
                weight_entries.join(",")
            ),
        )
        .expect("write index");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936,"max_position_embeddings":32768}"#,
        )
        .expect("write config");
        fs::write(
            dir.join("README.md"),
            "---\nlicense: apache-2.0\npipeline_tag: text-generation\n---\nBody text.\n",
        )
        .expect("write readme");

        let cache = Arc::new(DirCompanionCache::new());
        let barrier = Arc::new(Barrier::new(shard_count));
        let mut handles = Vec::new();

        for i in 1..=shard_count {
            let dir_clone = dir.clone();
            let cache_clone = Arc::clone(&cache);
            let barrier_clone = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let name = format!("model-{i:05}-of-{shard_count:05}.safetensors");
                let path = dir_clone.join(&name);
                let len = (100 + i) as u64;
                let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
                barrier_clone.wait();
                let outcome = enrich_model_with_companions(
                    &mut model,
                    &CompanionEnrichRequest {
                        target_path: &path,
                        target_file_bytes: len,
                        target_file_stat: primary_file_stat(&path),
                        allow_companions: true,
                        cache: Some(&cache_clone),
                        onnx_external_data: Vec::new(),
                        onnx_external_data_complete: true,
                    },
                );
                (i as u32, model, outcome)
            }));
        }

        for handle in handles {
            let (expected_idx, model, outcome) = handle.join().expect("join thread");
            assert!(
                !outcome.partial,
                "unexpected partial: {:?}",
                outcome.diagnostics
            );
            assert_eq!(model.architecture.as_deref(), Some("qwen3"));
            assert_eq!(model.vocab_size, Some(151_936));
            assert_eq!(model.context_length, Some(32_768));
            assert_eq!(model.license.as_deref(), Some("apache-2.0"));
            assert_eq!(
                model.shard,
                Some(ModelShard {
                    index: expected_idx,
                    count: shard_count as u32,
                    complete: true,
                })
            );
            assert_eq!(model.package_bytes, Some(expected_total_bytes));
            assert_eq!(
                model.companion_files,
                vec![
                    "README.md".to_owned(),
                    "config.json".to_owned(),
                    "model.safetensors.index.json".to_owned(),
                ]
            );
        }

        assert_eq!(
            cache.cache_hits(),
            15,
            "16 concurrent workers in 1 directory must record exactly 15 directory cache hits"
        );
        assert_eq!(
            cache.companion_files_opened(),
            3,
            "config.json, README.md, and model.safetensors.index.json must each open exactly once"
        );
        assert_eq!(
            cache.shard_stat_checks(),
            shard_count as u64,
            "16 shards must be stat()-checked exactly once total across all 16 threads"
        );
        assert_eq!(cache.shard_cache_hits(), 15);
        remove_temp_dir(&dir);
    }

    #[test]
    fn dir_companion_cache_enforces_lru_capacity_cap() {
        let cache = DirCompanionCache::with_capacity(4);
        let mut dirs = Vec::new();
        for i in 0..8 {
            let dir = make_temp_dir(&format!("lru_{i}"));
            let slot = cache.get_or_insert_slot(dir.clone());
            drop(slot);
            dirs.push(dir);
        }
        assert!(cache.len() <= 4, "cache len {} exceeded max 4", cache.len());
        for dir in dirs {
            remove_temp_dir(&dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn hf_snapshot_symlink_companions_resolve_while_cross_dir_and_two_hop_xet_reject() {
        use std::os::unix::fs::symlink;

        let root = make_temp_dir("hf_symlinks");
        let repo_root = root.join("models--AcmeOrg--Qwen3-Test");
        let blobs = repo_root.join("blobs");
        let snap = repo_root.join("snapshots").join("rev012345");
        let xet_dir = root.join("xet");
        let outside_dir = root.join("outside");
        fs::create_dir_all(&blobs).expect("create blobs");
        fs::create_dir_all(&snap).expect("create snapshots");
        fs::create_dir_all(&xet_dir).expect("create xet");
        fs::create_dir_all(&outside_dir).expect("create outside");

        // Valid 1-hop HF snapshot blobs
        fs::write(
            blobs.join("blob_cfg"),
            r#"{"model_type":"qwen3","vocab_size":32000,"_name_or_path":"AcmeOrg/Qwen3-Test"}"#,
        )
        .expect("write blob_cfg");
        fs::write(
            blobs.join("blob_readme"),
            "---\nlicense: mit\npipeline_tag: text-generation\n---\nbody\n",
        )
        .expect("write blob_readme");
        fs::write(blobs.join("blob_s1"), b"shard-one-bytes").expect("write s1");
        fs::write(blobs.join("blob_s2"), b"shard-two-bytes-longer").expect("write s2");
        fs::write(
            blobs.join("blob_idx"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .expect("write idx");

        // 2-hop Xet symlink inside blobs/ -> must be REJECTED!
        fs::write(
            xet_dir.join("xet_adapter"),
            r#"{"base_model_name_or_path":"bad/xet"}"#,
        )
        .expect("write xet");
        symlink("../../../xet/xet_adapter", blobs.join("blob_xet")).expect("xet hop 2");

        // Cross-directory escape symlink -> must be REJECTED!
        fs::write(
            outside_dir.join("escape_tok.json"),
            r#"{"model_max_length":99999}"#,
        )
        .expect("write outside");

        symlink("../../blobs/blob_cfg", snap.join("config.json")).expect("link cfg");
        symlink("../../blobs/blob_readme", snap.join("README.md")).expect("link readme");
        symlink(
            "../../blobs/blob_idx",
            snap.join("model.safetensors.index.json"),
        )
        .expect("link idx");
        symlink(
            "../../blobs/blob_s1",
            snap.join("model-00001-of-00002.safetensors"),
        )
        .expect("link s1");
        symlink(
            "../../blobs/blob_s2",
            snap.join("model-00002-of-00002.safetensors"),
        )
        .expect("link s2");
        symlink("../../blobs/blob_xet", snap.join("adapter_config.json")).expect("link xet");
        symlink(
            "../../../outside/escape_tok.json",
            snap.join("tokenizer_config.json"),
        )
        .expect("link outside");

        let target = snap.join("model-00001-of-00002.safetensors");
        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 15,
                target_file_stat: primary_file_stat(&target),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(
            !outcome.partial,
            "unexpected diagnostics: {:?}",
            outcome.diagnostics
        );
        assert_eq!(model.architecture.as_deref(), Some("qwen3"));
        assert_eq!(model.vocab_size, Some(32_000));
        assert_eq!(model.license.as_deref(), Some("mit"));
        assert_eq!(
            model.huggingface_repo.as_deref(),
            Some("https://huggingface.co/AcmeOrg/Qwen3-Test")
        );
        assert_eq!(
            model.sources.get("huggingface_repo"),
            Some(&ModelFactSource::SiblingConfig)
        );
        assert_eq!(
            model.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: true,
            })
        );
        assert_eq!(model.package_bytes, Some(15 + 22));
        // Neither the 2-hop Xet adapter_config.json nor the cross-dir tokenizer_config.json was read!
        assert!(model.base_model.is_none());
        assert!(model.context_length.is_none());
        assert!(
            !model
                .companion_files
                .contains(&"adapter_config.json".to_owned())
        );
        assert!(
            !model
                .companion_files
                .contains(&"tokenizer_config.json".to_owned())
        );
        assert_eq!(
            model.companion_files,
            vec![
                "README.md".to_owned(),
                "config.json".to_owned(),
                "model.safetensors.index.json".to_owned(),
            ]
        );

        remove_temp_dir(&root);
    }

    #[test]
    fn zero_dom_index_json_streams_1200_entries_to_3_unique_shards_and_skips_lazy_tokenizer() {
        let dir = make_temp_dir("zero_dom_index");
        for i in 1..=3 {
            fs::write(
                dir.join(format!("model-0000{i}-of-00003.safetensors")),
                vec![b'a'; 1000 * i],
            )
            .expect("write shard");
        }
        let mut entries = Vec::with_capacity(1200);
        for t in 0..1200 {
            let shard_idx = (t % 3) + 1;
            entries.push(format!(
                "\"model.layers.{t}.self_attn.q_proj.weight\":\"model-0000{shard_idx}-of-00003.safetensors\""
            ));
        }
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(
                "{{\"metadata\":{{\"total_size\":\"6000\"}},\"weight_map\":{{{}}}}}",
                entries.join(",")
            ),
        )
        .expect("write big index");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"llama","vocab_size":128256,"_name_or_path":"checkpoints/foo"}"#,
        )
        .expect("write config");
        // Write intentionally broken tokenizer.json: MUST NOT be opened because config.json set vocab_size!
        fs::write(dir.join("tokenizer.json"), b"{not valid json!!!").expect("write bad tok");

        let cache = DirCompanionCache::new();
        let target = dir.join("model-00002-of-00003.safetensors");
        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 2000,
                target_file_stat: primary_file_stat(&target),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(
            !outcome.partial,
            "lazy tokenizer.json should never have been opened"
        );
        assert_eq!(model.vocab_size, Some(128_256));
        assert!(
            model.huggingface_repo.is_none(),
            "uncorroborated relative _name_or_path 'checkpoints/foo' must be ignored"
        );
        assert_eq!(
            model.shard,
            Some(ModelShard {
                index: 2,
                count: 3,
                complete: true,
            })
        );
        assert_eq!(model.package_bytes, Some(6000));
        assert!(!model.companion_files.contains(&"tokenizer.json".to_owned()));
        assert_eq!(cache.companion_files_opened(), 2); // config.json + model.safetensors.index.json

        // Now verify lazy tokenizer.json IS consulted when vocab_size is absent everywhere else!
        let dir2 = make_temp_dir("lazy_tokenizer_used");
        let target2 = dir2.join("model.safetensors");
        fs::write(&target2, b"12345").expect("write model2");
        fs::write(
            dir2.join("tokenizer.json"),
            r#"{"version":"1.0","model":{"type":"BPE","vocab":{"<a>":0,"<b>":1,"<c>":2,"<d>":3}}}"#,
        )
        .expect("write tok2");
        let mut model2 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome2 = enrich_model_with_companions(
            &mut model2,
            &CompanionEnrichRequest {
                target_path: &target2,
                target_file_bytes: 5,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome2.partial);
        assert_eq!(model2.vocab_size, Some(4));
        assert_eq!(model2.companion_files, vec!["tokenizer.json".to_owned()]);

        // Also test Unigram array-form model.vocab in tokenizer.json.
        let dir3 = make_temp_dir("lazy_tokenizer_unigram");
        let target3 = dir3.join("model.safetensors");
        fs::write(&target3, b"12345").expect("write model3");
        fs::write(
            dir3.join("tokenizer.json"),
            r#"{"model":{"type":"Unigram","vocab":[["<unk>",0.0],["a",-1.0],["b",-2.0]]}}"#,
        )
        .expect("write tok3");
        let mut model3 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome3 = enrich_model_with_companions(
            &mut model3,
            &CompanionEnrichRequest {
                target_path: &target3,
                target_file_bytes: 5,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome3.partial);
        assert_eq!(model3.vocab_size, Some(3));

        remove_temp_dir(&dir);
        remove_temp_dir(&dir2);
        remove_temp_dir(&dir3);
    }

    #[test]
    fn malformed_config_and_broken_readme_emit_warnings_while_preserving_valid_fields() {
        let dir = make_temp_dir("malformed_companions");
        let target = dir.join("model.safetensors");
        fs::write(&target, b"123456").expect("write model");
        fs::write(dir.join("config.json"), b"{\"model_type\": \"broken").expect("bad config");
        fs::write(
            dir.join("README.md"),
            "---\nlicense: &anchor mit\nbase_model: *anchor\n---\nbody\n",
        )
        .expect("anchor readme");
        fs::write(
            dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","base_model_name_or_path":"https://huggingface.co/meta-llama/Llama-3.1-8B"}"#,
        )
        .expect("valid adapter");
        fs::write(dir.join("LICENSE"), b"Apache License 2.0").expect("license file");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        model.architecture = Some("llama".to_owned());
        model
            .sources
            .insert("architecture".to_owned(), ModelFactSource::BinaryHeader);

        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 6,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(outcome.partial);
        let parse_warnings = outcome
            .diagnostics
            .iter()
            .filter(|d| {
                d.code == "companion_parse_failed" && d.severity == DiagnosticSeverity::Warning
            })
            .count();
        assert_eq!(
            parse_warnings, 2,
            "both malformed config.json and YAML-anchor README.md must warn: {:?}",
            outcome.diagnostics
        );
        // Valid fields from binary header, adapter_config.json, and LICENSE fallback are preserved!
        assert_eq!(model.architecture.as_deref(), Some("llama"));
        assert_eq!(model.task.as_deref(), Some("adapter"));
        assert_eq!(model.capabilities, vec!["lora_adapter".to_owned()]);
        assert_eq!(model.base_model.as_deref(), Some("meta-llama/Llama-3.1-8B"));
        assert_eq!(model.license.as_deref(), Some("present"));
        remove_temp_dir(&dir);
    }

    #[test]
    fn allow_companions_false_performs_zero_sibling_io_and_keeps_path_hint() {
        let root = make_temp_dir("no_companions");
        let snap = root
            .join("models--Qwen--Qwen3-8B")
            .join("snapshots")
            .join("main");
        fs::create_dir_all(&snap).expect("create snap");
        let target = snap.join("model-00001-of-00004.safetensors");
        fs::write(&target, b"weights").expect("write shard 1");
        fs::write(
            snap.join("config.json"),
            r#"{"model_type":"qwen3","vocab_size":151936}"#,
        )
        .expect("write config");
        fs::write(
            snap.join("README.md"),
            "---\nlicense: apache-2.0\n---\nbody\n",
        )
        .expect("write readme");

        let cache = DirCompanionCache::new();
        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 7,
                target_file_stat: None,
                allow_companions: false,
                cache: Some(&cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(cache.companion_files_opened(), 0);
        assert_eq!(cache.shard_stat_checks(), 0);
        assert_eq!(cache.cache_hits(), 0);
        assert!(model.companion_files.is_empty());
        assert!(model.architecture.is_none());
        assert!(model.license.is_none());
        assert_eq!(
            model.huggingface_repo.as_deref(),
            Some("https://huggingface.co/Qwen/Qwen3-8B")
        );
        assert_eq!(
            model.sources.get("huggingface_repo"),
            Some(&ModelFactSource::PathHint)
        );
        assert_eq!(
            model.shard,
            Some(ModelShard {
                index: 1,
                count: 4,
                complete: false,
            })
        );
        assert!(
            model.package_bytes.is_none(),
            "unverified multi-file package_bytes must be omitted under --no-companions"
        );
        remove_temp_dir(&root);
    }

    #[test]
    fn hf_url_normalization_and_gguf_shard_conflict_diagnostic() {
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/Qwen/Qwen3-8B.git"),
            Some(("Qwen".to_owned(), "Qwen3-8B".to_owned()))
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/Qwen/Qwen3-8B/tree/main"),
            Some(("Qwen".to_owned(), "Qwen3-8B".to_owned()))
        );
        assert_eq!(parse_hf_repo_url("https://example.com/Qwen/Qwen3-8B"), None);
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/datasets/a/b"),
            None
        );
        assert_eq!(parse_hf_repo_url("https://huggingface.co/single-seg"), None);

        // Test GGUF header-vs.-filename shard conflict and incomplete shard warning.
        let dir = make_temp_dir("gguf_conflict");
        let target = dir.join("model-00001-of-00003.gguf");
        fs::write(&target, b"GGUF").expect("write gguf");
        let mut model = ModelMetadata::new(ModelFormatKind::Gguf);
        model.shard = Some(ModelShard {
            index: 1,
            count: 2,
            complete: false,
        });
        model
            .sources
            .insert("shard".to_owned(), ModelFactSource::BinaryHeader);

        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(outcome.partial);
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "model_shard_mismatch")
        );
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "model_shard_incomplete")
        );
        assert_eq!(
            model.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: false,
            })
        );
        assert!(model.package_bytes.is_none());
        remove_temp_dir(&dir);
    }

    #[test]
    fn readme_crlf_and_ellipsis_closing_fence_reads_zero_body_bytes() {
        let sentinel = "CRLF_BODY_SENTINEL_MUST_NOT_BE_READ";
        let content = format!("---\r\nlicense: mit\r\n...\r\n{sentinel}\r\n");
        let fence_end = content.find(sentinel).expect("sentinel offset");
        let mut reader = TrackedReader::new(content.as_bytes());
        let scan = scan_readme_frontmatter_unbuffered(&mut reader);
        assert_eq!(reader.bytes_read, fence_end);
        let FrontmatterScan::Fenced(yaml_bytes) = scan else {
            panic!("expected Fenced");
        };
        let parsed = parse_readme_frontmatter_yaml(&yaml_bytes).expect("parse yaml");
        assert_eq!(parsed.license.as_deref(), Some("mit"));
    }

    #[test]
    fn diffusers_quant_config_multimodal_and_binary_header_precedence() {
        let dir = make_temp_dir("precedence_and_quant");
        let target = dir.join("model.safetensors");
        fs::write(&target, b"12345678").expect("write model");
        fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "qwen2_vl",
                "architectures": ["Qwen2VLForConditionalGeneration"],
                "vocab_size": 152064,
                "max_position_embeddings": 32768,
                "text_config": {"vocab_size": 152064},
                "vision_config": {"depth": 32},
                "audio_config": {"d_model": 768},
                "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}
            }"#,
        )
        .expect("write config");
        fs::write(
            dir.join("model_index.json"),
            r#"{"_class_name":"StableDiffusionXLPipeline"}"#,
        )
        .expect("write model_index");
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"model_max_length": 1e30, "chat_template": "{% if tools %}<tool_call>{% endif %}"}"#,
        )
        .expect("write tok_cfg");

        // BinaryHeader architecture & context_length must win over config.json.
        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        model.architecture = Some("binary_arch".to_owned());
        model.context_length = Some(65_536);
        model
            .sources
            .insert("architecture".to_owned(), ModelFactSource::BinaryHeader);
        model
            .sources
            .insert("context_length".to_owned(), ModelFactSource::BinaryHeader);

        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 8,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(model.architecture.as_deref(), Some("binary_arch"));
        assert_eq!(model.context_length, Some(65_536));
        assert_eq!(model.quantization.as_deref(), Some("AWQ_INT4"));
        assert_eq!(
            outcome.quantization_hint,
            Some(QuantizationHint {
                quant_method: Some("awq".to_owned()),
                bits: Some(4),
                fmt: None,
                group_size: Some(128),
            })
        );
        assert_eq!(
            model.capabilities,
            vec!["quantized".to_owned(), "tool_use".to_owned()]
        );
        assert_eq!(
            model.modalities,
            Some(ModelModalities {
                inputs: vec!["audio".to_owned(), "image".to_owned(), "text".to_owned()],
                outputs: vec!["image".to_owned(), "text".to_owned()],
            })
        );
        remove_temp_dir(&dir);
    }

    #[test]
    fn onnx_external_data_valid_missing_truncated_incomplete_and_overflow() {
        let dir = make_temp_dir("onnx_ext");
        let target = dir.join("model.onnx");
        fs::write(&target, b"onnx-graph").expect("write onnx");
        fs::write(dir.join("model.onnx_data"), vec![0u8; 500]).expect("write onnx_data");

        // 1. Valid sidecar satisfying required_min_bytes (cached across 2 requests).
        let cache = DirCompanionCache::new();
        let mut model = ModelMetadata::new(ModelFormatKind::Onnx);
        let ok_outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 10,
                target_file_stat: primary_file_stat(&target),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "model.onnx_data".to_owned(),
                    required_min_bytes: 500,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(!ok_outcome.partial);
        assert_eq!(model.package_bytes, Some(510));
        assert_eq!(model.companion_files, vec!["model.onnx_data".to_owned()]);
        // Only the external sidecar (`model.onnx_data`) is statted; primary uses pinned target_file_stat!
        assert_eq!(cache.shard_stat_checks(), 1);

        // Second request reuses cached sidecar stat() without re-statting.
        let mut model_cached = ModelMetadata::new(ModelFormatKind::Onnx);
        let cached_outcome = enrich_model_with_companions(
            &mut model_cached,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 10,
                target_file_stat: primary_file_stat(&target),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "model.onnx_data".to_owned(),
                    required_min_bytes: 500,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(!cached_outcome.partial);
        assert_eq!(model_cached.package_bytes, Some(510));
        assert_eq!(cache.shard_stat_checks(), 1);
        assert_eq!(cache.shard_cache_hits(), 1);

        // 2. Truncated sidecar (actual_size 500 < required_min_bytes 501) -> partial + missing + None package_bytes ([W2-B13]).
        let mut model_trunc = ModelMetadata::new(ModelFormatKind::Onnx);
        let trunc_outcome = enrich_model_with_companions(
            &mut model_trunc,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 10,
                target_file_stat: None,
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "model.onnx_data".to_owned(),
                    required_min_bytes: 501,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(trunc_outcome.partial);
        assert!(model_trunc.package_bytes.is_none());
        assert!(
            trunc_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "model_external_weights_missing")
        );

        // 3. Incomplete external_data enumeration (onnx_external_data_complete == false) -> partial + None package_bytes ([W2-B13]).
        let mut model_inc = ModelMetadata::new(ModelFormatKind::Onnx);
        let inc_outcome = enrich_model_with_companions(
            &mut model_inc,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 10,
                target_file_stat: None,
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "model.onnx_data".to_owned(),
                    required_min_bytes: 100,
                }],
                onnx_external_data_complete: false,
            },
        );
        assert!(inc_outcome.partial);
        assert!(model_inc.package_bytes.is_none());

        // 4. Checked u64 overflow omits package_bytes and warns ([W2-B13]).
        let mut model_ovf = ModelMetadata::new(ModelFormatKind::Onnx);
        let ovf_outcome = enrich_model_with_companions(
            &mut model_ovf,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: u64::MAX - 10,
                target_file_stat: Some(CompanionFileStat {
                    len: u64::MAX - 10,
                    dev: 0,
                    ino: u64::MAX,
                }),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "model.onnx_data".to_owned(),
                    required_min_bytes: 500,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(ovf_outcome.partial);
        assert!(model_ovf.package_bytes.is_none());
        assert!(
            ovf_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );

        // 5. Traversal path in external_data must be rejected with model_external_weights_missing.
        let mut model_bad = ModelMetadata::new(ModelFormatKind::Onnx);
        let bad_outcome = enrich_model_with_companions(
            &mut model_bad,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 10,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "../escape.onnx_data".to_owned(),
                    required_min_bytes: 1,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(bad_outcome.partial);
        assert!(model_bad.package_bytes.is_none());
        assert!(
            bad_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "model_external_weights_missing")
        );
        remove_temp_dir(&dir);
    }

    #[test]
    fn oversized_json_and_unsafe_weight_map_entry_emit_typed_warnings() {
        let dir = make_temp_dir("cap_and_unsafe_index");
        let target = dir.join("model-00001-of-00002.safetensors");
        fs::write(&target, b"1234").expect("write shard1");
        fs::write(dir.join("model-00002-of-00002.safetensors"), b"5678").expect("write shard2");
        // Oversized config.json (> 4 MiB)
        let mut oversized = vec![b' '; (COMPANION_JSON_MAX_BYTES as usize) + 16];
        oversized[0] = b'{';
        let last = oversized.len() - 1;
        oversized[last] = b'}';
        fs::write(dir.join("config.json"), &oversized).expect("write huge config");
        // Unsafe traversal entry in weight_map
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"../escape.safetensors","c":"model-00002-of-00002.safetensors"}}"#,
        )
        .expect("write unsafe index");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(outcome.partial);
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_parse_failed")
        );
        assert_eq!(model.shard.as_ref().map(|s| s.complete), Some(false));
        assert!(model.package_bytes.is_none());
        remove_temp_dir(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn same_dir_relative_symlink_accepted_while_absolute_dir_and_non_hf_blobs_rejected() {
        use std::os::unix::fs::symlink;

        let root = make_temp_dir("symlink_matrix");
        let non_hf_snap = root.join("regular_repo").join("snapshots").join("rev1");
        let non_hf_blobs = root.join("regular_repo").join("blobs");
        let subdir = non_hf_snap.join("subdir");
        fs::create_dir_all(&non_hf_snap).expect("create snap");
        fs::create_dir_all(&non_hf_blobs).expect("create blobs");
        fs::create_dir_all(&subdir).expect("create subdir");

        let target = non_hf_snap.join("model.safetensors");
        fs::write(&target, b"12345").expect("write model");
        // Valid same-dir single-component relative symlink -> ACCEPTED.
        fs::write(
            non_hf_snap.join("real_cfg.json"),
            r#"{"model_type":"gemma3"}"#,
        )
        .expect("write real_cfg");
        symlink("real_cfg.json", non_hf_snap.join("config.json")).expect("link same dir");

        // Non-HF `../../blobs/` symlink -> REJECTED because parent is not `models--<org>--<repo>/snapshots/<rev>`.
        fs::write(
            non_hf_blobs.join("blob_readme"),
            "---\nlicense: mit\n---\nbody\n",
        )
        .expect("write non-hf blob");
        symlink("../../blobs/blob_readme", non_hf_snap.join("README.md"))
            .expect("link non-hf blob");

        // Absolute symlink -> REJECTED.
        let abs_adapter = root.join("abs_adapter.json");
        fs::write(&abs_adapter, r#"{"base_model_name_or_path":"abs/model"}"#).expect("write abs");
        symlink(&abs_adapter, non_hf_snap.join("adapter_config.json")).expect("link abs");

        // Directory symlink -> REJECTED.
        symlink("subdir", non_hf_snap.join("model_index.json")).expect("link dir");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 5,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(model.architecture.as_deref(), Some("gemma3"));
        assert!(model.license.is_none());
        assert!(model.base_model.is_none());
        assert_eq!(model.companion_files, vec!["config.json".to_owned()]);
        remove_temp_dir(&root);
    }

    #[test]
    fn canonical_filename_fallback_verifies_complete_and_incomplete_shards() {
        let dir = make_temp_dir("step3_fallback");
        let s1 = dir.join("weights-00001-of-00002.safetensors");
        let s2 = dir.join("weights-00002-of-00002.safetensors");
        fs::write(&s1, vec![b'1'; 100]).expect("write s1");

        // Incomplete (s2 missing)
        let mut incomplete_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_inc = enrich_model_with_companions(
            &mut incomplete_model,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 100,
                target_file_stat: primary_file_stat(&s1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_inc.partial);
        assert_eq!(
            incomplete_model.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: false,
            })
        );
        assert!(incomplete_model.package_bytes.is_none());

        // Complete once s2 exists
        fs::write(&s2, vec![b'2'; 250]).expect("write s2");
        let mut complete_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_ok = enrich_model_with_companions(
            &mut complete_model,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 100,
                target_file_stat: primary_file_stat(&s1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_ok.partial);
        assert_eq!(
            complete_model.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: true,
            })
        );
        assert_eq!(complete_model.package_bytes, Some(350));
        remove_temp_dir(&dir);
    }

    #[test]
    fn multibyte_utf8_urls_and_shard_names_never_panic() {
        // [W2-B6]: multibyte UTF-8 strings around byte indices 7 and 8 must never panic.
        assert_eq!(parse_hf_repo_url("🦀🦀/repo"), None);
        assert_eq!(parse_hf_repo_url("éééééééé/repo"), None);
        assert_eq!(parse_hf_repo_url("https://héllo/repo"), None);
        assert_eq!(parse_hf_repo_url("http://🦀/org/repo"), None);
        assert_eq!(parse_hf_repo_url("https://huggingface.co/🦀/repo"), None);
        assert_eq!(
            parse_canonical_shard_filename("🦀-🦀🦀-of-00002.gguf"),
            None
        );
        assert_eq!(parse_canonical_shard_filename("a-00001-of-🦀🦀.gguf"), None);
    }

    #[test]
    fn strict_hf_url_tail_validation_and_corroborated_adapter_base_model() {
        // [W2-B7]: valid tails.
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo"),
            Some(("org".to_owned(), "repo".to_owned()))
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/"),
            Some(("org".to_owned(), "repo".to_owned()))
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo.git"),
            Some(("org".to_owned(), "repo".to_owned()))
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/tree/main"),
            Some(("org".to_owned(), "repo".to_owned()))
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/blob/main/config.json"),
            Some(("org".to_owned(), "repo".to_owned()))
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/resolve/main/model.safetensors"),
            Some(("org".to_owned(), "repo".to_owned()))
        );

        // [W2-B7]: invalid tails, queries, fragments, and `.git/...` junk must be rejected.
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/unexpected/tail"),
            None
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/tree/"),
            None
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo?download=true"),
            None
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo#readme"),
            None
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo.git/tree/main"),
            None
        );
        assert_eq!(
            parse_hf_repo_url("https://huggingface.co/org/repo/tree/../escape"),
            None
        );

        // [W2-B7]: uncorroborated adapter_config.json `base_model_name_or_path` ("checkpoints/foo") must be ignored.
        let dir = make_temp_dir("adapter_uncorroborated");
        let target = dir.join("adapter_model.safetensors");
        fs::write(&target, b"1234").expect("write adapter");
        fs::write(
            dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","base_model_name_or_path":"checkpoints/foo"}"#,
        )
        .expect("write adapter_config");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(model.task.as_deref(), Some("adapter"));
        assert_eq!(model.capabilities, vec!["lora_adapter".to_owned()]);
        assert!(
            model.base_model.is_none(),
            "uncorroborated relative adapter_config base_model_name_or_path must not be promoted"
        );

        // Corroborated by README.md explicit base_model -> accepted with SiblingConfig precedence.
        fs::write(
            dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","base_model_name_or_path":"Qwen/Qwen3-8B"}"#,
        )
        .expect("write adapter_config 2");
        fs::write(
            dir.join("README.md"),
            "---\nbase_model: Qwen/Qwen3-8B\n---\nbody\n",
        )
        .expect("write readme");
        let mut model2 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome2 = enrich_model_with_companions(
            &mut model2,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome2.partial);
        assert_eq!(model2.base_model.as_deref(), Some("Qwen/Qwen3-8B"));
        assert_eq!(
            model2.sources.get("base_model"),
            Some(&ModelFactSource::SiblingConfig)
        );
        remove_temp_dir(&dir);
    }

    #[test]
    fn active_cache_admission_hard_cap_and_oversized_shard_basename_rejected() {
        // [W2-R8]: when all `max_dirs` slots are simultaneously in flight, a new directory returns
        // `CacheSlotLookup::Capped` and degrades with ZERO direct companion/shard I/O.
        let cache = DirCompanionCache::with_capacity(4);
        let mut held_slots = Vec::new();
        for i in 0..4 {
            let CacheSlotLookup::Slot(slot) =
                cache.get_or_insert_slot(PathBuf::from(format!("/virtual/dir_{i}")))
            else {
                panic!("expected resident slot for dir_{i}");
            };
            held_slots.push(slot);
        }
        assert_eq!(cache.len(), 4);
        assert!(matches!(
            cache.get_or_insert_slot(PathBuf::from("/virtual/dir_overflow")),
            CacheSlotLookup::Capped
        ));
        assert_eq!(
            cache.len(),
            4,
            "cache map must never exceed max_dirs when all slots are in flight"
        );

        let dir_cap = make_temp_dir("active_cap_no_io");
        let target_cap = dir_cap.join("model-00001-of-00002.safetensors");
        fs::write(&target_cap, b"1234").expect("write shard");
        fs::write(dir_cap.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("write cfg");
        let mut capped_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let cap_outcome = enrich_model_with_companions(
            &mut capped_model,
            &CompanionEnrichRequest {
                target_path: &target_cap,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(cap_outcome.partial);
        assert!(
            cap_outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert_eq!(
            cache.companion_files_opened(),
            0,
            "saturated directory cache must never fall back to unshared direct companion I/O"
        );
        assert_eq!(
            cache.shard_stat_checks(),
            0,
            "saturated directory cache must never fall back to unshared direct shard stat()"
        );
        assert_eq!(capped_model.shard.as_ref().map(|s| s.complete), Some(false));
        assert!(capped_model.package_bytes.is_none());
        drop(held_slots);
        remove_temp_dir(&dir_cap);

        // [W2-B8]: shard basename > 255 bytes in index.json must be rejected.
        let dir = make_temp_dir("oversized_basename");
        let target = dir.join("model.safetensors");
        fs::write(&target, b"1234").expect("write model");
        let long_name = format!("{}.safetensors", "a".repeat(260));
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"weight_map":{{"t1":"{long_name}","t2":"model.safetensors"}}}}"#),
        )
        .expect("write index");
        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(outcome.partial);
        assert!(
            outcome
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_parse_failed")
        );
        remove_temp_dir(&dir);
    }

    #[test]
    fn parse_diagnostics_are_content_free_and_never_echo_secret_tokens() {
        // [W2-B9]: malformed tokenizer.json and README.md containing a secret sentinel must NEVER
        // echo the sentinel token in any emitted diagnostic message.
        let secret = "SECRET_TOKEN_XYZ_999";
        let dir = make_temp_dir("content_free_diags");
        let target = dir.join("model.safetensors");
        fs::write(&target, b"1234").expect("write model");
        fs::write(
            dir.join("tokenizer.json"),
            format!("{{\"model\": {{\"vocab\": {secret}}}}}"),
        )
        .expect("write malformed tokenizer");
        fs::write(
            dir.join("README.md"),
            format!("---\nlicense: [unclosed {secret}\n---\nbody\n"),
        )
        .expect("write malformed readme");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &target,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(outcome.partial);
        let parse_diags: Vec<&Diagnostic> = outcome
            .diagnostics
            .iter()
            .filter(|d| d.code == "companion_parse_failed")
            .collect();
        assert_eq!(
            parse_diags.len(),
            2,
            "expected both tokenizer.json and README.md parse diagnostics: {:?}",
            outcome.diagnostics
        );
        for diag in &outcome.diagnostics {
            assert!(
                !diag.message.contains(secret),
                "diagnostic leaked raw file content: {}",
                diag.message
            );
            assert!(
                diag.message.contains("line ") && diag.message.contains("column "),
                "expected numeric line/column diagnostic: {}",
                diag.message
            );
        }
        remove_temp_dir(&dir);
    }

    #[test]
    fn strict_hf_url_rejects_percent_encoded_traversal_and_canonicalizes_valid_urls() {
        // [W2-R7]: valid canonicalizable HF URLs.
        assert_eq!(
            canonicalize_hf_repo_url(
                "https://huggingface.co/Qwen/Qwen3-8B/resolve/main/model.gguf"
            ),
            Some("https://huggingface.co/Qwen/Qwen3-8B".to_owned())
        );
        assert_eq!(
            canonicalize_hf_repo_url("https://huggingface.co/Qwen/Qwen3-8B/tree/main"),
            Some("https://huggingface.co/Qwen/Qwen3-8B".to_owned())
        );
        assert_eq!(
            canonicalize_hf_repo_url("https://huggingface.co/Qwen/Qwen3-8B.git"),
            Some("https://huggingface.co/Qwen/Qwen3-8B".to_owned())
        );

        // [W2-R7]: percent-encoded traversal, separators, double-encoding, malformed `%`,
        // backslashes, queries, fragments, and control chars must ALL be rejected.
        let rejected = [
            "https://huggingface.co/org/repo/tree/%2e%2e",
            "https://huggingface.co/org/repo/tree/.%2e",
            "https://huggingface.co/org/repo/tree/%2e.",
            "https://huggingface.co/org/repo/tree/%2e",
            "https://huggingface.co/org/repo/blob/main/%2fsecret",
            "https://huggingface.co/org/repo/blob/main/%2Fsecret",
            "https://huggingface.co/org/repo/blob/main/%5csecret",
            "https://huggingface.co/org/repo/blob/main/%5Csecret",
            "https://huggingface.co/org/repo/blob/main/%252e%252e",
            "https://huggingface.co/org/repo/blob/main/%2",
            "https://huggingface.co/org/repo/blob/main/%ZZ",
            "https://huggingface.co/org/repo/blob/main/a%00b",
            "https://huggingface.co/org/repo/blob/main/a%20b",
            "https://huggingface.co/org/repo/blob/main\\evil",
            "https://huggingface.co/org/repo/resolve/main/model.gguf?download=true",
            "https://huggingface.co/org/repo/resolve/main/model.gguf#frag",
            "https://huggingface.co/org/repo/tree/main\nline2",
        ];
        for url in rejected {
            assert_eq!(
                canonicalize_hf_repo_url(url),
                None,
                "unsafe HF URL should have been rejected: {url:?}"
            );
        }
    }

    #[test]
    fn cache_evicts_idle_for_65th_dir_single_flight_and_submap_caps_never_bypass_to_direct_io() {
        // [W2-R8](a)(b): Fill cache to 64 idle dirs, then launch 8 concurrent callers for the
        // 65th directory; verify resident len stays <= 64 and the 65th dir executes companion
        // opens ONCE via shared single-flight (7 cache hits).
        let cache = Arc::new(DirCompanionCache::new());
        for i in 0..DIR_COMPANION_CACHE_MAX_DIRS {
            let CacheSlotLookup::Slot(slot) =
                cache.get_or_insert_slot(PathBuf::from(format!("/virtual/idle_dir_{i}")))
            else {
                panic!("expected slot {i}");
            };
            drop(slot);
        }
        assert_eq!(cache.len(), DIR_COMPANION_CACHE_MAX_DIRS);

        let dir65 = make_temp_dir("dir_65_single_flight");
        let target65 = dir65.join("model.safetensors");
        fs::write(&target65, b"1234").expect("write model65");
        fs::write(dir65.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("write cfg65");

        let workers = 8usize;
        let barrier = Arc::new(Barrier::new(workers));
        let mut handles = Vec::new();
        for _ in 0..workers {
            let cache_c = Arc::clone(&cache);
            let barrier_c = Arc::clone(&barrier);
            let target_c = target65.clone();
            handles.push(thread::spawn(move || {
                let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
                barrier_c.wait();
                let outcome = enrich_model_with_companions(
                    &mut model,
                    &CompanionEnrichRequest {
                        target_path: &target_c,
                        target_file_bytes: 4,
                        target_file_stat: None,
                        allow_companions: true,
                        cache: Some(&cache_c),
                        onnx_external_data: Vec::new(),
                        onnx_external_data_complete: true,
                    },
                );
                (model, outcome)
            }));
        }
        for handle in handles {
            let (model, outcome) = handle.join().expect("join");
            assert!(!outcome.partial);
            assert_eq!(model.architecture.as_deref(), Some("qwen3"));
        }
        assert!(
            cache.len() <= DIR_COMPANION_CACHE_MAX_DIRS,
            "resident directory count {} exceeded {}",
            cache.len(),
            DIR_COMPANION_CACHE_MAX_DIRS
        );
        assert_eq!(
            cache.companion_files_opened(),
            1,
            "65th directory must open config.json once via shared single-flight"
        );
        assert_eq!(cache.cache_hits(), (workers - 1) as u64);
        remove_temp_dir(&dir65);

        // [W2-R8](c): Full per-directory index/shard/sidecar sub-maps NEVER fall back to direct I/O
        // and accurately report capped/incomplete status.
        let sub_dir = make_temp_dir("submap_cap_no_direct_io");
        // Index & shard sub-map cap = 1 package per directory.
        let sub_cache = DirCompanionCache::with_limits(4, 1);

        // Populate index_slots(1) & shard_slots(1) via package A.
        let a1 = sub_dir.join("alpha-00001-of-00002.safetensors");
        let a2 = sub_dir.join("alpha-00002-of-00002.safetensors");
        fs::write(&a1, b"aaaa").expect("write a1");
        fs::write(&a2, b"aaaa").expect("write a2");
        fs::write(
            sub_dir.join("alpha.safetensors.index.json"),
            r#"{"weight_map":{"w1":"alpha-00001-of-00002.safetensors","w2":"alpha-00002-of-00002.safetensors"}}"#,
        )
        .expect("write alpha index");

        let mut model_a = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_a = enrich_model_with_companions(
            &mut model_a,
            &CompanionEnrichRequest {
                target_path: &a1,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&a1),
                allow_companions: true,
                cache: Some(&sub_cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_a.partial);
        assert_eq!(model_a.shard.as_ref().map(|s| s.complete), Some(true));
        assert_eq!(model_a.package_bytes, Some(8));
        let opens_after_a = sub_cache.companion_files_opened();
        let stats_after_a = sub_cache.shard_stat_checks();

        // Package B in the SAME directory hits full index_slots -> ZERO direct index open or shard stat!
        let b1 = sub_dir.join("beta-00001-of-00002.safetensors");
        let b2 = sub_dir.join("beta-00002-of-00002.safetensors");
        fs::write(&b1, b"bbbb").expect("write b1");
        fs::write(&b2, b"bbbb").expect("write b2");
        fs::write(
            sub_dir.join("beta.safetensors.index.json"),
            r#"{"weight_map":{"w1":"beta-00001-of-00002.safetensors","w2":"beta-00002-of-00002.safetensors"}}"#,
        )
        .expect("write beta index");

        let mut model_b = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_b = enrich_model_with_companions(
            &mut model_b,
            &CompanionEnrichRequest {
                target_path: &b1,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: Some(&sub_cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_b.partial);
        assert!(
            out_b
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert_eq!(model_b.shard.as_ref().map(|s| s.complete), Some(false));
        assert!(model_b.package_bytes.is_none());
        assert_eq!(
            sub_cache.companion_files_opened(),
            opens_after_a,
            "capped index_slots must not open beta.safetensors.index.json directly"
        );
        assert_eq!(
            sub_cache.shard_stat_checks(),
            stats_after_a,
            "capped index_slots must not fall back to direct shard stat()"
        );

        // Package C (GGUF pattern -> shard_slots directly) hits full shard_slots -> ZERO direct shard stat!
        let c1 = sub_dir.join("gamma-00001-of-00002.gguf");
        let c2 = sub_dir.join("gamma-00002-of-00002.gguf");
        fs::write(&c1, b"cccc").expect("write c1");
        fs::write(&c2, b"cccc").expect("write c2");
        let mut model_c = ModelMetadata::new(ModelFormatKind::Gguf);
        let out_c = enrich_model_with_companions(
            &mut model_c,
            &CompanionEnrichRequest {
                target_path: &c1,
                target_file_bytes: 4,
                target_file_stat: None,
                allow_companions: true,
                cache: Some(&sub_cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_c.partial);
        assert!(
            out_c
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert_eq!(model_c.shard.as_ref().map(|s| s.complete), Some(false));
        assert!(model_c.package_bytes.is_none());
        assert_eq!(
            sub_cache.shard_stat_checks(),
            stats_after_a,
            "capped shard_slots must not fall back to direct shard stat()"
        );

        // ONNX sidecar_slots cap = 1: first sidecar stats cleanly (primary identity supplied by caller),
        // second sidecar hits cap with ZERO direct stat!
        let onnx_path = sub_dir.join("model.onnx");
        fs::write(&onnx_path, b"onnx").expect("write onnx");
        fs::write(sub_dir.join("ext1.onnx_data"), b"1111").expect("write ext1");
        fs::write(sub_dir.join("ext2.onnx_data"), b"2222").expect("write ext2");
        let mut model_o1 = ModelMetadata::new(ModelFormatKind::Onnx);
        let out_o1 = enrich_model_with_companions(
            &mut model_o1,
            &CompanionEnrichRequest {
                target_path: &onnx_path,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&onnx_path),
                allow_companions: true,
                cache: Some(&sub_cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "ext1.onnx_data".to_owned(),
                    required_min_bytes: 4,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_o1.partial);
        assert_eq!(model_o1.package_bytes, Some(8));
        let stats_after_o1 = sub_cache.shard_stat_checks();

        let mut model_o2 = ModelMetadata::new(ModelFormatKind::Onnx);
        let out_o2 = enrich_model_with_companions(
            &mut model_o2,
            &CompanionEnrichRequest {
                target_path: &onnx_path,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&onnx_path),
                allow_companions: true,
                cache: Some(&sub_cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "ext2.onnx_data".to_owned(),
                    required_min_bytes: 4,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(out_o2.partial);
        assert!(
            out_o2
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert!(model_o2.package_bytes.is_none());
        assert_eq!(
            sub_cache.shard_stat_checks(),
            stats_after_o1,
            "capped sidecar_slots must not fall back to direct sidecar stat()"
        );
        remove_temp_dir(&sub_dir);
    }

    #[test]
    fn sharded_onnx_omits_package_bytes_while_unsharded_onnx_deduplicates_verified_sidecars() {
        // 1. Sharded ONNX with primary external sidecar: must omit `package_bytes` (sibling
        //    sidecar coverage is unknown without opening sibling headers), perform zero companion
        //    file opens, and still populate `shard` and verified primary `companion_files`.
        let dir = make_temp_dir("sharded_onnx_sidecar");
        let s1 = dir.join("model-00001-of-00002.onnx");
        let s2 = dir.join("model-00002-of-00002.onnx");
        fs::write(&s1, vec![b'1'; 100]).expect("write onnx shard 1");
        fs::write(&s2, vec![b'2'; 200]).expect("write onnx shard 2");
        fs::write(dir.join("model-00001-of-00002.onnx_data"), vec![b'w'; 500])
            .expect("write onnx sidecar");

        let cache = DirCompanionCache::new();
        let mut sharded_onnx = ModelMetadata::new(ModelFormatKind::Onnx);
        let outcome = enrich_model_with_companions(
            &mut sharded_onnx,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 100,
                target_file_stat: primary_file_stat(&s1),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "model-00001-of-00002.onnx_data".to_owned(),
                    required_min_bytes: 500,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(
            sharded_onnx.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: true,
            })
        );
        assert!(
            sharded_onnx.package_bytes.is_none(),
            "sharded ONNX must omit package_bytes because sibling shard sidecars are unknown"
        );
        assert!(!sharded_onnx.sources.contains_key("package_bytes"));
        assert_eq!(
            sharded_onnx.companion_files,
            vec!["model-00001-of-00002.onnx_data".to_owned()]
        );
        assert_eq!(
            cache.companion_files_opened(),
            0,
            "sibling ONNX weight headers must never be opened"
        );

        // Even a sharded ONNX without primary external_data must omit package_bytes (sibling may have sidecars).
        let mut sharded_no_ext = ModelMetadata::new(ModelFormatKind::Onnx);
        let outcome_no_ext = enrich_model_with_companions(
            &mut sharded_no_ext,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 100,
                target_file_stat: primary_file_stat(&s1),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome_no_ext.partial);
        assert_eq!(
            sharded_no_ext.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: true,
            })
        );
        assert!(sharded_no_ext.package_bytes.is_none());

        // 2. Unsharded ONNX with duplicate sidecar refs and primary-name collision sums each unique file ONCE.
        let dir2 = make_temp_dir("unsharded_onnx_dedup");
        let primary = dir2.join("standalone.onnx");
        fs::write(&primary, vec![b'p'; 120]).expect("write primary");
        fs::write(dir2.join("weights_a.onnx_data"), vec![b'a'; 300]).expect("write a");
        fs::write(dir2.join("weights_b.onnx_data"), vec![b'b'; 400]).expect("write b");

        let mut unsharded = ModelMetadata::new(ModelFormatKind::Onnx);
        let ok = enrich_model_with_companions(
            &mut unsharded,
            &CompanionEnrichRequest {
                target_path: &primary,
                target_file_bytes: 120,
                target_file_stat: primary_file_stat(&primary),
                allow_companions: true,
                cache: None,
                onnx_external_data: vec![
                    OnnxExternalDataRef {
                        location: "weights_a.onnx_data".to_owned(),
                        required_min_bytes: 100,
                    },
                    OnnxExternalDataRef {
                        location: "weights_a.onnx_data".to_owned(),
                        required_min_bytes: 300,
                    },
                    OnnxExternalDataRef {
                        location: "weights_b.onnx_data".to_owned(),
                        required_min_bytes: 400,
                    },
                    OnnxExternalDataRef {
                        location: "standalone.onnx".to_owned(),
                        required_min_bytes: 120,
                    },
                ],
                onnx_external_data_complete: true,
            },
        );
        assert!(!ok.partial);
        assert!(unsharded.shard.is_none());
        assert_eq!(
            unsharded.package_bytes,
            Some(120 + 300 + 400),
            "unsharded ONNX must sum primary + unique sidecars exactly once"
        );
        assert_eq!(
            unsharded.companion_files,
            vec![
                "weights_a.onnx_data".to_owned(),
                "weights_b.onnx_data".to_owned(),
            ]
        );

        // Incomplete external_data_complete or missing sidecar omits package_bytes cleanly.
        let mut incomplete = ModelMetadata::new(ModelFormatKind::Onnx);
        let inc = enrich_model_with_companions(
            &mut incomplete,
            &CompanionEnrichRequest {
                target_path: &primary,
                target_file_bytes: 120,
                target_file_stat: primary_file_stat(&primary),
                allow_companions: true,
                cache: None,
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "weights_a.onnx_data".to_owned(),
                    required_min_bytes: 300,
                }],
                onnx_external_data_complete: false,
            },
        );
        assert!(inc.partial);
        assert!(incomplete.package_bytes.is_none());

        remove_temp_dir(&dir);
        remove_temp_dir(&dir2);
    }

    #[cfg(unix)]
    #[test]
    fn sharded_symlink_and_hardlink_aliases_count_underlying_inode_once() {
        use std::os::unix::fs::symlink;

        // 1. Sharded model where shard 2 is a 1-hop same-dir symlink aliasing shard 1,
        //    and shard 3 is a hardlink aliasing shard 1 -> logical completeness is true (3/3),
        //    but `package_bytes` counts the single underlying inode ONCE (250 bytes, NOT 750!).
        let dir = make_temp_dir("shard_alias_dedup");
        let s1 = dir.join("model-00001-of-00003.safetensors");
        let s2 = dir.join("model-00002-of-00003.safetensors");
        let s3 = dir.join("model-00003-of-00003.safetensors");
        fs::write(&s1, vec![b'x'; 250]).expect("write s1");
        symlink("model-00001-of-00003.safetensors", &s2).expect("symlink s2 -> s1");
        fs::hard_link(&s1, &s3).expect("hardlink s3 -> s1");
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t1":"model-00001-of-00003.safetensors","t2":"model-00002-of-00003.safetensors","t3":"model-00003-of-00003.safetensors"}}"#,
        )
        .expect("write index");

        let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let outcome = enrich_model_with_companions(
            &mut model,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 250,
                target_file_stat: primary_file_stat(&s1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!outcome.partial);
        assert_eq!(
            model.shard,
            Some(ModelShard {
                index: 1,
                count: 3,
                complete: true,
            })
        );
        assert_eq!(
            model.package_bytes,
            Some(250),
            "symlink/hardlink shard aliases sharing one (dev, ino) must be counted only once"
        );
        remove_temp_dir(&dir);

        // 2. Unsharded ONNX model with sidecar symlink/hardlink aliases AND a sidecar aliasing
        //    the primary `.onnx` inode: all ranges validate, each unique `(dev, ino)` counted ONCE!
        let dir2 = make_temp_dir("onnx_alias_dedup");
        let primary = dir2.join("model.onnx");
        let data_a = dir2.join("a.data");
        let data_b_sym = dir2.join("b.data");
        let data_c_hard = dir2.join("c.data");
        let primary_alias = dir2.join("primary_alias.data");
        fs::write(&primary, vec![b'p'; 150]).expect("write primary");
        fs::write(&data_a, vec![b'a'; 400]).expect("write a.data");
        symlink("a.data", &data_b_sym).expect("symlink b.data -> a.data");
        fs::hard_link(&data_a, &data_c_hard).expect("hardlink c.data -> a.data");
        symlink("model.onnx", &primary_alias).expect("symlink primary_alias -> model.onnx");

        let mut onnx_model = ModelMetadata::new(ModelFormatKind::Onnx);
        let onnx_out = enrich_model_with_companions(
            &mut onnx_model,
            &CompanionEnrichRequest {
                target_path: &primary,
                target_file_bytes: 150,
                target_file_stat: primary_file_stat(&primary),
                allow_companions: true,
                cache: None,
                onnx_external_data: vec![
                    OnnxExternalDataRef {
                        location: "a.data".to_owned(),
                        required_min_bytes: 200,
                    },
                    OnnxExternalDataRef {
                        location: "b.data".to_owned(),
                        required_min_bytes: 400,
                    },
                    OnnxExternalDataRef {
                        location: "c.data".to_owned(),
                        required_min_bytes: 350,
                    },
                    OnnxExternalDataRef {
                        location: "primary_alias.data".to_owned(),
                        required_min_bytes: 150,
                    },
                ],
                onnx_external_data_complete: true,
            },
        );
        assert!(!onnx_out.partial);
        assert_eq!(
            onnx_model.package_bytes,
            Some(150 + 400),
            "ONNX aliases resolving to the same (dev, ino) or primary inode must be counted once"
        );
        remove_temp_dir(&dir2);
    }

    #[cfg(unix)]
    #[test]
    fn missing_primary_stat_and_primary_replacement_omit_package_bytes() {
        // 1. `target_file_stat: None` omits `package_bytes` on both sharded and unsharded ONNX models.
        let dir = make_temp_dir("b3_primary_stat_guard");
        let s1 = dir.join("model-00001-of-00002.safetensors");
        let s2 = dir.join("model-00002-of-00002.safetensors");
        fs::write(&s1, vec![b'1'; 100]).expect("write s1");
        fs::write(&s2, vec![b'2'; 200]).expect("write s2");
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t1":"model-00001-of-00002.safetensors","t2":"model-00002-of-00002.safetensors"}}"#,
        )
        .expect("write index");

        let mut no_stat_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let no_stat_out = enrich_model_with_companions(
            &mut no_stat_model,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 100,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!no_stat_out.partial);
        assert_eq!(no_stat_model.shard.as_ref().map(|s| s.complete), Some(true));
        assert!(
            no_stat_model.package_bytes.is_none(),
            "missing target_file_stat must omit package_bytes rather than path-statting target_name"
        );
        assert!(!no_stat_model.sources.contains_key("package_bytes"));

        // Length mismatch between target_file_bytes and target_file_stat.len also omits package_bytes.
        let orig_s1_stat = primary_file_stat(&s1).expect("stat s1");
        let mut mismatch_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let _ = enrich_model_with_companions(
            &mut mismatch_model,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 99,
                target_file_stat: Some(orig_s1_stat),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(mismatch_model.package_bytes.is_none());

        // 2. Replace primary shard basename on disk with a brand-new inode after recording `orig_s1_stat`:
        //    must detect the stat disagreement and omit `package_bytes` instead of double-counting!
        let replacement = dir.join("replacement.tmp");
        fs::write(&replacement, vec![b'9'; 100]).expect("write replacement");
        fs::rename(&replacement, &s1).expect("atomic replace s1 with new inode");
        let new_s1_stat = primary_file_stat(&s1).expect("stat new s1");
        assert_ne!(
            orig_s1_stat.ino, new_s1_stat.ino,
            "replacement must allocate a distinct inode"
        );

        let mut replaced_shard_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let _ = enrich_model_with_companions(
            &mut replaced_shard_model,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 100,
                target_file_stat: Some(orig_s1_stat),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(
            replaced_shard_model.package_bytes.is_none(),
            "replacing primary shard on disk must omit package_bytes instead of double-counting"
        );
        assert!(!replaced_shard_model.sources.contains_key("package_bytes"));

        // 3. Unsharded ONNX: `target_file_stat: None` omits `package_bytes`, AND replacing primary
        //    `model.onnx` on disk after recording `orig_onnx_stat` detects replacement when an
        //    external_data entry references `model.onnx` and omits `package_bytes`.
        let dir2 = make_temp_dir("b3_onnx_replacement");
        let onnx_path = dir2.join("model.onnx");
        fs::write(&onnx_path, vec![b'o'; 120]).expect("write onnx");
        fs::write(dir2.join("weights.onnx_data"), vec![b'w'; 300]).expect("write sidecar");
        let orig_onnx_stat = primary_file_stat(&onnx_path).expect("stat orig onnx");

        let mut onnx_no_stat = ModelMetadata::new(ModelFormatKind::Onnx);
        let _ = enrich_model_with_companions(
            &mut onnx_no_stat,
            &CompanionEnrichRequest {
                target_path: &onnx_path,
                target_file_bytes: 120,
                target_file_stat: None,
                allow_companions: true,
                cache: None,
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "weights.onnx_data".to_owned(),
                    required_min_bytes: 300,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(onnx_no_stat.package_bytes.is_none());

        let onnx_repl = dir2.join("onnx_repl.tmp");
        fs::write(&onnx_repl, vec![b'r'; 120]).expect("write onnx replacement");
        fs::rename(&onnx_repl, &onnx_path).expect("replace onnx with new inode");
        assert_ne!(
            orig_onnx_stat.ino,
            primary_file_stat(&onnx_path).expect("stat new onnx").ino
        );

        let mut onnx_replaced = ModelMetadata::new(ModelFormatKind::Onnx);
        let _ = enrich_model_with_companions(
            &mut onnx_replaced,
            &CompanionEnrichRequest {
                target_path: &onnx_path,
                target_file_bytes: 120,
                target_file_stat: Some(orig_onnx_stat),
                allow_companions: true,
                cache: None,
                onnx_external_data: vec![
                    OnnxExternalDataRef {
                        location: "weights.onnx_data".to_owned(),
                        required_min_bytes: 300,
                    },
                    OnnxExternalDataRef {
                        location: "model.onnx".to_owned(),
                        required_min_bytes: 120,
                    },
                ],
                onnx_external_data_complete: true,
            },
        );
        assert!(
            onnx_replaced.package_bytes.is_none(),
            "replacing primary ONNX basename on disk must omit package_bytes instead of double-counting"
        );
        assert!(!onnx_replaced.sources.contains_key("package_bytes"));

        remove_temp_dir(&dir);
        remove_temp_dir(&dir2);
    }

    #[cfg(unix)]
    #[test]
    fn stale_cached_primary_alias_sidecar_length_is_not_certified_and_omits_package_bytes() {
        use std::os::unix::fs::symlink;

        // Warm `DirCompanionCache` with `alias.data -> model.onnx` at 500 bytes, then truncate
        // `model.onnx` in place (same `(dev, ino)`) to 100 bytes so `primary_stat.len == 100`
        // while the cached sidecar stat still holds stale `len == 500`.
        let dir = make_temp_dir("b3_stale_alias_len");
        let primary = dir.join("model.onnx");
        let alias = dir.join("alias.data");
        fs::write(&primary, vec![b'a'; 500]).expect("write initial 500B onnx");
        symlink("model.onnx", &alias).expect("symlink alias.data -> model.onnx");

        let cache = DirCompanionCache::new();
        let initial_stat = primary_file_stat(&primary).expect("stat 500B");
        assert_eq!(initial_stat.len, 500);

        let mut warm_model = ModelMetadata::new(ModelFormatKind::Onnx);
        let warm_out = enrich_model_with_companions(
            &mut warm_model,
            &CompanionEnrichRequest {
                target_path: &primary,
                target_file_bytes: 500,
                target_file_stat: Some(initial_stat),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "alias.data".to_owned(),
                    required_min_bytes: 400,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(!warm_out.partial);
        assert_eq!(warm_model.package_bytes, Some(500));

        // Truncate `model.onnx` in place (preserving its `(dev, ino)`) to 100 bytes.
        let truncated_file = fs::OpenOptions::new()
            .write(true)
            .open(&primary)
            .expect("open for truncate");
        truncated_file.set_len(100).expect("truncate in place");
        drop(truncated_file);

        let shorter_stat = primary_file_stat(&primary).expect("stat 100B");
        assert_eq!(shorter_stat.len, 100);
        assert_eq!(
            (shorter_stat.dev, shorter_stat.ino),
            (initial_stat.dev, initial_stat.ino),
            "in-place truncation preserves (dev, ino)"
        );

        // Second inspection reuses cached `alias.data` (stale len=500) against shorter primary_stat (len=100):
        // must NOT certify `required_min_bytes: 400` and must omit `package_bytes`!
        let mut stale_model = ModelMetadata::new(ModelFormatKind::Onnx);
        let stale_out = enrich_model_with_companions(
            &mut stale_model,
            &CompanionEnrichRequest {
                target_path: &primary,
                target_file_bytes: 100,
                target_file_stat: Some(shorter_stat),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: vec![OnnxExternalDataRef {
                    location: "alias.data".to_owned(),
                    required_min_bytes: 400,
                }],
                onnx_external_data_complete: true,
            },
        );
        assert!(
            stale_out.partial,
            "stale aliased sidecar length disagreeing with primary_stat must mark partial"
        );
        assert!(
            stale_out
                .diagnostics
                .iter()
                .any(|d| d.code == "model_external_weights_missing"),
            "expected model_external_weights_missing diagnostic: {:?}",
            stale_out.diagnostics
        );
        assert!(
            stale_model.package_bytes.is_none(),
            "stale aliased sidecar must omit package_bytes"
        );
        assert!(!stale_model.sources.contains_key("package_bytes"));

        remove_temp_dir(&dir);
    }

    #[test]
    fn strict_task_and_modality_precedence_and_packed_quant_flag() {
        // 1. Causal-LM config.json (`LlamaForCausalLM`) + conflicting README.md (`text-to-image`):
        //    sibling_config MUST win for both `task` and `modalities` without merging `"image"`!
        let dir1 = make_temp_dir("b4_config_beats_readme");
        let target1 = dir1.join("model.safetensors");
        fs::write(&target1, b"1234").expect("write model1");
        fs::write(
            dir1.join("config.json"),
            r#"{"model_type":"llama","architectures":["LlamaForCausalLM"],"quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true}}"#,
        )
        .expect("write config1");
        fs::write(
            dir1.join("README.md"),
            "---\npipeline_tag: text-to-image\n---\nbody\n",
        )
        .expect("write readme1");

        let mut model1 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out1 = enrich_model_with_companions(
            &mut model1,
            &CompanionEnrichRequest {
                target_path: &target1,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out1.partial);
        assert!(
            out1.has_packed_quant_config,
            "bitsandbytes load_in_4bit config must set has_packed_quant_config"
        );
        assert_eq!(model1.task.as_deref(), Some("text_generation"));
        assert_eq!(
            model1.modalities,
            Some(ModelModalities {
                inputs: vec!["text".to_owned()],
                outputs: vec!["text".to_owned()],
            }),
            "README.md text-to-image must not inject 'image' into sibling_config modalities"
        );
        assert_eq!(
            model1.sources.get("task"),
            Some(&ModelFactSource::SiblingConfig)
        );
        assert_eq!(
            model1.sources.get("modalities"),
            Some(&ModelFactSource::SiblingConfig)
        );

        // 2. Pre-populated binary_header `task` + `modalities` MUST NOT be overwritten or mutated
        //    by either config.json or README.md.
        let mut model2 = ModelMetadata::new(ModelFormatKind::Gguf);
        model2.task = Some("speech_recognition".to_owned());
        model2.modalities = Some(ModelModalities {
            inputs: vec!["audio".to_owned()],
            outputs: vec!["text".to_owned()],
        });
        model2
            .sources
            .insert("task".to_owned(), ModelFactSource::BinaryHeader);
        model2
            .sources
            .insert("modalities".to_owned(), ModelFactSource::BinaryHeader);

        let out2 = enrich_model_with_companions(
            &mut model2,
            &CompanionEnrichRequest {
                target_path: &target1,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out2.partial);
        assert_eq!(model2.task.as_deref(), Some("speech_recognition"));
        assert_eq!(
            model2.modalities,
            Some(ModelModalities {
                inputs: vec!["audio".to_owned()],
                outputs: vec!["text".to_owned()],
            })
        );
        assert_eq!(
            model2.sources.get("task"),
            Some(&ModelFactSource::BinaryHeader)
        );
        assert_eq!(
            model2.sources.get("modalities"),
            Some(&ModelFactSource::BinaryHeader)
        );

        // 3. When neither binary_header nor sibling_config sets modalities, README.md `text-to-image`
        //    populates modalities accurately with `sources["modalities"] == ReadmeFrontmatter`.
        let dir3 = make_temp_dir("b4_readme_fallback");
        let target3 = dir3.join("model.safetensors");
        fs::write(&target3, b"1234").expect("write model3");
        fs::write(
            dir3.join("README.md"),
            "---\npipeline_tag: text-to-image\n---\nbody\n",
        )
        .expect("write readme3");

        let mut model3 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out3 = enrich_model_with_companions(
            &mut model3,
            &CompanionEnrichRequest {
                target_path: &target3,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target3),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out3.partial);
        assert!(!out3.has_packed_quant_config);
        assert_eq!(model3.task.as_deref(), Some("image_generation"));
        assert_eq!(
            model3.modalities,
            Some(ModelModalities {
                inputs: vec!["text".to_owned()],
                outputs: vec!["image".to_owned()],
            })
        );
        assert_eq!(
            model3.sources.get("task"),
            Some(&ModelFactSource::ReadmeFrontmatter)
        );
        assert_eq!(
            model3.sources.get("modalities"),
            Some(&ModelFactSource::ReadmeFrontmatter)
        );

        remove_temp_dir(&dir1);
        remove_temp_dir(&dir3);
    }

    /// Verifies Wave 3 Turn-2 audit blockers 4, 5, and 6:
    /// - `config.json` with ONLY `{"model_type": "qwen3"}` + conflicting `README.md` (`text-to-image`)
    ///   establishes `task = "text_generation"` and `modalities = {inputs: ["text"], outputs: ["text"]}`
    ///   at `SiblingConfig` priority before `README.md` is applied;
    /// - `config.json` with native per-element FP8 `quantization_config: {"quant_method": "fp8"}`
    ///   sets `has_packed_quant_config == false` (while recording `"FP8"` and `"quantized"`);
    /// - Non-allowlisted `quantize_config.json` is NEVER opened (`companion_files_opened == 0`).
    #[test]
    fn model_type_only_precedence_native_fp8_and_no_quantize_config_open() {
        // 1. Blocker 4: model_type-only config.json beats conflicting README.md pipeline_tag.
        let dir_mt = make_temp_dir("w3t2_model_type_only");
        let target_mt = dir_mt.join("model.safetensors");
        fs::write(&target_mt, b"1234").expect("write model_mt");
        fs::write(dir_mt.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("write cfg_mt");
        fs::write(
            dir_mt.join("README.md"),
            "---\npipeline_tag: text-to-image\n---\nbody\n",
        )
        .expect("write readme_mt");

        let mut model_mt = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_mt = enrich_model_with_companions(
            &mut model_mt,
            &CompanionEnrichRequest {
                target_path: &target_mt,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target_mt),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_mt.partial);
        assert_eq!(model_mt.architecture.as_deref(), Some("qwen3"));
        assert_eq!(model_mt.task.as_deref(), Some("text_generation"));
        assert_eq!(
            model_mt.modalities,
            Some(ModelModalities {
                inputs: vec!["text".to_owned()],
                outputs: vec!["text".to_owned()],
            })
        );
        assert_eq!(
            model_mt.sources.get("task"),
            Some(&ModelFactSource::SiblingConfig)
        );
        assert_eq!(
            model_mt.sources.get("modalities"),
            Some(&ModelFactSource::SiblingConfig)
        );

        // 2. Blocker 5: native per-element FP8 keeps has_packed_quant_config == false,
        //    whereas sub-byte FP8/load_in_4bit flips it true.
        let dir_fp8 = make_temp_dir("w3t2_native_fp8");
        let target_fp8 = dir_fp8.join("model.safetensors");
        fs::write(&target_fp8, b"1234").expect("write model_fp8");
        fs::write(
            dir_fp8.join("config.json"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"fp8"}}"#,
        )
        .expect("write cfg_fp8");

        let mut model_fp8 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_fp8 = enrich_model_with_companions(
            &mut model_fp8,
            &CompanionEnrichRequest {
                target_path: &target_fp8,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target_fp8),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_fp8.partial);
        assert!(
            out_fp8.has_quantization_config,
            "fp8 quantization_config must set has_quantization_config"
        );
        assert!(
            !out_fp8.has_packed_quant_config,
            "native per-element fp8 must not set has_packed_quant_config"
        );
        assert_eq!(model_fp8.quantization.as_deref(), Some("FP8"));
        assert!(model_fp8.capabilities.iter().any(|c| c == "quantized"));

        // Plain floating-point torch_dtype MUST leave has_quantization_config == false.
        let dir_f32 = make_temp_dir("w3t4_plain_torch_dtype");
        let target_f32 = dir_f32.join("model.safetensors");
        fs::write(&target_f32, b"1234").expect("write model_f32");
        fs::write(dir_f32.join("config.json"), r#"{"torch_dtype":"float32"}"#)
            .expect("write cfg_f32");
        let mut model_f32 = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_f32 = enrich_model_with_companions(
            &mut model_f32,
            &CompanionEnrichRequest {
                target_path: &target_f32,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target_f32),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_f32.partial);
        assert!(
            !out_f32.has_quantization_config,
            "plain torch_dtype float32 must not set has_quantization_config"
        );
        assert!(
            !out_f32.has_packed_quant_config,
            "plain torch_dtype float32 must not set has_packed_quant_config"
        );
        assert_eq!(model_f32.quantization.as_deref(), Some("F32"));
        remove_temp_dir(&dir_f32);

        let dir_fp8_4bit = make_temp_dir("w3t2_fp8_load_in_4bit");
        let target_fp8_4bit = dir_fp8_4bit.join("model.safetensors");
        fs::write(&target_fp8_4bit, b"1234").expect("write model_fp8_4bit");
        fs::write(
            dir_fp8_4bit.join("config.json"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"fp8","load_in_4bit":true}}"#,
        )
        .expect("write cfg_fp8_4bit");
        let mut model_fp8_4bit = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_fp8_4bit = enrich_model_with_companions(
            &mut model_fp8_4bit,
            &CompanionEnrichRequest {
                target_path: &target_fp8_4bit,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target_fp8_4bit),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(
            out_fp8_4bit.has_packed_quant_config,
            "fp8 paired with load_in_4bit: true must set has_packed_quant_config"
        );

        // 3. Blocker 6: non-allowlisted quantize_config.json MUST NEVER be opened.
        let dir_qc = make_temp_dir("w3t2_no_quantize_config");
        let target_qc = dir_qc.join("model.safetensors");
        fs::write(&target_qc, b"1234").expect("write model_qc");
        fs::write(
            dir_qc.join("quantize_config.json"),
            r#"{"bits":4,"group_size":128,"quant_method":"gptq"}"#,
        )
        .expect("write quantize_config.json");

        let cache = DirCompanionCache::new();
        let mut model_qc = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_qc = enrich_model_with_companions(
            &mut model_qc,
            &CompanionEnrichRequest {
                target_path: &target_qc,
                target_file_bytes: 4,
                target_file_stat: primary_file_stat(&target_qc),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(!out_qc.partial);
        assert!(!out_qc.has_packed_quant_config);
        assert!(out_qc.quantization_hint.is_none());
        assert!(
            !model_qc
                .companion_files
                .iter()
                .any(|f| f == "quantize_config.json"),
            "quantize_config.json must never appear in companion_files"
        );
        assert_eq!(
            cache.companion_files_opened(),
            0,
            "quantize_config.json must never be opened"
        );

        remove_temp_dir(&dir_mt);
        remove_temp_dir(&dir_fp8);
        remove_temp_dir(&dir_fp8_4bit);
        remove_temp_dir(&dir_qc);
    }

    /// Verifies Codex Blocker #2: any unresolved Safetensors index (`> 4 MiB`, malformed JSON, or
    /// unreadable) suppresses standalone single-shard `package_bytes` unless canonical `<prefix>-00001-of-NNNNN.safetensors`
    /// fallback independently verifies the complete shard set.
    #[test]
    fn unresolved_safetensors_index_suppresses_standalone_package_bytes_unless_canonical_verified()
    {
        // (a) Oversized (> 4 MiB) model.safetensors.index.json + non-canonical shard filename:
        //     must omit package_bytes, leave shard == None, mark partial = true, emit companion_cap_exceeded.
        let dir_big = make_temp_dir("b2_oversized_index_non_canonical");
        let target_big = dir_big.join("ling_shard_alpha.safetensors");
        fs::write(&target_big, b"12345678").expect("write non-canonical shard");
        let mut oversized = vec![b' '; (COMPANION_JSON_MAX_BYTES as usize) + 64];
        oversized[0] = b'{';
        let last = oversized.len() - 1;
        oversized[last] = b'}';
        fs::write(dir_big.join("model.safetensors.index.json"), &oversized)
            .expect("write oversized index");

        let mut model_big = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_big = enrich_model_with_companions(
            &mut model_big,
            &CompanionEnrichRequest {
                target_path: &target_big,
                target_file_bytes: 8,
                target_file_stat: primary_file_stat(&target_big),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_big.partial);
        assert!(
            out_big
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded"),
            "oversized index must emit companion_cap_exceeded"
        );
        assert!(model_big.shard.is_none());
        assert!(
            model_big.package_bytes.is_none(),
            "oversized unresolved index must NEVER publish single-shard package_bytes"
        );
        assert!(!model_big.sources.contains_key("package_bytes"));

        // (b1) Malformed model.safetensors.index.json + non-canonical shard filename:
        //      must omit package_bytes, mark partial = true, emit companion_parse_failed.
        let dir_bad = make_temp_dir("b2_malformed_index_non_canonical");
        let target_bad = dir_bad.join("weights_part_a.safetensors");
        fs::write(&target_bad, b"12345678").expect("write shard");
        fs::write(
            dir_bad.join("model.safetensors.index.json"),
            b"{\"weight_map\": [BROKEN",
        )
        .expect("write malformed index");

        let mut model_bad = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_bad = enrich_model_with_companions(
            &mut model_bad,
            &CompanionEnrichRequest {
                target_path: &target_bad,
                target_file_bytes: 8,
                target_file_stat: primary_file_stat(&target_bad),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_bad.partial);
        assert!(
            out_bad
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_parse_failed"),
            "malformed index must emit companion_parse_failed"
        );
        assert!(model_bad.shard.is_none());
        assert!(
            model_bad.package_bytes.is_none(),
            "malformed unresolved index must omit package_bytes"
        );

        // (b2) Unreadable model.safetensors.index.json (chmod 000 on Unix, skipped when running as root):
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_unreadable = make_temp_dir("b2_unreadable_index");
            let target_unr = dir_unreadable.join("weights_part_b.safetensors");
            let idx_unr = dir_unreadable.join("model.safetensors.index.json");
            fs::write(&target_unr, b"12345678").expect("write shard");
            fs::write(&idx_unr, b"{\"weight_map\":{}}").expect("write index");
            fs::set_permissions(&idx_unr, fs::Permissions::from_mode(0o000))
                .expect("chmod 000 index");
            if File::open(&idx_unr).is_err() {
                let mut model_unr = ModelMetadata::new(ModelFormatKind::Safetensors);
                let out_unr = enrich_model_with_companions(
                    &mut model_unr,
                    &CompanionEnrichRequest {
                        target_path: &target_unr,
                        target_file_bytes: 8,
                        target_file_stat: primary_file_stat(&target_unr),
                        allow_companions: true,
                        cache: None,
                        onnx_external_data: Vec::new(),
                        onnx_external_data_complete: true,
                    },
                );
                assert!(out_unr.partial);
                assert!(
                    out_unr
                        .diagnostics
                        .iter()
                        .any(|d| d.code == "companion_parse_failed"),
                    "unreadable index must emit companion_parse_failed"
                );
                assert!(
                    model_unr.package_bytes.is_none(),
                    "unreadable index must omit package_bytes"
                );
            }
            let _ = fs::set_permissions(&idx_unr, fs::Permissions::from_mode(0o644));
            remove_temp_dir(&dir_unreadable);
        }

        // (c) Oversized (> 4 MiB) model.safetensors.index.json + complete canonical 2-shard pair:
        //     canonical fallback independently verifies both shards (shard: 1/2 complete, package_bytes = sum)
        //     while retaining partial = true and companion_cap_exceeded warning.
        let dir_canon = make_temp_dir("b2_oversized_index_canonical_ok");
        let s1 = dir_canon.join("model-00001-of-00002.safetensors");
        let s2 = dir_canon.join("model-00002-of-00002.safetensors");
        fs::write(&s1, vec![b'a'; 120]).expect("write s1");
        fs::write(&s2, vec![b'b'; 230]).expect("write s2");
        fs::write(dir_canon.join("model.safetensors.index.json"), &oversized)
            .expect("write oversized index");

        let mut model_canon = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_canon = enrich_model_with_companions(
            &mut model_canon,
            &CompanionEnrichRequest {
                target_path: &s1,
                target_file_bytes: 120,
                target_file_stat: primary_file_stat(&s1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_canon.partial);
        assert!(
            out_canon
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert_eq!(
            model_canon.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: true,
            })
        );
        assert_eq!(
            model_canon.package_bytes,
            Some(350),
            "complete canonical fallback must verify sum of both shards even when index exceeded 4 MiB"
        );

        remove_temp_dir(&dir_big);
        remove_temp_dir(&dir_bad);
        remove_temp_dir(&dir_canon);
    }

    /// Verifies Codex Major #1:
    /// (1) Multi-shard cache hits reuse precomputed `Arc<ShardVerification>` totals in `O(1)`
    ///     (aggregation executes ONCE across 16 shards, not 16 times) while still detecting
    ///     primary-file replacement in `O(1)`;
    /// (2) `DirCompanionCache` strictly enforces its aggregate retained byte budget across a
    ///     multi-directory batch by evicting idle directories.
    #[test]
    fn o1_shared_shard_cache_aggregates_once_detects_replacement_and_enforces_byte_budget() {
        // 1. 16-shard checkpoint: aggregation and shard stats run ONCE, all 16 shards get exact
        //    precomputed package_bytes, and post-cache primary replacement is detected in O(1).
        let dir = make_temp_dir("m1_o1_precomputed_shards");
        let shard_count = 16u32;
        let mut weight_entries = Vec::new();
        let mut expected_total = 0u64;
        for i in 1..=shard_count {
            let name = format!("model-{i:05}-of-{shard_count:05}.safetensors");
            let len = 100 + u64::from(i) * 10;
            fs::write(dir.join(&name), vec![b'x'; len as usize]).expect("write shard");
            expected_total += len;
            weight_entries.push(format!("\"layer.{i}.weight\":\"{name}\""));
        }
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!("{{\"weight_map\":{{{}}}}}", weight_entries.join(",")),
        )
        .expect("write index");

        let cache = DirCompanionCache::new();
        for i in 1..=shard_count {
            let name = format!("model-{i:05}-of-{shard_count:05}.safetensors");
            let path = dir.join(&name);
            let len = 100 + u64::from(i) * 10;
            let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
            let out = enrich_model_with_companions(
                &mut model,
                &CompanionEnrichRequest {
                    target_path: &path,
                    target_file_bytes: len,
                    target_file_stat: primary_file_stat(&path),
                    allow_companions: true,
                    cache: Some(&cache),
                    onnx_external_data: Vec::new(),
                    onnx_external_data_complete: true,
                },
            );
            assert!(!out.partial);
            assert_eq!(model.package_bytes, Some(expected_total));
            assert_eq!(
                model.shard,
                Some(ModelShard {
                    index: i,
                    count: shard_count,
                    complete: true,
                })
            );
        }
        assert_eq!(
            cache.shard_aggregations(),
            1,
            "inode-deduplicated shard aggregation must execute ONCE, not N times"
        );
        assert_eq!(cache.shard_stat_checks(), u64::from(shard_count));
        assert_eq!(cache.shard_cache_hits(), u64::from(shard_count - 1));

        // Replace shard 1 on disk (new inode/length) and verify O(1) hit detects mismatch cleanly.
        let shard1_path = dir.join(format!("model-00001-of-{shard_count:05}.safetensors"));
        let replaced_tmp = dir.join("replacement_tmp.safetensors");
        fs::write(&replaced_tmp, vec![b'z'; 999]).expect("write replacement");
        fs::rename(&replaced_tmp, &shard1_path).expect("atomic replace shard 1");

        let mut replaced_model = ModelMetadata::new(ModelFormatKind::Safetensors);
        let _ = enrich_model_with_companions(
            &mut replaced_model,
            &CompanionEnrichRequest {
                target_path: &shard1_path,
                target_file_bytes: 999,
                target_file_stat: primary_file_stat(&shard1_path),
                allow_companions: true,
                cache: Some(&cache),
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(
            replaced_model.package_bytes.is_none(),
            "O(1) cached shard lookup must detect primary replacement and omit package_bytes"
        );
        assert_eq!(
            cache.shard_aggregations(),
            1,
            "replacement check must remain O(1) without recomputing aggregation"
        );
        remove_temp_dir(&dir);

        // 2. Strict aggregate cache byte budget across a 24-directory batch:
        //    live_bytes() and peak_live_bytes() must NEVER exceed the configured byte budget!
        let budget = 200 * 1024usize;
        let budgeted_cache = DirCompanionCache::with_limits_and_budget(64, 64, budget);
        let mut batch_dirs = Vec::new();
        for d in 0..24u32 {
            let bdir = make_temp_dir(&format!("m1_budget_dir_{d}"));
            let mut entries = Vec::new();
            for s in 1..=24u32 {
                let name = format!(
                    "checkpoint_{d}_long_prefix_pad_xxxxxxxxxxxx_shard-{s:05}-of-00024.safetensors"
                );
                fs::write(bdir.join(&name), b"1234").expect("write shard");
                entries.push(format!("\"t.{s}\":\"{name}\""));
            }
            fs::write(
                bdir.join("config.json"),
                r#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936}"#,
            )
            .expect("write cfg");
            fs::write(
                bdir.join("model.safetensors.index.json"),
                format!("{{\"weight_map\":{{{}}}}}", entries.join(",")),
            )
            .expect("write idx");

            let target = bdir.join(format!(
                "checkpoint_{d}_long_prefix_pad_xxxxxxxxxxxx_shard-00001-of-00024.safetensors"
            ));
            let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
            let out = enrich_model_with_companions(
                &mut model,
                &CompanionEnrichRequest {
                    target_path: &target,
                    target_file_bytes: 4,
                    target_file_stat: primary_file_stat(&target),
                    allow_companions: true,
                    cache: Some(&budgeted_cache),
                    onnx_external_data: Vec::new(),
                    onnx_external_data_complete: true,
                },
            );
            assert!(!out.partial);
            assert_eq!(model.package_bytes, Some(96));
            assert!(
                budgeted_cache.live_bytes() <= budget,
                "after dir {d}, live_bytes {} exceeded aggregate budget {budget}",
                budgeted_cache.live_bytes()
            );
            batch_dirs.push(bdir);
        }
        assert!(
            budgeted_cache.peak_live_bytes() <= budget,
            "peak_live_bytes {} exceeded aggregate budget {budget}",
            budgeted_cache.peak_live_bytes()
        );
        assert!(
            budgeted_cache.len() < 24,
            "byte budget must evict older idle directories instead of retaining all 24"
        );
        assert!(budgeted_cache.live_bytes() > 0);
        let tracker = budgeted_cache.budget_tracker();
        drop(budgeted_cache);
        assert_eq!(
            tracker.live_bytes(),
            0,
            "live_bytes must return to 0 after cache drops"
        );

        for bdir in batch_dirs {
            remove_temp_dir(&bdir);
        }
    }

    /// Verifies Codex Turn-2 Blocker #2:
    /// (a) Dangling `model.safetensors.index.json -> ../../blobs/missing` HF symlink AND same-dir
    ///     dangling symlink alongside a non-canonical shard omit `package_bytes`, mark `partial = true`,
    ///     and emit `companion_parse_failed`;
    /// (b) `model.safetensors.index.json` containing `{}` or `{"metadata":{"total_size":100}}`
    ///     (missing `weight_map`) omits `package_bytes`, marks `partial = true`, emits `companion_parse_failed`;
    /// (c) `model.safetensors.index.json` containing `{"weight_map":{}}` (empty `weight_map`)
    ///     omits `package_bytes`, marks `partial = true`, emits `companion_parse_failed`.
    #[test]
    fn dangling_index_symlinks_and_missing_or_empty_weight_map_suppress_package_bytes() {
        // (a1) HF snapshot dangling symlink `model.safetensors.index.json -> ../../blobs/missing`
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let root = make_temp_dir("b2t2_hf_dangling_idx");
            let repo = root.join("models--AcmeOrg--LingTest");
            let blobs = repo.join("blobs");
            let snap = repo.join("snapshots").join("rev1");
            fs::create_dir_all(&blobs).expect("create blobs");
            fs::create_dir_all(&snap).expect("create snap");

            let target = snap.join("ling_non_canonical.safetensors");
            fs::write(&target, b"12345678").expect("write shard");
            symlink(
                "../../blobs/missing_index_blob",
                snap.join("model.safetensors.index.json"),
            )
            .expect("create dangling HF index symlink");
            symlink("../../blobs/missing_cfg_blob", snap.join("config.json"))
                .expect("create dangling HF config symlink");

            let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
            let out = enrich_model_with_companions(
                &mut model,
                &CompanionEnrichRequest {
                    target_path: &target,
                    target_file_bytes: 8,
                    target_file_stat: primary_file_stat(&target),
                    allow_companions: true,
                    cache: None,
                    onnx_external_data: Vec::new(),
                    onnx_external_data_complete: true,
                },
            );
            assert!(out.partial, "dangling HF index symlink must mark partial");
            assert!(
                out.diagnostics
                    .iter()
                    .any(|d| d.code == "companion_parse_failed"),
                "dangling HF index symlink must emit companion_parse_failed"
            );
            assert!(
                model.package_bytes.is_none(),
                "dangling HF index symlink must suppress standalone single-shard package_bytes"
            );
            assert!(!model.sources.contains_key("package_bytes"));
            remove_temp_dir(&root);

            // (a2) Same-directory dangling symlink `model.safetensors.index.json -> missing.json`
            let dir_same = make_temp_dir("b2t2_same_dir_dangling_idx");
            let target_same = dir_same.join("weights_alpha.safetensors");
            fs::write(&target_same, b"12345678").expect("write shard");
            symlink(
                "missing_index.json",
                dir_same.join("model.safetensors.index.json"),
            )
            .expect("create dangling same-dir index symlink");

            let mut model_same = ModelMetadata::new(ModelFormatKind::Safetensors);
            let out_same = enrich_model_with_companions(
                &mut model_same,
                &CompanionEnrichRequest {
                    target_path: &target_same,
                    target_file_bytes: 8,
                    target_file_stat: primary_file_stat(&target_same),
                    allow_companions: true,
                    cache: None,
                    onnx_external_data: Vec::new(),
                    onnx_external_data_complete: true,
                },
            );
            assert!(out_same.partial);
            assert!(
                out_same
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "companion_parse_failed")
            );
            assert!(
                model_same.package_bytes.is_none(),
                "same-dir dangling index symlink must suppress standalone package_bytes"
            );
            remove_temp_dir(&dir_same);
        }

        // (b) Missing `weight_map` (`{}` and `{"metadata":{"total_size":100}}`)
        // (c) Empty `weight_map` (`{"weight_map":{}}`)
        for (label, payload) in [
            ("empty_obj", "{}"),
            ("metadata_only", r#"{"metadata":{"total_size":100}}"#),
            ("empty_weight_map", r#"{"weight_map":{}}"#),
        ] {
            let dir = make_temp_dir(&format!("b2t2_{label}"));
            let target = dir.join("shard_non_canonical.safetensors");
            fs::write(&target, b"12345678").expect("write shard");
            fs::write(dir.join("model.safetensors.index.json"), payload).expect("write index");

            let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
            let out = enrich_model_with_companions(
                &mut model,
                &CompanionEnrichRequest {
                    target_path: &target,
                    target_file_bytes: 8,
                    target_file_stat: primary_file_stat(&target),
                    allow_companions: true,
                    cache: None,
                    onnx_external_data: Vec::new(),
                    onnx_external_data_complete: true,
                },
            );
            assert!(out.partial, "{label}: must mark partial");
            assert!(
                out.diagnostics
                    .iter()
                    .any(|d| d.code == "companion_parse_failed"),
                "{label}: must emit companion_parse_failed"
            );
            assert!(
                model.package_bytes.is_none(),
                "{label}: must suppress standalone single-shard package_bytes"
            );
            assert!(!model.sources.contains_key("package_bytes"));
            remove_temp_dir(&dir);
        }
    }

    /// Verifies Codex Turn-2 Major #1:
    /// - 16 threads simultaneously missing distinct directories under a tight byte budget NEVER
    ///   exceed `peak_live_bytes() <= budget` at any instant (pre-allocation reservation holds);
    /// - A detached `Arc<Budgeted<...>>` held by a live caller after its directory is evicted
    ///   retains its byte charge in `live_bytes()` until the last `Arc` drops;
    /// - Once all threads, external `Arc`s, and the cache drop, `tracker.live_bytes() == 0`.
    #[test]
    fn concurrent_simultaneous_cache_misses_respect_budget_and_hold_detached_live_charges() {
        // 1. Detached live-reference retention charge: load dir_a's index, hold its `Arc<Budgeted<ParsedIndexSlot>>`
        //    after releasing dir_a's `Arc<DirSlot>`, then force dir_a's eviction with a second directory;
        //    verify the detached `Arc`'s permit stays counted in `live_bytes()` until dropped!
        let budget = 256 * 1024usize;
        let cache = DirCompanionCache::with_limits_and_budget(1, 64, budget);
        let tracker = cache.budget_tracker();

        let dir_a = make_temp_dir("m1t2_detached_a");
        let dir_b = make_temp_dir("m1t2_detached_b");
        let mut entries = Vec::new();
        for s in 1..=32u32 {
            let name = format!("detached_shard_{s:05}_padding_xxxxxxxxxxxxxxxxxxxx.safetensors");
            entries.push(format!("\"t.{s}\":\"{name}\""));
        }
        fs::write(
            dir_a.join("model.safetensors.index.json"),
            format!("{{\"weight_map\":{{{}}}}}", entries.join(",")),
        )
        .expect("write idx_a");
        fs::write(dir_b.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("write cfg_b");

        let detached_index = {
            let CacheSlotLookup::Slot(slot_a) = cache.get_or_insert_slot(lexical_dir_key(&dir_a))
            else {
                panic!("expected slot_a");
            };
            let CachedIndexLookup::Loaded(idx) =
                cache.get_or_load_index(&dir_a, &slot_a, "model.safetensors.index.json")
            else {
                panic!("expected loaded index for dir_a");
            };
            // Drop `slot_a` so dir_a is eligible for eviction while `idx` remains live!
            drop(slot_a);
            idx
        };
        let expected_detached_bytes = estimate_index_payload_bytes(&detached_index);
        assert!(expected_detached_bytes > 1000);

        // Admit dir_b into max_dirs = 1 cache -> evicts dir_a from `state.entries`.
        let CacheSlotLookup::Slot(slot_b) = cache.get_or_insert_slot(lexical_dir_key(&dir_b))
        else {
            panic!("expected slot_b");
        };
        drop(slot_b);
        assert_eq!(cache.len(), 1);
        let live_with_detached = cache.live_bytes();
        assert!(
            live_with_detached >= expected_detached_bytes,
            "detached Arc charge ({expected_detached_bytes} B) must remain accounted in live_bytes ({live_with_detached} B)"
        );

        // Drop the cache itself while caller still holds `detached_index`!
        drop(cache);
        assert_eq!(
            tracker.live_bytes(),
            expected_detached_bytes,
            "after cache drops, live_bytes must equal the exact remaining detached Arc charge"
        );
        // Dropping the last `Arc` releases the final RAII `BudgetPermit` back to 0!
        drop(detached_index);
        assert_eq!(
            tracker.live_bytes(),
            0,
            "live_bytes must return to 0 when the last detached Arc drops"
        );
        remove_temp_dir(&dir_a);
        remove_temp_dir(&dir_b);

        // 2. 16-thread simultaneous cold cache misses on 16 distinct directories under a tight budget
        //    (enough for ~2 concurrent index reservations, forcing contention + eviction/capping):
        let conc_budget = 340 * 1024usize;
        let conc_cache = Arc::new(DirCompanionCache::with_limits_and_budget(
            64,
            64,
            conc_budget,
        ));
        let conc_tracker = conc_cache.budget_tracker();
        let threads = 16usize;
        let mut dirs = Vec::with_capacity(threads);
        for t in 0..threads {
            let d = make_temp_dir(&format!("m1t2_conc_{t}"));
            let s1 = format!("model_t{t}-00001-of-00002.safetensors");
            let s2 = format!("model_t{t}-00002-of-00002.safetensors");
            fs::write(d.join(&s1), b"1234").expect("write s1");
            fs::write(d.join(&s2), b"5678").expect("write s2");
            fs::write(
                d.join("config.json"),
                r#"{"model_type":"qwen3","vocab_size":32000}"#,
            )
            .expect("write cfg");
            fs::write(
                d.join("model.safetensors.index.json"),
                format!("{{\"weight_map\":{{\"a\":\"{s1}\",\"b\":\"{s2}\"}}}}"),
            )
            .expect("write idx");
            dirs.push((d, s1));
        }

        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for (d, s1) in &dirs {
            let cache_c = Arc::clone(&conc_cache);
            let barrier_c = Arc::clone(&barrier);
            let target_c = d.join(s1);
            handles.push(thread::spawn(move || {
                let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
                barrier_c.wait();
                let outcome = enrich_model_with_companions(
                    &mut model,
                    &CompanionEnrichRequest {
                        target_path: &target_c,
                        target_file_bytes: 4,
                        target_file_stat: primary_file_stat(&target_c),
                        allow_companions: true,
                        cache: Some(&cache_c),
                        onnx_external_data: Vec::new(),
                        onnx_external_data_complete: true,
                    },
                );
                assert!(
                    cache_c.live_bytes() <= conc_budget,
                    "live_bytes {} exceeded conc_budget {conc_budget}",
                    cache_c.live_bytes()
                );
                (model, outcome)
            }));
        }

        let mut completed_clean = 0usize;
        for handle in handles {
            let (model, outcome) = handle.join().expect("join thread");
            if !outcome.partial {
                completed_clean += 1;
                assert_eq!(model.package_bytes, Some(8));
            } else {
                assert!(
                    outcome
                        .diagnostics
                        .iter()
                        .any(|d| d.code == "companion_cap_exceeded"),
                    "capped concurrent miss must report companion_cap_exceeded"
                );
            }
        }
        assert!(
            completed_clean >= 1,
            "at least one concurrent thread must complete cleanly under the tight budget"
        );
        assert!(
            conc_cache.peak_live_bytes() <= conc_budget,
            "peak_live_bytes {} exceeded conc_budget {conc_budget} under simultaneous misses",
            conc_cache.peak_live_bytes()
        );
        assert!(conc_cache.peak_live_bytes() > 0);
        drop(conc_cache);
        assert_eq!(
            conc_tracker.live_bytes(),
            0,
            "live_bytes must return to 0 once all threads and cache drop"
        );

        for (d, _) in dirs {
            remove_temp_dir(&d);
        }
    }

    /// Verifies Codex Turn-3 Blocker #2: when the first candidate index (`<prefix>.safetensors.index.json`)
    /// is unresolved (malformed or `> 4 MiB`) and the second candidate (`model.safetensors.index.json`)
    /// lists only the single inspected shard (`count == 1`), `package_bytes` MUST be omitted and
    /// `partial == true` (while canonical multi-shard fallback may still verify independently when applicable).
    #[test]
    fn earlier_unresolved_prefix_index_suppresses_one_member_fallback_index_package_bytes() {
        // Case A: Non-canonical shard `ling.safetensors` with malformed `ling.safetensors.index.json`
        //         AND 1-member `model.safetensors.index.json` listing only `ling.safetensors`.
        let dir_mal = make_temp_dir("b2t3_prefix_malformed_model_1member");
        let target_mal = dir_mal.join("ling.safetensors");
        fs::write(&target_mal, b"12345678").expect("write shard");
        fs::write(dir_mal.join("ling.safetensors.index.json"), b"{BROKEN")
            .expect("write broken prefix index");
        fs::write(
            dir_mal.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t":"ling.safetensors"}}"#,
        )
        .expect("write 1-member model index");

        let mut model_mal = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_mal = enrich_model_with_companions(
            &mut model_mal,
            &CompanionEnrichRequest {
                target_path: &target_mal,
                target_file_bytes: 8,
                target_file_stat: primary_file_stat(&target_mal),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_mal.partial);
        assert!(
            out_mal
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_parse_failed")
        );
        assert!(
            model_mal.package_bytes.is_none(),
            "unresolved prefix index must prevent 1-member model.safetensors.index.json from publishing single-shard package_bytes"
        );
        assert!(!model_mal.sources.contains_key("package_bytes"));

        // Case B: Non-canonical shard `ling.safetensors` with oversized (> 4 MiB) `ling.safetensors.index.json`
        //         AND 1-member `model.safetensors.index.json` listing only `ling.safetensors`.
        let dir_big = make_temp_dir("b2t3_prefix_oversized_model_1member");
        let target_big = dir_big.join("ling.safetensors");
        fs::write(&target_big, b"12345678").expect("write shard");
        let mut oversized = vec![b' '; (COMPANION_JSON_MAX_BYTES as usize) + 64];
        oversized[0] = b'{';
        let last = oversized.len() - 1;
        oversized[last] = b'}';
        fs::write(dir_big.join("ling.safetensors.index.json"), &oversized)
            .expect("write oversized prefix index");
        fs::write(
            dir_big.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t":"ling.safetensors"}}"#,
        )
        .expect("write 1-member model index");

        let mut model_big = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_big = enrich_model_with_companions(
            &mut model_big,
            &CompanionEnrichRequest {
                target_path: &target_big,
                target_file_bytes: 8,
                target_file_stat: primary_file_stat(&target_big),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_big.partial);
        assert!(
            out_big
                .diagnostics
                .iter()
                .any(|d| d.code == "companion_cap_exceeded")
        );
        assert!(
            model_big.package_bytes.is_none(),
            "oversized prefix index must prevent 1-member model.safetensors.index.json from publishing single-shard package_bytes"
        );

        // Case C: Canonical 2-shard pair `custom-00001-of-00002.safetensors` with unresolved
        //         `custom.safetensors.index.json` AND 1-member `model.safetensors.index.json` ->
        //         Step 3 canonical fallback still independently verifies both shards while keeping partial = true!
        let dir_can = make_temp_dir("b2t3_prefix_unresolved_canonical_fallback");
        let c1 = dir_can.join("custom-00001-of-00002.safetensors");
        let c2 = dir_can.join("custom-00002-of-00002.safetensors");
        fs::write(&c1, vec![b'a'; 100]).expect("write c1");
        fs::write(&c2, vec![b'b'; 200]).expect("write c2");
        fs::write(dir_can.join("custom.safetensors.index.json"), b"{BROKEN")
            .expect("write broken prefix index");
        fs::write(
            dir_can.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t":"custom-00001-of-00002.safetensors"}}"#,
        )
        .expect("write 1-member model index");

        let mut model_can = ModelMetadata::new(ModelFormatKind::Safetensors);
        let out_can = enrich_model_with_companions(
            &mut model_can,
            &CompanionEnrichRequest {
                target_path: &c1,
                target_file_bytes: 100,
                target_file_stat: primary_file_stat(&c1),
                allow_companions: true,
                cache: None,
                onnx_external_data: Vec::new(),
                onnx_external_data_complete: true,
            },
        );
        assert!(out_can.partial);
        assert_eq!(
            model_can.shard,
            Some(ModelShard {
                index: 1,
                count: 2,
                complete: true,
            })
        );
        assert_eq!(model_can.package_bytes, Some(300));

        remove_temp_dir(&dir_mal);
        remove_temp_dir(&dir_big);
        remove_temp_dir(&dir_can);
    }

    /// Verifies Codex Turn-3 Major #1: transient JSON parser input buffers (up to 4 MiB each) are
    /// reserved against the shared `BudgetTracker` BEFORE allocation so 10 threads loading ~3.5 MiB
    /// `model.safetensors.index.json` and `tokenizer.json` manifests simultaneously under the default
    /// 8 MiB `DirCompanionCache` budget NEVER exceed `peak_live_bytes() <= 8 MiB`, degrade cleanly
    /// on transient saturation, and release back to `live_bytes() == 0` when dropped.
    #[test]
    fn simultaneous_near_cap_json_loads_budget_transient_buffers_within_8mib() {
        let cache = Arc::new(DirCompanionCache::new());
        let tracker = cache.budget_tracker();
        let threads = 10usize;

        // Build a ~3.5 MiB valid JSON payload template (whitespace-padded before closing brace so
        // disk setup is fast while `file_len` and transient `Vec<u8>` allocation are genuinely ~3.5 MiB).
        let target_payload_bytes = 3_500_000usize;
        let pad_len = target_payload_bytes - 256;
        let padding = " ".repeat(pad_len);

        let mut dirs = Vec::with_capacity(threads);
        for t in 0..threads {
            let d = make_temp_dir(&format!("m1t3_near_cap_{t}"));
            let s1 = format!("nearcap_{t}-00001-of-00002.safetensors");
            let s2 = format!("nearcap_{t}-00002-of-00002.safetensors");
            fs::write(d.join(&s1), b"1234").expect("write s1");
            fs::write(d.join(&s2), b"5678").expect("write s2");
            // Config omits `vocab_size` so lazy `tokenizer.json` (~3.5 MiB) ALSO loads!
            fs::write(d.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("write cfg");
            let idx_json = format!("{{\"weight_map\":{{\"a\":\"{s1}\",\"b\":\"{s2}\"}}{padding}}}");
            assert!(idx_json.len() >= target_payload_bytes - 256);
            fs::write(d.join("model.safetensors.index.json"), &idx_json)
                .expect("write near-cap idx");
            let tok_json =
                format!("{{\"model\":{{\"vocab\":{{\"a\":0,\"b\":1,\"c\":2}}}}{padding}}}");
            assert!(tok_json.len() >= target_payload_bytes - 256);
            fs::write(d.join("tokenizer.json"), &tok_json).expect("write near-cap tok");
            dirs.push((d, s1));
        }

        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for (d, s1) in &dirs {
            let cache_c = Arc::clone(&cache);
            let barrier_c = Arc::clone(&barrier);
            let target_c = d.join(s1);
            handles.push(thread::spawn(move || {
                let mut model = ModelMetadata::new(ModelFormatKind::Safetensors);
                barrier_c.wait();
                let outcome = enrich_model_with_companions(
                    &mut model,
                    &CompanionEnrichRequest {
                        target_path: &target_c,
                        target_file_bytes: 4,
                        target_file_stat: primary_file_stat(&target_c),
                        allow_companions: true,
                        cache: Some(&cache_c),
                        onnx_external_data: Vec::new(),
                        onnx_external_data_complete: true,
                    },
                );
                assert!(
                    cache_c.live_bytes() <= COMPANION_CACHE_MAX_TOTAL_BYTES,
                    "live_bytes {} exceeded 8 MiB ceiling",
                    cache_c.live_bytes()
                );
                (model, outcome)
            }));
        }

        let mut clean_successes = 0usize;
        for handle in handles {
            let (model, outcome) = handle.join().expect("join thread");
            if !outcome.partial {
                clean_successes += 1;
                assert_eq!(model.vocab_size, Some(3));
                assert_eq!(model.package_bytes, Some(8));
            } else {
                assert!(
                    outcome
                        .diagnostics
                        .iter()
                        .any(|d| d.code == "companion_cap_exceeded"),
                    "budget-saturated near-cap load must emit companion_cap_exceeded"
                );
                if model.shard.as_ref().is_some_and(|s| !s.complete) || model.shard.is_none() {
                    assert!(
                        model.package_bytes.is_none(),
                        "budget-saturated unresolved index must omit package_bytes"
                    );
                }
            }
        }
        assert!(
            clean_successes >= 1,
            "at least one thread must parse the 3.5 MiB manifests cleanly within the 8 MiB budget"
        );
        let peak = cache.peak_live_bytes();
        assert!(
            peak >= 3_400_000,
            "peak_live_bytes ({peak}) must include the ~3.5 MiB transient JSON input buffer charge"
        );
        assert!(
            peak <= COMPANION_CACHE_MAX_TOTAL_BYTES,
            "peak_live_bytes ({peak}) must NEVER exceed 8 MiB ({COMPANION_CACHE_MAX_TOTAL_BYTES})"
        );

        drop(cache);
        assert_eq!(
            tracker.live_bytes(),
            0,
            "live_bytes must return to 0 after all threads and cache drop"
        );

        for (d, _) in dirs {
            remove_temp_dir(&d);
        }
    }
}
