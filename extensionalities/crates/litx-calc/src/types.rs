//! Module: glassbox-calc core domain contracts.
//! File: types.rs.
//! Responsibility: Define serializable geometry, hardware, quantization, allocator, placement, receipt, and report types.

use crate::error::CalcError;
use serde::{Deserialize, Serialize};

/// Schema version for [`ProjectionReport`] JSON serialization.
pub const PROJECTION_REPORT_SCHEMA_VERSION: u32 = 1;

/// Schema version required by embedded and user-supplied JSON registries.
pub const REGISTRY_SCHEMA_VERSION: u32 = 1;

/// Completeness grade for model geometry inputs, tracked independently for fit and speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryCompleteness {
    /// All required architectural dimensions were directly observed.
    Exact,
    /// Required dimensions were resolved using explicit, documented assumptions.
    PartialWithAssumptions,
    /// Mandatory dimensions are missing; safe calculation cannot proceed.
    Insufficient,
}

/// High-level model attention/state topology used for receipt matching and presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchitectureKind {
    /// All attention layers use standard full or sliding-window KV caches without recurrent state.
    FullAttention,
    /// Model mixes attention layers with recurrent/SSM layers (for example, Mamba-2 or GDN).
    HybridSsm,
    /// Model uses Multi-Head Latent Attention (MLA) compressed KV cache geometry.
    Mla,
}

/// Per-layer attention or recurrent state geometry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AttentionKind {
    /// Standard full-context Grouped-Query or Multi-Head Attention.
    FullGqa {
        /// Number of key/value heads.
        num_kv_heads: u32,
        /// Key head dimension in elements.
        head_dim_k: u32,
        /// Value head dimension in elements.
        head_dim_v: u32,
    },
    /// Bounded sliding-window attention layer.
    SlidingWindow {
        /// Number of key/value heads.
        num_kv_heads: u32,
        /// Key head dimension in elements.
        head_dim_k: u32,
        /// Value head dimension in elements.
        head_dim_v: u32,
        /// Maximum retained context window per sequence in tokens.
        window_size: u64,
    },
    /// Multi-Head Latent Attention (DeepSeek-style compressed KV cache).
    Mla {
        /// Compressed KV latent rank.
        kv_lora_rank: u32,
        /// Decoupled RoPE key head dimension.
        qk_rope_head_dim: u32,
        /// Non-RoPE key head dimension.
        qk_nope_head_dim: u32,
        /// Value head dimension.
        v_head_dim: u32,
        /// Alignment/padding bytes appended per cached token entry.
        pad_bytes: u32,
    },
    /// Fixed-size recurrent or State-Space Model (SSM) layer.
    Recurrent {
        /// Short convolution channel width.
        conv_channels: u64,
        /// Short convolution kernel length.
        conv_kernel: u32,
        /// Recurrent hidden state element count per sequence.
        state_elements: u64,
        /// Storage byte width per recurrent state element.
        state_dtype_bytes: u32,
    },
    /// Feed-forward-only block (`-` dense MLP or `E` MoE) with zero KV cache and zero recurrent state.
    None,
}

/// Per-layer feed-forward network structure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FfnKind {
    /// Standard dense feed-forward network.
    Dense,
    /// Mixture-of-Experts feed-forward network.
    MoE {
        /// Total routed experts in the layer.
        num_experts: u32,
        /// Routed experts activated per token.
        top_k: u32,
        /// Always-active shared experts in the layer.
        shared_experts: u32,
        /// Parameter count for one routed expert, when directly known.
        params_per_routed_expert: Option<u64>,
        /// Parameter count for one shared expert, when directly known.
        params_per_shared_expert: Option<u64>,
    },
}

/// Authoritative structural description for one transformer or hybrid layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerGeometry {
    /// Zero-based layer index within the model.
    pub layer_index: u32,
    /// Attention or recurrent state geometry for this layer.
    pub attention: AttentionKind,
    /// Feed-forward network structure for this layer.
    pub ffn: FfnKind,
}

/// Weight container format for an observed model artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFormat {
    /// GGUF container (single file or split shard group).
    Gguf,
    /// Safetensors container (single file or sharded index group).
    Safetensors,
}

/// Primary observed model artifact (single file or grouped shard set).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedArtifact {
    /// Stable identifier for this artifact group.
    pub artifact_id: String,
    /// Human-readable label shown in projection rows.
    pub display_label: String,
    /// Member filenames belonging to this artifact group.
    pub filenames: Vec<String>,
    /// Recognized quantization identifier, if known.
    pub quant_id: Option<String>,
    /// Exact total file size on disk or remote repository in bytes.
    pub exact_bytes: u64,
    /// Container format.
    pub format: ArtifactFormat,
    /// True when the artifact spans multiple shard files.
    pub is_sharded: bool,
    /// Total number of shards in the complete group (`1` for unsharded files).
    pub shard_count: u32,
    /// Provenance explaining how shard membership was determined.
    pub membership_source: String,
    /// Exact unpadded tensor payload bytes when observed from container headers.
    pub tensor_payload_bytes: Option<u64>,
    /// Largest single tensor payload size in bytes when observed from container headers.
    #[serde(default)]
    pub largest_tensor_bytes: Option<u64>,
    /// True when `largest_tensor_bytes` was observed from only a subset of shards (a lower bound).
    #[serde(default)]
    pub largest_tensor_is_lower_bound: bool,
    /// Largest file size in bytes among shards whose tensor headers were not inspected.
    #[serde(default)]
    pub uninspected_max_shard_bytes: Option<u64>,
}

/// Non-LLM auxiliary artifact (vision projector, draft head, or adapter) tracked separately.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuxiliaryArtifact {
    /// Auxiliary kind (for example, `"mmproj"`, `"vision_tower"`, `"draft"`, `"lora"`).
    pub kind: String,
    /// Observed filename.
    pub filename: String,
    /// Exact artifact size in bytes.
    pub bytes: u64,
    /// Whether the target workload requires loading this artifact alongside weights.
    pub required_for_workload: bool,
}

/// Normalized architectural and artifact geometry consumed by allocator and forecaster engines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelGeometry {
    /// Human-readable model name.
    pub display_name: String,
    /// Source repository ID (`org/repo`) or local filesystem path.
    pub source_ref: String,
    /// Normalized architecture family (for example, `"llama"`, `"qwen3"`, `"deepseek_v3"`).
    pub architecture_family: String,
    /// Explicit reasoning-model signal from capability or template metadata, never filename alone.
    pub is_reasoning_model: Option<bool>,
    /// Evidence explaining how `is_reasoning_model` was determined.
    pub reasoning_evidence: Option<String>,
    /// Total model parameter count.
    pub total_params: u64,
    /// Active parameter count per token for MoE models.
    pub active_params: Option<u64>,
    /// Embedding and output-head parameter count when known.
    pub embedding_params: Option<u64>,
    /// Hidden dimension size (`d_model`).
    pub hidden_size: u64,
    /// Vocabulary size when observed.
    pub vocab_size: Option<u64>,
    /// Additional resident bytes required for vision towers or auxiliary modules.
    pub vision_or_aux_bytes: u64,
    /// Authoritative per-layer geometry list.
    pub layers: Vec<LayerGeometry>,
    /// Maximum supported context length in tokens.
    pub max_position_embeddings: u64,
    /// Completeness grade for memory-fit sizing.
    pub fit_completeness: GeometryCompleteness,
    /// Completeness grade for speed forecasting.
    pub speed_completeness: GeometryCompleteness,
    /// Explicit assumptions applied during normalization.
    pub assumptions: Vec<String>,
    /// Observed primary model weight artifacts.
    pub observed_artifacts: Vec<ObservedArtifact>,
    /// Observed auxiliary artifacts excluded from primary LLM variant rows.
    pub auxiliary_artifacts: Vec<AuxiliaryArtifact>,
}

impl ModelGeometry {
    /// Returns the total number of normalized layers in this model geometry.
    ///
    /// Accepts `&self`. Returns the layer count as `u32`, saturating at `u32::MAX` if exceeded.
    /// Cannot fail.
    pub fn num_layers(&self) -> u32 {
        u32::try_from(self.layers.len()).unwrap_or(u32::MAX)
    }

    /// Counts layers using full-context grouped-query or multi-head attention.
    ///
    /// Accepts `&self`. Returns the number of [`AttentionKind::FullGqa`] layers as `u32`.
    /// Cannot fail.
    pub fn full_attention_layers(&self) -> u32 {
        let count = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.attention, AttentionKind::FullGqa { .. }))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    /// Counts layers using bounded sliding-window attention.
    ///
    /// Accepts `&self`. Returns the number of [`AttentionKind::SlidingWindow`] layers as `u32`.
    /// Cannot fail.
    pub fn sliding_window_layers(&self) -> u32 {
        let count = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.attention, AttentionKind::SlidingWindow { .. }))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    /// Counts layers using Multi-Head Latent Attention (MLA).
    ///
    /// Accepts `&self`. Returns the number of [`AttentionKind::Mla`] layers as `u32`.
    /// Cannot fail.
    pub fn mla_layers(&self) -> u32 {
        let count = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.attention, AttentionKind::Mla { .. }))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    /// Counts layers using fixed-state recurrent or SSM blocks.
    ///
    /// Accepts `&self`. Returns the number of [`AttentionKind::Recurrent`] layers as `u32`.
    /// Cannot fail.
    pub fn recurrent_ssm_layers(&self) -> u32 {
        let count = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.attention, AttentionKind::Recurrent { .. }))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    /// Counts cache-free, state-free feed-forward-only layers.
    ///
    /// Accepts `&self`. Returns the number of [`AttentionKind::None`] layers as `u32`.
    /// Cannot fail.
    pub fn feed_forward_only_layers(&self) -> u32 {
        let count = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.attention, AttentionKind::None))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    /// Reports whether any layer in the model uses a Mixture-of-Experts FFN.
    ///
    /// Accepts `&self`. Returns `true` if at least one layer has [`FfnKind::MoE`], otherwise `false`.
    /// Cannot fail.
    pub fn is_moe(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(layer.ffn, FfnKind::MoE { .. }))
    }

    /// Derives the coarse [`ArchitectureKind`] classification from per-layer geometry.
    ///
    /// Accepts `&self`. Returns [`ArchitectureKind::Mla`] if any MLA layer is present,
    /// [`ArchitectureKind::HybridSsm`] if any recurrent/SSM layer is present, or
    /// [`ArchitectureKind::FullAttention`] otherwise. Cannot fail.
    pub fn architecture_kind(&self) -> ArchitectureKind {
        if self.mla_layers() > 0 {
            ArchitectureKind::Mla
        } else if self.recurrent_ssm_layers() > 0 {
            ArchitectureKind::HybridSsm
        } else {
            ArchitectureKind::FullAttention
        }
    }
}

/// One physical discrete GPU or tensor-parallel rank memory and bandwidth specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuRank {
    /// Zero-based rank index.
    pub rank_index: u32,
    /// Human-readable device name.
    pub name: String,
    /// Total installed VRAM (or rank working memory) in bytes.
    pub vram_total_bytes: u64,
    /// Usable memory available to inference after OS/driver reserve in bytes.
    pub vram_usable_bytes: u64,
    /// Sustained effective memory bandwidth in GB/s, if known.
    pub sustained_bw_gb_s: Option<f64>,
    /// Specification peak memory bandwidth in GB/s, if known.
    pub peak_bw_gb_s: Option<f64>,
}

/// Physical memory topology of a target machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MemoryTopology {
    /// Single unified memory architecture (Apple Silicon, DGX Spark GB10, integrated UMA).
    Unified {
        /// Total installed physical RAM in bytes.
        total_bytes: u64,
        /// GPU-addressable working set cap in bytes.
        gpu_working_set_bytes: u64,
        /// Sustained effective memory bandwidth in GB/s, if known.
        sustained_bw_gb_s: Option<f64>,
        /// Specification peak memory bandwidth in GB/s, if known.
        peak_bw_gb_s: Option<f64>,
    },
    /// Discrete GPU rank(s) (or multi-node TP ranks) with optional host RAM pool.
    Discrete {
        /// Ordered list of physical GPU ranks.
        gpu_ranks: Vec<GpuRank>,
        /// Total installed host system RAM in bytes (`0` when ranks own all node RAM).
        host_ram_total_bytes: u64,
        /// Usable host RAM available for runtime and optional layer offload in bytes.
        host_ram_usable_bytes: u64,
        /// Host system RAM memory bandwidth in GB/s, if known.
        host_ram_bw_gb_s: Option<f64>,
        /// Host-to-device PCIe transfer bandwidth in GB/s, if known.
        pcie_bw_gb_s: Option<f64>,
    },
}

/// Per-precision compute throughput ceilings in TFLOP/s (or TOP/s for INT8).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComputeCeilings {
    /// Dense FP16/BF16 matrix throughput in TFLOP/s.
    pub fp16_bf16_tflops: Option<f64>,
    /// Dense FP8 matrix throughput in TFLOP/s.
    pub fp8_tflops: Option<f64>,
    /// Dense native FP4 matrix throughput in TFLOP/s.
    pub fp4_tflops: Option<f64>,
    /// Integer INT8/DP4A throughput in TOP/s.
    pub int8_dp4a_tflops: Option<f64>,
}

/// Provenance confidence level of a [`HardwareProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeConfidence {
    /// Memory and device characteristics were directly probed without fallback guesses.
    Exact,
    /// Only partial host characteristics (such as RAM/disk) could be probed.
    Partial,
    /// User explicitly supplied hardware overrides via CLI flags.
    ManualOverride,
    /// Loaded from a declarative hardware preset registry.
    DeclarativePreset,
}

/// Complete physical capacity, bandwidth, and compute description of a target host.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfile {
    /// Stable profile identifier (for example, `"psychedervish"`, `"glytchbot-1"`).
    pub profile_id: String,
    /// Human-readable machine description.
    pub display_name: String,
    /// Unified or discrete memory topology.
    pub memory_topology: MemoryTopology,
    /// Multi-rank collective interconnect bandwidth in GB/s (for example, RoCE/NVLink).
    pub interconnect_bw_gb_s: Option<f64>,
    /// Multi-rank collective latency in microseconds.
    pub interconnect_latency_us: Option<f64>,
    /// Sequential NVMe/storage read throughput in GB/s.
    pub nvme_read_gb_s: Option<f64>,
    /// Per-precision compute ceilings.
    pub compute_ceilings: ComputeCeilings,
    /// Hardware-accelerated quantization tags supported natively (for example, `"FP8"`, `"NVFP4"`).
    pub supported_hw_quants: Vec<String>,
    /// Available local free disk space in bytes, when probed or supplied.
    pub free_disk_bytes: Option<u64>,
    /// Provenance confidence for this hardware profile.
    pub probe_confidence: ProbeConfidence,
    /// Supplemental factual notes explaining capacity or topology conventions.
    pub notes: Vec<String>,
}

impl HardwareProfile {
    /// Checks whether this host natively accelerates the given quantization tag.
    ///
    /// Accepts `&self` and a quantization identifier `quant_id` (matched ASCII case-insensitively).
    /// Returns `true` when `supported_hw_quants` contains a match, otherwise `false`.
    /// Cannot fail.
    pub fn supports_hw_quant(&self, quant_id: &str) -> bool {
        self.supported_hw_quants
            .iter()
            .any(|supported| supported.eq_ignore_ascii_case(quant_id))
    }

    /// Reports whether this hardware profile uses a single unified memory pool.
    ///
    /// Accepts `&self`. Returns `true` for [`MemoryTopology::Unified`] and `false` for
    /// [`MemoryTopology::Discrete`]. Cannot fail.
    pub fn is_unified(&self) -> bool {
        matches!(self.memory_topology, MemoryTopology::Unified { .. })
    }

    /// Returns the number of GPU ranks present in this profile (`1` for unified hosts).
    ///
    /// Accepts `&self`. Returns `1` for [`MemoryTopology::Unified`] or `gpu_ranks.len()` for
    /// [`MemoryTopology::Discrete`]. Cannot fail.
    pub fn gpu_rank_count(&self) -> usize {
        match &self.memory_topology {
            MemoryTopology::Unified { .. } => 1,
            MemoryTopology::Discrete { gpu_ranks, .. } => gpu_ranks.len(),
        }
    }

    /// Computes total usable GPU/accelerator working memory across all ranks with checked math.
    ///
    /// Accepts `&self`. Returns total usable bytes as `Result<u64, CalcError>`.
    /// Returns [`CalcError::ArithmeticOverflow`] if summing rank capacities overflows `u64`.
    pub fn total_gpu_usable_bytes(&self) -> Result<u64, CalcError> {
        match &self.memory_topology {
            MemoryTopology::Unified {
                gpu_working_set_bytes,
                ..
            } => Ok(*gpu_working_set_bytes),
            MemoryTopology::Discrete { gpu_ranks, .. } => {
                let mut total = 0_u64;
                for rank in gpu_ranks {
                    total = total.checked_add(rank.vram_usable_bytes).ok_or(
                        CalcError::ArithmeticOverflow {
                            context: "total_gpu_usable_bytes",
                        },
                    )?;
                }
                Ok(total)
            }
        }
    }
}

/// Primary decode execution bottleneck class for a quantization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelRegime {
    /// Standard memory-bandwidth-bound GPU or unified-memory matvec kernels.
    GpuBandwidthBound,
    /// Low-bit dequantization compute-bound kernels without native hardware matrix support.
    LowBitComputeBound,
    /// Hardware-accelerated native FP4 tensor-core execution.
    NativeFp4Accelerated,
}

/// Single-counted quantization specification from `quant_catalog.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantSpec {
    /// Canonical quantization identifier (for example, `"Q4_K_M"`, `"NVFP4"`).
    pub quant_id: String,
    /// Human-readable display label.
    pub display_name: String,
    /// Effective bits per weight.
    pub effective_bits_per_weight: f64,
    /// Whether `effective_bits_per_weight` already includes block scale/zero-point metadata.
    pub includes_scales: bool,
    /// Fractional scale overhead added only when `includes_scales == false` (must be `0.0` when `true`).
    pub external_scale_overhead_fraction: f64,
    /// Bottleneck execution regime governing speed forecasting.
    pub kernel_regime: KernelRegime,
    /// Optional fraction of weights kept in BF16/FP16 (for example, embeddings/norms/lm_head).
    pub unquantized_keep_bf16_fraction: Option<f64>,
    /// Deterministic ordering rank (lower ranks higher in catalog listings).
    pub priority_rank: u32,
    /// Optional hardware acceleration requirement matching [`HardwareProfile::supported_hw_quants`].
    pub hardware_requirement: Option<String>,
    /// Concise, factual size and precision trade-off note with zero hype slogans.
    pub trade_off_note: String,
}

impl QuantSpec {
    /// Computes single-counted effective bits per weight including external scales when absent.
    ///
    /// Accepts `&self`. Returns `self.effective_bits_per_weight` directly when
    /// `self.includes_scales` is `true`, or `self.effective_bits_per_weight * (1.0 + self.external_scale_overhead_fraction)`
    /// when `self.includes_scales` is `false`. Cannot fail.
    pub fn total_effective_bits_per_weight(&self) -> f64 {
        if self.includes_scales {
            self.effective_bits_per_weight
        } else {
            self.effective_bits_per_weight * (1.0 + self.external_scale_overhead_fraction)
        }
    }

    /// Checks whether this quantization format's hardware requirement is met by `host`.
    ///
    /// Accepts `&self` and `host: &HardwareProfile`. Returns `true` when no hardware requirement
    /// is declared or `host` natively supports it, otherwise `false`. Cannot fail.
    pub fn is_supported_on(&self, host: &HardwareProfile) -> bool {
        match &self.hardware_requirement {
            Some(required) => host.supports_hw_quant(required),
            None => true,
        }
    }
}

/// Supported KV cache element storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvQuantFormat {
    /// Unquantized 16-bit floating-point KV cache (`2.0` B/elem).
    F16,
    /// 8-bit floating-point KV cache (`1.0` B/elem).
    Fp8,
    /// Block-quantized Q8_0 KV cache (`34 / 32` B/elem).
    Q8_0,
    /// Block-quantized Q4_0 KV cache (`18 / 32` B/elem).
    Q4_0,
    /// MLX affine 4-bit group-64 KV cache (`36 / 64` B/elem).
    MlxAffine4BitG64,
}

impl KvQuantFormat {
    /// Returns the exact effective storage footprint per KV tensor element in bytes.
    ///
    /// Accepts `self`. Returns exact bytes per element (`2.0`, `1.0`, `34.0 / 32.0`,
    /// `18.0 / 32.0`, or `36.0 / 64.0`). Cannot fail.
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Fp8 => 1.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4_0 => 18.0 / 32.0,
            Self::MlxAffine4BitG64 => 36.0 / 64.0,
        }
    }

    /// Returns the canonical lowercase identifier for this KV cache format.
    ///
    /// Accepts `self`. Returns a static string slice (`"f16"`, `"fp8"`, `"q8_0"`, `"q4_0"`,
    /// or `"mlx_affine_4bit_g64"`). Cannot fail.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::MlxAffine4BitG64 => "mlx_affine_4bit_g64",
        }
    }
}

/// Static closed engine allocator model governing memory reservations and offload rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllocatorModel {
    /// Native `llama.cpp` runner with unified shared KV cache (`--kv-unified`).
    LlamaCppUnified,
    /// Native `llama.cpp` runner with partitioned per-slot KV cache reservations.
    LlamaCppPartitioned,
    /// Containerized/CUDA `vLLM` server using PagedAttention and CUDA graph capture.
    VllmPaged,
    /// Apple Silicon MLX unified-memory runner.
    MlxUnified,
}

impl AllocatorModel {
    /// Reports whether this engine allocator supports partial GPU-to-host-RAM layer offload.
    ///
    /// Accepts `self`. Returns `true` for `LlamaCppUnified` and `LlamaCppPartitioned`, and
    /// `false` for `VllmPaged` and `MlxUnified`. Cannot fail.
    pub fn supports_ram_offload(self) -> bool {
        matches!(self, Self::LlamaCppUnified | Self::LlamaCppPartitioned)
    }

    /// Selects the default KV cache quantization format for this allocator on `host`.
    ///
    /// Accepts `self` and `host: &HardwareProfile`. Returns `Q8_0` for `llama.cpp`, `Fp8` for
    /// `vLLM` on FP8-capable hosts (otherwise `F16`), and `MlxAffine4BitG64` for MLX. Cannot fail.
    pub fn default_kv_quant(self, host: &HardwareProfile) -> KvQuantFormat {
        match self {
            Self::LlamaCppUnified | Self::LlamaCppPartitioned => KvQuantFormat::Q8_0,
            Self::VllmPaged => {
                if host.supports_hw_quant("FP8") {
                    KvQuantFormat::Fp8
                } else {
                    KvQuantFormat::F16
                }
            }
            Self::MlxUnified => KvQuantFormat::MlxAffine4BitG64,
        }
    }

    /// Returns the canonical CLI/receipt engine identifier string for this allocator.
    ///
    /// Accepts `self`. Returns `"llamacpp"`, `"llamacpp-partitioned"`, `"vllm"`, or `"mlx"`.
    /// Cannot fail.
    pub fn engine_id(self) -> &'static str {
        match self {
            Self::LlamaCppUnified => "llamacpp",
            Self::LlamaCppPartitioned => "llamacpp-partitioned",
            Self::VllmPaged => "vllm",
            Self::MlxUnified => "mlx",
        }
    }
}

/// Reference task profile controlling task-duration prompt/output token counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskProfile {
    /// Standard chat workload (8,192 input + 4,096 output tokens).
    StandardChat,
    /// Reasoning workload (20,480 input + 20,480 thinking + 5,120 visible tokens).
    Reasoning,
}

/// User-selected workload parameters evaluated against a model and hardware profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadSpec {
    /// Target per-request context length in tokens.
    pub target_ctx: u64,
    /// Target number of concurrent chats/sequences (`Q`).
    pub concurrency: u32,
    /// KV cache quantization format.
    pub kv_quant: KvQuantFormat,
    /// Reference task profile for duration estimates.
    pub task_profile: TaskProfile,
    /// Opt-in `--no-mmap` duplication scenario flag (false by default).
    pub mmap_duplication_case: bool,
    /// Whether speculative decoding state branching is enabled.
    pub enable_speculative: bool,
    /// Extra recurrent state copies reserved when speculative decoding is active.
    pub speculative_extra_state_copies: u32,
    /// Retained recurrent checkpoints per sequence (for prefix caching/branching).
    pub retained_checkpoints_per_seq: u32,
    /// Micro-batch token count used for activation scratch sizing.
    pub micro_batch_tokens: u64,
}

impl Default for WorkloadSpec {
    /// Builds the default desktop workload (`32,768` context, `1` chat, `Q8_0` KV, standard chat).
    ///
    /// Accepts no arguments. Returns a valid default [`WorkloadSpec`]. Cannot fail.
    fn default() -> Self {
        Self {
            target_ctx: 32_768,
            concurrency: 1,
            kv_quant: KvQuantFormat::Q8_0,
            task_profile: TaskProfile::StandardChat,
            mmap_duplication_case: false,
            enable_speculative: false,
            speculative_extra_state_copies: 0,
            retained_checkpoints_per_seq: 0,
            micro_batch_tokens: 512,
        }
    }
}

impl WorkloadSpec {
    /// Validates that context, concurrency, and micro-batch sizes are strictly positive.
    ///
    /// Accepts `&self`. Returns `Ok(())` when all fields are positive, or
    /// [`CalcError::InvalidWorkload`] when any required field is zero.
    pub fn validate(&self) -> Result<(), CalcError> {
        if self.target_ctx == 0 {
            return Err(CalcError::InvalidWorkload {
                detail: "target_ctx must be at least 1".to_string(),
            });
        }
        if self.concurrency == 0 {
            return Err(CalcError::InvalidWorkload {
                detail: "concurrency must be at least 1".to_string(),
            });
        }
        if self.micro_batch_tokens == 0 {
            return Err(CalcError::InvalidWorkload {
                detail: "micro_batch_tokens must be at least 1".to_string(),
            });
        }
        Ok(())
    }
}

/// Physical memory pool category tracked inside [`PoolBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    /// One discrete GPU or tensor-parallel rank memory pool.
    GpuRank,
    /// Shared CPU+GPU unified memory pool.
    Unified,
    /// Host CPU system RAM pool.
    HostRam,
}

/// Detailed byte accounting for one physical memory pool or GPU rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolBudget {
    /// Stable pool identifier (for example, `"gpu:0"`, `"unified"`, `"host_ram"`).
    pub pool_id: String,
    /// Pool category.
    pub kind: PoolKind,
    /// Installed physical capacity in bytes.
    pub capacity_bytes: u64,
    /// Usable capacity after OS/driver/engine working-set ceiling in bytes.
    pub usable_bytes: u64,
    /// Resident model weight bytes placed in this pool.
    pub weights_bytes: u64,
    /// Resident vision or auxiliary module bytes placed in this pool.
    pub aux_bytes: u64,
    /// Tensor bytes replicated across ranks (for example, embeddings/norms in TP).
    pub replicated_tensor_bytes: u64,
    /// Reserved or active KV cache bytes in this pool.
    pub kv_cache_bytes: u64,
    /// Recurrent/SSM state bytes (live + reserved + speculative + checkpoints).
    pub recurrent_state_bytes: u64,
    /// Engine/runtime/container baseline overhead in bytes.
    pub runtime_overhead_bytes: u64,
    /// Activation and kernel compute scratch bytes.
    pub compute_scratch_bytes: u64,
    /// Captured execution graph memory (for example, CUDA graphs).
    pub graph_bytes: u64,
    /// Collective communication staging buffer bytes (for example, NCCL/RoCE).
    pub comm_bytes: u64,
    /// Temporary tensor repacking or loading scratch bytes during startup.
    pub load_scratch_bytes: u64,
    /// Opt-in `--no-mmap` resident duplication bytes (`0` unless explicitly enabled).
    pub mmap_duplication_bytes: u64,
    /// Temporary graph-capture scratch bytes during startup.
    pub capture_scratch_bytes: u64,
    /// Steady-state loaded serving peak in bytes.
    pub serving_peak_bytes: u64,
    /// Startup/loading/capture peak in bytes.
    pub startup_peak_bytes: u64,
    /// Stricter of `serving_peak_bytes` and `startup_peak_bytes` governing fit.
    pub binding_peak_bytes: u64,
    /// Signed remaining headroom (`usable_bytes as i64 - binding_peak_bytes as i64`; negative means overflow).
    pub headroom_bytes: i64,
    /// Virtual memory mapped bytes (populated for unified memory residency tracking).
    pub mapped_bytes: Option<u64>,
    /// Physical resident bytes (populated for unified memory residency tracking).
    pub physical_resident_bytes: Option<u64>,
    /// GPU-visible bytes (populated for unified memory residency tracking).
    pub gpu_visible_bytes: Option<u64>,
}

/// Internal memory placement verdict mapped through the Jargon Firewall before display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// All active pools fit with headroom at or above the tight-fit margin.
    Fits,
    /// All active pools fit within usable capacity, but headroom is below the tight-fit margin.
    TightFit,
    /// GPU memory overflows, allocator supports offload, and remaining layers fit in host RAM.
    RamOffloadSlow,
    /// Model does not fit within allowed memory pools for the chosen allocator.
    DoesNotFit,
}

/// Per-pool memory placement plan produced by an allocator evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlacementPlan {
    /// Engine allocator model that produced this plan.
    pub allocator: AllocatorModel,
    /// Monotonic placement verdict.
    pub verdict: Verdict,
    /// Margin threshold separating [`Verdict::Fits`] from [`Verdict::TightFit`] in bytes.
    pub tight_margin_bytes: u64,
    /// Per-rank discrete GPU pool budgets (empty on single-pool unified hosts).
    pub gpu_pools: Vec<PoolBudget>,
    /// Unified memory pool budget (populated on single-pool unified hosts).
    pub unified_pool: Option<PoolBudget>,
    /// Host CPU RAM pool budget (populated on discrete hosts when modeled).
    pub host_ram: Option<PoolBudget>,
    /// Number of transformer/hybrid layers placed on GPU/accelerator memory.
    pub gpu_layers_offloaded: u32,
    /// Total layers in the model.
    pub total_layers: u32,
    /// Fraction of layers resident on GPU (`gpu_layers_offloaded / total_layers`).
    pub alpha_gpu: f64,
    /// Maximum achievable context length for one single request in tokens.
    pub max_single_request_ctx: u64,
    /// Guaranteed per-request context length at target concurrency `Q` in tokens.
    pub guaranteed_ctx_at_concurrency: u64,
    /// Full-attention KV cache footprint per token across all full-attention layers in bytes.
    pub kv_bytes_per_token_full: u64,
    /// Recurrent/SSM state bytes required per active sequence.
    pub recurrent_state_per_seq_bytes: u64,
    /// Required disk/NVMe storage footprint for model files in bytes.
    pub nvme_disk_footprint_bytes: u64,
    /// Bytes streamed from NVMe per decode step (`0` when weights fit in VRAM/RAM).
    pub nvme_inference_fetch_bytes_per_step: u64,
    /// Identifier of the physical pool with the tightest headroom.
    pub binding_pool_id: String,
    /// Signed headroom of the binding pool in bytes.
    pub headroom_bytes: i64,
    /// Factual allocator notes surfaced in `--verbose` and JSON output.
    pub notes: Vec<String>,
}

/// Internal evidence classification for [`SpeedForecast`] (hidden behind Jargon Firewall in default text).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceSource {
    /// Direct match to one or more single-run calibration receipts.
    MeasuredMatch,
    /// Single-axis log-linear interpolation strictly inside a bracket of calibration receipts.
    Interpolated,
    /// Bottleneck-specific regime derating applied to hardware bandwidth/compute ceilings.
    RegimeEstimated,
    /// Only the theoretical roofline ceiling could be computed.
    CeilingOnly,
    /// Host memory bandwidth is unknown; numeric speed estimates cannot be computed.
    UnknownBandwidth,
}

/// Inclusive low-to-high throughput range in tokens per second.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeedRange {
    /// Conservative lower bound in tokens per second.
    pub low_tok_s: f64,
    /// Upper bound in tokens per second.
    pub high_tok_s: f64,
}

/// Reference task completion duration estimate in minutes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TaskDurationEstimate {
    /// Lower-bound completion time in minutes (at `high_tok_s`).
    pub minutes_low: f64,
    /// Upper-bound completion time in minutes (at `low_tok_s`).
    pub minutes_high: f64,
    /// Prompt/input token count modeled for the reference task.
    pub input_tokens: u64,
    /// Total output token count modeled (thinking + visible when reasoning applies).
    pub output_tokens: u64,
    /// Modeled hidden/chain-of-thought token count when reasoning applies.
    pub thinking_tokens: Option<u64>,
    /// Modeled visible answer token count when reasoning applies.
    pub visible_tokens: Option<u64>,
    /// Whether duration includes reasoning/thinking generation.
    pub includes_thinking: bool,
}

/// Two-number (`Theoretical` + `Estimated`) throughput and latency forecast.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedForecast {
    /// Theoretical per-sequence decode ceiling in tokens per second.
    pub theoretical_per_seq_tok_s: Option<f64>,
    /// Theoretical aggregate decode ceiling across concurrency `Q` in tokens per second.
    pub theoretical_aggregate_tok_s: Option<f64>,
    /// Theoretical prompt prefill ceiling in tokens per second.
    pub theoretical_prefill_tok_s: Option<f64>,
    /// Estimated per-sequence decode range in tokens per second.
    pub estimated_per_seq_tok_s: Option<SpeedRange>,
    /// Estimated aggregate decode range across concurrency `Q` in tokens per second.
    pub estimated_aggregate_tok_s: Option<SpeedRange>,
    /// Estimated prompt prefill range in tokens per second.
    pub estimated_prefill_tok_s: Option<SpeedRange>,
    /// Estimated time to first streamed token in milliseconds.
    pub ttft_ms: Option<f64>,
    /// Estimated time to first visible answer token in milliseconds (for reasoning models).
    pub ttvt_ms: Option<f64>,
    /// Reference task completion duration in minutes, when the task fits in supported context.
    pub task_duration: Option<TaskDurationEstimate>,
    /// Plain explanation when `task_duration` is unavailable on a fitting row.
    #[serde(default)]
    pub task_duration_unavailable_reason: Option<String>,
    /// Provenance classification for this forecast.
    pub evidence_source: EvidenceSource,
    /// Single-run calibration receipt IDs used when `evidence_source` is receipt-backed.
    pub receipt_ids: Vec<String>,
    /// Bottleneck regime labels applied when `evidence_source` is `RegimeEstimated`.
    pub regime_bounds_used: Vec<String>,
    /// Plain explanation when speed could not be estimated.
    pub unknown_reason: Option<String>,
}

/// Whether a projection row comes from an observed artifact or an analytical quant projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowOrigin {
    /// Directly observed file or complete shard group in the target repo or local path.
    Observed,
    /// Analytically projected quantization tier derived from model geometry and `QuantSpec`.
    Projected,
}

/// One candidate row in a [`ProjectionReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectionRow {
    /// Stable row identifier used for sorting and recommendation pointers.
    pub row_id: String,
    /// Display label for the `Version` column (for example, `"Q4_K_M (projected)"`).
    pub display_label: String,
    /// Whether this row is observed or analytically projected.
    pub origin: RowOrigin,
    /// Quantization identifier applied to this row.
    pub quant_id: String,
    /// Backing [`ObservedArtifact::artifact_id`] when `origin == RowOrigin::Observed`.
    pub artifact_id: Option<String>,
    /// Total download or disk footprint in bytes.
    pub download_bytes: u64,
    /// Whether `download_bytes` fits in `hardware.free_disk_bytes` (`None` if free disk is unknown).
    pub disk_fits: Option<bool>,
    /// Per-pool memory placement plan and verdict.
    pub placement: PlacementPlan,
    /// Two-number throughput and latency forecast.
    pub speed: SpeedForecast,
    /// Factual trade-off note for this quantization tier.
    pub trade_off_note: String,
    /// Row-specific warnings (for example, insufficient free disk space).
    pub warnings: Vec<String>,
}

/// Resolved execution setup metadata included in [`ProjectionReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupSummary {
    /// Primary allocator evaluated for default rows.
    pub primary_allocator: AllocatorModel,
    /// Whether engine-comparison rows (for example, `vLLM`) were included.
    pub compare_engines: bool,
    /// Normalized workload specification.
    pub workload: WorkloadSpec,
    /// Effective target context after capping to `model.max_position_embeddings`.
    pub effective_ctx: u64,
    /// True when requested `workload.target_ctx` exceeded model maximum and was capped.
    pub ctx_capped_to_model_max: bool,
}

/// Top-level canonical JSON report (`schema_version: 1`) emitted by `glassbox calc modelfit`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectionReport {
    /// Versioned schema identifier (always `1`).
    pub schema_version: u32,
    /// Normalized model geometry and observed artifacts.
    pub model: ModelGeometry,
    /// Target hardware profile used for evaluation.
    pub hardware: HardwareProfile,
    /// Resolved allocator and workload parameters.
    pub setup: SetupSummary,
    /// Ordered candidate projection rows.
    pub rows: Vec<ProjectionRow>,
    /// Optional identifier of the recommended row, if any row fits cleanly.
    pub recommended_row_id: Option<String>,
    /// Report-level factual warnings.
    pub warnings: Vec<String>,
}

impl ProjectionReport {
    /// Constructs a new [`ProjectionReport`] pinned to [`PROJECTION_REPORT_SCHEMA_VERSION`].
    ///
    /// Accepts normalized `model`, `hardware`, `setup`, `rows`, `recommended_row_id`, and
    /// `warnings`. Returns a schema-v1 [`ProjectionReport`]. Cannot fail.
    pub fn new(
        model: ModelGeometry,
        hardware: HardwareProfile,
        setup: SetupSummary,
        rows: Vec<ProjectionRow>,
        recommended_row_id: Option<String>,
        warnings: Vec<String>,
    ) -> Self {
        Self {
            schema_version: PROJECTION_REPORT_SCHEMA_VERSION,
            model,
            hardware,
            setup,
            rows,
            recommended_row_id,
            warnings,
        }
    }
}

/// Prompt prefix cache state recorded on a single-run calibration receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheState {
    /// No prompt prefix reuse; full prompt prefilled from scratch.
    Cold,
    /// Prompt prefix cache hit active during measurement.
    WarmPrefix,
}

/// Decode throughput accounting scope recorded on a single-run calibration receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeScope {
    /// Measured decode rate is per individual sequence/chat.
    PerSequence,
    /// Measured decode rate is aggregate throughput summed across all concurrent sequences.
    Aggregate,
}

/// Explicit metric definitions bound to a single-run calibration receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptMetricDefinitions {
    /// Whether `tg_tok_s` is reported per sequence or as aggregate concurrency throughput.
    pub decode_scope: DecodeScope,
    /// Exact definition of time to first streamed token (`ttft_ms`).
    pub ttft_definition: String,
    /// Optional definition of time to first visible answer token (`ttvt_ms`) for reasoning models.
    pub ttvt_definition: Option<String>,
}

/// Single-run empirical benchmark receipt enforcing one-run provenance (`ADR-003`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReceipt {
    /// Globally unique identifier for this single-run receipt.
    pub receipt_id: String,
    /// Auditable source reference (benchmark archive path, log ID, or report anchor).
    pub source_ref: String,
    /// Single individual benchmark run identifier; mixed runs are structurally prohibited.
    pub run_id: String,
    /// Optional per-metric prefill run identifier; when present, must equal `run_id` (`ADR-003`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_run_id: Option<String>,
    /// Optional per-metric decode run identifier; when present, must equal `run_id` (`ADR-003`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tg_run_id: Option<String>,
    /// Declarative host profile ID on which the run executed.
    pub host_profile_id: String,
    /// Inference engine identifier (`"llamacpp"`, `"vllm"`, `"mlx"`, etc.).
    pub engine: String,
    /// Exact engine version or commit tag.
    pub engine_version: String,
    /// Normalized model family identifier.
    pub model_family: String,
    /// Coarse architecture category (`full_attention`, `hybrid_ssm`, or `mla`).
    pub architecture_kind: ArchitectureKind,
    /// Quantization identifier tested in this run.
    pub quant: String,
    /// Canonical list of effective runtime flags affecting memory or speed.
    pub effective_flags: Vec<String>,
    /// Prompt length in tokens.
    pub prompt_tokens: u64,
    /// Generated output length in tokens.
    pub gen_tokens: u64,
    /// Concurrent sequence count (`Q >= 1`).
    pub concurrency: u32,
    /// Prefix cache state (`cold` or `warm_prefix`).
    pub cache_state: CacheState,
    /// Metric definitions governing how throughput and latency fields were measured.
    pub metric_definitions: ReceiptMetricDefinitions,
    /// Measured prompt-processing throughput in tokens per second (finite, `> 0.0`).
    pub pp_tok_s: f64,
    /// Measured token-generation throughput in tokens per second (finite, `> 0.0`).
    pub tg_tok_s: f64,
    /// Optional measured time to first streamed token in milliseconds (finite, `> 0.0`).
    pub ttft_ms: Option<f64>,
    /// Optional measured time to first visible token in milliseconds (finite, `> 0.0`).
    pub ttvt_ms: Option<f64>,
    /// Optional measured startup allocation peak in MiB (finite, `> 0.0`).
    pub startup_peak_mib: Option<f64>,
    /// Optional measured steady-state serving peak in MiB (finite, `> 0.0`).
    pub serving_peak_mib: Option<f64>,
}

/// Versioned container for declarative hardware profiles (`hardware_profiles.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareProfileRegistry {
    /// Registry schema version (must equal [`REGISTRY_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Declarative hardware profile entries.
    pub profiles: Vec<HardwareProfile>,
}

impl HardwareProfileRegistry {
    /// Looks up a declarative hardware profile by `profile_id` (ASCII case-insensitive).
    ///
    /// Accepts `&self` and `profile_id: &str`. Returns `Some(&HardwareProfile)` when found,
    /// or `None` if absent. Cannot fail.
    pub fn find(&self, profile_id: &str) -> Option<&HardwareProfile> {
        let needle = profile_id.trim();
        self.profiles
            .iter()
            .find(|profile| profile.profile_id.eq_ignore_ascii_case(needle))
    }
}

/// Versioned container for quantization specifications (`quant_catalog.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantCatalog {
    /// Registry schema version (must equal [`REGISTRY_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Ordered quantization catalog entries.
    pub quants: Vec<QuantSpec>,
}

impl QuantCatalog {
    /// Looks up a quantization specification by `quant_id` (ASCII case-insensitive).
    ///
    /// Accepts `&self` and `quant_id: &str`. Returns `Some(&QuantSpec)` when found,
    /// or `None` if absent. Cannot fail.
    pub fn find(&self, quant_id: &str) -> Option<&QuantSpec> {
        let needle = quant_id.trim();
        self.quants
            .iter()
            .find(|spec| spec.quant_id.eq_ignore_ascii_case(needle))
    }
}

/// Versioned container for single-run calibration receipts (`calibration_receipts.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReceiptRegistry {
    /// Registry schema version (must equal [`REGISTRY_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Single-run calibration receipt entries (empty in Milestone 1 before VS0 promotion).
    pub receipts: Vec<CalibrationReceipt>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a sample unified hardware profile for unit testing domain helpers.
    ///
    /// Accepts `supported_hw_quants: Vec<String>`. Returns a deterministic [`HardwareProfile`].
    /// Cannot fail.
    fn sample_unified_host(supported_hw_quants: Vec<String>) -> HardwareProfile {
        HardwareProfile {
            profile_id: "test-unified".to_string(),
            display_name: "Test Unified Host".to_string(),
            memory_topology: MemoryTopology::Unified {
                total_bytes: 64 * 1024 * 1024 * 1024,
                gpu_working_set_bytes: 48 * 1024 * 1024 * 1024,
                sustained_bw_gb_s: Some(200.0),
                peak_bw_gb_s: Some(250.0),
            },
            interconnect_bw_gb_s: None,
            interconnect_latency_us: None,
            nvme_read_gb_s: Some(5.0),
            compute_ceilings: ComputeCeilings::default(),
            supported_hw_quants,
            free_disk_bytes: Some(100 * 1024 * 1024 * 1024),
            probe_confidence: ProbeConfidence::DeclarativePreset,
            notes: Vec::new(),
        }
    }

    #[test]
    /// Verifies `KvQuantFormat::bytes_per_element` returns exact fractional byte widths.
    ///
    /// Accepts no arguments. Returns `()` after asserting all five KV formats. Panics on mismatch.
    fn kv_quant_bytes_per_element_exact() {
        assert_eq!(KvQuantFormat::F16.bytes_per_element(), 2.0);
        assert_eq!(KvQuantFormat::Fp8.bytes_per_element(), 1.0);
        assert!((KvQuantFormat::Q8_0.bytes_per_element() - 34.0 / 32.0).abs() < 1e-12);
        assert!((KvQuantFormat::Q4_0.bytes_per_element() - 18.0 / 32.0).abs() < 1e-12);
        assert!((KvQuantFormat::MlxAffine4BitG64.bytes_per_element() - 36.0 / 64.0).abs() < 1e-12);
    }

    #[test]
    /// Verifies `AllocatorModel` offload eligibility and host-aware default KV quantization.
    ///
    /// Accepts no arguments. Returns `()` after checking all four allocators. Panics on mismatch.
    fn allocator_model_offload_and_kv_defaults() {
        let no_fp8_host = sample_unified_host(vec![]);
        let fp8_host = sample_unified_host(vec!["FP8".to_string(), "NVFP4".to_string()]);

        assert!(AllocatorModel::LlamaCppUnified.supports_ram_offload());
        assert!(AllocatorModel::LlamaCppPartitioned.supports_ram_offload());
        assert!(!AllocatorModel::VllmPaged.supports_ram_offload());
        assert!(!AllocatorModel::MlxUnified.supports_ram_offload());

        assert_eq!(
            AllocatorModel::LlamaCppUnified.default_kv_quant(&no_fp8_host),
            KvQuantFormat::Q8_0
        );
        assert_eq!(
            AllocatorModel::VllmPaged.default_kv_quant(&no_fp8_host),
            KvQuantFormat::F16
        );
        assert_eq!(
            AllocatorModel::VllmPaged.default_kv_quant(&fp8_host),
            KvQuantFormat::Fp8
        );
        assert_eq!(
            AllocatorModel::MlxUnified.default_kv_quant(&no_fp8_host),
            KvQuantFormat::MlxAffine4BitG64
        );
    }

    #[test]
    /// Verifies `ModelGeometry` derived layer counts, MoE detection, and architecture classification.
    ///
    /// Accepts no arguments. Returns `()` after asserting derived counts across hybrid/MLA shapes.
    /// Panics on mismatch.
    fn model_geometry_derived_counts_and_classification() {
        let mut geom = ModelGeometry {
            display_name: "Test Hybrid".to_string(),
            source_ref: "org/test-hybrid".to_string(),
            architecture_family: "qwen3_next".to_string(),
            is_reasoning_model: None,
            reasoning_evidence: None,
            total_params: 30_000_000_000,
            active_params: Some(3_000_000_000),
            embedding_params: Some(500_000_000),
            hidden_size: 4096,
            vocab_size: Some(151_936),
            vision_or_aux_bytes: 0,
            layers: vec![
                LayerGeometry {
                    layer_index: 0,
                    attention: AttentionKind::FullGqa {
                        num_kv_heads: 8,
                        head_dim_k: 128,
                        head_dim_v: 128,
                    },
                    ffn: FfnKind::Dense,
                },
                LayerGeometry {
                    layer_index: 1,
                    attention: AttentionKind::SlidingWindow {
                        num_kv_heads: 8,
                        head_dim_k: 128,
                        head_dim_v: 128,
                        window_size: 4096,
                    },
                    ffn: FfnKind::MoE {
                        num_experts: 64,
                        top_k: 8,
                        shared_experts: 1,
                        params_per_routed_expert: None,
                        params_per_shared_expert: None,
                    },
                },
                LayerGeometry {
                    layer_index: 2,
                    attention: AttentionKind::Recurrent {
                        conv_channels: 8192,
                        conv_kernel: 4,
                        state_elements: 262_144,
                        state_dtype_bytes: 4,
                    },
                    ffn: FfnKind::Dense,
                },
            ],
            max_position_embeddings: 131_072,
            fit_completeness: GeometryCompleteness::Exact,
            speed_completeness: GeometryCompleteness::PartialWithAssumptions,
            assumptions: Vec::new(),
            observed_artifacts: Vec::new(),
            auxiliary_artifacts: Vec::new(),
        };

        assert_eq!(geom.num_layers(), 3);
        assert_eq!(geom.full_attention_layers(), 1);
        assert_eq!(geom.sliding_window_layers(), 1);
        assert_eq!(geom.recurrent_ssm_layers(), 1);
        assert_eq!(geom.mla_layers(), 0);
        assert!(geom.is_moe());
        assert_eq!(geom.architecture_kind(), ArchitectureKind::HybridSsm);

        geom.layers.push(LayerGeometry {
            layer_index: 3,
            attention: AttentionKind::Mla {
                kv_lora_rank: 512,
                qk_rope_head_dim: 64,
                qk_nope_head_dim: 128,
                v_head_dim: 128,
                pad_bytes: 0,
            },
            ffn: FfnKind::Dense,
        });
        assert_eq!(geom.mla_layers(), 1);
        assert_eq!(geom.architecture_kind(), ArchitectureKind::Mla);
    }

    #[test]
    /// Verifies `QuantSpec::total_effective_bits_per_weight` enforces single-counted scales.
    ///
    /// Accepts no arguments. Returns `()` after checking `includes_scales` true vs false.
    /// Panics on mismatch.
    fn quant_spec_single_counts_scales() {
        let included = QuantSpec {
            quant_id: "Q8_0".to_string(),
            display_name: "Q8_0".to_string(),
            effective_bits_per_weight: 8.5,
            includes_scales: true,
            external_scale_overhead_fraction: 0.0,
            kernel_regime: KernelRegime::GpuBandwidthBound,
            unquantized_keep_bf16_fraction: None,
            priority_rank: 10,
            hardware_requirement: None,
            trade_off_note: "8-bit block quantization.".to_string(),
        };
        assert!((included.total_effective_bits_per_weight() - 8.5).abs() < 1e-12);

        let external = QuantSpec {
            quant_id: "FP8".to_string(),
            display_name: "FP8".to_string(),
            effective_bits_per_weight: 8.0,
            includes_scales: false,
            external_scale_overhead_fraction: 0.02,
            kernel_regime: KernelRegime::GpuBandwidthBound,
            unquantized_keep_bf16_fraction: None,
            priority_rank: 20,
            hardware_requirement: Some("FP8".to_string()),
            trade_off_note: "8-bit float with separate scales.".to_string(),
        };
        assert!((external.total_effective_bits_per_weight() - 8.16).abs() < 1e-12);
    }

    #[test]
    /// Verifies `WorkloadSpec::validate` accepts defaults and rejects zero fields.
    ///
    /// Accepts no arguments. Returns `()` after validating boundary cases. Panics on mismatch.
    fn workload_spec_validation_rejects_zeros() {
        assert!(WorkloadSpec::default().validate().is_ok());

        let zero_ctx = WorkloadSpec {
            target_ctx: 0,
            ..WorkloadSpec::default()
        };
        assert!(matches!(
            zero_ctx.validate(),
            Err(CalcError::InvalidWorkload { .. })
        ));

        let zero_chats = WorkloadSpec {
            concurrency: 0,
            ..WorkloadSpec::default()
        };
        assert!(matches!(
            zero_chats.validate(),
            Err(CalcError::InvalidWorkload { .. })
        ));

        let zero_batch = WorkloadSpec {
            micro_batch_tokens: 0,
            ..WorkloadSpec::default()
        };
        assert!(matches!(
            zero_batch.validate(),
            Err(CalcError::InvalidWorkload { .. })
        ));
    }

    #[test]
    /// Verifies `HardwareProfile::total_gpu_usable_bytes` detects `u64` overflow cleanly.
    ///
    /// Accepts no arguments. Returns `()` after testing checked rank summation. Panics on mismatch.
    fn hardware_profile_checked_gpu_usable_bytes_overflow() {
        let host = HardwareProfile {
            profile_id: "overflow-test".to_string(),
            display_name: "Overflow Test".to_string(),
            memory_topology: MemoryTopology::Discrete {
                gpu_ranks: vec![
                    GpuRank {
                        rank_index: 0,
                        name: "Rank 0".to_string(),
                        vram_total_bytes: u64::MAX,
                        vram_usable_bytes: u64::MAX,
                        sustained_bw_gb_s: None,
                        peak_bw_gb_s: None,
                    },
                    GpuRank {
                        rank_index: 1,
                        name: "Rank 1".to_string(),
                        vram_total_bytes: 1,
                        vram_usable_bytes: 1,
                        sustained_bw_gb_s: None,
                        peak_bw_gb_s: None,
                    },
                ],
                host_ram_total_bytes: 0,
                host_ram_usable_bytes: 0,
                host_ram_bw_gb_s: None,
                pcie_bw_gb_s: None,
            },
            interconnect_bw_gb_s: None,
            interconnect_latency_us: None,
            nvme_read_gb_s: None,
            compute_ceilings: ComputeCeilings::default(),
            supported_hw_quants: Vec::new(),
            free_disk_bytes: None,
            probe_confidence: ProbeConfidence::ManualOverride,
            notes: Vec::new(),
        };

        assert!(matches!(
            host.total_gpu_usable_bytes(),
            Err(CalcError::ArithmeticOverflow { .. })
        ));
    }
}
