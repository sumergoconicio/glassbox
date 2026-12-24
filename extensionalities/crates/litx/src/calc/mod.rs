//! Module: glassbox-cli local LLM inference calculator orchestration.
//! File: calc/mod.rs.
//! Responsibility: Define `glassbox calc modelfit` CLI arguments, validate flags and registries, route local vs. Hugging Face targets, and render text or JSON v1 reports.

pub(crate) mod format_json;
pub(crate) mod format_text;
pub(crate) mod hf;
pub(crate) mod local;
pub(crate) mod net_policy;
pub(crate) mod probe;

use clap::{Args, Subcommand, ValueEnum};
use glassbox_calc::variants::{
    exact_gguf_file_type_label, is_gguf_shard_path, parse_gguf_shard_ordinal,
};
use glassbox_calc::{
    AllocatorModel, ArtifactFormat, CalcError, ComputeCeilings, GeometryCompleteness, GpuRank,
    HardwareProfile, HardwareProfileRegistry, KvQuantFormat, MemoryTopology, ModelGeometry,
    NormalizeConfigRequest, ObservedArtifact, ProbeConfidence, ProjectionReport, QuantCatalog,
    RawFileEntry, ReportRequest, TaskProfile, WorkloadSpec, build_projection_report,
    group_file_tree, infer_quant_id_from_filename, load_embedded_hardware_profiles,
    load_embedded_quant_catalog, normalize_from_gguf, normalize_from_hf_config,
    parse_hardware_profiles_json,
};
use glassbox_inspect::models::{GgufScanCoverage, LocalPackageFacts, ModelFormatKind};
use hf::{CalcIoError, HfClientConfig, HfMetadataBundle};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::future::Future;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// One gibibyte in bytes (`1,073,741,824`).
const GIB: u64 = 1024 * 1024 * 1024;
/// Maximum file size permitted for user-supplied `--profile-file` JSON (`4 MiB`).
const MAX_REGISTRY_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Top-level arguments for `glassbox calc`.
#[derive(Debug, Args)]
pub struct CalcArgs {
    /// Calculator subcommand to execute.
    #[command(subcommand)]
    pub command: CalcCommand,
}

/// Subcommands available under `glassbox calc`.
#[derive(Debug, Subcommand)]
pub enum CalcCommand {
    /// Estimate memory fit, chat context length, and speed for a Hugging Face or local LLM.
    Modelfit(ModelfitArgs),
}

/// CLI engine allocator selector for `glassbox calc modelfit --engine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CalcEngineArg {
    /// Native `llama.cpp` runner with unified shared KV cache (default).
    #[value(name = "llamacpp")]
    Llamacpp,
    /// Native `llama.cpp` runner with partitioned per-slot KV caches.
    #[value(name = "llamacpp-partitioned")]
    LlamacppPartitioned,
    /// Containerized/CUDA `vLLM` server using PagedAttention.
    #[value(name = "vllm")]
    Vllm,
    /// Apple Silicon unified-memory MLX runner.
    #[value(name = "mlx")]
    Mlx,
}

impl From<CalcEngineArg> for AllocatorModel {
    /// Converts a CLI [`CalcEngineArg`] into its domain [`AllocatorModel`].
    ///
    /// Accepts `value: CalcEngineArg`. Returns the matching [`AllocatorModel`].
    /// Performs no I/O and cannot fail.
    fn from(value: CalcEngineArg) -> Self {
        match value {
            CalcEngineArg::Llamacpp => Self::LlamaCppUnified,
            CalcEngineArg::LlamacppPartitioned => Self::LlamaCppPartitioned,
            CalcEngineArg::Vllm => Self::VllmPaged,
            CalcEngineArg::Mlx => Self::MlxUnified,
        }
    }
}

/// CLI KV cache quantization selector for `glassbox calc modelfit --kv-quant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CalcKvQuantArg {
    /// 16-bit floating-point KV cache (`f16`).
    #[value(name = "f16")]
    F16,
    /// 8-bit floating-point KV cache (`fp8`).
    #[value(name = "fp8")]
    Fp8,
    /// 8-bit block-quantized KV cache (`q8_0`).
    #[value(name = "q8_0")]
    Q8_0,
    /// 4-bit block-quantized KV cache (`q4_0`).
    #[value(name = "q4_0")]
    Q4_0,
    /// MLX affine 4-bit group-64 KV cache (`mlx-4bit`).
    #[value(name = "mlx-4bit")]
    Mlx4Bit,
}

impl From<CalcKvQuantArg> for KvQuantFormat {
    /// Converts a CLI [`CalcKvQuantArg`] into its domain [`KvQuantFormat`].
    ///
    /// Accepts `value: CalcKvQuantArg`. Returns the matching [`KvQuantFormat`].
    /// Performs no I/O and cannot fail.
    fn from(value: CalcKvQuantArg) -> Self {
        match value {
            CalcKvQuantArg::F16 => Self::F16,
            CalcKvQuantArg::Fp8 => Self::Fp8,
            CalcKvQuantArg::Q8_0 => Self::Q8_0,
            CalcKvQuantArg::Q4_0 => Self::Q4_0,
            CalcKvQuantArg::Mlx4Bit => Self::MlxAffine4BitG64,
        }
    }
}

/// CLI output format selector for `glassbox calc modelfit --format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CalcFormatArg {
    /// Jargon-firewalled 99-column text report (default).
    Text,
    /// Deterministic `ProjectionReport` schema v1 JSON document.
    Json,
}

/// CLI reference task profile selector for `glassbox calc modelfit --task`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CalcTaskArg {
    /// Standard chat workload (8K input + 4K output tokens).
    Chat,
    /// Reasoning workload (20K input + 25K total thinking and visible output tokens).
    Reasoning,
}

/// Arguments for `glassbox calc modelfit <TARGET> [FLAGS]`.
#[derive(Debug, Clone, Args)]
pub struct ModelfitArgs {
    /// Hugging Face URL (`https://huggingface.co/org/repo`), repo ID (`org/repo`), or local path.
    pub target: String,
    /// Target per-request context length (accepts integer or `8k`, `32k`, `128k`, `1m`).
    #[arg(long, default_value = "32768")]
    pub ctx: String,
    /// Target simultaneous chats / concurrent sequences (`Q >= 1`).
    #[arg(long, alias = "concurrency", default_value_t = 1)]
    pub chats: u32,
    /// Static engine allocator model (`llamacpp`, `llamacpp-partitioned`, `vllm`, `mlx`).
    #[arg(long, value_enum, default_value_t = CalcEngineArg::Llamacpp)]
    pub engine: CalcEngineArg,
    /// Append companion engine comparison rows (for example `vllm` alongside `llamacpp`).
    #[arg(long, default_value_t = false)]
    pub compare_engines: bool,
    /// Optional KV cache quantization override (`f16`, `fp8`, `q8_0`, `q4_0`, `mlx-4bit`).
    #[arg(long, value_enum)]
    pub kv_quant: Option<CalcKvQuantArg>,
    /// Named declarative host profile from embedded or `--profile-file` registry.
    #[arg(long)]
    pub host: Option<String>,
    /// Manual discrete GPU VRAM size override (for example `12G`, `24GiB`).
    #[arg(long)]
    pub vram: Option<String>,
    /// Manual host system RAM size override (for example `32G`, `64GiB`).
    #[arg(long)]
    pub ram: Option<String>,
    /// Manual unified memory pool size override (for example `48G`, `128GiB`).
    #[arg(long)]
    pub unified: Option<String>,
    /// Reference task profile (`chat` or `reasoning`; auto-detects reasoning when omitted).
    #[arg(long, value_enum)]
    pub task: Option<CalcTaskArg>,
    /// Model explicit `--no-mmap` memory duplication scenario during startup.
    #[arg(long, default_value_t = false)]
    pub no_mmap: bool,
    /// Output format (`text` or `json`).
    #[arg(long, value_enum, default_value_t = CalcFormatArg::Text)]
    pub format: CalcFormatArg,
    /// Append engineering pool math, bottleneck regimes, and latency breakdowns in text output.
    #[arg(long, default_value_t = false)]
    pub verbose: bool,
    /// Forbid network access; fails with exit code 1 for remote Hugging Face targets.
    #[arg(long, default_value_t = false)]
    pub offline: bool,
    /// Optional path to a custom `hardware_profiles.json` registry override.
    #[arg(long)]
    pub profile_file: Option<PathBuf>,
}

/// Validated numeric and flag overrides derived from [`ModelfitArgs`].
struct ValidatedOptions {
    target_ctx: u64,
    concurrency: u32,
    vram_bytes: Option<u64>,
    ram_bytes: Option<u64>,
    unified_bytes: Option<u64>,
    is_local: bool,
    canonical_hf_repo: Option<String>,
}

/// Loaded calculator registries (quant catalog and hardware profiles).
struct LoadedRegistries {
    quant_catalog: QuantCatalog,
    hardware_profiles: HardwareProfileRegistry,
}

/// Executes a parsed `glassbox calc` subcommand, writes formatted output, and returns the exit code.
///
/// Accepts `args: CalcArgs`. Runs `modelfit` using production environment configuration (zero
/// test loopback overrides), writes the rendered text or JSON v1 report to stdout on success, or
/// prints a plain-English error diagnostic to stderr on failure. Returns `0` for any valid
/// calculation (including `Does not fit` verdicts), `1` for CLI usage/argument/registry errors,
/// or `2` for target/data/network failures.
pub fn run_calc_command(args: CalcArgs) -> i32 {
    match args.command {
        CalcCommand::Modelfit(modelfit_args) => {
            let hf_cfg = HfClientConfig::from_env();
            match execute_modelfit(&modelfit_args, &hf_cfg, None) {
                Ok(report) => {
                    match write_report(&report, modelfit_args.format, modelfit_args.verbose) {
                        Ok(()) => 0,
                        Err(err) => {
                            eprintln!("error: {err}");
                            err.exit_code
                        }
                    }
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    err.exit_code
                }
            }
        }
    }
}

/// Runs the end-to-end `calc modelfit` pipeline and returns a [`ProjectionReport`].
///
/// Accepts `args: &ModelfitArgs`, `hf_cfg: &HfClientConfig`, and an optional pre-probed
/// `probed_host_override: Option<HardwareProfile>` (used in tests to inject deterministic host
/// topologies). Validates CLI flags and registries offline before probing hardware or touching the
/// network, starts a single-threaded Tokio runtime strictly for remote Hugging Face targets, and
/// builds a schema-v1 [`ProjectionReport`]. Returns `Err(CalcIoError)` with exit code `1` for
/// usage/conflict/registry errors or exit code `2` for target/metadata/network errors.
pub(crate) fn execute_modelfit(
    args: &ModelfitArgs,
    hf_cfg: &HfClientConfig,
    probed_host_override: Option<HardwareProfile>,
) -> Result<ProjectionReport, CalcIoError> {
    let registries = load_registries(args)?;
    let validated = validate_cli_options(args)?;
    let primary_allocator: AllocatorModel = args.engine.into();

    if let Some(kv_arg) = args.kv_quant {
        validate_kv_quant_for_allocator(primary_allocator, kv_arg.into())?;
    }

    let disk_probe_path = validated.is_local.then(|| Path::new(args.target.as_str()));
    let host = resolve_hardware_profile(
        args,
        &validated,
        &registries.hardware_profiles,
        disk_probe_path,
        probed_host_override,
    )?;

    let kv_quant = match args.kv_quant {
        Some(kv_arg) => kv_arg.into(),
        None => primary_allocator.default_kv_quant(&host),
    };

    let (geometry, extra_warnings) = if validated.is_local {
        resolve_local_geometry(Path::new(&args.target))?
    } else {
        let repo_id = validated
            .canonical_hf_repo
            .as_deref()
            .ok_or_else(|| CalcIoError::usage("invalid_hf_target", "Invalid target repository."))?;
        resolve_hf_geometry(repo_id, hf_cfg)?
    };

    if geometry.fit_completeness == GeometryCompleteness::Insufficient {
        return Err(CalcIoError::target(
            "insufficient_geometry",
            "Model metadata does not include enough architecture dimensions to size memory safely.",
        ));
    }

    let task_profile = match args.task {
        Some(CalcTaskArg::Chat) => TaskProfile::StandardChat,
        Some(CalcTaskArg::Reasoning) => TaskProfile::Reasoning,
        None => {
            if geometry.is_reasoning_model == Some(true) {
                TaskProfile::Reasoning
            } else {
                TaskProfile::StandardChat
            }
        }
    };

    let workload = WorkloadSpec {
        target_ctx: validated.target_ctx,
        concurrency: validated.concurrency,
        kv_quant,
        task_profile,
        mmap_duplication_case: args.no_mmap,
        ..WorkloadSpec::default()
    };

    let request = ReportRequest {
        geometry: &geometry,
        host: &host,
        workload: &workload,
        primary_allocator,
        compare_engines: args.compare_engines,
        catalog: &registries.quant_catalog,
        is_local_source: validated.is_local,
    };

    let mut report = build_projection_report(&request).map_err(map_calc_error)?;
    for warning in extra_warnings {
        if !report.warnings.contains(&warning) {
            report.warnings.push(warning);
        }
    }

    Ok(report)
}

/// Controller-only prepared model target shared across every host in `--fleet --fit <TARGET>`.
///
/// Resolved once on the controller before polling any fleet hosts so targets and credentials
/// are never transmitted remotely and geometry, workload parameters, task profile, and quant
/// catalog stay strictly frozen across static and live host evaluations.
#[derive(Debug, Clone)]
pub(crate) struct PreparedTarget {
    /// Sanitized display label safe for inclusion in `glassbox.sysinfo/v1` `fit.target`.
    pub target_label: String,
    /// Normalized architectural geometry resolved once from local files or Hugging Face.
    pub geometry: ModelGeometry,
    /// Non-fatal warnings collected during target resolution.
    pub warnings: Vec<String>,
    /// Embedded single-counted quantization catalog frozen for all host pairs.
    pub quant_catalog: QuantCatalog,
    /// True when resolved strictly offline from a local file or directory.
    pub is_local: bool,
    /// Validated per-request target context length (`>= 1`).
    pub target_ctx: u64,
    /// Validated concurrent chat count (`>= 1`).
    pub concurrency: u32,
    /// Primary static engine allocator model.
    pub primary_allocator: AllocatorModel,
    /// Optional explicit KV cache quantization override (`None` uses allocator/host default).
    pub explicit_kv_quant: Option<KvQuantFormat>,
    /// Frozen reference task profile (`StandardChat` or `Reasoning`).
    pub task_profile: TaskProfile,
}

/// Parameters controlling controller-side target preparation for `--fleet --fit <TARGET>`.
#[derive(Debug, Clone)]
pub(crate) struct FitTargetRequest<'a> {
    /// Local path, Hugging Face repo ID (`org/repo`), or Hugging Face URL.
    pub target: &'a str,
    /// Requested context length string (supports `k`/`m` suffixes; default `"32768"`).
    pub ctx: &'a str,
    /// Requested concurrent chats (`>= 1`; default `1`).
    pub chats: u32,
    /// Engine allocator (`llamacpp`, `llamacpp-partitioned`, `vllm`, or `mlx`).
    pub engine: CalcEngineArg,
    /// Optional explicit KV quantization override.
    pub kv_quant: Option<CalcKvQuantArg>,
}

/// Resolves and freezes a controller-only [`PreparedTarget`] once for `--fleet --fit <TARGET>`.
///
/// Validates `--chats`, `--ctx`, `--engine`, and `--kv-quant` offline before touching disk or
/// network. Only an explicit remote Hugging Face target authorizes bounded HF metadata requests;
/// local targets run strictly offline. Never exposes URL credentials in `target_label`.
/// Accepts `req: &FitTargetRequest<'_>` and `hf_cfg: &HfClientConfig`.
/// Returns [`PreparedTarget`] or [`CalcIoError`].
pub(crate) fn prepare_fit_target(
    req: &FitTargetRequest<'_>,
    hf_cfg: &HfClientConfig,
) -> Result<PreparedTarget, CalcIoError> {
    if req.chats == 0 {
        return Err(CalcIoError::usage(
            "invalid_chats",
            "--chats must be at least 1.",
        ));
    }
    let target_ctx = parse_token_count(req.ctx)?;
    let primary_allocator: AllocatorModel = req.engine.into();
    let explicit_kv_quant = req.kv_quant.map(KvQuantFormat::from);
    if let Some(kv) = explicit_kv_quant {
        validate_kv_quant_for_allocator(primary_allocator, kv)?;
    }

    let quant_catalog = load_embedded_quant_catalog().map_err(|err| {
        CalcIoError::usage(
            "invalid_quant_catalog",
            format!("Failed to load quantization catalog: {err}"),
        )
    })?;

    let is_local = local::is_likely_local_target(req.target);
    let (geometry, warnings, raw_label) = if is_local {
        let (geom, warns) = resolve_local_geometry(Path::new(req.target))?;
        let label = geom.display_name.clone();
        (geom, warns, label)
    } else {
        let repo_id = hf::parse_hf_repo_id(req.target)?;
        let (geom, warns) = resolve_hf_geometry(&repo_id, hf_cfg)?;
        (geom, warns, repo_id)
    };

    if geometry.fit_completeness == GeometryCompleteness::Insufficient {
        return Err(CalcIoError::target(
            "insufficient_geometry",
            "Model metadata does not include enough architecture dimensions to size memory safely.",
        ));
    }

    let task_profile = if geometry.is_reasoning_model == Some(true) {
        TaskProfile::Reasoning
    } else {
        TaskProfile::StandardChat
    };

    let target_label = crate::sysinfo::frame::sanitize_message(&raw_label);

    Ok(PreparedTarget {
        target_label,
        geometry,
        warnings,
        quant_catalog,
        is_local,
        target_ctx,
        concurrency: req.chats,
        primary_allocator,
        explicit_kv_quant,
        task_profile,
    })
}

/// Renders a [`ProjectionReport`] as text or JSON v1 and writes it cleanly to stdout.
///
/// Accepts `report: &ProjectionReport`, `format: CalcFormatArg`, and `verbose: bool`. Returns
/// `Ok(())` once stdout is written and flushed, or `Err(CalcIoError)` if JSON serialization or
/// stdout writing fails.
fn write_report(
    report: &ProjectionReport,
    format: CalcFormatArg,
    verbose: bool,
) -> Result<(), CalcIoError> {
    let rendered = match format {
        CalcFormatArg::Text => format_text::render_projection_text(report, verbose),
        CalcFormatArg::Json => format_json::render_projection_json(report).map_err(|err| {
            CalcIoError::target(
                "json_render_failed",
                format!("Failed to serialize projection report as JSON: {err}"),
            )
        })?,
    };
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(rendered.as_bytes()).map_err(|err| {
        CalcIoError::target(
            "stdout_write_failed",
            format!("Failed to write output: {err}"),
        )
    })?;
    if !rendered.ends_with('\n') {
        stdout.write_all(b"\n").map_err(|err| {
            CalcIoError::target(
                "stdout_write_failed",
                format!("Failed to write output: {err}"),
            )
        })?;
    }
    stdout.flush().map_err(|err| {
        CalcIoError::target(
            "stdout_flush_failed",
            format!("Failed to flush output: {err}"),
        )
    })?;
    Ok(())
}

/// Loads embedded and user-overridden JSON registries offline with strict schema validation.
///
/// Accepts `args: &ModelfitArgs`. Reads optional `--profile-file` up to
/// [`MAX_REGISTRY_FILE_BYTES`] (`4 MiB`) and validates every entry via `glassbox-calc`. Returns
/// [`LoadedRegistries`] or `Err(CalcIoError)` with exit code `1` on I/O, size, or schema errors.
fn load_registries(args: &ModelfitArgs) -> Result<LoadedRegistries, CalcIoError> {
    let quant_catalog = load_embedded_quant_catalog().map_err(|err| {
        CalcIoError::usage(
            "invalid_quant_catalog",
            format!("Failed to load quantization catalog: {err}"),
        )
    })?;

    let hardware_profiles = match args.profile_file.as_deref() {
        Some(path) => {
            let raw = read_bounded_utf8_file(path, "--profile-file")?;
            parse_hardware_profiles_json(&raw).map_err(|err| {
                CalcIoError::usage(
                    "invalid_profile_file",
                    format!("Invalid --profile-file registry: {err}"),
                )
            })?
        }
        None => load_embedded_hardware_profiles().map_err(|err| {
            CalcIoError::usage(
                "invalid_hardware_profiles",
                format!("Failed to load hardware profiles: {err}"),
            )
        })?,
    };

    Ok(LoadedRegistries {
        quant_catalog,
        hardware_profiles,
    })
}

/// Reads a UTF-8 JSON registry file safely up to [`MAX_REGISTRY_FILE_BYTES`].
///
/// Accepts filesystem `path: &Path` and user-facing `flag_name: &str`. Returns the UTF-8 string
/// contents, or `Err(CalcIoError)` (exit code `1`) if the file cannot be opened, exceeds `4 MiB`,
/// or is not valid UTF-8.
fn read_bounded_utf8_file(path: &Path, flag_name: &str) -> Result<String, CalcIoError> {
    let file = File::open(path).map_err(|err| {
        CalcIoError::usage(
            "registry_file_unreadable",
            format!("Could not read {flag_name}: {err}"),
        )
    })?;
    let mut buf = Vec::new();
    file.take(MAX_REGISTRY_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| {
            CalcIoError::usage(
                "registry_file_unreadable",
                format!("Could not read {flag_name}: {err}"),
            )
        })?;
    if buf.len() as u64 > MAX_REGISTRY_FILE_BYTES {
        return Err(CalcIoError::usage(
            "registry_file_too_large",
            format!("{flag_name} exceeds the 4 MiB registry size limit."),
        ));
    }
    String::from_utf8(buf).map_err(|_| {
        CalcIoError::usage(
            "registry_file_invalid_utf8",
            format!("{flag_name} must be valid UTF-8 JSON."),
        )
    })
}

/// Validates numeric CLI arguments, flag conflicts, and offline/remote routing constraints.
///
/// Accepts `args: &ModelfitArgs`. Enforces positive `--ctx` and `--chats`, valid `--vram`/`--ram`/
/// `--unified` byte sizes, mutual-exclusion conflicts (`--host` vs. memory flags, `--unified` vs.
/// `--vram`/`--ram`), and `--offline` rejection on remote Hugging Face targets before any Tokio
/// runtime or HTTP client is constructed. Returns [`ValidatedOptions`] or `Err(CalcIoError)` with
/// exit code `1`.
fn validate_cli_options(args: &ModelfitArgs) -> Result<ValidatedOptions, CalcIoError> {
    if args.chats == 0 {
        return Err(CalcIoError::usage(
            "invalid_chats",
            "--chats must be at least 1.",
        ));
    }

    let target_ctx = parse_token_count(&args.ctx)?;
    let vram_bytes = args
        .vram
        .as_deref()
        .map(|s| parse_byte_size(s, "--vram"))
        .transpose()?;
    let ram_bytes = args
        .ram
        .as_deref()
        .map(|s| parse_byte_size(s, "--ram"))
        .transpose()?;
    let unified_bytes = args
        .unified
        .as_deref()
        .map(|s| parse_byte_size(s, "--unified"))
        .transpose()?;

    if args.host.is_some()
        && (vram_bytes.is_some() || ram_bytes.is_some() || unified_bytes.is_some())
    {
        return Err(CalcIoError::usage(
            "conflicting_hardware_flags",
            "--host cannot be combined with --vram, --ram, or --unified.",
        ));
    }

    if unified_bytes.is_some() && (vram_bytes.is_some() || ram_bytes.is_some()) {
        return Err(CalcIoError::usage(
            "conflicting_hardware_flags",
            "--unified cannot be combined with --vram or --ram.",
        ));
    }

    let is_local = local::is_likely_local_target(&args.target);
    let canonical_hf_repo = if is_local {
        None
    } else {
        if args.offline {
            return Err(CalcIoError::usage(
                "offline_remote_conflict",
                "--offline cannot be used with a remote Hugging Face target. Pass a local file or directory path instead.",
            ));
        }
        Some(hf::parse_hf_repo_id(&args.target)?)
    };

    Ok(ValidatedOptions {
        target_ctx,
        concurrency: args.chats,
        vram_bytes,
        ram_bytes,
        unified_bytes,
        is_local,
        canonical_hf_repo,
    })
}

/// Validates that an explicitly requested [`KvQuantFormat`] is supported by `allocator`.
///
/// Accepts `allocator: AllocatorModel` and `kv: KvQuantFormat`. Returns `Ok(())` when supported,
/// or `Err(CalcIoError)` (exit code `1`) listing valid KV formats for the selected engine.
pub(crate) fn validate_kv_quant_for_allocator(
    allocator: AllocatorModel,
    kv: KvQuantFormat,
) -> Result<(), CalcIoError> {
    let allowed = match allocator {
        AllocatorModel::LlamaCppUnified | AllocatorModel::LlamaCppPartitioned => {
            matches!(
                kv,
                KvQuantFormat::F16 | KvQuantFormat::Q8_0 | KvQuantFormat::Q4_0
            )
        }
        AllocatorModel::VllmPaged => matches!(kv, KvQuantFormat::F16 | KvQuantFormat::Fp8),
        AllocatorModel::MlxUnified => {
            matches!(kv, KvQuantFormat::F16 | KvQuantFormat::MlxAffine4BitG64)
        }
    };

    if allowed {
        return Ok(());
    }

    let valid_list = match allocator {
        AllocatorModel::LlamaCppUnified | AllocatorModel::LlamaCppPartitioned => "f16, q8_0, q4_0",
        AllocatorModel::VllmPaged => "f16, fp8",
        AllocatorModel::MlxUnified => "f16, mlx-4bit",
    };
    Err(CalcIoError::usage(
        "unsupported_kv_quant",
        format!(
            "KV cache format `{}` is not supported with `--engine {}`. Supported formats: {valid_list}.",
            kv.as_str(),
            allocator.engine_id()
        ),
    ))
}

/// Resolves the target [`HardwareProfile`] from `--host`, manual memory overrides, or local probe.
///
/// Accepts CLI `args`, `validated` options, `profiles` registry, optional `disk_probe_path`, and
/// optional `probed_host_override`. Enforces that a single `--vram` or `--ram` flag on a probed
/// unified host fails with exit code `1` unless both flags are provided. Returns the resolved
/// [`HardwareProfile`] or `Err(CalcIoError)` (exit code `1`).
fn resolve_hardware_profile(
    args: &ModelfitArgs,
    validated: &ValidatedOptions,
    profiles: &HardwareProfileRegistry,
    disk_probe_path: Option<&Path>,
    probed_host_override: Option<HardwareProfile>,
) -> Result<HardwareProfile, CalcIoError> {
    if let Some(profile_id) = args.host.as_deref() {
        let Some(profile) = profiles.find(profile_id) else {
            let mut available: Vec<&str> = profiles
                .profiles
                .iter()
                .map(|p| p.profile_id.as_str())
                .collect();
            available.sort_unstable();
            return Err(CalcIoError::usage(
                "unknown_host_profile",
                format!(
                    "Unknown --host profile `{profile_id}`. Available profiles: {}.",
                    available.join(", ")
                ),
            ));
        };
        return Ok(profile.clone());
    }

    let probed = probed_host_override.unwrap_or_else(|| {
        let probe_dir = disk_probe_path.and_then(|p| {
            if p.is_dir() {
                Some(p)
            } else {
                p.parent().filter(|parent| !parent.as_os_str().is_empty())
            }
        });
        probe::probe_local_hardware(probe_dir)
    });

    if let Some(unified_total) = validated.unified_bytes {
        return Ok(build_manual_unified_profile(
            unified_total,
            probed.free_disk_bytes,
        ));
    }

    if validated.vram_bytes.is_some() || validated.ram_bytes.is_some() {
        if probed.is_unified() && (validated.vram_bytes.is_none() || validated.ram_bytes.is_none())
        {
            return Err(CalcIoError::usage(
                "incomplete_discrete_override_on_unified_host",
                "This machine uses unified memory. Provide both --vram and --ram to model a discrete GPU host, or pass --unified <SIZE>.",
            ));
        }
        return Ok(apply_manual_discrete_overrides(
            probed,
            validated.vram_bytes,
            validated.ram_bytes,
        ));
    }

    Ok(probed)
}

/// Builds a manual-override unified-memory [`HardwareProfile`] for `--unified <SIZE>`.
///
/// Accepts `total_bytes: u64` and `free_disk_bytes: Option<u64>`. Applies conservative working-set
/// sizing (`78%` above `32 GiB`, `75%` otherwise) and leaves memory bandwidth unknown (`None`) so
/// speed reports honestly as `Unknown` rather than fabricating host bandwidth. Performs no I/O.
fn build_manual_unified_profile(total_bytes: u64, free_disk_bytes: Option<u64>) -> HardwareProfile {
    let working_pct = if total_bytes > 32 * GIB { 78 } else { 75 };
    let working_set = scale_percent_u64(total_bytes, working_pct);
    let total_label = format_gib_label(total_bytes);

    HardwareProfile {
        profile_id: "manual-override".to_string(),
        display_name: format!("Custom Host ({total_label} Unified)"),
        memory_topology: MemoryTopology::Unified {
            total_bytes,
            gpu_working_set_bytes: working_set,
            sustained_bw_gb_s: None,
            peak_bw_gb_s: None,
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: None,
        compute_ceilings: ComputeCeilings::default(),
        supported_hw_quants: Vec::new(),
        free_disk_bytes,
        probe_confidence: ProbeConfidence::ManualOverride,
        notes: vec![format!(
            "Manual unified memory override ({total_label} total, {working_pct}% usable working set)."
        )],
    }
}

/// Builds or updates a discrete-GPU [`HardwareProfile`] from `--vram` and/or `--ram` overrides.
///
/// Accepts base `probed: HardwareProfile` and optional `vram_override` and `ram_override` in bytes.
/// Clears GPU bandwidth/compute ceilings when `--vram` replaces probed GPUs so throughput is never
/// misrepresented. Returns the updated [`HardwareProfile`]. Performs no I/O and cannot fail.
fn apply_manual_discrete_overrides(
    probed: HardwareProfile,
    vram_override: Option<u64>,
    ram_override: Option<u64>,
) -> HardwareProfile {
    let (base_ranks, base_ram_total, base_ram_usable, base_ram_bw, base_pcie_bw) =
        match probed.memory_topology {
            MemoryTopology::Discrete {
                gpu_ranks,
                host_ram_total_bytes,
                host_ram_usable_bytes,
                host_ram_bw_gb_s,
                pcie_bw_gb_s,
            } => (
                gpu_ranks,
                host_ram_total_bytes,
                host_ram_usable_bytes,
                host_ram_bw_gb_s,
                pcie_bw_gb_s,
            ),
            MemoryTopology::Unified { .. } => (Vec::new(), 0, 0, None, None),
        };

    let (gpu_ranks, compute_ceilings, supported_hw_quants) = if let Some(vram) = vram_override {
        let vram_label = format_gib_label(vram);
        let rank = GpuRank {
            rank_index: 0,
            name: format!("Custom GPU ({vram_label} VRAM)"),
            vram_total_bytes: vram,
            vram_usable_bytes: scale_percent_u64(vram, 90),
            sustained_bw_gb_s: None,
            peak_bw_gb_s: None,
        };
        (vec![rank], ComputeCeilings::default(), Vec::new())
    } else {
        (
            base_ranks,
            probed.compute_ceilings,
            probed.supported_hw_quants,
        )
    };

    let (host_ram_total_bytes, host_ram_usable_bytes) = if let Some(ram) = ram_override {
        (ram, scale_percent_u64(ram, 75))
    } else {
        (base_ram_total, base_ram_usable)
    };

    let display_name = match (gpu_ranks.first(), host_ram_total_bytes > 0) {
        (Some(rank), true) if gpu_ranks.len() == 1 => format!(
            "Custom Host ({} VRAM + {} RAM)",
            format_gib_label(rank.vram_total_bytes),
            format_gib_label(host_ram_total_bytes)
        ),
        (Some(rank), false) if gpu_ranks.len() == 1 => {
            format!(
                "Custom Host ({} VRAM)",
                format_gib_label(rank.vram_total_bytes)
            )
        }
        (Some(_), _) => {
            let total_vram = gpu_ranks
                .iter()
                .fold(0_u64, |acc, r| acc.saturating_add(r.vram_total_bytes));
            format!(
                "Custom Host ({}x GPU {} VRAM + {} RAM)",
                gpu_ranks.len(),
                format_gib_label(total_vram),
                format_gib_label(host_ram_total_bytes)
            )
        }
        (None, true) => format!(
            "Custom Host ({} RAM)",
            format_gib_label(host_ram_total_bytes)
        ),
        (None, false) => "Custom Host".to_string(),
    };

    HardwareProfile {
        profile_id: "manual-override".to_string(),
        display_name,
        memory_topology: MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_total_bytes,
            host_ram_usable_bytes,
            host_ram_bw_gb_s: base_ram_bw,
            pcie_bw_gb_s: base_pcie_bw,
        },
        interconnect_bw_gb_s: None,
        interconnect_latency_us: None,
        nvme_read_gb_s: probed.nvme_read_gb_s,
        compute_ceilings,
        supported_hw_quants,
        free_disk_bytes: probed.free_disk_bytes,
        probe_confidence: ProbeConfidence::ManualOverride,
        notes: vec!["Hardware capacities overridden via CLI flags.".to_string()],
    }
}

/// Selects the highest-priority local GGUF package for architectural geometry extraction.
///
/// Accepts `packages: &[LocalPackageFacts]`. Prevents incomplete or over-cap GGUF packages from
/// shadowing complete, dimension-bearing local GGUF packages by checking four deterministic tiers:
/// 1. Complete package with GGUF geometry declaring both `block_count` and `embedding_length`.
/// 2. Complete package with any GGUF geometry.
/// 3. Any package with GGUF geometry declaring both `block_count` and `embedding_length`.
/// 4. Any package with GGUF geometry.
///
/// Returns `Some(&LocalPackageFacts)` for the first matching package in priority order, or `None`
/// if no package carries GGUF geometry. Performs no I/O and cannot fail.
fn select_primary_local_gguf_package(packages: &[LocalPackageFacts]) -> Option<&LocalPackageFacts> {
    let has_core_dims = |pkg: &&LocalPackageFacts| {
        pkg.gguf_geometry
            .as_ref()
            .is_some_and(|g| g.facts.block_count.is_some() && g.facts.embedding_length.is_some())
    };
    packages
        .iter()
        .find(|pkg| pkg.complete && has_core_dims(pkg))
        .or_else(|| {
            packages
                .iter()
                .find(|pkg| pkg.complete && pkg.gguf_geometry.is_some())
        })
        .or_else(|| packages.iter().find(has_core_dims))
        .or_else(|| packages.iter().find(|pkg| pkg.gguf_geometry.is_some()))
}

/// Inspects a local model file or directory offline and builds normalized [`ModelGeometry`].
///
/// Accepts `path: &Path`. Opens local headers strictly offline without reading tensor payloads or
/// initializing Tokio. Enriches each observed local GGUF artifact strictly from its own header
/// `file_type` so one GGUF never leaks quantization hints onto sibling Safetensors or other GGUF
/// files. Always normalizes geometry from the verified GGUF header when an explicit GGUF file (or
/// extensionless Ollama GGUF blob) is targeted OR when a directory contains complete GGUF
/// package(s) without complete Safetensors packages, so a stale, conflicting, or malformed
/// sibling `config.json` can never detach directory geometry from its GGUF artifact. When
/// `config.json` is tried (for Safetensors or mixed GGUF+Safetensors directories) and fails to
/// parse or normalize, falls back cleanly to verified local GGUF geometry with a factual warning
/// whenever available. Returns `(ModelGeometry, warnings)` on success, or `Err(CalcIoError)` with
/// exit code `2` when the path is missing, rejected for symlink safety, corrupt, or lacks
/// sufficient architectural dimensions.
fn resolve_local_geometry(path: &Path) -> Result<(ModelGeometry, Vec<String>), CalcIoError> {
    let bundle = local::load_local_target(path)
        .map_err(|msg| CalcIoError::target("local_target_error", msg))?;

    let (mut observed, auxiliaries, mut warnings) =
        local::local_facts_to_observed_artifacts(&bundle.facts);
    let source_ref = bundle.logical_path.display().to_string();

    let first_gguf_pkg = select_primary_local_gguf_package(&bundle.facts.packages);
    let first_gguf = first_gguf_pkg.and_then(|pkg| pkg.gguf_geometry.as_ref());
    let first_gguf_complete_inv =
        first_gguf_pkg.is_some_and(LocalPackageFacts::has_complete_gguf_tensor_inventory);
    let has_complete_gguf = bundle.facts.packages.iter().any(|pkg| {
        pkg.format == ModelFormatKind::Gguf && pkg.complete && pkg.gguf_geometry.is_some()
    });
    let has_complete_safetensors = bundle.facts.packages.iter().any(|pkg| {
        pkg.format == ModelFormatKind::Safetensors && pkg.complete && !pkg.members.is_empty()
    });

    let per_artifact_gguf_file_types: HashMap<String, u32> = bundle
        .facts
        .packages
        .iter()
        .filter(|pkg| {
            pkg.format == ModelFormatKind::Gguf && pkg.complete && !pkg.members.is_empty()
        })
        .filter_map(|pkg| {
            let file_type = pkg.gguf_geometry.as_ref()?.facts.file_type?;
            let artifact_id = if pkg.members.len() == 1 {
                format!("local:{}", pkg.members[0].filename)
            } else {
                format!(
                    "local:{}:{}shards",
                    pkg.members[0].filename,
                    pkg.members.len()
                )
            };
            Some((artifact_id, file_type))
        })
        .collect();
    for artifact in &mut observed {
        let own_file_type = (artifact.format == ArtifactFormat::Gguf)
            .then(|| {
                per_artifact_gguf_file_types
                    .get(&artifact.artifact_id)
                    .copied()
            })
            .flatten();
        enrich_observed_quant_hints(std::slice::from_mut(artifact), own_file_type);
    }

    let display_name = first_gguf
        .and_then(|g| g.facts.name.as_deref())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
        .or_else(|| derive_local_display_name(&bundle.logical_path, bundle.facts.is_directory))
        .unwrap_or_else(|| source_ref.clone());

    let prefer_gguf_geometry = (!bundle.facts.is_directory && first_gguf.is_some())
        || (has_complete_gguf && !has_complete_safetensors && first_gguf.is_some());

    let geometry = if prefer_gguf_geometry && let Some(gguf_read) = first_gguf {
        let raw_gguf = local::gguf_read_to_raw_input(gguf_read, first_gguf_complete_inv);
        normalize_from_gguf(&source_ref, &display_name, &raw_gguf, observed, auxiliaries)
            .map_err(map_calc_error)?
    } else if let Some(config_bytes) = bundle.facts.config_json.as_deref() {
        let fallback_payload = first_gguf.map(|_| (observed.clone(), auxiliaries.clone()));
        match normalize_from_hf_config(NormalizeConfigRequest {
            source_ref: &source_ref,
            display_name: &display_name,
            config_json: config_bytes,
            tokenizer_config_json: bundle.facts.tokenizer_config_json.as_deref(),
            config_is_target_owned: true,
            observed_artifacts: observed,
            auxiliary_artifacts: auxiliaries,
        }) {
            Ok(geom) => geom,
            Err(err) => {
                if let (Some(gguf_read), Some((fallback_obs, fallback_aux))) =
                    (first_gguf, fallback_payload)
                {
                    let raw_gguf =
                        local::gguf_read_to_raw_input(gguf_read, first_gguf_complete_inv);
                    warnings.push(
                        "Local config.json could not be parsed for model geometry; fell back to local GGUF header metadata."
                            .to_string(),
                    );
                    normalize_from_gguf(
                        &source_ref,
                        &display_name,
                        &raw_gguf,
                        fallback_obs,
                        fallback_aux,
                    )
                    .map_err(map_calc_error)?
                } else {
                    return Err(map_calc_error(err));
                }
            }
        }
    } else if let Some(gguf_read) = first_gguf {
        let raw_gguf = local::gguf_read_to_raw_input(gguf_read, first_gguf_complete_inv);
        normalize_from_gguf(&source_ref, &display_name, &raw_gguf, observed, auxiliaries)
            .map_err(map_calc_error)?
    } else {
        return Err(CalcIoError::target(
            "insufficient_geometry",
            "Local path does not contain readable config.json or GGUF architecture metadata. Point to a GGUF file or model directory containing config.json.",
        ));
    };

    Ok((geometry, warnings))
}

/// Executes an asynchronous network operation inside a private Tokio runtime bounded by a strict command deadline.
///
/// Accepts wall-clock `timeout: Duration` and `future: Fut` returning `Result<T, CalcIoError>`.
/// Builds a single-threaded Tokio runtime, polls `tokio::time::timeout(timeout, future)` to
/// completion, and immediately calls [`tokio::runtime::Runtime::shutdown_background`] before
/// returning so synchronous `Runtime::drop` never blocks waiting on stalled blocking-pool tasks
/// (such as OS `getaddrinfo` DNS lookups). Returns `Ok(T)` when `future` succeeds before
/// `timeout`, or `Err(CalcIoError)` with exit code `2` (`"runtime_init_failed"`, `"hf_timeout"`,
/// or the inner error from `future`).
fn run_with_command_deadline<T, Fut>(timeout: Duration, future: Fut) -> Result<T, CalcIoError>
where
    Fut: Future<Output = Result<T, CalcIoError>>,
{
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| {
            CalcIoError::target(
                "runtime_init_failed",
                format!("Failed to initialize network runtime: {err}"),
            )
        })?;
    let result = runtime.block_on(async move { tokio::time::timeout(timeout, future).await });
    runtime.shutdown_background();
    match result {
        Ok(inner) => inner,
        Err(_) => Err(CalcIoError::target(
            "hf_timeout",
            "Timed out waiting for Hugging Face metadata within the command deadline. Check your network connection or pass a local file path.",
        )),
    }
}

/// Fetches bounded Hugging Face metadata on a single-threaded Tokio runtime and builds [`ModelGeometry`].
///
/// Accepts canonical `repo_id: &str` and `hf_cfg: &HfClientConfig`. Executes
/// [`hf::fetch_hf_metadata`] inside [`run_with_command_deadline`] using `hf_cfg.total_timeout` so
/// neither stalled HTTP streams nor OS DNS resolution can outlive the command deadline, then
/// normalizes repository files and headers into `(ModelGeometry, warnings)`. Returns
/// `(ModelGeometry, warnings)` or `Err(CalcIoError)` with exit code `2`.
fn resolve_hf_geometry(
    repo_id: &str,
    hf_cfg: &HfClientConfig,
) -> Result<(ModelGeometry, Vec<String>), CalcIoError> {
    let bundle =
        run_with_command_deadline(hf_cfg.total_timeout, hf::fetch_hf_metadata(repo_id, hf_cfg))?;
    normalize_hf_bundle(bundle)
}

/// Segment trie storing blocked repository directories for `O(path.len())` ancestor lookups.
#[derive(Debug, Default)]
struct BlockedDirTrie {
    /// True when this directory (and every descendant beneath it) is blocked.
    blocked_here: bool,
    /// Child directory segments indexed by exact path component name.
    children: HashMap<String, BlockedDirTrie>,
}

impl BlockedDirTrie {
    /// Inserts one blocked directory path (`""` for repository root) into the segment trie.
    ///
    /// Accepts `&mut self` and normalized directory path `dir: &str`. Marks root blocked when
    /// `dir` is empty (clearing redundant children); otherwise walks non-empty `'/'`-separated
    /// segments, stopping early whenever an ancestor is already marked blocked, and marks the
    /// terminal node blocked (pruning redundant descendants). Performs no I/O and cannot fail.
    fn insert(&mut self, dir: &str) {
        if self.blocked_here {
            return;
        }
        if dir.is_empty() {
            self.blocked_here = true;
            self.children.clear();
            return;
        }
        let mut node = self;
        for segment in dir.split('/').filter(|seg| !seg.is_empty()) {
            if node.blocked_here {
                return;
            }
            node = node.children.entry(segment.to_string()).or_default();
        }
        node.blocked_here = true;
        node.children.clear();
    }

    /// Reports whether any directory ancestor (including root `""`) of `path` is blocked.
    ///
    /// Accepts `&self` and repository file `path: &str`. Returns `true` immediately when the root
    /// is blocked or when walking `hf::repo_parent_dir(path)` forward by `'/'` segment hits any
    /// node with `blocked_here == true`, and returns `false` as soon as a segment is missing.
    /// Hashes each path segment at most once (`O(path.len())`). Performs no I/O and cannot fail.
    fn blocks_file_path(&self, path: &str) -> bool {
        if self.blocked_here {
            return true;
        }
        let parent = hf::repo_parent_dir(path);
        if parent.is_empty() {
            return false;
        }
        let mut node = self;
        for segment in parent.split('/').filter(|seg| !seg.is_empty()) {
            let Some(next) = node.children.get(segment) else {
                return false;
            };
            if next.blocked_here {
                return true;
            }
            node = next;
        }
        false
    }
}

/// Reports whether a repository file path is a `.safetensors` file located inside any blocked directory.
///
/// Accepts `path: &str` and `blocked_dirs: &BlockedDirTrie`. Performs a single forward pass over
/// `'/'`-separated parent directory segments (`O(path.len())`, hashing each segment at most once).
/// Returns `true` when `path` ends with `.safetensors` (ASCII case-insensitive) and either the
/// repository root `""` or an exact directory ancestor of `path` is blocked. Performs no I/O and
/// cannot fail.
fn is_safetensors_in_blocked_dir(path: &str, blocked_dirs: &BlockedDirTrie) -> bool {
    const SUFFIX: &str = ".safetensors";
    let is_safetensors = path.len() >= SUFFIX.len()
        && path.is_char_boundary(path.len() - SUFFIX.len())
        && path[path.len() - SUFFIX.len()..].eq_ignore_ascii_case(SUFFIX);
    if !is_safetensors {
        return false;
    }
    blocked_dirs.blocks_file_path(path)
}

/// Computes the provable upper bound on the largest tensor across uninspected remote GGUF shards.
///
/// Accepts artifact member `filenames: &[String]`, optional `inspected_path: Option<&str>` whose
/// header tensor directory was completely scanned, repository `file_sizes: &BTreeMap<&str, u64>`,
/// and `fallback_exact_bytes: u64`. Inspects every shard in `filenames` other than
/// `inspected_path`; if any uninspected shard reports missing/zero size or no uninspected shard
/// filenames are present, conservatively returns `Some(fallback_exact_bytes)`. Otherwise returns
/// `Some(max_uninspected_shard_bytes)`. Performs no I/O and cannot fail.
fn compute_uninspected_shard_bound(
    filenames: &[String],
    inspected_path: Option<&str>,
    file_sizes: &BTreeMap<&str, u64>,
    fallback_exact_bytes: u64,
) -> Option<u64> {
    let mut max_size: Option<u64> = None;
    for name in filenames {
        if inspected_path.is_some_and(|inspected| inspected == name.as_str()) {
            continue;
        }
        let size = file_sizes.get(name.as_str()).copied().unwrap_or(0);
        if size == 0 {
            return Some(fallback_exact_bytes);
        }
        max_size = Some(max_size.map_or(size, |cur| cur.max(size)));
    }
    max_size.or(Some(fallback_exact_bytes))
}

/// Normalizes a fetched [`HfMetadataBundle`] into [`ModelGeometry`] and factual warnings.
///
/// Accepts `bundle: HfMetadataBundle`. Applies resolved root and nested `*.safetensors.index.json`
/// shard membership (withholding every `.safetensors` fragment in any directory with a missing,
/// zero-sized, incomplete, or unresolved index before grouping), omits unsized remote weight files
/// with factual warnings, groups remaining primary vs. auxiliary repository files via
/// `glassbox_calc::group_file_tree`, withholds any observed GGUF package whose header `split.count`
/// or `split.no` proves missing or mismatched shard members, wires exact or provable
/// uninspected-shard startup scratch bounds onto remaining observed GGUF artifacts, enriches the
/// inspected GGUF strictly with its own header `file_type`, normalizes architecture geometry from
/// `config.json` (primary or 1-hop `base_model`) or bounded GGUF prefix metadata, and returns
/// `(ModelGeometry, warnings)`. Returns `Err(CalcIoError)` with exit code `2` when neither source
/// provides sufficient geometry.
fn normalize_hf_bundle(
    bundle: HfMetadataBundle,
) -> Result<(ModelGeometry, Vec<String>), CalcIoError> {
    const MAX_UNRESOLVED_INDEX_WARNINGS: usize = 8;
    const MAX_UNSIZED_WEIGHT_WARNINGS: usize = 8;

    let mut warnings = bundle.warnings;
    let file_sizes: BTreeMap<&str, u64> = bundle
        .files
        .iter()
        .map(|file| (file.path.as_str(), file.bytes))
        .collect();

    let mut complete_explicit_groups: Vec<(String, String, Vec<RawFileEntry>)> = Vec::new();
    let mut claimed_shards: BTreeSet<String> = BTreeSet::new();
    let mut withheld_incomplete_files: BTreeSet<String> = BTreeSet::new();
    let mut blocked_safetensors_dirs = BlockedDirTrie::default();

    for index_group in &bundle.safetensors_index_groups {
        let mut present = Vec::new();
        let mut missing = Vec::new();
        let mut unsized_shards = Vec::new();
        for shard_path in &index_group.declared_shards {
            match file_sizes.get(shard_path.as_str()).copied() {
                Some(bytes) if bytes > 0 => {
                    present.push(RawFileEntry {
                        filename: shard_path.clone(),
                        bytes,
                    });
                }
                Some(_) => {
                    unsized_shards.push(shard_path.as_str());
                }
                None => {
                    missing.push(shard_path.as_str());
                }
            }
        }
        if !missing.is_empty() || !unsized_shards.is_empty() {
            blocked_safetensors_dirs.insert(&index_group.parent_dir);
            for entry in &present {
                withheld_incomplete_files.insert(entry.filename.clone());
            }
            for &shard_path in &unsized_shards {
                withheld_incomplete_files.insert(shard_path.to_string());
            }
            if unsized_shards.is_empty() {
                warnings.push(format!(
                    "Incomplete safetensors shard index '{}': found {} of {} shards (missing {}); excluded from fit rows.",
                    index_group.index_path,
                    present.len(),
                    index_group.declared_shards.len(),
                    missing.join(", "),
                ));
            } else if missing.is_empty() {
                warnings.push(format!(
                    "Withheld observed Safetensors package for '{}': file size metadata was missing for {} ({} of {} shards had known size); projected tiers remain available.",
                    index_group.index_path,
                    unsized_shards.join(", "),
                    present.len(),
                    index_group.declared_shards.len(),
                ));
            } else {
                warnings.push(format!(
                    "Incomplete safetensors shard index '{}': found {} of {} sized shards (missing: {}; missing size metadata: {}); withheld observed Safetensors package.",
                    index_group.index_path,
                    present.len(),
                    index_group.declared_shards.len(),
                    missing.join(", "),
                    unsized_shards.join(", "),
                ));
            }
        } else if !present.is_empty() {
            for entry in &present {
                claimed_shards.insert(entry.filename.clone());
            }
            complete_explicit_groups.push((
                index_group.index_path.clone(),
                index_group.parent_dir.clone(),
                present,
            ));
        }
    }

    let mut unresolved_emitted = 0_usize;
    let mut unresolved_suppressed = 0_usize;
    let mut seen_unresolved_dir_reasons: BTreeSet<(String, String)> = BTreeSet::new();
    for unresolved in &bundle.unresolved_safetensors_indexes {
        blocked_safetensors_dirs.insert(&unresolved.parent_dir);
        let key = (unresolved.parent_dir.clone(), unresolved.reason.clone());
        if seen_unresolved_dir_reasons.insert(key) {
            if unresolved_emitted < MAX_UNRESOLVED_INDEX_WARNINGS {
                let dir_clause = if unresolved.parent_dir.is_empty() {
                    "unverified Safetensors files".to_string()
                } else {
                    format!(
                        "unverified Safetensors files under '{}/'",
                        unresolved.parent_dir
                    )
                };
                warnings.push(format!(
                    "Could not resolve Safetensors shard index '{}' ({}); withheld {dir_clause} so partial shards are not scored.",
                    unresolved.index_path, unresolved.reason
                ));
                unresolved_emitted += 1;
            } else {
                unresolved_suppressed += 1;
            }
        }
    }
    if unresolved_suppressed > 0 {
        warnings.push(format!(
            "Withheld {unresolved_suppressed} additional unresolved Safetensors index directories so partial shards are not scored."
        ));
    }

    let mut unsized_weight_emitted = 0_usize;
    let mut unsized_weight_suppressed = 0_usize;
    let mut raw_files = Vec::new();
    for file in &bundle.files {
        if withheld_incomplete_files.contains(&file.path)
            || claimed_shards.contains(&file.path)
            || is_safetensors_in_blocked_dir(&file.path, &blocked_safetensors_dirs)
        {
            continue;
        }
        if file.bytes == 0 {
            let lower = file.path.to_ascii_lowercase();
            if lower.ends_with(".gguf") || lower.ends_with(".safetensors") {
                if unsized_weight_emitted < MAX_UNSIZED_WEIGHT_WARNINGS {
                    warnings.push(format!(
                        "Withheld remote weight file '{}' because file size metadata was missing.",
                        file.path
                    ));
                    unsized_weight_emitted += 1;
                } else {
                    unsized_weight_suppressed += 1;
                }
            }
            continue;
        }
        raw_files.push(RawFileEntry {
            filename: file.path.clone(),
            bytes: file.bytes,
        });
    }
    if unsized_weight_suppressed > 0 {
        warnings.push(format!(
            "Withheld {unsized_weight_suppressed} additional remote weight files with missing file size metadata."
        ));
    }

    let mut grouped = group_file_tree(&raw_files, None);
    warnings.extend(grouped.warnings);

    let mut seen_aux: BTreeSet<String> = grouped
        .auxiliaries
        .iter()
        .map(|aux| aux.filename.clone())
        .collect();
    let multiple_groups = complete_explicit_groups.len() > 1;
    for (index_path, parent_dir, members) in &complete_explicit_groups {
        let explicit = group_file_tree(&[], Some(members.as_slice()));
        warnings.extend(explicit.warnings);
        for aux in explicit.auxiliaries {
            if seen_aux.insert(aux.filename.clone()) {
                grouped.auxiliaries.push(aux);
            }
        }

        for mut artifact in explicit.observed {
            if !parent_dir.is_empty() || multiple_groups {
                artifact.artifact_id = format!("safetensors:{index_path}");
            }
            let has_filename_quant = artifact
                .filenames
                .iter()
                .any(|name| infer_quant_id_from_filename(name).is_some());
            if !has_filename_quant
                && !parent_dir.is_empty()
                && let Some(quant) = infer_quant_id_from_filename(parent_dir)
            {
                artifact.quant_id = Some(quant.clone());
                artifact.display_label = quant;
            }
            grouped.observed.push(artifact);
        }
    }

    grouped.observed.sort_by(|a, b| {
        a.exact_bytes
            .cmp(&b.exact_bytes)
            .then_with(|| a.artifact_id.cmp(&b.artifact_id))
    });
    grouped
        .auxiliaries
        .sort_by(|a, b| a.filename.cmp(&b.filename));

    let matching_idx = if bundle.gguf_prefix.is_some() {
        if let Some(ref rep_path) = bundle.gguf_prefix_path {
            grouped.observed.iter().position(|artifact| {
                artifact.format == ArtifactFormat::Gguf
                    && artifact.filenames.iter().any(|name| name == rep_path)
            })
        } else if grouped.observed.len() == 1 && grouped.observed[0].format == ArtifactFormat::Gguf
        {
            Some(0)
        } else {
            None
        }
    } else {
        None
    };

    // Determine representative shard identity independently of `grouped.observed` so withholding
    // an unsized/incomplete filename-split group can never leak shard-local totals as whole-model facts.
    let rep_is_sharded = bundle
        .gguf_prefix_path
        .as_deref()
        .is_some_and(is_gguf_shard_path)
        || bundle.gguf_prefix.as_ref().is_some_and(|g| {
            g.facts.split_count.is_some_and(|c| c > 1) || g.facts.split_no.is_some_and(|n| n > 0)
        })
        || matching_idx.is_some_and(|idx| {
            grouped.observed[idx].is_sharded || grouped.observed[idx].shard_count > 1
        });

    let mut matching_idx = matching_idx;
    if let Some(idx) = matching_idx
        && let Some(ref gguf_read) = bundle.gguf_prefix
    {
        let found = grouped.observed[idx].shard_count;
        let expected_no = bundle
            .gguf_prefix_path
            .as_deref()
            .and_then(parse_gguf_shard_ordinal)
            .map_or(0_u64, |(shard_idx, _)| u64::from(shard_idx - 1));
        let split_warning = if let Some(expected) = gguf_read.facts.split_count
            && expected != found
        {
            if found < expected {
                Some(format!(
                    "Observed GGUF header declares {expected} shards, but only {found} shard(s) were matched in the repository; withheld incomplete package."
                ))
            } else {
                Some(format!(
                    "Observed GGUF header declares {expected} shard(s), but {found} shard(s) were matched in the repository; withheld mismatched package."
                ))
            }
        } else if let Some(actual_no) = gguf_read.facts.split_no
            && (u64::from(actual_no) != expected_no || u64::from(actual_no) >= u64::from(found))
        {
            Some(format!(
                "Observed GGUF header declares split shard index {actual_no} (expected {expected_no} for {found} matched shard(s)); withheld mismatched package."
            ))
        } else {
            None
        };
        if let Some(warning) = split_warning {
            grouped.observed.remove(idx);
            matching_idx = None;
            warnings.push(warning);
        }
    }

    let verified_prefix_max = bundle
        .gguf_prefix
        .as_ref()
        .filter(|g| g.coverage == GgufScanCoverage::Complete)
        .and_then(|g| g.tensors.as_ref())
        .and_then(|inv| {
            (!inv.has_unknown_dtype_extent)
                .then_some(inv.largest_tensor_bytes)
                .flatten()
        });

    for (idx, artifact) in grouped.observed.iter_mut().enumerate() {
        if artifact.format != ArtifactFormat::Gguf {
            continue;
        }
        if matching_idx == Some(idx)
            && let Some(ref gguf_read) = bundle.gguf_prefix
        {
            if let Some(verified_max) = verified_prefix_max
                && !rep_is_sharded
            {
                artifact.largest_tensor_bytes = Some(verified_max);
                artifact.largest_tensor_is_lower_bound = false;
                artifact.uninspected_max_shard_bytes = None;
            } else if let Some(verified_max) = verified_prefix_max {
                let max_uninspected = compute_uninspected_shard_bound(
                    &artifact.filenames,
                    bundle.gguf_prefix_path.as_deref(),
                    &file_sizes,
                    artifact.exact_bytes,
                );
                artifact.largest_tensor_bytes = Some(verified_max);
                artifact.largest_tensor_is_lower_bound = true;
                artifact.uninspected_max_shard_bytes = max_uninspected;
                warnings.push(
                    "Inspected only shard 1 of the remote split GGUF; startup memory uses the maximum uninspected shard file size as a safe upper bound because later shards may hold a larger tensor."
                        .to_string(),
                );
            } else {
                let max_uninspected = compute_uninspected_shard_bound(
                    &artifact.filenames,
                    None,
                    &file_sizes,
                    artifact.exact_bytes,
                );
                artifact.largest_tensor_bytes = None;
                artifact.largest_tensor_is_lower_bound = true;
                artifact.uninspected_max_shard_bytes = max_uninspected;
                if gguf_read.coverage == GgufScanCoverage::Complete {
                    let unknown_dtype = gguf_read
                        .tensors
                        .as_ref()
                        .is_some_and(|inv| inv.has_unknown_dtype_extent);
                    let warning = if unknown_dtype {
                        "Remote GGUF header contains an unrecognized tensor encoding; startup memory uses the shard file size as a safe upper bound."
                    } else {
                        "Remote GGUF header did not report a verified largest tensor size; startup memory uses the shard file size as a safe upper bound."
                    };
                    warnings.push(warning.to_string());
                }
            }
        } else {
            let max_uninspected = compute_uninspected_shard_bound(
                &artifact.filenames,
                None,
                &file_sizes,
                artifact.exact_bytes,
            );
            artifact.largest_tensor_bytes = None;
            artifact.largest_tensor_is_lower_bound = true;
            artifact.uninspected_max_shard_bytes = max_uninspected;
        }
    }

    for (idx, artifact) in grouped.observed.iter_mut().enumerate() {
        let own_file_type = (matching_idx == Some(idx))
            .then(|| bundle.gguf_prefix.as_ref().and_then(|g| g.facts.file_type))
            .flatten();
        enrich_observed_quant_hints(std::slice::from_mut(artifact), own_file_type);
    }

    let display_name = bundle
        .repo_id
        .split_once('/')
        .map(|(_, repo)| repo.to_string())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| bundle.repo_id.clone());

    let geometry = if let Some(config_bytes) = bundle.config_json.as_deref() {
        normalize_from_hf_config(NormalizeConfigRequest {
            source_ref: &bundle.repo_id,
            display_name: &display_name,
            config_json: config_bytes,
            tokenizer_config_json: bundle.tokenizer_config_json.as_deref(),
            config_is_target_owned: !bundle.config_from_base_model,
            observed_artifacts: grouped.observed,
            auxiliary_artifacts: grouped.auxiliaries,
        })
        .map_err(map_calc_error)?
    } else if let Some(ref gguf_read) = bundle.gguf_prefix {
        let mut raw_gguf = local::gguf_read_to_raw_input(gguf_read, false);
        if rep_is_sharded {
            raw_gguf.total_elements = None;
            raw_gguf.total_unpadded_bytes = None;
        }
        let name = gguf_read
            .facts
            .name
            .as_deref()
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .unwrap_or(&display_name);
        normalize_from_gguf(
            &bundle.repo_id,
            name,
            &raw_gguf,
            grouped.observed,
            grouped.auxiliaries,
        )
        .map_err(map_calc_error)?
    } else {
        return Err(CalcIoError::target(
            "insufficient_geometry",
            "Repository did not provide config.json or a readable GGUF header with model dimensions.",
        ));
    };

    Ok((geometry, warnings))
}

/// Fills missing `quant_id` fields on observed artifacts using filename tokens or exact GGUF `file_type` wire labels.
///
/// Accepts mutable `observed: &mut [ObservedArtifact]` and optional `gguf_file_type: Option<u32>`.
/// Uses [`exact_gguf_file_type_label`] so observed artifacts preserve exact wire labels
/// (`IQ3_XXS`, `IQ4_NL`, `Q2_K`, `F8_E4M3`, etc.) on the `Version` column while
/// `build_candidate_variants` resolves canonical catalog `QuantSpec`s. Excludes `"F32"` as a
/// fallback hint so unquantized norm-skewed labels are not fabricated. Mutates entries whose
/// `quant_id` is `None` in place. Performs no I/O and cannot fail.
fn enrich_observed_quant_hints(observed: &mut [ObservedArtifact], gguf_file_type: Option<u32>) {
    let fallback_quant = gguf_file_type
        .and_then(exact_gguf_file_type_label)
        .filter(|label| !label.eq_ignore_ascii_case("f32"))
        .map(str::to_string);

    for artifact in observed {
        if artifact.quant_id.is_some() {
            continue;
        }
        let from_name = artifact
            .filenames
            .iter()
            .find_map(|name| infer_quant_id_from_filename(name));
        if let Some(quant) = from_name.or_else(|| fallback_quant.clone()) {
            artifact.quant_id = Some(quant);
        }
    }
}

/// Derives a concise display name from a local model file or directory path.
///
/// Accepts `path: &Path` and `is_directory: bool`. Preserves directory basenames verbatim so
/// dots inside model version names (for example `Claude-4.7-Opus-abliterated-NVFP4`) are never
/// truncated; for regular files, strips only `.gguf` or `.safetensors` suffixes case-insensitively.
/// Returns `Option<String>`. Performs no I/O and cannot fail.
fn derive_local_display_name(path: &Path, is_directory: bool) -> Option<String> {
    let raw = path
        .file_name()
        .and_then(|os| os.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    if is_directory {
        return Some(raw.to_string());
    }
    let lower = raw.to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        let stem = &raw[..raw.len() - 5];
        if !stem.is_empty() {
            return Some(stem.to_string());
        }
    } else if lower.ends_with(".safetensors") {
        let stem = &raw[..raw.len() - 12];
        if !stem.is_empty() {
            return Some(stem.to_string());
        }
    }
    Some(raw.to_string())
}

/// Maps a domain [`CalcError`] from `glassbox-calc` to a CLI [`CalcIoError`] with proper exit code.
///
/// Accepts `err: CalcError`. Maps invalid workload or registry errors to exit code `1` and
/// insufficient geometry or overflow errors to exit code `2`. Performs no I/O and cannot fail.
fn map_calc_error(err: CalcError) -> CalcIoError {
    match err {
        CalcError::InvalidWorkload { .. }
        | CalcError::InvalidRegistryJson { .. }
        | CalcError::UnsupportedSchemaVersion { .. }
        | CalcError::RegistryValidation { .. }
        | CalcError::InvalidHardwareProfile { .. }
        | CalcError::InvalidQuantSpec { .. }
        | CalcError::UnknownHostProfile { .. }
        | CalcError::UnknownQuantSpec { .. } => {
            CalcIoError::usage("calc_invalid_input", err.to_string())
        }
        CalcError::InsufficientGeometry { .. } | CalcError::ArithmeticOverflow { .. } => {
            CalcIoError::target("insufficient_geometry", err.to_string())
        }
    }
}

/// Parses a positive `--ctx <TOKENS>` value supporting integers and `k`/`m` suffixes.
///
/// Accepts `raw: &str` (for example `"32768"`, `"8k"`, `"128k"`, `"1m"`). Uses checked `u128`
/// arithmetic with binary `1024`-based suffixes (`k`/`ki` = `1,024`, `m`/`mi` = `1,048,576`).
/// Returns `Ok(tokens)` (`>= 1`) or `Err(CalcIoError)` (exit code `1`) on zero, malformed input,
/// or `u64` overflow.
pub(crate) fn parse_token_count(raw: &str) -> Result<u64, CalcIoError> {
    const UNITS: &[(&str, u128)] = &[
        ("", 1),
        ("k", 1024),
        ("ki", 1024),
        ("m", 1024 * 1024),
        ("mi", 1024 * 1024),
    ];
    parse_scaled_positive_u64(raw, UNITS, "--ctx")
}

/// Parses a positive byte size flag (`--vram`, `--ram`, `--unified`) supporting binary units.
///
/// Accepts `raw: &str` (for example `"8G"`, `"12GiB"`, `"24GB"`, `"4096M"`, `"1.5T"`) and
/// `flag_name: &str`. Uses checked `u128` arithmetic (`K`/`KB`/`KiB` = `1024`, `M`/`MB`/`MiB` =
/// `1024^2`, `G`/`GB`/`GiB` = `1024^3`, `T`/`TB`/`TiB` = `1024^4`). Returns `Ok(bytes)` (`>= 1`)
/// or `Err(CalcIoError)` (exit code `1`) on zero, negative, malformed input, or overflow.
pub(crate) fn parse_byte_size(raw: &str, flag_name: &str) -> Result<u64, CalcIoError> {
    const KIB: u128 = 1024;
    const MIB: u128 = 1024 * KIB;
    const GIB_U128: u128 = 1024 * MIB;
    const TIB: u128 = 1024 * GIB_U128;
    const UNITS: &[(&str, u128)] = &[
        ("", 1),
        ("b", 1),
        ("k", KIB),
        ("kb", KIB),
        ("kib", KIB),
        ("m", MIB),
        ("mb", MIB),
        ("mib", MIB),
        ("g", GIB_U128),
        ("gb", GIB_U128),
        ("gib", GIB_U128),
        ("t", TIB),
        ("tb", TIB),
        ("tib", TIB),
    ];
    parse_scaled_positive_u64(raw, UNITS, flag_name)
}

/// Parses a strictly positive numeric string with optional decimal part and suffix via checked math.
///
/// Accepts `raw: &str`, a unit lookup slice `units: &[(&str, u128)]`, and `flag_name: &str`.
/// Rejects empty strings, negative signs, malformed numbers, unknown suffixes, zero results, and
/// `u64` overflow. Returns `Ok(u64)` or `Err(CalcIoError)` (exit code `1`).
fn parse_scaled_positive_u64(
    raw: &str,
    units: &[(&str, u128)],
    flag_name: &str,
) -> Result<u64, CalcIoError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CalcIoError::usage(
            "invalid_numeric_arg",
            format!("{flag_name} cannot be empty."),
        ));
    }

    let split_idx = trimmed
        .find(|ch: char| !ch.is_ascii_digit() && ch != '.')
        .unwrap_or(trimmed.len());
    let num_part = &trimmed[..split_idx];
    let suffix_part = trimmed[split_idx..].trim().to_ascii_lowercase();

    if num_part.is_empty() {
        return Err(CalcIoError::usage(
            "invalid_numeric_arg",
            format!("Invalid value `{raw}` for {flag_name}."),
        ));
    }

    let Some(&(_, multiplier)) = units.iter().find(|&&(unit, _)| unit == suffix_part) else {
        return Err(CalcIoError::usage(
            "invalid_numeric_arg",
            format!("Unrecognized unit suffix in `{raw}` for {flag_name}."),
        ));
    };

    let (int_str, frac_str) = match num_part.split_once('.') {
        Some((i, f)) => {
            if f.contains('.') || f.is_empty() || f.len() > 9 {
                return Err(CalcIoError::usage(
                    "invalid_numeric_arg",
                    format!("Invalid numeric format `{raw}` for {flag_name}."),
                ));
            }
            if multiplier == 1 {
                return Err(CalcIoError::usage(
                    "invalid_numeric_arg",
                    format!("Fractional value `{raw}` for {flag_name} requires a unit suffix."),
                ));
            }
            (i, Some(f))
        }
        None => (num_part, None),
    };

    if int_str.is_empty() || !int_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CalcIoError::usage(
            "invalid_numeric_arg",
            format!("Invalid value `{raw}` for {flag_name}."),
        ));
    }

    let int_val = int_str.parse::<u128>().map_err(|_| {
        CalcIoError::usage(
            "numeric_overflow",
            format!("Value `{raw}` for {flag_name} overflows supported range."),
        )
    })?;

    let scaled_int = int_val.checked_mul(multiplier).ok_or_else(|| {
        CalcIoError::usage(
            "numeric_overflow",
            format!("Value `{raw}` for {flag_name} overflows supported range."),
        )
    })?;

    let scaled_frac = if let Some(frac) = frac_str {
        if !frac.bytes().all(|b| b.is_ascii_digit()) {
            return Err(CalcIoError::usage(
                "invalid_numeric_arg",
                format!("Invalid value `{raw}` for {flag_name}."),
            ));
        }
        let frac_val = frac.parse::<u128>().map_err(|_| {
            CalcIoError::usage(
                "numeric_overflow",
                format!("Value `{raw}` for {flag_name} overflows supported range."),
            )
        })?;
        let denom = 10_u128.pow(frac.len() as u32);
        frac_val
            .checked_mul(multiplier)
            .map(|prod| prod / denom)
            .ok_or_else(|| {
                CalcIoError::usage(
                    "numeric_overflow",
                    format!("Value `{raw}` for {flag_name} overflows supported range."),
                )
            })?
    } else {
        0
    };

    let total = scaled_int.checked_add(scaled_frac).ok_or_else(|| {
        CalcIoError::usage(
            "numeric_overflow",
            format!("Value `{raw}` for {flag_name} overflows supported range."),
        )
    })?;

    let result = u64::try_from(total).map_err(|_| {
        CalcIoError::usage(
            "numeric_overflow",
            format!("Value `{raw}` for {flag_name} exceeds maximum 64-bit limit."),
        )
    })?;

    if result == 0 {
        return Err(CalcIoError::usage(
            "zero_not_allowed",
            format!("{flag_name} must be greater than zero."),
        ));
    }

    Ok(result)
}

/// Computes integer percentage `floor(total * percent / 100)` using checked `u128` math.
///
/// Accepts `total: u64` and `percent: u64` (`0..=100`). Returns the scaled byte count as `u64`.
/// Performs no I/O and cannot fail.
fn scale_percent_u64(total: u64, percent: u64) -> u64 {
    let scaled = (u128::from(total) * u128::from(percent.min(100))) / 100;
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

/// Formats a byte quantity compactly as GiB or MiB for manual hardware override display labels.
///
/// Accepts `bytes: u64`. Returns a human-readable string like `"12 GiB"` or `"512 MiB"`.
/// Performs no I/O and cannot fail.
fn format_gib_label(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    if bytes >= GIB {
        if bytes.is_multiple_of(GIB) {
            format!("{} GiB", bytes / GIB)
        } else {
            format!("{:.1} GiB", (bytes as f64) / (GIB as f64))
        }
    } else if bytes >= MIB {
        format!("{} MiB", bytes / MIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glassbox_calc::RowOrigin;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Builds a default [`ModelfitArgs`] targeting `target` against declarative `--host psychedervish`.
    ///
    /// Accepts `target: &str`. Returns a clean [`ModelfitArgs`] for unit and loopback tests.
    /// Cannot fail.
    fn base_args(target: &str) -> ModelfitArgs {
        ModelfitArgs {
            target: target.to_string(),
            ctx: "32768".to_string(),
            chats: 1,
            engine: CalcEngineArg::Llamacpp,
            compare_engines: false,
            kv_quant: None,
            host: Some("psychedervish".to_string()),
            vram: None,
            ram: None,
            unified: None,
            task: None,
            no_mmap: false,
            format: CalcFormatArg::Text,
            verbose: false,
            offline: false,
            profile_file: None,
        }
    }

    /// Encodes a synthetic valid little-endian GGUF v3 file with architectural KVs and optional padding.
    ///
    /// Accepts `extra_kv_padding: usize` (inserted as a long string KV BEFORE `<arch>.*` KVs so tests
    /// can trigger the 256 KiB -> 2 MiB remote prefix retry cleanly). Returns valid GGUF bytes.
    /// Cannot fail.
    fn build_synthetic_gguf_bytes(extra_kv_padding: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // v3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor

        let mut kv_count = 8u64;
        if extra_kv_padding > 0 {
            kv_count += 1;
        }
        buf.extend_from_slice(&kv_count.to_le_bytes());

        let push_str_kv = |out: &mut Vec<u8>, key: &str, val: &str| {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes()); // STRING
            out.extend_from_slice(&(val.len() as u64).to_le_bytes());
            out.extend_from_slice(val.as_bytes());
        };
        let push_u32_kv = |out: &mut Vec<u8>, key: &str, val: u32| {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            out.extend_from_slice(&val.to_le_bytes());
        };

        push_str_kv(&mut buf, "general.architecture", "llama");
        push_str_kv(&mut buf, "general.name", "Synthetic-Llama-8B");
        push_u32_kv(&mut buf, "general.file_type", 15); // Q4_K_M

        if extra_kv_padding > 0 {
            let pad_val = "x".repeat(extra_kv_padding);
            push_str_kv(&mut buf, "general.description", &pad_val);
        }

        push_u32_kv(&mut buf, "llama.block_count", 32);
        push_u32_kv(&mut buf, "llama.embedding_length", 4096);
        push_u32_kv(&mut buf, "llama.context_length", 131072);
        push_u32_kv(&mut buf, "llama.attention.head_count", 32);
        push_u32_kv(&mut buf, "llama.attention.head_count_kv", 8);

        // Tensor 0: w [16] F32 at offset 0 (64 bytes)
        let tname = b"w";
        buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        buf.extend_from_slice(tname);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&16u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad + 64, 0);
        buf
    }

    /// Parsed loopback HTTP request captured by the test server.
    #[derive(Debug, Clone)]
    struct CapturedRequest {
        path: String,
        headers: Vec<(String, String)>,
    }

    impl CapturedRequest {
        /// Looks up a header value case-insensitively on this captured HTTP request.
        ///
        /// Accepts `name: &str`. Returns `Option<&str>`. Cannot fail.
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    /// Raw HTTP response returned by a loopback test server handler.
    struct MockResponse {
        status_line: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        send_content_length: bool,
    }

    impl MockResponse {
        /// Constructs a `200 OK` HTTP response with explicit `Content-Length`.
        ///
        /// Accepts `body: Vec<u8>`. Returns [`MockResponse`]. Cannot fail.
        fn ok(body: Vec<u8>) -> Self {
            Self {
                status_line: "HTTP/1.1 200 OK".to_string(),
                headers: vec![(
                    "Content-Type".to_string(),
                    "application/octet-stream".to_string(),
                )],
                body,
                send_content_length: true,
            }
        }

        /// Constructs a `404 Not Found` response with explicit zero `Content-Length`.
        ///
        /// Accepts no arguments. Returns [`MockResponse`]. Cannot fail.
        fn not_found() -> Self {
            Self {
                status_line: "HTTP/1.1 404 Not Found".to_string(),
                headers: Vec::new(),
                body: Vec::new(),
                send_content_length: true,
            }
        }

        /// Constructs a `302 Found` redirect response pointing to `location`.
        ///
        /// Accepts `location: String`. Returns [`MockResponse`]. Cannot fail.
        fn redirect(location: String) -> Self {
            Self {
                status_line: "HTTP/1.1 302 Found".to_string(),
                headers: vec![("Location".to_string(), location)],
                body: Vec::new(),
                send_content_length: true,
            }
        }

        /// Constructs a `206 Partial Content` response slicing `full` according to `Range`.
        ///
        /// Accepts `full: &[u8]` and optional `range_header: Option<&str>`. Returns [`MockResponse`].
        /// Cannot fail.
        fn partial(full: &[u8], range_header: Option<&str>) -> Self {
            let total = full.len() as u64;
            let (start, end) = range_header
                .and_then(|hdr| hdr.strip_prefix("bytes="))
                .and_then(|span| span.split_once('-'))
                .and_then(|(s, e)| Some((s.parse::<u64>().ok()?, e.parse::<u64>().ok()?)))
                .unwrap_or((0, total.saturating_sub(1)));
            let clamped_end = end.min(total.saturating_sub(1));
            let slice = full[start as usize..=clamped_end as usize].to_vec();
            Self {
                status_line: "HTTP/1.1 206 Partial Content".to_string(),
                headers: vec![(
                    "Content-Range".to_string(),
                    format!("bytes {start}-{clamped_end}/{total}"),
                )],
                body: slice,
                send_content_length: true,
            }
        }
    }

    /// Spawns a local `127.0.0.1` HTTP/1.1 test server on a background thread and returns its origin and log.
    ///
    /// Accepts `handler` mapping [`CapturedRequest`] to [`MockResponse`]. Returns
    /// `(origin_url, captured_requests, shutdown_tx)`. Panics if local loopback binding fails.
    fn spawn_loopback_server<F>(
        handler: F,
    ) -> (
        String,
        Arc<Mutex<Vec<CapturedRequest>>>,
        tokio::sync::oneshot::Sender<()>,
    )
    where
        F: Fn(&CapturedRequest) -> MockResponse + Send + Sync + 'static,
    {
        let (addr_tx, addr_rx) = std::sync::mpsc::channel();
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let captured_bg = Arc::clone(&captured);
        let handler = Arc::new(handler);

        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("test server runtime");
            rt.block_on(async move {
                let listener = TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("bind loopback");
                let local_addr = listener.local_addr().expect("local addr");
                addr_tx
                    .send(format!("http://127.0.0.1:{}", local_addr.port()))
                    .expect("send origin");

                loop {
                    tokio::select! {
                        _ = &mut shutdown_rx => break,
                        accepted = listener.accept() => {
                            let Ok((mut stream, _)) = accepted else { break };
                            let captured_conn = Arc::clone(&captured_bg);
                            let handler_conn = Arc::clone(&handler);
                            tokio::spawn(async move {
                                let mut raw = Vec::new();
                                let mut chunk = [0u8; 4096];
                                loop {
                                    let Ok(n) = stream.read(&mut chunk).await else { return };
                                    if n == 0 {
                                        return;
                                    }
                                    raw.extend_from_slice(&chunk[..n]);
                                    if raw.windows(4).any(|w| w == b"\r\n\r\n") || raw.len() > 32_768 {
                                        break;
                                    }
                                }
                                let text = String::from_utf8_lossy(&raw);
                                let mut lines = text.split("\r\n");
                                let req_line = lines.next().unwrap_or("");
                                let path = req_line
                                    .split_whitespace()
                                    .nth(1)
                                    .unwrap_or("/")
                                    .to_string();
                                let mut headers = Vec::new();
                                for line in lines {
                                    if line.is_empty() {
                                        break;
                                    }
                                    if let Some((k, v)) = line.split_once(':') {
                                        headers.push((k.trim().to_string(), v.trim().to_string()));
                                    }
                                }
                                let req = CapturedRequest { path, headers };
                                captured_conn.lock().expect("lock log").push(req.clone());
                                let resp = handler_conn(&req);

                                let mut out = format!("{}\r\n", resp.status_line);
                                for (k, v) in &resp.headers {
                                    out.push_str(&format!("{k}: {v}\r\n"));
                                }
                                if resp.send_content_length {
                                    out.push_str(&format!("Content-Length: {}\r\n", resp.body.len()));
                                }
                                out.push_str("Connection: close\r\n\r\n");
                                let _ = stream.write_all(out.as_bytes()).await;
                                let _ = stream.write_all(&resp.body).await;
                                let _ = stream.shutdown().await;
                            });
                        }
                    }
                }
            });
        });

        let origin = addr_rx.recv().expect("receive server origin");
        (origin, captured, shutdown_tx)
    }

    /// Standard Llama-3-8B style BF16 `config.json` fixture bytes for loopback tests.
    ///
    /// Accepts no arguments. Returns UTF-8 JSON bytes declaring `"torch_dtype": "bfloat16"`.
    /// Cannot fail.
    fn sample_llama_config_json() -> Vec<u8> {
        br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "torch_dtype": "bfloat16",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 131072
        }"#
        .to_vec()
    }

    #[test]
    /// Verifies token count and byte size parsers handle human suffixes and reject invalid/overflow inputs.
    ///
    /// Accepts no arguments. Returns `()` after testing valid and invalid sizes. Panics on mismatch.
    fn numeric_parsers_handle_suffixes_and_reject_invalid_inputs() {
        assert_eq!(parse_token_count("32768").unwrap(), 32_768);
        assert_eq!(parse_token_count("8k").unwrap(), 8_192);
        assert_eq!(parse_token_count("32K").unwrap(), 32_768);
        assert_eq!(parse_token_count("128k").unwrap(), 131_072);
        assert_eq!(parse_token_count("1m").unwrap(), 1_048_576);
        assert_eq!(parse_token_count("0").unwrap_err().exit_code, 1);
        assert_eq!(parse_token_count("0k").unwrap_err().exit_code, 1);
        assert_eq!(parse_token_count("-8k").unwrap_err().exit_code, 1);
        assert_eq!(
            parse_token_count("99999999999999999999m")
                .unwrap_err()
                .exit_code,
            1
        );

        assert_eq!(parse_byte_size("8G", "--vram").unwrap(), 8 * GIB);
        assert_eq!(parse_byte_size("12GiB", "--vram").unwrap(), 12 * GIB);
        assert_eq!(parse_byte_size("24GB", "--vram").unwrap(), 24 * GIB);
        assert_eq!(
            parse_byte_size("4096M", "--vram").unwrap(),
            4096 * 1024 * 1024
        );
        assert_eq!(parse_byte_size("1.5T", "--ram").unwrap(), 1536 * GIB);
        assert_eq!(parse_byte_size("0G", "--vram").unwrap_err().exit_code, 1);
        assert_eq!(parse_byte_size("-8G", "--vram").unwrap_err().exit_code, 1);
        assert_eq!(parse_byte_size("12XYZ", "--vram").unwrap_err().exit_code, 1);
    }

    #[test]
    /// Verifies single `--vram` or `--ram` overrides fail with exit 1 on a unified host while full pairs succeed.
    ///
    /// Accepts no arguments. Returns `()` after checking unified-host override rules. Panics on mismatch.
    fn single_discrete_override_rejected_on_unified_host() {
        let profiles = load_embedded_hardware_profiles().unwrap();
        let unified_host = profiles.find("glytchbot-1").unwrap().clone();

        let mut only_vram = base_args("org/model");
        only_vram.host = None;
        only_vram.vram = Some("12G".to_string());
        let val = validate_cli_options(&only_vram).unwrap();
        let err = resolve_hardware_profile(
            &only_vram,
            &val,
            &profiles,
            None,
            Some(unified_host.clone()),
        )
        .unwrap_err();
        assert_eq!(err.exit_code, 1);

        let mut only_ram = base_args("org/model");
        only_ram.host = None;
        only_ram.ram = Some("32G".to_string());
        let val = validate_cli_options(&only_ram).unwrap();
        let err =
            resolve_hardware_profile(&only_ram, &val, &profiles, None, Some(unified_host.clone()))
                .unwrap_err();
        assert_eq!(err.exit_code, 1);

        let mut both = base_args("org/model");
        both.host = None;
        both.vram = Some("12G".to_string());
        both.ram = Some("32G".to_string());
        let val = validate_cli_options(&both).unwrap();
        let resolved =
            resolve_hardware_profile(&both, &val, &profiles, None, Some(unified_host)).unwrap();
        assert!(!resolved.is_unified());
        assert_eq!(resolved.probe_confidence, ProbeConfidence::ManualOverride);
    }

    #[test]
    /// Verifies unsupported engine + `--kv-quant` combinations fail with exit code 1.
    ///
    /// Accepts no arguments. Returns `()` after asserting allowed and disallowed pairs. Panics on mismatch.
    fn kv_quant_engine_compatibility_matrix() {
        assert!(
            validate_kv_quant_for_allocator(AllocatorModel::VllmPaged, KvQuantFormat::Fp8).is_ok()
        );
        assert!(
            validate_kv_quant_for_allocator(AllocatorModel::VllmPaged, KvQuantFormat::F16).is_ok()
        );
        assert_eq!(
            validate_kv_quant_for_allocator(
                AllocatorModel::VllmPaged,
                KvQuantFormat::MlxAffine4BitG64
            )
            .unwrap_err()
            .exit_code,
            1
        );
        assert_eq!(
            validate_kv_quant_for_allocator(
                AllocatorModel::LlamaCppUnified,
                KvQuantFormat::MlxAffine4BitG64
            )
            .unwrap_err()
            .exit_code,
            1
        );
        assert!(
            validate_kv_quant_for_allocator(
                AllocatorModel::MlxUnified,
                KvQuantFormat::MlxAffine4BitG64
            )
            .is_ok()
        );
    }

    #[test]
    /// Loopback test: standard BF16 HF repo yields observed BF16 plus projected Q8_0/Q4_K_M/Q4_0 rows.
    ///
    /// Accepts no arguments. Returns `()` after exercising `execute_modelfit` over `127.0.0.1`.
    /// Panics on mismatch.
    fn loopback_standard_bf16_hf_repo_produces_observed_and_projected_rows() {
        let (origin, _log, shutdown) = spawn_loopback_server(|req| {
            if req.path == "/api/models/meta-llama/Llama-3.1-8B" {
                MockResponse::ok(
                    br#"{
                        "sha": "rev1234",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "model-00001-of-00002.safetensors", "lfs": {"size": 8000000000}},
                            {"rfilename": "model-00002-of-00002.safetensors", "lfs": {"size": 8000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/meta-llama/Llama-3.1-8B/resolve/rev1234/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let args = base_args("meta-llama/Llama-3.1-8B");
        let report = execute_modelfit(&args, &cfg, None).expect("BF16 HF calculation succeeds");
        let _ = shutdown.send(());

        assert_eq!(report.schema_version, 1);
        assert!(
            report
                .rows
                .iter()
                .any(|r| r.origin == RowOrigin::Observed && r.quant_id == "BF16")
        );
        for projected in ["Q8_0", "Q4_K_M", "Q4_0"] {
            assert!(
                report
                    .rows
                    .iter()
                    .any(|r| r.origin == RowOrigin::Projected && r.quant_id == projected),
                "expected projected {projected} row"
            );
        }

        let text = format_text::render_projection_text(&report, false);
        for line in text.lines() {
            assert!(
                line.chars().count() <= 100,
                "line exceeded 100 cols: {line}"
            );
        }
    }

    #[test]
    /// Loopback test: GGUF-only HF repo falls back 1 hop to `base_model` `config.json`.
    ///
    /// Accepts no arguments. Returns `()` after verifying 1-hop `base_model` resolution.
    /// Panics on mismatch.
    fn loopback_gguf_only_repo_uses_one_hop_base_model_config() {
        let (origin, log, shutdown) = spawn_loopback_server(|req| {
            if req.path == "/api/models/bartowski/Llama-8B-GGUF" {
                MockResponse::ok(
                    br#"{
                        "sha": "ggufrev1",
                        "cardData": {"base_model": "meta-llama/Llama-3.1-8B"},
                        "siblings": [
                            {"rfilename": "Llama-8B-Q4_K_M.gguf", "lfs": {"size": 4900000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/meta-llama/Llama-3.1-8B/resolve/main/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let args = base_args("bartowski/Llama-8B-GGUF");
        let report = execute_modelfit(&args, &cfg, None).expect("1-hop base_model succeeds");
        let _ = shutdown.send(());

        assert_eq!(report.model.num_layers(), 32);
        assert!(
            report
                .rows
                .iter()
                .any(|r| r.origin == RowOrigin::Observed && r.quant_id == "Q4_K_M")
        );
        let paths: Vec<String> = log.lock().unwrap().iter().map(|r| r.path.clone()).collect();
        assert!(
            paths
                .iter()
                .any(|p| p == "/meta-llama/Llama-3.1-8B/resolve/main/config.json")
        );
    }

    #[test]
    /// Loopback test: GGUF-only repo without `base_model` uses 206 `Range` 256 KiB + <=2 MiB retry.
    ///
    /// Accepts no arguments. Returns `()` after verifying both 256 KiB initial range and retry.
    /// Panics on mismatch.
    fn loopback_gguf_range_prefix_and_retry_resolves_geometry() {
        // Put 300 KiB string KV before block_count so 256 KiB truncates KVs and triggers retry!
        let full_gguf = Arc::new(build_synthetic_gguf_bytes(300 * 1024));
        let full_gguf_len = full_gguf.len();
        let gguf_clone = Arc::clone(&full_gguf);

        let (origin, log, shutdown) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/community/Custom-GGUF" {
                MockResponse::ok(
                    format!(
                        r#"{{
                            "sha": "revgguf",
                            "siblings": [
                                {{"rfilename": "Custom-Q4_K_M.gguf", "lfs": {{"size": {full_gguf_len}}}}}
                            ]
                        }}"#
                    )
                    .into_bytes(),
                )
            } else if req.path == "/community/Custom-GGUF/resolve/revgguf/Custom-Q4_K_M.gguf" {
                MockResponse::partial(&gguf_clone, req.header("range"))
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let args = base_args("community/Custom-GGUF");
        let report = execute_modelfit(&args, &cfg, None).expect("GGUF 206 Range retry succeeds");
        let _ = shutdown.send(());

        assert_eq!(report.model.num_layers(), 32);
        let range_reqs: Vec<String> = log
            .lock()
            .unwrap()
            .iter()
            .filter_map(|r| r.header("range").map(str::to_string))
            .collect();
        assert_eq!(range_reqs.len(), 2, "expected initial 256 KiB + 1 retry");
        assert_eq!(range_reqs[0], "bytes=0-262143");
        assert!(range_reqs[1].starts_with("bytes=0-"));
    }

    #[test]
    /// Loopback test: cumulative 4 MiB budget exhaustion, range-ignoring 200 OK, and lengthless body fail closed (exit 2).
    ///
    /// Accepts no arguments. Returns `()` after asserting all three transport failures return exit 2.
    /// Panics on mismatch.
    fn loopback_budget_range_200_and_lengthless_body_fail_closed() {
        // 1. Cumulative 4 MiB budget exceeded
        let (origin_budget, _, shut_budget) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/huge-meta" {
                MockResponse::ok(vec![b' '; 5 * 1024 * 1024])
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_budget = HfClientConfig {
            origin_override: Some(origin_budget),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let err = execute_modelfit(&base_args("org/huge-meta"), &cfg_budget, None).unwrap_err();
        assert_eq!(err.code, "hf_budget_exceeded");
        assert_eq!(err.exit_code, 2);
        let _ = shut_budget.send(());

        // 2. Range-ignoring 200 OK dropped before reading body
        let (origin_range200, _, shut_range200) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/no-range" {
                MockResponse::ok(
                    br#"{"sha": "rev1", "siblings": [{"rfilename": "m-Q4_K_M.gguf", "lfs": {"size": 1000000}}]}"#
                        .to_vec(),
                )
            } else if req.path == "/org/no-range/resolve/rev1/m-Q4_K_M.gguf" {
                MockResponse::ok(vec![0u8; 64 * 1024])
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_range200 = HfClientConfig {
            origin_override: Some(origin_range200),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let err = execute_modelfit(&base_args("org/no-range"), &cfg_range200, None).unwrap_err();
        assert_eq!(err.code, "hf_range_unsupported");
        assert_eq!(err.exit_code, 2);
        let _ = shut_range200.send(());

        // 3. Lengthless metadata response rejected fail-closed
        let (origin_lenless, _, shut_lenless) = spawn_loopback_server(|_| MockResponse {
            status_line: "HTTP/1.1 200 OK".to_string(),
            headers: Vec::new(),
            body: br#"{"sha":"r","siblings":[]}"#.to_vec(),
            send_content_length: false,
        });
        let cfg_lenless = HfClientConfig {
            origin_override: Some(origin_lenless),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let err = execute_modelfit(&base_args("org/lenless"), &cfg_lenless, None).unwrap_err();
        assert_eq!(err.code, "hf_missing_content_length");
        assert_eq!(err.exit_code, 2);
        let _ = shut_lenless.send(());
    }

    #[test]
    /// Loopback test: >3 redirect loop, non-allowlisted host/private-IP redirect, and HF_TOKEN CDN stripping.
    ///
    /// Accepts no arguments. Returns `()` after asserting redirect bounds, SSRF blocking, and auth isolation.
    /// Panics on mismatch.
    fn loopback_redirects_ssrf_blocks_and_hf_token_cdn_stripping() {
        // 1. Redirect loop (>3 hops)
        let (origin_loop, _, shut_loop) =
            spawn_loopback_server(|req| MockResponse::redirect(format!("{}/next", req.path)));
        let cfg_loop = HfClientConfig {
            origin_override: Some(origin_loop),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let err = execute_modelfit(&base_args("org/loop"), &cfg_loop, None).unwrap_err();
        assert_eq!(err.code, "hf_too_many_redirects");
        assert_eq!(err.exit_code, 2);
        let _ = shut_loop.send(());

        // 2. Non-allowlisted host redirect blocked
        let (origin_evil, _, shut_evil) = spawn_loopback_server(|_| {
            MockResponse::redirect("https://evil.example/steal".to_string())
        });
        let cfg_evil = HfClientConfig {
            origin_override: Some(origin_evil),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let err = execute_modelfit(&base_args("org/evil-redir"), &cfg_evil, None).unwrap_err();
        assert_eq!(err.code, "hf_disallowed_host");
        assert_eq!(err.exit_code, 2);
        let _ = shut_evil.send(());

        // 3. Private metadata IP redirect blocked
        let (origin_priv, _, shut_priv) = spawn_loopback_server(|_| {
            MockResponse::redirect("http://169.254.169.254/latest/meta-data/".to_string())
        });
        let cfg_priv = HfClientConfig {
            origin_override: Some(origin_priv),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let err = execute_modelfit(&base_args("org/priv-redir"), &cfg_priv, None).unwrap_err();
        assert_eq!(err.code, "hf_disallowed_host");
        assert_eq!(err.exit_code, 2);
        let _ = shut_priv.send(());

        // 4. HF_TOKEN present on primary origin and strictly stripped on cross-origin CDN redirect!
        let (cdn_origin, cdn_log, shut_cdn) = spawn_loopback_server(|req| {
            if req.path == "/cdn/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else {
                MockResponse::not_found()
            }
        });
        let cdn_target = format!("{cdn_origin}/cdn/config.json");
        let (primary_origin, primary_log, shut_primary) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/org/gated-model" {
                MockResponse::ok(
                    br#"{
                        "sha": "rev99",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "model.safetensors", "lfs": {"size": 16000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/gated-model/resolve/rev99/config.json" {
                MockResponse::redirect(cdn_target.clone())
            } else {
                MockResponse::not_found()
            }
        });

        let cfg_auth = HfClientConfig {
            origin_override: Some(primary_origin),
            allow_loopback_for_tests: true,
            hf_token: Some("hf_test_secret_token_do_not_leak".to_string()),
            ..HfClientConfig::default()
        };
        let report = execute_modelfit(&base_args("org/gated-model"), &cfg_auth, None)
            .expect("authenticated primary + CDN redirect succeeds");
        let _ = shut_primary.send(());
        let _ = shut_cdn.send(());

        assert_eq!(report.model.num_layers(), 32);
        let primary_reqs = primary_log.lock().unwrap();
        assert!(!primary_reqs.is_empty());
        for req in primary_reqs.iter() {
            assert_eq!(
                req.header("authorization"),
                Some("Bearer hf_test_secret_token_do_not_leak"),
                "primary origin must receive HF_TOKEN"
            );
        }
        let cdn_reqs = cdn_log.lock().unwrap();
        assert_eq!(cdn_reqs.len(), 1);
        assert_eq!(
            cdn_reqs[0].header("authorization"),
            None,
            "cross-origin CDN hop MUST strip Authorization header"
        );
    }

    #[test]
    /// Loopback test: `*.safetensors.index.json` groups non-canonical shards, excludes missing shards, and withholds over-budget fragmented Safetensors cleanly.
    ///
    /// Accepts no arguments. Returns `()` after testing all three remote Safetensors index cases.
    /// Panics on assertion mismatch.
    fn loopback_hf_safetensors_index_groups_excludes_missing_and_withholds_over_budget() {
        // (a) Non-canonical indexed shards grouped as 1 package with summed bytes (16 GB)
        let (origin_ok, _, shut_ok) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/custom-sharded" {
                MockResponse::ok(
                    br#"{
                        "sha": "revidx1",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "model.safetensors.index.json", "size": 256},
                            {"rfilename": "weights_part_a.safetensors", "lfs": {"size": 8000000000}},
                            {"rfilename": "weights_part_b.safetensors", "lfs": {"size": 8000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/custom-sharded/resolve/revidx1/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else if req.path == "/org/custom-sharded/resolve/revidx1/model.safetensors.index.json"
            {
                MockResponse::ok(
                    br#"{
                        "metadata": {"total_size": 16000000000},
                        "weight_map": {
                            "model.layers.0.weight": "weights_part_a.safetensors",
                            "model.layers.1.weight": "weights_part_b.safetensors"
                        }
                    }"#
                    .to_vec(),
                )
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_ok = HfClientConfig {
            origin_override: Some(origin_ok),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_ok = execute_modelfit(&base_args("org/custom-sharded"), &cfg_ok, None)
            .expect("indexed non-canonical shards succeed");
        let _ = shut_ok.send(());

        let observed_ok: Vec<_> = report_ok
            .rows
            .iter()
            .filter(|r| r.origin == RowOrigin::Observed)
            .collect();
        assert_eq!(
            observed_ok.len(),
            1,
            "two non-canonical indexed shards must group into exactly 1 observed row"
        );
        assert_eq!(observed_ok[0].download_bytes, 16_000_000_000);
        assert_eq!(report_ok.model.observed_artifacts.len(), 1);
        assert_eq!(report_ok.model.observed_artifacts[0].filenames.len(), 2);
        assert_eq!(
            report_ok.model.observed_artifacts[0].membership_source,
            "safetensors_index_weight_map"
        );

        // (b) Missing indexed shard withheld from observed rows with explicit warning
        let (origin_miss, _, shut_miss) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/missing-shard" {
                MockResponse::ok(
                    br#"{
                        "sha": "revidx2",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "model.safetensors.index.json", "size": 256},
                            {"rfilename": "weights_part_a.safetensors", "lfs": {"size": 8000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/missing-shard/resolve/revidx2/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else if req.path == "/org/missing-shard/resolve/revidx2/model.safetensors.index.json"
            {
                MockResponse::ok(
                    br#"{
                        "weight_map": {
                            "model.layers.0.weight": "weights_part_a.safetensors",
                            "model.layers.1.weight": "weights_part_b.safetensors"
                        }
                    }"#
                    .to_vec(),
                )
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_miss = HfClientConfig {
            origin_override: Some(origin_miss),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_miss = execute_modelfit(&base_args("org/missing-shard"), &cfg_miss, None)
            .expect("missing shard still yields projected rows cleanly");
        let _ = shut_miss.send(());

        assert!(
            report_miss
                .rows
                .iter()
                .all(|r| r.origin != RowOrigin::Observed),
            "incomplete indexed shard must NEVER appear as a standalone observed row"
        );
        assert!(
            report_miss
                .warnings
                .iter()
                .any(|w| w.contains("Incomplete safetensors shard index")),
            "expected incomplete index warning, got: {:?}",
            report_miss.warnings
        );

        // (c) Over-budget index (>4 MiB) withholds ungrouped Safetensors cleanly while keeping projected tiers
        let (origin_big, _, shut_big) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/huge-index" {
                MockResponse::ok(
                    br#"{
                        "sha": "revidx3",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "model.safetensors.index.json", "size": 5242880},
                            {"rfilename": "weights_part_a.safetensors", "lfs": {"size": 8000000000}},
                            {"rfilename": "weights_part_b.safetensors", "lfs": {"size": 8000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/huge-index/resolve/revidx3/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_big = HfClientConfig {
            origin_override: Some(origin_big),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_big = execute_modelfit(&base_args("org/huge-index"), &cfg_big, None)
            .expect("over-budget index still yields projected tiers cleanly");
        let _ = shut_big.send(());

        assert!(
            report_big
                .rows
                .iter()
                .all(|r| r.origin != RowOrigin::Observed),
            "unresolved over-budget index must withhold ungrouped Safetensors shards"
        );
        assert!(
            report_big
                .rows
                .iter()
                .any(|r| r.origin == RowOrigin::Projected && r.quant_id == "Q4_K_M"),
            "analytical projected rows from config.json must still render cleanly"
        );
        assert!(
            report_big
                .warnings
                .iter()
                .any(|w| w.contains("4 MiB metadata limit")),
            "expected factual unresolved-index warning, got: {:?}",
            report_big.warnings
        );
    }

    #[test]
    /// Loopback test: remote GGUF fallback ignores tiny draft GGUF and propagates `largest_tensor_bytes` to startup scratch.
    ///
    /// Accepts no arguments. Returns `()` after asserting draft exclusion and startup scratch wiring.
    /// Panics on assertion mismatch.
    fn loopback_gguf_skips_draft_and_propagates_largest_tensor_bytes() {
        // Build a primary GGUF header with a 64 MiB tensor entry (67_108_864 B) while only serving header prefix.
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        hdr.extend_from_slice(&8u64.to_le_bytes()); // 8 KVs

        let push_str = |out: &mut Vec<u8>, k: &str, v: &str| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        };
        let push_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        };

        push_str(&mut hdr, "general.architecture", "llama");
        push_str(&mut hdr, "general.name", "Primary-8B");
        push_u32(&mut hdr, "general.file_type", 15);
        push_u32(&mut hdr, "llama.block_count", 32);
        push_u32(&mut hdr, "llama.embedding_length", 4096);
        push_u32(&mut hdr, "llama.context_length", 131072);
        push_u32(&mut hdr, "llama.attention.head_count", 32);
        push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

        // Tensor 0: token_embd.weight [16_777_216] F32 = 67_108_864 bytes (64 MiB)
        let tname = b"token_embd.weight";
        hdr.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        hdr.extend_from_slice(tname);
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&16_777_216u64.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let pad = (32 - (hdr.len() % 32)) % 32;
        hdr.resize(hdr.len() + pad, 0);

        let prefix_bytes = Arc::new(hdr);
        let total_object_len = 500_000_000u64;
        let prefix_bg = Arc::clone(&prefix_bytes);

        let (origin, log, shutdown) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/community/With-Draft-GGUF" {
                MockResponse::ok(
                    format!(
                        r#"{{
                            "sha": "revd1",
                            "siblings": [
                                {{"rfilename": "Primary-draft-Q4_K_M.gguf", "lfs": {{"size": 200000000}}}},
                                {{"rfilename": "Primary-Q4_K_M.gguf", "lfs": {{"size": {total_object_len}}}}}
                            ]
                        }}"#
                    )
                    .into_bytes(),
                )
            } else if req.path == "/community/With-Draft-GGUF/resolve/revd1/Primary-Q4_K_M.gguf" {
                let end = prefix_bg.len() as u64 - 1;
                MockResponse {
                    status_line: "HTTP/1.1 206 Partial Content".to_string(),
                    headers: vec![(
                        "Content-Range".to_string(),
                        format!("bytes 0-{end}/{total_object_len}"),
                    )],
                    body: prefix_bg.as_ref().clone(),
                    send_content_length: true,
                }
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report = execute_modelfit(&base_args("community/With-Draft-GGUF"), &cfg, None)
            .expect("GGUF repo with draft resolves primary geometry");
        let _ = shutdown.send(());

        let paths: Vec<String> = log.lock().unwrap().iter().map(|r| r.path.clone()).collect();
        assert!(
            paths.iter().all(|p| !p.contains("draft")),
            "draft GGUF must NEVER be fetched: {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p.ends_with("/Primary-Q4_K_M.gguf")),
            "primary GGUF must be fetched: {paths:?}"
        );
        assert_eq!(
            report.model.observed_artifacts[0].largest_tensor_bytes,
            Some(67_108_864)
        );
        assert!(
            !report.model.observed_artifacts[0].largest_tensor_is_lower_bound,
            "single-shard remote GGUF must not be marked lower-bound"
        );
        let unified_pool = report.rows[0]
            .placement
            .unified_pool
            .as_ref()
            .expect("unified pool present");
        assert_eq!(unified_pool.load_scratch_bytes, 67_108_864);
    }

    #[test]
    /// Loopback test: nested `fp8/model.safetensors.index.json` groups complete shards, withholds missing-shard fragments, and withholds budget-capped nested fragments.
    ///
    /// Accepts no arguments. Returns `()` after testing all three nested Safetensors index cases
    /// end-to-end through `execute_modelfit`. Panics on assertion mismatch.
    fn loopback_nested_safetensors_index_groups_complete_and_withholds_incomplete_or_capped() {
        // (a) Complete nested `fp8/model.safetensors.index.json` groups `fp8/part_a.safetensors` + `fp8/part_b.safetensors` into 1 complete package
        let (origin_ok, _, shut_ok) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/nested-fp8" {
                MockResponse::ok(
                    br#"{
                        "sha": "revnest1",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "fp8/model.safetensors.index.json", "size": 256},
                            {"rfilename": "fp8/part_a.safetensors", "lfs": {"size": 4000000000}},
                            {"rfilename": "fp8/part_b.safetensors", "lfs": {"size": 4000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/nested-fp8/resolve/revnest1/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else if req.path
                == "/org/nested-fp8/resolve/revnest1/fp8/model.safetensors.index.json"
            {
                MockResponse::ok(
                    br#"{
                        "weight_map": {
                            "model.layers.0.weight": "part_a.safetensors",
                            "model.layers.1.weight": "part_b.safetensors"
                        }
                    }"#
                    .to_vec(),
                )
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_ok = HfClientConfig {
            origin_override: Some(origin_ok),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_ok = execute_modelfit(&base_args("org/nested-fp8"), &cfg_ok, None)
            .expect("nested complete index succeeds");
        let _ = shut_ok.send(());

        let observed_ok: Vec<_> = report_ok
            .rows
            .iter()
            .filter(|r| r.origin == RowOrigin::Observed)
            .collect();
        assert_eq!(observed_ok.len(), 1);
        assert_eq!(observed_ok[0].download_bytes, 8_000_000_000);
        assert_eq!(observed_ok[0].quant_id, "FP8");
        assert_eq!(report_ok.model.observed_artifacts.len(), 1);
        assert_eq!(
            report_ok.model.observed_artifacts[0].filenames,
            vec![
                "fp8/part_a.safetensors".to_string(),
                "fp8/part_b.safetensors".to_string()
            ]
        );
        assert_eq!(
            report_ok.model.observed_artifacts[0].membership_source,
            "safetensors_index_weight_map"
        );

        // (b) Nested index missing 1 shard -> fragments in `fp8/` withheld with warning
        let (origin_miss, _, shut_miss) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/nested-missing" {
                MockResponse::ok(
                    br#"{
                        "sha": "revnest2",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "fp8/model.safetensors.index.json", "size": 256},
                            {"rfilename": "fp8/part_a.safetensors", "lfs": {"size": 4000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/nested-missing/resolve/revnest2/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else if req.path
                == "/org/nested-missing/resolve/revnest2/fp8/model.safetensors.index.json"
            {
                MockResponse::ok(
                    br#"{
                        "weight_map": {
                            "model.layers.0.weight": "part_a.safetensors",
                            "model.layers.1.weight": "part_b.safetensors"
                        }
                    }"#
                    .to_vec(),
                )
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_miss = HfClientConfig {
            origin_override: Some(origin_miss),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_miss = execute_modelfit(&base_args("org/nested-missing"), &cfg_miss, None)
            .expect("nested missing shard still produces projected rows");
        let _ = shut_miss.send(());

        assert!(
            report_miss
                .rows
                .iter()
                .all(|r| r.origin != RowOrigin::Observed),
            "incomplete nested Safetensors fragments must NEVER become standalone observed rows"
        );
        assert!(
            report_miss
                .warnings
                .iter()
                .any(|w| w.contains("Incomplete safetensors shard index")
                    && w.contains("fp8/model.safetensors.index.json")),
            "expected nested incomplete index warning, got: {:?}",
            report_miss.warnings
        );

        // (c) Nested index exceeding request/byte cap -> nested `.safetensors` fragments withheld with warning
        let (origin_cap, _, shut_cap) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/nested-capped" {
                MockResponse::ok(
                    br#"{
                        "sha": "revnest3",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "fp8/model.safetensors.index.json", "size": 256},
                            {"rfilename": "fp8/part_a.safetensors", "lfs": {"size": 4000000000}},
                            {"rfilename": "fp8/part_b.safetensors", "lfs": {"size": 4000000000}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/nested-capped/resolve/revnest3/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else {
                MockResponse::not_found()
            }
        });
        // Tight request cap = 2 allows /api/models and config.json, leaving 0 requests for nested index.
        let cfg_cap = HfClientConfig {
            origin_override: Some(origin_cap),
            allow_loopback_for_tests: true,
            max_total_requests: 2,
            ..HfClientConfig::default()
        };
        let report_cap = execute_modelfit(&base_args("org/nested-capped"), &cfg_cap, None)
            .expect("request-capped nested index withholds fragments cleanly");
        let _ = shut_cap.send(());

        assert!(
            report_cap
                .rows
                .iter()
                .all(|r| r.origin != RowOrigin::Observed),
            "request-capped nested Safetensors fragments must be withheld"
        );
        assert!(
            report_cap
                .warnings
                .iter()
                .any(|w| w.contains("fp8/model.safetensors.index.json")
                    && w.contains("request limit")),
            "expected request-limit withholding warning, got: {:?}",
            report_cap.warnings
        );
    }

    #[test]
    /// Loopback test: remote split GGUF sets `uninspected_max_shard_bytes` and bounds startup scratch by the uninspected shard size.
    ///
    /// Accepts no arguments. Returns `()` after asserting `largest_tensor_is_lower_bound == true`,
    /// `uninspected_max_shard_bytes == Some(2 GiB)`, `load_scratch_bytes == 2 GiB`, and a factual
    /// jargon-free shard-1 warning. Panics on assertion mismatch.
    fn loopback_remote_split_gguf_marks_shard_one_largest_tensor_as_lower_bound() {
        // Shard 1 declares split.no=0, split.count=2 and a tiny 4 MiB tensor, while shard 2 is 2 GiB uninspected.
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        hdr.extend_from_slice(&10u64.to_le_bytes()); // 10 KVs

        let push_str = |out: &mut Vec<u8>, k: &str, v: &str| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        };
        let push_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        };

        push_str(&mut hdr, "general.architecture", "llama");
        push_str(&mut hdr, "general.name", "Remote-Split-8B");
        push_u32(&mut hdr, "general.file_type", 15);
        push_u32(&mut hdr, "split.no", 0);
        push_u32(&mut hdr, "split.count", 2);
        push_u32(&mut hdr, "llama.block_count", 32);
        push_u32(&mut hdr, "llama.embedding_length", 4096);
        push_u32(&mut hdr, "llama.context_length", 131072);
        push_u32(&mut hdr, "llama.attention.head_count", 32);
        push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

        // Shard 1 tensor: 4 MiB (1_048_576 F32 elements = 4_194_304 bytes)
        let shard1_tensor_bytes: u64 = 4 * 1024 * 1024;
        let tname = b"blk.0.attn_q.weight";
        hdr.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        hdr.extend_from_slice(tname);
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(shard1_tensor_bytes / 4).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let pad = (32 - (hdr.len() % 32)) % 32;
        hdr.resize(hdr.len() + pad, 0);

        let prefix_bytes = Arc::new(hdr);
        let shard_len: u64 = 2 * GIB;
        let prefix_bg = Arc::clone(&prefix_bytes);

        let (origin, _, shutdown) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/community/Split-GGUF" {
                MockResponse::ok(
                    format!(
                        r#"{{
                            "sha": "revsplit1",
                            "siblings": [
                                {{"rfilename": "Split-Q4_K_M-00001-of-00002.gguf", "lfs": {{"size": {shard_len}}}}},
                                {{"rfilename": "Split-Q4_K_M-00002-of-00002.gguf", "lfs": {{"size": {shard_len}}}}}
                            ]
                        }}"#
                    )
                    .into_bytes(),
                )
            } else if req.path
                == "/community/Split-GGUF/resolve/revsplit1/Split-Q4_K_M-00001-of-00002.gguf"
            {
                let end = prefix_bg.len() as u64 - 1;
                MockResponse {
                    status_line: "HTTP/1.1 206 Partial Content".to_string(),
                    headers: vec![(
                        "Content-Range".to_string(),
                        format!("bytes 0-{end}/{shard_len}"),
                    )],
                    body: prefix_bg.as_ref().clone(),
                    send_content_length: true,
                }
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report = execute_modelfit(&base_args("community/Split-GGUF"), &cfg, None)
            .expect("remote split GGUF resolves cleanly");
        let _ = shutdown.send(());

        assert_eq!(report.model.observed_artifacts.len(), 1);
        let obs = &report.model.observed_artifacts[0];
        assert!(obs.is_sharded);
        assert_eq!(obs.shard_count, 2);
        assert_eq!(obs.largest_tensor_bytes, Some(shard1_tensor_bytes));
        assert!(
            obs.largest_tensor_is_lower_bound,
            "remote split GGUF shard-1 scan MUST set largest_tensor_is_lower_bound = true"
        );
        assert_eq!(
            obs.uninspected_max_shard_bytes,
            Some(shard_len),
            "uninspected shard 2 size (2 GiB) must populate uninspected_max_shard_bytes"
        );
        let unified_pool = report.rows[0]
            .placement
            .unified_pool
            .as_ref()
            .expect("unified pool present");
        assert_eq!(
            unified_pool.load_scratch_bytes, shard_len,
            "provable startup bound must use max(shard1_largest, uninspected_max_shard_bytes)"
        );
        assert!(
            report.warnings.iter().any(|w| {
                w.contains("only shard 1 of the remote split GGUF")
                    && w.contains("maximum uninspected shard file size")
            }),
            "expected factual shard-1 upper-bound warning, got: {:?}",
            report.warnings
        );
    }

    #[test]
    /// Loopback test: remote split GGUF with 18 MiB shard 1 + 1,152 MiB uninspected shard 2 fails to fit on `--unified 3GiB` (`ee1d32f6816d`).
    ///
    /// Accepts no arguments. Returns `()` after serializing JSON v1 and asserting
    /// `uninspected_max_shard_bytes == 1_207_959_552`, `load_scratch_bytes == 1_207_959_552`,
    /// `startup_peak_bytes >= 2_971_665_000`, and `verdict == "does_not_fit"`. Panics on mismatch.
    fn loopback_remote_split_gguf_uninspected_shard_two_forces_does_not_fit_on_3gib() {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        hdr.extend_from_slice(&10u64.to_le_bytes()); // 10 KVs

        let push_str = |out: &mut Vec<u8>, k: &str, v: &str| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        };
        let push_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        };

        push_str(&mut hdr, "general.architecture", "llama");
        push_str(&mut hdr, "general.name", "Remote-Asymmetric-Split");
        push_u32(&mut hdr, "general.file_type", 15); // Q4_K_M
        push_u32(&mut hdr, "split.no", 0);
        push_u32(&mut hdr, "split.count", 2);
        push_u32(&mut hdr, "llama.block_count", 32);
        push_u32(&mut hdr, "llama.embedding_length", 4096);
        push_u32(&mut hdr, "llama.context_length", 131_072);
        push_u32(&mut hdr, "llama.attention.head_count", 32);
        push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

        let shard1_tensor_bytes: u64 = 18 * 1024 * 1024;
        let tname = b"blk.0.attn_q.weight";
        hdr.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        hdr.extend_from_slice(tname);
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(shard1_tensor_bytes / 4).to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let pad = (32 - (hdr.len() % 32)) % 32;
        hdr.resize(hdr.len() + pad, 0);

        let shard1_len: u64 = (hdr.len() as u64) + shard1_tensor_bytes;
        let shard2_len: u64 = 1_152 * 1024 * 1024; // 1_207_959_552 B
        assert_eq!(shard2_len, 1_207_959_552);

        let prefix_bytes = Arc::new(hdr);
        let prefix_bg = Arc::clone(&prefix_bytes);

        let (origin, _, shutdown) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/community/Asym-Split-GGUF" {
                MockResponse::ok(
                    format!(
                        r#"{{
                            "sha": "revasym1",
                            "siblings": [
                                {{"rfilename": "Asym-Q4_K_M-00001-of-00002.gguf", "lfs": {{"size": {shard1_len}}}}},
                                {{"rfilename": "Asym-Q4_K_M-00002-of-00002.gguf", "lfs": {{"size": {shard2_len}}}}}
                            ]
                        }}"#
                    )
                    .into_bytes(),
                )
            } else if req.path
                == "/community/Asym-Split-GGUF/resolve/revasym1/Asym-Q4_K_M-00001-of-00002.gguf"
            {
                let end = prefix_bg.len() as u64 - 1;
                MockResponse {
                    status_line: "HTTP/1.1 206 Partial Content".to_string(),
                    headers: vec![(
                        "Content-Range".to_string(),
                        format!("bytes 0-{end}/{shard1_len}"),
                    )],
                    body: prefix_bg.as_ref().clone(),
                    send_content_length: true,
                }
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let mut args = base_args("community/Asym-Split-GGUF");
        args.host = None;
        args.unified = Some("3GiB".to_string());
        args.format = CalcFormatArg::Json;

        let report = execute_modelfit(&args, &cfg, None)
            .expect("asymmetric remote split GGUF resolves cleanly");
        let _ = shutdown.send(());

        let json_text =
            format_json::render_projection_json(&report).expect("projection report JSON renders");
        let json_val: serde_json::Value =
            serde_json::from_str(&json_text).expect("valid JSON document");

        let obs = &json_val["model"]["observed_artifacts"][0];
        let row = &json_val["rows"][0];
        let pool = &row["placement"]["unified_pool"];

        assert_eq!(
            obs["uninspected_max_shard_bytes"],
            serde_json::json!(1_207_959_552_u64)
        );
        assert_eq!(
            pool["load_scratch_bytes"],
            serde_json::json!(1_207_959_552_u64)
        );
        let startup_peak = pool["startup_peak_bytes"]
            .as_u64()
            .expect("startup_peak_bytes present");
        assert!(
            startup_peak >= 2_971_665_000,
            "expected startup_peak_bytes >= 2_971_665_000, got {startup_peak}"
        );
        assert_eq!(
            row["placement"]["verdict"],
            serde_json::json!("does_not_fit")
        );

        let text = format_text::render_projection_text(&report, false);
        for line in text.lines() {
            assert!(
                line.chars().count() <= 100,
                "default text line exceeded 100 cols: {line}"
            );
        }
    }

    #[test]
    /// Verifies `run_with_command_deadline` returns `hf_timeout` promptly without waiting on stalled Tokio blocking-pool tasks (`d0ec7287c72d`).
    ///
    /// Accepts no arguments. Spawns a 30-second blocking sleep task inside a 120 ms deadline and
    /// asserts `Err("hf_timeout")` returns in under 1 second via `Runtime::shutdown_background`.
    /// Panics on mismatch.
    fn command_deadline_shuts_down_stalled_blocking_work_without_waiting() {
        let start = std::time::Instant::now();
        let err = run_with_command_deadline::<(), _>(Duration::from_millis(120), async {
            let _ = tokio::task::spawn_blocking(|| {
                std::thread::sleep(Duration::from_secs(30));
            })
            .await;
            Ok(())
        })
        .unwrap_err();
        let elapsed = start.elapsed();

        assert_eq!(err.code, "hf_timeout");
        assert_eq!(err.exit_code, 2);
        assert!(
            elapsed < Duration::from_secs(1),
            "command deadline must not wait for stalled blocking-pool work (elapsed: {elapsed:?})"
        );
    }

    #[test]
    /// Verifies `BlockedDirTrie` and `is_safetensors_in_blocked_dir` scale in `O(path.len())` without partial-prefix false positives (`ec7f6a491672`, `6061d18dbf1b`).
    ///
    /// Accepts no arguments. Populates 2,000 blocked directories plus a deeply nested 200-segment
    /// path, checking exact, descendant, sibling, root, and partial-name-prefix edge cases. Panics
    /// on assertion mismatch.
    fn blocked_dir_ancestor_lookup_scales_cleanly_without_partial_prefix_false_positives() {
        let mut blocked = BlockedDirTrie::default();
        for i in 0..2_000_usize {
            blocked.insert(&format!("blocked_dir_{i:04}"));
        }
        blocked.insert("fp8");

        // Exact directory and deep descendant matches must be blocked.
        assert!(is_safetensors_in_blocked_dir(
            "fp8/model.safetensors",
            &blocked
        ));
        assert!(is_safetensors_in_blocked_dir(
            "fp8/sub/deep/model.safetensors",
            &blocked
        ));
        assert!(is_safetensors_in_blocked_dir(
            "blocked_dir_1999/nested/shard.safetensors",
            &blocked
        ));

        // Partial directory-name prefixes and non-safetensors files must NOT be blocked.
        assert!(!is_safetensors_in_blocked_dir(
            "fp80/model.safetensors",
            &blocked
        ));
        assert!(!is_safetensors_in_blocked_dir(
            "blocked_dir_19990/model.safetensors",
            &blocked
        ));
        assert!(!is_safetensors_in_blocked_dir("fp8/config.json", &blocked));

        // Deeply nested 200-segment directory path hashes each segment at most once (`O(path.len())`).
        let deep_segments: Vec<String> = (0..200_usize).map(|i| format!("seg_{i:03}")).collect();
        let deep_dir = deep_segments.join("/");
        let deep_parent_only = deep_segments[..199].join("/");
        blocked.insert(&deep_dir);
        assert!(is_safetensors_in_blocked_dir(
            &format!("{deep_dir}/model.safetensors"),
            &blocked
        ));
        assert!(is_safetensors_in_blocked_dir(
            &format!("{deep_dir}/leaf/model.safetensors"),
            &blocked
        ));
        assert!(!is_safetensors_in_blocked_dir(
            &format!("{deep_dir}_other/model.safetensors"),
            &blocked
        ));
        assert!(!is_safetensors_in_blocked_dir(
            &format!("{deep_parent_only}/safe/model.safetensors"),
            &blocked
        ));
        assert!(!is_safetensors_in_blocked_dir(
            &format!("{deep_parent_only}/model.safetensors"),
            &blocked
        ));

        // 2,000 unaffected nested files across 2,000 blocked dirs complete in milliseconds.
        let start = std::time::Instant::now();
        for i in 0..2_000_usize {
            let path = format!("safe_dir_{i:04}/nested/sub/model.safetensors");
            assert!(!is_safetensors_in_blocked_dir(&path, &blocked));
        }
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "ancestor lookup across 2,000 x 2,000 entries took {:?}",
            start.elapsed()
        );

        // Root block `""` blocks all `.safetensors` files at root and nested paths.
        blocked.insert("");
        assert!(is_safetensors_in_blocked_dir("model.safetensors", &blocked));
        assert!(is_safetensors_in_blocked_dir(
            "safe_dir_0000/nested/model.safetensors",
            &blocked
        ));
        assert!(!is_safetensors_in_blocked_dir("config.json", &blocked));
    }

    #[test]
    /// Loopback test: indexed Safetensors shard with missing/zero size metadata is withheld with warning while projected tiers still render (`2ce5d96661f8`).
    ///
    /// Accepts no arguments. Tests both a 2-shard indexed Safetensors package where shard 2 omits
    /// API size metadata (`bytes == 0`) and an unindexed remote weight file with omitted size,
    /// asserting zero observed rows are emitted, factual warnings are surfaced, and projected tiers
    /// from `config.json` still render cleanly. Panics on mismatch.
    fn loopback_indexed_and_unindexed_zero_byte_weights_withheld_with_warning() {
        // (a) Indexed Safetensors package where 1 of 2 shards omits size metadata (`bytes == 0`).
        let (origin_idx, _, shut_idx) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/unsized-indexed" {
                MockResponse::ok(
                    br#"{
                        "sha": "revunsized1",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "fp8/model.safetensors.index.json", "size": 256},
                            {"rfilename": "fp8/part_a.safetensors", "lfs": {"size": 4000000000}},
                            {"rfilename": "fp8/part_b.safetensors"}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/unsized-indexed/resolve/revunsized1/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else if req.path
                == "/org/unsized-indexed/resolve/revunsized1/fp8/model.safetensors.index.json"
            {
                MockResponse::ok(
                    br#"{
                        "weight_map": {
                            "model.layers.0.weight": "part_a.safetensors",
                            "model.layers.1.weight": "part_b.safetensors"
                        }
                    }"#
                    .to_vec(),
                )
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_idx = HfClientConfig {
            origin_override: Some(origin_idx),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_idx = execute_modelfit(&base_args("org/unsized-indexed"), &cfg_idx, None)
            .expect("unsized indexed package still yields projected tiers cleanly");
        let _ = shut_idx.send(());

        assert!(
            report_idx
                .rows
                .iter()
                .all(|r| r.origin != RowOrigin::Observed),
            "indexed package with missing shard size must NEVER emit an observed row"
        );
        assert!(
            report_idx
                .rows
                .iter()
                .any(|r| r.origin == RowOrigin::Projected && r.quant_id == "Q4_K_M"),
            "projected tiers from config.json must still render cleanly"
        );
        assert!(
            report_idx.warnings.iter().any(|w| {
                w.contains("file size metadata was missing") && w.contains("fp8/part_b.safetensors")
            }),
            "expected missing-size warning for indexed shard, got: {:?}",
            report_idx.warnings
        );

        // (b) Unindexed remote weight file omitting size metadata (`bytes == 0`) is withheld cleanly.
        let (origin_raw, _, shut_raw) = spawn_loopback_server(|req| {
            if req.path == "/api/models/org/unsized-single" {
                MockResponse::ok(
                    br#"{
                        "sha": "revunsized2",
                        "siblings": [
                            {"rfilename": "config.json", "size": 512},
                            {"rfilename": "model-Q4_K_M.gguf"}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/unsized-single/resolve/revunsized2/config.json" {
                MockResponse::ok(sample_llama_config_json())
            } else {
                MockResponse::not_found()
            }
        });
        let cfg_raw = HfClientConfig {
            origin_override: Some(origin_raw),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let report_raw = execute_modelfit(&base_args("org/unsized-single"), &cfg_raw, None)
            .expect("unsized single weight file still yields projected tiers cleanly");
        let _ = shut_raw.send(());

        assert!(
            report_raw
                .rows
                .iter()
                .all(|r| r.origin != RowOrigin::Observed),
            "zero-byte unindexed weight file must NEVER emit an observed row"
        );
        assert!(
            report_raw
                .rows
                .iter()
                .any(|r| r.origin == RowOrigin::Projected && r.quant_id == "Q4_K_M")
        );
        assert!(
            report_raw.warnings.iter().any(|w| {
                w.contains("file size metadata was missing") && w.contains("model-Q4_K_M.gguf")
            }),
            "expected missing-size warning for unindexed weight file, got: {:?}",
            report_raw.warnings
        );
    }

    #[test]
    /// Verifies remote GGUF whose prefix completed with `has_unknown_dtype_extent = true` uses shard file size upper bound (`2ef25fdae31a`).
    ///
    /// Accepts no arguments. Tests both a single-shard remote GGUF and a 2-shard remote GGUF where
    /// shard 1 is larger than shard 2 and completed with `has_unknown_dtype_extent = true` and
    /// `largest_tensor_bytes = None`, asserting `largest_tensor_bytes == None`,
    /// `largest_tensor_is_lower_bound == true`, `uninspected_max_shard_bytes == Some(max_shard_size)`
    /// (including shard 1 itself), and a factual warning. Panics on assertion mismatch.
    fn remote_gguf_with_unknown_dtype_extent_uses_shard_file_size_upper_bound() {
        use glassbox_inspect::models::{GgufGeometryFacts, GgufGeometryRead, GgufTensorInventory};
        use hf::HfRepoFile;

        let file_size: u64 = 1_152 * 1024 * 1024 + 512;
        let unknown_prefix = GgufGeometryRead {
            facts: GgufGeometryFacts {
                architecture: Some("llama".to_string()),
                name: Some("Unknown-Dtype-Remote".to_string()),
                file_type: Some(15),
                block_count: Some(32),
                embedding_length: Some(4096),
                context_length: Some(131_072),
                attention_head_count: Some(32),
                attention_head_count_kv: Some(8),
                ..GgufGeometryFacts::default()
            },
            coverage: GgufScanCoverage::Complete,
            tensors: Some(GgufTensorInventory {
                total_tensors: 1,
                total_elements: 301_989_888,
                total_unpadded_bytes: None,
                block_unpadded_bytes: None,
                non_block_unpadded_bytes: None,
                largest_tensor_bytes: None,
                by_dtype: BTreeMap::new(),
                has_unknown_dtype_extent: true,
            }),
            dir_end_offset: Some(512),
        };

        // (a) Single-shard remote GGUF with completed directory and unknown tensor encoding.
        let single_bundle = HfMetadataBundle {
            repo_id: "org/unknown-dtype-single".to_string(),
            revision: Some("rev1".to_string()),
            files: vec![HfRepoFile {
                path: "model-Q4_K_M.gguf".to_string(),
                bytes: file_size,
            }],
            config_json: None,
            config_from_base_model: false,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: Some(unknown_prefix.clone()),
            gguf_prefix_path: Some("model-Q4_K_M.gguf".to_string()),
            safetensors_index_groups: Vec::new(),
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 512,
            warnings: Vec::new(),
        };

        let (single_geom, single_warnings) =
            normalize_hf_bundle(single_bundle).expect("single unknown-dtype bundle normalizes");
        assert_eq!(single_geom.observed_artifacts.len(), 1);
        let single_obs = &single_geom.observed_artifacts[0];
        assert_eq!(single_obs.largest_tensor_bytes, None);
        assert!(single_obs.largest_tensor_is_lower_bound);
        assert_eq!(single_obs.uninspected_max_shard_bytes, Some(file_size));
        assert!(
            single_warnings.iter().any(|w| {
                w.contains("unrecognized tensor encoding") && w.contains("shard file size")
            }),
            "expected factual remote unknown-dtype warning, got: {single_warnings:?}"
        );

        // (b) Split remote GGUF where prefix shard 1 (1,152 MiB) > shard 2 (200 MiB) and shard 1
        // has `has_unknown_dtype_extent = true`: shard 1 MUST NOT be excluded from the file-size bound.
        let mut split_prefix = unknown_prefix;
        split_prefix.facts.split_no = Some(0);
        split_prefix.facts.split_count = Some(2);
        let split_bundle = HfMetadataBundle {
            repo_id: "org/unknown-dtype-split".to_string(),
            revision: Some("rev2".to_string()),
            files: vec![
                HfRepoFile {
                    path: "model-Q4_K_M-00001-of-00002.gguf".to_string(),
                    bytes: file_size,
                },
                HfRepoFile {
                    path: "model-Q4_K_M-00002-of-00002.gguf".to_string(),
                    bytes: 200 * 1024 * 1024,
                },
            ],
            config_json: None,
            config_from_base_model: false,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: Some(split_prefix),
            gguf_prefix_path: Some("model-Q4_K_M-00001-of-00002.gguf".to_string()),
            safetensors_index_groups: Vec::new(),
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 512,
            warnings: Vec::new(),
        };

        let (split_geom, split_warnings) =
            normalize_hf_bundle(split_bundle).expect("split unknown-dtype bundle normalizes");
        assert_eq!(split_geom.observed_artifacts.len(), 1);
        let split_obs = &split_geom.observed_artifacts[0];
        assert_eq!(split_obs.largest_tensor_bytes, None);
        assert!(split_obs.largest_tensor_is_lower_bound);
        assert_eq!(
            split_obs.uninspected_max_shard_bytes,
            Some(file_size),
            "prefix shard with unknown tensor encoding must remain in uninspected_max_shard_bytes"
        );
        assert!(
            split_warnings
                .iter()
                .any(|w| w.contains("unrecognized tensor encoding"))
        );
    }

    #[test]
    /// Verifies a withheld filename-split GGUF lacking header `split.*` keys never supplies shard-1 totals as whole-model `total_params` (`cb5df5be6283`).
    ///
    /// Accepts no arguments. Constructs a 4-shard filename-split repo whose shard 2 has `bytes == 0`
    /// (withholding the observed group) and whose representative shard 1 header omits `split.no` and
    /// `split.count` while reporting shard-local `total_elements = 2_000_000_000`. Asserts
    /// `geometry.observed_artifacts.is_empty()` and `geometry.total_params` equals the analytical
    /// whole-model estimate rather than shard 1's 2B count. Panics on assertion mismatch.
    fn withheld_filename_split_gguf_never_supplies_shard_local_totals_as_whole_model() {
        use glassbox_inspect::models::{GgufGeometryFacts, GgufGeometryRead, GgufTensorInventory};
        use hf::HfRepoFile;

        let base_facts = GgufGeometryFacts {
            architecture: Some("llama".to_string()),
            name: Some("Filename-Split-8B".to_string()),
            file_type: Some(15),
            vocab_size: Some(128_256),
            block_count: Some(32),
            embedding_length: Some(4096),
            feed_forward_length: Some(14_336),
            context_length: Some(131_072),
            attention_head_count: Some(32),
            attention_head_count_kv: Some(8),
            split_no: None,
            split_count: None,
            ..GgufGeometryFacts::default()
        };

        let shard_local_elements: u64 = 2_000_000_000;
        let shard_one_prefix = GgufGeometryRead {
            facts: base_facts.clone(),
            coverage: GgufScanCoverage::Complete,
            tensors: Some(GgufTensorInventory {
                total_tensors: 72,
                total_elements: shard_local_elements,
                total_unpadded_bytes: Some(1_150_000_000),
                block_unpadded_bytes: Some(1_000_000_000),
                non_block_unpadded_bytes: Some(150_000_000),
                largest_tensor_bytes: Some(200_000_000),
                by_dtype: BTreeMap::new(),
                has_unknown_dtype_extent: false,
            }),
            dir_end_offset: Some(4096),
        };

        let bundle = HfMetadataBundle {
            repo_id: "org/withheld-filename-split".to_string(),
            revision: Some("revsplit0".to_string()),
            files: vec![
                HfRepoFile {
                    path: "model-Q4_K_M-00001-of-00004.gguf".to_string(),
                    bytes: 1_200_000_000,
                },
                HfRepoFile {
                    path: "model-Q4_K_M-00002-of-00004.gguf".to_string(),
                    bytes: 0, // Missing size metadata withholds the observed shard group!
                },
                HfRepoFile {
                    path: "model-Q4_K_M-00003-of-00004.gguf".to_string(),
                    bytes: 1_200_000_000,
                },
                HfRepoFile {
                    path: "model-Q4_K_M-00004-of-00004.gguf".to_string(),
                    bytes: 1_200_000_000,
                },
            ],
            config_json: None,
            config_from_base_model: false,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: Some(shard_one_prefix),
            gguf_prefix_path: Some("model-Q4_K_M-00001-of-00004.gguf".to_string()),
            safetensors_index_groups: Vec::new(),
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 4096,
            warnings: Vec::new(),
        };

        let (geometry, _warnings) = normalize_hf_bundle(bundle)
            .expect("withheld filename-split GGUF still normalizes analytically");
        assert!(
            geometry.observed_artifacts.is_empty(),
            "unsized shard 2 must withhold the observed group"
        );
        assert_ne!(
            geometry.total_params, shard_local_elements,
            "withheld filename-split shard 1 must NEVER supply shard-local total_elements as whole-model total_params"
        );

        // Compare against pure architectural estimation (no tensor inventory).
        let analytical_read = GgufGeometryRead {
            facts: base_facts,
            coverage: GgufScanCoverage::TruncatedTensorDirectory,
            tensors: None,
            dir_end_offset: None,
        };
        let analytical_raw = local::gguf_read_to_raw_input(&analytical_read, false);
        let analytical_geom = normalize_from_gguf(
            "org/withheld-filename-split",
            "Filename-Split-8B",
            &analytical_raw,
            Vec::new(),
            Vec::new(),
        )
        .expect("analytical normalization succeeds");
        assert_eq!(geometry.total_params, analytical_geom.total_params);
        assert!(
            geometry.total_params >= 7_000_000_000,
            "expected whole-model Llama-8B analytical parameter count (~8B), got {}",
            geometry.total_params
        );
    }

    #[test]
    /// Loopback test: non-canonically named remote GGUF declaring missing split shards is withheld (`4557a1a95b89`).
    ///
    /// Accepts no arguments. Reproduces Wave 6's `hf-gguf-missing-shard` fixture (a single 2 GiB
    /// `custom-2g.gguf` whose GGUF header declares `split.count = 2` and `split.no = 0`), plus a
    /// `split.count = None, split.no = Some(1)` bundle check. Asserts zero `Observed` rows appear
    /// in `report.rows`, `recommended_row_id` never recommends the withheld file, analytical
    /// projected tiers remain available, and a factual jargon-free warning reports the missing
    /// shard count. Panics on assertion mismatch.
    fn loopback_remote_gguf_declaring_missing_split_shards_is_withheld() {
        use glassbox_inspect::models::{GgufGeometryFacts, GgufGeometryRead};
        use hf::HfRepoFile;

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        hdr.extend_from_slice(&10u64.to_le_bytes()); // 10 KVs

        let push_str = |out: &mut Vec<u8>, k: &str, v: &str| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v.as_bytes());
        };
        let push_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        };

        push_str(&mut hdr, "general.architecture", "llama");
        push_str(&mut hdr, "general.name", "Remote-Split-8B");
        push_u32(&mut hdr, "general.file_type", 15); // Q4_K_M
        push_u32(&mut hdr, "split.no", 0);
        push_u32(&mut hdr, "split.count", 2);
        push_u32(&mut hdr, "llama.block_count", 32);
        push_u32(&mut hdr, "llama.embedding_length", 4096);
        push_u32(&mut hdr, "llama.context_length", 131_072);
        push_u32(&mut hdr, "llama.attention.head_count", 32);
        push_u32(&mut hdr, "llama.attention.head_count_kv", 8);

        let tname = b"blk.0.attn_q.weight";
        hdr.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        hdr.extend_from_slice(tname);
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&16u64.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&0u64.to_le_bytes());
        let pad = (32 - (hdr.len() % 32)) % 32;
        hdr.resize(hdr.len() + pad, 0);

        let file_len: u64 = 2 * GIB;
        let prefix_bytes = Arc::new(hdr);
        let prefix_bg = Arc::clone(&prefix_bytes);

        let (origin, _, shutdown) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/community/Split-GGUF" {
                MockResponse::ok(
                    format!(
                        r#"{{
                            "sha": "revsplitmiss",
                            "siblings": [
                                {{"rfilename": "custom-2g.gguf", "lfs": {{"size": {file_len}}}}}
                            ]
                        }}"#
                    )
                    .into_bytes(),
                )
            } else if req.path == "/community/Split-GGUF/resolve/revsplitmiss/custom-2g.gguf" {
                let end = prefix_bg.len() as u64 - 1;
                MockResponse {
                    status_line: "HTTP/1.1 206 Partial Content".to_string(),
                    headers: vec![(
                        "Content-Range".to_string(),
                        format!("bytes 0-{end}/{file_len}"),
                    )],
                    body: prefix_bg.as_ref().clone(),
                    send_content_length: true,
                }
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let args = base_args("community/Split-GGUF");
        let report = execute_modelfit(&args, &cfg, None)
            .expect("missing-shard remote GGUF still normalizes analytically");
        let _ = shutdown.send(());

        assert!(
            report.model.observed_artifacts.is_empty(),
            "incomplete split GGUF must be withheld from observed_artifacts: {:?}",
            report.model.observed_artifacts
        );
        assert!(
            report.rows.iter().all(|r| r.origin != RowOrigin::Observed),
            "incomplete split GGUF must produce zero Observed rows: {:?}",
            report.rows
        );
        assert!(
            report
                .recommended_row_id
                .as_deref()
                .is_none_or(|id| !id.contains("custom-2g.gguf")),
            "withheld custom-2g.gguf must never be recommended: {:?}",
            report.recommended_row_id
        );
        assert!(
            report
                .rows
                .iter()
                .any(|r| r.origin == RowOrigin::Projected && r.quant_id == "Q4_K_M"),
            "analytical projected tiers must still render cleanly"
        );
        assert!(
            report.warnings.iter().any(|w| {
                w.contains("declares 2 shards")
                    && w.contains("1 shard(s)")
                    && w.contains("withheld incomplete package")
            }),
            "expected factual missing-shard warning, got: {:?}",
            report.warnings
        );

        let text = format_text::render_projection_text(&report, false);
        assert!(
            format_text::find_jargon_firewall_violations(&text, &[]).is_empty(),
            "default text must remain jargon-free:\n{text}"
        );
        for line in text.lines() {
            assert!(
                line.chars().count() <= 99,
                "default text line exceeded 99 cols: {line}"
            );
        }

        // Also verify `split.count = None` with `split.no = Some(1)` withholds a lone shard.
        let orphan_split_bundle = HfMetadataBundle {
            repo_id: "community/Orphan-Split-No".to_string(),
            revision: Some("revorphan".to_string()),
            files: vec![HfRepoFile {
                path: "orphan-part.gguf".to_string(),
                bytes: 2 * GIB,
            }],
            config_json: None,
            config_from_base_model: false,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: Some(GgufGeometryRead {
                facts: GgufGeometryFacts {
                    architecture: Some("llama".to_string()),
                    name: Some("Orphan-Split".to_string()),
                    file_type: Some(15),
                    split_no: Some(1),
                    split_count: None,
                    block_count: Some(32),
                    embedding_length: Some(4096),
                    context_length: Some(131_072),
                    attention_head_count: Some(32),
                    attention_head_count_kv: Some(8),
                    ..GgufGeometryFacts::default()
                },
                coverage: GgufScanCoverage::Complete,
                tensors: None,
                dir_end_offset: Some(512),
            }),
            gguf_prefix_path: Some("orphan-part.gguf".to_string()),
            safetensors_index_groups: Vec::new(),
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 512,
            warnings: Vec::new(),
        };
        let (orphan_geom, orphan_warnings) =
            normalize_hf_bundle(orphan_split_bundle).expect("orphan split normalizes analytically");
        assert!(orphan_geom.observed_artifacts.is_empty());
        assert!(
            orphan_warnings
                .iter()
                .any(|w| w.contains("split shard index 1") && w.contains("withheld")),
            "expected split.no warning, got: {orphan_warnings:?}"
        );
    }

    #[test]
    /// Verifies a local GGUF's `file_type` never smears onto sibling Safetensors or other GGUF artifacts (`d89029120493`).
    ///
    /// Accepts no arguments. Creates two temporary local directories pairing a `Q4_K_M` GGUF
    /// (`file_type = 15`) with an unnamed `model.safetensors` and an unannotated `mystery.gguf`
    /// (once with generic `config.json` and once with `quant_method: "fp8"`). Asserts neither
    /// `model.safetensors` nor `mystery.gguf` inherits `Q4_K_M`, while `alpha-Q4_K_M.gguf` retains
    /// `Q4_K_M` and the FP8 Safetensors artifact resolves `FP8`. Panics on assertion mismatch.
    fn local_gguf_file_type_never_leaks_onto_sibling_safetensors_or_other_gguf() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        let build_gguf_bytes =
            |name: &str, file_type: Option<u32>, include_tensor: bool| -> Vec<u8> {
                let mut buf = Vec::new();
                buf.extend_from_slice(b"GGUF");
                buf.extend_from_slice(&3u32.to_le_bytes());
                let tensor_count: u64 = if include_tensor { 1 } else { 0 };
                buf.extend_from_slice(&tensor_count.to_le_bytes());
                let kv_count: u64 = if file_type.is_some() { 8 } else { 7 };
                buf.extend_from_slice(&kv_count.to_le_bytes());

                let push_str = |out: &mut Vec<u8>, k: &str, v: &str| {
                    out.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    out.extend_from_slice(k.as_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    out.extend_from_slice(v.as_bytes());
                };
                let push_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
                    out.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    out.extend_from_slice(k.as_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                };

                push_str(&mut buf, "general.architecture", "llama");
                push_str(&mut buf, "general.name", name);
                if let Some(ft) = file_type {
                    push_u32(&mut buf, "general.file_type", ft);
                }
                push_u32(&mut buf, "llama.block_count", 32);
                push_u32(&mut buf, "llama.embedding_length", 4096);
                push_u32(&mut buf, "llama.context_length", 131_072);
                push_u32(&mut buf, "llama.attention.head_count", 32);
                push_u32(&mut buf, "llama.attention.head_count_kv", 8);

                if include_tensor {
                    let tname = b"w";
                    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
                    buf.extend_from_slice(tname);
                    buf.extend_from_slice(&1u32.to_le_bytes());
                    buf.extend_from_slice(&16u64.to_le_bytes());
                    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
                    buf.extend_from_slice(&0u64.to_le_bytes());
                    let pad = (32 - (buf.len() % 32)) % 32;
                    buf.resize(buf.len() + pad + 64, 0);
                } else {
                    let pad = (32 - (buf.len() % 32)) % 32;
                    buf.resize(buf.len() + pad, 0);
                }
                buf
            };

        // Empty-header valid Safetensors file so local_facts_to_observed_artifacts leaves quant_id None
        // unless config.json specifies quantization_config.
        let mut empty_st = Vec::new();
        let st_hdr = b"{}";
        empty_st.extend_from_slice(&(st_hdr.len() as u64).to_le_bytes());
        empty_st.extend_from_slice(st_hdr);

        let base_tmp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "calc-local-quant-prov-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));

        // Case 1: Generic config.json (no torch_dtype/quantization_config) + Q4_K_M GGUF + unannotated mystery.gguf + unnamed model.safetensors.
        let dir_generic = base_tmp.join("generic");
        std::fs::create_dir_all(&dir_generic).expect("create generic test dir");
        std::fs::write(
            dir_generic.join("config.json"),
            br#"{
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "max_position_embeddings": 131072
            }"#,
        )
        .expect("write config.json");
        std::fs::write(
            dir_generic.join("alpha-Q4_K_M.gguf"),
            build_gguf_bytes("Alpha-Q4", Some(15), true),
        )
        .expect("write alpha GGUF");
        std::fs::write(
            dir_generic.join("mystery.gguf"),
            build_gguf_bytes("Mystery-GGUF", None, false),
        )
        .expect("write mystery GGUF");
        std::fs::write(dir_generic.join("model.safetensors"), &empty_st)
            .expect("write model.safetensors");

        let (geom_generic, _) =
            resolve_local_geometry(&dir_generic).expect("generic mixed dir resolves");
        let st_generic = geom_generic
            .observed_artifacts
            .iter()
            .find(|a| a.format == ArtifactFormat::Safetensors)
            .expect("Safetensors artifact present");
        assert_ne!(
            st_generic.quant_id.as_deref(),
            Some("Q4_K_M"),
            "GGUF file_type must NEVER leak onto sibling Safetensors artifact: {st_generic:?}"
        );
        assert_eq!(st_generic.quant_id, None);

        let mystery_obs = geom_generic
            .observed_artifacts
            .iter()
            .find(|a| a.filenames.iter().any(|f| f == "mystery.gguf"))
            .expect("mystery.gguf artifact present");
        assert_eq!(
            mystery_obs.quant_id, None,
            "first GGUF file_type must NEVER leak onto sibling GGUF without file_type: {mystery_obs:?}"
        );

        let alpha_obs = geom_generic
            .observed_artifacts
            .iter()
            .find(|a| a.filenames.iter().any(|f| f == "alpha-Q4_K_M.gguf"))
            .expect("alpha-Q4_K_M.gguf artifact present");
        assert_eq!(alpha_obs.quant_id.as_deref(), Some("Q4_K_M"));

        // Case 2: FP8 config.json + Q4_K_M GGUF + unnamed model.safetensors.
        let dir_fp8 = base_tmp.join("fp8");
        std::fs::create_dir_all(&dir_fp8).expect("create fp8 test dir");
        std::fs::write(
            dir_fp8.join("config.json"),
            br#"{
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 32,
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "max_position_embeddings": 131072,
                "quantization_config": {"quant_method": "fp8"}
            }"#,
        )
        .expect("write fp8 config.json");
        std::fs::write(
            dir_fp8.join("alpha-Q4_K_M.gguf"),
            build_gguf_bytes("Alpha-Q4", Some(15), true),
        )
        .expect("write alpha GGUF");
        std::fs::write(dir_fp8.join("model.safetensors"), &empty_st)
            .expect("write model.safetensors");

        let (geom_fp8, _) = resolve_local_geometry(&dir_fp8).expect("fp8 mixed dir resolves");
        let st_fp8 = geom_fp8
            .observed_artifacts
            .iter()
            .find(|a| a.format == ArtifactFormat::Safetensors)
            .expect("Safetensors artifact present in fp8 dir");
        assert_eq!(
            st_fp8.quant_id.as_deref(),
            Some("FP8"),
            "FP8 Safetensors artifact must preserve FP8 and never inherit GGUF Q4_K_M: {st_fp8:?}"
        );

        let _ = std::fs::remove_dir_all(&base_tmp);
    }

    #[test]
    /// Verifies contradictory remote GGUF header `split.no` and `split.count` withhold the observed 2-file group (`35c2c42c112b`).
    ///
    /// Accepts no arguments. Exercises a remote 2-file canonical split GGUF group
    /// (`model-Q4_K_M-00001-of-00002.gguf`, `model-Q4_K_M-00002-of-00002.gguf`) under four header
    /// variants:
    /// 1. `split.no = Some(1), split.count = Some(2)` (wrong shard index for shard 1) -> withheld.
    /// 2. `split.no = Some(0), split.count = Some(1)` (contradicts 2-file group) -> withheld.
    /// 3. `split.no = Some(0), split.count = Some(0)` (invalid zero count) -> withheld.
    /// 4. `split.no = Some(0), split.count = Some(2)` (consistent) -> retained.
    ///
    /// Asserts withholding, factual warnings, and analytical geometry preservation. Panics on mismatch.
    fn remote_gguf_contradictory_header_split_membership_is_withheld() {
        use glassbox_inspect::models::{GgufGeometryFacts, GgufGeometryRead};
        use hf::HfRepoFile;

        let make_bundle = |split_no: Option<u32>, split_count: Option<u32>| HfMetadataBundle {
            repo_id: "community/Contradictory-Split".to_string(),
            revision: Some("revcontradict".to_string()),
            files: vec![
                HfRepoFile {
                    path: "model-Q4_K_M-00001-of-00002.gguf".to_string(),
                    bytes: 2 * GIB,
                },
                HfRepoFile {
                    path: "model-Q4_K_M-00002-of-00002.gguf".to_string(),
                    bytes: 2 * GIB,
                },
            ],
            config_json: None,
            config_from_base_model: false,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: Some(GgufGeometryRead {
                facts: GgufGeometryFacts {
                    architecture: Some("llama".to_string()),
                    name: Some("Contradictory-8B".to_string()),
                    file_type: Some(15),
                    split_no,
                    split_count,
                    block_count: Some(32),
                    embedding_length: Some(4096),
                    context_length: Some(131_072),
                    attention_head_count: Some(32),
                    attention_head_count_kv: Some(8),
                    ..GgufGeometryFacts::default()
                },
                coverage: GgufScanCoverage::Complete,
                tensors: None,
                dir_end_offset: Some(512),
            }),
            gguf_prefix_path: Some("model-Q4_K_M-00001-of-00002.gguf".to_string()),
            safetensors_index_groups: Vec::new(),
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 512,
            warnings: Vec::new(),
        };

        // 1. Shard 1 declares `split.no = 1` instead of `0` -> withheld.
        let (bad_no_geom, bad_no_warnings) = normalize_hf_bundle(make_bundle(Some(1), Some(2)))
            .expect("bad split.no bundle still normalizes analytically");
        assert!(
            bad_no_geom.observed_artifacts.is_empty(),
            "2-file group whose shard 1 declares split.no = 1 must be withheld: {:?}",
            bad_no_geom.observed_artifacts
        );
        assert!(
            bad_no_warnings
                .iter()
                .any(|w| w.contains("split shard index 1") && w.contains("withheld")),
            "expected factual split.no warning, got: {bad_no_warnings:?}"
        );

        // 2. Shard 1 declares `split.count = 1` on a 2-file group -> withheld.
        let (bad_count_geom, bad_count_warnings) =
            normalize_hf_bundle(make_bundle(Some(0), Some(1)))
                .expect("bad split.count = 1 bundle still normalizes analytically");
        assert!(
            bad_count_geom.observed_artifacts.is_empty(),
            "2-file group whose shard 1 declares split.count = 1 must be withheld: {:?}",
            bad_count_geom.observed_artifacts
        );
        assert!(
            bad_count_warnings
                .iter()
                .any(|w| w.contains("declares 1 shard") && w.contains("withheld")),
            "expected factual split.count = 1 warning, got: {bad_count_warnings:?}"
        );

        // 3. Shard 1 declares `split.count = 0` -> withheld.
        let (zero_count_geom, zero_count_warnings) =
            normalize_hf_bundle(make_bundle(Some(0), Some(0)))
                .expect("bad split.count = 0 bundle still normalizes analytically");
        assert!(
            zero_count_geom.observed_artifacts.is_empty(),
            "2-file group whose shard 1 declares split.count = 0 must be withheld: {:?}",
            zero_count_geom.observed_artifacts
        );
        assert!(
            zero_count_warnings
                .iter()
                .any(|w| w.contains("declares 0 shard") && w.contains("withheld")),
            "expected factual split.count = 0 warning, got: {zero_count_warnings:?}"
        );

        // 4. Consistent `split.no = 0, split.count = 2` -> retained.
        let (ok_geom, ok_warnings) = normalize_hf_bundle(make_bundle(Some(0), Some(2)))
            .expect("consistent split group normalizes");
        assert_eq!(ok_geom.observed_artifacts.len(), 1);
        assert_eq!(ok_geom.observed_artifacts[0].shard_count, 2);
        assert!(
            ok_warnings.iter().all(|w| !w.contains("withheld")),
            "consistent split group must not emit withholding warnings: {ok_warnings:?}"
        );
    }

    #[test]
    /// Verifies remote Safetensors artifacts never inherit FP8 quantization from a borrowed 1-hop `base_model` `config.json` (`641d8a31608f`).
    ///
    /// Accepts no arguments. Exercises both `normalize_hf_bundle` directly (`config_from_base_model`
    /// `true` vs `false`) and an end-to-end loopback `execute_modelfit` fetch where the target repo
    /// omits `config.json` and borrows an FP8 `base_model` `config.json`. Asserts observed
    /// `model.safetensors` keeps `quant_id == None` when config is borrowed and resolves
    /// `Some("FP8")` only when target-owned. Panics on assertion mismatch.
    fn remote_safetensors_with_borrowed_base_model_fp8_config_does_not_inherit_fp8() {
        use hf::HfRepoFile;

        let fp8_config = br#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 131072,
            "quantization_config": {"quant_method": "fp8"}
        }"#;

        let make_st_bundle = |config_from_base_model: bool| HfMetadataBundle {
            repo_id: "community/Target-ST".to_string(),
            revision: Some("revst1".to_string()),
            files: vec![HfRepoFile {
                path: "model.safetensors".to_string(),
                bytes: 16 * GIB,
            }],
            config_json: Some(fp8_config.to_vec()),
            config_from_base_model,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: None,
            gguf_prefix_path: None,
            safetensors_index_groups: Vec::new(),
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 256,
            warnings: Vec::new(),
        };

        let (borrowed_geom, _) =
            normalize_hf_bundle(make_st_bundle(true)).expect("borrowed config normalizes");
        assert_eq!(borrowed_geom.observed_artifacts.len(), 1);
        assert_eq!(
            borrowed_geom.observed_artifacts[0].quant_id, None,
            "borrowed base_model FP8 config.json must NEVER label target Safetensors as FP8: {:?}",
            borrowed_geom.observed_artifacts[0]
        );

        let (owned_geom, _) =
            normalize_hf_bundle(make_st_bundle(false)).expect("target-owned config normalizes");
        assert_eq!(owned_geom.observed_artifacts.len(), 1);
        assert_eq!(
            owned_geom.observed_artifacts[0].quant_id.as_deref(),
            Some("FP8"),
            "target-owned FP8 config.json must label target Safetensors as FP8: {:?}",
            owned_geom.observed_artifacts[0]
        );

        // End-to-end loopback test verifying fetch_hf_metadata -> normalize_hf_bundle provenance wiring.
        let fp8_body = Arc::new(fp8_config.to_vec());
        let fp8_bg = Arc::clone(&fp8_body);
        let (origin, _, shutdown) = spawn_loopback_server(move |req| {
            if req.path == "/api/models/community/Borrowed-ST" {
                MockResponse::ok(
                    br#"{
                        "sha": "revborrowed",
                        "cardData": {"base_model": "org/Base-FP8"},
                        "siblings": [
                            {"rfilename": "model.safetensors", "lfs": {"size": 17179869184}}
                        ]
                    }"#
                    .to_vec(),
                )
            } else if req.path == "/org/Base-FP8/resolve/main/config.json" {
                MockResponse::ok(fp8_bg.as_ref().clone())
            } else {
                MockResponse::not_found()
            }
        });

        let cfg = HfClientConfig {
            origin_override: Some(origin),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        let args = base_args("community/Borrowed-ST");
        let report = execute_modelfit(&args, &cfg, None).expect("loopback borrowed ST succeeds");
        let _ = shutdown.send(());

        assert_eq!(report.model.observed_artifacts.len(), 1);
        assert_eq!(
            report.model.observed_artifacts[0].quant_id, None,
            "end-to-end borrowed base_model FP8 config must keep target Safetensors quant_id = None: {:?}",
            report.model.observed_artifacts[0]
        );
    }

    #[test]
    /// Verifies a local GGUF directory normalizes from its GGUF header despite conflicting or malformed sibling `config.json`, and mixed dirs fall back cleanly (`V-IC-05`).
    ///
    /// Accepts no arguments. Creates temporary directories containing `model.gguf` (32 layers,
    /// hidden 4096, ctx 131072) alongside (1) a conflicting 80-layer `config.json`, (2) a
    /// malformed `{bad json` `config.json`, and (3) a mixed GGUF+Safetensors directory with a
    /// malformed `config.json`. Asserts directory geometry matches direct `model.gguf` 100% in
    /// cases 1 and 2, and case 3 falls back to GGUF geometry with a factual warning instead of
    /// exiting with error. Panics on assertion mismatch.
    fn local_gguf_directory_geometry_stays_attached_to_gguf_despite_conflicting_or_malformed_config()
     {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        let base_tmp = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "calc-local-gguf-geom-own-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));

        let gguf_bytes = build_synthetic_gguf_bytes(0);

        // 1. Conflicting config.json (80 layers, 8192 hidden, 8192 ctx) beside model.gguf (32 layers, 4096 hidden, 131072 ctx).
        let dir_conflict = base_tmp.join("conflict");
        std::fs::create_dir_all(&dir_conflict).expect("create conflict dir");
        std::fs::write(
            dir_conflict.join("config.json"),
            br#"{
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 80,
                "hidden_size": 8192,
                "intermediate_size": 28672,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "max_position_embeddings": 8192
            }"#,
        )
        .expect("write conflicting config.json");
        let gguf_conflict = dir_conflict.join("model.gguf");
        std::fs::write(&gguf_conflict, &gguf_bytes).expect("write conflict model.gguf");

        let (dir_geom, _) =
            resolve_local_geometry(&dir_conflict).expect("conflict GGUF dir resolves");
        let (file_geom, _) =
            resolve_local_geometry(&gguf_conflict).expect("conflict GGUF file resolves");
        assert_eq!(dir_geom.num_layers(), 32);
        assert_eq!(dir_geom.num_layers(), file_geom.num_layers());
        assert_eq!(dir_geom.hidden_size, file_geom.hidden_size);
        assert_eq!(
            dir_geom.max_position_embeddings,
            file_geom.max_position_embeddings
        );
        assert_eq!(dir_geom.total_params, file_geom.total_params);

        // 2. Malformed config.json beside model.gguf in GGUF-only dir.
        let dir_malformed = base_tmp.join("malformed");
        std::fs::create_dir_all(&dir_malformed).expect("create malformed dir");
        std::fs::write(dir_malformed.join("config.json"), b"{not valid json")
            .expect("write malformed config.json");
        let gguf_malformed = dir_malformed.join("model.gguf");
        std::fs::write(&gguf_malformed, &gguf_bytes).expect("write malformed model.gguf");

        let (mal_dir_geom, _) =
            resolve_local_geometry(&dir_malformed).expect("malformed config GGUF dir resolves");
        let (mal_file_geom, _) =
            resolve_local_geometry(&gguf_malformed).expect("malformed config GGUF file resolves");
        assert_eq!(mal_dir_geom.num_layers(), 32);
        assert_eq!(mal_dir_geom.num_layers(), mal_file_geom.num_layers());
        assert_eq!(mal_dir_geom.hidden_size, mal_file_geom.hidden_size);

        // 3. Mixed GGUF + Safetensors dir with malformed config.json falls back cleanly to GGUF with warning.
        let dir_mixed = base_tmp.join("mixed-malformed");
        std::fs::create_dir_all(&dir_mixed).expect("create mixed dir");
        std::fs::write(dir_mixed.join("config.json"), b"{broken json")
            .expect("write broken config.json");
        std::fs::write(dir_mixed.join("model.gguf"), &gguf_bytes).expect("write mixed model.gguf");
        let mut st_bytes = Vec::new();
        let hdr = br#"{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}"#;
        st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr);
        st_bytes.resize(st_bytes.len() + 8, 0);
        std::fs::write(dir_mixed.join("model.safetensors"), &st_bytes)
            .expect("write mixed model.safetensors");

        let (mixed_geom, mixed_warnings) =
            resolve_local_geometry(&dir_mixed).expect("mixed malformed dir falls back to GGUF");
        assert_eq!(mixed_geom.num_layers(), 32);
        assert!(
            mixed_warnings
                .iter()
                .any(|w| w.contains("config.json") && w.contains("GGUF")),
            "expected factual GGUF fallback warning, got: {mixed_warnings:?}"
        );

        let _ = std::fs::remove_dir_all(&base_tmp);
    }

    #[test]
    /// Verifies remote indexed Safetensors bundles partition `vision.safetensors` into `auxiliary_artifacts` (`V-IC-03`).
    ///
    /// Accepts no arguments. Constructs an `HfMetadataBundle` with an explicit
    /// `model.safetensors.index.json` group containing `model.safetensors` and
    /// `vision.safetensors`. Asserts `vision.safetensors` appears in `model.auxiliary_artifacts`
    /// and is excluded from `model.observed_artifacts` (whose `exact_bytes` reflects only
    /// `model.safetensors`). Panics on assertion mismatch.
    fn remote_indexed_safetensors_partitions_vision_auxiliary_out_of_observed() {
        use hf::{HfRepoFile, HfSafetensorsIndexGroup};

        let bundle = HfMetadataBundle {
            repo_id: "community/audit-indexed-aux".to_string(),
            revision: Some("revaux1".to_string()),
            files: vec![
                HfRepoFile {
                    path: "config.json".to_string(),
                    bytes: 512,
                },
                HfRepoFile {
                    path: "model.safetensors.index.json".to_string(),
                    bytes: 256,
                },
                HfRepoFile {
                    path: "model.safetensors".to_string(),
                    bytes: 16 * GIB,
                },
                HfRepoFile {
                    path: "vision.safetensors".to_string(),
                    bytes: 512 * 1024 * 1024,
                },
            ],
            config_json: Some(sample_llama_config_json()),
            config_from_base_model: false,
            tokenizer_config_json: None,
            readme_frontmatter: None,
            gguf_prefix: None,
            gguf_prefix_path: None,
            safetensors_index_groups: vec![HfSafetensorsIndexGroup {
                index_path: "model.safetensors.index.json".to_string(),
                parent_dir: String::new(),
                declared_shards: vec![
                    "model.safetensors".to_string(),
                    "vision.safetensors".to_string(),
                ],
            }],
            unresolved_safetensors_indexes: Vec::new(),
            bytes_fetched: 768,
            warnings: Vec::new(),
        };

        let (geom, _warnings) =
            normalize_hf_bundle(bundle).expect("indexed aux bundle normalizes cleanly");
        assert_eq!(geom.observed_artifacts.len(), 1);
        assert_eq!(
            geom.observed_artifacts[0].filenames,
            vec!["model.safetensors".to_string()]
        );
        assert_eq!(geom.observed_artifacts[0].exact_bytes, 16 * GIB);
        assert_eq!(geom.auxiliary_artifacts.len(), 1);
        assert_eq!(geom.auxiliary_artifacts[0].filename, "vision.safetensors");
        assert_eq!(geom.auxiliary_artifacts[0].bytes, 512 * 1024 * 1024);
    }

    #[test]
    /// Verifies `--profile-file` bounded-file validation accepts valid custom profiles and rejects missing, oversized, non-UTF8, or malformed files.
    ///
    /// Accepts no arguments. Creates temporary `--profile-file` fixtures under `target/tests` and
    /// asserts `load_registries` accepts valid declarative presets while failing closed with exit
    /// code `1` on missing files, `> 4 MiB` payloads, invalid UTF-8 bytes, and malformed JSON.
    /// Panics on assertion mismatch.
    fn profile_file_bounded_validation_enforces_size_utf8_and_schema() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);

        let tmp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "calc-profile-file-bounds-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
        std::fs::create_dir_all(&tmp_dir).expect("create profile bounds dir");

        let valid_profile = tmp_dir.join("valid_profiles.json");
        std::fs::write(
            &valid_profile,
            br#"{
                "schema_version": 1,
                "profiles": [{
                    "profile_id": "custom-box",
                    "display_name": "Custom Box 64 GiB",
                    "memory_topology": {
                        "kind": "unified",
                        "total_bytes": 68719476736,
                        "gpu_working_set_bytes": 53687091200,
                        "sustained_bw_gb_s": 240.0,
                        "peak_bw_gb_s": 280.0
                    },
                    "interconnect_bw_gb_s": null,
                    "interconnect_latency_us": null,
                    "nvme_read_gb_s": 5.0,
                    "compute_ceilings": {},
                    "supported_hw_quants": [],
                    "free_disk_bytes": 536870912000,
                    "probe_confidence": "declarative_preset",
                    "notes": []
                }]
            }"#,
        )
        .expect("write valid profile");

        let mut args = base_args("org/model");
        args.profile_file = Some(valid_profile);
        let loaded = load_registries(&args).expect("valid --profile-file loads cleanly");
        assert!(loaded.hardware_profiles.find("custom-box").is_some());

        // Missing file -> exit 1
        args.profile_file = Some(tmp_dir.join("missing.json"));
        let missing_err = load_registries(&args).err().expect("missing file rejected");
        assert_eq!(missing_err.code, "registry_file_unreadable");
        assert_eq!(missing_err.exit_code, 1);

        // Oversized (> 4 MiB) -> exit 1
        let huge_profile = tmp_dir.join("huge_profiles.json");
        std::fs::write(
            &huge_profile,
            vec![b' '; (MAX_REGISTRY_FILE_BYTES as usize) + 1],
        )
        .expect("write oversized profile");
        args.profile_file = Some(huge_profile);
        let huge_err = load_registries(&args)
            .err()
            .expect("oversized file rejected");
        assert_eq!(huge_err.code, "registry_file_too_large");
        assert_eq!(huge_err.exit_code, 1);

        // Invalid UTF-8 -> exit 1
        let bad_utf8 = tmp_dir.join("bad_utf8.json");
        std::fs::write(&bad_utf8, [0xff, 0xfe, 0xfd]).expect("write invalid utf8");
        args.profile_file = Some(bad_utf8);
        let utf8_err = load_registries(&args).err().expect("invalid utf8 rejected");
        assert_eq!(utf8_err.code, "registry_file_invalid_utf8");
        assert_eq!(utf8_err.exit_code, 1);

        // Invalid schema JSON -> exit 1
        let bad_schema = tmp_dir.join("bad_schema.json");
        std::fs::write(&bad_schema, br#"{"schema_version": 99, "profiles": []}"#)
            .expect("write bad schema");
        args.profile_file = Some(bad_schema);
        let schema_err = load_registries(&args).err().expect("bad schema rejected");
        assert_eq!(schema_err.code, "invalid_profile_file");
        assert_eq!(schema_err.exit_code, 1);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
