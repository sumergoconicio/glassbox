//! Module: glassbox-cli `sysinfo` live fleet placement bridge (`--fleet --fit <TARGET>`).
//! File: sysinfo/fit.rs.
//! Responsibility: Evaluate each fleet host twice via `glassbox_calc::build_projection_report` (static capacity and live headroom clamped to fresh observed free bytes without altering physical totals, double-counting UMA, or adding synthetic reserves), pair rows strictly by `row_id`, preserve signed binding headroom and disk verdicts separately, handle zero-capacity exhaustion honestly, and compute independent per-row static and live rankings.

use crate::calc::PreparedTarget;
use crate::hardware::facts::{Facts, GpuClass, PoolKindFact, Reading};
use crate::sysinfo::fleet::HostResult;
use crate::sysinfo::frame::{
    ERR_COLLECTION_FAILED, FitFrameEnvelope, FitHostEntry, FitPayload, FitPoolEntry,
    FitPoolProjection, FitProjection, FitRankingEntry, FitRowEntry, Frame, FrameError, FrameKind,
    FrameWarning, HealthStatus, HostStatus, SCHEMA_NAME, SCHEMA_VERSION, format_utc_rfc3339,
    now_utc_unix_ms, sanitize_message,
};
use glassbox_calc::{
    HardwareProfile, HardwareProfileRegistry, MemoryTopology, PlacementPlan, PoolBudget,
    ProjectionRow, REGISTRY_SCHEMA_VERSION, ReportRequest, Verdict, WorkloadSpec,
    build_projection_report, validate_hardware_profiles,
};
use std::collections::{BTreeMap, BTreeSet};

/// Type alias matching the `design.md` `evaluate_host(target, facts) -> HostFit` contract.
pub type HostFit = FitHostEntry;

/// Default freshness window for live free-memory observations (`60s` in milliseconds).
pub const DEFAULT_MAX_LIVE_AGE_MS: u64 = 60_000;

/// Verdict label for zero usable live capacity unrepresentable in `HardwareProfile` v1.
pub const VERDICT_EXHAUSTED: &str = "exhausted";

/// Internal classification of a host's live memory availability relative to its static profile.
enum LiveInputState {
    /// All required pools have fresh, consistent, positive live usable capacity.
    Representable(Box<HardwareProfile>),
    /// All required pools are fresh and consistent, but at least one required pool dropped to `0`
    /// usable bytes and cannot be represented in `HardwareProfile` v1 without fabricating bytes.
    Exhausted {
        live_usables: BTreeMap<String, u64>,
        reason: String,
    },
    /// Required live memory reading was missing, stale, or inconsistent with physical totals.
    Unavailable { reason: String },
}

/// Evaluates paired static capacity and live headroom placement for one host's [`Facts`] against a
/// controller-frozen [`PreparedTarget`].
///
/// Calls `glassbox_calc::build_projection_report` on the host's static export profile and, when
/// fresh live pool readings are available and representable, a second time on a cloned profile
/// whose usable pool capacities are clamped strictly to `min(static_usable, observed_free)` without
/// modifying physical totals, double-counting unified memory, or adding extra reserve margins.
/// Accepts `target: &PreparedTarget` and `facts: &Facts`.
/// Returns [`HostFit`] (`FitHostEntry`). Performs no I/O and cannot panic.
#[allow(dead_code)]
pub fn evaluate_host(target: &PreparedTarget, facts: &Facts) -> HostFit {
    let host_id = facts
        .host
        .hostname
        .value()
        .map(|s| sanitize_message(s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local".to_string());
    let at = format_utc_rfc3339(facts.collected_at_unix_ms);
    evaluate_host_with_freshness(
        &host_id,
        &at,
        target,
        facts,
        Some(DEFAULT_MAX_LIVE_AGE_MS),
        facts.collected_at_unix_ms,
    )
}

/// Evaluates paired static + live placement for `(host_id, at, facts)` with explicit freshness check.
///
/// Accepts `host_id`, `at`, `target`, `facts`, optional `max_live_age_ms`, and `now_unix_ms`.
/// Returns [`HostFit`]. Performs no I/O and cannot panic.
pub fn evaluate_host_with_freshness(
    host_id: &str,
    at: &str,
    target: &PreparedTarget,
    facts: &Facts,
    max_live_age_ms: Option<u64>,
    now_unix_ms: u64,
) -> HostFit {
    let mut static_profile = match crate::calc::probe::profile(facts) {
        Ok(p) => p,
        Err(err) => {
            return HostFit {
                id: host_id.to_string(),
                at: at.to_string(),
                kv_quant: None,
                pools: Vec::new(),
                rows: Vec::new(),
                error: Some(FrameError {
                    code: err.code.to_string(),
                    message: sanitize_message(&err.message),
                    hint: None,
                    span: None,
                    did_you_mean: None,
                }),
            };
        }
    };
    static_profile.profile_id = host_id.to_string();

    // Freeze kv_quant, WorkloadSpec, geometry, quant catalog, and task profile across the static/live pair!
    let kv_quant = target
        .explicit_kv_quant
        .unwrap_or_else(|| target.primary_allocator.default_kv_quant(&static_profile));

    let workload = WorkloadSpec {
        target_ctx: target.target_ctx,
        concurrency: target.concurrency,
        kv_quant,
        task_profile: target.task_profile,
        ..WorkloadSpec::default()
    };

    let static_req = ReportRequest {
        geometry: &target.geometry,
        host: &static_profile,
        workload: &workload,
        primary_allocator: target.primary_allocator,
        compare_engines: false,
        catalog: &target.quant_catalog,
        is_local_source: target.is_local,
    };

    let static_report = match build_projection_report(&static_req) {
        Ok(rep) => rep,
        Err(err) => {
            return HostFit {
                id: host_id.to_string(),
                at: at.to_string(),
                kv_quant: Some(kv_quant.as_str().to_string()),
                pools: Vec::new(),
                rows: Vec::new(),
                error: Some(FrameError {
                    code: ERR_COLLECTION_FAILED.to_string(),
                    message: sanitize_message(&err.to_string()),
                    hint: None,
                    span: None,
                    did_you_mean: None,
                }),
            };
        }
    };

    let (pool_entries, live_state) =
        prepare_live_profile(&static_profile, facts, max_live_age_ms, now_unix_ms);

    let (live_rows_by_id, live_exhausted, live_reason_global) = match live_state {
        LiveInputState::Representable(live_profile) => {
            let live_req = ReportRequest {
                geometry: &target.geometry,
                host: &live_profile,
                workload: &workload,
                primary_allocator: target.primary_allocator,
                compare_engines: false,
                catalog: &target.quant_catalog,
                is_local_source: target.is_local,
            };
            match build_projection_report(&live_req) {
                Ok(live_report) => {
                    let map: BTreeMap<String, ProjectionRow> = live_report
                        .rows
                        .into_iter()
                        .map(|r| (r.row_id.clone(), r))
                        .collect();
                    (Some(map), None, None)
                }
                Err(err) => (
                    None,
                    None,
                    Some(sanitize_message(&format!("live_evaluation_failed: {err}"))),
                ),
            }
        }
        LiveInputState::Exhausted {
            live_usables,
            reason,
        } => (None, Some((live_usables, reason)), None),
        LiveInputState::Unavailable { reason } => (None, None, Some(reason)),
    };

    // Pair rows strictly by `row_id`, NEVER by array index.
    let mut rows = Vec::with_capacity(static_report.rows.len());
    for static_row in &static_report.rows {
        let static_proj = projection_from_row(static_row);
        let (live_headroom, live_reason) = if let Some(live_map) = &live_rows_by_id {
            match live_map.get(&static_row.row_id) {
                Some(live_row) => (Some(projection_from_row(live_row)), None),
                None => (None, Some("live_row_missing_for_row_id".to_string())),
            }
        } else if let Some((live_usables, reason)) = &live_exhausted {
            let exhausted_proj = build_exhausted_projection(static_row, live_usables);
            (Some(exhausted_proj), Some(reason.clone()))
        } else {
            (None, live_reason_global.clone())
        };

        rows.push(FitRowEntry {
            row_id: static_row.row_id.clone(),
            quant_id: static_row.quant_id.clone(),
            static_capacity: static_proj,
            live_headroom,
            live_reason,
        });
    }

    HostFit {
        id: host_id.to_string(),
        at: at.to_string(),
        kv_quant: Some(kv_quant.as_str().to_string()),
        pools: pool_entries,
        rows,
        error: None,
    }
}

/// Evaluates an entire ordered fleet of [`HostResult`]s against a controller-prepared
/// [`PreparedTarget`] and builds the complete `glassbox.sysinfo/v1` [`FitFrameEnvelope`] with
/// independent per-row static and live rankings.
///
/// Preserves host input order, flags partial evaluations cleanly (`degraded` / exit `2`), returns
/// operational error (`collection_failed` / exit `1`) only when zero hosts produced valid rows,
/// and returns healthy (`ok` / exit `0`) even when every host reports `does_not_fit` or `exhausted`.
pub fn build_fleet_fit_envelope(
    target: &PreparedTarget,
    host_results: &[HostResult],
    max_live_age_ms: Option<u64>,
    now_unix_ms: u64,
) -> FitFrameEnvelope {
    let mut fit_hosts = Vec::with_capacity(host_results.len());
    let mut raw_host_frames = Vec::with_capacity(host_results.len());
    let mut warnings = Vec::new();
    for w in &target.warnings {
        warnings.push(FrameWarning {
            code: "target_warning".to_string(),
            message: sanitize_message(w),
            host: None,
        });
    }

    let mut usable_hosts = 0usize;
    let mut failed_hosts = 0usize;
    let mut partial_live = false;

    for res in host_results {
        raw_host_frames.push(res.frame.clone());
        warnings.extend(res.warnings.clone());

        if !matches!(res.frame.status, HostStatus::Ok | HostStatus::Degraded) {
            failed_hosts += 1;
            fit_hosts.push(FitHostEntry {
                id: res.host_id.clone(),
                at: res.frame.at.clone(),
                kv_quant: None,
                pools: Vec::new(),
                rows: Vec::new(),
                error: res.frame.error.clone().or_else(|| {
                    Some(FrameError {
                        code: ERR_COLLECTION_FAILED.to_string(),
                        message: "Host was unavailable for model placement evaluation.".to_string(),
                        hint: None,
                        span: None,
                        did_you_mean: None,
                    })
                }),
            });
            continue;
        }

        let Some(facts) = res.facts.as_ref() else {
            failed_hosts += 1;
            fit_hosts.push(FitHostEntry {
                id: res.host_id.clone(),
                at: res.frame.at.clone(),
                kv_quant: None,
                pools: Vec::new(),
                rows: Vec::new(),
                error: Some(FrameError {
                    code: ERR_COLLECTION_FAILED.to_string(),
                    message: "Host observation lacked structured hardware facts.".to_string(),
                    hint: None,
                    span: None,
                    did_you_mean: None,
                }),
            });
            continue;
        };

        let host_fit = evaluate_host_with_freshness(
            &res.host_id,
            &res.frame.at,
            target,
            facts,
            max_live_age_ms,
            now_unix_ms,
        );
        if host_fit.error.is_some() || host_fit.rows.is_empty() {
            failed_hosts += 1;
        } else {
            usable_hosts += 1;
            if host_fit.rows.iter().any(|r| r.live_headroom.is_none()) {
                partial_live = true;
            }
        }
        fit_hosts.push(host_fit);
    }

    let rankings = compute_per_row_rankings(&fit_hosts);

    if partial_live {
        warnings.push(FrameWarning {
            code: "partial_live_headroom".to_string(),
            message: "One or more hosts lacked fresh live memory observations and were omitted from live rankings.".to_string(),
            host: None,
        });
    }

    let (ok, health, error) = if usable_hosts == 0 {
        (
            false,
            HealthStatus::Unknown,
            Some(FrameError {
                code: ERR_COLLECTION_FAILED.to_string(),
                message: "No fleet hosts yielded valid model placement projections.".to_string(),
                hint: None,
                span: None,
                did_you_mean: None,
            }),
        )
    } else if failed_hosts > 0 || partial_live {
        (true, HealthStatus::Degraded, None)
    } else {
        (true, HealthStatus::Ok, None)
    };

    let payload = FitPayload {
        target: target.target_label.clone(),
        ctx: target.target_ctx,
        chats: target.concurrency,
        engine: target.primary_allocator.engine_id().to_string(),
        kv_quant: target.explicit_kv_quant.map(|q| q.as_str().to_string()),
        hosts: fit_hosts,
        rankings,
    };

    FitFrameEnvelope {
        frame: Frame {
            schema: SCHEMA_NAME.to_string(),
            schema_version: SCHEMA_VERSION,
            kind: FrameKind::Fit,
            at: format_utc_rfc3339(now_unix_ms),
            ok,
            health,
            warnings,
            error,
            hosts: raw_host_frames,
            alerts: Vec::new(),
            run_id: None,
            sequence: None,
            interval_ms: None,
            report: None,
        },
        fit: payload,
    }
}

/// Computes independent `static_capacity` and `live_headroom` host rankings per comparable `row_id`.
///
/// Ranking order per row (`ADR-006`):
/// 1. Verdict rank: `fits` > `tight_fit` > `ram_offload_slow` > `does_not_fit` > `exhausted`.
/// 2. Descending minimum binding headroom across pools (signed bytes).
/// 3. Ascending host `id`.
///
/// Unknown (`None`) live projections are excluded from `live_headroom` rankings while preserving
/// their `live_reason` on the host entry. Disk fit does not influence memory rankings.
pub fn compute_per_row_rankings(hosts: &[FitHostEntry]) -> Vec<FitRankingEntry> {
    let mut ordered_row_ids: Vec<String> = Vec::new();
    let mut seen_row_ids: BTreeSet<String> = BTreeSet::new();

    for host in hosts {
        for row in &host.rows {
            if seen_row_ids.insert(row.row_id.clone()) {
                ordered_row_ids.push(row.row_id.clone());
            }
        }
    }

    let mut rankings = Vec::with_capacity(ordered_row_ids.len());
    for row_id in ordered_row_ids {
        let mut static_candidates: Vec<(&str, u8, i64)> = Vec::new();
        let mut live_candidates: Vec<(&str, u8, i64)> = Vec::new();

        for host in hosts {
            let Some(row) = host.rows.iter().find(|r| r.row_id == row_id) else {
                continue;
            };
            static_candidates.push((
                host.id.as_str(),
                verdict_sort_rank(&row.static_capacity.verdict),
                min_binding_headroom(&row.static_capacity),
            ));
            if let Some(live) = &row.live_headroom {
                live_candidates.push((
                    host.id.as_str(),
                    verdict_sort_rank(&live.verdict),
                    min_binding_headroom(live),
                ));
            }
        }

        let cmp_candidate = |a: &(&str, u8, i64), b: &(&str, u8, i64)| {
            a.1.cmp(&b.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(b.0))
        };

        static_candidates.sort_by(cmp_candidate);
        live_candidates.sort_by(cmp_candidate);

        rankings.push(FitRankingEntry {
            row_id,
            static_capacity: static_candidates
                .into_iter()
                .map(|(id, _, _)| id.to_string())
                .collect(),
            live_headroom: live_candidates
                .into_iter()
                .map(|(id, _, _)| id.to_string())
                .collect(),
        });
    }

    rankings
}

/// Maps placement verdict wire strings to monotonic sort priority (`fits` best, `exhausted` worst).
fn verdict_sort_rank(verdict: &str) -> u8 {
    match verdict {
        "fits" => 0,
        "tight_fit" => 1,
        "ram_offload_slow" => 2,
        "does_not_fit" => 3,
        VERDICT_EXHAUSTED => 4,
        _ => 5,
    }
}

/// Returns the minimum signed binding headroom across all pools in a [`FitProjection`].
fn min_binding_headroom(proj: &FitProjection) -> i64 {
    proj.pools
        .iter()
        .map(|p| p.headroom_bytes)
        .min()
        .unwrap_or(i64::MIN)
}

/// Clones `static_profile` and clamps usable bytes per pool to fresh observed free bytes without
/// modifying physical totals, double-counting UMA, or adding extra reserve percentages.
fn prepare_live_profile(
    static_profile: &HardwareProfile,
    facts: &Facts,
    max_live_age_ms: Option<u64>,
    now_unix_ms: u64,
) -> (Vec<FitPoolEntry>, LiveInputState) {
    let mut live_profile = static_profile.clone();
    let mut pool_entries = Vec::new();
    let mut live_usables = BTreeMap::new();
    let mut unavailable_reason: Option<String> = None;

    match &mut live_profile.memory_topology {
        MemoryTopology::Unified {
            total_bytes,
            gpu_working_set_bytes,
            ..
        } => {
            let static_usable = *gpu_working_set_bytes;
            let unified_pool = facts
                .pools
                .iter()
                .find(|p| matches!(p.kind, PoolKindFact::Unified | PoolKindFact::ApuCarveout));

            let host_avail = check_reading_u64(
                &facts.memory.available_bytes,
                *total_bytes,
                max_live_age_ms,
                now_unix_ms,
            );
            let pool_avail = unified_pool.map(|p| {
                check_reading_u64(
                    &p.available_bytes,
                    *total_bytes,
                    max_live_age_ms,
                    now_unix_ms,
                )
            });

            // Never add UMA counters or subtract shared use twice: take the tighter of
            // observed host available RAM and any independently observed remaining GPU ceiling.
            // Propagate stale or inconsistent errors from EITHER reading per ADR-006; only fall
            // back to a single surviving Ok reading when the other source is genuinely absent.
            let is_stale_or_inconsistent = |reason: &str| {
                matches!(
                    reason,
                    "stale_memory_observation" | "inconsistent_memory_reading"
                )
            };
            let combined = match (host_avail, pool_avail) {
                (Err(r), _) if is_stale_or_inconsistent(&r) => Err(r),
                (_, Some(Err(r))) if is_stale_or_inconsistent(&r) => Err(r),
                (Ok((ram_free, ram_src)), Some(Ok((gpu_free, gpu_src)))) => {
                    if gpu_free < ram_free {
                        Ok((gpu_free, gpu_src))
                    } else {
                        Ok((ram_free, ram_src))
                    }
                }
                (Ok(v), None) | (Ok(v), Some(Err(_))) => Ok(v),
                (Err(_), Some(Ok(v))) => Ok(v),
                (Err(r), _) => Err(r),
            };

            match combined {
                Ok((obs_free, src)) => {
                    let clamped = static_usable.min(obs_free);
                    live_usables.insert("unified".to_string(), clamped);
                    pool_entries.push(FitPoolEntry {
                        pool_id: "unified".to_string(),
                        total_bytes: *total_bytes,
                        static_usable_bytes: static_usable,
                        observed_free_bytes: Some(obs_free),
                        live_usable_bytes: Some(clamped),
                        source: Some(src),
                        unavailable: None,
                    });
                    *gpu_working_set_bytes = clamped;
                }
                Err(reason) => {
                    unavailable_reason = Some(reason.clone());
                    pool_entries.push(FitPoolEntry {
                        pool_id: "unified".to_string(),
                        total_bytes: *total_bytes,
                        static_usable_bytes: static_usable,
                        observed_free_bytes: None,
                        live_usable_bytes: None,
                        source: None,
                        unavailable: Some(reason),
                    });
                }
            }
        }
        MemoryTopology::Discrete {
            gpu_ranks,
            host_ram_total_bytes,
            host_ram_usable_bytes,
            ..
        } => {
            let discrete_gpus: Vec<&crate::hardware::facts::GpuDeviceFact> = facts
                .gpus
                .iter()
                .filter(|g| {
                    g.class == GpuClass::Discrete
                        && g.vram_total_bytes.value().copied().is_some_and(|v| v > 0)
                })
                .collect();

            for (idx, rank) in gpu_ranks.iter_mut().enumerate() {
                let pool_id = format!("gpu:{}", rank.rank_index);
                let static_usable = rank.vram_usable_bytes;
                let Some(gpu) = discrete_gpus.get(idx) else {
                    let reason = "unmatched_gpu_rank_telemetry".to_string();
                    if unavailable_reason.is_none() {
                        unavailable_reason = Some(reason.clone());
                    }
                    pool_entries.push(FitPoolEntry {
                        pool_id,
                        total_bytes: rank.vram_total_bytes,
                        static_usable_bytes: static_usable,
                        observed_free_bytes: None,
                        live_usable_bytes: None,
                        source: None,
                        unavailable: Some(reason),
                    });
                    continue;
                };

                match check_reading_u64(
                    &gpu.vram_free_bytes,
                    rank.vram_total_bytes,
                    max_live_age_ms,
                    now_unix_ms,
                ) {
                    Ok((obs_free, src)) => {
                        let clamped = static_usable.min(obs_free);
                        live_usables.insert(pool_id.clone(), clamped);
                        pool_entries.push(FitPoolEntry {
                            pool_id,
                            total_bytes: rank.vram_total_bytes,
                            static_usable_bytes: static_usable,
                            observed_free_bytes: Some(obs_free),
                            live_usable_bytes: Some(clamped),
                            source: Some(src),
                            unavailable: None,
                        });
                        rank.vram_usable_bytes = clamped;
                    }
                    Err(reason) => {
                        if unavailable_reason.is_none() {
                            unavailable_reason = Some(reason.clone());
                        }
                        pool_entries.push(FitPoolEntry {
                            pool_id,
                            total_bytes: rank.vram_total_bytes,
                            static_usable_bytes: static_usable,
                            observed_free_bytes: None,
                            live_usable_bytes: None,
                            source: None,
                            unavailable: Some(reason),
                        });
                    }
                }
            }

            if *host_ram_total_bytes > 0 {
                let static_usable = *host_ram_usable_bytes;
                match check_reading_u64(
                    &facts.memory.available_bytes,
                    *host_ram_total_bytes,
                    max_live_age_ms,
                    now_unix_ms,
                ) {
                    Ok((obs_free, src)) => {
                        let clamped = static_usable.min(obs_free);
                        live_usables.insert("host_ram".to_string(), clamped);
                        pool_entries.push(FitPoolEntry {
                            pool_id: "host_ram".to_string(),
                            total_bytes: *host_ram_total_bytes,
                            static_usable_bytes: static_usable,
                            observed_free_bytes: Some(obs_free),
                            live_usable_bytes: Some(clamped),
                            source: Some(src),
                            unavailable: None,
                        });
                        *host_ram_usable_bytes = clamped;
                    }
                    Err(reason) => {
                        if unavailable_reason.is_none() {
                            unavailable_reason = Some(reason.clone());
                        }
                        pool_entries.push(FitPoolEntry {
                            pool_id: "host_ram".to_string(),
                            total_bytes: *host_ram_total_bytes,
                            static_usable_bytes: static_usable,
                            observed_free_bytes: None,
                            live_usable_bytes: None,
                            source: None,
                            unavailable: Some(reason),
                        });
                    }
                }
            }
        }
    }

    if let Some(reason) = unavailable_reason {
        return (pool_entries, LiveInputState::Unavailable { reason });
    }

    // Check whether the clamped live profile is representable in `HardwareProfile` v1.
    // Zero usable capacity that cannot be represented in v1 yields `exhausted`, NEVER a fake positive byte!
    let live_reg = HardwareProfileRegistry {
        schema_version: REGISTRY_SCHEMA_VERSION,
        profiles: vec![live_profile.clone()],
    };
    let has_zero_pool = live_usables.values().any(|&v| v == 0);
    if has_zero_pool || validate_hardware_profiles(&live_reg).is_err() {
        if has_zero_pool {
            return (
                pool_entries,
                LiveInputState::Exhausted {
                    live_usables,
                    reason: "zero_live_usable_memory".to_string(),
                },
            );
        }
        return (
            pool_entries,
            LiveInputState::Unavailable {
                reason: "invalid_live_hardware_profile".to_string(),
            },
        );
    }

    (
        pool_entries,
        LiveInputState::Representable(Box::new(live_profile)),
    )
}

/// Validates one live `Reading<u64>` for presence, freshness (`<= max_age`), and physical ceiling consistency.
fn check_reading_u64(
    reading: &Reading<u64>,
    physical_total: u64,
    max_live_age_ms: Option<u64>,
    now_unix_ms: u64,
) -> Result<(u64, String), String> {
    match reading {
        Reading::Unavailable(reason, _) => Err(reason.as_str().to_string()),
        Reading::Available(val, prov) => {
            if let Some(max_age) = max_live_age_ms
                && now_unix_ms.saturating_sub(prov.at_unix_ms) > max_age
            {
                return Err("stale_memory_observation".to_string());
            }
            if *val > physical_total {
                return Err("inconsistent_memory_reading".to_string());
            }
            Ok((*val, sanitize_message(&prov.provider)))
        }
    }
}

/// Converts a calculator [`ProjectionRow`] into a wire [`FitProjection`], preserving signed binding headroom.
fn projection_from_row(row: &ProjectionRow) -> FitProjection {
    FitProjection {
        verdict: verdict_wire_str(row.placement.verdict).to_string(),
        disk_fits: row.disk_fits,
        gpu_layers_offloaded: row.placement.gpu_layers_offloaded,
        pools: collect_pool_projections(&row.placement),
    }
}

/// Extracts ordered per-pool `{pool_id, usable_bytes, binding_peak_bytes, headroom_bytes}` from [`PlacementPlan`].
fn collect_pool_projections(plan: &PlacementPlan) -> Vec<FitPoolProjection> {
    let mut pools = Vec::new();
    let push_pool = |pools: &mut Vec<FitPoolProjection>, b: &PoolBudget| {
        pools.push(FitPoolProjection {
            pool_id: b.pool_id.clone(),
            usable_bytes: b.usable_bytes,
            binding_peak_bytes: b.binding_peak_bytes,
            headroom_bytes: b.headroom_bytes,
        });
    };
    if let Some(u) = &plan.unified_pool {
        push_pool(&mut pools, u);
    }
    for g in &plan.gpu_pools {
        push_pool(&mut pools, g);
    }
    if let Some(h) = &plan.host_ram {
        push_pool(&mut pools, h);
    }
    pools
}

/// Builds an explicit `exhausted` [`FitProjection`] with zero-clamped live usable bytes and negative signed headroom.
fn build_exhausted_projection(
    static_row: &ProjectionRow,
    live_usables: &BTreeMap<String, u64>,
) -> FitProjection {
    let static_pools = collect_pool_projections(&static_row.placement);
    let pools = static_pools
        .into_iter()
        .map(|sp| {
            let live_u = live_usables.get(&sp.pool_id).copied().unwrap_or(0);
            let headroom = signed_headroom(live_u, sp.binding_peak_bytes);
            FitPoolProjection {
                pool_id: sp.pool_id,
                usable_bytes: live_u,
                binding_peak_bytes: sp.binding_peak_bytes,
                headroom_bytes: headroom,
            }
        })
        .collect();
    FitProjection {
        verdict: VERDICT_EXHAUSTED.to_string(),
        disk_fits: static_row.disk_fits,
        gpu_layers_offloaded: 0,
        pools,
    }
}

/// Computes checked signed headroom `usable - peak` clamped safely into `i64`.
fn signed_headroom(usable: u64, peak: u64) -> i64 {
    let diff = i128::from(usable) - i128::from(peak);
    diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// Maps `glassbox_calc::Verdict` to its exact ADR-006 wire string.
const fn verdict_wire_str(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Fits => "fits",
        Verdict::TightFit => "tight_fit",
        Verdict::RamOffloadSlow => "ram_offload_slow",
        Verdict::DoesNotFit => "does_not_fit",
    }
}

/// Convenience helper returning current UTC Unix milliseconds for live freshness evaluation.
pub fn current_fit_now_ms() -> u64 {
    now_utc_unix_ms()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::facts::{MemoryPoolFact, PoolId, Provenance, Reason};
    use glassbox_calc::{
        AllocatorModel, AttentionKind, FfnKind, GeometryCompleteness, LayerGeometry, ModelGeometry,
        TaskProfile, load_embedded_quant_catalog,
    };

    fn test_prepared_target() -> PreparedTarget {
        let layers = (0..32)
            .map(|i| LayerGeometry {
                layer_index: i,
                attention: AttentionKind::FullGqa {
                    num_kv_heads: 8,
                    head_dim_k: 128,
                    head_dim_v: 128,
                },
                ffn: FfnKind::Dense,
            })
            .collect();
        let geometry = ModelGeometry {
            display_name: "Test-Llama-8B".to_string(),
            source_ref: "local/test".to_string(),
            architecture_family: "llama".to_string(),
            is_reasoning_model: Some(false),
            reasoning_evidence: None,
            total_params: 8_000_000_000,
            active_params: None,
            embedding_params: Some(525_336_576),
            hidden_size: 4096,
            vocab_size: Some(128_256),
            vision_or_aux_bytes: 0,
            layers,
            max_position_embeddings: 131_072,
            fit_completeness: GeometryCompleteness::Exact,
            speed_completeness: GeometryCompleteness::Exact,
            assumptions: Vec::new(),
            observed_artifacts: Vec::new(),
            auxiliary_artifacts: Vec::new(),
        };
        PreparedTarget {
            target_label: "Test-Llama-8B".to_string(),
            geometry,
            warnings: Vec::new(),
            quant_catalog: load_embedded_quant_catalog().expect("catalog"),
            is_local: true,
            target_ctx: 8192,
            concurrency: 1,
            primary_allocator: AllocatorModel::LlamaCppUnified,
            explicit_kv_quant: None,
            task_profile: TaskProfile::StandardChat,
        }
    }

    fn make_uma_facts(now_ms: u64, host_avail: Reading<u64>, pool_avail: Reading<u64>) -> Facts {
        let gib = 1024u64 * 1024 * 1024;
        let total = 128 * gib;
        let prov = Provenance::observed("procfs", now_ms);
        let mut facts = Facts::empty(now_ms, "linux", "aarch64", Reason::NotPresent, &prov);
        facts.host.hostname = Reading::available("gb10-test".to_string(), prov.clone());
        facts.host.dmi_product_name =
            Reading::available("NVIDIA DGX Spark".to_string(), prov.clone());
        facts.memory.effective_total_bytes = Reading::available(total, prov.clone());
        facts.memory.available_bytes = host_avail;
        facts.pools.push(MemoryPoolFact {
            pool_id: PoolId("unified".to_string()),
            kind: PoolKindFact::Unified,
            installed_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            os_visible_total_bytes: Reading::available(total, prov.clone()),
            effective_limit_bytes: Reading::available(total, prov.clone()),
            available_bytes: pool_avail,
            used_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            metal_recommended_max_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            gtt_total_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            carveout_bytes: Reading::unavailable(Reason::NotPresent, prov.clone()),
            modeled_working_set_bytes: Reading::unavailable(Reason::NotPresent, prov),
        });
        facts
    }

    /// Regression test for `w5-fit-uma-stale-or-inconsistent-fallback`: verifies stale or
    /// inconsistent secondary/primary UMA readings yield `live_headroom: None` with the exact
    /// reason instead of silently falling back to the other reading, while genuine absence
    /// (`Reason::NotPresent`) still falls back cleanly.
    #[test]
    fn uma_stale_or_inconsistent_reading_rejects_fallback_while_absent_allows_fallback() {
        let gib = 1024u64 * 1024 * 1024;
        let now_ms = 1_798_118_400_000u64;
        let fresh_prov = Provenance::observed("procfs", now_ms);
        let stale_prov = Provenance::observed("nvml", now_ms - DEFAULT_MAX_LIVE_AGE_MS - 5_000);
        let target = test_prepared_target();

        // 1. host_avail = Ok (fresh), pool_avail = stale -> MUST yield None with stale_memory_observation.
        let facts_stale_pool = make_uma_facts(
            now_ms,
            Reading::available(100 * gib, fresh_prov.clone()),
            Reading::available(90 * gib, stale_prov.clone()),
        );
        let fit_stale = evaluate_host_with_freshness(
            "gb10-stale-pool",
            "2026-12-24T13:20:00Z",
            &target,
            &facts_stale_pool,
            Some(DEFAULT_MAX_LIVE_AGE_MS),
            now_ms,
        );
        assert!(!fit_stale.rows.is_empty());
        assert_eq!(
            fit_stale.pools[0].unavailable.as_deref(),
            Some("stale_memory_observation")
        );
        for row in &fit_stale.rows {
            assert!(row.live_headroom.is_none());
            assert_eq!(row.live_reason.as_deref(), Some("stale_memory_observation"));
        }

        // 2. host_avail = Ok (fresh), pool_avail = inconsistent (> total 128 GiB) -> MUST yield None with inconsistent_memory_reading.
        let facts_inconsistent_pool = make_uma_facts(
            now_ms,
            Reading::available(100 * gib, fresh_prov.clone()),
            Reading::available(200 * gib, fresh_prov.clone()),
        );
        let fit_inconsistent = evaluate_host_with_freshness(
            "gb10-inconsistent-pool",
            "2026-12-24T13:20:00Z",
            &target,
            &facts_inconsistent_pool,
            Some(DEFAULT_MAX_LIVE_AGE_MS),
            now_ms,
        );
        assert_eq!(
            fit_inconsistent.pools[0].unavailable.as_deref(),
            Some("inconsistent_memory_reading")
        );
        for row in &fit_inconsistent.rows {
            assert!(row.live_headroom.is_none());
            assert_eq!(
                row.live_reason.as_deref(),
                Some("inconsistent_memory_reading")
            );
        }

        // 3. host_avail = stale, pool_avail = Ok (fresh) -> MUST also yield None with stale_memory_observation.
        let facts_stale_host = make_uma_facts(
            now_ms,
            Reading::available(100 * gib, stale_prov),
            Reading::available(90 * gib, fresh_prov.clone()),
        );
        let fit_stale_host = evaluate_host_with_freshness(
            "gb10-stale-host",
            "2026-12-24T13:20:00Z",
            &target,
            &facts_stale_host,
            Some(DEFAULT_MAX_LIVE_AGE_MS),
            now_ms,
        );
        for row in &fit_stale_host.rows {
            assert!(row.live_headroom.is_none());
            assert_eq!(row.live_reason.as_deref(), Some("stale_memory_observation"));
        }

        // 4. host_avail = Ok (fresh), pool_avail = genuinely absent (`NotPresent`) -> cleanly uses host_avail!
        let facts_absent_pool = make_uma_facts(
            now_ms,
            Reading::available(100 * gib, fresh_prov.clone()),
            Reading::unavailable(Reason::NotPresent, fresh_prov),
        );
        let fit_absent_pool = evaluate_host_with_freshness(
            "gb10-absent-pool",
            "2026-12-24T13:20:00Z",
            &target,
            &facts_absent_pool,
            Some(DEFAULT_MAX_LIVE_AGE_MS),
            now_ms,
        );
        assert_eq!(fit_absent_pool.pools[0].live_usable_bytes, Some(100 * gib));
        assert!(
            fit_absent_pool
                .rows
                .iter()
                .all(|r| r.live_headroom.is_some() && r.live_reason.is_none())
        );
    }
}
