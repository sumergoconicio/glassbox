//! Module: glassbox-cli `sysinfo` HwRAM selector parser and execution planner.
//! File: sysinfo/plan.rs.
//! Responsibility: Validate `hw:` selector globs against the ADR-005 registry, enforce capability boundaries and L3 exclusion, close static acyclic hardware dependencies once, and project visible metrics.

use crate::hardware::{FamilyMask, Request};
use crate::sysinfo::args::{UsageError, ValidatedArgs};
use std::collections::BTreeSet;

/// Maximum total byte length permitted for `--select`.
pub const MAX_SELECT_BYTES: usize = 4096;

/// Maximum number of comma-separated globs permitted in `--select`.
pub const MAX_SELECT_GLOBS: usize = 32;

/// Maximum byte length permitted for any single HwRAM address segment.
pub const MAX_SEGMENT_BYTES: usize = 128;

/// Default canonical fleet segment for local snapshots.
pub const DEFAULT_FLEET: &str = "local";

/// Default canonical host segment for local snapshots.
pub const DEFAULT_HOST: &str = "local";

/// Canonical entity segment for host-wide or aggregated metrics.
pub const AGG_ENTITY: &str = "agg";

/// Uppercase hexadecimal digits used for canonical percent-encoding.
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Compiled declarative alert rule type shared with [`crate::sysinfo::rules`].
pub use crate::sysinfo::rules::Rule;

/// Active probe capabilities for a `sysinfo` invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Passive local hardware telemetry (always active in Slice 1A).
    pub passive_local: bool,
    /// Opt-in process inventory (`--top`, Slice 1B).
    pub top_processes: bool,
    /// Opt-in listening port inventory (`--ports`, Slice 1B).
    pub net_ports: bool,
    /// Opt-in local firewall posture (`--firewall`, Slice 1B).
    pub net_firewall: bool,
    /// Opt-in public external IP lookup (`--external-ip`, Slice 1B).
    pub net_external_ip: bool,
}

impl Capabilities {
    /// Constructs the Slice 1A passive local capability set with all opt-in probes disabled.
    ///
    /// Accepts no arguments.
    /// Returns [`Capabilities`] with `passive_local = true` and all opt-in probes `false`.
    /// Performs no I/O and cannot fail.
    #[allow(dead_code)]
    pub const fn slice_1a_passive() -> Self {
        Self {
            passive_local: true,
            top_processes: false,
            net_ports: false,
            net_firewall: false,
            net_external_ip: false,
        }
    }
}

/// Capability requirement associated with a registered HwRAM leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeafCapability {
    PassiveLocal,
    TopProcesses,
    NetPorts,
    NetFirewall,
    NetExternalIp,
}

/// One registered `(layer, noun, sub_plane)` leaf in the ADR-005 HwRAM catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegistryLeaf {
    layer: &'static str,
    noun: &'static str,
    sub_plane: &'static str,
    capability: LeafCapability,
}

impl RegistryLeaf {
    /// Reports whether this leaf is enabled under `capabilities`.
    ///
    /// Accepts `&self` and `capabilities: Capabilities`.
    /// Returns `true` if the required capability is enabled; otherwise `false`.
    /// Cannot fail.
    const fn is_enabled(self, capabilities: Capabilities) -> bool {
        match self.capability {
            LeafCapability::PassiveLocal => capabilities.passive_local,
            LeafCapability::TopProcesses => capabilities.top_processes,
            LeafCapability::NetPorts => capabilities.net_ports,
            LeafCapability::NetFirewall => capabilities.net_firewall,
            LeafCapability::NetExternalIp => capabilities.net_external_ip,
        }
    }
}

/// Complete ADR-005 HwRAM registry table (L3 is intentionally absent and never matchable).
const REGISTRY: &[RegistryLeaf] = &[
    // L0: raw counters
    RegistryLeaf {
        layer: "L0",
        noun: "cpu",
        sub_plane: "counter",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L0",
        noun: "gpu",
        sub_plane: "counter",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L0",
        noun: "mem",
        sub_plane: "counter",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L0",
        noun: "disk",
        sub_plane: "counter",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L0",
        noun: "net",
        sub_plane: "counter",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L0",
        noun: "power",
        sub_plane: "counter",
        capability: LeafCapability::PassiveLocal,
    },
    // L1: static / boot metadata
    RegistryLeaf {
        layer: "L1",
        noun: "host",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "cpu",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "gpu",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "mem",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "disk",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "net",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "temp",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "fan",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "power",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L1",
        noun: "battery",
        sub_plane: "meta",
        capability: LeafCapability::PassiveLocal,
    },
    // L2: observed / derived current values and opt-in posture planes
    RegistryLeaf {
        layer: "L2",
        noun: "host",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "cpu",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "gpu",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "mem",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "disk",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "net",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "net",
        sub_plane: "ports",
        capability: LeafCapability::NetPorts,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "net",
        sub_plane: "firewall",
        capability: LeafCapability::NetFirewall,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "net",
        sub_plane: "external_ip",
        capability: LeafCapability::NetExternalIp,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "temp",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "fan",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "power",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "battery",
        sub_plane: "val",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L2",
        noun: "proc",
        sub_plane: "val",
        capability: LeafCapability::TopProcesses,
    },
    // L4: derived health, alerts, and memory slope
    RegistryLeaf {
        layer: "L4",
        noun: "health",
        sub_plane: "status",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L4",
        noun: "alert",
        sub_plane: "status",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L4",
        noun: "mem",
        sub_plane: "oom_slope",
        capability: LeafCapability::PassiveLocal,
    },
    // L5: internal summaries only
    RegistryLeaf {
        layer: "L5",
        noun: "mem",
        sub_plane: "ring",
        capability: LeafCapability::PassiveLocal,
    },
    RegistryLeaf {
        layer: "L5",
        noun: "poll",
        sub_plane: "lease",
        capability: LeafCapability::PassiveLocal,
    },
];

/// Valid HwRAM layer literals (excluding L3).
const KNOWN_LAYERS: &[&str] = &["L0", "L1", "L2", "L4", "L5"];

/// Valid HwRAM noun literals in Slices 1–3.
const KNOWN_NOUNS: &[&str] = &[
    "host", "cpu", "gpu", "mem", "disk", "net", "temp", "fan", "power", "battery", "proc",
    "health", "alert", "poll",
];

/// Valid HwRAM sub-plane literals in Slices 1–3.
const KNOWN_SUB_PLANES: &[&str] = &[
    "counter",
    "meta",
    "val",
    "ports",
    "firewall",
    "external_ip",
    "status",
    "oom_slope",
    "ring",
    "lease",
];

/// Explicitly selected HwRAM leaf whose capability is disabled in the current invocation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DisabledLeaf {
    /// Canonical HwRAM layer (for example `"L2"`).
    pub layer: &'static str,
    /// Canonical HwRAM noun (for example `"proc"` or `"net"`).
    pub noun: &'static str,
    /// Canonical HwRAM sub-plane (for example `"val"`, `"ports"`, `"firewall"`, or `"external_ip"`).
    pub sub_plane: &'static str,
}

/// Whole-segment matcher for one HwRAM address component.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SegmentPattern {
    Wildcard,
    Literal(String),
}

impl SegmentPattern {
    /// Matches a candidate canonical segment case-sensitively.
    ///
    /// Accepts `&self` and `candidate: &str`.
    /// Returns `true` when `self` is a wildcard or equals `candidate`.
    /// Cannot fail.
    fn matches(&self, candidate: &str) -> bool {
        match self {
            Self::Wildcard => true,
            Self::Literal(expected) => expected == candidate,
        }
    }

    /// Returns the literal value if this pattern is not a wildcard.
    ///
    /// Accepts `&self`.
    /// Returns `Some(&str)` for a literal pattern or `None` for `*`.
    /// Cannot fail.
    fn as_literal(&self) -> Option<&str> {
        match self {
            Self::Wildcard => None,
            Self::Literal(value) => Some(value.as_str()),
        }
    }
}

/// Parsed and validated 7-segment `hw:` selector glob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledGlob {
    fleet: SegmentPattern,
    layer: SegmentPattern,
    noun: SegmentPattern,
    host: SegmentPattern,
    entity: SegmentPattern,
    sub_plane: SegmentPattern,
}

impl CompiledGlob {
    /// Reports whether this glob matches the local fleet and host (`local` / `local`).
    ///
    /// Accepts `&self`.
    /// Returns `true` when both `fleet` and `host` match `"local"`.
    /// Cannot fail.
    pub(crate) fn matches_local_host(&self) -> bool {
        self.matches_fleet_host(DEFAULT_FLEET, DEFAULT_HOST)
    }

    /// Reports whether this glob matches a specific `(fleet, host)` pair.
    ///
    /// Accepts `&self`, `fleet: &str`, and `host: &str`.
    /// Returns `true` when both segments match case-sensitively.
    /// Cannot fail.
    pub(crate) fn matches_fleet_host(&self, fleet: &str, host: &str) -> bool {
        self.fleet.matches(fleet) && self.host.matches(host)
    }

    /// Reports whether this glob matches a specific `(layer, noun, sub_plane)` tuple regardless of fleet/host.
    ///
    /// Accepts `&self`, `layer`, `noun`, and `sub_plane`.
    /// Returns `true` when layer, noun, and sub-plane all match.
    /// Cannot fail.
    pub(crate) fn matches_leaf_tuple(&self, layer: &str, noun: &str, sub_plane: &str) -> bool {
        self.layer.matches(layer) && self.noun.matches(noun) && self.sub_plane.matches(sub_plane)
    }

    /// Reports whether this glob matches a specific `(layer, noun, sub_plane)` registry leaf.
    ///
    /// Accepts `&self` and `leaf: RegistryLeaf`.
    /// Returns `true` when layer, noun, and sub-plane all match.
    /// Cannot fail.
    fn matches_leaf(&self, leaf: RegistryLeaf) -> bool {
        self.layer.matches(leaf.layer)
            && self.noun.matches(leaf.noun)
            && self.sub_plane.matches(leaf.sub_plane)
    }

    /// Reports whether this glob explicitly requested a disabled leaf by naming its opt-in noun or sub-plane.
    ///
    /// Accepts `&self` and a disabled `leaf: RegistryLeaf`.
    /// Returns `true` only when the user explicitly targeted the disabled noun (`proc`)
    /// or disabled sub-plane (`ports`, `firewall`, `external_ip`), not via a wildcard.
    /// Cannot fail.
    fn explicitly_requests_disabled_leaf(&self, leaf: RegistryLeaf) -> bool {
        match leaf.capability {
            LeafCapability::TopProcesses => self.noun.as_literal() == Some("proc"),
            LeafCapability::NetPorts => self.sub_plane.as_literal() == Some("ports"),
            LeafCapability::NetFirewall => self.sub_plane.as_literal() == Some("firewall"),
            LeafCapability::NetExternalIp => self.sub_plane.as_literal() == Some("external_ip"),
            LeafCapability::PassiveLocal => false,
        }
    }

    /// Reports whether this glob matches all six address segments of an emitted metric.
    ///
    /// Accepts `&self` and the six canonical address segments after `hw:`.
    /// Returns `true` when every segment matches case-sensitively.
    /// Cannot fail.
    pub(crate) fn matches_metric(
        &self,
        fleet: &str,
        layer: &str,
        noun: &str,
        host: &str,
        entity: &str,
        sub_plane: &str,
    ) -> bool {
        self.fleet.matches(fleet)
            && self.layer.matches(layer)
            && self.noun.matches(noun)
            && self.host.matches(host)
            && self.entity.matches(entity)
            && self.sub_plane.matches(sub_plane)
    }
}

/// Compiled execution plan specifying required hardware probe families and metric projection rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    capabilities: Capabilities,
    filtered: bool,
    matches_local_host: bool,
    families: FamilyMask,
    globs: Vec<CompiledGlob>,
    rule_globs: Vec<CompiledGlob>,
    disabled_leaves: Vec<DisabledLeaf>,
}

impl Plan {
    /// Builds the passive instant hardware collection [`Request`] required to satisfy this plan.
    ///
    /// Accepts `&self`.
    /// Returns [`Request::instant`] with the exact planned [`FamilyMask`] (never enabling opt-in
    /// posture probes unless explicitly requested by CLI flags).
    /// Performs no I/O and cannot fail.
    pub fn hardware_request(&self) -> Request {
        Request::instant(self.families)
    }

    /// Builds a [`CollectMode::Sampled`](crate::hardware::CollectMode::Sampled) [`Request`] for paired `--sample` or `--watch` runs.
    ///
    /// Accepts `&self`.
    /// Returns [`Request::sampled`] with the exact planned [`FamilyMask`].
    /// Performs no I/O and cannot fail.
    pub fn hardware_request_sampled(&self) -> Request {
        Request::sampled(self.families)
    }

    /// Returns the planned [`FamilyMask`] for inspection and testing.
    ///
    /// Accepts `&self`.
    /// Returns a copy of the closed [`FamilyMask`].
    /// Cannot fail.
    #[allow(dead_code)]
    pub fn family_mask(&self) -> FamilyMask {
        self.families
    }

    /// Returns the active [`Capabilities`] bound to this plan.
    ///
    /// Accepts `&self`.
    /// Returns a copy of [`Capabilities`].
    /// Cannot fail.
    #[allow(dead_code)]
    pub fn capabilities(&self) -> Capabilities {
        self.capabilities
    }

    /// Reports whether `--select` filtering is active on this plan.
    ///
    /// Accepts `&self`.
    /// Returns `true` when `--select` was provided; otherwise `false`.
    /// Cannot fail.
    pub fn is_filtered(&self) -> bool {
        self.filtered
    }

    /// Reports whether at least one selector matches the local host (`local`/`local`).
    ///
    /// Accepts `&self`.
    /// Returns `true` when unfiltered or when any glob matches the local fleet and host.
    /// Cannot fail.
    pub fn matches_local_host(&self) -> bool {
        self.matches_local_host
    }

    /// Reports whether at least one selector (or unfiltered plan) matches `(fleet, host)` before admission.
    ///
    /// Accepts `&self`, `fleet: &str`, and `host: &str`.
    /// Returns `true` when unfiltered or when any compiled glob or active rule matches `(fleet, host)`.
    /// Cannot fail.
    pub fn matches_host(&self, fleet: &str, host: &str) -> bool {
        if !self.filtered {
            return true;
        }
        self.globs
            .iter()
            .any(|glob| glob.matches_fleet_host(fleet, host))
            || self
                .rule_globs
                .iter()
                .any(|glob| glob.matches_fleet_host(fleet, host))
    }

    /// Compiles locally validated decimal registry IDs for a remote `(fleet, host)` SSH query.
    ///
    /// Returns `None` when unfiltered (requesting a full remote local snapshot) or `Some(ids)`
    /// containing sorted unique decimal indices into `REGISTRY` for all enabled leaves matched by
    /// `--select` or active rules for `(fleet, host)`. Zero user strings are ever sent remotely.
    /// Accepts `&self`, `fleet: &str`, and `host: &str`. Cannot fail.
    pub fn compiled_remote_registry_ids(&self, fleet: &str, host: &str) -> Option<Vec<usize>> {
        if !self.filtered {
            return None;
        }
        let mut ids = BTreeSet::new();
        for (idx, &leaf) in REGISTRY.iter().enumerate() {
            if !leaf.is_enabled(self.capabilities) {
                continue;
            }
            let selected = self
                .globs
                .iter()
                .any(|g| g.matches_fleet_host(fleet, host) && g.matches_leaf(leaf));
            let needed_by_rule = self
                .rule_globs
                .iter()
                .any(|g| g.matches_fleet_host(fleet, host) && g.matches_leaf(leaf));
            if selected || needed_by_rule {
                ids.insert(idx);
            }
        }
        // Close remote dependencies for controller-derived `L4:mem:*:agg:oom_slope`:
        // the controller Ring requires numeric `L2:mem` (`available_bytes`), `L1:mem`, and
        // `L1:host` (`boot_id`) from the remote snapshot while `plan.matches_metric` keeps
        // unrequested dependencies strictly out of stdout `visible_metrics`.
        let needs_oom_slope = ids.iter().any(|&idx| {
            REGISTRY.get(idx).is_some_and(|leaf| {
                leaf.layer == "L4" && leaf.noun == "mem" && leaf.sub_plane == "oom_slope"
            })
        });
        if needs_oom_slope {
            for (idx, &leaf) in REGISTRY.iter().enumerate() {
                if !leaf.is_enabled(self.capabilities) {
                    continue;
                }
                if (leaf.layer == "L2" && leaf.noun == "mem" && leaf.sub_plane == "val")
                    || (leaf.layer == "L1" && leaf.noun == "mem" && leaf.sub_plane == "meta")
                    || (leaf.layer == "L1" && leaf.noun == "host" && leaf.sub_plane == "meta")
                {
                    ids.insert(idx);
                }
            }
        }
        Some(ids.into_iter().collect())
    }

    /// Returns the total number of registered HwRAM leaves (upper bound for remote decimal protocol).
    ///
    /// Accepts no arguments. Returns `usize`. Cannot fail.
    #[allow(dead_code)]
    pub const fn registry_len() -> usize {
        REGISTRY.len()
    }

    /// Maps a validated decimal registry ID (`0..REGISTRY.len()`) to its constant remote local selector.
    ///
    /// Accepts `id: usize`. Returns `Some((layer, noun, sub_plane))` or `None` if out of range.
    #[allow(dead_code)]
    pub fn registry_leaf_tuple(id: usize) -> Option<(&'static str, &'static str, &'static str)> {
        REGISTRY
            .get(id)
            .map(|leaf| (leaf.layer, leaf.noun, leaf.sub_plane))
    }

    /// Returns explicitly requested disabled leaves that must emit `excluded_by_select`.
    ///
    /// Accepts `&self`.
    /// Returns a sorted, deduplicated slice of [`DisabledLeaf`].
    /// Cannot fail.
    pub fn disabled_leaves(&self) -> &[DisabledLeaf] {
        &self.disabled_leaves
    }

    /// Returns an unfiltered view of this plan preserving exact capabilities for internal rule evaluation.
    ///
    /// Allows `rules::evaluate` to observe collected hidden rule dependencies without exposing
    /// them in the user's `--select`-narrowed stdout [`Frame`](crate::sysinfo::frame::Frame).
    /// Accepts `&self`. Returns [`Plan`]. Performs no I/O and cannot fail.
    pub fn for_rule_evaluation(&self) -> Self {
        Self {
            capabilities: self.capabilities,
            filtered: false,
            matches_local_host: true,
            families: self.families,
            globs: Vec::new(),
            rule_globs: self.rule_globs.clone(),
            disabled_leaves: Vec::new(),
        }
    }

    /// Reports whether an emitted metric address should be visible in the projected [`Frame`](crate::sysinfo::frame::Frame).
    ///
    /// Accepts `&self` and canonical `fleet`, `layer`, `noun`, `host`, `entity`, `sub_plane`.
    /// Returns `true` only when `layer != "L3"`, the leaf is enabled under current capabilities,
    /// and either the plan is unfiltered or at least one compiled glob matches every segment.
    /// Cannot fail.
    pub fn matches_metric(
        &self,
        fleet: &str,
        layer: &str,
        noun: &str,
        host: &str,
        entity: &str,
        sub_plane: &str,
    ) -> bool {
        if layer == "L3" {
            return false;
        }

        let Some(leaf) = find_registry_leaf(layer, noun, sub_plane) else {
            return false;
        };
        if !leaf.is_enabled(self.capabilities) {
            return false;
        }

        if !self.filtered {
            return true;
        }

        self.globs
            .iter()
            .any(|glob| glob.matches_metric(fleet, layer, noun, host, entity, sub_plane))
    }
}

/// Encodes a raw string into a canonical HwRAM segment.
///
/// Preserves ASCII case, retains ASCII alphanumerics plus `.`, `_`, and `-`, and encodes
/// every other UTF-8 byte as uppercase `%XX`.
/// Accepts `raw: &str`.
/// Returns a canonical segment `String`.
/// Performs no I/O and cannot fail.
pub fn encode_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-') {
            out.push(*byte as char);
        } else {
            out.push('%');
            out.push(HEX_UPPER[(byte >> 4) as usize] as char);
            out.push(HEX_UPPER[(byte & 0x0F) as usize] as char);
        }
    }
    out
}

/// Parses and validates a single `hw:` selector glob for a declarative rule definition.
///
/// Rejects comma-separated glob lists, self-referencing `L4:health`/`L4:alert` targets,
/// internal `L5` summary targets, `L3`, `user:`, reserved nouns, and unsupported registry combos.
/// Accepts `raw: &str`. Returns [`CompiledGlob`] or [`UsageError`]. Performs no I/O.
pub(crate) fn parse_single_rule_glob(raw: &str) -> Result<CompiledGlob, UsageError> {
    if raw.contains(',') {
        return Err(UsageError::new(
            "invalid_selector",
            "Rule selector must be a single hw: glob without commas.",
        ));
    }
    let compiled = parse_single_glob(raw, 0)?;

    if compiled.layer.as_literal() == Some("L5") {
        return Err(UsageError::new(
            "invalid_selector",
            "Rule selectors cannot reference internal L5 summary planes.",
        ));
    }
    if matches!(
        compiled.noun.as_literal(),
        Some("health" | "alert" | "poll")
    ) {
        return Err(UsageError::new(
            "invalid_selector",
            "Rule selectors cannot self-reference health, alert, or poll status.",
        ));
    }

    let matches_allowed = REGISTRY.iter().any(|&leaf| {
        compiled.matches_leaf(leaf)
            && leaf.layer != "L5"
            && !(leaf.layer == "L4" && matches!(leaf.noun, "health" | "alert"))
    });
    if !matches_allowed {
        return Err(UsageError::new(
            "invalid_selector",
            "Rule selector does not match any accessible telemetry leaf.",
        ));
    }

    Ok(compiled)
}

/// Compiles validated CLI arguments and active rules into an executable [`Plan`].
///
/// Explicit rule selectors participate in hardware dependency closure intersected with
/// invocation capabilities (never widening capabilities!) without adding hidden rule inputs
/// to the visible `--select` stdout projection.
/// Accepts `args: &ValidatedArgs` and `rules: &[Rule]`.
/// Returns a [`Plan`] with minimal closed hardware dependencies on success.
/// Returns [`UsageError`] with code `"invalid_selector"` on any HwRAM grammar, limit,
/// L3, namespace, wildcard, or registry error before any hardware probes are admitted.
pub fn compile(args: &ValidatedArgs, rules: &[Rule]) -> Result<Plan, UsageError> {
    let caps = Capabilities {
        passive_local: true,
        top_processes: args.top.is_some(),
        net_ports: args.ports,
        net_firewall: args.firewall,
        net_external_ip: args.external_ip,
    };
    compile_with_capabilities(args, rules, caps)
}

/// Convenience wrapper compiling validated CLI arguments for local Slice 1A/1B execution with no rules.
///
/// Accepts `args: &ValidatedArgs`.
/// Returns a [`Plan`] on success or [`UsageError`] on invalid `--select`.
/// Fails only on selector validation errors.
#[allow(dead_code)]
pub fn compile_local(args: &ValidatedArgs) -> Result<Plan, UsageError> {
    compile(args, &[])
}

/// Compiles validated CLI arguments and rules under an explicit [`Capabilities`] mask.
///
/// Accepts `args: &ValidatedArgs`, `rules: &[Rule]`, and `capabilities: Capabilities`.
/// Returns a [`Plan`] on success or [`UsageError`] on invalid `--select`.
/// Performs no I/O and rejects invalid selectors before probe scheduling.
fn compile_with_capabilities(
    args: &ValidatedArgs,
    rules: &[Rule],
    capabilities: Capabilities,
) -> Result<Plan, UsageError> {
    let rule_globs: Vec<CompiledGlob> = rules.iter().map(|r| r.glob.clone()).collect();
    let Some(raw_select) = &args.select else {
        let mut families = FamilyMask::all_instant();
        if capabilities.top_processes {
            families.top_processes = args.top;
        }
        families.ports = capabilities.net_ports;
        families.firewall = capabilities.net_firewall;
        families.external_ip = capabilities.net_external_ip;
        return Ok(Plan {
            capabilities,
            filtered: false,
            matches_local_host: true,
            families,
            globs: Vec::new(),
            rule_globs,
            disabled_leaves: Vec::new(),
        });
    };

    let globs = parse_select_list(raw_select)?;
    let mut matches_local_host = false;
    let mut families = FamilyMask::empty();
    let mut disabled_set = BTreeSet::new();

    for glob in &globs {
        if !glob.matches_local_host() {
            continue;
        }
        matches_local_host = true;

        for &leaf in REGISTRY {
            if !glob.matches_leaf(leaf) {
                continue;
            }
            if leaf.is_enabled(capabilities) {
                expand_leaf_dependencies(leaf, args.top, &mut families);
            } else if glob.explicitly_requests_disabled_leaf(leaf) {
                disabled_set.insert(DisabledLeaf {
                    layer: leaf.layer,
                    noun: leaf.noun,
                    sub_plane: leaf.sub_plane,
                });
            }
        }
    }

    // Close rule dependencies once, intersected strictly with active invocation capabilities,
    // without adding rule globs to the visible `--select` projection (`globs`).
    for rule in rules {
        if !rule.glob.matches_local_host() {
            continue;
        }
        if rule.kind == crate::sysinfo::config::RuleKind::Slope && capabilities.passive_local {
            families.memory = true;
            families.host = true;
        }
        for &leaf in REGISTRY {
            if !rule.glob.matches_leaf(leaf) {
                continue;
            }
            if leaf.is_enabled(capabilities) {
                expand_leaf_dependencies(leaf, args.top, &mut families);
            }
        }
    }

    Ok(Plan {
        capabilities,
        filtered: true,
        matches_local_host,
        families,
        globs,
        rule_globs,
        disabled_leaves: disabled_set.into_iter().collect(),
    })
}

/// Applies one static acyclic dependency expansion step for an active registry leaf.
///
/// Accepts `leaf: RegistryLeaf`, `top_limit: Option<usize>`, and `mask: &mut FamilyMask`.
/// Returns nothing; enables only the hardware families required to compute `leaf`.
/// Cannot fail.
fn expand_leaf_dependencies(leaf: RegistryLeaf, top_limit: Option<usize>, mask: &mut FamilyMask) {
    match (leaf.layer, leaf.noun, leaf.sub_plane) {
        ("L1" | "L2", "host", _) => {
            mask.host = true;
        }
        ("L0" | "L1" | "L2", "cpu", _) => {
            mask.cpu = true;
        }
        ("L0" | "L1" | "L2", "mem", _) => {
            mask.memory = true;
        }
        ("L0" | "L1" | "L2", "gpu", _) => {
            mask.gpu = true;
            mask.gpu_sleep_check = true;
        }
        ("L0" | "L1" | "L2", "disk", _) => {
            mask.disk = true;
        }
        ("L0" | "L1" | "L2", "net", "counter" | "meta" | "val") => {
            mask.net = true;
            mask.rdma = true;
        }
        ("L2", "net", "ports") => {
            mask.ports = true;
            mask.net = true;
        }
        ("L2", "net", "firewall") => {
            mask.firewall = true;
        }
        ("L2", "net", "external_ip") => {
            mask.external_ip = true;
        }
        ("L2", "proc", "val") => {
            mask.top_processes = top_limit;
            mask.cpu = true;
        }
        ("L1" | "L2", "temp", _) => {
            mask.temp = true;
            mask.gpu_sleep_check = true;
        }
        ("L1" | "L2", "fan", _) => {
            mask.fan = true;
            mask.gpu_sleep_check = true;
        }
        ("L0" | "L1" | "L2", "power", _) => {
            mask.power = true;
            mask.gpu_sleep_check = true;
        }
        ("L1" | "L2", "battery", _) => {
            mask.battery = true;
        }
        ("L4", "mem", "oom_slope") => {
            mask.memory = true;
            mask.host = true;
        }
        ("L4", "health" | "alert", "status") => {
            mask.host = true;
        }
        ("L5", "mem", "ring") | ("L5", "poll", "lease") => {}
        _ => {}
    }
}

/// Parses and validates a comma-separated `--select` HwRAM selector list.
///
/// Accepts `raw: &str`.
/// Returns a `Vec<CompiledGlob>` when every glob satisfies ADR-005 syntax, limits, and registry rules.
/// Returns [`UsageError`] with code `"invalid_selector"` and byte-offset spans on any violation.
fn parse_select_list(raw: &str) -> Result<Vec<CompiledGlob>, UsageError> {
    if raw.is_empty() {
        return Err(
            UsageError::new("invalid_selector", "Selector list must not be empty.")
                .with_span(0, 0)
                .with_hint("Example: --select hw:local:L2:power:*"),
        );
    }

    if raw.len() > MAX_SELECT_BYTES {
        return Err(UsageError::new(
            "invalid_selector",
            "Selector list exceeds maximum length of 4096 bytes.",
        )
        .with_span(MAX_SELECT_BYTES, raw.len()));
    }

    let mut globs = Vec::new();
    let mut glob_start = 0usize;

    for (idx, ch) in raw.char_indices() {
        if ch == ',' {
            let glob_str = &raw[glob_start..idx];
            if globs.len() >= MAX_SELECT_GLOBS {
                return Err(UsageError::new(
                    "invalid_selector",
                    "Selector list exceeds maximum of 32 comma-separated globs.",
                )
                .with_span(glob_start, idx));
            }
            globs.push(parse_single_glob(glob_str, glob_start)?);
            glob_start = idx + 1;
        }
    }

    if globs.len() >= MAX_SELECT_GLOBS {
        return Err(UsageError::new(
            "invalid_selector",
            "Selector list exceeds maximum of 32 comma-separated globs.",
        )
        .with_span(glob_start, raw.len()));
    }
    globs.push(parse_single_glob(&raw[glob_start..], glob_start)?);

    Ok(globs)
}

/// Parses and validates one `hw:` selector glob with exact byte spans relative to the full `--select` string.
///
/// Accepts `glob: &str` and its starting byte offset `base_offset: usize`.
/// Returns a [`CompiledGlob`] on success.
/// Returns [`UsageError`] with code `"invalid_selector"` on empty glob, wrong segment count,
/// empty or oversize segment, escaped separator alias, partial wildcard, `user:` namespace,
/// explicit `L3`, reserved noun, or unsupported `(layer, noun, sub_plane)` combination.
fn parse_single_glob(glob: &str, base_offset: usize) -> Result<CompiledGlob, UsageError> {
    let glob_end = base_offset + glob.len();
    if glob.is_empty() {
        return Err(
            UsageError::new("invalid_selector", "Selector glob must not be empty.")
                .with_span(base_offset, glob_end),
        );
    }

    let mut segments: Vec<(&str, usize, usize)> = Vec::with_capacity(7);
    let mut seg_start = 0usize;
    for (idx, ch) in glob.char_indices() {
        if ch == ':' {
            segments.push((
                &glob[seg_start..idx],
                base_offset + seg_start,
                base_offset + idx,
            ));
            seg_start = idx + 1;
        }
    }
    segments.push((&glob[seg_start..], base_offset + seg_start, glob_end));

    if !(5..=7).contains(&segments.len()) {
        return Err(UsageError::new(
            "invalid_selector",
            "Selector glob must contain 5 to 7 colon-separated segments.",
        )
        .with_span(base_offset, glob_end)
        .with_hint("Format: hw:<fleet>:<layer>:<noun>:<host>[:<entity>[:<sub_plane>]]"));
    }

    for &(seg, start, end) in &segments {
        validate_segment_syntax(seg, start, end)?;
    }

    // Segment 0: literal "hw" namespace.
    let (ns, ns_start, ns_end) = segments[0];
    if ns == "user" {
        return Err(UsageError::new(
            "invalid_selector",
            "The 'user:' namespace is reserved for configuration rules and cannot be selected through telemetry.",
        )
        .with_span(ns_start, ns_end)
        .with_hint("Use the 'hw:' namespace for telemetry selectors."));
    }
    if ns != "hw" {
        return Err(UsageError::new(
            "invalid_selector",
            "Telemetry selectors must start with the literal 'hw:' namespace.",
        )
        .with_span(ns_start, ns_end)
        .with_did_you_mean("hw"));
    }

    // Segment 1: fleet.
    let fleet = parse_segment_pattern(segments[1].0);

    // Segment 2: layer (explicit L3 is strictly forbidden).
    let (layer_raw, layer_start, layer_end) = segments[2];
    let layer = if layer_raw == "*" {
        SegmentPattern::Wildcard
    } else if layer_raw == "L3" {
        return Err(UsageError::new(
            "invalid_selector",
            "Layer L3 holds credentials and is permanently excluded from telemetry.",
        )
        .with_span(layer_start, layer_end));
    } else if KNOWN_LAYERS.contains(&layer_raw) {
        SegmentPattern::Literal(layer_raw.to_string())
    } else {
        let mut err = UsageError::new("invalid_selector", "Unknown telemetry layer.")
            .with_span(layer_start, layer_end)
            .with_hint("Valid layers are L0, L1, L2, L4, L5, or *.");
        if let Some(suggestion) = suggest_layer(layer_raw) {
            err = err.with_did_you_mean(suggestion);
        }
        return Err(err);
    };

    // Segment 3: noun (guest/inference reserved for Slice 4).
    let (noun_raw, noun_start, noun_end) = segments[3];
    let noun = if noun_raw == "*" {
        SegmentPattern::Wildcard
    } else if matches!(noun_raw, "guest" | "inference") {
        return Err(UsageError::new(
            "invalid_selector",
            "Telemetry noun is reserved for a future slice and is not available.",
        )
        .with_span(noun_start, noun_end));
    } else if KNOWN_NOUNS.contains(&noun_raw) {
        SegmentPattern::Literal(noun_raw.to_string())
    } else {
        let mut err = UsageError::new("invalid_selector", "Unknown telemetry noun.")
            .with_span(noun_start, noun_end);
        if let Some(suggestion) = suggest_noun(noun_raw) {
            err = err.with_did_you_mean(suggestion);
        }
        return Err(err);
    };

    // Segment 4: host.
    let host = parse_segment_pattern(segments[4].0);

    // Segment 5: entity (omitted expands to "*").
    let entity = segments
        .get(5)
        .map(|&(seg, _, _)| parse_segment_pattern(seg))
        .unwrap_or(SegmentPattern::Wildcard);

    // Segment 6: sub_plane (omitted expands to "*").
    let sub_plane = if let Some(&(sp_raw, sp_start, sp_end)) = segments.get(6) {
        if sp_raw == "*" {
            SegmentPattern::Wildcard
        } else if KNOWN_SUB_PLANES.contains(&sp_raw) {
            SegmentPattern::Literal(sp_raw.to_string())
        } else {
            let mut err = UsageError::new("invalid_selector", "Unknown telemetry sub-plane.")
                .with_span(sp_start, sp_end);
            if let Some(suggestion) = suggest_sub_plane(sp_raw) {
                err = err.with_did_you_mean(suggestion);
            }
            return Err(err);
        }
    } else {
        SegmentPattern::Wildcard
    };

    let compiled = CompiledGlob {
        fleet,
        layer,
        noun,
        host,
        entity,
        sub_plane,
    };

    let matches_any_registered = REGISTRY.iter().any(|&leaf| compiled.matches_leaf(leaf));
    if !matches_any_registered {
        return Err(UsageError::new(
            "invalid_selector",
            "Unsupported telemetry layer, noun, and sub-plane combination.",
        )
        .with_span(base_offset, glob_end));
    }

    Ok(compiled)
}

/// Validates syntax rules for a single HwRAM address segment.
///
/// Accepts `seg: &str` with byte span `(start, end)`.
/// Returns `Ok(())` when the segment is non-empty, `<= 128` bytes, contains no partial wildcards,
/// no whitespace/control characters, no malformed percent escapes, and no escaped separator aliases
/// (`%3A`, `%2C`, `%2A` in any case).
/// Returns [`UsageError`] with code `"invalid_selector"` on any violation.
fn validate_segment_syntax(seg: &str, start: usize, end: usize) -> Result<(), UsageError> {
    if seg.is_empty() {
        return Err(
            UsageError::new("invalid_selector", "Selector segment must not be empty.")
                .with_span(start, end),
        );
    }

    if seg.len() > MAX_SEGMENT_BYTES {
        return Err(UsageError::new(
            "invalid_selector",
            "Selector segment exceeds maximum length of 128 bytes.",
        )
        .with_span(start, end));
    }

    if seg == "*" {
        return Ok(());
    }

    if seg.contains('*') {
        return Err(UsageError::new(
            "invalid_selector",
            "Partial wildcards are not allowed; use '*' as a whole segment only.",
        )
        .with_span(start, end));
    }

    let bytes = seg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_control() || b.is_ascii_whitespace() {
            return Err(UsageError::new(
                "invalid_selector",
                "Selector segment contains disallowed whitespace or control characters.",
            )
            .with_span(start + i, start + i + 1));
        }

        if b == b'%' {
            if i + 2 >= bytes.len() {
                return Err(UsageError::new(
                    "invalid_selector",
                    "Selector segment contains an incomplete percent escape.",
                )
                .with_span(start + i, end));
            }
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            if matches!(b1, b'a'..=b'f') || matches!(b2, b'a'..=b'f') {
                return Err(UsageError::new(
                    "invalid_selector",
                    "Percent escapes in selectors must use uppercase hexadecimal digits (%XX).",
                )
                .with_span(start + i, start + i + 3));
            }
            let hi = decode_upper_hex_nibble(b1);
            let lo = decode_upper_hex_nibble(b2);
            let (Some(hi), Some(lo)) = (hi, lo) else {
                return Err(UsageError::new(
                    "invalid_selector",
                    "Selector segment contains an invalid percent escape.",
                )
                .with_span(start + i, start + i + 3));
            };
            let decoded = (hi << 4) | lo;
            if matches!(decoded, b':' | b',' | b'*') {
                return Err(UsageError::new(
                    "invalid_selector",
                    "Escaped separator aliases (%3A, %2C, %2A) are not allowed in selectors.",
                )
                .with_span(start + i, start + i + 3));
            }
            i += 3;
            continue;
        }

        if !(b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
            return Err(UsageError::new(
                "invalid_selector",
                "Selector segment contains a character that must be percent-encoded.",
            )
            .with_span(start + i, start + i + 1));
        }

        i += 1;
    }

    Ok(())
}

/// Converts one uppercase ASCII hex digit byte (`0-9`, `A-F`) into its 4-bit numeric value.
///
/// Accepts `byte: u8`.
/// Returns `Some(0..=15)` for canonical uppercase ASCII hex digits or `None` for lowercase or
/// non-hex bytes. Cannot fail.
const fn decode_upper_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Converts a validated segment string into a [`SegmentPattern`].
///
/// Accepts `seg: &str`.
/// Returns [`SegmentPattern::Wildcard`] for `"*"` or [`SegmentPattern::Literal`] otherwise.
/// Cannot fail.
fn parse_segment_pattern(seg: &str) -> SegmentPattern {
    if seg == "*" {
        SegmentPattern::Wildcard
    } else {
        SegmentPattern::Literal(seg.to_string())
    }
}

/// Looks up a registered HwRAM leaf by exact `(layer, noun, sub_plane)` tuple.
///
/// Accepts `layer`, `noun`, and `sub_plane`.
/// Returns `Some(RegistryLeaf)` if registered or `None` otherwise.
/// Cannot fail.
fn find_registry_leaf(layer: &str, noun: &str, sub_plane: &str) -> Option<RegistryLeaf> {
    REGISTRY
        .iter()
        .copied()
        .find(|leaf| leaf.layer == layer && leaf.noun == noun && leaf.sub_plane == sub_plane)
}

/// Suggests a valid layer literal for common mistakes (never suggests `L3`).
///
/// Accepts `raw: &str`.
/// Returns `Some(&'static str)` if a close layer match exists, else `None`.
/// Cannot fail.
fn suggest_layer(raw: &str) -> Option<&'static str> {
    KNOWN_LAYERS
        .iter()
        .copied()
        .find(|&candidate| candidate.eq_ignore_ascii_case(raw))
}

/// Suggests a valid noun literal for common typos or synonyms.
///
/// Accepts `raw: &str`.
/// Returns `Some(&'static str)` if a close noun match exists, else `None`.
/// Cannot fail.
fn suggest_noun(raw: &str) -> Option<&'static str> {
    if let Some(&exact_ci) = KNOWN_NOUNS
        .iter()
        .find(|&&candidate| candidate.eq_ignore_ascii_case(raw))
    {
        return Some(exact_ci);
    }

    match raw.to_ascii_lowercase().as_str() {
        "memory" | "ram" => Some("mem"),
        "network" | "nic" | "iface" => Some("net"),
        "temperature" | "thermal" | "temps" => Some("temp"),
        "fans" => Some("fan"),
        "process" | "processes" | "procs" => Some("proc"),
        "disks" | "storage" | "mount" => Some("disk"),
        "gpus" => Some("gpu"),
        "cpus" => Some("cpu"),
        "watts" | "energy" => Some("power"),
        "bat" | "batt" => Some("battery"),
        "alerts" => Some("alert"),
        _ => None,
    }
}

/// Suggests a valid sub-plane literal for common case or synonym mistakes.
///
/// Accepts `raw: &str`.
/// Returns `Some(&'static str)` if a close sub-plane match exists, else `None`.
/// Cannot fail.
fn suggest_sub_plane(raw: &str) -> Option<&'static str> {
    if let Some(&exact_ci) = KNOWN_SUB_PLANES
        .iter()
        .find(|&&candidate| candidate.eq_ignore_ascii_case(raw))
    {
        return Some(exact_ci);
    }

    match raw.to_ascii_lowercase().as_str() {
        "value" | "values" => Some("val"),
        "counters" => Some("counter"),
        "metadata" => Some("meta"),
        "port" => Some("ports"),
        "ip" | "ext_ip" => Some("external_ip"),
        "slope" | "oom" => Some("oom_slope"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sysinfo::args::{ResolvedFormat, RunMode};

    /// Constructs a [`ValidatedArgs`] with the given optional `--select` string.
    ///
    /// Accepts `select: Option<&str>`.
    /// Returns [`ValidatedArgs`].
    /// Cannot fail.
    fn args_with_select(select: Option<&str>) -> ValidatedArgs {
        ValidatedArgs {
            mode: RunMode::Snapshot,
            format: ResolvedFormat::Json,
            pretty: false,
            select: select.map(ToString::to_string),
            output_dir: None,
            sample: None,
            top: None,
            ports: false,
            firewall: false,
            external_ip: false,
            watch: None,
        }
    }

    /// Verifies Frank's BDD scenario (`hw:local:L2:power:*` selects only power without process
    /// visibility, and `L3` fails with `invalid_selector` before hardware reads).
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn frank_power_selection_and_l3_rejection() {
        let plan = compile_local(&args_with_select(Some("hw:local:L2:power:*")))
            .expect("power selector compiles");
        assert!(plan.is_filtered());
        assert!(plan.matches_local_host());
        assert!(plan.disabled_leaves().is_empty());

        let mask = plan.family_mask();
        assert!(mask.power);
        assert!(mask.gpu_sleep_check);
        assert!(!mask.host);
        assert!(!mask.cpu);
        assert!(!mask.memory);
        assert!(!mask.gpu);
        assert!(!mask.disk);
        assert!(!mask.net);
        assert!(!mask.rdma);
        assert!(!mask.temp);
        assert!(!mask.fan);
        assert!(!mask.battery);

        assert!(plan.matches_metric("local", "L2", "power", "local", "rapl0", "val"));
        assert!(!plan.matches_metric("local", "L2", "proc", "local", "agg", "val"));
        assert!(!plan.matches_metric("local", "L2", "gpu", "local", "gpu0", "val"));

        let l3_err = compile_local(&args_with_select(Some("hw:local:L3:power:*")))
            .expect_err("explicit L3 must fail");
        assert_eq!(l3_err.code, "invalid_selector");
        assert_eq!(l3_err.span, Some((9, 11)));
    }

    /// Verifies wildcards never match `L3` even with `hw:*:*:*:*:*:*`.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn wildcards_never_include_l3() {
        let plan = compile_local(&args_with_select(Some("hw:*:*:*:*:*:*")))
            .expect("all-wildcard selector compiles");
        assert!(!plan.matches_metric("local", "L3", "host", "local", "agg", "val"));
        assert!(!plan.matches_metric("local", "L3", "power", "local", "agg", "val"));
        assert!(plan.matches_metric("local", "L2", "power", "local", "agg", "val"));
        // Wildcards must NOT activate or emit disabled opt-in leaves.
        assert!(plan.disabled_leaves().is_empty());
    }

    /// Verifies selector limits: 32 vs 33 globs, 4096 vs 4097 bytes, 128 vs 129 segment bytes.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn selector_size_and_count_limits() {
        let globs_32 = vec!["hw:local:L2:cpu:*"; 32].join(",");
        assert!(compile_local(&args_with_select(Some(&globs_32))).is_ok());

        let globs_33 = vec!["hw:local:L2:cpu:*"; 33].join(",");
        let err_33 =
            compile_local(&args_with_select(Some(&globs_33))).expect_err("33 globs must fail");
        assert_eq!(err_33.code, "invalid_selector");

        // 128-byte entity segment succeeds; 129-byte entity segment fails.
        let seg_128 = "a".repeat(128);
        let ok_seg = format!("hw:local:L2:cpu:local:{seg_128}:val");
        assert!(compile_local(&args_with_select(Some(&ok_seg))).is_ok());

        let seg_129 = "a".repeat(129);
        let bad_seg = format!("hw:local:L2:cpu:local:{seg_129}:val");
        let err_seg = compile_local(&args_with_select(Some(&bad_seg)))
            .expect_err("129-byte segment must fail");
        assert_eq!(err_seg.code, "invalid_selector");

        // Build a valid selector list of exact 4096 bytes vs 4097 bytes.
        // Each glob has 128-byte entity + 26 overhead = 154 bytes; 26 globs = 26*154 + 25 = 4029 bytes.
        let mut parts: Vec<String> = (0..26)
            .map(|i| format!("hw:local:L2:cpu:local:{:02}{}:val", i, "x".repeat(126)))
            .collect();
        // Remaining bytes needed for 4096 = 4096 - 4029 - 1 (comma) = 66 bytes total for 27th glob.
        // Prefix "hw:local:L2:cpu:local:" (22) + suffix ":val" (4) = 26 -> entity len 40 -> total 66.
        parts.push(format!("hw:local:L2:cpu:local:{}:val", "y".repeat(40)));
        let exact_4096 = parts.join(",");
        assert_eq!(exact_4096.len(), MAX_SELECT_BYTES);
        assert!(compile_local(&args_with_select(Some(&exact_4096))).is_ok());

        let over_4097 = format!("{exact_4096}z");
        assert_eq!(over_4097.len(), MAX_SELECT_BYTES + 1);
        let err_4097 = compile_local(&args_with_select(Some(&over_4097)))
            .expect_err("4097-byte select must fail");
        assert_eq!(err_4097.code, "invalid_selector");
    }

    /// Verifies canonical UTF-8 percent-encoding preserves ASCII case and unreserved punctuation.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn encode_segment_utf8_and_case() {
        assert_eq!(encode_segment("Gpu-0_Core.1"), "Gpu-0_Core.1");
        assert_eq!(encode_segment("/mnt/data 1"), "%2Fmnt%2Fdata%201");
        assert_eq!(encode_segment("café"), "caf%C3%A9");
        assert_eq!(encode_segment("a:b,c*d"), "a%3Ab%2Cc%2Ad");
    }

    /// Verifies rejection of `user:`, escaped separator aliases, partial wildcards, empty segments,
    /// unknown nouns, Slice 4 reserved nouns, and unsupported registry combinations.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn selector_grammar_rejections() {
        let invalid_cases = [
            "",
            ",hw:local:L2:cpu:*",
            "hw:local:L2:cpu:*,",
            "hw:local:L2:cpu:*,,hw:local:L2:mem:*",
            "user:local:host:local:key",
            "other:local:L2:cpu:*",
            "hw:local:L2:cpu",
            "hw:local:L2:cpu:local:agg:val:extra",
            "hw::L2:cpu:local",
            "hw:local:L3:*:*",
            "hw:local:L9:cpu:*",
            "hw:local:L2:pow*:*",
            "hw:local:L2:cpu:loc*l",
            "hw:local:L2:cpu:local:foo%3abar:val",
            "hw:local:L2:cpu:local:foo%3Abar:val",
            "hw:local:L2:cpu:local:foo%2cbar:val",
            "hw:local:L2:cpu:local:foo%2Cbar:val",
            "hw:local:L2:cpu:local:foo%2abar:val",
            "hw:local:L2:cpu:local:foo%2Abar:val",
            "hw:local:L2:cpu:local:bad%2:val",
            "hw:local:L2:cpu:local:bad%ZZ:val",
            "hw:local:L2:disk:local:%2f:val",
            "hw:local:L2:disk:local:caf%c3%a9:val",
            "hw:local:L2:guest:*",
            "hw:local:L2:inference:*",
            "hw:local:L2:memory:*",
            "hw:local:L0:temp:*",
            "hw:local:L2:power:local:*:counter",
            "hw:local:L1:proc:*",
        ];

        for raw in invalid_cases {
            let Err(err) = compile_local(&args_with_select(Some(raw))) else {
                panic!("expected error for selector {raw:?}");
            };
            assert_eq!(err.code, "invalid_selector", "for selector {raw:?}");
            assert!(err.span.is_some(), "expected span for selector {raw:?}");
        }

        // Verify did_you_mean suggestion for common alias "memory" -> "mem".
        let suggestion_err = compile_local(&args_with_select(Some("hw:local:L2:memory:*")))
            .expect_err("memory noun should fail");
        assert_eq!(suggestion_err.did_you_mean.as_deref(), Some("mem"));

        // Valid uppercase percent-encoded non-separator characters (like %2F for '/') must succeed,
        // while lowercase %2f is rejected with invalid_selector and exact byte span.
        let lower_err = compile_local(&args_with_select(Some("hw:local:L2:disk:local:%2f:val")))
            .expect_err("lowercase %2f escape must be rejected");
        assert_eq!(lower_err.code, "invalid_selector");
        assert_eq!(lower_err.span, Some((23, 26)));

        let mount_plan = compile_local(&args_with_select(Some("hw:local:L2:disk:local:%2F:val")))
            .expect("uppercase percent-encoded slash should succeed");
        assert!(mount_plan.matches_metric("local", "L2", "disk", "local", "%2F", "val"));
        assert!(!mount_plan.matches_metric("local", "L2", "disk", "local", "%2Fhome", "val"));

        let utf8_plan = compile_local(&args_with_select(Some(
            "hw:local:L2:disk:local:caf%C3%A9:val",
        )))
        .expect("uppercase UTF-8 percent escape should succeed");
        assert!(utf8_plan.matches_metric("local", "L2", "disk", "local", "caf%C3%A9", "val"));
    }

    /// Verifies disabled opt-in leaves record `excluded_by_select` without enabling probes,
    /// and dependency closure keeps hidden dependencies out of visible metric projection.
    ///
    /// Accepts no arguments.
    /// Returns nothing; panics if any assertion fails.
    /// Cannot fail outside assertion failures.
    #[test]
    fn disabled_leaves_and_dependency_closure() {
        // Explicit proc selector -> disabled leaf recorded, empty family mask.
        let proc_plan = compile_local(&args_with_select(Some("hw:local:L2:proc:*")))
            .expect("proc selector compiles as disabled leaf");
        assert_eq!(proc_plan.family_mask(), FamilyMask::empty());
        assert_eq!(
            proc_plan.disabled_leaves(),
            &[DisabledLeaf {
                layer: "L2",
                noun: "proc",
                sub_plane: "val",
            }]
        );
        assert!(!proc_plan.matches_metric("local", "L2", "proc", "local", "agg", "val"));

        // Explicit net posture selectors (7 segments) -> disabled leaves recorded, net probe NOT enabled.
        let ports_plan = compile_local(&args_with_select(Some("hw:local:L2:net:*:*:ports")))
            .expect("ports selector compiles as disabled leaf");
        assert_eq!(ports_plan.family_mask(), FamilyMask::empty());
        assert_eq!(
            ports_plan.disabled_leaves(),
            &[DisabledLeaf {
                layer: "L2",
                noun: "net",
                sub_plane: "ports",
            }]
        );

        let posture_plan = compile_local(&args_with_select(Some(
            "hw:local:L2:net:*:*:firewall,hw:local:L2:net:*:*:external_ip",
        )))
        .expect("firewall and external_ip selectors compile as disabled leaves");
        assert_eq!(posture_plan.family_mask(), FamilyMask::empty());
        assert_eq!(
            posture_plan.disabled_leaves(),
            &[
                DisabledLeaf {
                    layer: "L2",
                    noun: "net",
                    sub_plane: "external_ip",
                },
                DisabledLeaf {
                    layer: "L2",
                    noun: "net",
                    sub_plane: "firewall",
                },
            ]
        );

        // Temperature pulls temp + gpu_sleep_check without enabling gpu or proc projection.
        let temp_plan = compile_local(&args_with_select(Some("hw:local:L2:temp:*")))
            .expect("temp selector compiles");
        let temp_mask = temp_plan.family_mask();
        assert!(temp_mask.temp);
        assert!(temp_mask.gpu_sleep_check);
        assert!(!temp_mask.gpu);
        assert!(!temp_mask.cpu);
        assert!(temp_plan.matches_metric("local", "L2", "temp", "local", "cpu0", "val"));
        assert!(!temp_plan.matches_metric("local", "L2", "gpu", "local", "gpu0", "val"));

        // Fan pulls fan + gpu_sleep_check without enabling gpu projection.
        let fan_plan = compile_local(&args_with_select(Some("hw:local:L2:fan:*")))
            .expect("fan selector compiles");
        assert!(fan_plan.family_mask().fan);
        assert!(fan_plan.family_mask().gpu_sleep_check);
        assert!(!fan_plan.family_mask().gpu);

        // Net pulls net + rdma without enabling disabled opt-in posture leaves.
        let net_plan = compile_local(&args_with_select(Some("hw:local:L2:net:*")))
            .expect("net selector compiles");
        assert!(net_plan.family_mask().net);
        assert!(net_plan.family_mask().rdma);
        assert!(net_plan.disabled_leaves().is_empty());

        // L4 oom_slope (7 segments) pulls memory probe without projecting L2 mem readings.
        let slope_plan = compile_local(&args_with_select(Some("hw:local:L4:mem:*:*:oom_slope")))
            .expect("oom_slope selector compiles");
        assert!(slope_plan.family_mask().memory);
        assert!(!slope_plan.family_mask().cpu);
        assert!(slope_plan.matches_metric("local", "L4", "mem", "local", "agg", "oom_slope"));
        assert!(!slope_plan.matches_metric("local", "L2", "mem", "local", "agg", "val"));

        // L4 health/alert status pulls host only.
        let health_plan = compile_local(&args_with_select(Some("hw:local:L4:health:*")))
            .expect("health selector compiles");
        assert!(health_plan.family_mask().host);
        assert!(!health_plan.family_mask().memory);

        // 6-segment selector expands trailing sub_plane to wildcard while filtering entity.
        let entity_plan = compile_local(&args_with_select(Some("hw:local:L2:power:local:rapl0")))
            .expect("6-segment entity selector compiles");
        assert!(entity_plan.matches_metric("local", "L2", "power", "local", "rapl0", "val"));
        assert!(!entity_plan.matches_metric("local", "L2", "power", "local", "rapl1", "val"));

        // Host or fleet mismatch yields empty FamilyMask and matches_local_host = false.
        let remote_plan = compile_local(&args_with_select(Some("hw:local:L2:power:otherbox")))
            .expect("remote host selector compiles");
        assert!(!remote_plan.matches_local_host());
        assert_eq!(remote_plan.family_mask(), FamilyMask::empty());

        let other_fleet_plan =
            compile_local(&args_with_select(Some("hw:otherfleet:L2:power:local")))
                .expect("other fleet selector compiles");
        assert!(!other_fleet_plan.matches_local_host());
        assert_eq!(other_fleet_plan.family_mask(), FamilyMask::empty());
    }

    /// Verifies Wave 4 rule dependency closure: rule inputs join `FamilyMask` without leaking
    /// into `--select` stdout projection and without widening disabled opt-in capabilities.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn rule_dependency_closure_hides_inputs_and_never_widens_capabilities() {
        use crate::sysinfo::config::{RuleConfig, RuleKind, RuleOp};
        use crate::sysinfo::rules::compile_rules;

        let rules = compile_rules(&[
            RuleConfig {
                id: "hot-temp".to_string(),
                name: "Temp hot".to_string(),
                select: "hw:*:L2:temp:*:*:val".to_string(),
                field: "temp_c".to_string(),
                kind: RuleKind::Threshold,
                op: RuleOp::Gt,
                value: serde_json::json!(85.0),
                unit: "C".to_string(),
                immediate: Some(true),
                for_duration: None,
                cooldown: None,
                max_gap: None,
            },
            RuleConfig {
                id: "optin-proc".to_string(),
                name: "Proc rule".to_string(),
                select: "hw:*:L2:proc:*:*:val".to_string(),
                field: "rss_bytes".to_string(),
                kind: RuleKind::Threshold,
                op: RuleOp::Gt,
                value: serde_json::json!(1024.0),
                unit: "bytes".to_string(),
                immediate: Some(true),
                for_duration: None,
                cooldown: None,
                max_gap: None,
            },
        ])
        .expect("rules compile");

        let plan = compile(&args_with_select(Some("hw:local:L2:cpu:*")), &rules)
            .expect("plan compiles with rules");
        let mask = plan.family_mask();
        // Selected cpu + hidden rule temp + gpu_sleep_check are enabled...
        assert!(mask.cpu);
        assert!(mask.temp);
        assert!(mask.gpu_sleep_check);
        // ...while disabled opt-in proc capability is NEVER widened by rule config!
        assert!(mask.top_processes.is_none());
        // Visible projection exposes cpu ONLY (hidden temp stays hidden!).
        assert!(plan.matches_metric("local", "L2", "cpu", "local", "agg", "val"));
        assert!(!plan.matches_metric("local", "L2", "temp", "local", "cpu0", "val"));
        // Internal rule evaluation view can read hidden temp without widening proc.
        let eval_plan = plan.for_rule_evaluation();
        assert!(eval_plan.matches_metric("local", "L2", "temp", "local", "cpu0", "val"));
        assert!(!eval_plan.matches_metric("local", "L2", "proc", "local", "p1", "val"));
    }
}
