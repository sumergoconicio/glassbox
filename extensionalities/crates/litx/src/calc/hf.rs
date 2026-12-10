//! Module: glassbox-cli Hugging Face metadata adapter.
//! File: calc/hf.rs.
//! Responsibility: Resolve Hugging Face repository metadata, config, README frontmatter, and bounded GGUF headers under a strict 4 MiB security-hardened budget.

use glassbox_calc::RawFileEntry;
use glassbox_calc::variants::select_primary_gguf_shard_one;
use glassbox_inspect::models::{GgufGeometryRead, GgufReadMode, GgufScanCoverage};
use reqwest::StatusCode;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::header::{
    ACCEPT_ENCODING, AUTHORIZATION, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, HeaderMap,
    HeaderValue, LOCATION, RANGE, USER_AGENT,
};
use serde::Deserialize;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use std::collections::BTreeSet;
use std::fmt;
use std::io::Cursor;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};
use url::Url;

/// Maximum cumulative accepted HTTP response bytes allowed across one Hugging Face invocation (4 MiB).
pub const HF_MAX_TOTAL_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum cumulative HTTP requests (including redirect hops, 404s, and errors) per Hugging Face invocation.
pub const HF_MAX_TOTAL_REQUESTS: usize = 12;
/// Maximum optional `*.safetensors.index.json` files attempted per Hugging Face invocation.
pub const HF_MAX_INDEX_FETCHES: usize = 4;
/// Default aggregate wall-clock deadline across all HTTP requests in one Hugging Face invocation (20 s).
pub const HF_DEFAULT_TOTAL_TIMEOUT_SECS: u64 = 20;
/// Maximum bytes read from `README.md` when inspecting YAML frontmatter for `base_model` (64 KiB).
pub const HF_README_MAX_BYTES: u64 = 64 * 1024;
/// Initial HTTP `Range` prefix length for remote GGUF header inspection (256 KiB).
pub const HF_GGUF_INITIAL_RANGE_BYTES: u64 = 256 * 1024;
/// Maximum HTTP `Range` retry length for remote GGUF header inspection (2 MiB).
pub const HF_GGUF_RETRY_MAX_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum number of manual HTTP redirect hops permitted per request.
pub const HF_MAX_REDIRECTS: usize = 3;
/// Maximum unique shard entries accepted from one remote `*.safetensors.index.json` `weight_map`.
const HF_SAFETENSORS_INDEX_MAX_SHARDS: usize = 4_096;
/// Maximum cumulative UTF-8 bytes retained across unique shard paths in one remote index file.
const HF_SAFETENSORS_INDEX_MAX_RETAINED_BYTES: usize = 128 * 1024;
/// Default Hugging Face Hub origin.
const HF_DEFAULT_ORIGIN: &str = "https://huggingface.co";
/// User-Agent header sent on Hugging Face metadata requests.
const HF_USER_AGENT: &str = "glassbox-calc/0.1";

/// Typed I/O and validation error returned by calculator network and target adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CalcIoError {
    /// Stable content-free machine error code.
    pub code: &'static str,
    /// Plain-English user-facing diagnostic free of raw URLs, tokens, or response bodies.
    pub message: String,
    /// Process exit code (`1` for invalid usage/arguments, `2` for remote/target data failures).
    pub exit_code: i32,
}

impl CalcIoError {
    /// Constructs a CLI usage or input-syntax error mapped to exit code `1`.
    ///
    /// Accepts a static machine `code` and a plain-English `message`. Returns a [`CalcIoError`]
    /// with `exit_code == 1`. Performs no I/O and cannot fail.
    pub fn usage(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 1,
        }
    }

    /// Constructs a target availability, security, or metadata error mapped to exit code `2`.
    ///
    /// Accepts a static machine `code` and a plain-English `message`. Returns a [`CalcIoError`]
    /// with `exit_code == 2`. Performs no I/O and cannot fail.
    pub fn target(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 2,
        }
    }
}

impl fmt::Display for CalcIoError {
    /// Formats the plain-English diagnostic message of this [`CalcIoError`].
    ///
    /// Accepts `&self` and a formatter `f`. Returns `fmt::Result`. Cannot fail on valid streams.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CalcIoError {}

/// Transport, timeout, authentication, and invocation-budget configuration for Hugging Face metadata fetches.
#[derive(Clone, PartialEq, Eq)]
pub struct HfClientConfig {
    /// Optional base origin override used strictly for local loopback testing (for example `http://127.0.0.1:8080`).
    pub origin_override: Option<String>,
    /// Permits loopback HTTP/HTTPS origins and loopback DNS resolution strictly in test harnesses.
    pub allow_loopback_for_tests: bool,
    /// Optional Hugging Face Bearer token sent ONLY to primary `huggingface.co` (or test origin).
    pub hf_token: Option<String>,
    /// Cumulative byte budget shared across all requests in one invocation (default `4 MiB`).
    pub max_total_bytes: u64,
    /// Cumulative HTTP request cap (counting every send including redirect hops and 404s; default `12`).
    pub max_total_requests: usize,
    /// Aggregate wall-clock deadline across the entire Hugging Face invocation (default `20 s`).
    pub total_timeout: Duration,
    /// TCP/TLS connection timeout in seconds (default `5`).
    pub connect_timeout_secs: u64,
    /// Per-request HTTP read timeout in seconds (default `10`).
    pub read_timeout_secs: u64,
}

impl fmt::Debug for HfClientConfig {
    /// Formats [`HfClientConfig`] while redacting any configured `hf_token`.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result` without exposing secret token
    /// contents. Fails only if the underlying formatter fails.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfClientConfig")
            .field("origin_override", &self.origin_override)
            .field("allow_loopback_for_tests", &self.allow_loopback_for_tests)
            .field("hf_token", &self.hf_token.as_ref().map(|_| "[REDACTED]"))
            .field("max_total_bytes", &self.max_total_bytes)
            .field("max_total_requests", &self.max_total_requests)
            .field("total_timeout", &self.total_timeout)
            .field("connect_timeout_secs", &self.connect_timeout_secs)
            .field("read_timeout_secs", &self.read_timeout_secs)
            .finish()
    }
}

impl Default for HfClientConfig {
    /// Creates the default production [`HfClientConfig`] (`4 MiB` cap, `12` requests, `20 s` total deadline, `5 s` connect, `10 s` read).
    ///
    /// Accepts no arguments. Returns a locked-down config with `origin_override: None`,
    /// `allow_loopback_for_tests: false`, and `hf_token: None`. Performs no I/O and cannot fail.
    fn default() -> Self {
        Self {
            origin_override: None,
            allow_loopback_for_tests: false,
            hf_token: None,
            max_total_bytes: HF_MAX_TOTAL_BYTES,
            max_total_requests: HF_MAX_TOTAL_REQUESTS,
            total_timeout: Duration::from_secs(HF_DEFAULT_TOTAL_TIMEOUT_SECS),
            connect_timeout_secs: 5,
            read_timeout_secs: 10,
        }
    }
}

impl HfClientConfig {
    /// Creates a production [`HfClientConfig`] loading an optional token from `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`.
    ///
    /// Accepts no arguments. Checks `HF_TOKEN` first and falls back to `HUGGING_FACE_HUB_TOKEN`,
    /// ignoring empty or whitespace-only values. Returns [`HfClientConfig`]. Cannot fail.
    pub fn from_env() -> Self {
        let token = std::env::var("HF_TOKEN")
            .ok()
            .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        Self {
            hf_token: token,
            ..Self::default()
        }
    }
}

/// One observed repository file entry reported by the Hugging Face Hub API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRepoFile {
    /// Repository-relative file path (for example `"model-Q4_K_M.gguf"`).
    pub path: String,
    /// Exact file size in bytes (`0` when not reported by the Hub API).
    pub bytes: u64,
}

/// Explicit Safetensors shard membership parsed from a repository `*.safetensors.index.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfSafetensorsIndexGroup {
    /// Repository-relative path of the parsed `*.safetensors.index.json` file.
    pub index_path: String,
    /// Repository-relative parent directory of `index_path` (`""` for repository root).
    pub parent_dir: String,
    /// Sorted unique repository-relative shard paths declared in `"weight_map"`.
    pub declared_shards: Vec<String>,
}

/// Discovered `*.safetensors.index.json` that could not be fetched or parsed within invocation limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfUnresolvedSafetensorsIndex {
    /// Repository-relative path of the unresolved `*.safetensors.index.json` file.
    pub index_path: String,
    /// Repository-relative parent directory of `index_path` (`""` for repository root).
    pub parent_dir: String,
    /// Short factual reason why the index could not be resolved.
    pub reason: String,
}

/// Complete metadata bundle fetched from a Hugging Face model repository within the invocation budget.
#[derive(Debug, Clone, PartialEq)]
pub struct HfMetadataBundle {
    /// Canonical `org/repo` identifier.
    pub repo_id: String,
    /// Commit SHA revision reported by `/api/models/<repo>`, when available.
    pub revision: Option<String>,
    /// Observed repository file list and byte sizes.
    pub files: Vec<HfRepoFile>,
    /// Raw `config.json` bytes from the target repo or its 1-hop `base_model`, when available.
    pub config_json: Option<Vec<u8>>,
    /// True only when `config_json` was fetched from a 1-hop `base_model` repository rather than the target repository itself.
    pub config_from_base_model: bool,
    /// Raw `tokenizer_config.json` bytes when present and within remaining budget.
    pub tokenizer_config_json: Option<Vec<u8>>,
    /// Extracted YAML frontmatter from `README.md` (`<= 64 KiB`), when fetched.
    pub readme_frontmatter: Option<String>,
    /// Parsed GGUF geometry from bounded HTTP `Range` prefix fallback, when used.
    pub gguf_prefix: Option<GgufGeometryRead>,
    /// Repository-relative path of the representative GGUF whose header prefix was fetched, if any.
    pub gguf_prefix_path: Option<String>,
    /// Resolved Safetensors shard groups parsed from root and nested `*.safetensors.index.json` files.
    pub safetensors_index_groups: Vec<HfSafetensorsIndexGroup>,
    /// Root or nested `*.safetensors.index.json` entries that could not be fetched or parsed within budget.
    pub unresolved_safetensors_indexes: Vec<HfUnresolvedSafetensorsIndex>,
    /// Total accepted response bytes charged against the invocation budget.
    pub bytes_fetched: u64,
    /// Non-fatal factual warnings recorded during metadata resolution.
    pub warnings: Vec<String>,
}

/// Unified byte, HTTP-request, and wall-clock deadline budget shared across one Hugging Face invocation.
#[derive(Debug, Clone)]
struct InvocationBudget {
    max_bytes: u64,
    consumed_bytes: u64,
    max_requests: usize,
    sent_requests: usize,
    deadline: Instant,
}

impl InvocationBudget {
    /// Initializes a fresh [`InvocationBudget`] with byte, request-count, and wall-clock limits.
    ///
    /// Accepts `max_bytes`, `max_requests`, and `total_timeout`. Returns an [`InvocationBudget`]
    /// starting at `0` bytes consumed, `0` requests sent, and deadline `Instant::now() + total_timeout`.
    /// Cannot fail.
    fn new(max_bytes: u64, max_requests: usize, total_timeout: Duration) -> Self {
        let now = Instant::now();
        let deadline = now.checked_add(total_timeout).unwrap_or(now);
        Self {
            max_bytes,
            consumed_bytes: 0,
            max_requests,
            sent_requests: 0,
            deadline,
        }
    }

    /// Returns the number of unreserved bytes remaining in the invocation budget.
    ///
    /// Accepts `&self`. Returns remaining bytes as `u64`. Cannot fail.
    fn remaining_bytes(&self) -> u64 {
        self.max_bytes.saturating_sub(self.consumed_bytes)
    }

    /// Returns the total number of bytes reserved/consumed so far.
    ///
    /// Accepts `&self`. Returns consumed bytes as `u64`. Cannot fail.
    fn consumed_bytes(&self) -> u64 {
        self.consumed_bytes
    }

    /// Returns the number of HTTP request sends remaining in the invocation budget.
    ///
    /// Accepts `&self`. Returns remaining request slots as `usize`. Cannot fail.
    fn remaining_requests(&self) -> usize {
        self.max_requests.saturating_sub(self.sent_requests)
    }

    /// Reports whether the aggregate wall-clock deadline has already elapsed.
    ///
    /// Accepts `&self`. Returns `true` when `Instant::now() >= self.deadline`, else `false`.
    /// Cannot fail.
    fn is_expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    /// Returns the non-zero wall-clock [`Duration`] remaining before the invocation deadline.
    ///
    /// Accepts `&self`. Returns `Ok(remaining)` when time remains, or `Err(CalcIoError)` with code
    /// `"hf_timeout_exceeded"` once the aggregate deadline has expired.
    fn remaining_time(&self) -> Result<Duration, CalcIoError> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| {
                CalcIoError::target(
                    "hf_timeout_exceeded",
                    "Hugging Face metadata lookup exceeded the aggregate time limit.",
                )
            })
    }

    /// Consumes one HTTP request slot BEFORE initiating any outbound HTTP send (including redirects and 404s).
    ///
    /// Accepts `&mut self`. Returns `Ok(())` when a request slot was available, or
    /// `Err(CalcIoError)` with code `"hf_request_budget_exceeded"` if `max_requests` was reached.
    fn consume_request(&mut self) -> Result<(), CalcIoError> {
        if self.sent_requests >= self.max_requests {
            return Err(CalcIoError::target(
                "hf_request_budget_exceeded",
                "Hugging Face metadata lookup exceeded the maximum request limit.",
            ));
        }
        self.sent_requests += 1;
        Ok(())
    }

    /// Reserves `bytes` against the shared budget BEFORE any response body chunks are polled.
    ///
    /// Accepts `&mut self` and declared response byte count `bytes`. Commits the reservation
    /// immediately so consumed bytes remain charged even on mid-stream read errors. Returns
    /// `Ok(())` on success or [`CalcIoError`] (`hf_budget_exceeded`) if the cap would be exceeded.
    fn reserve_bytes(&mut self, bytes: u64) -> Result<(), CalcIoError> {
        let next = self.consumed_bytes.checked_add(bytes).ok_or_else(|| {
            CalcIoError::target(
                "hf_budget_exceeded",
                "Hugging Face metadata exceeded the 4 MiB download safety limit.",
            )
        })?;
        if next > self.max_bytes {
            return Err(CalcIoError::target(
                "hf_budget_exceeded",
                "Hugging Face metadata exceeded the 4 MiB download safety limit.",
            ));
        }
        self.consumed_bytes = next;
        Ok(())
    }
}

/// Expected HTTP status contract for one bounded GET operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedStatus {
    /// Require HTTP `200 OK` with explicit `Content-Length`.
    Ok200Only,
    /// Accept HTTP `200 OK` (with `Content-Length`) or treat `404` as [`FetchOutcome::NotFound`].
    Ok200Or404,
    /// Require HTTP `206 Partial Content` with valid `Content-Range` (drop `200` before polling).
    Partial206Only,
    /// Accept `206 Partial Content`, bounded `200 OK`, or `404` (used for `<= 64 KiB` README).
    ReadmePrefixOr404,
}

/// Structured parameters for one bounded Hugging Face HTTP GET call.
struct GetRequestSpec<'a> {
    url: &'a str,
    range_req: Option<(u64, u64)>,
    expected: ExpectedStatus,
    max_single_bytes: Option<u64>,
}

/// Result of one bounded Hugging Face HTTP GET call.
enum FetchOutcome {
    /// Accepted and streamed response payload along with optional authoritative total object length.
    Body {
        bytes: Vec<u8>,
        total_object_len: Option<u64>,
    },
    /// Resource returned HTTP `404 Not Found` (only returned when permitted by [`ExpectedStatus`]).
    NotFound,
}

/// Partial JSON schema for `GET /api/models/<repo>` LFS file size entries.
#[derive(Debug, Deserialize)]
struct HfApiLfs {
    size: Option<u64>,
}

/// Partial JSON schema for `GET /api/models/<repo>` sibling file entries.
#[derive(Debug, Deserialize)]
struct HfApiSibling {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<HfApiLfs>,
}

/// Partial JSON schema for `GET /api/models/<repo>`.
#[derive(Debug, Deserialize)]
struct HfApiModelResponse {
    sha: Option<String>,
    #[serde(default)]
    siblings: Vec<HfApiSibling>,
    #[serde(rename = "cardData")]
    card_data: Option<serde_json::Value>,
}

/// Parses and validates a Hugging Face model repository URL or bare `org/repo` identifier.
///
/// Accepts `https://huggingface.co/org/repo`, `https://huggingface.co/org/repo/tree/<rev>`,
/// `https://huggingface.co/org/repo/blob/<rev>/<file>`, `https://huggingface.co/org/repo/resolve/<rev>/<file>`,
/// or a bare `org/repo` pair. Enforces two clean segments matching `[A-Za-z0-9._-]+` without `..`,
/// userinfo, non-443 ports, or query injection. Returns the canonical `"org/repo"` string or a
/// usage [`CalcIoError`]. Performs no I/O.
pub fn parse_hf_repo_id(target: &str) -> Result<String, CalcIoError> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(CalcIoError::usage(
            "invalid_hf_target",
            "Target model repository cannot be empty.",
        ));
    }

    if trimmed.contains("://") {
        let parsed = Url::parse(trimmed).map_err(|_| {
            CalcIoError::usage(
                "invalid_hf_target",
                "Invalid Hugging Face URL. Expected https://huggingface.co/<org>/<model> or <org>/<model>.",
            )
        })?;
        if parsed.scheme() != "https" {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Only HTTPS Hugging Face URLs are supported (https://huggingface.co/<org>/<model>).",
            ));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Hugging Face URLs must not contain embedded credentials.",
            ));
        }
        if parsed.port_or_known_default() != Some(443) {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Hugging Face URLs must use standard HTTPS port 443.",
            ));
        }
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Hugging Face repository URLs must not contain query parameters or fragments.",
            ));
        }
        let host = parsed.host_str().map(normalize_host).unwrap_or_default();
        if host != "huggingface.co" && host != "www.huggingface.co" {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Unsupported host. Expected a huggingface.co model repository URL or <org>/<model>.",
            ));
        }
        let segments: Vec<&str> = parsed
            .path_segments()
            .map(|iter| iter.filter(|seg| !seg.is_empty()).collect())
            .unwrap_or_default();
        if segments.len() < 2 {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Hugging Face URL must include both organization and model name (https://huggingface.co/<org>/<model>).",
            ));
        }
        if segments[0].eq_ignore_ascii_case("datasets")
            || segments[0].eq_ignore_ascii_case("spaces")
        {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Only Hugging Face model repositories are supported (not datasets or spaces).",
            ));
        }
        if segments.len() > 2 && !matches!(segments[2], "tree" | "blob" | "resolve") {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Unsupported Hugging Face repository path. Expected /<org>/<model>, /tree/..., or /blob/....",
            ));
        }
        validate_repo_segments(segments[0], segments[1])
    } else {
        if trimmed.contains('?') || trimmed.contains('#') || trimmed.contains('\\') {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Invalid Hugging Face repository ID. Expected <org>/<model> without query strings.",
            ));
        }
        let parts: Vec<&str> = trimmed.split('/').collect();
        if parts.len() != 2 {
            return Err(CalcIoError::usage(
                "invalid_hf_target",
                "Invalid Hugging Face repository ID. Expected <org>/<model> or https://huggingface.co/<org>/<model>.",
            ));
        }
        validate_repo_segments(parts[0], parts[1])
    }
}

/// Validates two Hugging Face repository path segments (`org` and `repo`).
///
/// Accepts `org` and `repo` string slices. Requires each segment to match `[A-Za-z0-9._-]+`,
/// contain no `..`, and stay within 128 bytes. Returns `Ok("org/repo")` or a usage [`CalcIoError`].
/// Performs no I/O.
fn validate_repo_segments(org: &str, repo: &str) -> Result<String, CalcIoError> {
    if !is_valid_hf_segment(org) || !is_valid_hf_segment(repo) {
        return Err(CalcIoError::usage(
            "invalid_hf_target",
            "Invalid Hugging Face repository ID. Organization and model names must use letters, numbers, '.', '_', or '-' without '..'.",
        ));
    }
    Ok(format!("{org}/{repo}"))
}

/// Checks whether a single Hugging Face path segment contains only `[A-Za-z0-9._-]+` and no `..`.
///
/// Accepts `seg`. Returns `true` when valid, otherwise `false`. Performs no I/O and cannot fail.
fn is_valid_hf_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg.len() <= 128
        && seg != "."
        && seg != ".."
        && !seg.contains("..")
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Reports whether an [`IpAddr`] is globally routable (rejecting loopback, private, link-local, CGNAT, and ULA).
///
/// Accepts `ip: IpAddr`. Unwraps IPv4-mapped IPv6 addresses before checking IPv4 ranges.
/// Returns `true` strictly for public routable addresses, `false` otherwise. Performs no I/O and cannot fail.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

/// Checks whether an IPv4 address is globally routable.
///
/// Accepts `v4: Ipv4Addr`. Rejects loopback, RFC1918 private, link-local, CGNAT (`100.64.0.0/10`),
/// unspecified/this-network (`0.0.0.0/8`), broadcast, multicast, documentation, benchmarking,
/// IETF protocol assignments, and reserved (`240.0.0.0/4`) ranges. Returns `bool`. Cannot fail.
fn is_public_ipv4(v4: Ipv4Addr) -> bool {
    let oct = v4.octets();
    let is_cgnat = oct[0] == 100 && (oct[1] & 0b1100_0000) == 64;
    let is_this_network = oct[0] == 0;
    let is_benchmark = oct[0] == 198 && (oct[1] & 0xfe) == 18;
    let is_ietf_protocol = oct[0] == 192 && oct[1] == 0 && oct[2] == 0;
    let is_reserved = oct[0] >= 240;

    !(v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        || is_cgnat
        || is_this_network
        || is_benchmark
        || is_ietf_protocol
        || is_reserved)
}

/// Checks whether an IPv6 address is globally routable.
///
/// Accepts `v6: Ipv6Addr`. Unwraps IPv4-mapped addresses, and rejects loopback, unspecified,
/// multicast, ULA (`fc00::/7`), link-local (`fe80::/10`), deprecated site-local (`fec0::/10`),
/// documentation (`2001:db8::/32`), and NAT64 well-known prefix (`64:ff9b::/96`). Returns `bool`.
/// Cannot fail.
fn is_public_ipv6(v6: Ipv6Addr) -> bool {
    if let Some(v4) = v6.to_ipv4_mapped() {
        return is_public_ipv4(v4);
    }
    let segs = v6.segments();
    let is_ula = (segs[0] & 0xfe00) == 0xfc00;
    let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
    let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
    let is_documentation = segs[0] == 0x2001 && segs[1] == 0x0db8;
    let is_nat64_well_known = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2..6] == [0, 0, 0, 0];

    !(v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || is_ula
        || is_link_local
        || is_site_local
        || is_documentation
        || is_nat64_well_known)
}

/// Fetches bounded model metadata from Hugging Face using one shared byte budget and strict transport security.
///
/// Accepts a Hugging Face repository ID (or URL) `repo_id` and [`HfClientConfig`] `cfg`. Queries
/// `/api/models/<repo>`, revision-pinned `config.json`, optional `tokenizer_config.json`, and
/// (when `config.json` returns `404`) at most 1-hop `base_model` `config.json` from `cardData` or
/// `<= 64 KiB` `README.md` frontmatter, followed by a bounded HTTP `Range` GGUF header prefix
/// fallback (`256 KiB` + at most 1 retry up to `min(2 MiB, remaining_budget, object_len)`).
/// Returns [`HfMetadataBundle`] or a plain-English [`CalcIoError`] without leaking URLs or tokens.
pub async fn fetch_hf_metadata(
    repo_id: &str,
    cfg: &HfClientConfig,
) -> Result<HfMetadataBundle, CalcIoError> {
    let canonical_repo = parse_hf_repo_id(repo_id)?;
    let client = build_hf_client(cfg)?;
    let mut budget = InvocationBudget::new(
        cfg.max_total_bytes,
        cfg.max_total_requests,
        cfg.total_timeout,
    );
    let mut warnings = Vec::new();
    let base_origin = resolve_base_origin(cfg)?;

    let api_url =
        build_api_model_url(&base_origin, &canonical_repo, cfg.origin_override.is_none())?;
    let api_bytes = match send_bounded_get(
        &client,
        &mut budget,
        cfg,
        GetRequestSpec {
            url: api_url.as_str(),
            range_req: None,
            expected: ExpectedStatus::Ok200Only,
            max_single_bytes: None,
        },
    )
    .await?
    {
        FetchOutcome::Body { bytes, .. } => bytes,
        FetchOutcome::NotFound => {
            return Err(CalcIoError::target(
                "hf_not_found",
                "Hugging Face repository was not found. Check the repository ID and try again.",
            ));
        }
    };

    let api_resp: HfApiModelResponse = serde_json::from_slice(&api_bytes).map_err(|_| {
        CalcIoError::target(
            "hf_invalid_api_json",
            "Hugging Face returned unreadable repository metadata.",
        )
    })?;

    let revision = api_resp
        .sha
        .as_deref()
        .map(str::trim)
        .filter(|sha| is_valid_hf_segment(sha))
        .map(str::to_string);
    let pinned_rev = revision.as_deref().unwrap_or("main");

    let files: Vec<HfRepoFile> = api_resp
        .siblings
        .iter()
        .map(|sibling| HfRepoFile {
            path: sibling.rfilename.clone(),
            bytes: sibling
                .lfs
                .as_ref()
                .and_then(|lfs| lfs.size)
                .or(sibling.size)
                .unwrap_or(0),
        })
        .collect();

    // Step 1: Try revision-pinned config.json.
    let config_url = build_resolve_url(&base_origin, &canonical_repo, pinned_rev, "config.json")?;
    let mut config_json = match send_bounded_get(
        &client,
        &mut budget,
        cfg,
        GetRequestSpec {
            url: config_url.as_str(),
            range_req: None,
            expected: ExpectedStatus::Ok200Or404,
            max_single_bytes: None,
        },
    )
    .await?
    {
        FetchOutcome::Body { bytes, .. } => Some(bytes),
        FetchOutcome::NotFound => None,
    };

    let mut config_from_base_model = false;
    let mut readme_frontmatter = None;
    let mut gguf_prefix = None;
    let mut gguf_prefix_path = None;

    // Step 2: GGUF-only fallback when config.json returned 404.
    if config_json.is_none() {
        let mut base_model_repo = api_resp
            .card_data
            .as_ref()
            .and_then(extract_single_base_model_from_card_data)
            .filter(|base| !base.eq_ignore_ascii_case(&canonical_repo));

        if base_model_repo.is_none()
            && budget.remaining_bytes() > 0
            && budget.remaining_requests() > 0
            && !budget.is_expired()
        {
            let readme_path = find_repo_file_case_insensitive(&files, "README.md");
            if readme_path.is_some() || files.is_empty() {
                let target_readme = readme_path.map_or("README.md", |f| f.path.as_str());
                let known_size = readme_path.map_or(0, |f| f.bytes);
                if let Ok(readme_url) =
                    build_resolve_url(&base_origin, &canonical_repo, pinned_rev, target_readme)
                {
                    let readme_cap = HF_README_MAX_BYTES.min(budget.remaining_bytes());
                    let range_req = if known_size > 0 && known_size <= readme_cap {
                        None
                    } else if readme_cap > 0 {
                        Some((0, readme_cap - 1))
                    } else {
                        None
                    };
                    match send_bounded_get(
                        &client,
                        &mut budget,
                        cfg,
                        GetRequestSpec {
                            url: readme_url.as_str(),
                            range_req,
                            expected: ExpectedStatus::ReadmePrefixOr404,
                            max_single_bytes: Some(HF_README_MAX_BYTES),
                        },
                    )
                    .await
                    {
                        Ok(FetchOutcome::Body { bytes, .. }) => {
                            if let Some(yaml) = extract_readme_frontmatter(&bytes) {
                                base_model_repo = extract_single_base_model_from_yaml(&yaml)
                                    .filter(|base| !base.eq_ignore_ascii_case(&canonical_repo));
                                readme_frontmatter = Some(yaml);
                            }
                        }
                        Ok(FetchOutcome::NotFound) => {}
                        Err(err) if is_security_policy_error(&err) => return Err(err),
                        Err(err) if err.code == "hf_budget_exceeded" => {
                            warnings.push(
                                "Skipped README.md frontmatter inspection because metadata budget was nearly full."
                                    .to_string(),
                            );
                        }
                        Err(_) => {
                            warnings.push(
                                "Could not read README.md frontmatter; continuing with GGUF header fallback."
                                    .to_string(),
                            );
                        }
                    }
                }
            }
        }

        // At most 1 hop to base_model's config.json.
        if let Some(ref base_repo) = base_model_repo
            && budget.remaining_bytes() > 0
            && budget.remaining_requests() > 0
            && !budget.is_expired()
            && let Ok(base_cfg_url) =
                build_resolve_url(&base_origin, base_repo, "main", "config.json")
        {
            match send_bounded_get(
                &client,
                &mut budget,
                cfg,
                GetRequestSpec {
                    url: base_cfg_url.as_str(),
                    range_req: None,
                    expected: ExpectedStatus::Ok200Or404,
                    max_single_bytes: None,
                },
            )
            .await
            {
                Ok(FetchOutcome::Body { bytes, .. }) => {
                    config_json = Some(bytes);
                    config_from_base_model = true;
                }
                Ok(FetchOutcome::NotFound) => {
                    warnings.push(
                        "Base model repository did not provide config.json; trying GGUF header fallback."
                            .to_string(),
                    );
                }
                Err(err) if is_security_policy_error(&err) || err.code == "hf_budget_exceeded" => {
                    return Err(err);
                }
                Err(_) => {
                    warnings.push(
                        "Could not fetch base model config.json; trying GGUF header fallback."
                            .to_string(),
                    );
                }
            }
        }

        // Step 3: Bounded HTTP Range GGUF prefix fallback if config.json is still absent.
        if config_json.is_none()
            && let Some(rep_gguf) = select_representative_gguf(&files)
        {
            let gguf_url =
                build_resolve_url(&base_origin, &canonical_repo, pinned_rev, &rep_gguf.path)?;
            let read =
                fetch_gguf_header_prefix(&client, &mut budget, cfg, &gguf_url, rep_gguf.bytes)
                    .await?;
            gguf_prefix = Some(read);
            gguf_prefix_path = Some(rep_gguf.path.clone());
        }
    }

    // Step 4: Revision-pinned root and nested `*.safetensors.index.json` shard membership within unified budget.
    let mut safetensors_index_groups = Vec::new();
    let mut unresolved_safetensors_indexes = Vec::new();
    let mut attempted_indexes: usize = 0;

    for index_file in find_all_safetensors_indexes(&files) {
        let parent_dir = repo_parent_dir(&index_file.path).to_string();
        if attempted_indexes >= HF_MAX_INDEX_FETCHES {
            unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                index_path: index_file.path.clone(),
                parent_dir,
                reason: "reached the metadata index fetch limit".to_string(),
            });
            continue;
        }
        if budget.is_expired() {
            unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                index_path: index_file.path.clone(),
                parent_dir,
                reason: "reached the metadata time limit".to_string(),
            });
            continue;
        }
        if budget.remaining_requests() == 0 {
            unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                index_path: index_file.path.clone(),
                parent_dir,
                reason: "reached the metadata request limit".to_string(),
            });
            continue;
        }
        if budget.remaining_bytes() == 0
            || (index_file.bytes > 0 && index_file.bytes > budget.remaining_bytes())
        {
            unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                index_path: index_file.path.clone(),
                parent_dir,
                reason: "exceeded the 4 MiB metadata limit".to_string(),
            });
            continue;
        }
        let Ok(index_url) =
            build_resolve_url(&base_origin, &canonical_repo, pinned_rev, &index_file.path)
        else {
            unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                index_path: index_file.path.clone(),
                parent_dir,
                reason: "contained an unsafe repository path".to_string(),
            });
            continue;
        };

        attempted_indexes += 1;
        let index_cap = budget.remaining_bytes();
        match send_bounded_get(
            &client,
            &mut budget,
            cfg,
            GetRequestSpec {
                url: index_url.as_str(),
                range_req: None,
                expected: ExpectedStatus::Ok200Or404,
                max_single_bytes: Some(index_cap),
            },
        )
        .await
        {
            Ok(FetchOutcome::Body { bytes, .. }) => {
                match parse_safetensors_index_weight_map(&index_file.path, &bytes) {
                    Ok(declared_shards) => {
                        safetensors_index_groups.push(HfSafetensorsIndexGroup {
                            index_path: index_file.path.clone(),
                            parent_dir,
                            declared_shards,
                        });
                    }
                    Err(_) => {
                        unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                            index_path: index_file.path.clone(),
                            parent_dir,
                            reason: "could not be parsed as a valid shard index".to_string(),
                        });
                    }
                }
            }
            Ok(FetchOutcome::NotFound) => {
                unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                    index_path: index_file.path.clone(),
                    parent_dir,
                    reason: "was not found in the repository".to_string(),
                });
            }
            Err(err) if is_security_policy_error(&err) => return Err(err),
            Err(err) => {
                let reason = match err.code {
                    "hf_budget_exceeded" => "exceeded the 4 MiB metadata limit",
                    "hf_request_budget_exceeded" => "reached the metadata request limit",
                    "hf_timeout_exceeded" => "reached the metadata time limit",
                    _ => "could not be fetched",
                };
                unresolved_safetensors_indexes.push(HfUnresolvedSafetensorsIndex {
                    index_path: index_file.path.clone(),
                    parent_dir,
                    reason: reason.to_string(),
                });
            }
        }
    }

    // Step 5: Optional tokenizer_config.json if present and budget permits.
    let mut tokenizer_config_json = None;
    if let Some(tok_file) = find_repo_file_case_insensitive(&files, "tokenizer_config.json")
        && budget.remaining_bytes() > 0
        && budget.remaining_requests() > 0
        && !budget.is_expired()
        && (tok_file.bytes == 0 || tok_file.bytes <= budget.remaining_bytes())
        && let Ok(tok_url) =
            build_resolve_url(&base_origin, &canonical_repo, pinned_rev, &tok_file.path)
    {
        let tok_remaining = budget.remaining_bytes();
        match send_bounded_get(
            &client,
            &mut budget,
            cfg,
            GetRequestSpec {
                url: tok_url.as_str(),
                range_req: None,
                expected: ExpectedStatus::Ok200Or404,
                max_single_bytes: Some(tok_remaining),
            },
        )
        .await
        {
            Ok(FetchOutcome::Body { bytes, .. }) => {
                tokenizer_config_json = Some(bytes);
            }
            Err(err) if is_security_policy_error(&err) => return Err(err),
            Ok(FetchOutcome::NotFound) | Err(_) => {}
        }
    }

    Ok(HfMetadataBundle {
        repo_id: canonical_repo,
        revision,
        files,
        config_json,
        config_from_base_model,
        tokenizer_config_json,
        readme_frontmatter,
        gguf_prefix,
        gguf_prefix_path,
        safetensors_index_groups,
        unresolved_safetensors_indexes,
        bytes_fetched: budget.consumed_bytes(),
        warnings,
    })
}

/// Fetches and parses a bounded remote GGUF header via HTTP `Range` with at most one retry.
///
/// Accepts `client`, shared `budget`, `cfg`, resolved `gguf_url`, and optional `known_size`.
/// Issues `Range: bytes=0-262143` (capped by `known_size` and `budget.remaining()`), strictly
/// requires HTTP `206 Partial Content`, parses via `glassbox_inspect::models::read_gguf_geometry`
/// in `Prefix` mode, and issues at most one retry up to `min(2 MiB, remaining_budget, object_len)`
/// if key geometry (`block_count`, `embedding_length`, or `attention_head_count`) is still missing
/// and coverage is incomplete. Returns [`GgufGeometryRead`] or [`CalcIoError`].
async fn fetch_gguf_header_prefix(
    client: &reqwest::Client,
    budget: &mut InvocationBudget,
    cfg: &HfClientConfig,
    gguf_url: &Url,
    known_size: u64,
) -> Result<GgufGeometryRead, CalcIoError> {
    let initial_cap = if known_size > 0 {
        HF_GGUF_INITIAL_RANGE_BYTES.min(known_size)
    } else {
        HF_GGUF_INITIAL_RANGE_BYTES
    }
    .min(budget.remaining_bytes());

    if initial_cap == 0 {
        return Err(CalcIoError::target(
            "hf_budget_exceeded",
            "Hugging Face metadata budget was exhausted before reading the GGUF header.",
        ));
    }

    let (buf, object_len) = match send_bounded_get(
        client,
        budget,
        cfg,
        GetRequestSpec {
            url: gguf_url.as_str(),
            range_req: Some((0, initial_cap - 1)),
            expected: ExpectedStatus::Partial206Only,
            max_single_bytes: Some(initial_cap),
        },
    )
    .await?
    {
        FetchOutcome::Body {
            bytes,
            total_object_len: Some(total),
        } => (bytes, total),
        FetchOutcome::Body {
            total_object_len: None,
            ..
        } => {
            return Err(CalcIoError::target(
                "hf_invalid_content_range",
                "Remote server omitted total object length in Content-Range for GGUF header.",
            ));
        }
        FetchOutcome::NotFound => {
            return Err(CalcIoError::target(
                "hf_not_found",
                "Representative GGUF file was not found in the Hugging Face repository.",
            ));
        }
    };

    let first_read = glassbox_inspect::models::read_gguf_geometry(
        Cursor::new(buf.as_slice()),
        GgufReadMode::Prefix {
            prefix_len: buf.len() as u64,
            object_len,
        },
    )
    .map_err(|_| {
        CalcIoError::target(
            "hf_invalid_gguf_header",
            "Remote GGUF file header could not be parsed as valid GGUF metadata.",
        )
    })?;

    let needs_retry = first_read.coverage != GgufScanCoverage::Complete
        && (first_read.facts.block_count.is_none()
            || first_read.facts.embedding_length.is_none()
            || first_read.facts.attention_head_count.is_none());

    if !needs_retry {
        return Ok(first_read);
    }

    let retry_cap = HF_GGUF_RETRY_MAX_BYTES
        .min(budget.remaining_bytes())
        .min(object_len);
    if retry_cap <= buf.len() as u64 {
        return Ok(first_read);
    }

    let (retry_buf, retry_total) = match send_bounded_get(
        client,
        budget,
        cfg,
        GetRequestSpec {
            url: gguf_url.as_str(),
            range_req: Some((0, retry_cap - 1)),
            expected: ExpectedStatus::Partial206Only,
            max_single_bytes: Some(retry_cap),
        },
    )
    .await?
    {
        FetchOutcome::Body {
            bytes,
            total_object_len: Some(total),
        } => (bytes, total),
        _ => return Ok(first_read),
    };

    let retry_read = glassbox_inspect::models::read_gguf_geometry(
        Cursor::new(retry_buf.as_slice()),
        GgufReadMode::Prefix {
            prefix_len: retry_buf.len() as u64,
            object_len: retry_total,
        },
    )
    .map_err(|_| {
        CalcIoError::target(
            "hf_invalid_gguf_header",
            "Remote GGUF file header could not be parsed after bounded prefix retry.",
        )
    })?;

    Ok(retry_read)
}

/// Marker error returned by [`PolicyValidatingResolver`] when any resolved IP violates egress policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockedDestinationIpError;

impl fmt::Display for BlockedDestinationIpError {
    /// Formats the content-free marker message for a blocked destination IP error.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`. Fails only on formatter I/O error.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("blocked non-public destination IP address")
    }
}

impl std::error::Error for BlockedDestinationIpError {}

/// Marker error returned by [`PolicyValidatingResolver`] when hostname lookup fails or returns zero addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DnsLookupFailedError;

impl fmt::Display for DnsLookupFailedError {
    /// Formats the content-free marker message for a DNS lookup failure.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`. Fails only on formatter I/O error.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("hostname DNS lookup failed")
    }
}

impl std::error::Error for DnsLookupFailedError {}

/// Custom `reqwest` DNS resolver enforcing the public-IP egress policy inside the HTTP connector.
///
/// Resolves each hostname once via `tokio::net::lookup_host` and validates every returned
/// [`SocketAddr`] before handing the validated addresses directly to `hyper`, preventing
/// pre-flight DNS-rebinding TOCTOU windows.
#[derive(Debug, Clone, Copy)]
struct PolicyValidatingResolver {
    allow_loopback_for_tests: bool,
}

impl Resolve for PolicyValidatingResolver {
    /// Resolves `name` once and enforces destination IP policy before `hyper` initiates any TCP connect.
    ///
    /// Accepts `name: reqwest::dns::Name`. Returns a pinned future resolving to policy-validated
    /// [`Addrs`] or failing with [`BlockedDestinationIpError`] (when any resolved IP is non-public
    /// and not permitted by `allow_loopback_for_tests`) or [`DnsLookupFailedError`].
    fn resolve(&self, name: Name) -> Resolving {
        let allow_loopback = self.allow_loopback_for_tests;
        let host = name
            .as_str()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_string();
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|_| -> Box<dyn std::error::Error + Send + Sync> {
                    Box::new(DnsLookupFailedError)
                })?
                .collect();
            let validated = filter_policy_validated_addrs(addrs, allow_loopback)?;
            Ok(Box::new(validated.into_iter()) as Addrs)
        })
    }
}

/// Validates every resolved [`SocketAddr`] against the public-IP (or test-loopback) egress policy.
///
/// Accepts `addrs: Vec<SocketAddr>` and `allow_loopback_for_tests: bool`. Rejects empty results
/// with [`DnsLookupFailedError`] and rejects the entire set with [`BlockedDestinationIpError`] if
/// any resolved IP is non-public (unless loopback is enabled for test harnesses). Returns the
/// validated `Vec<SocketAddr>` for direct connector use.
fn filter_policy_validated_addrs(
    addrs: Vec<SocketAddr>,
    allow_loopback_for_tests: bool,
) -> Result<Vec<SocketAddr>, Box<dyn std::error::Error + Send + Sync>> {
    if addrs.is_empty() {
        return Err(Box::new(DnsLookupFailedError));
    }
    for addr in &addrs {
        let ip = addr.ip();
        if is_public_ip(ip) || (allow_loopback_for_tests && ip.is_loopback()) {
            continue;
        }
        return Err(Box::new(BlockedDestinationIpError));
    }
    Ok(addrs)
}

/// Maps a [`reqwest::Error`] from `send()` to a content-free [`CalcIoError`], preserving connector IP-policy blocks.
///
/// Accepts `err: &reqwest::Error`. Walks the `std::error::Error::source()` chain to distinguish
/// connector-level [`BlockedDestinationIpError`] (`hf_private_ip_blocked`) and
/// [`DnsLookupFailedError`] (`hf_dns_failed`) from generic transport/timeout failures
/// (`hf_network_error`). Returns [`CalcIoError`] (exit code `2`) without leaking raw URLs.
fn map_reqwest_send_error(err: &reqwest::Error) -> CalcIoError {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(source) = cur {
        if source.downcast_ref::<BlockedDestinationIpError>().is_some() {
            return CalcIoError::target(
                "hf_private_ip_blocked",
                "Blocked a network target resolving to a private, loopback, or non-public IP address.",
            );
        }
        if source.downcast_ref::<DnsLookupFailedError>().is_some() {
            return CalcIoError::target(
                "hf_dns_failed",
                "Could not resolve Hugging Face hostname. Check your network connection or use --offline for local files.",
            );
        }
        cur = source.source();
    }
    CalcIoError::target(
        "hf_network_error",
        "Could not reach Hugging Face within the timeout. Check your network connection or pass a local file path.",
    )
}

/// Reports whether a [`CalcIoError`] represents a fail-closed transport security policy violation.
///
/// Accepts `err: &CalcIoError`. Returns `true` for blocked hosts, schemes, URLs, or private IPs
/// so optional metadata fetches never swallow security rejections. Performs no I/O and cannot fail.
fn is_security_policy_error(err: &CalcIoError) -> bool {
    matches!(
        err.code,
        "hf_disallowed_host"
            | "hf_disallowed_scheme"
            | "hf_disallowed_url"
            | "hf_private_ip_blocked"
    )
}

/// Builds a dedicated [`reqwest::Client`] with connector-level IP validation, no auto-redirects, and no proxies.
///
/// Accepts `cfg`. Configures [`PolicyValidatingResolver`], `Policy::none()`, `no_proxy()`,
/// `connect_timeout`, and `timeout` so every resolved TCP destination is validated inside the
/// connector before connection. Returns `Ok(reqwest::Client)` or a [`CalcIoError`] on init error.
fn build_hf_client(cfg: &HfClientConfig) -> Result<reqwest::Client, CalcIoError> {
    let connect_secs = cfg.connect_timeout_secs.max(1);
    let read_secs = cfg.read_timeout_secs.max(1);
    let resolver = Arc::new(PolicyValidatingResolver {
        allow_loopback_for_tests: cfg.allow_loopback_for_tests,
    });
    reqwest::Client::builder()
        .dns_resolver(resolver)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(Duration::from_secs(connect_secs))
        .timeout(Duration::from_secs(read_secs))
        .build()
        .map_err(|_| {
            CalcIoError::target(
                "hf_client_init_failed",
                "Failed to initialize the secure HTTP client for Hugging Face metadata.",
            )
        })
}

/// Resolves and validates the base origin URL for Hugging Face API and file requests.
///
/// Accepts `cfg`. Uses `https://huggingface.co` unless `origin_override` is configured with
/// `allow_loopback_for_tests == true`. Returns a parsed [`Url`] or [`CalcIoError`]. Performs no I/O.
fn resolve_base_origin(cfg: &HfClientConfig) -> Result<Url, CalcIoError> {
    let raw = match (&cfg.origin_override, cfg.allow_loopback_for_tests) {
        (Some(override_origin), true) => override_origin.trim(),
        (Some(_), false) => {
            return Err(CalcIoError::usage(
                "hf_origin_override_disallowed",
                "Custom Hugging Face origin override is only allowed in test mode.",
            ));
        }
        (None, _) => HF_DEFAULT_ORIGIN,
    };
    let parsed = Url::parse(raw).map_err(|_| {
        CalcIoError::usage("hf_invalid_origin", "Invalid Hugging Face base origin URL.")
    })?;
    let _ = validate_request_url_policy(&parsed, cfg)?;
    Ok(parsed)
}

/// Constructs the `/api/models/<org>/<repo>` endpoint URL safely via segmented path pushing.
///
/// Accepts `origin`, canonical `repo_id`, and `include_blobs_query`. Returns a [`Url`] or
/// [`CalcIoError`]. Performs no I/O.
fn build_api_model_url(
    origin: &Url,
    repo_id: &str,
    include_blobs_query: bool,
) -> Result<Url, CalcIoError> {
    let mut url = origin.clone();
    url.set_path("");
    url.set_query(None);
    url.set_fragment(None);
    {
        let mut segs = url.path_segments_mut().map_err(|()| {
            CalcIoError::usage(
                "hf_invalid_origin",
                "Hugging Face origin cannot accept paths.",
            )
        })?;
        segs.push("api");
        segs.push("models");
        for part in repo_id.split('/') {
            segs.push(part);
        }
    }
    if include_blobs_query {
        url.set_query(Some("blobs=true"));
    }
    Ok(url)
}

/// Constructs a revision-pinned `/<org>/<repo>/resolve/<rev>/<rel_path>` URL with safe segment encoding.
///
/// Accepts `origin`, canonical `repo_id`, validated `revision`, and repository-relative `rel_path`.
/// Rejects empty, absolute, or `..`-containing path segments. Returns [`Url`] or [`CalcIoError`].
/// Performs no I/O.
fn build_resolve_url(
    origin: &Url,
    repo_id: &str,
    revision: &str,
    rel_path: &str,
) -> Result<Url, CalcIoError> {
    let mut url = origin.clone();
    url.set_path("");
    url.set_query(None);
    url.set_fragment(None);
    {
        let mut segs = url.path_segments_mut().map_err(|()| {
            CalcIoError::usage(
                "hf_invalid_origin",
                "Hugging Face origin cannot accept paths.",
            )
        })?;
        for part in repo_id.split('/') {
            segs.push(part);
        }
        segs.push("resolve");
        segs.push(revision);
        let mut pushed_any = false;
        for part in rel_path.split('/') {
            if part.is_empty() || part == "." || part == ".." {
                return Err(CalcIoError::target(
                    "hf_invalid_file_path",
                    "Repository file path contained an unsafe path segment.",
                ));
            }
            segs.push(part);
            pushed_any = true;
        }
        if !pushed_any {
            return Err(CalcIoError::target(
                "hf_invalid_file_path",
                "Repository file path was empty.",
            ));
        }
    }
    Ok(url)
}

/// Normalizes a URL host string to lowercase without any trailing DNS root dot.
///
/// Accepts `host`. Returns normalized lowercase string. Performs no I/O and cannot fail.
fn normalize_host(host: &str) -> String {
    let trimmed = host.trim().trim_end_matches('.');
    trimmed.to_ascii_lowercase()
}

/// Checks whether a normalized host string is in the strict Hugging Face Hub/CDN allowlist.
///
/// Accepts normalized lowercase `host`. Permits `"huggingface.co"`, `"*.huggingface.co"`, and
/// `"*.hf.co"` only. Returns `bool`. Performs no I/O and cannot fail.
fn is_allowlisted_hf_host(host: &str) -> bool {
    host == "huggingface.co" || host.ends_with(".huggingface.co") || host.ends_with(".hf.co")
}

/// Checks whether a normalized host string denotes a local loopback endpoint.
///
/// Accepts normalized lowercase `host`. Matches `"127.0.0.1"`, `"localhost"`, `"::1"`, or `"[::1]"`.
/// Returns `bool`. Performs no I/O and cannot fail.
fn is_loopback_host_name(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

/// Validates URL scheme, port, userinfo, and host allowlist policy, returning whether auth is allowed.
///
/// Accepts parsed `url` and `cfg`. Rejects embedded credentials, non-HTTPS / non-443 URLs (unless
/// `allow_loopback_for_tests`), and non-allowlisted hosts. Returns `Ok(true)` ONLY when the target
/// is the primary Hugging Face origin (`huggingface.co` or exact `origin_override` in test mode)
/// eligible to receive `Authorization: Bearer <token>`, `Ok(false)` for allowlisted cross-origin
/// CDN hops, or `Err(CalcIoError)` when blocked. Performs no I/O.
pub fn validate_request_url_policy(url: &Url, cfg: &HfClientConfig) -> Result<bool, CalcIoError> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(CalcIoError::target(
            "hf_disallowed_url",
            "Blocked a Hugging Face request URL containing embedded credentials.",
        ));
    }

    let Some(raw_host) = url.host_str() else {
        return Err(CalcIoError::target(
            "hf_disallowed_url",
            "Blocked a Hugging Face request URL with no host.",
        ));
    };
    let host = normalize_host(raw_host);
    let port = url.port_or_known_default();

    if cfg.allow_loopback_for_tests {
        if let Some(ref origin_str) = cfg.origin_override
            && let Ok(origin) = Url::parse(origin_str.trim())
        {
            let origin_host = origin.host_str().map(normalize_host).unwrap_or_default();
            if url.scheme() == origin.scheme()
                && host == origin_host
                && port == origin.port_or_known_default()
            {
                // Defend against misconfigured private non-loopback IP literals in test origin overrides.
                match url.host() {
                    Some(url::Host::Ipv4(v4))
                        if !is_public_ip(IpAddr::V4(v4)) && !v4.is_loopback() =>
                    {
                        return Err(CalcIoError::target(
                            "hf_private_ip_blocked",
                            "Blocked a network target resolving to a private, loopback, or non-public IP address.",
                        ));
                    }
                    Some(url::Host::Ipv6(v6))
                        if !is_public_ip(IpAddr::V6(v6)) && !v6.is_loopback() =>
                    {
                        return Err(CalcIoError::target(
                            "hf_private_ip_blocked",
                            "Blocked a network target resolving to a private, loopback, or non-public IP address.",
                        ));
                    }
                    _ => return Ok(true),
                }
            }
        }
        if matches!(url.scheme(), "http" | "https") && is_loopback_host_name(&host) {
            // Different loopback origin/port acts as a cross-origin CDN hop (no Authorization).
            return Ok(false);
        }
        if url.scheme() == "https" && port == Some(443) && is_allowlisted_hf_host(&host) {
            return Ok(false);
        }
        return Err(CalcIoError::target(
            "hf_disallowed_host",
            "Blocked a redirect or request to an untrusted host outside Hugging Face.",
        ));
    }

    if url.scheme() != "https" || port != Some(443) {
        return Err(CalcIoError::target(
            "hf_disallowed_scheme",
            "Blocked a non-HTTPS or non-443 Hugging Face metadata request.",
        ));
    }
    if !is_allowlisted_hf_host(&host) {
        return Err(CalcIoError::target(
            "hf_disallowed_host",
            "Blocked a redirect or request to an untrusted host outside Hugging Face.",
        ));
    }

    Ok(host == "huggingface.co")
}

/// Executes one security-hardened GET request with manual redirect handling and unified invocation budget enforcement.
///
/// Accepts `client`, shared `budget`, `cfg`, and [`GetRequestSpec`]. Before every hop (initial
/// request and up to [`HF_MAX_REDIRECTS`] allowlisted redirects), validates URL policy, checks the
/// aggregate wall-clock deadline, consumes one request slot, relies on [`PolicyValidatingResolver`]
/// inside the HTTP connector to enforce destination IP policy without DNS-rebinding TOCTOU, strips
/// `Authorization`/`Cookie`/`Referer` on every cross-origin hop, enforces `Accept-Encoding: identity`,
/// wraps both `send()` and body streaming in `tokio::time::timeout` bounded by remaining invocation
/// time, verifies `Content-Length` or `Content-Range` before polling body bytes, and drops
/// redirect/error bodies untouched. Returns [`FetchOutcome`] or [`CalcIoError`].
async fn send_bounded_get(
    client: &reqwest::Client,
    budget: &mut InvocationBudget,
    cfg: &HfClientConfig,
    spec: GetRequestSpec<'_>,
) -> Result<FetchOutcome, CalcIoError> {
    let mut current_url = Url::parse(spec.url).map_err(|_| {
        CalcIoError::target(
            "hf_disallowed_url",
            "Failed to construct a valid Hugging Face request URL.",
        )
    })?;

    for hop in 0..=HF_MAX_REDIRECTS {
        let is_primary_origin = validate_request_url_policy(&current_url, cfg)?;
        let remaining_time = budget.remaining_time()?;
        budget.consume_request()?;

        let mut req = client
            .get(current_url.as_str())
            .header(ACCEPT_ENCODING, HeaderValue::from_static("identity"))
            .header(USER_AGENT, HeaderValue::from_static(HF_USER_AGENT));

        if let Some((start, end)) = spec.range_req {
            let range_val = format!("bytes={start}-{end}");
            req = req.header(RANGE, range_val);
        }

        if is_primary_origin && let Some(ref token) = cfg.hf_token {
            let mut auth_val = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
                CalcIoError::usage(
                    "hf_invalid_token",
                    "HF_TOKEN contains invalid HTTP header characters.",
                )
            })?;
            auth_val.set_sensitive(true);
            req = req.header(AUTHORIZATION, auth_val);
        }

        let response = tokio::time::timeout(remaining_time, req.send())
            .await
            .map_err(|_| {
                CalcIoError::target(
                    "hf_timeout_exceeded",
                    "Hugging Face metadata lookup exceeded the aggregate time limit.",
                )
            })?
            .map_err(|err| map_reqwest_send_error(&err))?;

        let status = response.status();
        if is_redirect_status(status) {
            let location = response
                .headers()
                .get(LOCATION)
                .and_then(|val| val.to_str().ok())
                .map(str::to_string);
            // Drop redirect body immediately without polling.
            drop(response);

            if hop >= HF_MAX_REDIRECTS {
                return Err(CalcIoError::target(
                    "hf_too_many_redirects",
                    "Hugging Face request exceeded the maximum of 3 redirects.",
                ));
            }
            let Some(loc) = location else {
                return Err(CalcIoError::target(
                    "hf_invalid_redirect",
                    "Hugging Face redirect response omitted a valid Location header.",
                ));
            };
            current_url = current_url.join(&loc).map_err(|_| {
                CalcIoError::target(
                    "hf_invalid_redirect",
                    "Hugging Face redirect response contained an invalid Location header.",
                )
            })?;
            continue;
        }

        return handle_terminal_response(response, budget, &spec).await;
    }

    Err(CalcIoError::target(
        "hf_too_many_redirects",
        "Hugging Face request exceeded the maximum of 3 redirects.",
    ))
}

/// Processes a non-redirect HTTP response under strict status, encoding, framing, and budget checks.
///
/// Accepts consumed `response`, shared `budget`, and `spec`. Drops error, range-ignoring `200`,
/// compressed, lengthless, or over-budget responses BEFORE polling any body chunk. Reserves exact
/// declared byte length against `budget` prior to streaming chunks within the aggregate deadline.
/// Returns [`FetchOutcome`] or [`CalcIoError`].
async fn handle_terminal_response(
    response: reqwest::Response,
    budget: &mut InvocationBudget,
    spec: &GetRequestSpec<'_>,
) -> Result<FetchOutcome, CalcIoError> {
    let status = response.status();

    if status == StatusCode::NOT_FOUND
        && matches!(
            spec.expected,
            ExpectedStatus::Ok200Or404 | ExpectedStatus::ReadmePrefixOr404
        )
    {
        drop(response);
        return Ok(FetchOutcome::NotFound);
    }

    match (spec.expected, status) {
        (ExpectedStatus::Partial206Only, StatusCode::OK) => {
            // Range-ignoring 200 OK MUST be dropped immediately before polling body bytes.
            drop(response);
            Err(CalcIoError::target(
                "hf_range_unsupported",
                "Remote server ignored the byte-range request for GGUF header metadata.",
            ))
        }
        (
            ExpectedStatus::Partial206Only | ExpectedStatus::ReadmePrefixOr404,
            StatusCode::PARTIAL_CONTENT,
        ) => {
            if let Err(err) = ensure_identity_encoding(response.headers()) {
                drop(response);
                return Err(err);
            }
            let Some((expected_start, expected_end)) = spec.range_req else {
                drop(response);
                return Err(CalcIoError::target(
                    "hf_unexpected_partial",
                    "Received unexpected 206 Partial Content without a range request.",
                ));
            };
            let max_expected_len = expected_end
                .checked_sub(expected_start)
                .and_then(|diff| diff.checked_add(1))
                .ok_or_else(|| {
                    CalcIoError::target(
                        "hf_invalid_content_range",
                        "Invalid requested byte range length.",
                    )
                })?;
            let (range_len, total_object_len) =
                match parse_content_range_strict(response.headers(), expected_start) {
                    Ok(parsed) => parsed,
                    Err(err) => {
                        drop(response);
                        return Err(err);
                    }
                };
            if range_len > max_expected_len
                || spec.max_single_bytes.is_some_and(|cap| range_len > cap)
            {
                drop(response);
                return Err(CalcIoError::target(
                    "hf_invalid_content_range",
                    "Remote Content-Range exceeded the requested header prefix size.",
                ));
            }
            match parse_content_length_strict(response.headers()) {
                Ok(Some(cl)) if cl != range_len => {
                    drop(response);
                    return Err(CalcIoError::target(
                        "hf_invalid_content_length",
                        "Remote Content-Length disagreed with Content-Range length.",
                    ));
                }
                Err(err) => {
                    drop(response);
                    return Err(err);
                }
                _ => {}
            }
            if let Err(err) = budget.reserve_bytes(range_len) {
                drop(response);
                return Err(err);
            }
            let bytes = read_reserved_body(response, range_len, budget).await?;
            Ok(FetchOutcome::Body {
                bytes,
                total_object_len: Some(total_object_len),
            })
        }
        (
            ExpectedStatus::Ok200Only
            | ExpectedStatus::Ok200Or404
            | ExpectedStatus::ReadmePrefixOr404,
            StatusCode::OK,
        ) => {
            if let Err(err) = ensure_identity_encoding(response.headers()) {
                drop(response);
                return Err(err);
            }
            let content_len = match parse_content_length_strict(response.headers()) {
                Ok(Some(len)) => len,
                Ok(None) => {
                    drop(response);
                    return Err(CalcIoError::target(
                        "hf_missing_content_length",
                        "Remote response omitted a valid Content-Length header.",
                    ));
                }
                Err(err) => {
                    drop(response);
                    return Err(err);
                }
            };
            if spec.max_single_bytes.is_some_and(|cap| content_len > cap) {
                drop(response);
                return Err(CalcIoError::target(
                    "hf_budget_exceeded",
                    "Remote metadata file exceeded the per-file size safety limit.",
                ));
            }
            if let Err(err) = budget.reserve_bytes(content_len) {
                drop(response);
                return Err(err);
            }
            let bytes = read_reserved_body(response, content_len, budget).await?;
            Ok(FetchOutcome::Body {
                bytes,
                total_object_len: Some(content_len),
            })
        }
        _ => {
            drop(response);
            Err(map_http_status_error(status))
        }
    }
}

/// Streams a response body whose exact declared byte length was already reserved in [`InvocationBudget`].
///
/// Accepts consumed `response`, `reserved_bytes`, and shared `budget`. Wraps each chunk read in
/// `tokio::time::timeout` bounded by `budget.remaining_time()`, drops the response immediately if
/// streamed bytes ever exceed `reserved_bytes`, and returns an error on deadline expiry, premature
/// truncation, or transport read failure (while leaving `reserved_bytes` charged in the caller's
/// budget). Returns `Vec<u8>` or [`CalcIoError`].
async fn read_reserved_body(
    mut response: reqwest::Response,
    reserved_bytes: u64,
    budget: &InvocationBudget,
) -> Result<Vec<u8>, CalcIoError> {
    let initial_cap = usize::try_from(reserved_bytes.min(64 * 1024)).unwrap_or(0);
    let mut buf = Vec::with_capacity(initial_cap);

    loop {
        let remaining = match budget.remaining_time() {
            Ok(dur) => dur,
            Err(err) => {
                drop(response);
                return Err(err);
            }
        };
        let chunk_res = match tokio::time::timeout(remaining, response.chunk()).await {
            Ok(res) => res,
            Err(_) => {
                drop(response);
                return Err(CalcIoError::target(
                    "hf_timeout_exceeded",
                    "Hugging Face metadata lookup exceeded the aggregate time limit.",
                ));
            }
        };
        match chunk_res {
            Ok(Some(chunk)) => {
                let next_len = (buf.len() as u64)
                    .checked_add(chunk.len() as u64)
                    .ok_or_else(|| {
                        CalcIoError::target(
                            "hf_body_overflow",
                            "Remote response body exceeded its declared Content-Length.",
                        )
                    })?;
                if next_len > reserved_bytes {
                    drop(response);
                    return Err(CalcIoError::target(
                        "hf_body_overflow",
                        "Remote response body exceeded its declared Content-Length.",
                    ));
                }
                buf.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(_) => {
                drop(response);
                return Err(CalcIoError::target(
                    "hf_stream_read_error",
                    "Connection failed while reading Hugging Face metadata response.",
                ));
            }
        }
    }
    drop(response);

    if (buf.len() as u64) != reserved_bytes {
        return Err(CalcIoError::target(
            "hf_truncated_body",
            "Remote Hugging Face response ended before its declared length.",
        ));
    }

    Ok(buf)
}

/// Reports whether an HTTP status code is a redirect status handled by the manual follower.
///
/// Accepts `status`. Returns `true` for 301, 302, 303, 307, and 308; `false` otherwise.
/// Performs no I/O and cannot fail.
fn is_redirect_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    )
}

/// Maps non-2xx HTTP status codes into plain-English [`CalcIoError`] messages without leaking URLs.
///
/// Accepts `status`. Returns a [`CalcIoError`] with `exit_code == 2`. Performs no I/O and cannot fail.
fn map_http_status_error(status: StatusCode) -> CalcIoError {
    match status {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => CalcIoError::target(
            "hf_auth_required",
            "Access to this Hugging Face repository was denied. If it is private or gated, set HF_TOKEN and try again.",
        ),
        StatusCode::NOT_FOUND => CalcIoError::target(
            "hf_not_found",
            "Hugging Face repository or metadata file was not found. Check the repository ID and try again.",
        ),
        StatusCode::TOO_MANY_REQUESTS => CalcIoError::target(
            "hf_rate_limited",
            "Hugging Face rate limit reached. Wait briefly or set HF_TOKEN and try again.",
        ),
        s if s.is_server_error() => CalcIoError::target(
            "hf_server_error",
            "Hugging Face returned a temporary server error. Try again shortly.",
        ),
        other => CalcIoError::target(
            "hf_http_error",
            format!(
                "Hugging Face returned an unexpected HTTP status ({}).",
                other.as_u16()
            ),
        ),
    }
}

/// Verifies that no non-identity `Content-Encoding` header was returned by the server.
///
/// Accepts response `headers`. Returns `Ok(())` when `Content-Encoding` is absent or `"identity"`,
/// or [`CalcIoError`] (`hf_unsupported_encoding`) otherwise. Performs no I/O.
fn ensure_identity_encoding(headers: &HeaderMap) -> Result<(), CalcIoError> {
    for value in headers.get_all(CONTENT_ENCODING) {
        let Ok(text) = value.to_str() else {
            return Err(CalcIoError::target(
                "hf_unsupported_encoding",
                "Remote response used an unreadable Content-Encoding header.",
            ));
        };
        for part in text.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("identity") {
                return Err(CalcIoError::target(
                    "hf_unsupported_encoding",
                    "Remote response used compressed transfer encoding instead of identity framing.",
                ));
            }
        }
    }
    Ok(())
}

/// Strictly parses `Content-Length`, rejecting malformed or conflicting duplicate headers.
///
/// Accepts response `headers`. Returns `Ok(Some(len))` when a valid consistent length is present,
/// `Ok(None)` when absent, or `Err(CalcIoError)` on invalid or conflicting values. Performs no I/O.
fn parse_content_length_strict(headers: &HeaderMap) -> Result<Option<u64>, CalcIoError> {
    let mut parsed: Option<u64> = None;
    for value in headers.get_all(CONTENT_LENGTH) {
        let Ok(text) = value.to_str() else {
            return Err(CalcIoError::target(
                "hf_invalid_content_length",
                "Remote response contained an unreadable Content-Length header.",
            ));
        };
        let len = text.trim().parse::<u64>().map_err(|_| {
            CalcIoError::target(
                "hf_invalid_content_length",
                "Remote response contained a non-numeric Content-Length header.",
            )
        })?;
        if let Some(prev) = parsed
            && prev != len
        {
            return Err(CalcIoError::target(
                "hf_invalid_content_length",
                "Remote response contained conflicting Content-Length headers.",
            ));
        }
        parsed = Some(len);
    }
    Ok(parsed)
}

/// Strictly parses `Content-Range: bytes <start>-<end>/<total>` and verifies `start == expected_start`.
///
/// Accepts response `headers` and `expected_start`. Validates `start <= end < total` using checked
/// arithmetic and returns `Ok((range_len, total))` or [`CalcIoError`]. Performs no I/O.
fn parse_content_range_strict(
    headers: &HeaderMap,
    expected_start: u64,
) -> Result<(u64, u64), CalcIoError> {
    let mut iter = headers.get_all(CONTENT_RANGE).iter();
    let Some(first) = iter.next() else {
        return Err(CalcIoError::target(
            "hf_invalid_content_range",
            "Remote 206 Partial Content response omitted a Content-Range header.",
        ));
    };
    if iter.next().is_some() {
        return Err(CalcIoError::target(
            "hf_invalid_content_range",
            "Remote 206 Partial Content response contained multiple Content-Range headers.",
        ));
    }
    let text = first.to_str().map_err(|_| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range header was not valid ASCII.",
        )
    })?;
    let rest = text.trim().strip_prefix("bytes ").ok_or_else(|| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range header did not use byte units.",
        )
    })?;
    let (span_part, total_part) = rest.split_once('/').ok_or_else(|| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range header was malformed.",
        )
    })?;
    let (start_str, end_str) = span_part.split_once('-').ok_or_else(|| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range byte span was malformed.",
        )
    })?;
    let start: u64 = start_str.trim().parse().map_err(|_| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range start offset was invalid.",
        )
    })?;
    let end: u64 = end_str.trim().parse().map_err(|_| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range end offset was invalid.",
        )
    })?;
    let total: u64 = total_part.trim().parse().map_err(|_| {
        CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range total object size was invalid.",
        )
    })?;

    if start != expected_start || start > end || end >= total {
        return Err(CalcIoError::target(
            "hf_invalid_content_range",
            "Remote Content-Range bounds were inconsistent with the requested byte range.",
        ));
    }
    let range_len = end
        .checked_sub(start)
        .and_then(|diff| diff.checked_add(1))
        .ok_or_else(|| {
            CalcIoError::target(
                "hf_invalid_content_range",
                "Remote Content-Range length overflowed.",
            )
        })?;

    Ok((range_len, total))
}

/// Finds a root-level repository file matching `target_name` ASCII case-insensitively.
///
/// Accepts `files` and `target_name`. Returns `Some(&HfRepoFile)` on match, otherwise `None`.
/// Performs no I/O and cannot fail.
fn find_repo_file_case_insensitive<'a>(
    files: &'a [HfRepoFile],
    target_name: &str,
) -> Option<&'a HfRepoFile> {
    files
        .iter()
        .find(|f| f.path.eq_ignore_ascii_case(target_name))
}

/// Extracts a single valid `org/repo` `base_model` value from Hugging Face API `cardData`.
///
/// Accepts `card_data: &serde_json::Value`. Supports either a string or a 1-element string array,
/// rejecting multi-model lists. Returns `Some("org/repo")` on match or `None`. Performs no I/O.
fn extract_single_base_model_from_card_data(card_data: &serde_json::Value) -> Option<String> {
    let base = card_data.get("base_model")?;
    match base {
        serde_json::Value::String(raw) => normalize_base_model_candidate(raw),
        serde_json::Value::Array(items) if items.len() == 1 => {
            items[0].as_str().and_then(normalize_base_model_candidate)
        }
        _ => None,
    }
}

/// Extracts bounded YAML frontmatter delimited by column-0 `---` and `---`/`...` fences.
///
/// Accepts raw `README.md` prefix `bytes`. Returns `Some(yaml_utf8)` when valid UTF-8 fenced YAML
/// frontmatter is complete inside `bytes`, or `None` otherwise. Performs no I/O and cannot fail.
pub fn extract_readme_frontmatter(bytes: &[u8]) -> Option<String> {
    let rest = bytes
        .strip_prefix(b"---\n")
        .or_else(|| bytes.strip_prefix(b"---\r\n"))?;
    let mut yaml = Vec::with_capacity(rest.len().min(4096));
    for line in rest.split(|&b| b == b'\n') {
        let stripped = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(tail) = stripped
            .strip_prefix(b"---")
            .or_else(|| stripped.strip_prefix(b"..."))
            && tail.iter().all(|b| matches!(b, b' ' | b'\t'))
        {
            return String::from_utf8(yaml).ok();
        }
        yaml.extend_from_slice(stripped);
        yaml.push(b'\n');
    }
    None
}

/// Extracts a single valid `org/repo` `base_model` entry from YAML frontmatter text.
///
/// Accepts fenced `yaml` content. Supports scalar `base_model: org/repo` and single-element
/// sequence `base_model:\n  - org/repo`, returning `None` when absent or listing multiple models.
/// Performs no I/O and cannot fail.
pub fn extract_single_base_model_from_yaml(yaml: &str) -> Option<String> {
    let lines: Vec<&str> = yaml.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let Some(rest) = line.strip_prefix("base_model:") else {
            continue;
        };
        let value = rest.trim();
        if !value.is_empty() && !value.starts_with('#') {
            return normalize_base_model_candidate(value);
        }
        let mut items = Vec::new();
        for next_line in lines.iter().skip(idx + 1) {
            let trimmed = next_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if !next_line.starts_with(' ')
                && !next_line.starts_with('\t')
                && !trimmed.starts_with('-')
            {
                break;
            }
            if let Some(item) = trimmed.strip_prefix('-') {
                items.push(item.trim());
            } else {
                break;
            }
        }
        if items.len() == 1 {
            return normalize_base_model_candidate(items[0]);
        }
        return None;
    }
    None
}

/// Cleans quotes and optional `hf://` prefixes from a `base_model` candidate and validates it.
///
/// Accepts `raw`. Returns `Some("org/repo")` when valid, otherwise `None`. Performs no I/O.
fn normalize_base_model_candidate(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('"').trim_matches('\'').trim();
    let stripped = trimmed
        .strip_prefix("hf://")
        .or_else(|| trimmed.strip_prefix("HF://"))
        .unwrap_or(trimmed);
    parse_hf_repo_id(stripped).ok()
}

/// Returns the repository-relative parent directory of `path`, or `""` for root-level files.
///
/// Accepts `path: &str`. Splits on the last `'/'` separator and returns the leading directory
/// prefix without a trailing slash (for example, `"fp8/model.safetensors.index.json"` -> `"fp8"`,
/// `"model.safetensors"` -> `""`). Performs no I/O and cannot fail.
pub(crate) fn repo_parent_dir(path: &str) -> &str {
    match path.rsplit_once('/') {
        Some((parent, _)) => parent,
        None => "",
    }
}

/// Discovers root and nested `*.safetensors.index.json` files deterministically across the repo tree.
///
/// Accepts `files: &[HfRepoFile]`. Matches every repository entry whose path ends with
/// `.safetensors.index.json` (ASCII case-insensitive), deduplicates by exact path, and sorts:
/// 1. Root `model.safetensors.index.json` first;
/// 2. Shallower directory depth (fewer `'/'` separators);
/// 3. Basename `model.safetensors.index.json` ahead of other index names at the same depth;
/// 4. Lexicographical repository-relative path order.
///
/// Performs no I/O and cannot fail.
fn find_all_safetensors_indexes(files: &[HfRepoFile]) -> Vec<&HfRepoFile> {
    let mut matched: Vec<&HfRepoFile> = files
        .iter()
        .filter(|file| {
            file.path
                .to_ascii_lowercase()
                .ends_with(".safetensors.index.json")
        })
        .collect();

    matched.sort_by(|a, b| {
        let a_not_root_primary = !a.path.eq_ignore_ascii_case("model.safetensors.index.json");
        let b_not_root_primary = !b.path.eq_ignore_ascii_case("model.safetensors.index.json");
        let a_depth = a.path.bytes().filter(|&ch| ch == b'/').count();
        let b_depth = b.path.bytes().filter(|&ch| ch == b'/').count();
        let a_base = a.path.rsplit('/').next().unwrap_or(a.path.as_str());
        let b_base = b.path.rsplit('/').next().unwrap_or(b.path.as_str());
        let a_not_primary_base = !a_base.eq_ignore_ascii_case("model.safetensors.index.json");
        let b_not_primary_base = !b_base.eq_ignore_ascii_case("model.safetensors.index.json");

        a_not_root_primary
            .cmp(&b_not_root_primary)
            .then_with(|| a_depth.cmp(&b_depth))
            .then_with(|| a_not_primary_base.cmp(&b_not_primary_base))
            .then_with(|| a.path.cmp(&b.path))
    });

    let mut seen = BTreeSet::new();
    matched
        .into_iter()
        .filter(|file| seen.insert(file.path.as_str()))
        .collect()
}

/// Validates and resolves one shard path declared inside a `*.safetensors.index.json` `weight_map`.
///
/// Accepts `index_path: &str` and raw `raw_shard: &str`. Rejects empty strings, backslashes, NUL
/// or control characters, absolute or Windows-drive paths, `.` / `..` segments (in either
/// `raw_shard` or `index_path`'s parent directory), and non-`.safetensors` entries; resolves
/// relative to `index_path`'s parent directory when present. Returns
/// `Some(normalized_repo_relative_path)` or `None` when invalid. Performs no I/O and cannot fail.
fn resolve_index_shard_path(index_path: &str, raw_shard: &str) -> Option<String> {
    let trimmed = raw_shard.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.contains('\\')
        || trimmed.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return None;
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    let normalized = parts.join("/");
    if !normalized.to_ascii_lowercase().ends_with(".safetensors") {
        return None;
    }
    let parent = repo_parent_dir(index_path);
    if parent.is_empty() {
        if index_path.starts_with('/') {
            return None;
        }
        return Some(normalized);
    }
    if parent.starts_with('/')
        || parent.contains('\\')
        || parent.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return None;
    }
    let mut parent_parts = Vec::new();
    for seg in parent.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return None;
        }
        parent_parts.push(seg);
    }
    Some(format!("{}/{normalized}", parent_parts.join("/")))
}

/// Streaming serde seed collecting validated unique shard filenames from a `weight_map` JSON object.
struct BoundedWeightMapSeed<'a> {
    index_path: &'a str,
}

impl<'de> DeserializeSeed<'de> for BoundedWeightMapSeed<'_> {
    type Value = BTreeSet<String>;

    /// Deserializes a JSON object mapping tensor names to shard paths with strict memory and path bounds.
    ///
    /// Accepts a serde `deserializer`. Discards tensor-name keys during streaming, validates every
    /// shard path via [`resolve_index_shard_path`], and enforces [`HF_SAFETENSORS_INDEX_MAX_SHARDS`]
    /// and [`HF_SAFETENSORS_INDEX_MAX_RETAINED_BYTES`]. Returns a sorted `BTreeSet<String>` or error.
    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct WeightMapVisitor<'a> {
            index_path: &'a str,
        }

        impl<'de> Visitor<'de> for WeightMapVisitor<'_> {
            type Value = BTreeSet<String>;

            /// Describes the expected JSON object type for serde diagnostics.
            ///
            /// Accepts formatter `f`. Returns `fmt::Result`. Fails only on formatter error.
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a weight_map JSON object mapping tensor names to shard filenames")
            }

            /// Streams each `tensor_name: shard_filename` entry without allocating a full DOM.
            ///
            /// Accepts serde `MapAccess`. Returns validated unique shard paths or a serde error.
            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut shards = BTreeSet::new();
                let mut retained_bytes: usize = 0;

                while map.next_key::<IgnoredAny>()?.is_some() {
                    let raw_shard: String = map.next_value()?;
                    let Some(resolved) = resolve_index_shard_path(self.index_path, &raw_shard)
                    else {
                        return Err(de::Error::custom("invalid shard path in weight_map"));
                    };
                    if !shards.contains(&resolved) {
                        if shards.len() >= HF_SAFETENSORS_INDEX_MAX_SHARDS {
                            return Err(de::Error::custom(
                                "weight_map exceeded maximum unique shard limit",
                            ));
                        }
                        let next_bytes = retained_bytes
                            .checked_add(resolved.len())
                            .ok_or_else(|| de::Error::custom("weight_map path bytes overflowed"))?;
                        if next_bytes > HF_SAFETENSORS_INDEX_MAX_RETAINED_BYTES {
                            return Err(de::Error::custom(
                                "weight_map exceeded maximum retained path bytes",
                            ));
                        }
                        retained_bytes = next_bytes;
                        shards.insert(resolved);
                    }
                }
                Ok(shards)
            }
        }

        deserializer.deserialize_map(WeightMapVisitor {
            index_path: self.index_path,
        })
    }
}

/// Parses a bounded `*.safetensors.index.json` payload and returns sorted unique shard paths from `"weight_map"`.
///
/// Accepts `index_path: &str` and raw JSON `bytes: &[u8]`. Streams only the top-level `"weight_map"`
/// object (ignoring all other keys without building a DOM), rejects duplicate/missing/empty
/// `weight_map` entries and unsafe traversal paths, and enforces bounded shard/byte caps. Returns
/// `Ok(Vec<String>)` of sorted unique repository-relative shard paths, or `Err(&'static str)` on
/// malformed or unsafe index payloads.
pub(crate) fn parse_safetensors_index_weight_map(
    index_path: &str,
    bytes: &[u8],
) -> Result<Vec<String>, &'static str> {
    struct RootIndexSeed<'a> {
        index_path: &'a str,
    }

    impl<'de> DeserializeSeed<'de> for RootIndexSeed<'_> {
        type Value = Option<BTreeSet<String>>;

        /// Deserializes the root index JSON object, extracting strictly the `"weight_map"` field.
        ///
        /// Accepts a serde `deserializer`. Returns `Ok(Some(shards))` when `"weight_map"` is valid,
        /// `Ok(None)` if absent, or a serde error on malformed structure or duplicate `"weight_map"`.
        fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            struct RootVisitor<'a> {
                index_path: &'a str,
            }

            impl<'de> Visitor<'de> for RootVisitor<'_> {
                type Value = Option<BTreeSet<String>>;

                /// Describes the expected root JSON object for serde diagnostics.
                ///
                /// Accepts formatter `f`. Returns `fmt::Result`. Fails only on formatter error.
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a safetensors index JSON object")
                }

                /// Scans top-level keys of the index JSON object, parsing only `"weight_map"`.
                ///
                /// Accepts serde `MapAccess`. Returns `Ok(Some(shards))` or a serde error.
                fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
                where
                    A: MapAccess<'de>,
                {
                    let mut weight_map: Option<BTreeSet<String>> = None;
                    while let Some(key) = map.next_key::<String>()? {
                        if key == "weight_map" {
                            if weight_map.is_some() {
                                return Err(de::Error::duplicate_field("weight_map"));
                            }
                            let parsed = map.next_value_seed(BoundedWeightMapSeed {
                                index_path: self.index_path,
                            })?;
                            weight_map = Some(parsed);
                        } else {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                    Ok(weight_map)
                }
            }

            deserializer.deserialize_map(RootVisitor {
                index_path: self.index_path,
            })
        }
    }

    let mut de = serde_json::Deserializer::from_slice(bytes);
    let parsed = RootIndexSeed { index_path }
        .deserialize(&mut de)
        .map_err(|_| "invalid_safetensors_index_json")?;
    de.end().map_err(|_| "invalid_safetensors_index_json")?;

    let Some(shards) = parsed else {
        return Err("missing_weight_map");
    };
    if shards.is_empty() {
        return Err("empty_weight_map");
    }
    Ok(shards.into_iter().collect())
}

/// Selects shard 1 of one complete primary `.gguf` variant (or an unsharded `.gguf`) deterministically.
///
/// Accepts `files`. Delegates directly to [`glassbox_calc::variants::select_primary_gguf_shard_one`]
/// so remote GGUF header eligibility obeys the exact same auxiliary exclusions (`mmproj`, `draft`,
/// `dflash`, `mtp`, `lora`, `adapter`, `vision`) and bounded `1..=N` shard completeness rules as
/// primary projection rows with zero diagnostic allocation and without scanning Safetensors files.
/// Returns `Some(&HfRepoFile)` pointing to shard 1 (or the single file), or `None` if no complete
/// primary GGUF artifact exists. Performs no I/O and cannot fail.
fn select_representative_gguf(files: &[HfRepoFile]) -> Option<&HfRepoFile> {
    let raw_files: Vec<RawFileEntry> = files
        .iter()
        .map(|file| RawFileEntry {
            filename: file.path.clone(),
            bytes: file.bytes,
        })
        .collect();
    let selected_path = select_primary_gguf_shard_one(&raw_files)?;
    files.iter().find(|file| file.path == selected_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies `parse_hf_repo_id` accepts clean URLs and bare IDs while rejecting traversal and injection.
    ///
    /// Accepts no arguments. Returns `()` after asserting valid and invalid target inputs.
    /// Panics on assertion mismatch.
    #[test]
    fn parse_hf_repo_id_validates_strictly() {
        assert_eq!(
            parse_hf_repo_id("meta-llama/Llama-3.1-8B-Instruct").unwrap(),
            "meta-llama/Llama-3.1-8B-Instruct"
        );
        assert_eq!(
            parse_hf_repo_id("https://huggingface.co/bartowski/Qwen2.5-7B-GGUF").unwrap(),
            "bartowski/Qwen2.5-7B-GGUF"
        );
        assert_eq!(
            parse_hf_repo_id("https://huggingface.co/org/repo/tree/main").unwrap(),
            "org/repo"
        );
        assert_eq!(
            parse_hf_repo_id("https://huggingface.co/org/repo/blob/main/model.gguf").unwrap(),
            "org/repo"
        );

        assert!(parse_hf_repo_id("http://huggingface.co/org/repo").is_err());
        assert!(parse_hf_repo_id("https://evil.example/org/repo").is_err());
        assert!(parse_hf_repo_id("org/../etc").is_err());
        assert!(parse_hf_repo_id("org/repo?foo=bar").is_err());
        assert!(parse_hf_repo_id("https://user:pass@huggingface.co/org/repo").is_err());
        assert!(parse_hf_repo_id("https://huggingface.co/datasets/org/ds").is_err());
    }

    /// Verifies `is_public_ip` rejects loopback, RFC1918, link-local, CGNAT, ULA, and mapped private IPs.
    ///
    /// Accepts no arguments. Returns `()` after testing IPv4 and IPv6 ranges. Panics on mismatch.
    #[test]
    fn is_public_ip_rejects_non_public_ranges() {
        assert!(!is_public_ip("127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("10.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("172.16.5.1".parse().unwrap()));
        assert!(!is_public_ip("192.168.1.1".parse().unwrap()));
        assert!(!is_public_ip("169.254.169.254".parse().unwrap()));
        assert!(!is_public_ip("100.64.0.1".parse().unwrap()));
        assert!(!is_public_ip("::1".parse().unwrap()));
        assert!(!is_public_ip("fc00::1".parse().unwrap()));
        assert!(!is_public_ip("fe80::1".parse().unwrap()));
        assert!(!is_public_ip("::ffff:127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("::ffff:10.0.0.1".parse().unwrap()));

        assert!(is_public_ip("1.1.1.1".parse().unwrap()));
        assert!(is_public_ip("2606:4700:4700::1111".parse().unwrap()));
    }

    /// Verifies `validate_request_url_policy` restricts Authorization to primary origin and blocks untrusted hosts.
    ///
    /// Accepts no arguments. Returns `()` after checking production and test loopback policies.
    /// Panics on assertion mismatch.
    #[test]
    fn url_policy_strips_auth_on_cdn_and_blocks_evil_hosts() {
        let prod = HfClientConfig::default();
        assert!(
            validate_request_url_policy(
                &Url::parse("https://huggingface.co/org/repo").unwrap(),
                &prod
            )
            .unwrap()
        );
        assert!(
            !validate_request_url_policy(
                &Url::parse("https://cdn-lfs.hf.co/repos/abc").unwrap(),
                &prod
            )
            .unwrap()
        );
        assert!(
            validate_request_url_policy(&Url::parse("https://evil.example/a").unwrap(), &prod)
                .is_err()
        );
        assert!(
            validate_request_url_policy(&Url::parse("http://huggingface.co/a").unwrap(), &prod)
                .is_err()
        );

        let test_cfg = HfClientConfig {
            origin_override: Some("http://127.0.0.1:41001".to_string()),
            allow_loopback_for_tests: true,
            ..HfClientConfig::default()
        };
        assert!(
            validate_request_url_policy(
                &Url::parse("http://127.0.0.1:41001/api/models/org/repo").unwrap(),
                &test_cfg
            )
            .unwrap()
        );
        assert!(
            !validate_request_url_policy(
                &Url::parse("http://127.0.0.1:41002/cdn/file.gguf").unwrap(),
                &test_cfg
            )
            .unwrap()
        );
        assert!(
            validate_request_url_policy(
                &Url::parse("http://169.254.169.254/latest").unwrap(),
                &test_cfg
            )
            .is_err()
        );
    }

    /// Verifies README frontmatter and `base_model` YAML parsing plus complete GGUF shard selection.
    ///
    /// Accepts no arguments. Returns `()` after asserting parsed base models and shard-1 selection.
    /// Panics on assertion mismatch.
    #[test]
    fn frontmatter_base_model_and_gguf_selection() {
        let readme =
            b"---\nlicense: apache-2.0\nbase_model:\n  - meta-llama/Llama-3.1-8B\n---\n# Title\n";
        let yaml = extract_readme_frontmatter(readme).unwrap();
        assert_eq!(
            extract_single_base_model_from_yaml(&yaml).as_deref(),
            Some("meta-llama/Llama-3.1-8B")
        );

        let multi = "base_model:\n  - org/one\n  - org/two\n";
        assert_eq!(extract_single_base_model_from_yaml(multi), None);

        let files = vec![
            HfRepoFile {
                path: "mmproj-model-f16.gguf".to_string(),
                bytes: 500_000_000,
            },
            HfRepoFile {
                path: "incomplete-00001-of-00002.gguf".to_string(),
                bytes: 1_000_000_000,
            },
            HfRepoFile {
                path: "complete-Q4_K_M-00001-of-00002.gguf".to_string(),
                bytes: 2_000_000_000,
            },
            HfRepoFile {
                path: "complete-Q4_K_M-00002-of-00002.gguf".to_string(),
                bytes: 2_000_000_000,
            },
        ];
        let picked = select_representative_gguf(&files).unwrap();
        assert_eq!(picked.path, "complete-Q4_K_M-00001-of-00002.gguf");
    }

    /// Verifies `HfClientConfig` Debug redacts any configured Hugging Face token.
    ///
    /// Accepts no arguments. Returns `()` after asserting the secret never appears in Debug output.
    /// Panics on assertion mismatch.
    #[test]
    fn config_debug_redacts_token() {
        let cfg = HfClientConfig {
            hf_token: Some("hf_super_secret_token_12345".to_string()),
            ..HfClientConfig::default()
        };
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("hf_super_secret_token_12345"));
        assert!(rendered.contains("[REDACTED]"));
    }

    /// Verifies `select_representative_gguf` excludes tiny draft/MTP/LoRA/adapter/mmproj files and picks primary weights.
    ///
    /// Accepts no arguments. Returns `()` after testing mixed primary + auxiliary repos and
    /// auxiliary-only repos. Panics on assertion mismatch.
    #[test]
    fn select_representative_gguf_excludes_draft_mtp_lora_and_picks_primary() {
        let files = vec![
            HfRepoFile {
                path: "model-draft-Q4_K_M.gguf".to_string(),
                bytes: 200_000_000,
            },
            HfRepoFile {
                path: "mtp-head-Q8_0.gguf".to_string(),
                bytes: 150_000_000,
            },
            HfRepoFile {
                path: "model-lora-adapter.gguf".to_string(),
                bytes: 80_000_000,
            },
            HfRepoFile {
                path: "vision-encoder-f16.gguf".to_string(),
                bytes: 300_000_000,
            },
            HfRepoFile {
                path: "mmproj-model-f16.gguf".to_string(),
                bytes: 400_000_000,
            },
            HfRepoFile {
                path: "model-Q4_K_M.gguf".to_string(),
                bytes: 4_800_000_000,
            },
            HfRepoFile {
                path: "model-Q8_0.gguf".to_string(),
                bytes: 8_500_000_000,
            },
        ];
        let picked = select_representative_gguf(&files).expect("primary GGUF selected");
        assert_eq!(picked.path, "model-Q4_K_M.gguf");

        let aux_only = vec![
            HfRepoFile {
                path: "model-draft-Q4_K_M.gguf".to_string(),
                bytes: 200_000_000,
            },
            HfRepoFile {
                path: "mmproj-model-f16.gguf".to_string(),
                bytes: 400_000_000,
            },
        ];
        assert_eq!(select_representative_gguf(&aux_only), None);
    }

    /// Verifies `parse_safetensors_index_weight_map` parses non-canonical shard names and rejects traversal paths.
    ///
    /// Accepts no arguments. Returns `()` after testing valid deduplicated shards and unsafe inputs.
    /// Panics on assertion mismatch.
    #[test]
    fn safetensors_index_parser_extracts_unique_shards_and_rejects_traversal() {
        let valid = br#"{
            "metadata": {"total_size": 16000000000},
            "weight_map": {
                "model.layers.1.weight": "weights_part_b.safetensors",
                "model.layers.0.weight": "weights_part_a.safetensors",
                "model.layers.2.weight": "weights_part_a.safetensors"
            }
        }"#;
        let shards =
            parse_safetensors_index_weight_map("model.safetensors.index.json", valid).unwrap();
        assert_eq!(
            shards,
            vec![
                "weights_part_a.safetensors".to_string(),
                "weights_part_b.safetensors".to_string()
            ]
        );

        let traversal = br#"{"weight_map": {"w": "../escape.safetensors"}}"#;
        assert!(
            parse_safetensors_index_weight_map("model.safetensors.index.json", traversal).is_err()
        );

        let absolute = br#"{"weight_map": {"w": "/etc/model.safetensors"}}"#;
        assert!(
            parse_safetensors_index_weight_map("model.safetensors.index.json", absolute).is_err()
        );

        let empty = br#"{"weight_map": {}}"#;
        assert!(parse_safetensors_index_weight_map("model.safetensors.index.json", empty).is_err());

        let missing = br#"{"metadata": {}}"#;
        assert!(
            parse_safetensors_index_weight_map("model.safetensors.index.json", missing).is_err()
        );

        // Nested index resolves shard paths relative to parent directory and rejects backslash/NUL/traversal.
        let nested_shards =
            parse_safetensors_index_weight_map("fp8/model.safetensors.index.json", valid).unwrap();
        assert_eq!(
            nested_shards,
            vec![
                "fp8/weights_part_a.safetensors".to_string(),
                "fp8/weights_part_b.safetensors".to_string()
            ]
        );
        let backslash = br#"{"weight_map": {"w": "sub\\part.safetensors"}}"#;
        assert!(
            parse_safetensors_index_weight_map("fp8/model.safetensors.index.json", backslash)
                .is_err()
        );
        let nul_byte = br#"{"weight_map": {"w": "part\u0000.safetensors"}}"#;
        assert!(
            parse_safetensors_index_weight_map("fp8/model.safetensors.index.json", nul_byte)
                .is_err()
        );
    }

    /// Verifies `find_all_safetensors_indexes` discovers root and nested indexes in deterministic priority order.
    ///
    /// Accepts no arguments. Returns `()` after asserting root `model.safetensors.index.json` comes
    /// first, followed by shallower depth, then `model.safetensors.index.json` basename, then
    /// lexicographical path order. Panics on assertion mismatch.
    #[test]
    fn find_all_safetensors_indexes_orders_root_and_nested_deterministically() {
        let files = vec![
            HfRepoFile {
                path: "variants/fp8/custom.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "fp8/custom.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "bf16/model.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "alt.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "fp8/model.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "model.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "variants/fp8/model.safetensors.index.json".to_string(),
                bytes: 256,
            },
            HfRepoFile {
                path: "model.safetensors.index.json".to_string(),
                bytes: 256,
            },
        ];

        let ordered: Vec<&str> = find_all_safetensors_indexes(&files)
            .into_iter()
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(
            ordered,
            vec![
                "model.safetensors.index.json",
                "alt.safetensors.index.json",
                "bf16/model.safetensors.index.json",
                "fp8/model.safetensors.index.json",
                "fp8/custom.safetensors.index.json",
                "variants/fp8/model.safetensors.index.json",
                "variants/fp8/custom.safetensors.index.json",
            ]
        );
    }

    /// Loopback test: 20 fake 404 `*.safetensors.index.json` entries fire at most `HF_MAX_INDEX_FETCHES` (4) requests, and an expired aggregate deadline stops optional index fetches immediately.
    ///
    /// Accepts no arguments. Returns `()` after asserting exact loopback server request counters
    /// and unresolved index records for both request-cap and aggregate-deadline exhaustion.
    /// Panics on assertion mismatch.
    #[test]
    fn loopback_invocation_budget_caps_404_index_flood_and_aggregate_deadline() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");

        // (a) 20 fake 404 index files -> server MUST receive at most HF_MAX_INDEX_FETCHES (4) index requests!
        rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind loopback");
            let port = listener.local_addr().expect("local addr").port();
            let index_hits = Arc::new(AtomicUsize::new(0));
            let total_hits = Arc::new(AtomicUsize::new(0));
            let index_hits_bg = Arc::clone(&index_hits);
            let total_hits_bg = Arc::clone(&total_hits);

            let mut siblings = vec![r#"{"rfilename":"config.json","size":200}"#.to_string()];
            for idx in 0..20 {
                siblings.push(format!(
                    r#"{{"rfilename":"dir{idx:02}/model.safetensors.index.json","size":128}}"#
                ));
                siblings.push(format!(
                    r#"{{"rfilename":"dir{idx:02}/part_a.safetensors","lfs":{{"size":4000000000}}}}"#
                ));
            }
            let api_body = Arc::new(format!(
                r#"{{"sha":"revflood","siblings":[{}]}}"#,
                siblings.join(",")
            ));
            let cfg_body = Arc::new(
                r#"{"model_type":"llama","num_hidden_layers":32,"hidden_size":4096,"num_attention_heads":32,"num_key_value_heads":8,"max_position_embeddings":8192}"#
                    .to_string(),
            );
            let (shut_tx, mut shut_rx) = tokio::sync::oneshot::channel::<()>();

            let server = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = &mut shut_rx => break,
                        accepted = listener.accept() => {
                            let Ok((mut stream, _)) = accepted else { break };
                            let api_body = Arc::clone(&api_body);
                            let cfg_body = Arc::clone(&cfg_body);
                            let idx_hits = Arc::clone(&index_hits_bg);
                            let tot_hits = Arc::clone(&total_hits_bg);
                            tokio::spawn(async move {
                                let mut raw = [0u8; 4096];
                                let Ok(n) = stream.read(&mut raw).await else { return };
                                if n == 0 {
                                    return;
                                }
                                let text = String::from_utf8_lossy(&raw[..n]);
                                let path = text
                                    .lines()
                                    .next()
                                    .and_then(|l| l.split_whitespace().nth(1))
                                    .unwrap_or("/");
                                tot_hits.fetch_add(1, Ordering::SeqCst);
                                let (status, body): (&str, &[u8]) = if path == "/api/models/org/index-flood" {
                                    ("HTTP/1.1 200 OK", api_body.as_bytes())
                                } else if path == "/org/index-flood/resolve/revflood/config.json" {
                                    ("HTTP/1.1 200 OK", cfg_body.as_bytes())
                                } else if path.ends_with(".safetensors.index.json") {
                                    idx_hits.fetch_add(1, Ordering::SeqCst);
                                    ("HTTP/1.1 404 Not Found", b"")
                                } else {
                                    ("HTTP/1.1 404 Not Found", b"")
                                };
                                let resp = format!(
                                    "{status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(resp.as_bytes()).await;
                                let _ = stream.write_all(body).await;
                                let _ = stream.shutdown().await;
                            });
                        }
                    }
                }
            });

            let cfg = HfClientConfig {
                origin_override: Some(format!("http://127.0.0.1:{port}")),
                allow_loopback_for_tests: true,
                ..HfClientConfig::default()
            };
            let bundle = fetch_hf_metadata("org/index-flood", &cfg)
                .await
                .expect("404 index flood completes within request budget");
            let _ = shut_tx.send(());
            let _ = server.await;

            assert_eq!(
                index_hits.load(Ordering::SeqCst),
                HF_MAX_INDEX_FETCHES,
                "server must receive at most HF_MAX_INDEX_FETCHES (4) index requests"
            );
            assert_eq!(
                total_hits.load(Ordering::SeqCst),
                2 + HF_MAX_INDEX_FETCHES,
                "total requests must be api + config + 4 index fetches"
            );
            assert_eq!(bundle.safetensors_index_groups.len(), 0);
            assert_eq!(bundle.unresolved_safetensors_indexes.len(), 20);
        });

        // (b) Expired aggregate deadline stops optional index fetches immediately and marks remaining unresolved.
        rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind loopback");
            let port = listener.local_addr().expect("local addr").port();
            let index_hits = Arc::new(AtomicUsize::new(0));
            let index_hits_bg = Arc::clone(&index_hits);
            let api_body = Arc::new(
                r#"{
                    "sha": "revdead",
                    "siblings": [
                        {"rfilename": "config.json", "size": 200},
                        {"rfilename": "a/model.safetensors.index.json", "size": 128},
                        {"rfilename": "a/part_a.safetensors", "lfs": {"size": 4000000000}},
                        {"rfilename": "b/model.safetensors.index.json", "size": 128},
                        {"rfilename": "b/part_a.safetensors", "lfs": {"size": 4000000000}},
                        {"rfilename": "c/model.safetensors.index.json", "size": 128},
                        {"rfilename": "c/part_a.safetensors", "lfs": {"size": 4000000000}}
                    ]
                }"#
                .to_string(),
            );
            let cfg_body = Arc::new(
                r#"{"model_type":"llama","num_hidden_layers":32,"hidden_size":4096,"num_attention_heads":32,"num_key_value_heads":8,"max_position_embeddings":8192}"#
                    .to_string(),
            );
            let (shut_tx, mut shut_rx) = tokio::sync::oneshot::channel::<()>();

            let server = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = &mut shut_rx => break,
                        accepted = listener.accept() => {
                            let Ok((mut stream, _)) = accepted else { break };
                            let api_body = Arc::clone(&api_body);
                            let cfg_body = Arc::clone(&cfg_body);
                            let idx_hits = Arc::clone(&index_hits_bg);
                            tokio::spawn(async move {
                                let mut raw = [0u8; 4096];
                                let Ok(n) = stream.read(&mut raw).await else { return };
                                if n == 0 {
                                    return;
                                }
                                let text = String::from_utf8_lossy(&raw[..n]);
                                let path = text
                                    .lines()
                                    .next()
                                    .and_then(|l| l.split_whitespace().nth(1))
                                    .unwrap_or("/");
                                let (status, body): (&str, &[u8]) = if path == "/api/models/org/slow-idx" {
                                    ("HTTP/1.1 200 OK", api_body.as_bytes())
                                } else if path == "/org/slow-idx/resolve/revdead/config.json" {
                                    ("HTTP/1.1 200 OK", cfg_body.as_bytes())
                                } else if path.ends_with(".safetensors.index.json") {
                                    idx_hits.fetch_add(1, Ordering::SeqCst);
                                    tokio::time::sleep(Duration::from_millis(250)).await;
                                    ("HTTP/1.1 200 OK", br#"{"weight_map":{"w":"part_a.safetensors"}}"#)
                                } else {
                                    ("HTTP/1.1 404 Not Found", b"")
                                };
                                let resp = format!(
                                    "{status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(resp.as_bytes()).await;
                                let _ = stream.write_all(body).await;
                                let _ = stream.shutdown().await;
                            });
                        }
                    }
                }
            });

            let cfg = HfClientConfig {
                origin_override: Some(format!("http://127.0.0.1:{port}")),
                allow_loopback_for_tests: true,
                total_timeout: Duration::from_millis(120),
                ..HfClientConfig::default()
            };
            let started = Instant::now();
            let bundle = fetch_hf_metadata("org/slow-idx", &cfg)
                .await
                .expect("expired deadline during optional index fetch completes cleanly");
            let elapsed = started.elapsed();
            let _ = shut_tx.send(());
            let _ = server.await;

            assert!(
                elapsed < Duration::from_millis(500),
                "aggregate deadline must stop quickly, took {elapsed:?}"
            );
            assert_eq!(
                index_hits.load(Ordering::SeqCst),
                1,
                "only first slow index should be attempted before deadline halts remaining fetches"
            );
            assert_eq!(bundle.safetensors_index_groups.len(), 0);
            assert_eq!(bundle.unresolved_safetensors_indexes.len(), 3);
            assert!(
                bundle
                    .unresolved_safetensors_indexes
                    .iter()
                    .all(|entry| entry.reason.contains("time limit"))
            );
        });
    }

    /// Verifies `filter_policy_validated_addrs` and `PolicyValidatingResolver` enforce IP policy inside the connector.
    ///
    /// Accepts no arguments. Returns `()` after testing pure address filtering, direct resolver
    /// invocations, and end-to-end `build_hf_client` rejection before any loopback TCP connection.
    /// Panics on assertion mismatch.
    #[test]
    fn policy_validating_resolver_blocks_private_and_loopback_ips_at_connector() {
        // 1. Pure address filter: mixed public + private fails closed; empty fails DNS.
        let public_addr: SocketAddr = "1.1.1.1:443".parse().unwrap();
        let private_addr: SocketAddr = "10.0.0.1:443".parse().unwrap();
        let loopback_addr: SocketAddr = "127.0.0.1:443".parse().unwrap();

        assert!(filter_policy_validated_addrs(vec![public_addr], false).is_ok());
        let mixed_err =
            filter_policy_validated_addrs(vec![public_addr, private_addr], false).unwrap_err();
        assert!(
            mixed_err
                .downcast_ref::<BlockedDestinationIpError>()
                .is_some()
        );
        let empty_err = filter_policy_validated_addrs(Vec::new(), false).unwrap_err();
        assert!(empty_err.downcast_ref::<DnsLookupFailedError>().is_some());
        let lb_blocked = filter_policy_validated_addrs(vec![loopback_addr], false).unwrap_err();
        assert!(
            lb_blocked
                .downcast_ref::<BlockedDestinationIpError>()
                .is_some()
        );
        assert!(filter_policy_validated_addrs(vec![loopback_addr], true).is_ok());

        // 2. Direct async resolver + end-to-end connector rejection against local loopback listener.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async {
            let strict_resolver = PolicyValidatingResolver {
                allow_loopback_for_tests: false,
            };
            let localhost_name: Name = "localhost".parse().expect("valid dns name");
            let strict_res = strict_resolver.resolve(localhost_name).await;
            let err = match strict_res {
                Ok(_) => panic!("strict resolver must reject localhost"),
                Err(err) => err,
            };
            assert!(
                err.downcast_ref::<BlockedDestinationIpError>().is_some(),
                "expected BlockedDestinationIpError, got: {err}"
            );

            let test_resolver = PolicyValidatingResolver {
                allow_loopback_for_tests: true,
            };
            let localhost_name_ok: Name = "localhost".parse().expect("valid dns name");
            let resolved: Vec<SocketAddr> = test_resolver
                .resolve(localhost_name_ok)
                .await
                .expect("test resolver allows localhost")
                .collect();
            assert!(!resolved.is_empty());
            assert!(resolved.iter().all(|addr| addr.ip().is_loopback()));

            // End-to-end reqwest client test: strict client fails inside connector before touching listener.
            use std::sync::atomic::{AtomicUsize, Ordering};
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            use tokio::net::TcpListener;

            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind loopback");
            let port = listener.local_addr().expect("local addr").port();
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_bg = Arc::clone(&hits);
            let server = tokio::spawn(async move {
                if let Ok((mut stream, _)) = listener.accept().await {
                    hits_bg.fetch_add(1, Ordering::SeqCst);
                    let mut req_buf = [0u8; 1024];
                    let _ = stream.read(&mut req_buf).await;
                    let _ = stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                        )
                        .await;
                    let _ = stream.shutdown().await;
                }
            });

            let strict_client = build_hf_client(&HfClientConfig::default()).expect("strict client");
            let url = format!("http://localhost:{port}/probe");
            let send_err = strict_client
                .get(&url)
                .send()
                .await
                .expect_err("strict connector must block localhost before TCP connect");
            let mapped = map_reqwest_send_error(&send_err);
            assert_eq!(mapped.code, "hf_private_ip_blocked");
            assert_eq!(
                hits.load(Ordering::SeqCst),
                0,
                "blocked connector resolution must never open a TCP connection"
            );

            let allow_cfg = HfClientConfig {
                allow_loopback_for_tests: true,
                ..HfClientConfig::default()
            };
            let test_client = build_hf_client(&allow_cfg).expect("test client");
            let ok_resp = test_client
                .get(&url)
                .send()
                .await
                .expect("test client connects to localhost");
            assert_eq!(ok_resp.status(), StatusCode::OK);
            let _ = server.await;
            assert_eq!(hits.load(Ordering::SeqCst), 1);
        });
    }

    /// Loopback test: verifies `config_from_base_model` is `true` strictly on 1-hop `base_model` fallback and `false` for target-owned `config.json`.
    ///
    /// Accepts no arguments. Exercises both a target repository owning its own `config.json` and
    /// a target repository missing `config.json` that borrows `base_model`'s `config.json` via
    /// `cardData.base_model`. Asserts exact `config_from_base_model` flags. Panics on mismatch.
    #[test]
    fn loopback_config_from_base_model_tracks_provenance() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");

        rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind loopback");
            let port = listener.local_addr().expect("local addr").port();
            let (shut_tx, mut shut_rx) = tokio::sync::oneshot::channel::<()>();

            let server = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = &mut shut_rx => break,
                        accepted = listener.accept() => {
                            let Ok((mut stream, _)) = accepted else { break };
                            tokio::spawn(async move {
                                let mut raw = [0u8; 4096];
                                let Ok(n) = stream.read(&mut raw).await else { return };
                                if n == 0 {
                                    return;
                                }
                                let text = String::from_utf8_lossy(&raw[..n]);
                                let path = text
                                    .lines()
                                    .next()
                                    .and_then(|l| l.split_whitespace().nth(1))
                                    .unwrap_or("/");
                                let cfg_body = br#"{"model_type":"llama","num_hidden_layers":32,"hidden_size":4096,"num_attention_heads":32,"num_key_value_heads":8,"max_position_embeddings":8192,"quantization_config":{"quant_method":"fp8"}}"#;
                                let (status, body): (&str, &[u8]) = match path {
                                    "/api/models/org/target-owned" => (
                                        "HTTP/1.1 200 OK",
                                        br#"{"sha":"rev1","siblings":[{"rfilename":"config.json","size":180},{"rfilename":"model.safetensors","lfs":{"size":4000000000}}]}"#,
                                    ),
                                    "/org/target-owned/resolve/rev1/config.json" => {
                                        ("HTTP/1.1 200 OK", cfg_body)
                                    }
                                    "/api/models/org/target-borrowed" => (
                                        "HTTP/1.1 200 OK",
                                        br#"{"sha":"rev2","cardData":{"base_model":"org/base-fp8"},"siblings":[{"rfilename":"model.safetensors","lfs":{"size":4000000000}}]}"#,
                                    ),
                                    "/org/base-fp8/resolve/main/config.json" => {
                                        ("HTTP/1.1 200 OK", cfg_body)
                                    }
                                    _ => ("HTTP/1.1 404 Not Found", b""),
                                };
                                let resp = format!(
                                    "{status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(resp.as_bytes()).await;
                                let _ = stream.write_all(body).await;
                                let _ = stream.shutdown().await;
                            });
                        }
                    }
                }
            });

            let cfg = HfClientConfig {
                origin_override: Some(format!("http://127.0.0.1:{port}")),
                allow_loopback_for_tests: true,
                ..HfClientConfig::default()
            };

            let owned = fetch_hf_metadata("org/target-owned", &cfg)
                .await
                .expect("target-owned metadata fetch succeeds");
            assert!(owned.config_json.is_some());
            assert!(
                !owned.config_from_base_model,
                "target repo config.json must set config_from_base_model = false"
            );

            let borrowed = fetch_hf_metadata("org/target-borrowed", &cfg)
                .await
                .expect("borrowed base_model metadata fetch succeeds");
            assert!(borrowed.config_json.is_some());
            assert!(
                borrowed.config_from_base_model,
                "1-hop base_model config.json must set config_from_base_model = true"
            );

            let _ = shut_tx.send(());
            let _ = server.await;
        });
    }
}
