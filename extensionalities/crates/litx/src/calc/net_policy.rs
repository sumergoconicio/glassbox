//! Module: glassbox-cli shared role-based destination network policy.
//! File: calc/net_policy.rs.
//! Responsibility: Provide shared public-IP and connector-level DNS validation for Hugging Face metadata fetches alongside strict role-based destination policy validation (`ExternalIp`, `FleetHttp`, `Webhook`) with pinned connect targets and bounded streaming reads.

use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use std::collections::BTreeSet;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use url::Url;

/// Canonical fixed HTTPS endpoint permitted for [`Role::ExternalIp`].
pub const EXTERNAL_IP_ENDPOINT: &str = "https://api.ipify.org";

/// Fixed hostname permitted for [`Role::ExternalIp`].
const EXTERNAL_IP_HOST: &str = "api.ipify.org";

/// Maximum response body size in bytes for [`Role::ExternalIp`] (`128` bytes).
pub const EXTERNAL_IP_MAX_BYTES: usize = 128;

/// Maximum total timeout for [`Role::ExternalIp`] (`2s`).
pub const EXTERNAL_IP_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum response body size in bytes for [`Role::FleetHttp`] (`1 MiB`).
pub const FLEET_HTTP_MAX_BYTES: usize = 1024 * 1024;

/// Default hard timeout for [`Role::FleetHttp`] (`4s`).
pub const FLEET_HTTP_DEFAULT_TIMEOUT: Duration = Duration::from_secs(4);

/// Maximum response body size in bytes for [`Role::Webhook`] (`8 KiB`).
pub const WEBHOOK_MAX_BYTES: usize = 8 * 1024;

/// Maximum timeout for [`Role::Webhook`] (`2s`).
pub const WEBHOOK_TIMEOUT: Duration = Duration::from_secs(2);

/// Query parameter keys treated as disallowed URL credentials on private/local roles.
const FORBIDDEN_QUERY_CREDENTIAL_KEYS: &[&str] = &[
    "token",
    "access_token",
    "auth",
    "authorization",
    "bearer",
    "key",
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "pwd",
    "sig",
    "signature",
];

/// Marker error returned by [`PolicyValidatingResolver`] when any resolved IP violates egress policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockedDestinationIpError;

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
pub struct DnsLookupFailedError;

impl fmt::Display for DnsLookupFailedError {
    /// Formats the content-free marker message for a DNS lookup failure.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`. Fails only on formatter I/O error.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("hostname DNS lookup failed")
    }
}

impl std::error::Error for DnsLookupFailedError {}

/// Normalizes an [`IpAddr`] by unwrapping IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) into IPv4.
///
/// Accepts `ip: IpAddr`. Returns the normalized [`IpAddr`]. Performs no I/O and cannot fail.
pub fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
    }
}

/// Reports whether an [`IpAddr`] is globally routable (rejecting loopback, private, link-local, CGNAT, and ULA).
///
/// Accepts `ip: IpAddr`. Unwraps IPv4-mapped IPv6 addresses before checking IPv4 ranges.
/// Returns `true` strictly for public routable addresses, `false` otherwise. Performs no I/O and cannot fail.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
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

/// Checks whether an IPv6 address (already unwrapped from IPv4-mapped form) is globally routable.
///
/// Accepts `v6: Ipv6Addr`. Rejects loopback, unspecified, multicast, ULA (`fc00::/7`), link-local
/// (`fe80::/10`), deprecated site-local (`fec0::/10`), documentation (`2001:db8::/32`), and NAT64
/// well-known prefix (`64:ff9b::/96`). Returns `bool`. Cannot fail.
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

/// Reports whether a normalized IP belongs to Tailscale's CGNAT (`100.64.0.0/10`) or ULA (`fd7a:115c:a1e0::/48`) range.
///
/// Accepts `ip: IpAddr`. Unwraps IPv4-mapped IPv6 before testing. Returns `bool`. Cannot fail.
pub fn is_tailnet_range_ip(ip: IpAddr) -> bool {
    match normalize_ip(ip) {
        IpAddr::V4(v4) => {
            let oct = v4.octets();
            oct[0] == 100 && (oct[1] & 0b1100_0000) == 64
        }
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            segs[0] == 0xfd7a && segs[1] == 0x115c && segs[2] == 0xa1e0
        }
    }
}

/// Custom `reqwest` DNS resolver enforcing the public-IP egress policy inside the HTTP connector.
///
/// Resolves each hostname once via `tokio::net::lookup_host` and validates every returned
/// [`SocketAddr`] before handing the validated addresses directly to `hyper`, preventing
/// pre-flight DNS-rebinding TOCTOU windows.
#[derive(Debug, Clone, Copy)]
pub struct PolicyValidatingResolver {
    /// Permits loopback addresses exclusively for controlled local test harnesses.
    pub allow_loopback_for_tests: bool,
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
pub fn filter_policy_validated_addrs(
    addrs: Vec<SocketAddr>,
    allow_loopback_for_tests: bool,
) -> Result<Vec<SocketAddr>, Box<dyn std::error::Error + Send + Sync>> {
    if addrs.is_empty() {
        return Err(Box::new(DnsLookupFailedError));
    }
    for addr in &addrs {
        let ip = normalize_ip(addr.ip());
        if is_public_ip(ip) || (allow_loopback_for_tests && ip.is_loopback()) {
            continue;
        }
        return Err(Box::new(BlockedDestinationIpError));
    }
    Ok(addrs)
}

/// Network address scope classification used to enforce single-scope role policies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressScope {
    /// Globally routable public address.
    Public,
    /// Host loopback (`127.0.0.0/8`, `::1`).
    Loopback,
    /// Private RFC1918 IPv4 or IPv6 ULA (`fc00::/7` outside Tailscale prefix).
    PrivateLan,
    /// Tailscale overlay address (`100.64.0.0/10` or `fd7a:115c:a1e0::/48`).
    Tailnet,
    /// Disallowed scope (unspecified, link-local/metadata, multicast, broadcast, reserved).
    Forbidden,
}

/// Classifies an [`IpAddr`] into a single [`AddressScope`] after unwrapping IPv4-mapped IPv6.
///
/// Accepts `ip: IpAddr`. Returns [`AddressScope`]. Never treats cloud metadata (`169.254.169.254`),
/// link-local (`169.254.0.0/16`, `fe80::/10`), multicast, broadcast, or unspecified addresses as
/// permitted private or public destinations. Performs no I/O and cannot fail.
pub fn classify_address_scope(ip: IpAddr) -> AddressScope {
    let norm = normalize_ip(ip);
    if norm.is_loopback() {
        return AddressScope::Loopback;
    }
    if norm.is_unspecified() || norm.is_multicast() {
        return AddressScope::Forbidden;
    }

    match norm {
        IpAddr::V4(v4) => {
            if v4.is_link_local() || v4.is_broadcast() {
                return AddressScope::Forbidden;
            }
            if is_tailnet_range_ip(IpAddr::V4(v4)) {
                return AddressScope::Tailnet;
            }
            if v4.is_private() {
                return AddressScope::PrivateLan;
            }
            if is_public_ipv4(v4) {
                AddressScope::Public
            } else {
                AddressScope::Forbidden
            }
        }
        IpAddr::V6(v6) => {
            let segs = v6.segments();
            let is_link_local = (segs[0] & 0xffc0) == 0xfe80;
            let is_site_local = (segs[0] & 0xffc0) == 0xfec0;
            if is_link_local || is_site_local {
                return AddressScope::Forbidden;
            }
            if is_tailnet_range_ip(IpAddr::V6(v6)) {
                return AddressScope::Tailnet;
            }
            let is_ula = (segs[0] & 0xfe00) == 0xfc00;
            if is_ula {
                return AddressScope::PrivateLan;
            }
            if is_public_ipv6(v6) {
                AddressScope::Public
            } else {
                AddressScope::Forbidden
            }
        }
    }
}

/// Role governing which destination origins, schemes, IP scopes, timeouts, and body caps are permitted.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Role {
    /// Fixed public external IP lookup (`https://api.ipify.org`, 2s, 128 bytes, public IPs only).
    ExternalIp,
    /// Private/local lazy `GET /v1/sysinfo` fleet client bound to an exact configured origin.
    FleetHttp {
        /// Exact configured origin (`scheme://host[:port]`).
        expected_origin: String,
        /// True only when an encrypted local Tailscale tunnel path has been corroborated.
        verified_tailnet: bool,
    },
    /// Private/local alert webhook POST bound to an exact configured origin.
    Webhook {
        /// Exact configured origin (`scheme://host[:port]`).
        expected_origin: String,
        /// True only when an encrypted local Tailscale tunnel path has been corroborated.
        verified_tailnet: bool,
    },
}

/// Policy-approved connection target carrying pinned connect addresses and transfer caps.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)]
pub struct ApprovedTarget {
    /// Validated destination URL.
    pub url: Url,
    /// Canonical lowercase destination host.
    pub host: String,
    /// Effective destination TCP port.
    pub port: u16,
    /// Validated scope shared by every pinned address.
    pub scope: AddressScope,
    /// Pinned [`SocketAddr`] values handed directly to the HTTP connector.
    pub pinned_addrs: Vec<SocketAddr>,
    /// Hard upper bound on response body bytes.
    pub max_response_bytes: usize,
    /// Hard total request timeout.
    pub timeout: Duration,
}

/// Content-free network policy or transfer error (never echoes URLs, tokens, or response bodies).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyError {
    /// Stable machine-readable error code.
    pub code: &'static str,
    /// Sanitized static diagnostic message containing no URLs, hosts, or response bodies.
    pub message: &'static str,
}

impl PolicyError {
    /// Constructs a sanitized [`PolicyError`] with a static code and content-free message.
    ///
    /// Accepts `code: &'static str` and `message: &'static str`.
    /// Returns [`PolicyError`]. Performs no I/O and cannot fail.
    pub const fn new(code: &'static str, message: &'static str) -> Self {
        Self { code, message }
    }
}

impl fmt::Display for PolicyError {
    /// Formats this [`PolicyError`] without leaking any URL or body content.
    ///
    /// Accepts `&self` and formatter `f`. Returns `fmt::Result`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for PolicyError {}

/// Extracts canonical `(scheme, host_lowercase, port)` from a parsed [`Url`] if unambiguous.
///
/// Accepts `url: &Url`. Rejects missing/empty hosts, embedded whitespace or control characters,
/// zone identifiers (`%`), and unknown default ports. Returns `Ok((scheme, host, port))` or
/// [`PolicyError`]. Performs no I/O.
fn canonical_origin(url: &Url) -> Result<(&str, String, u16), PolicyError> {
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination URL uses a disallowed scheme.",
        ));
    }

    let raw_host = url.host_str().ok_or_else(|| {
        PolicyError::new("policy_denied", "Destination URL is missing a valid host.")
    })?;
    if raw_host.is_empty()
        || raw_host
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control() || b == b'%' || b == b'@')
    {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination URL contains an ambiguous or invalid authority.",
        ));
    }

    let host = raw_host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if host.is_empty() {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination URL host is empty.",
        ));
    }

    let port = url.port_or_known_default().ok_or_else(|| {
        PolicyError::new("policy_denied", "Destination URL has no valid TCP port.")
    })?;
    if port == 0 {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination URL port must be non-zero.",
        ));
    }

    Ok((scheme, host, port))
}

/// Checks whether a URL carries disallowed userinfo, fragments, or credential-like query keys.
///
/// Accepts `url: &Url` and `allow_query: bool`. Returns `Ok(())` when clean or [`PolicyError`]
/// on userinfo, fragment, or credential query parameters. Performs no I/O.
fn validate_url_hygiene(url: &Url, allow_query: bool) -> Result<(), PolicyError> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination URL must not contain embedded userinfo credentials.",
        ));
    }
    if url.fragment().is_some() {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination URL must not contain a fragment.",
        ));
    }
    if let Some(query) = url.query() {
        if !allow_query {
            return Err(PolicyError::new(
                "policy_denied",
                "Destination URL must not contain query parameters for this role.",
            ));
        }
        for (key, _) in url::form_urlencoded::parse(query.as_bytes()) {
            let lower = key.to_ascii_lowercase();
            if FORBIDDEN_QUERY_CREDENTIAL_KEYS
                .iter()
                .any(|forbidden| lower == *forbidden)
            {
                return Err(PolicyError::new(
                    "policy_denied",
                    "Destination URL must not pass credentials in query parameters.",
                ));
            }
        }
    }
    Ok(())
}

/// Validates a destination `url` and its resolved `addresses` against a strict [`Role`] policy.
///
/// Enforces ADR-005 role boundaries:
/// - Rejects userinfo, fragments, query credentials, ambiguous authorities, and empty address sets.
/// - Normalizes IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) before scope evaluation.
/// - Rejects link-local/metadata (`169.254.169.254`, `fe80::`), multicast, unspecified, and mixed scopes.
/// - [`Role::ExternalIp`] accepts strictly `https://api.ipify.org` (port 443, root path, no query)
///   resolving exclusively to public IPs, pinned with a 2s timeout and 128-byte cap.
/// - [`Role::FleetHttp`] and [`Role::Webhook`] require exact configured local/private origins and
///   HTTPS outside loopback, except verified encrypted tailnet paths (`verified_tailnet == true`
///   with every address in Tailscale's range).
///
/// Accepts `role: &Role`, `url: &Url`, and `addresses: &[SocketAddr]`.
/// Returns [`ApprovedTarget`] with pinned connect addresses on success, or a content-free [`PolicyError`].
/// Performs no I/O.
pub fn validate(
    role: &Role,
    url: &Url,
    addresses: &[SocketAddr],
) -> Result<ApprovedTarget, PolicyError> {
    if addresses.is_empty() {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination hostname resolved to zero network addresses.",
        ));
    }

    let allow_query = matches!(role, Role::Webhook { .. });
    validate_url_hygiene(url, allow_query)?;
    let (scheme, host, port) = canonical_origin(url)?;

    // Reject trailing-dot or ambiguous authority variations when host is not an IP literal.
    if host.ends_with('.') {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination authority with trailing dot is rejected.",
        ));
    }

    // Classify every resolved address after normalizing IPv4-mapped IPv6 and reject mixed/forbidden scopes.
    let mut scopes = BTreeSet::new();
    let mut pinned = Vec::with_capacity(addresses.len());
    for addr in addresses {
        let norm_ip = normalize_ip(addr.ip());
        let scope = classify_address_scope(norm_ip);
        if scope == AddressScope::Forbidden {
            return Err(PolicyError::new(
                "policy_denied",
                "Destination resolved to a forbidden link-local, metadata, or reserved IP address.",
            ));
        }
        scopes.insert(scope as u8);
        pinned.push(SocketAddr::new(norm_ip, port));
    }

    if scopes.len() != 1 {
        return Err(PolicyError::new(
            "policy_denied",
            "Destination resolved to mixed network address scopes.",
        ));
    }
    let single_scope = classify_address_scope(pinned[0].ip());

    match role {
        Role::ExternalIp => {
            if scheme != "https" || host != EXTERNAL_IP_HOST || port != 443 {
                return Err(PolicyError::new(
                    "policy_denied",
                    "External IP role permits only https://api.ipify.org.",
                ));
            }
            if url.path() != "/" && !url.path().is_empty() {
                return Err(PolicyError::new(
                    "policy_denied",
                    "External IP role permits only the root endpoint path.",
                ));
            }
            if single_scope != AddressScope::Public {
                return Err(PolicyError::new(
                    "policy_denied",
                    "External IP endpoint must resolve exclusively to public IP addresses.",
                ));
            }
            Ok(ApprovedTarget {
                url: url.clone(),
                host,
                port,
                scope: single_scope,
                pinned_addrs: pinned,
                max_response_bytes: EXTERNAL_IP_MAX_BYTES,
                timeout: EXTERNAL_IP_TIMEOUT,
            })
        }
        Role::FleetHttp {
            expected_origin,
            verified_tailnet,
        }
        | Role::Webhook {
            expected_origin,
            verified_tailnet,
        } => {
            let expected_url = Url::parse(expected_origin).map_err(|_| {
                PolicyError::new(
                    "policy_denied",
                    "Configured destination origin is not a valid URL.",
                )
            })?;
            validate_url_hygiene(&expected_url, false)?;
            let (exp_scheme, exp_host, exp_port) = canonical_origin(&expected_url)?;
            if scheme != exp_scheme || host != exp_host || port != exp_port {
                return Err(PolicyError::new(
                    "policy_denied",
                    "Destination URL does not match the configured origin.",
                ));
            }

            match single_scope {
                AddressScope::Public | AddressScope::Forbidden => {
                    return Err(PolicyError::new(
                        "policy_denied",
                        "Private destination role rejected a public or disallowed IP address.",
                    ));
                }
                AddressScope::Loopback => {}
                AddressScope::PrivateLan => {
                    if scheme != "https" {
                        return Err(PolicyError::new(
                            "policy_denied",
                            "Verified HTTPS is required outside loopback on private LANs.",
                        ));
                    }
                }
                AddressScope::Tailnet => {
                    if scheme != "https" && !*verified_tailnet {
                        return Err(PolicyError::new(
                            "policy_denied",
                            "Plaintext HTTP on tailnet addresses requires a verified encrypted tailnet path.",
                        ));
                    }
                }
            }

            let (max_response_bytes, timeout) = match role {
                Role::FleetHttp { .. } => (FLEET_HTTP_MAX_BYTES, FLEET_HTTP_DEFAULT_TIMEOUT),
                Role::Webhook { .. } => (WEBHOOK_MAX_BYTES, WEBHOOK_TIMEOUT),
                Role::ExternalIp => unreachable!(),
            };

            Ok(ApprovedTarget {
                url: url.clone(),
                host,
                port,
                scope: single_scope,
                pinned_addrs: pinned,
                max_response_bytes,
                timeout,
            })
        }
    }
}

/// Custom `reqwest` DNS resolver pinned exclusively to one [`ApprovedTarget`]'s validated addresses.
#[derive(Debug, Clone)]
pub struct PinnedTargetResolver {
    approved_host: String,
    pinned_addrs: Vec<SocketAddr>,
}

impl PinnedTargetResolver {
    /// Creates a [`PinnedTargetResolver`] locked to `target`'s host and validated addresses.
    ///
    /// Accepts `target: &ApprovedTarget`. Returns [`PinnedTargetResolver`]. Cannot fail.
    pub fn from_target(target: &ApprovedTarget) -> Self {
        Self {
            approved_host: target.host.clone(),
            pinned_addrs: target.pinned_addrs.clone(),
        }
    }
}

impl Resolve for PinnedTargetResolver {
    /// Returns the pre-validated pinned addresses only when `name` matches `approved_host`.
    ///
    /// Accepts `name: Name`. Returns a future yielding the pinned [`Addrs`] or failing with
    /// [`BlockedDestinationIpError`] if the connector requests any unexpected host.
    fn resolve(&self, name: Name) -> Resolving {
        let requested = name
            .as_str()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_ascii_lowercase();
        let expected = self.approved_host.clone();
        let addrs = self.pinned_addrs.clone();
        Box::pin(async move {
            if requested != expected || addrs.is_empty() {
                return Err(
                    Box::new(BlockedDestinationIpError) as Box<dyn std::error::Error + Send + Sync>
                );
            }
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

/// Maximum timeout permitted for [`Role::FleetHttp`] overrides (`60s`).
pub const FLEET_HTTP_MAX_TIMEOUT: Duration = Duration::from_secs(60);

/// Builds a strict `reqwest::Client` pinned to `target` with proxies and redirects disabled.
///
/// Accepts `target: &ApprovedTarget` and optional `timeout_override: Option<Duration>`.
/// Disables proxies (`no_proxy()`), disables redirects (`Policy::none()`), pins DNS exclusively
/// to `target.pinned_addrs`, and enforces bounded connect and total timeouts. Compression and
/// cookie stores are absent from the crate's `reqwest` feature set.
/// Returns `Ok(reqwest::Client)` or a content-free [`PolicyError`].
pub fn build_pinned_client(
    target: &ApprovedTarget,
    timeout_override: Option<Duration>,
) -> Result<reqwest::Client, PolicyError> {
    let max_cap = if target.max_response_bytes == FLEET_HTTP_MAX_BYTES {
        FLEET_HTTP_MAX_TIMEOUT
    } else {
        target.timeout
    };
    let effective_timeout = timeout_override
        .map(|d| d.min(max_cap))
        .unwrap_or(target.timeout)
        .max(Duration::from_millis(50));
    let resolver = Arc::new(PinnedTargetResolver::from_target(target));
    reqwest::Client::builder()
        .dns_resolver(resolver)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(effective_timeout)
        .timeout(effective_timeout)
        .build()
        .map_err(|_| PolicyError::new("policy_denied", "Failed to initialize pinned HTTP client."))
}

/// Streams a `reqwest::Response` body up to `max_bytes` regardless of `Content-Length`.
///
/// Accepts `mut resp: reqwest::Response` and `max_bytes: usize`.
/// Returns `Ok(Vec<u8>)` when the entire response fits within `max_bytes`, or a content-free
/// [`PolicyError`] if the body exceeds `max_bytes` or encounters a read error.
pub async fn read_bounded_body(
    mut resp: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, PolicyError> {
    if let Some(len) = resp.content_length()
        && len > max_bytes as u64
    {
        return Err(PolicyError::new(
            "response_too_large",
            "Remote response exceeded maximum permitted byte cap.",
        ));
    }

    let mut buf = Vec::with_capacity(max_bytes.min(4096));
    while let Some(chunk) = resp.chunk().await.map_err(|_| {
        PolicyError::new(
            "network_error",
            "Failed while reading remote response body.",
        )
    })? {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(PolicyError::new(
                "response_too_large",
                "Remote response exceeded maximum permitted byte cap.",
            ));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Validates and parses an [`Role::ExternalIp`] response body (at most 128 bytes, single public IP).
///
/// Accepts `body: &[u8]`. Rejects bodies larger than [`EXTERNAL_IP_MAX_BYTES`] (`128`), non-UTF-8
/// data, multi-token or empty text, and any non-public IP address. Returns `Ok(IpAddr)` on
/// success or a content-free [`PolicyError`] without echoing response bytes. Performs no I/O.
pub fn parse_external_ip_body(body: &[u8]) -> Result<IpAddr, PolicyError> {
    if body.len() > EXTERNAL_IP_MAX_BYTES {
        return Err(PolicyError::new(
            "response_too_large",
            "External IP response exceeded 128-byte cap.",
        ));
    }
    let text = std::str::from_utf8(body).map_err(|_| {
        PolicyError::new(
            "invalid_response",
            "External IP response was not valid UTF-8.",
        )
    })?;
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b.is_ascii_whitespace()) {
        return Err(PolicyError::new(
            "invalid_response",
            "External IP response did not contain a single IP address.",
        ));
    }
    let ip: IpAddr = trimmed.parse().map_err(|_| {
        PolicyError::new(
            "invalid_response",
            "External IP response was not a valid IP address.",
        )
    })?;
    let norm = normalize_ip(ip);
    if !is_public_ip(norm) {
        return Err(PolicyError::new(
            "policy_denied",
            "External IP response returned a non-public IP address.",
        ));
    }
    Ok(norm)
}

/// Performs an opt-in external IP lookup against `https://api.ipify.org` under [`Role::ExternalIp`].
///
/// Accepts `remaining_budget: Duration`. Resolves `api.ipify.org` once, validates every resolved
/// address via [`validate`], pins the approved addresses on the connector, enforces the 2s cap
/// and 128-byte streaming limit, and parses a single public IP address. Uses a fresh current-thread
/// Tokio runtime so plain passive invocations never allocate a runtime or thread pool.
/// Returns `Ok(String)` containing the canonical public IP or a content-free [`PolicyError`].
pub fn fetch_external_ip_sync(remaining_budget: Duration) -> Result<String, PolicyError> {
    let timeout = remaining_budget.min(EXTERNAL_IP_TIMEOUT);
    if timeout.is_zero() {
        return Err(PolicyError::new(
            "timeout",
            "External IP lookup budget exhausted before request.",
        ));
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| {
            PolicyError::new(
                "network_error",
                "Failed to initialize single-threaded runtime for external IP lookup.",
            )
        })?;

    rt.block_on(async move {
        let url = Url::parse(EXTERNAL_IP_ENDPOINT).map_err(|_| {
            PolicyError::new("policy_denied", "Failed to parse external IP endpoint.")
        })?;

        let lookup_res =
            tokio::time::timeout(timeout, tokio::net::lookup_host((EXTERNAL_IP_HOST, 443)))
                .await
                .map_err(|_| PolicyError::new("timeout", "External IP DNS lookup timed out."))?
                .map_err(|_| PolicyError::new("dns_failed", "External IP DNS lookup failed."))?;

        let resolved: Vec<SocketAddr> = lookup_res.collect();
        let target = validate(&Role::ExternalIp, &url, &resolved)?;
        let client = build_pinned_client(&target, Some(timeout))?;

        let resp = tokio::time::timeout(
            timeout,
            client
                .get(target.url.clone())
                .header(reqwest::header::ACCEPT, "text/plain")
                .send(),
        )
        .await
        .map_err(|_| PolicyError::new("timeout", "External IP request timed out."))?
        .map_err(|_| PolicyError::new("network_error", "External IP request failed."))?;

        if !resp.status().is_success() {
            return Err(PolicyError::new(
                "network_error",
                "External IP endpoint returned a non-success HTTP status.",
            ));
        }

        let body =
            tokio::time::timeout(timeout, read_bounded_body(resp, target.max_response_bytes))
                .await
                .map_err(|_| {
                    PolicyError::new("timeout", "External IP response read timed out.")
                })??;

        let ip = parse_external_ip_body(&body)?;
        Ok(ip.to_string())
    })
}

/// Validates `--webhook-url` syntax and URL hygiene offline before admitting any alert delivery.
///
/// Requires `http` or `https` scheme, valid non-empty host without trailing dot or ambiguous
/// authority characters, non-zero port, and no userinfo, fragments, or credential-like query keys.
/// Accepts `raw: &str`. Returns the parsed [`Url`] and canonical origin `scheme://host[:port]` on
/// success, or a content-free [`PolicyError`]. Performs no network I/O.
pub fn validate_webhook_url_syntax(raw: &str) -> Result<(Url, String), PolicyError> {
    let url = Url::parse(raw)
        .map_err(|_| PolicyError::new("invalid_usage", "Webhook URL is malformed."))?;
    validate_url_hygiene(&url, true)?;
    let (scheme, host, port) = canonical_origin(&url)?;
    if host.ends_with('.') {
        return Err(PolicyError::new(
            "invalid_usage",
            "Webhook URL authority with trailing dot is rejected.",
        ));
    }
    let host_part = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    let origin = format!("{scheme}://{host_part}:{port}");
    Ok((url, origin))
}

/// Delivers one bounded JSON alert payload via HTTP(S) `POST` under [`Role::Webhook`].
///
/// Enforces ADR-005 destination policy: resolves the webhook host once, validates every resolved
/// IP against `Role::Webhook` (loopback, private LAN with HTTPS, or verified encrypted tailnet),
/// pins approved addresses on the connector, disables redirects/proxies/cookies/decompression,
/// sends `Content-Type: application/json` plus optional `Authorization: Bearer <token>` only to
/// the validated origin, rejects `3xx` redirects and non-2xx responses without echoing URLs,
/// tokens, or bodies, caps response drainage at [`WEBHOOK_MAX_BYTES`] (`8 KiB`), and enforces the
/// hard `timeout` (`<= 2s`) across DNS, connect, send, and response drain.
/// Uses `shutdown_background()` so stalled DNS lookups can never hang teardown.
/// Accepts `raw_url: &str`, `payload: &[u8]`, optional `bearer_token: Option<&str>`,
/// `timeout: Duration`, and `verified_tailnet: bool`.
/// Returns `Ok(())` on 2xx delivery or a content-free [`PolicyError`].
pub fn deliver_webhook_json(
    raw_url: &str,
    payload: &[u8],
    bearer_token: Option<&str>,
    timeout: Duration,
    verified_tailnet: bool,
) -> Result<(), PolicyError> {
    let (url, expected_origin) = validate_webhook_url_syntax(raw_url)?;
    let effective_timeout = timeout.min(WEBHOOK_TIMEOUT);
    if effective_timeout.is_zero() {
        return Err(PolicyError::new(
            "delivery_failed",
            "Webhook delivery budget exhausted before dispatch.",
        ));
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| {
            PolicyError::new(
                "delivery_failed",
                "Failed to initialize runtime for webhook delivery.",
            )
        })?;

    let payload_owned = payload.to_vec();
    let token_owned = bearer_token.map(str::to_string);

    let outcome = rt.block_on(async move {
        let (_, host, port) = canonical_origin(&url)?;
        let deadline = tokio::time::Instant::now() + effective_timeout;

        let lookup_res =
            tokio::time::timeout_at(deadline, tokio::net::lookup_host((host.as_str(), port)))
                .await
                .map_err(|_| PolicyError::new("delivery_failed", "Webhook DNS lookup timed out."))?
                .map_err(|_| PolicyError::new("delivery_failed", "Webhook DNS lookup failed."))?;

        let resolved: Vec<SocketAddr> = lookup_res.collect();
        let target = validate(
            &Role::Webhook {
                expected_origin,
                verified_tailnet,
            },
            &url,
            &resolved,
        )?;

        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(PolicyError::new(
                "delivery_failed",
                "Webhook delivery timed out before connect.",
            ));
        }
        let client = build_pinned_client(&target, Some(remaining))?;

        let mut req = client
            .post(target.url.clone())
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(payload_owned);
        if let Some(tok) = token_owned.as_deref() {
            req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {tok}"));
        }

        let resp = tokio::time::timeout_at(deadline, req.send())
            .await
            .map_err(|_| {
                PolicyError::new("delivery_failed", "Webhook delivery request timed out.")
            })?
            .map_err(|_| PolicyError::new("delivery_failed", "Webhook HTTP delivery failed."))?;

        let status = resp.status();
        if status.is_redirection() {
            return Err(PolicyError::new(
                "policy_denied",
                "Webhook redirect was rejected by destination policy.",
            ));
        }

        let _body =
            tokio::time::timeout_at(deadline, read_bounded_body(resp, target.max_response_bytes))
                .await
                .map_err(|_| {
                    PolicyError::new("delivery_failed", "Webhook response read timed out.")
                })??;

        if !status.is_success() {
            return Err(PolicyError::new(
                "delivery_failed",
                "Webhook endpoint returned a non-success HTTP status.",
            ));
        }

        Ok(())
    });

    rt.shutdown_background();
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies `Role::ExternalIp` accepts strictly `https://api.ipify.org` with public IPs and rejects mixed DNS, private/metadata IPs, mapped IPv4 tricks, bad origins, userinfo, and fragments.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn external_ip_policy_enforces_exact_origin_and_public_scope() {
        let ok_url = Url::parse("https://api.ipify.org").expect("url");
        let pub_v4: SocketAddr = "104.26.13.205:443".parse().expect("pub v4");
        let pub_v6: SocketAddr = "[2606:4700:20::681a:dcd]:443".parse().expect("pub v6");
        let approved = validate(&Role::ExternalIp, &ok_url, &[pub_v4, pub_v6]).expect("approved");
        assert_eq!(approved.host, "api.ipify.org");
        assert_eq!(approved.port, 443);
        assert_eq!(approved.max_response_bytes, 128);
        assert_eq!(approved.timeout, Duration::from_secs(2));
        assert_eq!(approved.pinned_addrs.len(), 2);

        // Mixed DNS (public + private) must be rejected.
        let priv_v4: SocketAddr = "10.0.0.1:443".parse().expect("priv");
        assert!(validate(&Role::ExternalIp, &ok_url, &[pub_v4, priv_v4]).is_err());

        // IPv4-mapped IPv6 loopback / metadata / RFC1918 must be rejected.
        let mapped_lb: SocketAddr = "[::ffff:127.0.0.1]:443".parse().expect("mapped lb");
        let mapped_meta: SocketAddr = "[::ffff:169.254.169.254]:443".parse().expect("mapped meta");
        let meta_v4: SocketAddr = "169.254.169.254:443".parse().expect("meta");
        let link_v6: SocketAddr = "[fe80::1]:443".parse().expect("fe80");
        for bad_addr in [mapped_lb, mapped_meta, meta_v4, link_v6] {
            let err = validate(&Role::ExternalIp, &ok_url, &[bad_addr]).unwrap_err();
            assert_eq!(err.code, "policy_denied");
            assert!(!err.message.contains("169.254"));
            assert!(!err.message.contains("ipify"));
        }

        // Wrong scheme, host, port, path, query, userinfo, fragment must be rejected.
        for bad in [
            "http://api.ipify.org",
            "https://api.ipify.org:8443",
            "https://api.ipify.org.",
            "https://evil.example.com",
            "https://api.ipify.org/?format=json",
            "https://api.ipify.org/v2",
            "https://user:pass@api.ipify.org",
            "https://api.ipify.org#frag",
        ] {
            let u = Url::parse(bad).expect("parse");
            let err = validate(&Role::ExternalIp, &u, &[pub_v4]).unwrap_err();
            assert_eq!(err.code, "policy_denied", "expected denial for {bad}");
            assert!(
                !err.message.contains("evil.example.com") && !err.message.contains("pass"),
                "error leaked URL content: {}",
                err.message
            );
        }
    }

    /// Verifies `Role::FleetHttp` and `Role::Webhook` require private/local exact origins, enforce TLS outside loopback (except verified tailnet), and reject metadata/public/mixed scopes and URL credentials.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn private_roles_enforce_origin_tls_tailnet_and_scope_purity() {
        let lb_addr: SocketAddr = "127.0.0.1:7420".parse().expect("lb");
        let lan_addr: SocketAddr = "192.168.1.50:443".parse().expect("lan");
        let ula_addr: SocketAddr = "[fd12:3456:789a::1]:443".parse().expect("ula");
        let ts_v4: SocketAddr = "100.100.10.2:7420".parse().expect("ts v4");
        let ts_v6: SocketAddr = "[fd7a:115c:a1e0::1234]:7420".parse().expect("ts v6");
        let pub_addr: SocketAddr = "1.1.1.1:443".parse().expect("pub");

        // Loopback HTTP allowed.
        let lb_url = Url::parse("http://127.0.0.1:7420/v1/sysinfo").expect("lb url");
        let role_lb = Role::FleetHttp {
            expected_origin: "http://127.0.0.1:7420".to_string(),
            verified_tailnet: false,
        };
        let approved_lb = validate(&role_lb, &lb_url, &[lb_addr]).expect("loopback ok");
        assert_eq!(approved_lb.scope, AddressScope::Loopback);
        assert_eq!(approved_lb.max_response_bytes, FLEET_HTTP_MAX_BYTES);

        // Private LAN requires HTTPS.
        let lan_http = Url::parse("http://node.lan/v1/sysinfo").expect("lan http");
        let lan_https = Url::parse("https://node.lan/v1/sysinfo").expect("lan https");
        assert!(
            validate(
                &Role::FleetHttp {
                    expected_origin: "http://node.lan".to_string(),
                    verified_tailnet: false,
                },
                &lan_http,
                &[lan_addr],
            )
            .is_err()
        );
        assert!(
            validate(
                &Role::FleetHttp {
                    expected_origin: "https://node.lan".to_string(),
                    verified_tailnet: false,
                },
                &lan_https,
                &[lan_addr, ula_addr],
            )
            .is_ok()
        );

        // Tailnet HTTP rejected unless verified_tailnet == true.
        let ts_http = Url::parse("http://gb1.ts.net:7420/v1/sysinfo").expect("ts http");
        assert!(
            validate(
                &Role::FleetHttp {
                    expected_origin: "http://gb1.ts.net:7420".to_string(),
                    verified_tailnet: false,
                },
                &ts_http,
                &[ts_v4],
            )
            .is_err()
        );
        let ts_ok = validate(
            &Role::FleetHttp {
                expected_origin: "http://gb1.ts.net:7420".to_string(),
                verified_tailnet: true,
            },
            &ts_http,
            &[ts_v4, ts_v6],
        )
        .expect("verified tailnet ok");
        assert_eq!(ts_ok.scope, AddressScope::Tailnet);

        // Webhook: public IP, mixed scopes (tailnet + LAN), origin mismatch, query token rejected.
        let wh_url = Url::parse("https://hooks.lan/alert").expect("wh");
        let wh_role = Role::Webhook {
            expected_origin: "https://hooks.lan".to_string(),
            verified_tailnet: true,
        };
        assert!(validate(&wh_role, &wh_url, &[pub_addr]).is_err());
        assert!(validate(&wh_role, &wh_url, &[lan_addr, ts_v4]).is_err());

        let wh_token = Url::parse("https://hooks.lan/alert?token=supersecret").expect("wh tok");
        let tok_err = validate(&wh_role, &wh_token, &[lan_addr]).unwrap_err();
        assert!(!tok_err.message.contains("supersecret"));

        let wh_ok = validate(&wh_role, &wh_url, &[lan_addr]).expect("wh ok");
        assert_eq!(wh_ok.max_response_bytes, WEBHOOK_MAX_BYTES);
    }

    /// Verifies `parse_external_ip_body` enforces the 128-byte cap, single-IP format, and public IP check without leaking body text.
    ///
    /// Accepts no arguments. Panics on assertion failure.
    #[test]
    fn external_ip_body_enforces_128_byte_cap_and_public_ip() {
        assert_eq!(
            parse_external_ip_body(b"1.1.1.1\n").expect("valid v4"),
            "1.1.1.1".parse::<IpAddr>().unwrap()
        );
        assert_eq!(
            parse_external_ip_body(b"2606:4700:4700::1111").expect("valid v6"),
            "2606:4700:4700::1111".parse::<IpAddr>().unwrap()
        );

        // 129-byte reply must be rejected!
        let oversize = vec![b'1'; 129];
        let err = parse_external_ip_body(&oversize).unwrap_err();
        assert_eq!(err.code, "response_too_large");

        // Private / loopback / metadata / documentation / multi-IP replies must be rejected without leaking body.
        for bad in [
            b"127.0.0.1".as_slice(),
            b"169.254.169.254".as_slice(),
            b"198.51.100.42".as_slice(),
            b"10.0.0.5".as_slice(),
            b"::ffff:192.168.1.1".as_slice(),
            b"1.1.1.1 8.8.8.8".as_slice(),
            b"<html>secret_body_marker</html>".as_slice(),
        ] {
            let err = parse_external_ip_body(bad).unwrap_err();
            assert!(!err.message.contains("secret_body_marker"));
        }
    }
}
