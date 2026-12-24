//! Module: glassbox-cli `sysinfo` bounded HTTP/1 server parser, constant-time bearer auth, and `Role::FleetHttp` fleet client.
//! File: sysinfo/http.rs.
//! Responsibility: Provide constant-time token comparison (`ct_eq`), zeroizing non-Debug `SecretToken`, bounded pure-Rust HTTP/1 request parsing (`<= 8 KiB` headers, `2s` deadline, single bodyless `GET /v1/sysinfo`, no upgrades/pipelining/forwarded trust), and `Role::FleetHttp` client polling with pinned connect and HwRAM rebasing.

use crate::calc::net_policy::{
    FLEET_HTTP_MAX_BYTES, Role, build_pinned_client, is_tailnet_range_ip, read_bounded_body,
    validate,
};
use crate::sysinfo::fleet::HostResult;
use crate::sysinfo::frame::{
    CollectorKind, ERR_INVALID_TOKEN_NAME, ERR_MISSING_CREDENTIAL, Frame, FrameError, HostFrame,
    HostStatus, format_utc_rfc3339, now_utc_unix_ms, sanitize_message,
};
use crate::sysinfo::plan::Plan;
use crate::sysinfo::render::encode_json;
use crate::sysinfo::ssh::parse_remote_glassbox_json;
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use url::Url;

/// Canonical read-only endpoint path served by `glassbox sysinfo --serve`.
pub const SYSINFO_ENDPOINT_PATH: &str = "/v1/sysinfo";

/// Maximum simultaneous HTTP/1 connections accepted by `--serve` (`16`).
pub const MAX_HTTP_CONNECTIONS: usize = 16;

/// Maximum HTTP/1 request header block size in bytes (`8 KiB`).
pub const MAX_HTTP_HEADER_BYTES: usize = 8 * 1024;

/// Maximum number of HTTP/1 header lines accepted on a single request (`64`).
const MAX_HTTP_HEADER_COUNT: usize = 64;

/// Hard read deadline for receiving a complete HTTP/1 request (`2s`).
pub const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(2);

/// Hard write timeout for flushing a single HTTP/1 response (`2s`).
pub const HTTP_WRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum encoded JSON response body size served by `--serve` (`1 MiB`).
pub const MAX_HTTP_RESPONSE_BYTES: usize = 1024 * 1024;

/// Non-serializable, non-Debug bearer token handle that zeroizes its buffer on `Drop`.
#[derive(Clone)]
pub struct SecretToken {
    bytes: Vec<u8>,
}

impl SecretToken {
    /// Wraps a non-empty secret byte vector in a zeroizing [`SecretToken`].
    ///
    /// Accepts `bytes: Vec<u8>`. Returns `Some(SecretToken)` when non-empty, `None` if empty.
    /// Performs no I/O and cannot panic.
    pub fn new(bytes: Vec<u8>) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        Some(Self { bytes })
    }

    /// Returns the raw secret bytes for constant-time comparison or outbound header attachment.
    ///
    /// Accepts `&self`. Returns `&[u8]`. Cannot fail.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Compares `candidate` against this secret in constant time using [`ct_eq`].
    ///
    /// Accepts `&self` and `candidate: &[u8]`. Returns `true` iff lengths and every byte match.
    pub fn matches(&self, candidate: &[u8]) -> bool {
        ct_eq(&self.bytes, candidate)
    }
}

impl fmt::Debug for SecretToken {
    /// Redacts secret token contents from any debug formatting output.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SecretToken([REDACTED])")
    }
}

impl Drop for SecretToken {
    /// Overwrites token memory with zeroes using volatile writes before deallocation.
    fn drop(&mut self) {
        for slot in &mut self.bytes {
            // SAFETY: `slot` is a valid aligned mutable reference to owned memory inside `self.bytes`.
            unsafe {
                std::ptr::write_volatile(slot, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Compares two byte slices in constant time without short-circuiting on byte or length mismatch.
///
/// Uses `std::hint::black_box` to prevent compiler optimization into an early-exit branch.
/// Accepts `a: &[u8]` and `b: &[u8]`. Returns `true` iff `a == b`. Performs no I/O and cannot fail.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let len_diff = std::hint::black_box(a.len() ^ b.len());
    let mut diff: u8 = u8::from(len_diff != 0);
    for i in 0..max_len {
        let x = if i < a.len() { a[i] } else { 0 };
        let y = if i < b.len() { b[i] } else { 0 };
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// Validates an HTTP `Authorization` header against an optional required [`SecretToken`].
///
/// When `expected` is `None`, returns `true` (authentication not configured).
/// When `expected` is `Some(secret)`, requires an exact `Bearer <token>` header value (no query
/// tokens, no extra whitespace, constant-time comparison). Performs no I/O and cannot fail.
pub fn authorize_bearer_header(auth_header: Option<&str>, expected: Option<&SecretToken>) -> bool {
    let Some(secret) = expected else {
        return true;
    };
    let Some(raw) = auth_header else {
        return false;
    };
    let Some(candidate) = raw.strip_prefix("Bearer ") else {
        return false;
    };
    if candidate.is_empty() {
        return false;
    }
    secret.matches(candidate.as_bytes())
}

/// Parsed single bodyless HTTP/1 request validated against all framing and upgrade guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttp1Request {
    /// Uppercase/raw HTTP method token (for example `"GET"`).
    pub method: String,
    /// Exact raw request target (for example `"/v1/sysinfo"`).
    pub target: String,
    /// Optional single `Authorization` header value (never taken from URL query parameters).
    pub authorization: Option<String>,
}

/// Error returned while reading or parsing an HTTP/1 request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Http1ReadError {
    /// Client closed the socket before sending any bytes.
    EmptyEof,
    /// Request header read exceeded [`HTTP_READ_TIMEOUT`] (`2s`).
    Timeout,
    /// Header block exceeded [`MAX_HTTP_HEADER_BYTES`] (`8 KiB`).
    HeadersTooLarge,
    /// Malformed request line/header, HTTP upgrade, body, or pipelined trailing bytes.
    BadRequest(&'static str),
}

/// Parses a complete raw HTTP/1 header buffer (terminated by `\r\n\r\n`) strictly with zero body,
/// zero upgrades, and zero pipelined trailing bytes.
///
/// Ignores all forwarded trust headers (`X-Forwarded-For`, `X-Forwarded-Proto`, `Forwarded`).
/// Accepts `raw: &[u8]`. Returns [`ParsedHttp1Request`] or [`Http1ReadError`]. Performs no I/O.
pub fn parse_http1_request(raw: &[u8]) -> Result<ParsedHttp1Request, Http1ReadError> {
    if raw.len() > MAX_HTTP_HEADER_BYTES {
        return Err(Http1ReadError::HeadersTooLarge);
    }
    let Some(end_idx) = find_header_end(raw) else {
        return Err(Http1ReadError::BadRequest(
            "Incomplete HTTP/1 request header block.",
        ));
    };
    let header_end = end_idx + 4;
    // Reject pipelined second requests or unexpected request body bytes!
    if header_end < raw.len() {
        return Err(Http1ReadError::BadRequest(
            "Request bodies and HTTP pipelining are not permitted.",
        ));
    }

    let head_bytes = &raw[..end_idx];
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|_| Http1ReadError::BadRequest("HTTP/1 request headers must be valid UTF-8."))?;

    let mut lines = head_str.split("\r\n");
    let Some(req_line) = lines.next() else {
        return Err(Http1ReadError::BadRequest("Missing HTTP/1 request line."));
    };
    if req_line.is_empty() || req_line.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(Http1ReadError::BadRequest("Malformed HTTP/1 request line."));
    }

    let mut parts = req_line.split(' ');
    let method = parts
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_uppercase()))
        .ok_or(Http1ReadError::BadRequest("Invalid HTTP method."))?;
    let target = parts
        .next()
        .filter(|s| !s.is_empty())
        .ok_or(Http1ReadError::BadRequest("Missing HTTP request target."))?;
    let version = parts
        .next()
        .ok_or(Http1ReadError::BadRequest("Missing HTTP version."))?;
    if parts.next().is_some() {
        return Err(Http1ReadError::BadRequest(
            "Unexpected extra tokens on HTTP request line.",
        ));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(Http1ReadError::BadRequest(
            "Unsupported HTTP protocol version (only HTTP/1.0 and HTTP/1.1 accepted).",
        ));
    }

    let mut authorization: Option<String> = None;
    let mut saw_content_length = false;
    let mut header_count = 0usize;

    for line in lines {
        if line.is_empty() {
            return Err(Http1ReadError::BadRequest(
                "Unexpected empty line inside HTTP header block.",
            ));
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADER_COUNT {
            return Err(Http1ReadError::HeadersTooLarge);
        }
        // Reject obs-fold (line starting with whitespace).
        if line.starts_with(' ') || line.starts_with('\t') {
            return Err(Http1ReadError::BadRequest(
                "Folded HTTP headers are not permitted.",
            ));
        }
        let Some((raw_name, raw_val)) = line.split_once(':') else {
            return Err(Http1ReadError::BadRequest("Malformed HTTP header line."));
        };
        if raw_name.is_empty() || raw_name.bytes().any(|b| !is_http_token_byte(b)) {
            return Err(Http1ReadError::BadRequest("Invalid HTTP header name."));
        }
        if raw_val
            .bytes()
            .any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
        {
            return Err(Http1ReadError::BadRequest(
                "Control character in HTTP header value.",
            ));
        }
        let val = raw_val.trim_matches([' ', '\t']);

        if raw_name.eq_ignore_ascii_case("upgrade") {
            return Err(Http1ReadError::BadRequest(
                "HTTP protocol upgrades are rejected.",
            ));
        }
        if raw_name.eq_ignore_ascii_case("connection") {
            for tok in val.split(',') {
                if tok.trim().eq_ignore_ascii_case("upgrade") {
                    return Err(Http1ReadError::BadRequest(
                        "HTTP Connection: upgrade is rejected.",
                    ));
                }
            }
        }
        if raw_name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(Http1ReadError::BadRequest(
                "Transfer-Encoding is rejected on bodyless read-only requests.",
            ));
        }
        if raw_name.eq_ignore_ascii_case("content-length") {
            if saw_content_length || val != "0" {
                return Err(Http1ReadError::BadRequest(
                    "Non-zero or duplicate Content-Length is rejected.",
                ));
            }
            saw_content_length = true;
        }
        if raw_name.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return Err(Http1ReadError::BadRequest(
                    "Duplicate Authorization headers are rejected.",
                ));
            }
            authorization = Some(val.to_string());
        }
        // Forwarded headers (`X-Forwarded-For`, `X-Forwarded-Proto`, `Forwarded`, etc.) are intentionally ignored.
    }

    Ok(ParsedHttp1Request {
        method: method.to_string(),
        target: target.to_string(),
        authorization,
    })
}

/// Finds the starting byte offset of `\r\n\r\n` inside `buf`.
fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// Checks whether a byte is a valid RFC 9110 HTTP header token byte.
fn is_http_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

/// Reads one bounded HTTP/1 request from `stream` within `read_timeout` and `<= 8 KiB`.
///
/// Accepts `stream: &mut S` and `read_timeout: Duration`.
/// Returns [`ParsedHttp1Request`] or [`Http1ReadError`].
pub async fn read_http1_request<S>(
    stream: &mut S,
    read_timeout: Duration,
) -> Result<ParsedHttp1Request, Http1ReadError>
where
    S: AsyncRead + Unpin,
{
    let deadline = tokio::time::Instant::now() + read_timeout;
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];

    loop {
        if find_header_end(&buf).is_some() {
            break;
        }
        if buf.len() > MAX_HTTP_HEADER_BYTES {
            return Err(Http1ReadError::HeadersTooLarge);
        }
        let read_res = tokio::time::timeout_at(deadline, stream.read(&mut chunk)).await;
        match read_res {
            Err(_) => return Err(Http1ReadError::Timeout),
            Ok(Err(_)) => {
                return if buf.is_empty() {
                    Err(Http1ReadError::EmptyEof)
                } else {
                    Err(Http1ReadError::BadRequest(
                        "I/O error while reading HTTP/1 request.",
                    ))
                };
            }
            Ok(Ok(0)) => {
                return if buf.is_empty() {
                    Err(Http1ReadError::EmptyEof)
                } else {
                    Err(Http1ReadError::BadRequest(
                        "Connection closed before HTTP/1 headers completed.",
                    ))
                };
            }
            Ok(Ok(n)) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > MAX_HTTP_HEADER_BYTES {
                    // If headers already ended within 8 KiB, trailing bytes are pipelining/body (400);
                    // otherwise the header block itself exceeded 8 KiB (431).
                    if let Some(pos) = find_header_end(&buf)
                        && pos + 4 <= MAX_HTTP_HEADER_BYTES
                    {
                        return Err(Http1ReadError::BadRequest(
                            "Request bodies and HTTP pipelining are not permitted.",
                        ));
                    }
                    return Err(Http1ReadError::HeadersTooLarge);
                }
            }
        }
    }

    parse_http1_request(&buf)
}

/// Writes one complete HTTP/1.1 JSON response with `Connection: close` and `Cache-Control: no-store`.
///
/// Accepts `stream`, `status_code`, `reason_phrase`, `www_authenticate_bearer`, and `body`.
/// Applies [`HTTP_WRITE_TIMEOUT`] so stalled clients cannot tie up server resources.
pub async fn write_http1_response<S>(
    stream: &mut S,
    status_code: u16,
    reason_phrase: &str,
    www_authenticate_bearer: bool,
    body: &[u8],
) where
    S: AsyncWrite + Unpin,
{
    let mut header = String::with_capacity(192);
    header.push_str(&format!(
        "HTTP/1.1 {status_code} {reason_phrase}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    ));
    if www_authenticate_bearer {
        header.push_str("WWW-Authenticate: Bearer\r\n");
    }
    header.push_str("\r\n");

    let deadline = tokio::time::Instant::now() + HTTP_WRITE_TIMEOUT;
    let _ = tokio::time::timeout_at(deadline, async {
        let _ = stream.write_all(header.as_bytes()).await;
        let _ = stream.write_all(body).await;
        let _ = stream.flush().await;
        let _ = stream.shutdown().await;
    })
    .await;
}

/// Encodes a sanitized `glassbox.sysinfo/v1` error JSON body for an HTTP error response.
pub fn encode_http_error_body(code: &str, message: &str) -> Vec<u8> {
    let err_frame = Frame::error(code, message, None, None, None);
    encode_json(&err_frame, false).unwrap_or_else(|_| {
        b"{\"schema\":\"glassbox.sysinfo/v1\",\"schema_version\":1,\"kind\":\"error\",\"ok\":false,\"health\":\"unknown\",\"warnings\":[],\"error\":{\"code\":\"collection_failed\",\"message\":\"Internal serialization error.\"},\"hosts\":[],\"alerts\":[]}\n".to_vec()
    })
}

/// Writes an immediate `429 Too Many Requests` response when `--serve` reaches `16` concurrent connections.
pub async fn write_429_saturated<S>(stream: &mut S)
where
    S: AsyncWrite + Unpin,
{
    let body = encode_http_error_body(
        "rate_limited",
        "Too many concurrent connections (limit 16).",
    );
    write_http1_response(stream, 429, "Too Many Requests", false, &body).await;
}

/// Handles one accepted HTTP/1 connection end-to-end: bounded parse, constant-time auth BEFORE any
/// cache/ring/timer/hardware work, exact `GET /v1/sysinfo` dispatch, and `Connection: close`.
///
/// Accepts `stream`, optional `expected_token`, `read_timeout`, and async `fetch_snapshot` closure
/// invoked ONLY after auth, path, and method validation succeed. Returns the HTTP status code written
/// (or `0` if the client closed immediately with zero bytes).
pub async fn handle_http1_connection<S, F, Fut>(
    mut stream: S,
    expected_token: Option<&SecretToken>,
    read_timeout: Duration,
    fetch_snapshot: F,
) -> u16
where
    S: AsyncRead + AsyncWrite + Unpin,
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<Arc<Vec<u8>>, String>>,
{
    let req = match read_http1_request(&mut stream, read_timeout).await {
        Ok(req) => req,
        Err(Http1ReadError::EmptyEof) => return 0,
        Err(Http1ReadError::Timeout) => {
            let body =
                encode_http_error_body("request_timeout", "HTTP request header read timed out.");
            write_http1_response(&mut stream, 408, "Request Timeout", false, &body).await;
            return 408;
        }
        Err(Http1ReadError::HeadersTooLarge) => {
            let body = encode_http_error_body(
                "headers_too_large",
                "HTTP request headers exceeded 8 KiB cap.",
            );
            write_http1_response(
                &mut stream,
                431,
                "Request Header Fields Too Large",
                false,
                &body,
            )
            .await;
            return 431;
        }
        Err(Http1ReadError::BadRequest(msg)) => {
            let body = encode_http_error_body("bad_request", msg);
            write_http1_response(&mut stream, 400, "Bad Request", false, &body).await;
            return 400;
        }
    };

    // Auth BEFORE touching cache, ring, timers, or hardware probes!
    if !authorize_bearer_header(req.authorization.as_deref(), expected_token) {
        let body = encode_http_error_body(
            "unauthorized",
            "Missing or invalid Bearer authentication token.",
        );
        write_http1_response(&mut stream, 401, "Unauthorized", true, &body).await;
        return 401;
    }

    // Serve exact `/v1/sysinfo` path only (reject query strings and unknown paths with 404).
    if req.target != SYSINFO_ENDPOINT_PATH {
        let body = encode_http_error_body(
            "not_found",
            "Endpoint not found; only GET /v1/sysinfo is served.",
        );
        write_http1_response(&mut stream, 404, "Not Found", false, &body).await;
        return 404;
    }

    if req.method != "GET" {
        let body = encode_http_error_body(
            "method_not_allowed",
            "Method not allowed; use GET /v1/sysinfo.",
        );
        write_http1_response(&mut stream, 405, "Method Not Allowed", false, &body).await;
        return 405;
    }

    match fetch_snapshot().await {
        Ok(bytes) if bytes.len() <= MAX_HTTP_RESPONSE_BYTES => {
            write_http1_response(&mut stream, 200, "OK", false, &bytes).await;
            200
        }
        Ok(_) => {
            let body = encode_http_error_body(
                "collection_failed",
                "Telemetry snapshot exceeded 1 MiB HTTP response limit.",
            );
            write_http1_response(&mut stream, 503, "Service Unavailable", false, &body).await;
            503
        }
        Err(msg) => {
            let body = encode_http_error_body("collection_failed", &sanitize_message(&msg));
            write_http1_response(&mut stream, 503, "Service Unavailable", false, &body).await;
            503
        }
    }
}

/// Checks whether the local host has a corroborated active Tailscale tunnel interface suitable
/// for plaintext encrypted tailnet egress (`ADR-005`: address range alone is never sufficient).
pub fn verify_local_tailnet_egress() -> bool {
    #[cfg(target_os = "linux")]
    {
        use crate::hardware::classify::classify_net_interface;
        use crate::hardware::facts::NetKind;
        use crate::hardware::linux::net::query_local_interface_addrs;
        use std::path::Path;

        let addrs = query_local_interface_addrs();
        for (name, (ipv4, ipv6)) in &addrs {
            let iface_dir = Path::new("/sys/class/net").join(name);
            let is_tun = iface_dir.join("tun_flags").exists()
                || std::fs::read_to_string(iface_dir.join("type"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    == Some(65534);
            if !is_tun {
                continue;
            }
            let oper = std::fs::read_to_string(iface_dir.join("operstate"))
                .ok()
                .map(|s| s.trim().to_ascii_lowercase());
            if oper.as_deref() == Some("down") {
                continue;
            }
            let kind = classify_net_interface(name, false, false, false, None, ipv4, ipv6);
            if kind == NetKind::Tailscale {
                return true;
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Builds a sanitized error [`HostResult`] for an HTTP fleet host without leaking URLs, tokens, or bodies.
fn make_http_host_error(
    host_id: &str,
    status: HostStatus,
    elapsed_ms: u64,
    code: &str,
    message: &str,
) -> HostResult {
    HostResult {
        host_id: host_id.to_string(),
        frame: HostFrame {
            id: host_id.to_string(),
            collector: CollectorKind::Http,
            status,
            at: format_utc_rfc3339(now_utc_unix_ms()),
            boot_id: None,
            elapsed_ms,
            metrics: Vec::new(),
            error: Some(FrameError {
                code: sanitize_message(code),
                message: sanitize_message(message),
                hint: None,
                span: None,
                did_you_mean: None,
            }),
        },
        eval_metrics: Vec::new(),
        facts: None,
        warnings: Vec::new(),
    }
}

/// Normalizes a configured fleet HTTP URL into `(request_url, expected_origin, host, port)`.
///
/// Accepts `http://host[:port]` or `http://host[:port]/v1/sysinfo` (and `https://` equivalents).
/// Rejects unexpected paths, query strings, userinfo, and fragments without echoing the URL.
fn normalize_fleet_http_url(
    raw_url: &str,
) -> Result<(Url, String, String, u16), (&'static str, &'static str)> {
    let mut url = Url::parse(raw_url).map_err(|_| {
        (
            "policy_denied",
            "Configured HTTP fleet endpoint URL is malformed.",
        )
    })?;
    let scheme = url.scheme().to_string();
    if scheme != "http" && scheme != "https" {
        return Err((
            "policy_denied",
            "Configured HTTP fleet endpoint uses a disallowed scheme.",
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err((
            "policy_denied",
            "Configured HTTP fleet endpoint must not embed credentials.",
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err((
            "policy_denied",
            "Configured HTTP fleet endpoint must not include query parameters or fragments.",
        ));
    }
    let raw_host = url.host_str().filter(|h| !h.is_empty()).ok_or((
        "policy_denied",
        "Configured HTTP fleet endpoint is missing a host.",
    ))?;
    let host = raw_host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    let port = url.port_or_known_default().filter(|&p| p != 0).ok_or((
        "policy_denied",
        "Configured HTTP fleet endpoint has an invalid port.",
    ))?;

    match url.path() {
        "" | "/" => url.set_path(SYSINFO_ENDPOINT_PATH),
        SYSINFO_ENDPOINT_PATH => {}
        _ => {
            return Err((
                "policy_denied",
                "Configured HTTP fleet endpoint path must be empty, '/', or '/v1/sysinfo'.",
            ));
        }
    }

    let host_part = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let expected_origin = format!("{scheme}://{host_part}:{port}");
    Ok((url, expected_origin, host, port))
}

/// Polls one remote fleet host over `GET /v1/sysinfo` using [`Role::FleetHttp`], pinned connect,
/// optional bearer auth resolved strictly at use from `token_env`, and HwRAM rebasing.
///
/// Enforces the single hard `deadline`, `1 MiB` response body cap, `4096`-field / `256 B`-string
/// caps, and zero URL/token/body leakage in diagnostics. Stamps `collector: CollectorKind::Http`.
pub async fn poll_http_host(
    fleet: &str,
    host_id: &str,
    raw_url: &str,
    token_env: Option<&str>,
    plan: &Plan,
    deadline: Instant,
    _total_timeout: Duration,
) -> HostResult {
    let started = Instant::now();

    let (request_url, expected_origin, host, port) = match normalize_fleet_http_url(raw_url) {
        Ok(tuple) => tuple,
        Err((code, msg)) => return make_http_host_error(host_id, HostStatus::Error, 0, code, msg),
    };

    // Resolve optional bearer token strictly at use; never echo secret or variable contents.
    let bearer_token: Option<SecretToken> = if let Some(var_name) = token_env {
        if crate::models::validate_env_var_name(var_name).is_err() {
            return make_http_host_error(
                host_id,
                HostStatus::Error,
                0,
                ERR_INVALID_TOKEN_NAME,
                "Configured HTTP host token_env is not a valid environment variable name.",
            );
        }
        match std::env::var(var_name) {
            Ok(val) if !val.trim().is_empty() => SecretToken::new(val.into_bytes()),
            _ => {
                return make_http_host_error(
                    host_id,
                    HostStatus::Error,
                    0,
                    ERR_MISSING_CREDENTIAL,
                    "Required bearer token environment variable for HTTP fleet host is unset or empty.",
                );
            }
        }
    } else {
        None
    };

    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return make_http_host_error(
            host_id,
            HostStatus::Offline,
            0,
            "timeout",
            "HTTP fleet host poll deadline expired before DNS lookup.",
        );
    }
    let tokio_deadline = tokio::time::Instant::now() + remaining;

    let lookup_res = match tokio::time::timeout_at(
        tokio_deadline,
        tokio::net::lookup_host((host.as_str(), port)),
    )
    .await
    {
        Err(_) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Offline,
                elapsed,
                "timeout",
                "HTTP fleet host DNS lookup timed out.",
            );
        }
        Ok(Err(_)) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Offline,
                elapsed,
                "http_failed",
                "HTTP fleet host DNS lookup failed.",
            );
        }
        Ok(Ok(addrs)) => addrs.collect::<Vec<SocketAddr>>(),
    };

    let all_tailnet =
        !lookup_res.is_empty() && lookup_res.iter().all(|a| is_tailnet_range_ip(a.ip()));
    let verified_tailnet = all_tailnet && verify_local_tailnet_egress();

    let approved = match validate(
        &Role::FleetHttp {
            expected_origin,
            verified_tailnet,
        },
        &request_url,
        &lookup_res,
    ) {
        Ok(target) => target,
        Err(policy_err) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Error,
                elapsed,
                policy_err.code,
                policy_err.message,
            );
        }
    };

    let rem_connect = deadline.saturating_duration_since(Instant::now());
    if rem_connect.is_zero() {
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return make_http_host_error(
            host_id,
            HostStatus::Offline,
            elapsed,
            "timeout",
            "HTTP fleet host deadline expired before connect.",
        );
    }

    let client = match build_pinned_client(&approved, Some(rem_connect)) {
        Ok(c) => c,
        Err(err) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Error,
                elapsed,
                err.code,
                err.message,
            );
        }
    };

    let mut req = client
        .get(approved.url.clone())
        .header(reqwest::header::ACCEPT, "application/json");
    if let Some(secret) = bearer_token.as_ref()
        && let Ok(tok_str) = std::str::from_utf8(secret.as_bytes())
    {
        req = req.header(reqwest::header::AUTHORIZATION, format!("Bearer {tok_str}"));
    }

    let resp = match tokio::time::timeout_at(tokio_deadline, req.send()).await {
        Err(_) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Offline,
                elapsed,
                "timeout",
                "HTTP fleet host request timed out.",
            );
        }
        Ok(Err(_)) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Offline,
                elapsed,
                "http_failed",
                "Failed to connect to remote sysinfo HTTP endpoint.",
            );
        }
        Ok(Ok(r)) => r,
    };

    let status = resp.status();
    if status.is_redirection() {
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return make_http_host_error(
            host_id,
            HostStatus::Error,
            elapsed,
            "policy_denied",
            "HTTP fleet endpoint redirect rejected by destination policy.",
        );
    }

    if status.as_u16() == 401 || status.as_u16() == 403 {
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return make_http_host_error(
            host_id,
            HostStatus::Error,
            elapsed,
            "auth_failed",
            "Remote sysinfo HTTP endpoint rejected authentication.",
        );
    }
    if status.as_u16() == 429 {
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return make_http_host_error(
            host_id,
            HostStatus::Error,
            elapsed,
            "rate_limited",
            "Remote sysinfo HTTP endpoint connection limit saturated.",
        );
    }
    if status.as_u16() == 503 {
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return make_http_host_error(
            host_id,
            HostStatus::Error,
            elapsed,
            "remote_failed",
            "Remote sysinfo HTTP endpoint failed to collect telemetry.",
        );
    }
    if status.as_u16() != 200 {
        let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        return make_http_host_error(
            host_id,
            HostStatus::Error,
            elapsed,
            "remote_failed",
            "Remote sysinfo HTTP endpoint returned a non-200 HTTP status.",
        );
    }

    let body_bytes = match tokio::time::timeout_at(
        tokio_deadline,
        read_bounded_body(resp, FLEET_HTTP_MAX_BYTES),
    )
    .await
    {
        Err(_) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            return make_http_host_error(
                host_id,
                HostStatus::Offline,
                elapsed,
                "timeout",
                "Timed out reading remote sysinfo HTTP response body.",
            );
        }
        Ok(Err(err)) => {
            let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let code = if err.code == "response_too_large" {
                "invalid_payload"
            } else {
                err.code
            };
            return make_http_host_error(host_id, HostStatus::Error, elapsed, code, err.message);
        }
        Ok(Ok(bytes)) => bytes,
    };

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let body_str = match std::str::from_utf8(&body_bytes) {
        Ok(s) => s,
        Err(_) => {
            return make_http_host_error(
                host_id,
                HostStatus::Error,
                elapsed_ms,
                "invalid_payload",
                "Remote sysinfo HTTP response was not valid UTF-8.",
            );
        }
    };

    match parse_remote_glassbox_json(fleet, host_id, body_str, 0, elapsed_ms, plan) {
        Ok(mut outcome) => {
            outcome.host_frame.collector = CollectorKind::Http;
            HostResult {
                host_id: host_id.to_string(),
                frame: outcome.host_frame,
                eval_metrics: outcome.eval_metrics,
                facts: outcome.facts,
                warnings: outcome.warnings,
            }
        }
        Err((code, msg)) => make_http_host_error(host_id, HostStatus::Error, elapsed_ms, code, msg),
    }
}

/// Exposed test-only wrapper validating `Role::FleetHttp` URL normalization without network I/O.
#[cfg(test)]
pub(crate) fn _test_net_policy_role_check(
    raw_url: &str,
    addrs: &[SocketAddr],
    verified_tailnet: bool,
) -> Result<crate::calc::net_policy::ApprovedTarget, String> {
    let (url, expected_origin, _, _) =
        normalize_fleet_http_url(raw_url).map_err(|(c, m)| format!("{c}: {m}"))?;
    validate(
        &Role::FleetHttp {
            expected_origin,
            verified_tailnet,
        },
        &url,
        addrs,
    )
    .map_err(|e| format!("{}: {}", e.code, e.message))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ct_eq_matches_exact_and_rejects_mismatch_and_length_diffs() {
        assert!(ct_eq(b"secret-token-123", b"secret-token-123"));
        assert!(!ct_eq(b"secret-token-123", b"secret-token-124"));
        assert!(!ct_eq(b"secret-token-123", b"secret-token-12"));
        assert!(!ct_eq(b"a", b"ab"));
        assert!(ct_eq(b"", b""));
    }

    #[test]
    fn secret_token_debug_is_redacted_and_bearer_auth_strict() {
        let tok = SecretToken::new(b"top-secret-xyz".to_vec()).expect("token");
        let dbg = format!("{tok:?}");
        assert!(!dbg.contains("top-secret-xyz"));
        assert!(dbg.contains("REDACTED"));

        assert!(authorize_bearer_header(
            Some("Bearer top-secret-xyz"),
            Some(&tok)
        ));
        assert!(!authorize_bearer_header(
            Some("bearer top-secret-xyz"),
            Some(&tok)
        ));
        assert!(!authorize_bearer_header(
            Some("Bearer  top-secret-xyz"),
            Some(&tok)
        ));
        assert!(!authorize_bearer_header(
            Some("Basic dXNlcjpwYXNz"),
            Some(&tok)
        ));
        assert!(!authorize_bearer_header(None, Some(&tok)));
        assert!(authorize_bearer_header(None, None));
    }

    #[test]
    fn http1_parser_accepts_clean_get_and_rejects_upgrades_pipelining_bodies_oversize() {
        let ok = parse_http1_request(
            b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1:7420\r\nAuthorization: Bearer abc\r\nX-Forwarded-For: 10.0.0.1\r\n\r\n",
        )
        .expect("valid request");
        assert_eq!(ok.method, "GET");
        assert_eq!(ok.target, "/v1/sysinfo");
        assert_eq!(ok.authorization.as_deref(), Some("Bearer abc"));

        // Upgrade header rejected.
        assert!(matches!(
            parse_http1_request(b"GET /v1/sysinfo HTTP/1.1\r\nUpgrade: websocket\r\n\r\n"),
            Err(Http1ReadError::BadRequest(_))
        ));
        // Connection: upgrade rejected.
        assert!(matches!(
            parse_http1_request(
                b"GET /v1/sysinfo HTTP/1.1\r\nConnection: keep-alive, Upgrade\r\n\r\n"
            ),
            Err(Http1ReadError::BadRequest(_))
        ));
        // Pipelining rejected.
        assert!(matches!(
            parse_http1_request(
                b"GET /v1/sysinfo HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/sysinfo HTTP/1.1\r\n\r\n"
            ),
            Err(Http1ReadError::BadRequest(_))
        ));
        // Non-zero Content-Length rejected.
        assert!(matches!(
            parse_http1_request(b"GET /v1/sysinfo HTTP/1.1\r\nContent-Length: 5\r\n\r\n"),
            Err(Http1ReadError::BadRequest(_))
        ));
        // Transfer-Encoding rejected.
        assert!(matches!(
            parse_http1_request(b"GET /v1/sysinfo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"),
            Err(Http1ReadError::BadRequest(_))
        ));
        // Duplicate Authorization rejected.
        assert!(matches!(
            parse_http1_request(
                b"GET /v1/sysinfo HTTP/1.1\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n"
            ),
            Err(Http1ReadError::BadRequest(_))
        ));
        // Oversize (> 8 KiB) rejected.
        let mut huge = b"GET /v1/sysinfo HTTP/1.1\r\nX-Pad: ".to_vec();
        huge.extend(std::iter::repeat_n(b'a', MAX_HTTP_HEADER_BYTES));
        huge.extend_from_slice(b"\r\n\r\n");
        assert_eq!(
            parse_http1_request(&huge),
            Err(Http1ReadError::HeadersTooLarge)
        );
    }

    #[test]
    fn fleet_http_url_normalization_and_policy_checks() {
        let lb: SocketAddr = "127.0.0.1:7420".parse().unwrap();
        let target = _test_net_policy_role_check("http://127.0.0.1:7420", &[lb], false)
            .expect("loopback normalized");
        assert_eq!(target.url.path(), "/v1/sysinfo");

        // Query tokens rejected.
        assert!(
            _test_net_policy_role_check("http://127.0.0.1:7420/v1/sysinfo?token=abc", &[lb], false)
                .is_err()
        );
        // Unexpected path rejected.
        assert!(_test_net_policy_role_check("http://127.0.0.1:7420/admin", &[lb], false).is_err());
    }
}
