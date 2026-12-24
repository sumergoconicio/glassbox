//! Module: glassbox-cli `sysinfo` Wave 6 lazy `--serve` and mixed SSH+HTTP fleet integration tests (`SI-V-13`).
//! File: tests/sysinfo_serve.rs.
//! Responsibility: Verify exclusive `--serve` flag conflicts, bind safety gates (wildcard/public/LAN/unverified tailnet exit `64`), `--token-env` name (`64`) vs missing value (`1`), constant-time Bearer auth before work (`401`), `404`/`405`/`400` upgrade+pipelining/`431` oversize/`408` slow headers, concurrent `GET /v1/sysinfo` coalescing + `1s` cache expiry, optional `--ring` + `--idle-sleep` stopping polling and restarting fresh, `unix:<abs-path>` `0700`/`0600` private socket cleanup, and mixed SSH+HTTP fleet ordering and profile export.

use serde_json::Value;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct SandboxDir {
    path: PathBuf,
}

impl SandboxDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../sandbox")
            .join(format!(
                "test-sysinfo-serve-{label}-{}-{id}",
                std::process::id()
            ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create sandbox dir");
        Self {
            path: fs::canonicalize(&dir).unwrap_or(dir),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write_private(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&full, bytes).expect("write private");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&full, fs::Permissions::from_mode(0o600)).expect("chmod 0600");
        }
        full
    }

    #[cfg(unix)]
    fn write_executable(&self, rel: &str, script: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(&full, script).expect("write exec");
        fs::set_permissions(&full, fs::Permissions::from_mode(0o700)).expect("chmod 0700");
        full
    }
}

impl Drop for SandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Short `/tmp` sandbox strictly for Unix domain sockets so paths stay under the 104-byte `sun_path` limit.
#[cfg(unix)]
struct ShortUnixDir {
    path: PathBuf,
}

#[cfg(unix)]
impl ShortUnixDir {
    fn new(mode: u32) -> Self {
        use std::os::unix::fs::PermissionsExt;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let base = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        let path = base.join(format!("gb-sv-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir(&path).expect("create short unix dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).expect("chmod unix dir");
        Self { path }
    }
}

#[cfg(unix)]
impl Drop for ShortUnixDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Child guard ensuring spawned `--serve` processes always receive `SIGTERM` and are reaped.
struct ServerGuard {
    child: Child,
}

impl ServerGuard {
    fn stop_and_wait(mut self) -> std::process::ExitStatus {
        #[cfg(unix)]
        {
            // SAFETY: sends SIGTERM to the owned child process for graceful shutdown.
            unsafe {
                libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = self.child.kill();
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                return status;
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                return self.child.wait().expect("reap killed child");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn glassbox_bin() -> &'static str {
    env!("CARGO_BIN_EXE_glassbox")
}

fn litx_bin() -> &'static str {
    env!("CARGO_BIN_EXE_litx")
}

fn run_bin(
    bin: &str,
    args: &[&str],
    home: &Path,
    cfg_dir: Option<&Path>,
    extra_env: &[(&str, &str)],
    prepend_path: Option<&Path>,
) -> Output {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("HOME", home)
        .env_remove("XDG_CONFIG_HOME")
        .env("NO_COLOR", "1");
    if let Some(cfg) = cfg_dir {
        cmd.env("GLASSBOX_CONFIG_DIR", cfg);
    } else {
        cmd.env_remove("GLASSBOX_CONFIG_DIR");
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    if let Some(bin_dir) = prepend_path {
        let orig_path = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{orig_path}", bin_dir.display()));
    }
    cmd.output().expect("execute binary")
}

/// Spawns `glassbox sysinfo --serve ...` on `127.0.0.1:0` and reads the bound `SocketAddr` from stderr.
fn spawn_loopback_server(
    args: &[&str],
    home: &Path,
    extra_env: &[(&str, &str)],
) -> (ServerGuard, SocketAddr) {
    let mut cmd = Command::new(glassbox_bin());
    cmd.args(args)
        .env("HOME", home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("GLASSBOX_CONFIG_DIR")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().expect("spawn --serve");
    let stderr = child.stderr.take().expect("stderr");
    let mut reader = BufReader::new(stderr);
    let mut line = String::new();
    let mut bound: Option<SocketAddr> = None;

    for _ in 0..20 {
        line.clear();
        let n = reader.read_line(&mut line).expect("read stderr line");
        if n == 0 {
            break;
        }
        if let Some(pos) = line.find("http://") {
            let addr_str = line[pos + 7..].trim();
            if let Ok(addr) = addr_str.parse::<SocketAddr>() {
                bound = Some(addr);
                break;
            }
        }
    }

    // Drain remaining stderr in background so the child can never block on pipe writes.
    std::thread::spawn(move || {
        let mut sink = String::new();
        let _ = reader.read_to_string(&mut sink);
    });

    let addr = bound.expect("server printed bound http://127.0.0.1:<port> address");
    (ServerGuard { child }, addr)
}

/// Sends a raw HTTP/1 request over TCP and returns `(status_code, headers_lower, body)`.
fn raw_http_tcp(addr: SocketAddr, request: &[u8]) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .expect("write timeout");
    stream.write_all(request).expect("write req");
    stream.flush().expect("flush");
    read_http_response(&mut stream)
}

fn read_http_response<R: Read>(stream: &mut R) -> (u16, String, Vec<u8>) {
    let mut buf = Vec::new();
    let _ = stream.read_to_end(&mut buf);
    let sep = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("response contains CRLFCRLF");
    let head = std::str::from_utf8(&buf[..sep]).expect("utf8 head");
    let status_line = head.lines().next().expect("status line");
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("parse status");
    let body = buf[sep + 4..].to_vec();
    (code, head.to_ascii_lowercase(), body)
}

#[test]
fn serve_cli_validation_bind_gates_and_credential_errors() {
    let sb = SandboxDir::new("validation");

    // Flags requiring --serve must exit 64.
    for bad in [
        &["sysinfo", "--bind", "127.0.0.1:7420"][..],
        &["sysinfo", "--token-env", "GB_TOK"][..],
        &["sysinfo", "--ring", "5m"][..],
        &["sysinfo", "--idle-sleep", "5m"][..],
        // --serve exclusive conflicts must exit 64.
        &["sysinfo", "--serve", "--fleet"][..],
        &["sysinfo", "--serve", "--hosts", "node1"][..],
        &["sysinfo", "--serve", "--export-profile"][..],
        &["sysinfo", "--serve", "--record", "/tmp/h.jsonl"][..],
        &["sysinfo", "--serve", "--state-file", "/tmp/s.json"][..],
        &["sysinfo", "--serve", "--alert-dir", "/tmp/a"][..],
        &["sysinfo", "--serve", "--on-alert", "/bin/true"][..],
        &[
            "sysinfo",
            "--serve",
            "--webhook-url",
            "http://127.0.0.1:9999/h",
        ][..],
        &["sysinfo", "--serve", "--top", "5"][..],
        &["sysinfo", "--serve", "--ports"][..],
        &["sysinfo", "--serve", "--firewall"][..],
        &["sysinfo", "--serve", "--external-ip"][..],
        &["sysinfo", "--serve", "--sample", "200ms"][..],
        &["sysinfo", "--serve", "--watch"][..],
        &["sysinfo", "--serve", "--window", "5m"][..],
        &["sysinfo", "--serve", "--output-dir", "/tmp/o"][..],
        &["sysinfo", "--serve", "--format", "json"][..],
        &["sysinfo", "--serve", "--json"][..],
        &["sysinfo", "--serve", "--idle-sleep", "1m"][..],
        &["sysinfo", "--serve", "--interval", "1s"][..],
        &["sysinfo", "--serve", "--ring", "1s", "--interval", "5s"][..],
    ] {
        let out = run_bin(glassbox_bin(), bad, sb.path(), None, &[], None);
        assert_eq!(
            out.status.code(),
            Some(64),
            "expected exit 64 for {:?}, got {:?}\nstderr: {}",
            bad,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Invalid token env var name -> exit 64 (`invalid_token_name`).
    let bad_tok_name = run_bin(
        glassbox_bin(),
        &["sysinfo", "--serve", "--token-env", "123-BAD=SECRET"],
        sb.path(),
        None,
        &[],
        None,
    );
    assert_eq!(bad_tok_name.status.code(), Some(64));
    assert!(
        String::from_utf8_lossy(&bad_tok_name.stderr).contains("invalid_token_name")
            || String::from_utf8_lossy(&bad_tok_name.stderr).contains("environment variable")
    );

    // Missing token env var value -> exit 1 (`missing_credential`).
    let missing_tok = run_bin(
        glassbox_bin(),
        &[
            "sysinfo",
            "--serve",
            "--bind",
            "127.0.0.1:0",
            "--token-env",
            "GB_UNSET_SERVE_TOKEN_XYZ",
        ],
        sb.path(),
        None,
        &[],
        None,
    );
    assert_eq!(missing_tok.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&missing_tok.stderr).contains("missing_credential"));

    // Empty token env var value -> exit 1 (`missing_credential`).
    let empty_tok = run_bin(
        glassbox_bin(),
        &[
            "sysinfo",
            "--serve",
            "--bind",
            "127.0.0.1:0",
            "--token-env",
            "GB_EMPTY_SERVE_TOKEN_XYZ",
        ],
        sb.path(),
        None,
        &[("GB_EMPTY_SERVE_TOKEN_XYZ", "   ")],
        None,
    );
    assert_eq!(empty_tok.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&empty_tok.stderr).contains("missing_credential"));

    // Wildcard, public, RFC1918 LAN, and unverified tailnet binds -> exit 64 (`unsafe_bind`).
    for bad_bind in [
        "0.0.0.0:7420",
        "[::]:7420",
        "8.8.8.8:7420",
        "192.168.1.50:7420",
        "100.64.1.2:7420",
        "unix:relative/path.sock",
    ] {
        let out = run_bin(
            glassbox_bin(),
            &[
                "sysinfo",
                "--serve",
                "--bind",
                bad_bind,
                "--token-env",
                "GB_TEST_TOK",
            ],
            sb.path(),
            None,
            &[("GB_TEST_TOK", "super-secret")],
            None,
        );
        assert_eq!(
            out.status.code(),
            Some(64),
            "expected exit 64 unsafe_bind for {bad_bind}, got {:?}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("unsafe_bind"),
            "expected unsafe_bind code for {bad_bind}"
        );
    }
}

#[test]
fn serve_http1_auth_methods_framing_coalescing_and_cache_ttl() {
    let sb = SandboxDir::new("http1");
    let token = "test-bearer-secret-987654";

    let (server, addr) = spawn_loopback_server(
        &[
            "sysinfo",
            "--serve",
            "--bind",
            "127.0.0.1:0",
            "--token-env",
            "GB_TEST_SERVE_TOK",
            "--select",
            "hw:local:L2:mem:*",
        ],
        sb.path(),
        &[("GB_TEST_SERVE_TOK", token)],
    );

    // 1. Missing auth -> 401 with WWW-Authenticate: Bearer.
    let (code, head, body) =
        raw_http_tcp(addr, b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert_eq!(code, 401);
    assert!(head.contains("www-authenticate: bearer"));
    assert!(head.contains("connection: close"));
    assert!(!String::from_utf8_lossy(&body).contains(token));

    // 2. Wrong auth -> 401.
    let (code, _, _) = raw_http_tcp(
        addr,
        b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong-token\r\n\r\n",
    );
    assert_eq!(code, 401);

    // 3. Query string token without Authorization header -> 401 (URL tokens NEVER accepted!).
    let query_req = format!("GET /v1/sysinfo?token={token} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    let (code, _, _) = raw_http_tcp(addr, query_req.as_bytes());
    assert_eq!(code, 401);

    // 4. Unknown path and query string with valid auth -> 404.
    let req_404 = format!(
        "GET /v1/other HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\n"
    );
    let (code, _, _) = raw_http_tcp(addr, req_404.as_bytes());
    assert_eq!(code, 404);

    // 5. Wrong HTTP method with valid auth -> 405.
    let req_405 = format!(
        "POST /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\n"
    );
    let (code, _, _) = raw_http_tcp(addr, req_405.as_bytes());
    assert_eq!(code, 405);

    // 6. HTTP Upgrade rejected with 400.
    let req_upg = format!(
        "GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
    );
    let (code, _, _) = raw_http_tcp(addr, req_upg.as_bytes());
    assert_eq!(code, 400);

    // 7. Pipelined second request rejected with 400.
    let req_pipe = format!(
        "GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\nGET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    );
    let (code, _, _) = raw_http_tcp(addr, req_pipe.as_bytes());
    assert_eq!(code, 400);

    // 8. Oversize headers (> 8 KiB) rejected with 431.
    let mut huge = format!(
        "GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nX-Pad: "
    )
    .into_bytes();
    huge.extend(std::iter::repeat_n(b'a', 8200));
    huge.extend_from_slice(b"\r\n\r\n");
    let (code, _, _) = raw_http_tcp(addr, &huge);
    assert_eq!(code, 431);

    // 9. Slow incomplete header times out cleanly with 408 (~2s).
    {
        let mut slow =
            TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("slow conn");
        slow.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("read timeout");
        slow.write_all(b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            .expect("partial write");
        slow.flush().expect("flush");
        let (code, _, _) = read_http_response(&mut slow);
        assert_eq!(code, 408);
    }

    // 10. 17th concurrent connection when 16 are held open receives 429 Too Many Requests!
    {
        let mut held = Vec::with_capacity(16);
        for _ in 0..16 {
            let mut s =
                TcpStream::connect_timeout(&addr, Duration::from_secs(2)).expect("hold conn");
            s.write_all(b"GET /v1/sysinfo ").expect("partial");
            s.flush().expect("flush");
            held.push(s);
        }
        std::thread::sleep(Duration::from_millis(60));
        let (code, _, _) =
            raw_http_tcp(addr, b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert_eq!(code, 429, "17th concurrent connection must receive 429");
        drop(held);
        std::thread::sleep(Duration::from_millis(60));
    }

    // 11. Concurrent authorized GET /v1/sysinfo coalesces and serves cached response for 1s TTL!
    let valid_req = format!(
        "GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\n"
    );
    let mut handles = Vec::new();
    for _ in 0..6 {
        let req_bytes = valid_req.clone().into_bytes();
        handles.push(std::thread::spawn(move || raw_http_tcp(addr, &req_bytes)));
    }
    let mut timestamps = Vec::new();
    for h in handles {
        let (code, head, body) = h.join().expect("join");
        assert_eq!(code, 200);
        assert!(head.contains("cache-control: no-store"));
        let val: Value = serde_json::from_slice(&body).expect("valid sysinfo JSON");
        assert_eq!(val["schema"], "glassbox.sysinfo/v1");
        assert_eq!(val["kind"], "snapshot");
        assert_eq!(val["ok"], true);
        // Verify fixed --select filter took effect (every metric is L2:mem).
        let metrics = val["hosts"][0]["metrics"].as_array().expect("metrics");
        assert!(!metrics.is_empty());
        for m in metrics {
            assert!(
                m["address"].as_str().unwrap_or("").contains(":L2:mem:"),
                "unexpected unfiltered metric: {m}"
            );
        }
        timestamps.push(val["at"].as_str().expect("at").to_string());
    }
    // All 6 concurrent reads got the exact same coalesced/cached timestamp!
    assert!(
        timestamps.iter().all(|t| t == &timestamps[0]),
        "expected coalesced identical timestamps, got {timestamps:?}"
    );

    // Wait > 1s cache TTL -> next request produces a fresh timestamp.
    std::thread::sleep(Duration::from_millis(1150));
    let (code, _, body2) = raw_http_tcp(addr, valid_req.as_bytes());
    assert_eq!(code, 200);
    let val2: Value = serde_json::from_slice(&body2).expect("valid post-ttl JSON");
    assert_ne!(
        val2["at"].as_str().unwrap(),
        timestamps[0].as_str(),
        "expected fresh snapshot after 1s monotonic cache expiry"
    );

    // Clean SIGTERM exit 0.
    let status = server.stop_and_wait();
    assert_eq!(status.code(), Some(0));
}

#[test]
fn serve_ring_idle_sleep_stops_polling_and_restarts_fresh() {
    let sb = SandboxDir::new("ring-idle");
    let token = "ring-idle-secret-123";
    let (server, addr) = spawn_loopback_server(
        &[
            "sysinfo",
            "--serve",
            "--bind",
            "127.0.0.1:0",
            "--token-env",
            "GB_RING_TOK",
            "--ring",
            "10s",
            "--interval",
            "80ms",
            "--max-ring-mb",
            "1",
            "--idle-sleep",
            "300ms",
            "--select",
            "hw:local:L5:mem:local:agg:ring",
        ],
        sb.path(),
        &[("GB_RING_TOK", token)],
    );

    // Send unauthorized request and wait 180ms: MUST NOT wake ring or increment slots!
    let (code, _, _) = raw_http_tcp(
        addr,
        b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong\r\n\r\n",
    );
    assert_eq!(code, 401);
    std::thread::sleep(Duration::from_millis(180));

    let valid_req = format!(
        "GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\n\r\n"
    );
    let extract_slots_used = |body: &[u8]| -> u64 {
        let v: Value = serde_json::from_slice(body).expect("json");
        v["hosts"][0]["metrics"]
            .as_array()
            .expect("metrics")
            .iter()
            .find(|m| m["field"] == "slots_used")
            .and_then(|m| m["value"].as_u64())
            .expect("slots_used metric present")
    };

    // First authorized request wakes ring fresh -> slots_used == 1!
    let (code, _, body1) = raw_http_tcp(addr, valid_req.as_bytes());
    assert_eq!(code, 200);
    assert_eq!(
        extract_slots_used(&body1),
        1,
        "first authorized wake must start fresh with 1 ring slot"
    );

    // Wait 200ms while awake (interval 80ms) -> ring accumulates >= 2 slots!
    std::thread::sleep(Duration::from_millis(200));
    let (code, _, body2) = raw_http_tcp(addr, valid_req.as_bytes());
    assert_eq!(code, 200);
    assert!(
        extract_slots_used(&body2) >= 2,
        "awake ring must continue polling at interval"
    );

    // Wait 450ms (> idle_sleep 300ms) with no authorized requests -> ring sleeps & clears state!
    std::thread::sleep(Duration::from_millis(450));

    // Next authorized request MUST wake fresh with slots_used == 1!
    let (code, _, body3) = raw_http_tcp(addr, valid_req.as_bytes());
    assert_eq!(code, 200);
    assert_eq!(
        extract_slots_used(&body3),
        1,
        "after idle_sleep expiry, ring must reset baselines and restart fresh at 1 slot"
    );

    let status = server.stop_and_wait();
    assert_eq!(status.code(), Some(0));
}

#[cfg(unix)]
#[test]
fn serve_unix_socket_enforces_0700_0600_no_overwrite_and_cleans_owned_inode() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    let sb = SandboxDir::new("unix-sock");

    // 1. Parent directory broader than 0700 (0755) -> rejected with exit 64 (`unsafe_bind`).
    let wide_dir = ShortUnixDir::new(0o755);
    let wide_sock = format!("unix:{}", wide_dir.path.join("s.sock").display());
    let wide_out = run_bin(
        glassbox_bin(),
        &["sysinfo", "--serve", "--bind", &wide_sock],
        sb.path(),
        None,
        &[],
        None,
    );
    assert_eq!(wide_out.status.code(), Some(64));
    assert!(String::from_utf8_lossy(&wide_out.stderr).contains("unsafe_bind"));

    // 2. Existing path at socket location -> refused with exit 1 (`publication_failed`), file preserved!
    let priv_dir = ShortUnixDir::new(0o700);
    let existing = priv_dir.path.join("existing.sock");
    fs::write(&existing, b"do-not-overwrite").expect("seed existing");
    let existing_bind = format!("unix:{}", existing.display());
    let exist_out = run_bin(
        glassbox_bin(),
        &["sysinfo", "--serve", "--bind", &existing_bind],
        sb.path(),
        None,
        &[],
        None,
    );
    assert_eq!(exist_out.status.code(), Some(1));
    assert_eq!(fs::read(&existing).expect("preserved"), b"do-not-overwrite");

    // 3. Valid 0700 parent + fresh socket -> mode 0600, serves GET /v1/sysinfo, unlinks on SIGTERM!
    let sock_path = priv_dir.path.join("sysinfo.sock");
    let sock_bind = format!("unix:{}", sock_path.display());
    let child = Command::new(glassbox_bin())
        .args(["sysinfo", "--serve", "--bind", &sock_bind])
        .env("HOME", sb.path())
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("GLASSBOX_CONFIG_DIR")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn unix serve");

    let ready_deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < ready_deadline && !sock_path.exists() {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(sock_path.exists(), "unix socket was not created");

    let guard = ServerGuard { child };
    let mode = fs::symlink_metadata(&sock_path)
        .expect("sock meta")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "unix socket must have mode 0600");

    let mut ustream = UnixStream::connect(&sock_path).expect("connect unix socket");
    ustream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    ustream
        .write_all(b"GET /v1/sysinfo HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .expect("write unix req");
    ustream.flush().expect("flush unix");
    let (code, _, body) = read_http_response(&mut ustream);
    assert_eq!(code, 200);
    let val: Value = serde_json::from_slice(&body).expect("valid unix json");
    assert_eq!(val["schema"], "glassbox.sysinfo/v1");
    assert_eq!(val["ok"], true);

    let status = guard.stop_and_wait();
    assert_eq!(status.code(), Some(0));
    assert!(
        !sock_path.exists(),
        "owned unix socket must be unlinked on clean SIGTERM shutdown"
    );
}

#[cfg(unix)]
#[test]
fn mixed_ssh_and_http_fleet_preserves_order_collectors_redaction_and_export() {
    let sb = SandboxDir::new("mixed-fleet");
    let token = "fleet-http-sentinel-secret-999";

    // Start a real loopback `--serve` instance acting as the HTTP fleet member.
    let (server, addr) = spawn_loopback_server(
        &[
            "sysinfo",
            "--serve",
            "--bind",
            "127.0.0.1:0",
            "--token-env",
            "GB_HTTP_NODE_TOK",
        ],
        sb.path(),
        &[("GB_HTTP_NODE_TOK", token)],
    );

    // Generate one valid local snapshot JSON once to feed our fake SSH peers.
    let snap_out = run_bin(
        glassbox_bin(),
        &["sysinfo", "--format", "json"],
        sb.path(),
        None,
        &[],
        None,
    );
    assert!(matches!(snap_out.status.code(), Some(0 | 2)));
    let snap_file = sb.write_private("ssh_snapshot.json", &snap_out.stdout);

    // Fake `ssh` executable returning the valid glassbox snapshot for SSH peers.
    let bin_dir = sb.path().join("bin");
    fs::create_dir_all(&bin_dir).expect("bin dir");
    let fake_ssh_script = format!(
        "#!/bin/sh\ncat >/dev/null\ncat '{}'\nexit 0\n",
        snap_file.display()
    );
    sb.write_executable("bin/ssh", &fake_ssh_script);

    // Configure mixed SSH + HTTP + SSH fleet in strict input order.
    let cfg_dir = sb.path().join("cfg");
    fs::create_dir_all(&cfg_dir).expect("cfg dir");
    let fleet_json = serde_json::json!({
        "schema_version": 1,
        "fleet": "mixed",
        "hosts": [
            { "id": "ssh-alpha", "transport": "ssh", "alias": "ssh-alpha" },
            { "id": "http-beta", "transport": "http", "url": format!("http://{addr}"), "token_env": "GB_HTTP_NODE_TOK" },
            { "id": "ssh-gamma", "transport": "ssh", "alias": "ssh-gamma" }
        ]
    });
    sb.write_private(
        "cfg/fleet.json",
        serde_json::to_string_pretty(&fleet_json)
            .unwrap()
            .as_bytes(),
    );

    // 1. Mixed fleet polling via both `glassbox` and `litx` aliases!
    for bin in [glassbox_bin(), litx_bin()] {
        let out = run_bin(
            bin,
            &["sysinfo", "--fleet", "--format", "json"],
            sb.path(),
            Some(&cfg_dir),
            &[("GB_HTTP_NODE_TOK", token)],
            Some(&bin_dir),
        );
        assert!(
            matches!(out.status.code(), Some(0 | 2)),
            "expected exit 0/2 for mixed fleet, got {:?}\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid fleet json");
        assert_eq!(parsed["kind"], "fleet");
        let hosts = parsed["hosts"].as_array().expect("hosts array");
        assert_eq!(hosts.len(), 3);
        assert_eq!(hosts[0]["id"], "ssh-alpha");
        assert_eq!(hosts[0]["collector"], "glassbox");
        assert_eq!(hosts[1]["id"], "http-beta");
        assert_eq!(hosts[1]["collector"], "http");
        assert_eq!(hosts[2]["id"], "ssh-gamma");
        assert_eq!(hosts[2]["collector"], "glassbox");

        // Verify HwRAM addresses on the HTTP host are rebased onto `hw:mixed:...:http-beta:...`!
        let http_metrics = hosts[1]["metrics"].as_array().expect("http metrics");
        assert!(!http_metrics.is_empty());
        for m in http_metrics {
            let addr_str = m["address"].as_str().unwrap_or("");
            assert!(
                addr_str.starts_with("hw:mixed:") && addr_str.contains(":http-beta:"),
                "HTTP host metric address was not rebased: {addr_str}"
            );
        }
    }

    // 2. Wrong bearer token -> partial fleet exit 2, auth_failed error, ZERO secret/URL leakage!
    let bad_auth_out = run_bin(
        glassbox_bin(),
        &["sysinfo", "--fleet", "--format", "json"],
        sb.path(),
        Some(&cfg_dir),
        &[("GB_HTTP_NODE_TOK", "wrong-secret-sentinel-777")],
        Some(&bin_dir),
    );
    assert_eq!(bad_auth_out.status.code(), Some(2));
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&bad_auth_out.stdout),
        String::from_utf8_lossy(&bad_auth_out.stderr)
    );
    assert!(!combined.contains("wrong-secret-sentinel-777"));
    assert!(!combined.contains(token));
    assert!(!combined.contains(&format!("http://{addr}")));
    let bad_val: Value = serde_json::from_slice(&bad_auth_out.stdout).expect("json");
    assert_eq!(bad_val["hosts"][1]["id"], "http-beta");
    assert_eq!(bad_val["hosts"][1]["status"], "error");
    assert_eq!(bad_val["hosts"][1]["error"]["code"], "auth_failed");

    // 3. Missing token env var -> partial fleet exit 2, missing_credential!
    let missing_auth_out = run_bin(
        glassbox_bin(),
        &["sysinfo", "--fleet", "--format", "json"],
        sb.path(),
        Some(&cfg_dir),
        &[],
        Some(&bin_dir),
    );
    assert_eq!(missing_auth_out.status.code(), Some(2));
    let miss_val: Value = serde_json::from_slice(&missing_auth_out.stdout).expect("json");
    assert_eq!(miss_val["hosts"][1]["error"]["code"], "missing_credential");

    // 4. Mixed SSH + HTTP `--fleet --export-profile` exports all 3 profiles in order!
    let exp_out = run_bin(
        glassbox_bin(),
        &["sysinfo", "--fleet", "--export-profile"],
        sb.path(),
        Some(&cfg_dir),
        &[("GB_HTTP_NODE_TOK", token)],
        Some(&bin_dir),
    );
    assert_eq!(exp_out.status.code(), Some(0));
    let reg: Value = serde_json::from_slice(&exp_out.stdout).expect("registry json");
    assert_eq!(reg["schema_version"], 1);
    let profiles = reg["profiles"].as_array().expect("profiles");
    assert_eq!(profiles.len(), 3);
    assert_eq!(profiles[0]["profile_id"], "ssh-alpha");
    assert_eq!(profiles[1]["profile_id"], "http-beta");
    assert_eq!(profiles[2]["profile_id"], "ssh-gamma");

    let status = server.stop_and_wait();
    assert_eq!(status.code(), Some(0));
}

/// Regression test for `final-serve-bind-discards-configured-auth`: explicit loopback `--bind`
/// without CLI `--token-env` MUST still honor `serve.token_env` from `sysinfo.json`.
#[test]
fn final_serve_explicit_loopback_bind_preserves_sysinfo_json_auth() {
    let sb = SandboxDir::new("cfg-auth");
    let cfg_dir = sb.path().join("cfg");
    fs::create_dir_all(&cfg_dir).expect("create cfg dir");
    let token = "cfg-auth-secret-9988";

    sb.write_private(
        "cfg/sysinfo.json",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "serve": {
                "token_env": "GB_CFG_SERVE_TOK"
            }
        }))
        .unwrap()
        .as_bytes(),
    );

    let mut cmd = Command::new(glassbox_bin());
    cmd.args(["sysinfo", "--serve", "--bind", "127.0.0.1:0"])
        .env("HOME", sb.path())
        .env_remove("XDG_CONFIG_HOME")
        .env("GLASSBOX_CONFIG_DIR", &cfg_dir)
        .env("GB_CFG_SERVE_TOK", token)
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().expect("spawn --serve with sysinfo.json auth");
    let stderr = child.stderr.take().expect("stderr");
    let mut reader = BufReader::new(stderr);
    let mut line = String::new();
    let mut bound: Option<SocketAddr> = None;
    for _ in 0..20 {
        line.clear();
        let n = reader.read_line(&mut line).expect("read stderr line");
        if n == 0 {
            break;
        }
        if let Some(pos) = line.find("http://") {
            let addr_str = line[pos + 7..].trim();
            if let Ok(addr) = addr_str.parse::<SocketAddr>() {
                bound = Some(addr);
                break;
            }
        }
    }
    std::thread::spawn(move || {
        let mut sink = String::new();
        let _ = reader.read_to_string(&mut sink);
    });
    let server = ServerGuard { child };
    let addr = bound.expect("server printed bound http://127.0.0.1:<port> address");

    // 1. Unauthenticated GET MUST return 401!
    let (code_unauth, headers_unauth, _) = raw_http_tcp(
        addr,
        b"GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(
        code_unauth, 401,
        "explicit --bind 127.0.0.1:0 must enforce sysinfo.json serve.token_env"
    );
    assert!(headers_unauth.contains("www-authenticate: bearer"));

    // 2. Valid Bearer token returns 200 with valid sysinfo JSON!
    let req_ok = format!(
        "GET /v1/sysinfo HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    );
    let (code_ok, _, body_ok) = raw_http_tcp(addr, req_ok.as_bytes());
    assert_eq!(code_ok, 200);
    let parsed: Value = serde_json::from_slice(&body_ok).expect("valid sysinfo json");
    assert_eq!(parsed["schema"], "glassbox.sysinfo/v1");
    assert_eq!(parsed["ok"], true);

    let status = server.stop_and_wait();
    assert_eq!(status.code(), Some(0));
}
