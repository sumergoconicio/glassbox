//! Module: Glassbox canonical extraction CLI integration tests.
//! File: extract_cli.rs.
//! Responsibility: Verify selector parsing, exits, JSONL, persistence, and metadata separation.

use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

/// Creates a unique test-owned working directory under the ignored target tree.
///
/// Accepts a test label. Returns the new directory path. Filesystem failures
/// panic; no checked-in fixture or production datastore is modified.
fn workdir(label: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/extract-cli")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&path).unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    path
}

/// Writes seven independently identifiable logical lines for selection tests.
///
/// Accepts a test label. Returns the text fixture path. Filesystem failures
/// panic; the file is isolated beneath the ignored target directory.
fn lines(label: &str) -> PathBuf {
    let path = workdir(label).join("lines.txt");
    std::fs::write(&path, "zero\none\ntwo\nthree\nfour\nfive\nsix").unwrap();
    path
}

/// Runs the real Glassbox executable from the CLI crate directory.
///
/// Accepts argument strings. Returns captured process output. Launch failures
/// panic; stdout remains JSON for completed extraction requests.
fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}

/// Parses a canonical report and includes stderr when JSON decoding fails.
///
/// Accepts captured output. Returns a JSON value. Malformed stdout panics with
/// the process diagnostic instead of hiding the failed command.
fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "{error}: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

/// Verifies bare extraction, valueless pages, explicit ranges, and oversized first-N.
#[test]
fn pages_cover_default_first_n_ranges_and_beyond_total() {
    let path = lines("pages");
    let path = path.to_str().unwrap();

    let full = run(&["extract", path, "--no-ocr"]);
    assert_eq!(full.status.code(), Some(0));
    let full = json(&full);
    assert_eq!(full["kind"], "extract");
    assert_eq!(full["selection"]["requested"]["mode"], "all");
    assert_eq!(full["selection"]["available"]["value"], 7);
    assert_eq!(
        full["selection"]["returned_indices"],
        serde_json::json!([1, 2, 3, 4, 5, 6, 7])
    );
    assert_eq!(full["content"]["units"][6]["text"], "six");

    let bare = run(&["extract", path, "--pages", "--no-ocr"]);
    assert_eq!(bare.status.code(), Some(0));
    let bare = json(&bare);
    assert_eq!(
        bare["selection"]["requested"],
        serde_json::json!({"mode":"first_n","count":5})
    );
    assert_eq!(
        bare["selection"]["returned_indices"],
        serde_json::json!([1, 2, 3, 4, 5])
    );
    assert_eq!(bare["metadata"]["status"], "complete");
    assert_eq!(bare["completeness"], "partial");
    assert_eq!(bare["selection"]["omitted"], "selection");

    let ranges = run(&["extract", path, "--pages", "2-4,6,3", "--no-ocr"]);
    assert_eq!(ranges.status.code(), Some(0));
    let ranges = json(&ranges);
    assert_eq!(
        ranges["selection"]["returned_indices"],
        serde_json::json!([2, 3, 4, 6])
    );
    let values: Vec<&str> = ranges["content"]["units"]
        .as_array()
        .unwrap()
        .iter()
        .map(|unit| unit["text"].as_str().unwrap())
        .collect();
    assert_eq!(values, ["one", "two", "three", "five"]);
    assert_eq!(ranges["metadata"]["status"], "complete");
    assert_eq!(ranges["completeness"], "partial");

    let beyond = run(&["extract", path, "--pages", "99", "--no-ocr"]);
    assert_eq!(beyond.status.code(), Some(0));
    let beyond = json(&beyond);
    assert_eq!(
        beyond["selection"]["returned_indices"],
        serde_json::json!([1, 2, 3, 4, 5, 6, 7])
    );
    assert_eq!(beyond["selection"]["omitted"], "none");
}

/// Verifies complete request outcomes remain distinct from partial source coverage.
///
/// Accepts no parameters and exercises one independent six-line fixture. Returns
/// unit after checking default-all, bare-five, first-two, and range selections.
/// Panics if selected content, omission disclosure, status, or exit zero regresses.
#[test]
fn six_line_requests_complete_with_truthful_source_coverage() {
    let path = workdir("six-line-completion").join("six-lines.txt");
    std::fs::write(&path, "zero\none\ntwo\nthree\nfour\nfive\n").unwrap();
    let path = path.to_str().unwrap();
    type Case<'a> = (&'a [&'a str], &'a [u64], &'a [&'a str], &'a str, &'a str);
    let cases: [Case<'_>; 4] = [
        (
            &[],
            &[1, 2, 3, 4, 5, 6],
            &["zero", "one", "two", "three", "four", "five"],
            "none",
            "exact",
        ),
        (
            &["--pages"],
            &[1, 2, 3, 4, 5],
            &["zero", "one", "two", "three", "four"],
            "selection",
            "partial",
        ),
        (
            &["--pages", "2"],
            &[1, 2],
            &["zero", "one"],
            "selection",
            "partial",
        ),
        (
            &["--pages", "3-4,6"],
            &[3, 4, 6],
            &["two", "three", "five"],
            "selection",
            "partial",
        ),
    ];
    for (selectors, indices, texts, omitted, completeness) in cases {
        let mut arguments = vec!["extract", path, "--no-ocr"];
        arguments.extend_from_slice(selectors);
        let output = run(&arguments);
        assert_eq!(output.status.code(), Some(0), "{selectors:?}: {output:?}");
        let report = json(&output);
        assert_eq!(report["metadata"]["status"], "complete", "{selectors:?}");
        assert_eq!(report["completeness"], completeness, "{selectors:?}");
        assert_eq!(
            report["selection"]["completeness"], completeness,
            "{selectors:?}"
        );
        assert_eq!(report["selection"]["omitted"], omitted, "{selectors:?}");
        assert_eq!(
            report["selection"]["returned_indices"],
            serde_json::json!(indices)
        );
        let actual: Vec<&str> = report["content"]["units"]
            .as_array()
            .unwrap()
            .iter()
            .map(|unit| unit["text"].as_str().unwrap())
            .collect();
        assert_eq!(actual.as_slice(), texts, "{selectors:?}");
    }
}

/// Verifies malformed, conflicting, deprecated-zero, and out-of-range selector exits.
#[test]
fn selector_usage_and_coverage_errors_have_distinct_exits() {
    let path = lines("selector-errors");
    let path = path.to_str().unwrap();
    for pages in ["0", "-1", "4-2", "1,,2", "not-a-range"] {
        let output = run(&["extract", path, "--pages", pages, "--no-ocr"]);
        assert_eq!(output.status.code(), Some(64), "{pages}: {output:?}");
        assert!(!output.stderr.is_empty(), "{pages}");
    }

    let conflict = run(&["extract", path, "--pages", "2", "--max-pages", "2"]);
    assert_eq!(conflict.status.code(), Some(64));
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("cannot be used with"));

    let zero = run(&["extract", path, "--max-pages", "0"]);
    assert_eq!(zero.status.code(), Some(64));
    assert!(String::from_utf8_lossy(&zero.stderr).contains("positive integer"));

    let missing = run(&["extract", path, "--pages", "8-9", "--no-ocr"]);
    assert_eq!(missing.status.code(), Some(1));
    let missing = json(&missing);
    assert_eq!(missing["status"], "failed");
    assert_eq!(missing["metadata"]["status"], "complete");
    assert!(missing["metadata"].get("diagnostics").is_none());
    assert!(
        missing["diagnostics"]
            .as_array()
            .is_some_and(|items| items.iter().any(|d| d["stage"] == "selection"))
    );
    assert_eq!(missing["completeness"], "unavailable");
    assert_eq!(missing["content"]["units"], serde_json::json!([]));

    // GB-AUD-17: extracting an out-of-range page from a valid PDF fails the
    // extraction request while keeping nested inspection metadata complete.
    let pdf_missing = run(&[
        "extract",
        "../../fixtures/native.pdf",
        "--pages",
        "99-99",
        "--no-ocr",
    ]);
    assert_eq!(pdf_missing.status.code(), Some(1));
    let pdf_missing = json(&pdf_missing);
    assert_eq!(pdf_missing["status"], "failed");
    assert_eq!(pdf_missing["metadata"]["status"], "complete");
    assert!(pdf_missing["metadata"].get("diagnostics").is_none());
    assert!(
        pdf_missing["diagnostics"]
            .as_array()
            .is_some_and(|items| items.iter().any(|d| d["stage"] == "selection"))
    );
    assert_eq!(pdf_missing["completeness"], "unavailable");
    assert_eq!(pdf_missing["content"]["units"], serde_json::json!([]));
}

/// Verifies deprecated page and packet flags retain behavior while warning on stderr.
#[test]
fn deprecated_flags_warn_without_changing_full_extraction() {
    let path = lines("deprecated");
    let output = run(&[
        "extract",
        path.to_str().unwrap(),
        "--max-pages",
        "99",
        "--packet",
        "--no-ocr",
    ]);
    assert_eq!(output.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--max-pages is deprecated"));
    assert!(stderr.contains("--packet is deprecated"));
    assert_eq!(
        json(&output)["content"]["units"].as_array().unwrap().len(),
        7
    );
}

/// Verifies canonical extraction persists Markdown and the identical v3 JSON report.
#[test]
fn output_persists_selected_markdown_and_v3_json() {
    let path = lines("output");
    let directory = workdir("output-artifacts");
    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "extract",
            "--batch",
            "--pages",
            "2-3",
            "--no-ocr",
            "--output-dir",
        ])
        .arg(&directory)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.as_mut().unwrap(),
        "{}",
        serde_json::json!({"id":"selected","path":path})
    )
    .unwrap();
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    let response = json(&output);
    let report = &response["report"];
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["status"], "complete");
    assert_eq!(report["metadata"]["status"], "complete");
    assert_eq!(report["completeness"], "partial");
    assert_eq!(report["selection"]["omitted"], "selection");
    assert_eq!(report["artifacts"].as_array().unwrap().len(), 2);
    let markdown_artifact = report["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|artifact| artifact["kind"] == "markdown_content")
        .unwrap();
    let json_artifact = report["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|artifact| artifact["kind"] == "extraction_json")
        .unwrap();
    let markdown = std::fs::read_to_string(markdown_artifact["path"].as_str().unwrap()).unwrap();
    assert!(markdown.contains("one"));
    assert!(markdown.contains("two"));
    assert!(!markdown.contains("zero"));
    let saved: Value =
        serde_json::from_slice(&std::fs::read(json_artifact["path"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(saved["schema_version"], 3);
    assert_eq!(saved["selection"], report["selection"]);
    assert_eq!(
        saved["metadata"]["file"]["path"],
        report["metadata"]["file"]["path"]
    );
}

/// Verifies extraction batch emits ordered v3 reports and preserves later work.
#[test]
fn batch_emits_v3_reports_and_recovers_after_out_of_range() {
    let path = lines("batch");
    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(["extract", "--batch", "--no-ocr", "--pages", "99"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "{}", serde_json::json!({"id":"first","path":path})).unwrap();
    writeln!(input, "{}", serde_json::json!({"id":"second","path":path})).unwrap();
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    let responses: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0]["id"], "first");
    assert_eq!(responses[1]["id"], "second");
    for response in responses {
        assert_eq!(response["report"]["schema_version"], 3);
        assert_eq!(response["report"]["kind"], "extract");
        assert_eq!(response["report"]["status"], "complete");
        assert_eq!(
            response["report"]["content"]["units"]
                .as_array()
                .unwrap()
                .len(),
            7
        );
    }
}

/// Verifies inspect stays content-free while extract emits content for the same file.
#[test]
fn inspect_remains_metadata_only_beside_canonical_extract() {
    let path = lines("inspection-boundary");
    let inspected = run(&["inspect", path.to_str().unwrap()]);
    assert_eq!(inspected.status.code(), Some(0));
    let inspected = json(&inspected);
    assert_eq!(inspected["schema_version"], 3);
    assert_eq!(inspected["kind"], "inspect");
    assert!(inspected.get("content").is_none());
    assert!(inspected.get("text").is_none());
    assert!(
        !String::from_utf8_lossy(&run(&["inspect", path.to_str().unwrap()]).stdout)
            .contains("zero")
    );

    let extracted = run(&["extract", path.to_str().unwrap(), "--no-ocr"]);
    assert_eq!(extracted.status.code(), Some(0));
    let extracted = json(&extracted);
    assert_eq!(extracted["schema_version"], 3);
    assert_eq!(extracted["content"]["units"][0]["text"], "zero");
}

/// Verifies `bodymatter:v1` markers emit by default and `--no-markers` strips stdout and `--output-dir` `.md`.
///
/// Accepts no parameters. Returns unit after checking default PDF/XLSX Markdown
/// markers, `--no-markers` stdout stripping, and `--no-markers` combined with
/// `--format json --output-dir`. Synthetic headings, leaked markers, or missing
/// GFM pipe tables panic.
#[test]
fn extract_markdown_markers_default_on_and_no_markers_strips_stdout_and_saved_md() {
    let default_pdf = run(&[
        "extract",
        "../../fixtures/multipage.pdf",
        "--no-ocr",
        "--format",
        "markdown",
    ]);
    assert_eq!(default_pdf.status.code(), Some(0));
    let pdf_md = String::from_utf8(default_pdf.stdout).unwrap();
    assert!(
        pdf_md.contains("<!-- bodymatter:v1 <page number=\"1\" origin=\"native\"/> -->"),
        "{pdf_md}"
    );
    assert!(!pdf_md.contains("# Glassbox extraction"), "{pdf_md}");
    assert!(!pdf_md.contains("## Unit "), "{pdf_md}");

    let stripped_pdf = run(&[
        "extract",
        "../../fixtures/multipage.pdf",
        "--no-ocr",
        "--format",
        "markdown",
        "--no-markers",
    ]);
    assert_eq!(stripped_pdf.status.code(), Some(0));
    let stripped_md = String::from_utf8(stripped_pdf.stdout).unwrap();
    assert!(!stripped_md.contains("<!-- bodymatter:v1"), "{stripped_md}");
    assert!(
        stripped_md.contains("Final page confirms full-document extraction."),
        "{stripped_md}"
    );

    let out_dir = workdir("no-markers-output");
    let json_with_out = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "extract",
            "../../fixtures/multipage.pdf",
            "--no-ocr",
            "--no-markers",
            "--format",
            "json",
            "--output-dir",
        ])
        .arg(&out_dir)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert_eq!(json_with_out.status.code(), Some(0));
    let report = json(&json_with_out);
    assert_eq!(report["schema_version"], 3);
    let md_path = report["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|artifact| artifact["kind"] == "markdown_content")
        .unwrap()["path"]
        .as_str()
        .unwrap();
    let saved_md = std::fs::read_to_string(md_path).unwrap();
    assert_eq!(saved_md, stripped_md);
    assert!(!saved_md.contains("<!-- bodymatter:v1"), "{saved_md}");

    let xlsx_md = String::from_utf8(
        run(&[
            "extract",
            "../../fixtures/grid.xlsx",
            "--no-ocr",
            "--format",
            "markdown",
        ])
        .stdout,
    )
    .unwrap();
    assert!(
        xlsx_md.contains("<!-- bodymatter:v1 <sheet number=\"1\" name=\"Summary\"/> -->"),
        "{xlsx_md}"
    );
    assert!(xlsx_md.contains("| ---"), "{xlsx_md}");
}

/// Verifies `--verbose` and `--full-hash` on single-file extract including `fp-` output stems.
///
/// Accepts no parameters and creates a temporary sparse file (`128 MiB + 1` byte)
/// under the ignored target directory, cleaning it up before returning. Missing
/// provenance under `--verbose`, unexpected provenance by default, missing
/// `fp-` stems, or ignored `--full-hash` panics.
#[test]
fn extract_verbose_and_full_hash_behave_consistently_with_inspect() {
    use glassbox_inspect::hashing::{DEFAULT_FULL_HASH_MAX_BYTES, SAMPLED_FINGERPRINT_SCHEME};
    use std::io::{Seek, SeekFrom};

    let quiet = json(&run(&["extract", "../../fixtures/hello.txt", "--no-ocr"]));
    assert!(quiet.get("provenance").is_none());
    assert!(quiet["metadata"].get("provenance").is_none());

    let verbose = json(&run(&[
        "extract",
        "../../fixtures/hello.txt",
        "--no-ocr",
        "--verbose",
    ]));
    assert!(
        verbose["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty()),
        "{verbose}"
    );
    assert!(
        verbose["metadata"]["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty()),
        "{verbose}"
    );

    let directory = workdir("extract-sparse-hash");
    let large = directory.join("large-media.bin");
    let out_dir = directory.join("out");
    let total_len = DEFAULT_FULL_HASH_MAX_BYTES + 1;
    {
        let mut file = std::fs::File::create(&large).unwrap();
        file.set_len(total_len).unwrap();
        file.write_all(b"SPARSE-EXTRACT-HEAD").unwrap();
        file.seek(SeekFrom::Start(total_len - 16)).unwrap();
        file.write_all(b"SPARSE-EXT-TAIL!").unwrap();
        file.sync_all().unwrap();
    }

    let sampled_out = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args([
            "extract",
            large.to_str().unwrap(),
            "--no-ocr",
            "--output-dir",
        ])
        .arg(&out_dir)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(matches!(sampled_out.status.code(), Some(0) | Some(2)));
    let sampled = json(&sampled_out);
    assert_eq!(sampled["schema_version"], 3);
    assert!(sampled["metadata"]["file"].get("sha256").is_none());
    let fp = sampled["metadata"]["file"]["fingerprint"]["value"]
        .as_str()
        .unwrap();
    assert_eq!(
        sampled["metadata"]["file"]["fingerprint"]["scheme"],
        SAMPLED_FINGERPRINT_SCHEME
    );
    let expected_stem = format!("fp-{}", &fp[..12]);
    assert!(
        sampled["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|artifact| artifact["path"].as_str().unwrap().contains(&expected_stem)),
        "{sampled}"
    );

    let full_out = run(&[
        "extract",
        large.to_str().unwrap(),
        "--no-ocr",
        "--full-hash",
    ]);
    assert!(matches!(full_out.status.code(), Some(0) | Some(2)));
    let full = json(&full_out);
    assert_eq!(
        full["metadata"]["file"]["sha256"].as_str().unwrap().len(),
        64
    );
    assert!(full["metadata"]["file"].get("fingerprint").is_none());

    let _ = std::fs::remove_dir_all(&directory);
}

/// Generates the deterministic W1 synthetic Office/ODF/RTF/EPUB/legacy/PDF corpus once per
/// test binary under `extensionalities/target/tests/extract_cli_anydoc_corpus`.
///
/// Accepts no parameters. Returns the directory path containing all generated synthetic
/// fixtures. Panics if `python3` or `build_fixtures.py` fails.
fn anydoc_corpus_dir() -> &'static std::path::Path {
    use std::sync::OnceLock;
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let script = manifest_dir.join("../../fixtures/anydoc-office/build_fixtures.py");
        let out_dir = manifest_dir.join("../../target/tests/extract_cli_anydoc_corpus");
        std::fs::create_dir_all(&out_dir).expect("create extract_cli corpus dir");
        let output = Command::new("python3")
            .arg("-B")
            .arg(&script)
            .arg("--out-dir")
            .arg(&out_dir)
            .output()
            .expect("invoke build_fixtures.py");
        assert!(
            output.status.success(),
            "build_fixtures.py failed: stdout={}, stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        out_dir
    })
}

/// Runs the compiled Glassbox binary with `PATH=""` so LibreOffice and external helpers
/// cannot be discovered or invoked during offline extraction.
///
/// Accepts argument strings. Returns captured process output. Panics on spawn failure.
fn run_scrubbed(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(args)
        .env("PATH", "")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap()
}

/// Computes IEEE 802.3 CRC-32 for building minimal pure-Rust stored-ZIP test fixtures.
///
/// Accepts raw entry bytes. Returns the 32-bit checksum. Performs no I/O and cannot fail.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Builds a minimal valid uncompressed (STORED) ZIP archive from `(name, body)` pairs.
///
/// Accepts ordered entry slices. Returns deterministic ZIP bytes for template tests.
/// Performs no I/O and cannot fail.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let offset = buf.len() as u32;
        let name_bytes = name.as_bytes();
        let checksum = crc32(data);
        let size = data.len() as u32;

        buf.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(data);

        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&checksum.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }
    let cd_offset = buf.len() as u32;
    let cd_size = central.len() as u32;
    let count = entries.len() as u16;
    buf.extend_from_slice(&central);
    buf.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}

/// Recursively verifies no serialized JSON object contains the private `rich_companion` key.
///
/// Accepts a parsed JSON [`Value`]. Panics if any object anywhere in the tree exposes
/// `rich_companion`. Performs no I/O.
fn assert_no_rich_companion_key(value: &Value) {
    match value {
        Value::Object(map) => {
            assert!(
                !map.contains_key("rich_companion"),
                "private rich_companion leaked into serialized JSON"
            );
            for child in map.values() {
                assert_no_rich_companion_key(child);
            }
        }
        Value::Array(items) => items.iter().for_each(assert_no_rich_companion_key),
        _ => {}
    }
}

/// Verifies scrubbed `PATH=""` offline extraction across every supported Office, ODF,
/// RTF, EPUB, legacy deck, workbook, and rich PDF family.
///
/// Accepts no parameters. Exercises single-file CLI extraction with `PATH=""` across
/// modern Word/Presentation variants, legacy DOC/RTF/PPT/PPS/POT/XLS/XLSB, EPUB subset
/// selection, and rich PDF Markdown + spatial text. Panics on unexpected exit codes,
/// missing expected text/markers, or broken anti-forgery escaping.
#[test]
fn extract_scrubbed_path_succeeds_across_office_odf_rtf_epub_legacy_and_pdf() {
    let corpus = anydoc_corpus_dir();
    let cases: &[(&str, &[&str], &[&str])] = &[
        (
            "macro_doc.docm",
            &["--format", "markdown"],
            &["Macro Document Heading"],
        ),
        (
            "template_doc.dotx",
            &["--format", "markdown"],
            &["Word Template Heading"],
        ),
        (
            "macro_template_doc.dotm",
            &["--format", "markdown"],
            &["Macro Word Template Heading"],
        ),
        (
            "word_odf.odt",
            &["--format", "markdown"],
            &[
                "OpenDocument Heading",
                "<!-- bodymatter:v1 <table number=\"1\"/> -->",
            ],
        ),
        (
            "template_odf.ott",
            &["--format", "markdown"],
            &["OpenDocument Template"],
        ),
        (
            "legacy_word.doc",
            &["--format", "markdown"],
            &[
                "Legacy Contract Heading",
                "&lt;!-- bodymatter:v1",
                "Second logical paragraph",
            ],
        ),
        (
            "rich_memo.rtf",
            &["--format", "markdown"],
            &[
                "Synthetic RTF Briefing",
                "<!-- bodymatter:v1 <table number=\"1\"/> -->",
                "North",
                "&lt;!-- bodymatter:v1",
            ],
        ),
        (
            "deck_modern.pptx",
            &["--pages", "2-3", "--format", "markdown"],
            &[
                "<!-- bodymatter:v1 <slide number=\"2\"/> -->",
                "<!-- bodymatter:v1 <slide number=\"3\"/> -->",
                "Slide Two Findings",
                "Speaker note owned by slide three.",
            ],
        ),
        (
            "deck_macro.pptm",
            &["--format", "markdown"],
            &["Macro Deck One", "Macro slide one note."],
        ),
        (
            "show_modern.ppsx",
            &["--format", "markdown"],
            &["Slideshow One", "PPSX speaker note."],
        ),
        (
            "show_macro.ppsm",
            &["--format", "markdown"],
            &["Macro Show One", "PPSM slide two note."],
        ),
        (
            "template_deck.potx",
            &["--format", "markdown"],
            &["Template Deck One"],
        ),
        (
            "template_macro_deck.potm",
            &["--format", "markdown"],
            &["Macro Template One"],
        ),
        (
            "deck_odf.odp",
            &["--pages", "1,3", "--format", "markdown"],
            &[
                "<!-- bodymatter:v1 <slide number=\"1\"/> -->",
                "<!-- bodymatter:v1 <slide number=\"3\"/> -->",
                "ODP Slide One",
                "ODP Slide Three",
            ],
        ),
        (
            "template_odp.otp",
            &["--format", "markdown"],
            &["OTP Template Slide One"],
        ),
        (
            "legacy_deck.ppt",
            &["--format", "markdown"],
            &["Legacy Deck Slide One", "Legacy Deck Slide Two"],
        ),
        (
            "legacy_show.pps",
            &["--format", "markdown"],
            &["Legacy Show Slide One"],
        ),
        (
            "legacy_template.pot",
            &["--format", "markdown"],
            &["Legacy Template Slide One"],
        ),
        (
            "workbook_macro.xlsm",
            &["--format", "markdown"],
            &["<!-- bodymatter:v1 <sheet number=\"1\" name=\"Budget\"/> -->"],
        ),
        (
            "workbook_single.xls",
            &["--format", "markdown"],
            &["<!-- bodymatter:v1 <sheet number=\"1\" name=\"SingleBudget\"/> -->"],
        ),
        (
            "workbook_single.xlsb",
            &["--format", "markdown"],
            &["<!-- bodymatter:v1 <sheet number=\"1\" name=\"SingleBinary\"/> -->"],
        ),
        (
            "book_multi.epub",
            &["--pages", "3-4", "--format", "markdown"],
            &[
                "Chapter Three Citations",
                "Chapter Four Appendix",
                "<chapter number=\"3\"",
                "<chapter number=\"4\"",
            ],
        ),
        (
            "native_rich.pdf",
            &["--no-ocr", "--format", "markdown"],
            &[
                "<!-- bodymatter:v1 <page number=\"1\" label=\"i\" origin=\"native\"/> -->",
                "<!-- bodymatter:v1 <page number=\"2\" label=\"1\" origin=\"native\"/> -->",
                "<!-- bodymatter:v1 <page number=\"3\" label=\"2\" origin=\"native\"/> -->",
                "Annual Research Summary",
                "&lt;!-- bodymatter:v1",
            ],
        ),
    ];

    for (filename, extra_args, needles) in cases {
        let path = corpus.join(filename);
        let mut args = vec!["extract", path.to_str().unwrap()];
        args.extend_from_slice(extra_args);
        let output = run_scrubbed(&args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{filename} ({extra_args:?}): stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        for needle in *needles {
            assert!(
                stdout.contains(needle),
                "{filename}: expected {needle:?} in stdout:\n{stdout}"
            );
        }
    }

    // Spatial text on PDF stays intact on `--format text` alongside rich Markdown.
    let pdf_text = run_scrubbed(&[
        "extract",
        corpus.join("native_rich.pdf").to_str().unwrap(),
        "--no-ocr",
        "--format",
        "text",
    ]);
    assert_eq!(pdf_text.status.code(), Some(0));
    let pdf_text_stdout = String::from_utf8(pdf_text.stdout).unwrap();
    assert!(pdf_text_stdout.contains("Annual Research Summary"));
    assert!(pdf_text_stdout.contains("Quarterly Metrics Table"));
}

/// Verifies rich Markdown stdout, `--no-markers`, `--format text`, `--format json` (zero
/// `rich_companion` leakage), `--output-dir` byte-for-byte parity, `--batch` parity,
/// repeated `--max-tokens` limits, and public Rust library parity all agree identically.
///
/// Accepts no parameters. Exercises `word_rich.docx` across CLI stdout, saved output,
/// batch output, and `glassbox_inspect::extract`. Panics on any byte mismatch, leaked
/// private companion key, or forged marker acceptance.
#[test]
fn extract_markdown_text_json_output_dir_batch_and_library_parity() {
    let corpus = anydoc_corpus_dir();
    let rich_docx = corpus.join("word_rich.docx");
    let rich_path = rich_docx.to_str().unwrap();

    let md_out = run_scrubbed(&["extract", rich_path, "--format", "markdown"]);
    assert_eq!(md_out.status.code(), Some(0));
    let md_stdout = String::from_utf8(md_out.stdout).unwrap();
    assert!(md_stdout.contains("Rich Office Extraction Title"));
    assert!(md_stdout.contains("<!-- bodymatter:v1 <table number=\"1\"/> -->"));
    assert!(md_stdout.contains("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"));
    assert!(md_stdout.contains("<!-- bodymatter:v1 <table number=\"2\"/> -->"));
    assert!(!md_stdout.contains("<!-- bodymatter:v1 <page-break number=\"2\"/> -->"));
    assert!(md_stdout.contains("&lt;!-- bodymatter:v1"));
    assert!(md_stdout.contains("&lt;script>alert(1)&lt;/script>"));
    assert!(
        !md_stdout.contains("<script>"),
        "raw script tag must be neutralized: {md_stdout}"
    );
    assert!(
        !md_stdout.contains("<!-- bodymatter:v1 <page number=\"99\" origin=\"native\"/> -->"),
        "forged comment must be neutralized: {md_stdout}"
    );
    assert!(
        md_stdout.contains("| ---"),
        "expected GFM pipe table: {md_stdout}"
    );

    let no_markers_out =
        run_scrubbed(&["extract", rich_path, "--format", "markdown", "--no-markers"]);
    assert_eq!(no_markers_out.status.code(), Some(0));
    let no_markers_md = String::from_utf8(no_markers_out.stdout).unwrap();
    assert!(!no_markers_md.contains("<!-- bodymatter:v1 "));
    assert!(no_markers_md.contains("Rich Office Extraction Title"));
    assert!(no_markers_md.contains("| ---"));

    let text_out = run_scrubbed(&["extract", rich_path, "--format", "text"]);
    assert_eq!(text_out.status.code(), Some(0));
    let text_stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(text_stdout.contains("Rich Office Extraction Title"));

    let json_out = run_scrubbed(&["extract", rich_path, "--format", "json", "--verbose"]);
    assert_eq!(json_out.status.code(), Some(0));
    let json_raw = String::from_utf8(json_out.stdout.clone()).unwrap();
    assert!(!json_raw.contains("rich_companion"));
    let parsed = json(&json_out);
    assert_no_rich_companion_key(&parsed);
    assert_eq!(parsed["schema_version"], 3);
    assert_eq!(parsed["kind"], "extract");
    assert_eq!(parsed["status"], "complete");
    assert_eq!(parsed["completeness"], "exact");
    assert!(
        parsed["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    );

    // Per-invocation `--output-dir` + `--format markdown` byte parity.
    let single_dir = workdir("rich-single-save");
    let save_out = run_scrubbed(&[
        "extract",
        rich_path,
        "--format",
        "markdown",
        "--output-dir",
        single_dir.to_str().unwrap(),
    ]);
    assert_eq!(save_out.status.code(), Some(0));
    let save_stdout = String::from_utf8(save_out.stdout).unwrap();
    assert_eq!(save_stdout, md_stdout);
    let saved_mds: Vec<PathBuf> = std::fs::read_dir(&single_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    assert_eq!(saved_mds.len(), 1);
    let saved_md = std::fs::read_to_string(&saved_mds[0]).unwrap();
    assert_eq!(
        saved_md, save_stdout,
        "saved .md artifact must match stdout byte-for-byte"
    );
    let saved_jsons: Vec<PathBuf> = std::fs::read_dir(&single_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    assert_eq!(saved_jsons.len(), 1);
    let saved_json_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&saved_jsons[0]).unwrap()).unwrap();
    assert_no_rich_companion_key(&saved_json_val);

    // `--batch` + `--output-dir` parity (full and repeated with explicit `--max-tokens`).
    for (label, extra_flags, expected_exit, expected_status) in [
        ("full", &[][..], 0, "complete"),
        ("limited", &["--max-tokens", "12"][..], 2, "partial"),
    ] {
        let single_expected_out = {
            let mut args = vec!["extract", rich_path, "--format", "markdown"];
            args.extend_from_slice(extra_flags);
            run_scrubbed(&args)
        };
        assert_eq!(
            single_expected_out.status.code(),
            Some(expected_exit),
            "{label}"
        );
        let single_expected_md = String::from_utf8(single_expected_out.stdout).unwrap();

        let batch_dir = workdir(&format!("rich-batch-{label}"));
        let mut batch_args = vec![
            "extract",
            "--batch",
            "--output-dir",
            batch_dir.to_str().unwrap(),
        ];
        batch_args.extend_from_slice(extra_flags);
        let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
            .args(&batch_args)
            .env("PATH", "")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.as_mut().unwrap(),
            "{}",
            serde_json::json!({"id": label, "path": rich_path})
        )
        .unwrap();
        drop(child.stdin.take());
        let batch_out = child.wait_with_output().unwrap();
        assert_eq!(batch_out.status.code(), Some(expected_exit), "{label}");
        let resp = json(&batch_out);
        assert_no_rich_companion_key(&resp);
        assert_eq!(resp["report"]["status"], expected_status, "{label}");
        let batch_md_path = resp["report"]["artifacts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["kind"] == "markdown_content")
            .unwrap()["path"]
            .as_str()
            .unwrap();
        let batch_md = std::fs::read_to_string(batch_md_path).unwrap();
        assert_eq!(
            batch_md, single_expected_md,
            "{label}: batch saved .md must match single-file stdout Markdown byte-for-byte"
        );
        let _ = std::fs::remove_dir_all(&batch_dir);
    }

    // Public Rust library parity.
    let lib_report = glassbox_inspect::extract(
        &rich_docx,
        &glassbox_inspect::reports::ExtractOptions::default(),
    );
    let lib_md = glassbox_inspect::selection::render_markdown_full(&lib_report, true, true);
    assert_eq!(lib_md, md_stdout);

    let _ = std::fs::remove_dir_all(&single_dir);
}

/// Verifies legacy binary PowerPoint (`.ppt`) single-document selection rules:
/// bare first-N saturates at 1 with exit 0 and zero slide markers, explicit `1-1`
/// selects unit 1 with exit 0, and explicit ranges reaching beyond 1 fail cleanly.
///
/// Accepts no parameters. Panics if slide markers leak, first-N fails, or ranges > 1 pass.
#[test]
fn extract_binary_deck_selection_rules_and_zero_slide_markers() {
    let corpus = anydoc_corpus_dir();
    let ppt = corpus.join("legacy_deck.ppt");
    let ppt_path = ppt.to_str().unwrap();

    for pages_args in [
        &[][..],
        &["--pages", "1"][..],
        &["--pages", "5"][..],
        &["--pages", "1-1"][..],
    ] {
        let mut args = vec!["extract", ppt_path, "--format", "markdown"];
        args.extend_from_slice(pages_args);
        let out = run_scrubbed(&args);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{pages_args:?}: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains("Legacy Deck Slide One"),
            "{pages_args:?}: {stdout}"
        );
        assert!(
            !stdout.contains("<slide number="),
            "{pages_args:?}: binary deck must emit zero slide markers: {stdout}"
        );
    }

    for rejected_range in ["2-2", "1-2", "2-3", "1,3"] {
        let out = run_scrubbed(&[
            "extract",
            ppt_path,
            "--pages",
            rejected_range,
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(1),
            "range {rejected_range}: stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        let report = json(&out);
        assert_eq!(report["status"], "failed", "{rejected_range}");
        assert_eq!(report["completeness"], "unavailable", "{rejected_range}");
        assert_eq!(
            report["content"]["units"],
            serde_json::json!([]),
            "{rejected_range}"
        );
        assert!(
            report["diagnostics"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d["code"] == "unsupported_binary_deck_selection"
                    && d["stage"] == "selection"),
            "{rejected_range}: {report}"
        );
    }
}

/// Verifies truncated modern and legacy workbook previews (>6 rows, >256 cols, or
/// omitted hidden/chart/empty sheets) exit `2` with `status = "partial"`,
/// `provenance = "derived_preview"`, bounded row/col ceilings, and original sheet ordinals.
///
/// Accepts no parameters. Panics if exit code is not 2, caps are exceeded, or ordinals drift.
#[test]
fn extract_truncated_workbook_previews_exit_2_with_derived_preview_and_ordinals() {
    let corpus = anydoc_corpus_dir();
    for filename in [
        "workbook_multi.xlsx",
        "workbook_odf.ods",
        "workbook_multi.xls",
        "workbook_multi.xlsb",
        "workbook_wide.xlsb",
    ] {
        let path = corpus.join(filename);
        let out = run_scrubbed(&[
            "extract",
            path.to_str().unwrap(),
            "--format",
            "json",
            "--verbose",
        ]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{filename}: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report = json(&out);
        assert_eq!(report["status"], "partial", "{filename}");
        assert_eq!(report["completeness"], "partial", "{filename}");
        let units = report["content"]["units"].as_array().unwrap();
        assert!(
            !units.is_empty(),
            "{filename}: expected bounded preview units"
        );
        for unit in units {
            let rows = unit["rows"].as_array().unwrap();
            assert!(
                rows.len() <= 6,
                "{filename}: row cap exceeded: {}",
                rows.len()
            );
            for row in rows {
                let values = row["values"].as_array().unwrap();
                assert!(
                    values.len() <= 256,
                    "{filename}: column cap exceeded: {}",
                    values.len()
                );
            }
            assert!(
                unit["provenance"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|p| p["origin"] == "derived_preview"),
                "{filename}: expected derived_preview provenance: {unit}"
            );
        }
    }

    // Check original sheet ordinals and names survive omitted hidden/chart/empty tabs.
    let xls_md_out = run_scrubbed(&[
        "extract",
        corpus.join("workbook_multi.xls").to_str().unwrap(),
        "--format",
        "markdown",
    ]);
    assert_eq!(xls_md_out.status.code(), Some(2));
    let xls_md = String::from_utf8(xls_md_out.stdout).unwrap();
    assert!(xls_md.contains("<!-- bodymatter:v1 <sheet number=\"1\" name=\"Summary\"/> -->"));
    assert!(xls_md.contains("<!-- bodymatter:v1 <sheet number=\"5\" name=\"Metrics\"/> -->"));

    let xlsb_md_out = run_scrubbed(&[
        "extract",
        corpus.join("workbook_multi.xlsb").to_str().unwrap(),
        "--format",
        "markdown",
    ]);
    assert_eq!(xlsb_md_out.status.code(), Some(2));
    let xlsb_md = String::from_utf8(xlsb_md_out.stdout).unwrap();
    assert!(xlsb_md.contains("<!-- bodymatter:v1 <sheet number=\"1\" name=\"Summary\"/> -->"));
    assert!(xlsb_md.contains("<!-- bodymatter:v1 <sheet number=\"4\" name=\"Details\"/> -->"));
}

/// Verifies confirmed encrypted files, duplicate-entry ZIP rejections, and out-of-scope
/// spreadsheet templates fail closed on `extract` with zero sentinel leakage, and checks
/// `glassbox parse --help` retains upstream command inventory.
///
/// Accepts no parameters. Panics if any locked file extracts prose, leaks a sentinel,
/// or if `glassbox parse --help` regresses.
#[test]
fn extract_fails_closed_on_encrypted_duplicate_zip_templates_and_keeps_parse_help() {
    let corpus = anydoc_corpus_dir();

    for (filename, sentinel) in [
        ("encrypted_ooxml.docx", "SECRET_OOXML_SENTINEL_4401"),
        ("encrypted_biff.xls", "SECRET_XLS_SENTINEL_7733"),
        ("encrypted_word.doc", "SECRET_WORD_SENTINEL_9911"),
    ] {
        let path = corpus.join(filename);
        let json_out = run_scrubbed(&["extract", path.to_str().unwrap(), "--format", "json"]);
        assert_eq!(json_out.status.code(), Some(1), "{filename} json");
        let stdout = String::from_utf8_lossy(&json_out.stdout);
        let stderr = String::from_utf8_lossy(&json_out.stderr);
        assert!(
            !stdout.contains(sentinel),
            "{filename} leaked sentinel in json stdout"
        );
        assert!(
            !stderr.contains(sentinel),
            "{filename} leaked sentinel in json stderr"
        );
        let report = json(&json_out);
        assert_eq!(report["status"], "failed", "{filename}");
        assert_eq!(
            report["content"]["units"],
            serde_json::json!([]),
            "{filename}"
        );
        assert_eq!(
            report["metadata"]["readiness"]["encrypted"], "locked",
            "{filename}"
        );
        assert_eq!(
            report["metadata"]["readiness"]["extractable"], "supported",
            "{filename}"
        );

        let md_out = run_scrubbed(&["extract", path.to_str().unwrap(), "--format", "markdown"]);
        assert_eq!(md_out.status.code(), Some(1), "{filename} markdown");
        let md_stdout = String::from_utf8_lossy(&md_out.stdout);
        let md_stderr = String::from_utf8_lossy(&md_out.stderr);
        assert!(
            md_stdout.trim().is_empty(),
            "{filename} markdown must be empty"
        );
        assert!(
            !md_stderr.contains(sentinel),
            "{filename} leaked sentinel in md stderr"
        );
        assert!(
            md_stderr.contains("error:"),
            "{filename} non-JSON failure must surface sanitized stderr error"
        );
    }

    // Duplicate ZIP entry rejection stops closed with zero units.
    let dup = run_scrubbed(&[
        "extract",
        corpus.join("rejected_duplicate.docx").to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert_eq!(dup.status.code(), Some(1));
    let dup_report = json(&dup);
    assert_eq!(dup_report["status"], "failed");
    assert_eq!(dup_report["content"]["units"], serde_json::json!([]));

    // Out-of-scope spreadsheet templates stay unsupported (never extracted).
    let dir = workdir("extract-unsupported-templates");
    let xltx = dir.join("plan.xltx");
    std::fs::write(
        &xltx,
        build_stored_zip(&[
            (
                "[Content_Types].xml",
                br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.template.main+xml"/></Types>"#,
            ),
            (
                "xl/workbook.xml",
                br#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets><sheet name="Sheet1" sheetId="1"/></sheets></workbook>"#,
            ),
        ]),
    )
    .unwrap();
    let xltx_out = run_scrubbed(&["extract", xltx.to_str().unwrap(), "--format", "json"]);
    assert_eq!(xltx_out.status.code(), Some(2));
    let xltx_report = json(&xltx_out);
    assert_eq!(xltx_report["status"], "unsupported");
    assert_eq!(xltx_report["content"]["units"], serde_json::json!([]));
    let _ = std::fs::remove_dir_all(&dir);

    // Existing `glassbox parse --help` regression check.
    let parse_help = run(&["parse", "--help"]);
    assert_eq!(parse_help.status.code(), Some(0));
    let help_text = String::from_utf8(parse_help.stdout).unwrap();
    assert!(
        help_text.contains("parse") || help_text.contains("Usage"),
        "unexpected parse --help output: {help_text}"
    );
}
