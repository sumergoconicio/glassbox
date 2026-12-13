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
    assert_eq!(default_pdf.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(default_pdf.stderr).unwrap(),
        "OCR needed on PDF pages 2 of 6. Use glassbox parse or external OCR.\n"
    );
    let pdf_md = String::from_utf8(default_pdf.stdout).unwrap();
    assert!(
        pdf_md.contains("<!-- bodymatter:v1 <page number=\"1\" origin=\"native\"/> -->"),
        "{pdf_md}"
    );
    assert!(
        pdf_md.contains(
            "<!-- bodymatter:v1 <page number=\"2\" origin=\"native\" completeness=\"partial\" status=\"ocr_needed\" placeholder=\"OCR needed.\"/> -->"
        ),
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
    assert_eq!(stripped_pdf.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(stripped_pdf.stderr).unwrap(),
        "OCR needed on PDF pages 2 of 6. Use glassbox parse or external OCR.\n"
    );
    let stripped_md = String::from_utf8(stripped_pdf.stdout).unwrap();
    assert!(!stripped_md.contains("<!-- bodymatter:v1"), "{stripped_md}");
    assert!(!stripped_md.contains("OCR needed."), "{stripped_md}");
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
    assert_eq!(json_with_out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(json_with_out.stderr.clone()).unwrap(),
        "OCR needed on PDF pages 2 of 6. Use glassbox parse or external OCR.\n"
    );
    let report = json(&json_with_out);
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["page_count"], 6);
    assert_eq!(report["pages_needing_ocr"], serde_json::json!([2]));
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

    let clean_slice = run(&[
        "extract",
        "../../fixtures/multipage.pdf",
        "--pages",
        "1,3-6",
        "--format",
        "markdown",
    ]);
    assert_eq!(clean_slice.status.code(), Some(0));
    assert!(clean_slice.stderr.is_empty());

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

    // Public Rust library parity via explicit ExtractionOutput ownership (AOE-08).
    let lib_output = glassbox_inspect::extract_output(
        &rich_docx,
        &glassbox_inspect::reports::ExtractOptions::default(),
    );
    let lib_md = lib_output.render_markdown_full(true, true);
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
    #[cfg(feature = "native-parse")]
    {
        let parse_help = run(&["parse", "--help"]);
        assert_eq!(parse_help.status.code(), Some(0));
        let help_text = String::from_utf8(parse_help.stdout).unwrap();
        assert!(
            help_text.contains("parse") || help_text.contains("Usage"),
            "unexpected parse --help output: {help_text}"
        );
    }
}

/// Packs one BIFF8 record (`rec_type`, `u16` length, `body`) for synthetic `.xls` CLI fixtures.
///
/// Accepts record identifier and payload bytes. Returns concatenated BIFF record bytes.
fn cli_biff_rec(rec_type: u16, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&rec_type.to_le_bytes());
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// Wraps one `Workbook` stream into a valid minimal MS-CFB v3 OLE2 compound file without external crates.
///
/// Accepts raw `Workbook` stream bytes (padded to at least 4,096 bytes so regular FAT sectors
/// are used, supporting up to 109 header-DIFAT FAT sectors / ~7 MiB). Returns deterministic
/// OLE2 container bytes readable by `legacy_office` and `anydoc`.
fn build_minimal_ole_workbook(stream: &[u8]) -> Vec<u8> {
    const SECTOR: usize = 512;
    const ENDOFCHAIN: u32 = 0xFFFF_FFFE;
    const FREESECT: u32 = 0xFFFF_FFFF;
    const FATSECT: u32 = 0xFFFF_FFFD;

    let logical_len = stream.len().max(4096);
    let stream_sectors = logical_len.div_ceil(SECTOR);
    let num_fat_sectors = (stream_sectors + 1).div_ceil(127);
    assert!(
        num_fat_sectors <= 109,
        "header-DIFAT OLE builder supports up to 109 FAT sectors (~7 MiB), needed {num_fat_sectors}"
    );
    let dir_sector = num_fat_sectors;
    let data_start = num_fat_sectors + 1;

    let mut header = vec![0u8; SECTOR];
    header[0..8].copy_from_slice(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);
    header[24..26].copy_from_slice(&0x003Eu16.to_le_bytes());
    header[26..28].copy_from_slice(&0x0003u16.to_le_bytes());
    header[28..30].copy_from_slice(&0xFFFEu16.to_le_bytes());
    header[30..32].copy_from_slice(&0x0009u16.to_le_bytes());
    header[32..34].copy_from_slice(&0x0006u16.to_le_bytes());
    header[44..48].copy_from_slice(&(num_fat_sectors as u32).to_le_bytes());
    header[48..52].copy_from_slice(&(dir_sector as u32).to_le_bytes());
    header[56..60].copy_from_slice(&4096u32.to_le_bytes()); // mini stream cutoff
    header[60..64].copy_from_slice(&ENDOFCHAIN.to_le_bytes());
    header[64..68].copy_from_slice(&0u32.to_le_bytes());
    header[68..72].copy_from_slice(&ENDOFCHAIN.to_le_bytes());
    header[72..76].copy_from_slice(&0u32.to_le_bytes());
    for slot in 0..109 {
        let off = 76 + slot * 4;
        let val = if slot < num_fat_sectors {
            slot as u32
        } else {
            FREESECT
        };
        header[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    let total_fat_entries = num_fat_sectors * 128;
    let mut fat = vec![0u8; num_fat_sectors * SECTOR];
    let mut set_fat = |idx: usize, val: u32| {
        fat[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };
    for idx in 0..total_fat_entries {
        set_fat(idx, FREESECT);
    }
    for fat_idx in 0..num_fat_sectors {
        set_fat(fat_idx, FATSECT);
    }
    set_fat(dir_sector, ENDOFCHAIN);
    for idx in 0..stream_sectors {
        let sector = data_start + idx;
        let next = if idx + 1 < stream_sectors {
            (sector + 1) as u32
        } else {
            ENDOFCHAIN
        };
        set_fat(sector, next);
    }

    let mut dir = vec![0u8; SECTOR];
    let write_dir_entry = |buf: &mut [u8],
                           slot: usize,
                           name: &str,
                           obj_type: u8,
                           child: u32,
                           start: u32,
                           size: u32| {
        let base = slot * 128;
        let mut utf16: Vec<u16> = name.encode_utf16().collect();
        utf16.push(0);
        for (i, unit) in utf16.iter().enumerate() {
            buf[base + i * 2..base + i * 2 + 2].copy_from_slice(&unit.to_le_bytes());
        }
        let name_bytes = (utf16.len() * 2) as u16;
        buf[base + 64..base + 66].copy_from_slice(&name_bytes.to_le_bytes());
        buf[base + 66] = obj_type;
        buf[base + 67] = 1; // black
        buf[base + 68..base + 72].copy_from_slice(&FREESECT.to_le_bytes()); // left
        buf[base + 72..base + 76].copy_from_slice(&FREESECT.to_le_bytes()); // right
        buf[base + 76..base + 80].copy_from_slice(&child.to_le_bytes()); // child
        buf[base + 116..base + 120].copy_from_slice(&start.to_le_bytes());
        buf[base + 120..base + 124].copy_from_slice(&size.to_le_bytes());
    };
    write_dir_entry(&mut dir, 0, "Root Entry", 5, 1, ENDOFCHAIN, 0);
    write_dir_entry(
        &mut dir,
        1,
        "Workbook",
        2,
        FREESECT,
        data_start as u32,
        logical_len as u32,
    );

    let mut data = vec![0u8; stream_sectors * SECTOR];
    data[..stream.len()].copy_from_slice(stream);

    let mut out = Vec::with_capacity(SECTOR * (1 + num_fat_sectors + 1 + stream_sectors));
    out.extend_from_slice(&header);
    out.extend_from_slice(&fat);
    out.extend_from_slice(&dir);
    out.extend_from_slice(&data);
    out
}

/// Builds a two-tab synthetic BIFF8 `.xls` workbook with `(name, state, rows)` specs.
///
/// Accepts sheet specs (`state = 0` visible, `state = 1` hidden). Returns OLE2 `.xls` bytes.
fn build_cli_xls_workbook(sheets: &[(&str, u8, &[&[&str]])]) -> Vec<u8> {
    let mut sst_list: Vec<String> = Vec::new();
    let mut sst_index: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut total_refs = 0u32;
    for &(_, _, rows) in sheets {
        for &row in rows {
            for &val in row {
                if !sst_index.contains_key(val) {
                    let idx = sst_list.len() as u32;
                    sst_index.insert(val.to_owned(), idx);
                    sst_list.push(val.to_owned());
                }
                total_refs += 1;
            }
        }
    }

    let mut sheet_blobs = Vec::new();
    for &(_, _, rows) in sheets {
        let mut blob = Vec::new();
        let mut bof = [0u8; 16];
        bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
        bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes());
        blob.extend(cli_biff_rec(0x0809, &bof));
        for (r_idx, &row) in rows.iter().enumerate() {
            for (c_idx, &val) in row.iter().enumerate() {
                let isst = sst_index[val];
                let mut body = Vec::with_capacity(10);
                body.extend_from_slice(&(r_idx as u16).to_le_bytes());
                body.extend_from_slice(&(c_idx as u16).to_le_bytes());
                body.extend_from_slice(&0u16.to_le_bytes());
                body.extend_from_slice(&isst.to_le_bytes());
                blob.extend(cli_biff_rec(0x00FD, &body));
            }
        }
        blob.extend(cli_biff_rec(0x000A, &[]));
        sheet_blobs.push(blob);
    }

    let mut sst_body = Vec::new();
    sst_body.extend_from_slice(&total_refs.to_le_bytes());
    sst_body.extend_from_slice(&(sst_list.len() as u32).to_le_bytes());
    for s in &sst_list {
        let raw = s.as_bytes();
        sst_body.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        sst_body.push(0);
        sst_body.extend_from_slice(raw);
    }
    let sst_rec = cli_biff_rec(0x00FC, &sst_body);

    let mut wb_bof = [0u8; 16];
    wb_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    wb_bof[2..4].copy_from_slice(&0x0005u16.to_le_bytes());
    let prefix = [
        cli_biff_rec(0x0809, &wb_bof),
        cli_biff_rec(0x0042, &1252u16.to_le_bytes()),
    ];
    let pack_bs = |offset: u32, name: &str, state: u8| -> Vec<u8> {
        let raw = name.as_bytes();
        let mut body = Vec::with_capacity(8 + raw.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(state & 0x03);
        body.push(0x00); // worksheet
        body.push(raw.len() as u8);
        body.push(0);
        body.extend_from_slice(raw);
        cli_biff_rec(0x0085, &body)
    };
    let bs_len: usize = sheets
        .iter()
        .map(|&(name, state, _)| pack_bs(0, name, state).len())
        .sum();
    let eof_rec = cli_biff_rec(0x000A, &[]);
    let globals_len: usize =
        prefix.iter().map(Vec::len).sum::<usize>() + bs_len + sst_rec.len() + eof_rec.len();

    let mut stream = Vec::new();
    for rec in &prefix {
        stream.extend_from_slice(rec);
    }
    let mut cursor = globals_len as u32;
    for (&(name, state, _), blob) in sheets.iter().zip(sheet_blobs.iter()) {
        stream.extend_from_slice(&pack_bs(cursor, name, state));
        cursor += blob.len() as u32;
    }
    stream.extend_from_slice(&sst_rec);
    stream.extend_from_slice(&eof_rec);
    for blob in &sheet_blobs {
        stream.extend_from_slice(blob);
    }
    build_minimal_ole_workbook(&stream)
}

/// Packs one MS-XLSB binary record (`rec_id`, VLQ size, payload).
fn cli_xlsb_rec(rec_id: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if rec_id < 0x80 {
        out.push(rec_id as u8);
    } else {
        out.push((rec_id & 0x7F) as u8 | 0x80);
        out.push((rec_id >> 7) as u8);
    }
    let mut size = payload.len();
    loop {
        let low = (size & 0x7F) as u8;
        size >>= 7;
        if size == 0 {
            out.push(low);
            break;
        }
        out.push(low | 0x80);
    }
    out.extend_from_slice(payload);
    out
}

/// Encodes one MS-XLSB `XLWideString`.
fn cli_xlsb_wstr(value: &str) -> Vec<u8> {
    let units: Vec<u16> = value.encode_utf16().collect();
    let mut out = (units.len() as u32).to_le_bytes().to_vec();
    for u in units {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

/// Builds a synthetic `.xlsb` OPC ZIP package with `(name, state, rows)` specs.
///
/// Accepts sheet specs (`state = 0` visible, `state = 1` hidden). Returns `.xlsb` ZIP bytes.
fn build_cli_xlsb_workbook(sheets: &[(&str, u32, &[&[&str]])]) -> Vec<u8> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(cli_xlsb_wstr(""));
    wb_recs.extend(cli_xlsb_rec(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();

    for (idx, &(name, state, rows)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut decl = Vec::new();
        decl.extend_from_slice(&state.to_le_bytes());
        decl.extend_from_slice(&(num as u32).to_le_bytes());
        decl.extend(cli_xlsb_wstr(&rid));
        decl.extend(cli_xlsb_wstr(name));
        wb_recs.extend(cli_xlsb_rec(156, &decl));

        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));

        let mut s_recs = Vec::new();
        for (r_idx, &row) in rows.iter().enumerate() {
            let mut rh = (r_idx as u32).to_le_bytes().to_vec();
            rh.extend_from_slice(&[0u8; 13]);
            s_recs.extend(cli_xlsb_rec(0, &rh));
            for (c_idx, &val) in row.iter().enumerate() {
                let mut cell = Vec::new();
                cell.extend_from_slice(&(c_idx as u32).to_le_bytes());
                cell.extend_from_slice(&0u32.to_le_bytes());
                cell.extend(cli_xlsb_wstr(val));
                s_recs.extend(cli_xlsb_rec(6, &cell));
            }
        }
        parts.push((format!("xl/worksheets/sheet{num}.bin"), s_recs));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut owned = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    owned.extend(parts);
    let borrowed: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    build_stored_zip(&borrowed)
}

/// Verifies `AOE-01` CLI regression: styled RTF `Alpha Beta` with `--max-tokens 1` returns
/// `"Alpha"`, `status == "partial"`, `completeness == "partial"`, exit `2`; with
/// `--max-tokens 2` returns `"Alpha Beta"`, `status == "complete"`, `completeness == "exact"`,
/// exit `0`.
///
/// Accepts no parameters. Panics if truncated styled RTF silently exits `0` or drops tokens.
#[test]
fn cli_regression_aoe01_styled_rtf_token_budget_reports_partial_and_complete() {
    let dir = workdir("aoe01-styled-rtf");
    let rtf_path = dir.join("styled.rtf");
    std::fs::write(&rtf_path, r"{\rtf1\ansi {\b Alpha} {\i Beta}}").unwrap();
    let path_str = rtf_path.to_str().unwrap();

    let one_tok = run_scrubbed(&["extract", path_str, "--max-tokens", "1", "--format", "json"]);
    assert_eq!(
        one_tok.status.code(),
        Some(2),
        "1-token cap on two-word styled RTF must exit 2: stdout={} stderr={}",
        String::from_utf8_lossy(&one_tok.stdout),
        String::from_utf8_lossy(&one_tok.stderr)
    );
    let r1 = json(&one_tok);
    assert_eq!(r1["status"], "partial");
    assert_eq!(r1["completeness"], "partial");
    assert_eq!(r1["content"]["units"][0]["text"], "Alpha");

    let two_tok = run_scrubbed(&["extract", path_str, "--max-tokens", "2", "--format", "json"]);
    assert_eq!(
        two_tok.status.code(),
        Some(0),
        "2-token cap on two-word styled RTF must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&two_tok.stdout),
        String::from_utf8_lossy(&two_tok.stderr)
    );
    let r2 = json(&two_tok);
    assert_eq!(r2["status"], "complete");
    assert_eq!(r2["completeness"], "exact");
    assert_eq!(r2["content"]["units"][0]["text"], "Alpha Beta");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-02` CLI regression: multi-block PPTX slide 1 strictly enforces `--max-chars 24`
/// and `--max-chars 40` (including block-join separators) with exit `2` and `status == "partial"`.
///
/// Accepts no parameters. Panics if plain-text character count exceeds `--max-chars` or exits `0`.
#[test]
fn cli_regression_aoe02_pptx_slide_block_joins_respect_max_chars() {
    let corpus = anydoc_corpus_dir();
    let pptx = corpus.join("deck_modern.pptx");
    let pptx_str = pptx.to_str().unwrap();

    for cap in [24usize, 40usize] {
        let cap_str = cap.to_string();
        let out = run_scrubbed(&[
            "extract",
            pptx_str,
            "--pages",
            "1",
            "--max-chars",
            &cap_str,
            "--format",
            "json",
        ]);
        assert_eq!(
            out.status.code(),
            Some(2),
            "--max-chars {cap} must exit 2: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report = json(&out);
        assert_eq!(report["status"], "partial", "--max-chars {cap}");
        assert_eq!(report["completeness"], "partial", "--max-chars {cap}");
        let text = report["content"]["units"][0]["text"].as_str().unwrap();
        let char_count = text.chars().count();
        assert!(
            char_count <= cap,
            "--max-chars {cap} exceeded: got {char_count} chars in {text:?}"
        );
    }
}

/// Verifies `AOE-03` CLI regression: `word_rich.docx` with an explicit page break preserves
/// nested list hierarchy (`- [x] Checked top-level item` + indented `  1. Nested ordered child item`)
/// alongside independent `<table number="1"/>`, `<page-break number="1"/>`, and `<table number="2"/>`
/// markers with exit `0`.
///
/// Accepts no parameters. Panics if the nested child list flattens to top level or markers drift.
#[test]
fn cli_regression_aoe03_docx_with_explicit_page_break_preserves_nested_list_and_markers() {
    let corpus = anydoc_corpus_dir();
    let docx = corpus.join("word_rich.docx");
    let out = run_scrubbed(&["extract", docx.to_str().unwrap(), "--format", "markdown"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "word_rich.docx must exit 0: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let md = String::from_utf8(out.stdout).unwrap();
    assert!(
        md.contains("- [x] Checked top-level item"),
        "missing checked top-level list item:\n{md}"
    );
    assert!(
        md.contains("  1. Nested ordered child item"),
        "nested ordered child item must remain indented:\n{md}"
    );
    assert!(
        !md.contains("\n1. Nested ordered child item"),
        "nested ordered child item must NEVER flatten to top level:\n{md}"
    );
    assert!(md.contains("<!-- bodymatter:v1 <table number=\"1\"/> -->"));
    assert!(md.contains("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"));
    assert!(md.contains("<!-- bodymatter:v1 <table number=\"2\"/> -->"));
}

/// Verifies `AOE-04` CLI regression: hidden-first (`[Hidden, Visible]`) AND visible-first
/// (`[Visible, Hidden]`) XLS and XLSB workbooks return the populated visible tab with its
/// exact original 1-based ordinal (`2` for hidden-first, `1` for visible-first) on BOTH
/// full extraction AND `--pages <ordinal>`.
///
/// Accepts no parameters. Panics if the sole visible sheet is omitted or its ordinal shifts.
#[test]
fn cli_regression_aoe04_hidden_first_and_visible_first_xls_and_xlsb_preserve_ordinals() {
    let dir = workdir("aoe04-hidden-visible");
    let hidden_rows: &[&[&str]] = &[&["Secret", "Value"], &["HiddenKey", "999"]];
    let visible_rows: &[&[&str]] = &[&["Metric", "Value"], &["Revenue", "420"]];

    let cases: [(&str, Vec<u8>, u64, &str); 4] = [
        (
            "hidden_first.xls",
            build_cli_xls_workbook(&[
                ("HiddenTab", 1, hidden_rows),
                ("VisibleTab", 0, visible_rows),
            ]),
            2,
            "VisibleTab",
        ),
        (
            "visible_first.xls",
            build_cli_xls_workbook(&[
                ("VisibleTab", 0, visible_rows),
                ("HiddenTab", 1, hidden_rows),
            ]),
            1,
            "VisibleTab",
        ),
        (
            "hidden_first.xlsb",
            build_cli_xlsb_workbook(&[
                ("HiddenTab", 1, hidden_rows),
                ("VisibleTab", 0, visible_rows),
            ]),
            2,
            "VisibleTab",
        ),
        (
            "visible_first.xlsb",
            build_cli_xlsb_workbook(&[
                ("VisibleTab", 0, visible_rows),
                ("HiddenTab", 1, hidden_rows),
            ]),
            1,
            "VisibleTab",
        ),
    ];

    for (filename, bytes, expected_ordinal, expected_name) in cases {
        let path = dir.join(filename);
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.to_str().unwrap();

        // Full extraction: returns sole visible tab with original 1-based ordinal (exit 2 because hidden tab omitted).
        let full = run_scrubbed(&["extract", path_str, "--format", "json"]);
        assert_eq!(
            full.status.code(),
            Some(2),
            "{filename} full: stderr={}",
            String::from_utf8_lossy(&full.stderr)
        );
        let full_json = json(&full);
        assert_eq!(full_json["status"], "partial", "{filename} full");
        let full_units = full_json["content"]["units"].as_array().unwrap();
        assert_eq!(
            full_units.len(),
            1,
            "{filename} full must return sole populated visible tab: {full_json}"
        );
        assert_eq!(
            full_units[0]["unit_index"], expected_ordinal,
            "{filename} full ordinal mismatch"
        );
        assert_eq!(
            full_units[0]["label"], expected_name,
            "{filename} full sheet name mismatch"
        );
        assert_eq!(full_units[0]["rows"][1]["values"][0], "Revenue");
        assert_eq!(full_units[0]["rows"][1]["values"][1], "420");

        // Targeted `--pages <ordinal>-<ordinal>`: selects ONLY the visible tab and exits 0 with exact original ordinal!
        let range_str = format!("{expected_ordinal}-{expected_ordinal}");
        let subset = run_scrubbed(&[
            "extract", path_str, "--pages", &range_str, "--format", "json",
        ]);
        assert_eq!(
            subset.status.code(),
            Some(0),
            "{filename} --pages {range_str}: stdout={} stderr={}",
            String::from_utf8_lossy(&subset.stdout),
            String::from_utf8_lossy(&subset.stderr)
        );
        let sub_json = json(&subset);
        assert_eq!(sub_json["status"], "complete", "{filename} subset");
        let sub_units = sub_json["content"]["units"].as_array().unwrap();
        assert_eq!(sub_units.len(), 1, "{filename} subset");
        assert_eq!(sub_units[0]["unit_index"], expected_ordinal);
        assert_eq!(sub_units[0]["label"], expected_name);
        assert_eq!(sub_units[0]["rows"][1]["values"][0], "Revenue");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Packs one BIFF8 `COLINFO` (`0x007D`) record marking columns `[first, last]` hidden or visible.
///
/// Accepts inclusive 0-based column bounds and hidden flag. Returns encoded BIFF record bytes.
fn cli_biff_colinfo(first: u16, last: u16, hidden: bool) -> Vec<u8> {
    let mut body = [0u8; 12];
    body[0..2].copy_from_slice(&first.to_le_bytes());
    body[2..4].copy_from_slice(&last.to_le_bytes());
    let flags: u16 = if hidden { 0x0001 } else { 0x0000 };
    body[8..10].copy_from_slice(&flags.to_le_bytes());
    cli_biff_rec(0x007D, &body)
}

/// Packs one BIFF8 `ROW` (`0x0208`) record marking `row` hidden (`0x20`) or visible.
///
/// Accepts 0-based row index and hidden flag. Returns encoded BIFF record bytes.
fn cli_biff_row_rec(row: u16, hidden: bool) -> Vec<u8> {
    let mut body = [0u8; 16];
    body[0..2].copy_from_slice(&row.to_le_bytes());
    if hidden {
        body[12] = 0x20;
    }
    cli_biff_rec(0x0208, &body)
}

/// Packs one BIFF8 `LABELSST` (`0x00FD`) cell record at `(row, col)` referencing `isst`.
///
/// Accepts 0-based coordinates and SST index. Returns encoded BIFF record bytes.
fn cli_biff_labelsst(row: u16, col: u16, isst: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(10);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&isst.to_le_bytes());
    cli_biff_rec(0x00FD, &body)
}

/// Packs one BIFF8 `MULRK` (`0x00BD`) record for `row` starting at `col_first` with integer RK values.
///
/// Accepts 0-based row, starting column, and integer values. Returns encoded BIFF record bytes.
fn cli_biff_mulrk(row: u16, col_first: u16, values: &[i32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(6 + values.len() * 6);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col_first.to_le_bytes());
    for &v in values {
        body.extend_from_slice(&0u16.to_le_bytes());
        let rk = ((v as u32) << 2) | 0x02;
        body.extend_from_slice(&rk.to_le_bytes());
    }
    let col_last = col_first + values.len().saturating_sub(1) as u16;
    body.extend_from_slice(&col_last.to_le_bytes());
    cli_biff_rec(0x00BD, &body)
}

/// Wraps a BIFF8 worksheet record sequence with a valid worksheet `BOF` and closing `EOF`.
///
/// Accepts ordered BIFF record slices. Returns a complete BIFF8 worksheet substream.
fn cli_wrap_biff_worksheet(body_records: &[Vec<u8>]) -> Vec<u8> {
    let mut blob = Vec::new();
    let mut bof = [0u8; 16];
    bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes());
    blob.extend(cli_biff_rec(0x0809, &bof));
    for rec in body_records {
        blob.extend_from_slice(rec);
    }
    blob.extend(cli_biff_rec(0x000A, &[]));
    blob
}

/// Builds a synthetic BIFF8 `.xls` OLE2 workbook from raw worksheet substreams and an SST table.
///
/// Accepts `(sheet_name, state, substream)` specs and shared strings. Returns OLE2 `.xls` bytes.
fn build_cli_xls_from_raw_sheets(sheets: &[(&str, u8, Vec<u8>)], sst: &[&str]) -> Vec<u8> {
    let mut sst_body = Vec::new();
    let total = sst.len() as u32;
    sst_body.extend_from_slice(&total.to_le_bytes());
    sst_body.extend_from_slice(&total.to_le_bytes());
    for s in sst {
        let raw = s.as_bytes();
        sst_body.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        sst_body.push(0);
        sst_body.extend_from_slice(raw);
    }
    let sst_rec = cli_biff_rec(0x00FC, &sst_body);

    let mut wb_bof = [0u8; 16];
    wb_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    wb_bof[2..4].copy_from_slice(&0x0005u16.to_le_bytes());
    let prefix = [
        cli_biff_rec(0x0809, &wb_bof),
        cli_biff_rec(0x0042, &1252u16.to_le_bytes()),
    ];
    let pack_bs = |offset: u32, name: &str, state: u8| -> Vec<u8> {
        let raw = name.as_bytes();
        let mut body = Vec::with_capacity(8 + raw.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(state & 0x03);
        body.push(0x00);
        body.push(raw.len() as u8);
        body.push(0);
        body.extend_from_slice(raw);
        cli_biff_rec(0x0085, &body)
    };
    let bs_len: usize = sheets.iter().map(|(n, s, _)| pack_bs(0, n, *s).len()).sum();
    let eof_rec = cli_biff_rec(0x000A, &[]);
    let globals_len: usize =
        prefix.iter().map(Vec::len).sum::<usize>() + bs_len + sst_rec.len() + eof_rec.len();

    let mut stream = Vec::new();
    for rec in &prefix {
        stream.extend_from_slice(rec);
    }
    let mut cursor = globals_len as u32;
    for (name, state, blob) in sheets {
        stream.extend_from_slice(&pack_bs(cursor, name, *state));
        cursor += blob.len() as u32;
    }
    stream.extend_from_slice(&sst_rec);
    stream.extend_from_slice(&eof_rec);
    for (_, _, blob) in sheets {
        stream.extend_from_slice(blob);
    }
    build_minimal_ole_workbook(&stream)
}

/// Packs one MS-XLSB `BrtColInfo` (`60`) record marking columns `[first, last]` hidden or visible.
///
/// Accepts inclusive 0-based column bounds and hidden flag. Returns encoded XLSB record bytes.
fn cli_xlsb_col_info(first: u32, last: u32, hidden: bool) -> Vec<u8> {
    let mut p = Vec::with_capacity(18);
    p.extend_from_slice(&first.to_le_bytes());
    p.extend_from_slice(&last.to_le_bytes());
    p.extend_from_slice(&[0u8; 8]);
    p.extend_from_slice(&u16::from(hidden).to_le_bytes());
    cli_xlsb_rec(60, &p)
}

/// Packs one MS-XLSB `BrtRowHdr` (`0`) record marking row `rw` hidden (`0x10`) or visible.
///
/// Accepts 0-based row index and hidden flag. Returns encoded XLSB record bytes.
fn cli_xlsb_row_hdr(rw: u32, hidden: bool) -> Vec<u8> {
    let mut p = rw.to_le_bytes().to_vec();
    p.extend_from_slice(&[0u8; 7]);
    p.push(if hidden { 0x10 } else { 0x00 });
    p.extend_from_slice(&[0u8; 5]);
    cli_xlsb_rec(0, &p)
}

/// Packs one MS-XLSB `BrtCellSt` (`6`) inline-string cell record at column `col`.
///
/// Accepts 0-based column index and string value. Returns encoded XLSB record bytes.
fn cli_xlsb_cell_st(col: u32, value: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend(cli_xlsb_wstr(value));
    cli_xlsb_rec(6, &p)
}

/// Packs one MS-XLSB `BrtCellRk` (`2`) integer RK cell record at column `col`.
///
/// Accepts 0-based column index and signed 30-bit integer value. Returns encoded XLSB record bytes.
fn cli_xlsb_cell_rk(col: u32, value: i32) -> Vec<u8> {
    let mut p = Vec::with_capacity(12);
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    let rk = ((value as u32) << 2) | 0x02;
    p.extend_from_slice(&rk.to_le_bytes());
    cli_xlsb_rec(2, &p)
}

/// Builds a synthetic `.xlsb` OPC ZIP package from raw BIFF12 worksheet byte streams.
///
/// Accepts `(sheet_name, state, sheet_bytes)` specs. Returns valid stored-ZIP `.xlsb` bytes.
fn build_cli_xlsb_from_raw_sheets(sheets: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(cli_xlsb_wstr(""));
    wb_recs.extend(cli_xlsb_rec(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, state, body)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut decl = Vec::new();
        decl.extend_from_slice(&state.to_le_bytes());
        decl.extend_from_slice(&(num as u32).to_le_bytes());
        decl.extend(cli_xlsb_wstr(&rid));
        decl.extend(cli_xlsb_wstr(name));
        wb_recs.extend(cli_xlsb_rec(156, &decl));
        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));
        parts.push((format!("xl/worksheets/sheet{num}.bin"), body.clone()));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut owned = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    owned.extend(parts);
    let borrowed: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    build_stored_zip(&borrowed)
}

/// Verifies `AOE-03`/`AOE-03R` CLI regression:
/// 1. `word_rich.docx --pages 4-4 --format json` exits `0` with `available == 14`,
///    `unit_index == 4`, and `"Nested ordered child item"` (NOT `"Quoted compliance statement."`).
/// 2. Full `word_rich.docx --format markdown` preserves `- [x] Checked top-level item\n  1. Nested ordered child item`.
/// 3. Synthetic DOCX with explicit `<w:br w:type="page"/>` inside a list parent produces neither
///    `- Continuation` nor detached top-level `\n1. Nested ordered child item`.
///
/// Accepts no parameters. Panics if list-unit ordinals collapse, nested indentation flattens,
/// or an in-list page break emits a spurious bullet.
#[test]
fn cli_regression_aoe03r_word_rich_unit4_and_in_list_page_break() {
    let corpus = anydoc_corpus_dir();
    let rich_docx = corpus.join("word_rich.docx");
    let rich_str = rich_docx.to_str().unwrap();

    // 1. --pages 4-4 --format json
    let unit4_out = run_scrubbed(&["extract", rich_str, "--pages", "4-4", "--format", "json"]);
    assert_eq!(
        unit4_out.status.code(),
        Some(0),
        "word_rich.docx --pages 4-4 must exit 0: stderr={}",
        String::from_utf8_lossy(&unit4_out.stderr)
    );
    let unit4_json = json(&unit4_out);
    assert_eq!(unit4_json["status"], "complete");
    assert_eq!(unit4_json["selection"]["available"]["value"], 14);
    assert_eq!(
        unit4_json["selection"]["returned_indices"],
        serde_json::json!([4])
    );
    let units = unit4_json["content"]["units"].as_array().unwrap();
    assert_eq!(units.len(), 1);
    assert_eq!(units[0]["unit_index"], 4);
    assert_eq!(units[0]["text"], "Nested ordered child item");
    assert_ne!(units[0]["text"], "Quoted compliance statement.");

    // 2. Full --format markdown preserves nested list hierarchy directly under checked parent
    let md_out = run_scrubbed(&["extract", rich_str, "--format", "markdown"]);
    assert_eq!(md_out.status.code(), Some(0));
    let md = String::from_utf8(md_out.stdout).unwrap();
    assert!(
        md.contains("- [x] Checked top-level item\n  1. Nested ordered child item"),
        "expected tight nested list indentation:\n{md}"
    );
    assert!(
        !md.contains("\n1. Nested ordered child item"),
        "nested child must never detach to top level:\n{md}"
    );

    // 3. Synthetic DOCX with explicit <w:br w:type="page"/> inside list parent
    let dir = workdir("aoe03r-in-list-break");
    let ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;
    let doc_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>"#;
    let numbering = br#"<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl><w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>"#;
    let doc_xml = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Title paragraph</w:t></w:r></w:p><w:p><w:r><w:t>Intro paragraph</w:t></w:r></w:p><w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t><w:br w:type="page"/><w:t>Continuation of checked item</w:t></w:r></w:p><w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p></w:body></w:document>"#;

    let in_list_path = dir.join("in_list_break.docx");
    std::fs::write(
        &in_list_path,
        build_stored_zip(&[
            ("[Content_Types].xml", ct),
            ("_rels/.rels", root_rels),
            ("word/_rels/document.xml.rels", doc_rels),
            ("word/numbering.xml", numbering),
            ("word/document.xml", doc_xml),
        ]),
    )
    .unwrap();

    let in_list_out = run_scrubbed(&[
        "extract",
        in_list_path.to_str().unwrap(),
        "--format",
        "markdown",
    ]);
    assert_eq!(
        in_list_out.status.code(),
        Some(0),
        "in-list page break DOCX must exit 0: stderr={}",
        String::from_utf8_lossy(&in_list_out.stderr)
    );
    let in_list_md = String::from_utf8(in_list_out.stdout).unwrap();
    assert!(in_list_md.contains("- [x] Checked top-level item"));
    assert!(in_list_md.contains("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"));
    assert!(
        in_list_md.contains("  Continuation of checked item"),
        "expected indented continuation paragraph:\n{in_list_md}"
    );
    assert!(
        !in_list_md.contains("- Continuation"),
        "in-list page break must NOT emit `- Continuation`:\n{in_list_md}"
    );
    assert!(
        in_list_md.contains("  1. Nested ordered child item"),
        "expected indented nested child after in-list break:\n{in_list_md}"
    );
    assert!(
        !in_list_md.contains("\n1. Nested ordered child item"),
        "nested child must NOT detach to top level:\n{in_list_md}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-04R` CLI regression: XLS and XLSB workbooks with 7 leading hidden-column-only
/// rows before visible `"Inventory"` exit `0` with `status == "complete"` and extract `"Inventory"`.
///
/// Accepts no parameters. Panics if hidden-column-only rows exhaust preview quotas or return empty.
#[test]
fn cli_regression_aoe04r_xls_and_xlsb_hidden_column_rows_before_inventory() {
    let dir = workdir("aoe04r-hidden-col-7");

    let mut xls_recs = vec![cli_biff_colinfo(0, 0, true)];
    for r in 0..7u16 {
        xls_recs.push(cli_biff_labelsst(r, 0, 0));
    }
    xls_recs.push(cli_biff_labelsst(7, 0, 0));
    xls_recs.push(cli_biff_labelsst(7, 1, 1));
    let xls_bytes = build_cli_xls_from_raw_sheets(
        &[("Inventory", 0, cli_wrap_biff_worksheet(&xls_recs))],
        &["HiddenId", "Inventory"],
    );

    let mut xlsb_recs = cli_xlsb_col_info(0, 0, true);
    for r in 0..7u32 {
        xlsb_recs.extend(cli_xlsb_row_hdr(r, false));
        xlsb_recs.extend(cli_xlsb_cell_st(0, "HiddenId"));
    }
    xlsb_recs.extend(cli_xlsb_row_hdr(7, false));
    xlsb_recs.extend(cli_xlsb_cell_st(0, "HiddenId"));
    xlsb_recs.extend(cli_xlsb_cell_st(1, "Inventory"));
    let xlsb_bytes = build_cli_xlsb_from_raw_sheets(&[("Inventory", 0, xlsb_recs)]);

    for (filename, bytes) in [
        ("hidden_col_7.xls", xls_bytes),
        ("hidden_col_7.xlsb", xlsb_bytes),
    ] {
        let path = dir.join(filename);
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.to_str().unwrap();

        let json_out = run_scrubbed(&["extract", path_str, "--format", "json"]);
        assert_eq!(
            json_out.status.code(),
            Some(0),
            "{filename} must exit 0: stdout={} stderr={}",
            String::from_utf8_lossy(&json_out.stdout),
            String::from_utf8_lossy(&json_out.stderr)
        );
        let report = json(&json_out);
        assert_eq!(report["status"], "complete", "{filename}");
        assert_eq!(report["completeness"], "exact", "{filename}");
        let units = report["content"]["units"].as_array().unwrap();
        assert_eq!(units.len(), 1, "{filename}");
        assert_eq!(units[0]["label"], "Inventory", "{filename}");
        assert_eq!(
            units[0]["rows"][0]["values"],
            serde_json::json!(["Inventory"])
        );

        let md_out = run_scrubbed(&["extract", path_str, "--format", "markdown"]);
        assert_eq!(md_out.status.code(), Some(0), "{filename} markdown");
        let md = String::from_utf8(md_out.stdout).unwrap();
        assert!(md.contains("Inventory"), "{filename}: {md}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-07R` CLI regression: 2-sheet XLS and XLSB where Sheet 1 (`Summary`) succeeds
/// and Sheet 2 (`Archive Grid`) exceeds 262,144 cells:
/// - `--pages 1-1` exits `0` with `"Summary"` / `"Verified summary"`.
/// - Whole-workbook exits `2` (`status == "partial"`) WITH Sheet 1 `"Summary"` / `"Verified summary"`
///   retained across JSON, text, and Markdown outputs and `legacy_workbook_cell_cap` in diagnostics.
///
/// Accepts no parameters. Panics if Sheet 1 is dropped on whole-workbook cap or diagnostics omit the cap code.
#[test]
fn cli_regression_aoe07r_later_sheet_cell_cap_preserves_summary_across_outputs() {
    let dir = workdir("aoe07r-later-sheet-cap");

    let xls_summary = cli_wrap_biff_worksheet(&[cli_biff_labelsst(0, 0, 0)]);
    let mut xls_bomb_recs = Vec::with_capacity(2_700);
    let mulrk_vals = vec![1i32; 200];
    for r in 0u16..1_350 {
        xls_bomb_recs.push(cli_biff_row_rec(r, true));
        xls_bomb_recs.push(cli_biff_mulrk(r, 0, &mulrk_vals));
    }
    let xls_bytes = build_cli_xls_from_raw_sheets(
        &[
            ("Summary", 0, xls_summary),
            ("Archive Grid", 0, cli_wrap_biff_worksheet(&xls_bomb_recs)),
        ],
        &["Verified summary"],
    );

    let mut xlsb_summary = cli_xlsb_row_hdr(0, false);
    xlsb_summary.extend(cli_xlsb_cell_st(0, "Verified summary"));
    let mut xlsb_bomb = Vec::new();
    for r in 0u32..27 {
        xlsb_bomb.extend(cli_xlsb_row_hdr(r, true));
        for c in 0u32..10_000 {
            xlsb_bomb.extend(cli_xlsb_cell_rk(c, 1));
        }
    }
    let xlsb_bytes = build_cli_xlsb_from_raw_sheets(&[
        ("Summary", 0, xlsb_summary),
        ("Archive Grid", 0, xlsb_bomb),
    ]);

    for (filename, bytes) in [("later_cap.xls", xls_bytes), ("later_cap.xlsb", xlsb_bytes)] {
        let path = dir.join(filename);
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.to_str().unwrap();

        // --pages 1-1 -> exit 0, Summary extracted cleanly
        let page1 = run_scrubbed(&["extract", path_str, "--pages", "1-1", "--format", "json"]);
        assert_eq!(
            page1.status.code(),
            Some(0),
            "{filename} --pages 1-1: stderr={}",
            String::from_utf8_lossy(&page1.stderr)
        );
        let p1_json = json(&page1);
        assert_eq!(p1_json["status"], "complete", "{filename} --pages 1-1");
        assert_eq!(p1_json["content"]["units"][0]["label"], "Summary");
        assert_eq!(
            p1_json["content"]["units"][0]["rows"][0]["values"],
            serde_json::json!(["Verified summary"])
        );

        // Whole workbook JSON -> exit 2 (partial), Sheet 1 retained, legacy_workbook_cell_cap present
        let all_json_out = run_scrubbed(&["extract", path_str, "--format", "json"]);
        assert_eq!(
            all_json_out.status.code(),
            Some(2),
            "{filename} all json: stdout={} stderr={}",
            String::from_utf8_lossy(&all_json_out.stdout),
            String::from_utf8_lossy(&all_json_out.stderr)
        );
        let all_json = json(&all_json_out);
        assert_eq!(all_json["status"], "partial", "{filename}");
        assert_eq!(all_json["completeness"], "partial", "{filename}");
        assert_eq!(
            all_json["selection"]["omitted"], "safety_limit",
            "{filename}"
        );
        let units = all_json["content"]["units"].as_array().unwrap();
        assert_eq!(
            units.len(),
            1,
            "{filename}: Sheet 1 Summary must be preserved: {all_json}"
        );
        assert_eq!(units[0]["unit_index"], 1);
        assert_eq!(units[0]["label"], "Summary");
        assert_eq!(
            units[0]["rows"][0]["values"],
            serde_json::json!(["Verified summary"])
        );
        let diags = all_json["diagnostics"].as_array().unwrap();
        assert!(
            diags
                .iter()
                .any(|d| d["code"] == "legacy_workbook_cell_cap"),
            "{filename}: expected legacy_workbook_cell_cap in diagnostics: {diags:?}"
        );

        // Whole workbook text -> exit 2, retains Verified summary
        let all_text = run_scrubbed(&["extract", path_str, "--format", "text"]);
        assert_eq!(all_text.status.code(), Some(2), "{filename} all text");
        let text_stdout = String::from_utf8(all_text.stdout).unwrap();
        assert!(
            text_stdout.contains("Verified summary"),
            "{filename} text missing Summary:\n{text_stdout}"
        );

        // Whole workbook markdown -> exit 2, retains Sheet 1 marker and Verified summary
        let all_md = run_scrubbed(&["extract", path_str, "--format", "markdown"]);
        assert_eq!(all_md.status.code(), Some(2), "{filename} all md");
        let md_stdout = String::from_utf8(all_md.stdout).unwrap();
        assert!(
            md_stdout.contains("<!-- bodymatter:v1 <sheet number=\"1\" name=\"Summary\"/> -->"),
            "{filename} md missing Sheet 1 marker:\n{md_stdout}"
        );
        assert!(
            md_stdout.contains("Verified summary"),
            "{filename} md missing Summary:\n{md_stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-06R` CLI regression: `--max-chars 27` on BOTH modern workbooks (`XLSX`, `ODS`)
/// and legacy workbooks (`XLS`, `XLSB`) exits `2`, retains `<= 27` chars in JSON, and emits the
/// retained TSV row payload STRICTLY ONCE (never duplicated twice) in `--format text` on stdout
/// and when combined with `--output-dir`.
///
/// Accepts no parameters. Panics if `--format text` duplicates worksheet rows or exceeds 27 chars.
#[test]
fn cli_regression_aoe06r_worksheet_max_chars_27_text_not_duplicated() {
    let corpus = anydoc_corpus_dir();
    let dir = workdir("aoe06r-max-chars-27");

    for (label, filename) in [
        ("xlsx", "workbook_multi.xlsx"),
        ("ods", "workbook_odf.ods"),
        ("xls", "workbook_single.xls"),
        ("xlsb", "workbook_single.xlsb"),
    ] {
        let path = corpus.join(filename);
        let path_str = path.to_str().unwrap();

        // 1. JSON check: exit 2, partial, retained row/text chars <= 27
        let json_out = run_scrubbed(&[
            "extract",
            path_str,
            "--pages",
            "1-1",
            "--max-chars",
            "27",
            "--format",
            "json",
        ]);
        assert_eq!(
            json_out.status.code(),
            Some(2),
            "{label} ({filename}) json must exit 2: stdout={} stderr={}",
            String::from_utf8_lossy(&json_out.stdout),
            String::from_utf8_lossy(&json_out.stderr)
        );
        let report = json(&json_out);
        assert_eq!(report["status"], "partial", "{label}");
        let unit = &report["content"]["units"][0];
        let rows = unit["rows"].as_array().unwrap();
        assert!(!rows.is_empty(), "{label}: expected retained rows");
        let expected_tsv = rows
            .iter()
            .map(|r| {
                r["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect::<Vec<_>>()
                    .join("\t")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let cell_char_total: usize = rows
            .iter()
            .flat_map(|r| r["values"].as_array().unwrap().iter())
            .map(|v| v.as_str().unwrap().chars().count())
            .sum();
        assert!(
            cell_char_total <= 27,
            "{label}: JSON rows exceeded 27 chars ({cell_char_total}): {rows:?}"
        );
        if let Some(unit_text) = unit.get("text").and_then(Value::as_str) {
            assert!(
                unit_text.chars().count() <= 27,
                "{label}: JSON unit.text exceeded 27 chars: {unit_text:?}"
            );
        }

        // 2. Plain-text stdout: exit 2, TSV payload appears STRICTLY ONCE (never twice!)
        let text_out = run_scrubbed(&[
            "extract",
            path_str,
            "--pages",
            "1-1",
            "--max-chars",
            "27",
            "--format",
            "text",
        ]);
        assert_eq!(text_out.status.code(), Some(2), "{label} text");
        let text_stdout = String::from_utf8(text_out.stdout).unwrap();
        assert_eq!(
            text_stdout.matches(&expected_tsv).count(),
            1,
            "{label}: --format text must emit capped worksheet TSV strictly ONCE, not twice:\n{text_stdout}"
        );

        // 3. Combined `--format text --output-dir`: stdout matches identically (strictly once)
        //    and saved JSON/Markdown artifacts exist cleanly under `--output-dir`.
        let out_dir = dir.join(format!("out-{label}"));
        let save_out = run_scrubbed(&[
            "extract",
            path_str,
            "--pages",
            "1-1",
            "--max-chars",
            "27",
            "--format",
            "text",
            "--output-dir",
            out_dir.to_str().unwrap(),
        ]);
        assert_eq!(save_out.status.code(), Some(2), "{label} text+output-dir");
        let save_stdout = String::from_utf8(save_out.stdout).unwrap();
        assert_eq!(
            save_stdout, text_stdout,
            "{label}: stdout parity with --output-dir"
        );
        assert_eq!(
            save_stdout.matches(&expected_tsv).count(),
            1,
            "{label}: --format text --output-dir duplicated worksheet TSV:\n{save_stdout}"
        );
        let saved_jsons: Vec<PathBuf> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|ext| ext.to_str()) == Some("json"))
            .collect();
        assert_eq!(
            saved_jsons.len(),
            1,
            "{label}: expected saved .json artifact"
        );
        let saved_mds: Vec<PathBuf> = std::fs::read_dir(&out_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|ext| ext.to_str()) == Some("md"))
            .collect();
        assert_eq!(saved_mds.len(), 1, "{label}: expected saved .md artifact");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Packs one BIFF8 `MERGEDCELLS` (`0x00E5`) record from inclusive `(r1, r2, c1, c2)` cell ranges.
///
/// Accepts a slice of `(r1, r2, c1, c2)` tuples. Returns encoded BIFF record bytes. Cannot fail.
fn cli_biff_mergedcells(ranges: &[(u16, u16, u16, u16)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(2 + ranges.len() * 8);
    body.extend_from_slice(&(ranges.len() as u16).to_le_bytes());
    for &(r1, r2, c1, c2) in ranges {
        body.extend_from_slice(&r1.to_le_bytes());
        body.extend_from_slice(&r2.to_le_bytes());
        body.extend_from_slice(&c1.to_le_bytes());
        body.extend_from_slice(&c2.to_le_bytes());
    }
    cli_biff_rec(0x00E5, &body)
}

/// Packs one BIFF8 `NUMBER` (`0x0203`) IEEE-754 floating-point cell record at `(row, col)`.
///
/// Accepts 0-based `row`, `col`, and `f64` value. Returns encoded BIFF record bytes. Cannot fail.
fn cli_biff_number(row: u16, col: u16, value: f64) -> Vec<u8> {
    let mut body = Vec::with_capacity(14);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&value.to_le_bytes());
    cli_biff_rec(0x0203, &body)
}

/// Packs one BIFF8 `FORMULA` (`0x0006`) record whose cached value lives in a trailing `STRING` record.
///
/// Accepts 0-based `row` and `col`. Returns encoded BIFF record bytes. Cannot fail.
fn cli_biff_formula_cached_str(row: u16, col: u16) -> Vec<u8> {
    let mut body = [0u8; 22];
    body[0..2].copy_from_slice(&row.to_le_bytes());
    body[2..4].copy_from_slice(&col.to_le_bytes());
    body[6] = 0x00;
    body[12] = 0xFF;
    body[13] = 0xFF;
    cli_biff_rec(0x0006, &body)
}

/// Packs one BIFF8 `STRING` (`0x0207`) record encoded as Latin-1 (`wide = false`) or UTF-16LE.
///
/// Accepts string value and `wide` encoding toggle. Returns encoded BIFF record bytes. Cannot fail.
fn cli_biff_string_rec(value: &str, wide: bool) -> Vec<u8> {
    let mut body = Vec::new();
    if wide {
        let units: Vec<u16> = value.encode_utf16().collect();
        body.extend_from_slice(&(units.len() as u16).to_le_bytes());
        body.push(0x01);
        for u in units {
            body.extend_from_slice(&u.to_le_bytes());
        }
    } else {
        let raw = value.as_bytes();
        body.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        body.push(0x00);
        body.extend_from_slice(raw);
    }
    cli_biff_rec(0x0207, &body)
}

/// Packs one MS-XLSB `BrtMergeCell` (`176`) record covering inclusive `[r1..=r2, c1..=c2]`.
///
/// Accepts 0-based inclusive bounds. Returns encoded XLSB record bytes. Cannot fail.
fn cli_xlsb_merge_cell(r1: u32, r2: u32, c1: u32, c2: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(16);
    p.extend_from_slice(&r1.to_le_bytes());
    p.extend_from_slice(&r2.to_le_bytes());
    p.extend_from_slice(&c1.to_le_bytes());
    p.extend_from_slice(&c2.to_le_bytes());
    cli_xlsb_rec(176, &p)
}

/// Builds a synthetic `.xlsb` OPC ZIP package from raw worksheet streams plus extra package parts
/// (such as worksheet `.rels` and VML drawing XML parts).
///
/// Accepts `(sheet_name, state, sheet_bytes)` specs and `(entry_name, bytes)` extra parts.
/// Returns stored-ZIP `.xlsb` bytes. Panics on ZIP serialization failure.
fn build_cli_xlsb_with_extras(
    sheets: &[(&str, u32, Vec<u8>)],
    extra_parts: &[(&str, Vec<u8>)],
) -> Vec<u8> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(cli_xlsb_wstr(""));
    wb_recs.extend(cli_xlsb_rec(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, state, body)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut decl = Vec::new();
        decl.extend_from_slice(&state.to_le_bytes());
        decl.extend_from_slice(&(num as u32).to_le_bytes());
        decl.extend(cli_xlsb_wstr(&rid));
        decl.extend(cli_xlsb_wstr(name));
        wb_recs.extend(cli_xlsb_rec(156, &decl));
        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));
        parts.push((format!("xl/worksheets/sheet{num}.bin"), body.clone()));
    }
    for (name, body) in extra_parts {
        parts.push(((*name).to_owned(), body.clone()));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Default Extension="vml" ContentType="application/vnd.openxmlformats-officedocument.vmlDrawing"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut owned = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    owned.extend(parts);
    let borrowed: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    build_stored_zip(&borrowed)
}

/// Verifies `AOE-03R3` and `AOE-16` end-to-end through the real `glassbox` CLI (`PATH=""`):
/// 1. Unordered parent with `<w:br w:type="page"/>` + continuation + nested ordered child emits
///    2-space indented `  <!-- bodymatter:v1 <page-break number="1"/> -->`, 2-space continuation,
///    and 2-space `  1. Nested ordered child item` under `--format markdown`, and preserves exact
///    indentation and list structure under `--format markdown --no-markers`.
/// 2. Ordered parent (`1. `) + nested ordered child (`1. `) indents the child by **3 spaces**
///    (`"   1. Nested ordered child item"`) under BOTH `--format markdown` and `--no-markers`.
///
/// Accepts no parameters. Panics if CommonMark indentation, marker alignment, or `--no-markers`
/// structure regresses.
#[test]
fn cli_regression_aoe03r3_and_aoe16_docx_in_list_break_and_ordered_parent_commonmark() {
    let dir = workdir("aoe03r3-aoe16-commonmark");
    let ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;
    let doc_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>"#;

    // 1. Unordered parent with explicit <w:br w:type="page"/> + continuation + nested ordered child
    let bullet_numbering = br#"<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl><w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>"#;
    let bullet_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t><w:br w:type="page"/><w:t>Continuation of checked item</w:t></w:r></w:p><w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p></w:body></w:document>"#;
    let bullet_path = dir.join("in_list_break_commonmark.docx");
    std::fs::write(
        &bullet_path,
        build_stored_zip(&[
            ("[Content_Types].xml", ct),
            ("_rels/.rels", root_rels),
            ("word/_rels/document.xml.rels", doc_rels),
            ("word/numbering.xml", bullet_numbering),
            ("word/document.xml", bullet_doc),
        ]),
    )
    .unwrap();
    let bullet_str = bullet_path.to_str().unwrap();

    let md_markers = run_scrubbed(&["extract", bullet_str, "--format", "markdown"]);
    assert_eq!(
        md_markers.status.code(),
        Some(0),
        "unordered in-list break markdown failed: stderr={}",
        String::from_utf8_lossy(&md_markers.stderr)
    );
    let md_with = String::from_utf8(md_markers.stdout).unwrap();
    let expected_with = concat!(
        "- [x] Checked top-level item\n\n",
        "  <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
        "  Continuation of checked item\n",
        "  1. Nested ordered child item",
    );
    assert!(
        md_with.contains(expected_with),
        "expected 2-space list-aligned marker, continuation, and child:\n{md_with}"
    );
    assert!(
        !md_with.contains("\n<!-- bodymatter:v1 <page-break"),
        "in-list page-break marker must not sit at column 0:\n{md_with}"
    );
    assert!(!md_with.contains("- Continuation"));
    assert!(!md_with.contains("\n1. Nested ordered child item"));

    let md_nomark = run_scrubbed(&[
        "extract",
        bullet_str,
        "--format",
        "markdown",
        "--no-markers",
    ]);
    assert_eq!(md_nomark.status.code(), Some(0));
    let md_without = String::from_utf8(md_nomark.stdout).unwrap();
    assert!(!md_without.contains("<!-- bodymatter:v1 "));
    assert!(
        md_without.contains(concat!(
            "- [x] Checked top-level item\n\n",
            "  Continuation of checked item\n",
            "  1. Nested ordered child item",
        )),
        "--no-markers must preserve exact 2-space continuation & child indentation:\n{md_without}"
    );
    assert!(!md_without.contains("- Continuation"));
    assert!(!md_without.contains("\n1. Nested ordered child item"));

    // 2. Ordered parent (`1. `) + nested ordered child (`1. `) -> 3-space child indent!
    let ordered_numbering = br#"<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/></w:lvl><w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>"#;
    let ordered_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Ordered parent item</w:t></w:r></w:p><w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p></w:body></w:document>"#;
    let ordered_path = dir.join("ordered_parent_commonmark.docx");
    std::fs::write(
        &ordered_path,
        build_stored_zip(&[
            ("[Content_Types].xml", ct),
            ("_rels/.rels", root_rels),
            ("word/_rels/document.xml.rels", doc_rels),
            ("word/numbering.xml", ordered_numbering),
            ("word/document.xml", ordered_doc),
        ]),
    )
    .unwrap();
    let ordered_str = ordered_path.to_str().unwrap();

    for extra_args in [&[][..], &["--no-markers"][..]] {
        let mut args = vec!["extract", ordered_str, "--format", "markdown"];
        args.extend_from_slice(extra_args);
        let out = run_scrubbed(&args);
        assert_eq!(
            out.status.code(),
            Some(0),
            "ordered parent ({extra_args:?}) failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let md = String::from_utf8(out.stdout).unwrap();
        assert!(
            md.contains("1. Ordered parent item\n   1. Nested ordered child item"),
            "ordered parent ({extra_args:?}) must indent child by 3 spaces:\n{md}"
        );
        assert!(
            !md.contains("\n  1. Nested ordered child item"),
            "ordered parent ({extra_args:?}) must NOT use 2-space indent:\n{md}"
        );
        assert!(
            !md.contains("\n1. Nested ordered child item"),
            "ordered parent ({extra_args:?}) must NOT flatten child:\n{md}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-17` CLI regression: a sparse-directory XLSB where directory slot 1 is corrupt
/// (compacting metadata worksheet names to `["Second", "Third"]`), slot 2 is `"Second"`
/// (`"Second value"`), and slot 3 is `"Third"` (`"Third value"`) emits `unit_index = 2,
/// label = "Second"` in JSON AND `<!-- bodymatter:v1 <sheet number="2" name="Second"/> -->`
/// (never `name="Third"`) in Markdown for `--pages 2-2`.
///
/// Accepts no parameters. Panics if compacted metadata names shift the Markdown sheet marker name.
#[test]
fn cli_regression_aoe17_xlsb_sparse_directory_markdown_marker_name() {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let dir = workdir("aoe17-xlsb-sparse-marker");

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(cli_xlsb_wstr(""));
    wb_recs.extend(cli_xlsb_rec(153, &prop));
    // Slot 1: truncated/corrupt BrtBundleSh record -> unreadable placeholder compacted out of metadata!
    wb_recs.extend(cli_xlsb_rec(156, &[0u8; 4]));
    for (num, rid, name) in [(2u32, "rId2", "Second"), (3u32, "rId3", "Third")] {
        let mut decl = Vec::new();
        decl.extend_from_slice(&0u32.to_le_bytes());
        decl.extend_from_slice(&num.to_le_bytes());
        decl.extend(cli_xlsb_wstr(rid));
        decl.extend(cli_xlsb_wstr(name));
        wb_recs.extend(cli_xlsb_rec(156, &decl));
    }

    let mut sh2 = cli_xlsb_row_hdr(0, false);
    sh2.extend(cli_xlsb_cell_st(0, "Second value"));
    let mut sh3 = cli_xlsb_row_hdr(0, false);
    sh3.extend(cli_xlsb_cell_st(0, "Third value"));

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/></Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId2" Type="{NS_R}/worksheet" Target="worksheets/sheet2.bin"/><Relationship Id="rId3" Type="{NS_R}/worksheet" Target="worksheets/sheet3.bin"/></Relationships>"#
    );
    let xlsb_path = dir.join("sparse_directory.xlsb");
    std::fs::write(
        &xlsb_path,
        build_stored_zip(&[
            ("[Content_Types].xml", ct_xml.as_bytes()),
            ("_rels/.rels", root_rels.as_bytes()),
            ("xl/_rels/workbook.bin.rels", wb_rels.as_bytes()),
            ("xl/workbook.bin", &wb_recs),
            ("xl/worksheets/sheet2.bin", &sh2),
            ("xl/worksheets/sheet3.bin", &sh3),
        ]),
    )
    .unwrap();
    let path_str = xlsb_path.to_str().unwrap();

    let json_out = run_scrubbed(&["extract", path_str, "--pages", "2-2", "--format", "json"]);
    assert_eq!(
        json_out.status.code(),
        Some(2),
        "sparse XLSB with corrupt slot 1 must exit 2 (metadata warning): stdout={} stderr={}",
        String::from_utf8_lossy(&json_out.stdout),
        String::from_utf8_lossy(&json_out.stderr)
    );
    let rep = json(&json_out);
    assert_eq!(rep["status"], "partial");
    assert_eq!(
        rep["metadata"]["structure"]["names"]["sheets"],
        serde_json::json!(["Second", "Third"]),
        "corrupt slot 1 must compact metadata sheet names to prove AOE-17 precondition"
    );
    let units = rep["content"]["units"].as_array().unwrap();
    assert_eq!(units.len(), 1);
    assert_eq!(units[0]["unit_index"], 2);
    assert_eq!(units[0]["label"], "Second");
    assert_eq!(
        units[0]["rows"][0]["values"],
        serde_json::json!(["Second value"])
    );

    let md_out = run_scrubbed(&[
        "extract", path_str, "--pages", "2-2", "--format", "markdown",
    ]);
    assert_eq!(
        md_out.status.code(),
        Some(2),
        "sparse XLSB --pages 2-2 markdown must exit 2 (metadata warning): stderr={}",
        String::from_utf8_lossy(&md_out.stderr)
    );
    let md = String::from_utf8(md_out.stdout).unwrap();
    assert!(
        md.contains("<!-- bodymatter:v1 <sheet number=\"2\" name=\"Second\"/> -->"),
        "Markdown marker must use authoritative unit.label \"Second\":\n{md}"
    );
    assert!(
        md.contains("Second value"),
        "missing sheet 2 content:\n{md}"
    );
    assert!(
        !md.contains("name=\"Third\""),
        "Markdown marker must NEVER drift to compacted name \"Third\":\n{md}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-18` CLI regression: synthetic XLS and XLSB workbooks where hidden column A holds
/// `"Quarterly total"` merged across `A1:C1` (columns B–C visible) above visible row 2 data exit
/// `0` and preserve `"Quarterly total"` across JSON, Markdown, and text outputs.
///
/// Accepts no parameters. Panics if hidden-origin merged headings are dropped by isolation.
#[test]
fn cli_regression_aoe18_xls_and_xlsb_hidden_origin_merge_retains_heading() {
    let dir = workdir("aoe18-hidden-origin-merge");

    // 1. XLS: col 0 hidden, A1="Quarterly total" merged across A1:C1, row 1 cols 1..=2 = "Q1","Q2".
    let xls_sheet = cli_wrap_biff_worksheet(&[
        cli_biff_colinfo(0, 0, true),
        cli_biff_labelsst(0, 0, 0),
        cli_biff_labelsst(1, 1, 1),
        cli_biff_labelsst(1, 2, 2),
        cli_biff_mergedcells(&[(0, 0, 0, 2)]),
    ]);
    let xls_bytes = build_cli_xls_from_raw_sheets(
        &[("Totals", 0, xls_sheet)],
        &["Quarterly total", "Q1", "Q2"],
    );

    // 2. XLSB: col 0 hidden, A1="Quarterly total" merged across A1:C1, row 1 cols 1..=2 = "Q1","Q2".
    let mut xlsb_sheet = cli_xlsb_col_info(0, 0, true);
    xlsb_sheet.extend(cli_xlsb_row_hdr(0, false));
    xlsb_sheet.extend(cli_xlsb_cell_st(0, "Quarterly total"));
    xlsb_sheet.extend(cli_xlsb_row_hdr(1, false));
    xlsb_sheet.extend(cli_xlsb_cell_st(1, "Q1"));
    xlsb_sheet.extend(cli_xlsb_cell_st(2, "Q2"));
    xlsb_sheet.extend(cli_xlsb_merge_cell(0, 0, 0, 2));
    let xlsb_bytes = build_cli_xlsb_from_raw_sheets(&[("Totals", 0, xlsb_sheet)]);

    for (filename, bytes) in [
        ("hidden_origin_merge.xls", xls_bytes),
        ("hidden_origin_merge.xlsb", xlsb_bytes),
    ] {
        let path = dir.join(filename);
        std::fs::write(&path, bytes).unwrap();
        let path_str = path.to_str().unwrap();

        let j_out = run_scrubbed(&["extract", path_str, "--format", "json"]);
        assert_eq!(
            j_out.status.code(),
            Some(0),
            "{filename} json must exit 0: stdout={} stderr={}",
            String::from_utf8_lossy(&j_out.stdout),
            String::from_utf8_lossy(&j_out.stderr)
        );
        let rep = json(&j_out);
        assert_eq!(rep["status"], "complete", "{filename}");
        assert_eq!(rep["completeness"], "exact", "{filename}");
        let j_str = rep.to_string();
        assert!(
            j_str.contains("Quarterly total"),
            "{filename} json missing merged heading: {j_str}"
        );
        assert!(j_str.contains("Q1") && j_str.contains("Q2"));

        let md_out = run_scrubbed(&["extract", path_str, "--format", "markdown"]);
        assert_eq!(md_out.status.code(), Some(0), "{filename} markdown");
        let md = String::from_utf8(md_out.stdout).unwrap();
        assert!(
            md.contains("Quarterly total"),
            "{filename} markdown missing merged heading:\n{md}"
        );

        let txt_out = run_scrubbed(&["extract", path_str, "--format", "text"]);
        assert_eq!(txt_out.status.code(), Some(0), "{filename} text");
        let txt = String::from_utf8(txt_out.stdout).unwrap();
        assert!(
            txt.contains("Quarterly total"),
            "{filename} text missing merged heading:\n{txt}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-19` CLI regression: paired synthetic XLSB fixtures with a VML checkbox
/// `"Approved"` anchored on visible row 0 vs hidden row 0 retain `"Approved"` in the visible
/// case and omit `"Approved"` completely across JSON, text, and Markdown in the hidden case.
///
/// Accepts no parameters. Panics if a hidden-row VML checkbox leaks or a visible checkbox vanishes.
#[test]
fn cli_regression_aoe19_xlsb_hidden_row_checkbox_omitted_and_visible_retained() {
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const VML_REL: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing";

    let dir = workdir("aoe19-xlsb-vml-checkbox");
    let vml = r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
        <v:shape id="_x0000_s1025" type="#_x0000_t201" style="position:absolute">
          <v:textbox><div><font>Approved</font></div></v:textbox>
          <x:ClientData ObjectType="Checkbox"><x:Anchor>0, 0, 0, 0, 1, 0, 1, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
        </v:shape></xml>"##;
    let sh_rels = format!(
        r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{VML_REL}" Target="../drawings/vmlDrawing1.vml"/></Relationships>"#
    );
    let vml_extras = [
        ("xl/worksheets/_rels/sheet1.bin.rels", sh_rels.into_bytes()),
        ("xl/drawings/vmlDrawing1.vml", vml.as_bytes().to_vec()),
    ];

    // Visible case: row 0 visible + VML checkbox "Approved"
    let visible_bytes =
        build_cli_xlsb_with_extras(&[("Approval", 0, cli_xlsb_row_hdr(0, false))], &vml_extras);
    let visible_path = dir.join("visible_checkbox.xlsb");
    std::fs::write(&visible_path, visible_bytes).unwrap();
    let vis_str = visible_path.to_str().unwrap();

    for fmt in ["json", "text", "markdown"] {
        let out = run_scrubbed(&["extract", vis_str, "--format", fmt]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "visible checkbox ({fmt}) must exit 0: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains("Approved"),
            "visible checkbox ({fmt}) missing Approved:\n{stdout}"
        );
    }

    // Hidden case: row 0 hidden + VML checkbox "Approved" + visible row 1 ("Item")
    let mut hidden_sheet = cli_xlsb_row_hdr(0, true);
    hidden_sheet.extend(cli_xlsb_row_hdr(1, false));
    hidden_sheet.extend(cli_xlsb_cell_st(0, "Item"));
    let hidden_bytes = build_cli_xlsb_with_extras(&[("Approval", 0, hidden_sheet)], &vml_extras);
    let hidden_path = dir.join("hidden_checkbox.xlsb");
    std::fs::write(&hidden_path, hidden_bytes).unwrap();
    let hid_str = hidden_path.to_str().unwrap();

    for fmt in ["json", "text", "markdown"] {
        let out = run_scrubbed(&["extract", hid_str, "--format", fmt]);
        assert_eq!(
            out.status.code(),
            Some(0),
            "hidden checkbox ({fmt}) must exit 0: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(
            stdout.contains("Item"),
            "hidden checkbox ({fmt}) missing visible row Item:\n{stdout}"
        );
        assert!(
            !stdout.contains("Approved"),
            "hidden-row checkbox ({fmt}) leaked Approved:\n{stdout}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-23` CLI regression: a synthetic XLS workbook with 7 leading rows containing
/// `FORMULA` + `BIFF_STRING(" ")` before row 8 numeric `123.5` exits `0` with `"123.5"` present.
///
/// Accepts no parameters. Panics if whitespace-only cached formula rows consume the 7-row quota.
#[test]
fn cli_regression_aoe23_xls_blank_cached_formula_rows_retain_numeric_row() {
    let dir = workdir("aoe23-xls-blank-formula");
    let mut recs = Vec::new();
    for r in 0..7u16 {
        recs.push(cli_biff_formula_cached_str(r, 0));
        recs.push(cli_biff_string_rec(" ", r % 2 == 1));
    }
    recs.push(cli_biff_number(7, 0, 123.5));
    let xls_bytes =
        build_cli_xls_from_raw_sheets(&[("Ledger", 0, cli_wrap_biff_worksheet(&recs))], &[]);
    let path = dir.join("blank_formulas.xls");
    std::fs::write(&path, xls_bytes).unwrap();
    let path_str = path.to_str().unwrap();

    let j_out = run_scrubbed(&["extract", path_str, "--format", "json"]);
    assert_eq!(
        j_out.status.code(),
        Some(0),
        "blank-formula XLS must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&j_out.stdout),
        String::from_utf8_lossy(&j_out.stderr)
    );
    let rep = json(&j_out);
    assert_eq!(rep["status"], "complete");
    assert_eq!(rep["completeness"], "exact");
    assert_eq!(
        rep["content"]["units"][0]["rows"][0]["values"],
        serde_json::json!(["123.5"])
    );

    let md_out = run_scrubbed(&["extract", path_str, "--format", "markdown"]);
    assert_eq!(md_out.status.code(), Some(0));
    let md = String::from_utf8(md_out.stdout).unwrap();
    assert!(md.contains("123.5"), "markdown missing 123.5:\n{md}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `AOE-20` CLI regression: a synthetic 2-sheet XLSB where Sheet 1 has 2 giant tokens
/// hitting `MAX_UNIT_CHARS` (65,536) and Sheet 2 (`Summary`) has `"Verified summary"`, extracted
/// with `--max-tokens 100 --format json`, retains BOTH Sheet 1 AND Sheet 2 (`"Verified summary"`)
/// and does NOT emit `sheet_budget_exhausted_omitted` in `diagnostics`.
///
/// Accepts no parameters. Panics if per-unit char truncation falsely exhausts the document budget.
#[test]
fn cli_regression_aoe20_xlsb_per_unit_char_cap_preserves_second_sheet_with_ample_tokens() {
    let dir = workdir("aoe20-xlsb-per-unit-cap");
    let tok_a = "A".repeat(32_768);
    let tok_b = "B".repeat(32_770);
    let mut sh1 = cli_xlsb_row_hdr(0, false);
    sh1.extend(cli_xlsb_cell_st(0, &tok_a));
    sh1.extend(cli_xlsb_cell_st(1, &tok_b));
    let mut sh2 = cli_xlsb_row_hdr(0, false);
    sh2.extend(cli_xlsb_cell_st(0, "Verified summary"));
    let xlsb_bytes = build_cli_xlsb_from_raw_sheets(&[("Giant", 0, sh1), ("Summary", 0, sh2)]);
    let path = dir.join("giant_and_summary.xlsb");
    std::fs::write(&path, xlsb_bytes).unwrap();
    let path_str = path.to_str().unwrap();

    let out = run_scrubbed(&[
        "extract",
        path_str,
        "--max-tokens",
        "100",
        "--format",
        "json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "Sheet 1 per-unit truncation must exit 2 (partial): stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let rep = json(&out);
    assert_eq!(rep["status"], "partial");
    let units = rep["content"]["units"].as_array().unwrap();
    assert_eq!(
        units.len(),
        2,
        "BOTH Sheet 1 and Sheet 2 must be retained under ample --max-tokens 100: {rep}"
    );
    assert_eq!(units[0]["unit_index"], 1);
    assert_eq!(units[0]["label"], "Giant");
    assert_eq!(units[1]["unit_index"], 2);
    assert_eq!(units[1]["label"], "Summary");
    assert_eq!(
        units[1]["rows"][0]["values"],
        serde_json::json!(["Verified summary"])
    );
    let diags = rep
        .get("diagnostics")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    assert!(
        !diags
            .iter()
            .any(|d| d["code"] == "sheet_budget_exhausted_omitted"),
        "must NOT emit sheet_budget_exhausted_omitted when remaining_tokens == 98: {diags:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies Audit-4 Findings 3 & 4 CLI regressions under scrubbed `PATH`:
/// 1. XLSB wide merge `A1:D1` (`"Quarterly total"`) + `B2 = 42` preserves 4 visible columns when
///    column A is visible and 3 visible columns when column A is hidden (exact `anydoc` parity).
/// 2. XLSB VML drawing quota succeeds completely at 16 parts (exit `0`, all 16 captions retained)
///    and reports typed `legacy_workbook_vml_cap` (`exit 2`, `status: "partial"`) at 17 parts
///    while preserving verified earlier sheets.
///
/// Accepts no parameters. Panics if merge column geometry clips to populated cells or if the
/// 17th VML part is silently dropped.
#[test]
fn cli_regression_audit4_xlsb_wide_merge_and_17_part_vml_cap() {
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const VML_REL: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing";

    let dir = workdir("audit4-xlsb-merge-and-vml-cap");

    // --- Part 1A: Wide merge visible origin (A1:D1 + B2=42 -> 4 columns) ---
    let mut vis_sheet = cli_xlsb_row_hdr(0, false);
    vis_sheet.extend(cli_xlsb_cell_st(0, "Quarterly total"));
    vis_sheet.extend(cli_xlsb_row_hdr(1, false));
    vis_sheet.extend(cli_xlsb_cell_rk(1, 42));
    vis_sheet.extend(cli_xlsb_merge_cell(0, 0, 0, 3));
    let vis_path = dir.join("wide_merge_visible.xlsb");
    std::fs::write(
        &vis_path,
        build_cli_xlsb_from_raw_sheets(&[("Totals", 0, vis_sheet)]),
    )
    .unwrap();
    let vis_out = run_scrubbed(&["extract", vis_path.to_str().unwrap(), "--format", "json"]);
    assert_eq!(
        vis_out.status.code(),
        Some(0),
        "visible wide merge must exit 0: stderr={}",
        String::from_utf8_lossy(&vis_out.stderr)
    );
    let vis_rep = json(&vis_out);
    assert_eq!(vis_rep["status"], "complete");
    assert_eq!(vis_rep["completeness"], "exact");
    let vis_rows = vis_rep["content"]["units"][0]["rows"].as_array().unwrap();
    assert_eq!(vis_rows.len(), 2);
    assert_eq!(
        vis_rows[0]["values"],
        serde_json::json!(["Quarterly total", "", "", ""])
    );
    assert_eq!(vis_rows[1]["values"], serde_json::json!(["", "42", "", ""]));

    // --- Part 1B: Wide merge hidden origin (col A hidden, A1:D1 + B2=42 -> 3 visible columns) ---
    let mut hid_sheet = cli_xlsb_col_info(0, 0, true);
    hid_sheet.extend(cli_xlsb_row_hdr(0, false));
    hid_sheet.extend(cli_xlsb_cell_st(0, "Quarterly total"));
    hid_sheet.extend(cli_xlsb_row_hdr(1, false));
    hid_sheet.extend(cli_xlsb_cell_rk(1, 42));
    hid_sheet.extend(cli_xlsb_merge_cell(0, 0, 0, 3));
    let hid_path = dir.join("wide_merge_hidden.xlsb");
    std::fs::write(
        &hid_path,
        build_cli_xlsb_from_raw_sheets(&[("Totals", 0, hid_sheet)]),
    )
    .unwrap();
    let hid_out = run_scrubbed(&["extract", hid_path.to_str().unwrap(), "--format", "json"]);
    assert_eq!(
        hid_out.status.code(),
        Some(0),
        "hidden-origin wide merge must exit 0: stderr={}",
        String::from_utf8_lossy(&hid_out.stderr)
    );
    let hid_rep = json(&hid_out);
    assert_eq!(hid_rep["status"], "complete");
    assert_eq!(hid_rep["completeness"], "exact");
    let hid_rows = hid_rep["content"]["units"][0]["rows"].as_array().unwrap();
    assert_eq!(hid_rows.len(), 2);
    assert_eq!(
        hid_rows[0]["values"],
        serde_json::json!(["Quarterly total", "", ""])
    );
    assert_eq!(hid_rows[1]["values"], serde_json::json!(["42", "", ""]));

    // --- Part 2: VML drawing part quota (16 parts -> exit 0; 17 parts -> exit 2 + legacy_workbook_vml_cap) ---
    let build_vml_extras = |sheet_num: usize, count: usize| -> Vec<(String, Vec<u8>)> {
        let mut rels = String::new();
        let mut extras: Vec<(String, Vec<u8>)> = Vec::with_capacity(count + 1);
        for idx in 0..count {
            let num = idx + 1;
            let row = idx / 4;
            let col = idx % 4;
            rels.push_str(&format!(
                r#"<Relationship Id="rId{num}" Type="{VML_REL}" Target="../drawings/vmlDrawing{sheet_num}_{num}.vml"/>"#
            ));
            let vml = format!(
                r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
                  <v:shape id="_x0000_s{num}" type="#_x0000_t201" style="position:absolute">
                    <v:textbox><div><font>Cap{num:02}</font></div></v:textbox>
                    <x:ClientData ObjectType="Checkbox"><x:Anchor>{col}, 0, {row}, 0, {col}, 0, {row}, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
                  </v:shape></xml>"##
            );
            extras.push((
                format!("xl/drawings/vmlDrawing{sheet_num}_{num}.vml"),
                vml.into_bytes(),
            ));
        }
        let sh_rels = format!(
            r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#
        );
        extras.push((
            format!("xl/worksheets/_rels/sheet{sheet_num}.bin.rels"),
            sh_rels.into_bytes(),
        ));
        extras
    };

    // 2A: 16 VML parts -> exit 0, complete, all 16 captions retained.
    let vml16 = build_vml_extras(1, 16);
    let vml16_refs: Vec<(&str, Vec<u8>)> =
        vml16.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let path16 = dir.join("vml_16_parts.xlsb");
    std::fs::write(
        &path16,
        build_cli_xlsb_with_extras(
            &[("Controls16", 0, cli_xlsb_row_hdr(0, false))],
            &vml16_refs,
        ),
    )
    .unwrap();
    let out16 = run_scrubbed(&["extract", path16.to_str().unwrap(), "--format", "json"]);
    assert_eq!(
        out16.status.code(),
        Some(0),
        "16-part VML workbook must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&out16.stdout),
        String::from_utf8_lossy(&out16.stderr)
    );
    let rep16 = json(&out16);
    assert_eq!(rep16["status"], "complete");
    let rep16_str = rep16.to_string();
    for num in 1..=16 {
        let cap = format!("Cap{num:02}");
        assert!(
            rep16_str.contains(&cap),
            "16-part VML JSON missing {cap}: {rep16_str}"
        );
    }

    // 2B: 17 VML parts on Sheet 2 after valid Sheet 1 ("Summary") -> exit 2, partial, preserves Sheet 1 + legacy_workbook_vml_cap.
    let mut sh1 = cli_xlsb_row_hdr(0, false);
    sh1.extend(cli_xlsb_cell_st(0, "Verified summary"));
    let vml17 = build_vml_extras(2, 17);
    let vml17_refs: Vec<(&str, Vec<u8>)> =
        vml17.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let path17 = dir.join("vml_17_parts.xlsb");
    std::fs::write(
        &path17,
        build_cli_xlsb_with_extras(
            &[
                ("Summary", 0, sh1),
                ("Controls17", 0, cli_xlsb_row_hdr(0, false)),
            ],
            &vml17_refs,
        ),
    )
    .unwrap();
    let out17 = run_scrubbed(&["extract", path17.to_str().unwrap(), "--format", "json"]);
    assert_eq!(
        out17.status.code(),
        Some(2),
        "17-part VML workbook must exit 2: stdout={} stderr={}",
        String::from_utf8_lossy(&out17.stdout),
        String::from_utf8_lossy(&out17.stderr)
    );
    let rep17 = json(&out17);
    assert_eq!(rep17["status"], "partial");
    let units17 = rep17["content"]["units"].as_array().unwrap();
    assert_eq!(units17.len(), 1);
    assert_eq!(units17[0]["label"], "Summary");
    assert_eq!(
        units17[0]["rows"][0]["values"],
        serde_json::json!(["Verified summary"])
    );
    let diags17 = rep17["diagnostics"].as_array().unwrap();
    assert!(
        diags17
            .iter()
            .any(|d| d["code"] == "legacy_workbook_vml_cap"),
        "expected legacy_workbook_vml_cap diagnostic in 17-part VML report: {diags17:?}"
    );

    // 2C: 17 VML parts on a single-sheet workbook -> exit 2, partial, legacy_workbook_vml_cap.
    let vml17_single = build_vml_extras(1, 17);
    let vml17_single_refs: Vec<(&str, Vec<u8>)> = vml17_single
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let path17_single = dir.join("vml_17_parts_single.xlsb");
    std::fs::write(
        &path17_single,
        build_cli_xlsb_with_extras(
            &[("Controls17", 0, cli_xlsb_row_hdr(0, false))],
            &vml17_single_refs,
        ),
    )
    .unwrap();
    let out17_single = run_scrubbed(&[
        "extract",
        path17_single.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert_eq!(
        out17_single.status.code(),
        Some(2),
        "single-sheet 17-part VML workbook must exit 2: stdout={} stderr={}",
        String::from_utf8_lossy(&out17_single.stdout),
        String::from_utf8_lossy(&out17_single.stderr)
    );
    let rep17_single = json(&out17_single);
    assert_eq!(rep17_single["status"], "partial");
    let diags17_single = rep17_single["diagnostics"].as_array().unwrap();
    assert!(
        diags17_single
            .iter()
            .any(|d| d["code"] == "legacy_workbook_vml_cap"),
        "expected legacy_workbook_vml_cap diagnostic in single-sheet 17-part VML report: {diags17_single:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies scrubbed-`PATH` CLI Markdown rendering for DOCX nested ordered lists
/// starting above `1` (`<w:start w:val="2"/>` and `<w:lvlOverride>` /
/// `<w:startOverride w:val="7"/>`, plus an in-list `<w:br w:type="page"/>`
/// continuation) across both default markers and `--no-markers`.
///
/// Accepts no parameters. Writes a minimal pure-Rust stored-ZIP DOCX fixture,
/// invokes `glassbox extract --format markdown` with and without `--no-markers`
/// under `PATH=""`, and asserts exact CommonMark §5.2 blank-line separation and
/// marker parity. Panics on exit-code, nesting, or marker drift.
#[test]
fn cli_docx_nested_ordered_lists_starting_above_one_preserve_commonmark_both_marker_modes() {
    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let dir = workdir("docx-nested-ordered-gt1");
    let ct_xml = format!(
        "<Types xmlns=\"{CT}\">\
         <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
         <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
         <Override PartName=\"/word/document.xml\" ContentType=\"{DOCX_CT}\"/>\
         </Types>"
    );
    let root_rels = format!(
        "<Relationships xmlns=\"{PKG}\">\
         <Relationship Id=\"rId1\" Type=\"{R}/officeDocument\" Target=\"word/document.xml\"/>\
         </Relationships>"
    );
    let doc_rels = format!(
        "<Relationships xmlns=\"{PKG}\">\
         <Relationship Id=\"rIdNum\" Type=\"{R}/numbering\" Target=\"numbering.xml\"/>\
         </Relationships>"
    );
    let numbering_xml = format!(
        "<w:numbering xmlns:w=\"{W}\">\
         <w:abstractNum w:abstractNumId=\"1\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"2\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
           <w:lvl w:ilvl=\"2\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
         </w:abstractNum>\
         <w:abstractNum w:abstractNumId=\"2\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%1.\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
         </w:abstractNum>\
         <w:num w:numId=\"1\"><w:abstractNumId w:val=\"1\"/></w:num>\
         <w:num w:numId=\"2\"><w:abstractNumId w:val=\"2\"/>\
           <w:lvlOverride w:ilvl=\"1\"><w:startOverride w:val=\"7\"/></w:lvlOverride>\
         </w:num>\
         </w:numbering>"
    );
    let doc_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Bullet parent</w:t><w:br w:type=\"page\"/><w:t>Bullet continuation</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child two</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child three</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"2\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Grandchild bullet</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child four</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Divider</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Ordered parent</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child seven</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child eight</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let docx_bytes = build_stored_zip(&[
        ("[Content_Types].xml", ct_xml.as_bytes()),
        ("_rels/.rels", root_rels.as_bytes()),
        ("word/_rels/document.xml.rels", doc_rels.as_bytes()),
        ("word/numbering.xml", numbering_xml.as_bytes()),
        ("word/document.xml", doc_xml.as_bytes()),
    ]);
    let docx_path = dir.join("nested_ordered_gt1.docx");
    std::fs::write(&docx_path, docx_bytes).unwrap();
    let path_str = docx_path.to_str().unwrap();

    let with_out = run_scrubbed(&["extract", path_str, "--format", "markdown"]);
    assert_eq!(
        with_out.status.code(),
        Some(0),
        "default markdown must exit 0: stderr={}",
        String::from_utf8_lossy(&with_out.stderr)
    );
    let with_md = String::from_utf8(with_out.stdout).unwrap();
    assert_eq!(
        with_md,
        concat!(
            "- [x] Bullet parent\n\n",
            "  <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "  Bullet continuation\n\n",
            "  2. Child two\n",
            "  3. Child three\n",
            "     - Grandchild bullet\n",
            "  4. Child four\n\n",
            "Divider\n\n",
            "1. Ordered parent\n\n",
            "   7. Child seven\n",
            "   8. Child eight\n",
        )
    );

    let without_out = run_scrubbed(&["extract", path_str, "--format", "markdown", "--no-markers"]);
    assert_eq!(
        without_out.status.code(),
        Some(0),
        "--no-markers markdown must exit 0: stderr={}",
        String::from_utf8_lossy(&without_out.stderr)
    );
    let without_md = String::from_utf8(without_out.stdout).unwrap();
    assert_eq!(
        without_md,
        concat!(
            "- [x] Bullet parent\n\n",
            "  Bullet continuation\n\n",
            "  2. Child two\n",
            "  3. Child three\n",
            "     - Grandchild bullet\n",
            "  4. Child four\n\n",
            "Divider\n\n",
            "1. Ordered parent\n\n",
            "   7. Child seven\n",
            "   8. Child eight\n",
        )
    );
    assert!(!without_md.contains("<!-- bodymatter:v1"));

    let _ = std::fs::remove_dir_all(&dir);
}

/// Builds a minimal 5-page synthetic PDF with lowercase Roman page labels (`i`..`v`),
/// verified blank page 2 (unless requested as OCR), suspect appearance-bearing annotations
/// on `ocr_pages`, and digital text on remaining pages.
fn build_synthetic_five_page_labeled_pdf(ocr_pages: &[usize]) -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");
    let mut offsets = Vec::new();
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [0 << /S /r >>] >> >>\nendobj\n",
    );
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"2 0 obj\n<< /Type /Pages /Kids [5 0 R 6 0 R 7 0 R 8 0 R 9 0 R] /Count 5 /MediaBox [0 0 612 792] >>\nendobj\n",
    );
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    );
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"4 0 obj\n<< /Title (Appendix Mixed PDF) >>\nendobj\n");

    let mut extras: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut next_extra = 10usize;
    for page in 1..=5usize {
        let obj_id = 4 + page;
        offsets.push(pdf.len());
        if ocr_pages.contains(&page) {
            let annot_id = next_extra;
            next_extra += 1;
            pdf.extend_from_slice(
                format!(
                    "{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Annots [{annot_id} 0 R] >>\nendobj\n"
                )
                .as_bytes(),
            );
            extras.push((
                annot_id,
                format!(
                    "{annot_id} 0 obj\n<< /Type /Annot /Subtype /Stamp /Rect [10 10 80 40] /AP << /N << >> >> >>\nendobj\n"
                )
                .into_bytes(),
            ));
        } else if page == 2 {
            // Verified blank page (no /Contents, no /Annots).
            pdf.extend_from_slice(
                format!("{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n").as_bytes(),
            );
        } else {
            let stream_id = next_extra;
            next_extra += 1;
            pdf.extend_from_slice(
                format!(
                    "{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents {stream_id} 0 R >>\nendobj\n"
                )
                .as_bytes(),
            );
            let body = format!("BT /F1 12 Tf 72 720 Td (Digital body for page {page}) Tj ET");
            extras.push((
                stream_id,
                format!(
                    "{stream_id} 0 obj\n<< /Length {} >>\nstream\n{body}\nendstream\nendobj\n",
                    body.len()
                )
                .into_bytes(),
            ));
        }
    }
    for (_, extra) in extras {
        offsets.push(pdf.len());
        pdf.extend_from_slice(&extra);
    }
    let xref = pdf.len();
    let total = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {total}\n0000000000 65535 f \n").as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {total} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

/// Verifies ADR-002 PDF CLI extraction end-to-end across single/saved Markdown,
/// `--no-markers`, `--format text`, JSON-only clean framing, multi-page OCR stderr summaries,
/// clean digital subset slicing, all-scanned selection, strict marker parsing, and `screenshot` routing.
#[test]
fn extract_pdf_ocr_slots_stderr_parity_text_no_markers_and_screenshot_route() {
    let dir = workdir("pdf-adr002-cli");
    let pdf_p4 = dir.join("appendix_p4.pdf");
    std::fs::write(&pdf_p4, build_synthetic_five_page_labeled_pdf(&[4])).unwrap();
    let pdf_p1_p4 = dir.join("appendix_p1_p4.pdf");
    std::fs::write(&pdf_p1_p4, build_synthetic_five_page_labeled_pdf(&[1, 4])).unwrap();
    let p4_str = pdf_p4.to_str().unwrap();
    let p14_str = pdf_p1_p4.to_str().unwrap();

    // 1. Markdown + --output-dir: byte-identical stdout and saved .md, strict markers, exact stderr.
    let save_markers = dir.join("save-markers");
    let md_out = run_scrubbed(&[
        "extract",
        p4_str,
        "--format",
        "markdown",
        "--output-dir",
        save_markers.to_str().unwrap(),
    ]);
    assert_eq!(md_out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(md_out.stderr).unwrap(),
        "OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.\n"
    );
    let md_stdout = String::from_utf8(md_out.stdout).unwrap();
    let expected_p4_marker = r#"<!-- bodymatter:v1 <page number="4" label="iv" origin="native" completeness="partial" status="ocr_needed" placeholder="OCR needed."/> -->"#;
    assert!(md_stdout.contains(expected_p4_marker), "{md_stdout}");
    for line in md_stdout
        .lines()
        .filter(|line| line.starts_with("<!-- bodymatter:v1"))
    {
        glassbox_inspect::bodymatter::parse_strict_marker_line(line)
            .unwrap_or_else(|err| panic!("strict marker rejected {line}: {err}"));
    }
    let saved_md_path = std::fs::read_dir(&save_markers)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().and_then(|e| e.to_str()) == Some("md"))
        .unwrap();
    assert_eq!(
        std::fs::read(&saved_md_path).unwrap(),
        md_stdout.as_bytes(),
        "stdout and saved Markdown must be byte-identical"
    );

    // 2. Markdown --no-markers + --output-dir: byte-identical, no markers/placeholder, exact stderr.
    let save_no_markers = dir.join("save-no-markers");
    let nm_out = run_scrubbed(&[
        "extract",
        p4_str,
        "--format",
        "markdown",
        "--no-markers",
        "--output-dir",
        save_no_markers.to_str().unwrap(),
    ]);
    assert_eq!(nm_out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(nm_out.stderr).unwrap(),
        "OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.\n"
    );
    let nm_stdout = String::from_utf8(nm_out.stdout).unwrap();
    assert!(!nm_stdout.contains("<!-- bodymatter:v1"), "{nm_stdout}");
    assert!(!nm_stdout.contains("OCR needed."), "{nm_stdout}");
    assert!(nm_stdout.contains("Digital body for page 1"), "{nm_stdout}");
    assert!(nm_stdout.contains("Digital body for page 5"), "{nm_stdout}");
    let saved_nm_path = std::fs::read_dir(&save_no_markers)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().and_then(|e| e.to_str()) == Some("md"))
        .unwrap();
    assert_eq!(std::fs::read(&saved_nm_path).unwrap(), nm_stdout.as_bytes());

    // 3. Text format: retains Selection coverage line and empty [unit 4 PhysicalPage] header, exact stderr.
    let text_out = run_scrubbed(&["extract", p4_str, "--format", "text"]);
    assert_eq!(text_out.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(text_out.stderr).unwrap(),
        "OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.\n"
    );
    let text_stdout = String::from_utf8(text_out.stdout).unwrap();
    assert!(text_stdout.contains("Selection:"), "{text_stdout}");
    assert!(
        text_stdout.contains("[unit 4 PhysicalPage]"),
        "{text_stdout}"
    );
    assert!(!text_stdout.contains("OCR needed."), "{text_stdout}");
    assert!(!text_stdout.contains("bodymatter:v1"), "{text_stdout}");

    // 4. JSON-only stdout (no --output-dir): clean JSON, completely empty stderr.
    let json_only = run_scrubbed(&["extract", p4_str, "--format", "json"]);
    assert_eq!(json_only.status.code(), Some(2));
    assert!(
        json_only.stderr.is_empty(),
        "JSON-only stdout must stay quiet: {}",
        String::from_utf8_lossy(&json_only.stderr)
    );
    let rep = json(&json_only);
    assert_eq!(rep["status"], "partial");
    assert_eq!(rep["completeness"], "partial");
    assert_eq!(rep["page_count"], 5);
    assert_eq!(rep["pages_needing_ocr"], serde_json::json!([4]));
    assert_eq!(rep["content"]["units"][1]["status"], "blank");
    assert_eq!(rep["content"]["units"][1]["text"], "");
    assert_eq!(rep["content"]["units"][3]["status"], "ocr_needed");
    assert!(rep["content"]["units"][3]["text"].is_null());

    // 5. JSON + --output-dir (saves Markdown): clean JSON stdout + exact stderr summary.
    let save_json_dir = dir.join("save-json");
    let json_saved = run_scrubbed(&[
        "extract",
        p4_str,
        "--format",
        "json",
        "--output-dir",
        save_json_dir.to_str().unwrap(),
    ]);
    assert_eq!(json_saved.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(json_saved.stderr.clone()).unwrap(),
        "OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.\n"
    );
    let saved_rep = json(&json_saved);
    let saved_md = saved_rep["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["kind"] == "markdown_content")
        .unwrap()["path"]
        .as_str()
        .unwrap();
    assert_eq!(std::fs::read_to_string(saved_md).unwrap(), md_stdout);

    // 6. Clean digital subset (--pages 1-3,5): exit 0, complete, pages_needing_ocr = [], empty stderr.
    for fmt in ["json", "text", "markdown"] {
        let slice = run_scrubbed(&["extract", p4_str, "--pages", "1-3,5", "--format", fmt]);
        assert_eq!(slice.status.code(), Some(0), "clean slice {fmt}");
        assert!(slice.stderr.is_empty(), "clean slice {fmt} must stay quiet");
        if fmt == "json" {
            let slice_rep = json(&slice);
            assert_eq!(slice_rep["status"], "complete");
            assert_eq!(slice_rep["completeness"], "partial");
            assert_eq!(slice_rep["page_count"], 5);
            assert_eq!(slice_rep["pages_needing_ocr"], serde_json::json!([]));
        }
    }

    // 7. All-scanned selection (--pages 4-4) with --no-markers + --output-dir: empty stdout & saved .md, exact stderr.
    let save_all_scan = dir.join("save-all-scan");
    let scan_only = run_scrubbed(&[
        "extract",
        p4_str,
        "--pages",
        "4-4",
        "--format",
        "markdown",
        "--no-markers",
        "--output-dir",
        save_all_scan.to_str().unwrap(),
    ]);
    assert_eq!(scan_only.status.code(), Some(2));
    assert!(scan_only.stdout.is_empty());
    assert_eq!(
        String::from_utf8(scan_only.stderr).unwrap(),
        "OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.\n"
    );
    let scan_md_path = std::fs::read_dir(&save_all_scan)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().and_then(|e| e.to_str()) == Some("md"))
        .unwrap();
    assert!(std::fs::read(&scan_md_path).unwrap().is_empty());

    // 8. Multi-scan PDF (pages 1 and 4 of 5): sorted comma-separated ordinals on stderr.
    let multi = run_scrubbed(&["extract", p14_str, "--format", "markdown"]);
    assert_eq!(multi.status.code(), Some(2));
    assert_eq!(
        String::from_utf8(multi.stderr).unwrap(),
        "OCR needed on PDF pages 1, 4 of 5. Use glassbox parse or external OCR.\n"
    );

    // 9. Upstream `screenshot` route works directly and via `parse screenshot` on both binaries.
    #[cfg(feature = "native-parse")]
    for binary in [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")] {
        for args in [
            &["screenshot", "--help"][..],
            &["parse", "screenshot", "--help"][..],
        ] {
            let help = Command::new(binary)
                .args(args)
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output()
                .unwrap();
            assert_eq!(help.status.code(), Some(0), "{binary} {args:?}");
            let stdout = String::from_utf8(help.stdout).unwrap();
            assert!(
                stdout.contains("Usage: glassbox screenshot"),
                "{binary} {args:?}: {stdout}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
