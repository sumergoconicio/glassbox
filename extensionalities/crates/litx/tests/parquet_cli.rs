// Module: glassbox-cli Parquet boundary tests.
// File: parquet_cli.rs.
// Responsibility: Prove v3 Thrift-footer metadata inspection, malformed footer rejection, and deferred Parquet extraction boundaries (ADR-002 / ADR-004).
use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Builds a valid empty Parquet footer with two primitive schema leaves (`id`, `name`).
///
/// Accepts no parameters. Returns deterministic Compact-Thrift test bytes.
/// No row groups or data pages exist; v3 inspect decodes only the bounded footer.
fn valid_parquet_bytes() -> Vec<u8> {
    let footer: &[u8] = b"\x15\x02\x19\x3c\x48\x06schema\x15\x04\x00\x15\x04\x25\x00\x18\x02id\x00\x15\x0c\x25\x02\x18\x04name\x00\x16\x00\x19\x0c\x00";
    let mut bytes = b"PAR1".to_vec();
    bytes.extend_from_slice(footer);
    bytes.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"PAR1");
    bytes
}

/// Creates an isolated ignored Parquet test directory.
///
/// Accepts a label. Returns a unique target-directory path. Directory creation
/// failures panic; no source fixture or production data is modified.
fn workdir(tag: &str) -> PathBuf {
    let directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "parquet-cli-{tag}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

/// Writes one deterministic Parquet or plain-text fixture.
///
/// Accepts a test directory, file name, and bytes. Returns the written path.
/// Filesystem failures panic; writes remain under the test-owned target tree.
fn write(directory: &std::path::Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Creates a Glassbox command rooted at the CLI crate directory.
///
/// Accepts argument strings. Returns an unlaunched command. No process, file,
/// or environment mutation occurs until the caller launches it.
fn litx(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_glassbox"));
    command.args(args).current_dir(env!("CARGO_MANIFEST_DIR"));
    command
}

/// Asserts canonical extraction keeps its Parquet extraction deferral while retaining footer metadata.
///
/// Accepts a v3 extraction report. Returns unit after checking empty content,
/// `status: "unsupported"`, `selection.omitted: "unsupported"`, and populated
/// `metadata.structure.shape`. Any extracted row preview panics.
fn assert_extract_deferred(report: &Value) {
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["kind"], "extract");
    assert_eq!(report["status"], "unsupported");
    assert_eq!(report["metadata"]["status"], "complete");
    assert_eq!(
        report["metadata"]["readiness"]["extractable"],
        "identification_only"
    );
    assert_eq!(report["metadata"]["structure"]["shape"]["kind"], "table");
    assert!(report["metadata"].get("parquet").is_none());
    assert!(report["metadata"].get("dataset").is_none());
    assert_eq!(report["content"]["units"], serde_json::json!([]));
    assert_eq!(report["selection"]["omitted"], "unsupported");
    assert_eq!(report["metadata"]["format"]["type"], "tabular_data");
    assert_eq!(
        report["metadata"]["format"]["mime"],
        "application/vnd.apache.parquet"
    );
}

/// Asserts v3 Parquet inspection profiles the Thrift footer without reading data pages.
///
/// Accepts a metadata JSON report. Returns unit after checking schema, support,
/// complete status, `id`/`name` columns in `structure.shape`, digest, and absence
/// of legacy body keys.
fn assert_valid_parquet_metadata(report: &Value) {
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["kind"], "inspect");
    assert_eq!(report["status"], "complete");
    assert_eq!(report["format"]["type"], "tabular_data");
    assert_eq!(report["format"]["mime"], "application/vnd.apache.parquet");
    assert_eq!(report["readiness"]["extractable"], "identification_only");
    assert_eq!(report["structure"]["counts"]["rows"], 0);
    assert_eq!(report["structure"]["counts"]["columns"], 2);
    assert_eq!(
        report["structure"]["names"]["columns"],
        serde_json::json!(["id", "name"])
    );
    assert_eq!(report["structure"]["shape"]["kind"], "table");
    assert_eq!(report["structure"]["shape"]["table"]["column_count"], 2);
    let cols = report["structure"]["shape"]["table"]["columns"]
        .as_array()
        .unwrap();
    let names: Vec<&str> = cols
        .iter()
        .map(|col| col["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["id", "name"]);
    assert_eq!(report["file"]["sha256"].as_str().unwrap().len(), 64);
    assert!(report.get("parquet").is_none());
    assert!(report.get("dataset").is_none());
    assert!(report.get("text").is_none());
    assert!(report.get("markdown").is_none());
}

/// Asserts malformed Parquet inspection fails cleanly while retaining file identity and digest.
///
/// Accepts a metadata JSON report. Returns unit after checking failed status,
/// `metadata_reader_failed` diagnostic, trustworthy digest, and absent shape.
fn assert_malformed_parquet_metadata(report: &Value) {
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["kind"], "inspect");
    assert_eq!(report["status"], "failed");
    assert_eq!(report["format"]["type"], "tabular_data");
    assert_eq!(report["file"]["sha256"].as_str().unwrap().len(), 64);
    assert!(report["structure"].get("shape").is_none());
    let diagnostics = report["diagnostics"].as_array().unwrap();
    assert!(
        diagnostics
            .iter()
            .any(|diag| diag["code"] == "metadata_reader_failed"),
        "expected metadata_reader_failed diagnostic: {diagnostics:?}"
    );
}

/// Verifies inspect v3 profiles the Parquet footer while explicit extract stays deferred.
///
/// Accepts no parameters. Returns unit after one report from each operation.
/// Inspect exits 0 with populated `structure.shape`; extract exits 2 with empty units.
#[test]
fn parquet_inspect_and_extract_keep_separate_boundaries() {
    let directory = workdir("parity");
    let path = write(&directory, "empty.parquet", &valid_parquet_bytes());
    let path = path.to_str().unwrap();
    let inspected = litx(&["inspect", path]).output().unwrap();
    assert_eq!(
        inspected.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&inspected.stderr)
    );
    let extracted = litx(&["extract", path, "--no-ocr"]).output().unwrap();
    assert_eq!(
        extracted.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&extracted.stderr)
    );
    assert_valid_parquet_metadata(&serde_json::from_slice(&inspected.stdout).unwrap());
    assert_extract_deferred(&serde_json::from_slice(&extracted.stdout).unwrap());
}

/// Verifies malformed Parquet fails cleanly with exit 1 while retaining a trustworthy digest.
///
/// Accepts no parameters. Returns unit after inspecting hostile trailing bytes.
/// The process exits 1 with `status: "failed"` and `metadata_reader_failed`.
#[test]
fn malformed_parquet_fails_cleanly_on_invalid_footer() {
    let directory = workdir("malformed");
    let mut bytes = b"PAR1".to_vec();
    bytes.extend_from_slice(&[0xff; 200]);
    let path = write(&directory, "broken.parquet", &bytes);
    let output = litx(&["inspect", path.to_str().unwrap()]).output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_malformed_parquet_metadata(&serde_json::from_slice(&output.stdout).unwrap());
}

/// Verifies metadata batch recovers across valid Parquet, malformed Parquet, and text inputs.
///
/// Accepts no parameters. Returns unit after three ordered JSONL responses.
/// Aggregate status is 1 because the malformed Parquet item fails, while the valid
/// Parquet and plain-text reports complete cleanly without poisoning the session.
#[test]
fn parquet_batch_recovers_across_valid_malformed_and_text_inputs() {
    let directory = workdir("batch");
    let valid = write(&directory, "valid.parquet", &valid_parquet_bytes());
    let mut malformed = b"PAR1".to_vec();
    malformed.extend_from_slice(&[0xff; 200]);
    let broken = write(&directory, "broken.parquet", &malformed);
    let text = write(&directory, "notes.txt", b"ordinary text survives the batch");
    let mut child = litx(&["inspect", "--batch"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "{}", serde_json::json!({"id": "p1", "path": valid})).unwrap();
    writeln!(input, "{}", serde_json::json!({"id": 2, "path": broken})).unwrap();
    writeln!(input, "{}", serde_json::json!({"id": "t3", "path": text})).unwrap();
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let responses: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(responses.len(), 3);
    assert_valid_parquet_metadata(&responses[0]["report"]);
    assert_malformed_parquet_metadata(&responses[1]["report"]);
    assert_eq!(responses[2]["report"]["schema_version"], 3);
    assert_eq!(responses[2]["report"]["status"], "complete");
    assert_eq!(responses[2]["report"]["structure"]["counts"]["lines"], 1);
    assert!(responses[2]["report"]["structure"].get("shape").is_none());
    assert!(responses[2]["report"].get("text").is_none());
}
