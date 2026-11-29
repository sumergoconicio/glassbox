// Module: glassbox-cli Quick Look Milestone 1 end-to-end CLI tests.
// File: quick_look_structured_cli.rs.
// Responsibility: Verify end-to-end `glassbox inspect` JSON, text, Markdown, --verbose, and --batch behavior across all 10 structured formats, ZIP, non-SQLite .db, read-only SQLite, and zero-content isolation.

use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Returns the checked-in fixture directory under `extensionalities/fixtures`.
///
/// Accepts no parameters. Returns the fixture directory path without I/O.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Creates a unique isolated test directory under `extensionalities/target/tests`.
///
/// Accepts a label. Returns the created directory path. Panics on I/O failure.
fn workdir(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "qls-cli-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes `bytes` into `dir/name` and returns the written path.
///
/// Accepts a directory, filename, and byte slice. Returns the full path.
fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Creates a `glassbox` CLI command rooted at `CARGO_MANIFEST_DIR`.
///
/// Accepts CLI argument strings. Returns an unlaunched [`Command`].
fn glassbox(args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_glassbox"));
    cmd.args(args).current_dir(env!("CARGO_MANIFEST_DIR"));
    cmd
}

/// Builds a valid minimal Compact-Thrift Parquet file with columns `id` and `name`.
///
/// Accepts no parameters. Returns deterministic Parquet bytes without row groups.
fn valid_parquet_bytes() -> Vec<u8> {
    let footer: &[u8] = b"\x15\x02\x19\x3c\x48\x06schema\x15\x04\x00\x15\x04\x25\x00\x18\x02id\x00\x15\x0c\x25\x02\x18\x04name\x00\x16\x00\x19\x0c\x00";
    let mut bytes = b"PAR1".to_vec();
    bytes.extend_from_slice(footer);
    bytes.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"PAR1");
    bytes
}

/// Encodes an unsigned integer into SQLite big-endian Huffman varint bytes.
///
/// Accepts a `u64`. Returns the encoded varint bytes. Cannot fail.
fn encode_sqlite_varint(value: u64) -> Vec<u8> {
    if value <= 0x7f {
        return vec![value as u8];
    }
    let mut chunks = Vec::new();
    let mut rem = value;
    chunks.push((rem & 0x7f) as u8);
    rem >>= 7;
    while rem > 0 {
        chunks.push(((rem & 0x7f) as u8) | 0x80);
        rem >>= 7;
    }
    chunks.reverse();
    chunks
}

/// Encodes one 5-column `sqlite_schema` record `(type, name, tbl_name, rootpage, sql)`.
///
/// Accepts the catalog tuple fields. Returns raw SQLite record bytes.
fn encode_sqlite_schema_record(
    obj_type: &str,
    name: &str,
    tbl_name: &str,
    rootpage: u8,
    sql: Option<&str>,
) -> Vec<u8> {
    let mut serials = Vec::new();
    serials.extend_from_slice(&encode_sqlite_varint((obj_type.len() as u64) * 2 + 13));
    serials.extend_from_slice(&encode_sqlite_varint((name.len() as u64) * 2 + 13));
    serials.extend_from_slice(&encode_sqlite_varint((tbl_name.len() as u64) * 2 + 13));
    serials.extend_from_slice(&encode_sqlite_varint(1));
    match sql {
        Some(stmt) => {
            serials.extend_from_slice(&encode_sqlite_varint((stmt.len() as u64) * 2 + 13))
        }
        None => serials.extend_from_slice(&encode_sqlite_varint(0)),
    }
    let mut hdr_len = serials.len() + 1;
    loop {
        let len_varint = encode_sqlite_varint(hdr_len as u64);
        let expected = serials.len() + len_varint.len();
        if expected == hdr_len {
            break;
        }
        hdr_len = expected;
    }
    let mut out = encode_sqlite_varint(hdr_len as u64);
    out.extend_from_slice(&serials);
    out.extend_from_slice(obj_type.as_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(tbl_name.as_bytes());
    out.push(rootpage);
    if let Some(stmt) = sql {
        out.extend_from_slice(stmt.as_bytes());
    }
    out
}

/// Builds a valid 2-page SQLite 3 database with a table and a sentinel payload on data page 2.
///
/// Accepts a sentinel string embedded in page 2 that must never appear in inspect output.
/// Returns a complete 8,192-byte SQLite 3 file image.
fn build_synthetic_sqlite_db(sentinel: &str) -> Vec<u8> {
    const PAGE_SIZE: usize = 4096;
    let mut db = vec![0u8; PAGE_SIZE * 2];
    db[..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&(PAGE_SIZE as u16).to_be_bytes());
    db[18] = 1;
    db[19] = 1;
    db[20] = 0;
    db[21] = 64;
    db[22] = 32;
    db[23] = 32;
    db[28..32].copy_from_slice(&2u32.to_be_bytes());
    db[56..60].copy_from_slice(&1u32.to_be_bytes());

    let rec = encode_sqlite_schema_record(
        "table",
        "orders",
        "orders",
        2,
        Some("CREATE TABLE orders (id INTEGER PRIMARY KEY NOT NULL, total REAL, note TEXT)"),
    );
    let header_offset = 100usize;
    db[header_offset] = 0x0d;
    db[header_offset + 3..header_offset + 5].copy_from_slice(&1u16.to_be_bytes());
    let mut cell = Vec::new();
    cell.extend_from_slice(&encode_sqlite_varint(rec.len() as u64));
    cell.extend_from_slice(&encode_sqlite_varint(1));
    cell.extend_from_slice(&rec);
    let cursor = PAGE_SIZE - cell.len();
    db[cursor..PAGE_SIZE].copy_from_slice(&cell);
    db[header_offset + 8..header_offset + 10].copy_from_slice(&(cursor as u16).to_be_bytes());
    db[header_offset + 5..header_offset + 7].copy_from_slice(&(cursor as u16).to_be_bytes());

    db[PAGE_SIZE..PAGE_SIZE + sentinel.len()].copy_from_slice(sentinel.as_bytes());
    db
}

/// Runs `glassbox inspect` in JSON (`--verbose`), text, and Markdown formats, asserting exit code, shape summary, and zero sentinel leakage.
///
/// Accepts the target path, expected exit code, expected `structure.shape.kind` (if any),
/// expected `readiness.extractable`, and sentinel string. Returns the parsed JSON report.
fn inspect_all_formats(
    path: &Path,
    expected_code: i32,
    expected_shape_kind: Option<&str>,
    expected_extractable: &str,
    sentinel: &str,
) -> Value {
    let p = path.to_str().unwrap();

    let json_out = glassbox(&["inspect", p, "--verbose"]).output().unwrap();
    assert_eq!(
        json_out.status.code(),
        Some(expected_code),
        "JSON inspect exit mismatch for {}: stderr={}",
        path.display(),
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_str = String::from_utf8(json_out.stdout).unwrap();
    assert!(
        !json_str.contains(sentinel),
        "sentinel leaked into JSON stdout for {}: {json_str}",
        path.display()
    );
    let report: Value = serde_json::from_str(&json_str).unwrap();
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["readiness"]["extractable"], expected_extractable);
    match expected_shape_kind {
        Some(kind) => assert_eq!(report["structure"]["shape"]["kind"], kind),
        None => assert!(report["structure"].get("shape").is_none()),
    }

    let text_out = glassbox(&["inspect", p, "--format", "text"])
        .output()
        .unwrap();
    assert_eq!(text_out.status.code(), Some(expected_code));
    let text_str = String::from_utf8(text_out.stdout).unwrap();
    assert!(
        !text_str.contains(sentinel),
        "sentinel leaked into text stdout for {}: {text_str}",
        path.display()
    );
    if let Some(kind) = expected_shape_kind {
        assert!(
            text_str.contains("\nShape:\n"),
            "missing text Shape section: {text_str}"
        );
        assert!(
            text_str.contains(&format!("  Kind: {kind}\n")),
            "{text_str}"
        );
    } else {
        assert!(
            !text_str.contains("\nShape:\n"),
            "unexpected text Shape section: {text_str}"
        );
    }

    let md_out = glassbox(&["inspect", p, "--format", "markdown"])
        .output()
        .unwrap();
    assert_eq!(md_out.status.code(), Some(expected_code));
    let md_str = String::from_utf8(md_out.stdout).unwrap();
    assert!(
        !md_str.contains(sentinel),
        "sentinel leaked into Markdown stdout for {}: {md_str}",
        path.display()
    );
    if let Some(kind) = expected_shape_kind {
        assert!(
            md_str.contains("\n## Shape\n\n"),
            "missing Markdown Shape section: {md_str}"
        );
        assert!(md_str.contains(&format!("- Kind: {kind}\n")), "{md_str}");
    } else {
        assert!(
            !md_str.contains("\n## Shape\n\n"),
            "unexpected Markdown Shape section: {md_str}"
        );
    }

    report
}

/// Verifies `glassbox inspect` end-to-end across all 10 structured formats, ZIP, non-SQLite `.db`, read-only SQLite, and non-structured formats.
#[test]
fn cli_inspect_covers_all_structured_formats_and_zero_content_boundaries() {
    let dir = workdir("all-formats");
    let sentinel = "CLI_SENTINEL_PAYLOAD_DO_NOT_EMIT_3091";

    let json_path = write_file(
        &dir,
        "sample.json",
        format!(r#"{{"secret":"{sentinel}","scores":[1,2.5]}}"#).as_bytes(),
    );
    let jsonl_path = write_file(
        &dir,
        "stream.jsonl",
        format!("{{\"msg\":\"{sentinel}\",\"n\":1}}\n{{\"msg\":\"{sentinel}\",\"n\":2}}\n")
            .as_bytes(),
    );
    let ndjson_path = write_file(
        &dir,
        "stream.ndjson",
        format!("{{\"msg\":\"{sentinel}\",\"n\":1}}\n{{\"extra\":true}}\n").as_bytes(),
    );
    let csv_path = write_file(
        &dir,
        "data.csv",
        format!("id,note\n1,{sentinel}\n2,ok\n").as_bytes(),
    );
    let tsv_path = write_file(
        &dir,
        "data.tsv",
        format!("id\tnote\n1\t{sentinel}\n").as_bytes(),
    );
    let parquet_path = write_file(&dir, "data.parquet", &valid_parquet_bytes());
    let xml_path = write_file(
        &dir,
        "doc.xml",
        format!(r#"<root k="{sentinel}"><item>{sentinel}</item></root>"#).as_bytes(),
    );
    let yaml_path = write_file(
        &dir,
        "multi.yaml",
        format!("---\na: {sentinel}\n---\nb: 2\n").as_bytes(),
    );
    let toml_path = write_file(
        &dir,
        "cfg.toml",
        format!("token = \"{sentinel}\"\n[net]\nport = 443\n").as_bytes(),
    );
    let fake_db_path = write_file(
        &dir,
        "plain.db",
        format!("not sqlite {sentinel}").as_bytes(),
    );

    // Place SQLite 3 DB inside a 0555 read-only directory to prove zero sidecar creation.
    let ro_dir = dir.join("ro_sqlite");
    std::fs::create_dir_all(&ro_dir).unwrap();
    let sqlite_path = write_file(
        &ro_dir,
        "store.sqlite",
        &build_synthetic_sqlite_db(sentinel),
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    }

    inspect_all_formats(&json_path, 0, Some("tree"), "supported", sentinel);
    inspect_all_formats(
        &jsonl_path,
        0,
        Some("record_stream"),
        "identification_only",
        sentinel,
    );
    inspect_all_formats(
        &ndjson_path,
        0,
        Some("record_stream"),
        "identification_only",
        sentinel,
    );
    inspect_all_formats(&csv_path, 0, Some("table"), "supported", sentinel);
    inspect_all_formats(&tsv_path, 0, Some("table"), "supported", sentinel);
    inspect_all_formats(
        &fixtures().join("grid.xlsx"),
        0,
        Some("multi_table"),
        "supported",
        sentinel,
    );
    inspect_all_formats(
        &fixtures().join("grid.ods"),
        0,
        Some("multi_table"),
        "supported",
        sentinel,
    );
    inspect_all_formats(
        &parquet_path,
        0,
        Some("table"),
        "identification_only",
        sentinel,
    );
    let sqlite_report = inspect_all_formats(
        &sqlite_path,
        0,
        Some("multi_table"),
        "identification_only",
        sentinel,
    );
    assert_eq!(sqlite_report["structure"]["counts"]["tables"], 1);
    assert_eq!(sqlite_report["readiness"]["text_layer"], "not_applicable");

    let ro_entries: Vec<String> = std::fs::read_dir(&ro_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    assert_eq!(
        ro_entries,
        vec!["store.sqlite".to_owned()],
        "CLI SQLite inspection must never create sidecars in read-only directory"
    );

    inspect_all_formats(&xml_path, 0, Some("tree"), "supported", sentinel);
    inspect_all_formats(
        &yaml_path,
        0,
        Some("multi_doc"),
        "identification_only",
        sentinel,
    );
    inspect_all_formats(&toml_path, 0, Some("tree"), "identification_only", sentinel);

    // Generic ZIP keeps central-directory-declared provenance and omits shape.
    let zip_report = inspect_all_formats(
        &fixtures().join("listing.zip"),
        0,
        None,
        "identification_only",
        sentinel,
    );
    assert!(
        zip_report["provenance"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["stage"] == "central-directory-declared"),
        "expected central-directory-declared provenance: {:?}",
        zip_report["provenance"]
    );

    // Non-SQLite `.db` exits 2 (unsupported) and omits shape.
    let fake_db_report = inspect_all_formats(&fake_db_path, 2, None, "unsupported", sentinel);
    assert_eq!(fake_db_report["status"], "unsupported");

    // Non-structured formats omit shape cleanly.
    inspect_all_formats(
        &fixtures().join("hello.txt"),
        0,
        None,
        "supported",
        sentinel,
    );
    inspect_all_formats(
        &fixtures().join("native.pdf"),
        0,
        None,
        "supported",
        sentinel,
    );
    inspect_all_formats(
        &fixtures().join("image.png"),
        0,
        None,
        "supported",
        sentinel,
    );

    // YAML anchor bomb exits 2 (partial) with metadata_cap_exceeded.
    let bomb = write_file(
        &dir,
        "bomb.yaml",
        b"a: &a [1,1,1,1,1,1,1,1]\nb: &b [*a,*a,*a,*a,*a,*a,*a,*a]\nc: &c [*b,*b,*b,*b,*b,*b,*b,*b]\nd: &d [*c,*c,*c,*c,*c,*c,*c,*c]\ne: &e [*d,*d,*d,*d,*d,*d,*d,*d]\n",
    );
    let bomb_report = inspect_all_formats(&bomb, 2, Some("tree"), "identification_only", sentinel);
    assert_eq!(bomb_report["status"], "partial");

    // Encrypted Parquet (`PARE`) exits 1 (failed).
    let mut pare = b"PARE".to_vec();
    pare.extend_from_slice(&[0u8; 24]);
    pare.extend_from_slice(&4u32.to_le_bytes());
    pare.extend_from_slice(b"PARE");
    let pare_path = write_file(&dir, "enc.parquet", &pare);
    let pare_out = glassbox(&["inspect", pare_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(pare_out.status.code(), Some(1));
    let pare_val: Value = serde_json::from_slice(&pare_out.stdout).unwrap();
    assert_eq!(pare_val["status"], "failed");
    assert_eq!(pare_val["readiness"]["encrypted"], "locked");
}

/// Verifies `glassbox inspect --batch --verbose` handles mixed structured, ZIP, and non-SQLite `.db` inputs cleanly.
#[test]
fn cli_inspect_batch_mixed_structured_formats() {
    let dir = workdir("batch-mixed");
    let sentinel = "CLI_BATCH_SENTINEL_8219";

    let ndjson = write_file(
        &dir,
        "a.ndjson",
        format!("{{\"s\":\"{sentinel}\"}}\n").as_bytes(),
    );
    let yaml = write_file(&dir, "b.yaml", format!("key: {sentinel}\n").as_bytes());
    let toml = write_file(&dir, "c.toml", format!("key = \"{sentinel}\"\n").as_bytes());
    let sqlite = write_file(&dir, "d.db", &build_synthetic_sqlite_db(sentinel));
    let non_sqlite_db = write_file(&dir, "e.db", b"not a sqlite database");
    let zip_fixture = fixtures().join("listing.zip");

    let mut child = glassbox(&["inspect", "--batch", "--verbose"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = child.stdin.take().unwrap();
        for (id, path) in [
            ("ndjson", ndjson.as_path()),
            ("yaml", yaml.as_path()),
            ("toml", toml.as_path()),
            ("sqlite", sqlite.as_path()),
            ("non_sqlite_db", non_sqlite_db.as_path()),
            ("zip", zip_fixture.as_path()),
        ] {
            writeln!(stdin, "{}", serde_json::json!({ "id": id, "path": path })).unwrap();
        }
    }
    let output = child.wait_with_output().unwrap();
    // Aggregate exit code is 2 because `non_sqlite_db` is unsupported (no operational failures).
    assert_eq!(
        output.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        !stdout.contains(sentinel),
        "sentinel leaked into batch stdout: {stdout}"
    );
    let records: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 6);
    assert_eq!(records[0]["report"]["status"], "complete");
    assert_eq!(
        records[0]["report"]["structure"]["shape"]["kind"],
        "record_stream"
    );
    assert_eq!(records[1]["report"]["status"], "complete");
    assert_eq!(records[1]["report"]["structure"]["shape"]["kind"], "tree");
    assert_eq!(records[2]["report"]["status"], "complete");
    assert_eq!(records[2]["report"]["structure"]["shape"]["kind"], "tree");
    assert_eq!(records[3]["report"]["status"], "complete");
    assert_eq!(
        records[3]["report"]["structure"]["shape"]["kind"],
        "multi_table"
    );
    assert_eq!(records[4]["report"]["status"], "unsupported");
    assert!(records[4]["report"]["structure"].get("shape").is_none());
    assert_eq!(records[5]["report"]["status"], "complete");
    assert!(
        records[5]["report"]["provenance"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["stage"] == "central-directory-declared")
    );
}
