// Module: glassbox-inspect Quick Look Milestone 1 structured shape integration tests.
// File: quick_look_structured.rs.
// Responsibility: Verify V-QLS-01 through V-QLS-07 across all 10 structured formats, ZIP central-directory listing, non-SQLite .db fallback, adversarial caps, determinism, and zero-content isolation.

use glassbox_inspect::detect::format_type_for_extension;
use glassbox_inspect::inspect;
use glassbox_inspect::metadata::{summary_markdown, summary_text};
use glassbox_inspect::reports::{InspectOptions, OperationStatus};
use glassbox_inspect::shape::{
    CanonicalType, MagnitudeBand, ShapeNode, ShapeProfile, SheetVisibility, TabObjectKind,
};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Returns the repository fixture directory containing checked-in PDF/PNG/TXT fixtures.
///
/// Accepts no parameters. Returns the checked-in fixture path without performing I/O.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Creates a unique isolated scratch directory under `extensionalities/target/tests`.
///
/// Accepts a test label. Returns the created directory path. Panics if creation fails.
fn scratch(label: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!("qls-{label}-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes bytes to a file inside `dir` and returns the written path.
///
/// Accepts a directory, filename, and byte slice. Returns the full path. Panics on I/O failure.
fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Writes a synthetic ZIP archive from `(entry_name, bytes)` pairs and returns its path.
///
/// Accepts a directory, archive filename, and entry slice. Returns the archive path.
fn write_zip(dir: &Path, name: &str, entries: &[(&str, &[u8])]) -> PathBuf {
    let path = dir.join(name);
    let file = std::fs::File::create(&path).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    for (entry_name, bytes) in entries {
        writer
            .start_file(*entry_name, zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// Asserts that `sentinel` does not appear anywhere in v3 JSON, Markdown, or text output.
///
/// Accepts an inspect report and a unique payload sentinel string. Panics on any leakage.
fn assert_zero_sentinel(report: &glassbox_inspect::reports::MetadataReport, sentinel: &str) {
    let v3 = report.to_v3(true);
    let json = serde_json::to_string(&v3).unwrap();
    let md = summary_markdown(report, true);
    let txt = summary_text(report, true);
    assert!(
        !json.contains(sentinel),
        "sentinel leaked into v3 JSON: {json}"
    );
    assert!(
        !md.contains(sentinel),
        "sentinel leaked into Markdown summary: {md}"
    );
    assert!(
        !txt.contains(sentinel),
        "sentinel leaked into text summary: {txt}"
    );
}

/// Encodes an unsigned integer into SQLite big-endian Huffman varint bytes.
///
/// Accepts a `u64`. Returns the encoded byte vector. Cannot fail.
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
/// Accepts the catalog tuple fields. Returns raw SQLite record payload bytes.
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

/// Builds a valid single-page SQLite 3 database with tables, a view, and an internal `sqlite_sequence` entry.
///
/// Accepts a sentinel string embedded in a separate dummy data page (page 2) that must never be read.
/// Returns a complete 2-page (8,192-byte) SQLite 3 file image.
fn build_synthetic_sqlite_db(sentinel: &str) -> Vec<u8> {
    const PAGE_SIZE: usize = 4096;
    let mut db = vec![0u8; PAGE_SIZE * 2];

    // 100-byte SQLite 3 file header on page 1.
    db[..16].copy_from_slice(b"SQLite format 3\0");
    db[16..18].copy_from_slice(&(PAGE_SIZE as u16).to_be_bytes());
    db[18] = 1;
    db[19] = 1;
    db[20] = 0;
    db[21] = 64;
    db[22] = 32;
    db[23] = 32;
    db[28..32].copy_from_slice(&2u32.to_be_bytes());
    db[56..60].copy_from_slice(&1u32.to_be_bytes()); // UTF-8

    let rec1 = encode_sqlite_schema_record(
        "table",
        "accounts",
        "accounts",
        2,
        Some(
            r#"CREATE TABLE "accounts" (id INTEGER PRIMARY KEY NOT NULL, "full name" TEXT NOT NULL, balance REAL, active BOOLEAN, raw_blob BLOB)"#,
        ),
    );
    let rec2 = encode_sqlite_schema_record(
        "view",
        "active_accounts",
        "active_accounts",
        0,
        Some("CREATE VIEW active_accounts AS SELECT id FROM accounts WHERE active = 1"),
    );
    let rec3 = encode_sqlite_schema_record(
        "table",
        "sqlite_sequence",
        "sqlite_sequence",
        2,
        Some("CREATE TABLE sqlite_sequence(name,seq)"),
    );

    let cells: [(u64, &[u8]); 3] = [(1, &rec1), (2, &rec2), (3, &rec3)];
    let header_offset = 100usize;
    db[header_offset] = 0x0d; // leaf table page
    db[header_offset + 3..header_offset + 5].copy_from_slice(&(cells.len() as u16).to_be_bytes());

    let ptr_start = header_offset + 8;
    let mut cursor = PAGE_SIZE;
    for (idx, (rowid, payload)) in cells.iter().enumerate() {
        let mut cell = Vec::new();
        cell.extend_from_slice(&encode_sqlite_varint(payload.len() as u64));
        cell.extend_from_slice(&encode_sqlite_varint(*rowid));
        cell.extend_from_slice(payload);
        cursor -= cell.len();
        db[cursor..cursor + cell.len()].copy_from_slice(&cell);
        let p = ptr_start + idx * 2;
        db[p..p + 2].copy_from_slice(&(cursor as u16).to_be_bytes());
    }
    db[header_offset + 5..header_offset + 7].copy_from_slice(&(cursor as u16).to_be_bytes());

    // Place sentinel payload in page 2 (table data page) which must never be scanned.
    let sentinel_bytes = sentinel.as_bytes();
    db[PAGE_SIZE..PAGE_SIZE + sentinel_bytes.len()].copy_from_slice(sentinel_bytes);
    db
}

/// Builds a synthetic multi-tab XLSX workbook with visible, hidden, and veryHidden sheets plus shared strings.
///
/// Accepts a sentinel cell value that must never leak into inspection output.
/// Returns a valid `.xlsx` archive byte buffer.
fn build_synthetic_xlsx(dir: &Path, name: &str, sentinel: &str) -> PathBuf {
    let content_types = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
</Types>"#;

    let workbook = r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Ledger" sheetId="1" r:id="rId1"/>
    <sheet name="AuditHidden" sheetId="2" state="hidden" r:id="rId2"/>
    <sheet name="InternalSecret" sheetId="3" state="veryHidden" r:id="rId3"/>
  </sheets>
</workbook>"#;

    let rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"#;

    let shared_strings = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="5" uniqueCount="5">
  <si><t>account</t></si>
  <si><t>amount</t></si>
  <si><t>flagged</t></si>
  <si><t>{sentinel}</t></si>
  <si><t>note</t></si>
</sst>"#
    );

    let sheet1 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
      <c r="C1" t="s"><v>2</v></c>
    </row>
    <row r="2">
      <c r="A2" t="s"><v>3</v></c>
      <c r="B2"><v>42</v></c>
      <c r="C2" t="b"><v>1</v></c>
    </row>
    <row r="3">
      <c r="A3" t="s"><v>3</v></c>
      <c r="B3"><v>19.5</v></c>
      <c r="C3" t="b"><v>0</v></c>
    </row>
  </sheetData>
</worksheet>"#;

    let sheet2 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>4</v></c></row>
    <row r="2"><c r="A2" t="s"><v>3</v></c></row>
  </sheetData>
</worksheet>"#;

    let sheet3 = r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData/>
</worksheet>"#;

    write_zip(
        dir,
        name,
        &[
            ("[Content_Types].xml", content_types.as_bytes()),
            ("xl/workbook.xml", workbook.as_bytes()),
            ("xl/_rels/workbook.xml.rels", rels.as_bytes()),
            ("xl/sharedStrings.xml", shared_strings.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet2.as_bytes()),
            ("xl/worksheets/sheet3.xml", sheet3.as_bytes()),
        ],
    )
}

/// Builds a synthetic ODS spreadsheet with visible + hidden sheets and repeated columns.
///
/// Accepts a directory, filename, and sentinel string. Returns the written `.ods` path.
fn build_synthetic_ods(dir: &Path, name: &str, sentinel: &str) -> PathBuf {
    let mimetype = b"application/vnd.oasis.opendocument.spreadsheet";
    let content = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content
    xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
    xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0">
  <office:automatic-styles>
    <style:style style:name="ta_hidden" style:family="table">
      <style:table-properties table:display="false"/>
    </style:style>
  </office:automatic-styles>
  <office:body>
    <office:spreadsheet>
      <table:table table:name="Summary">
        <table:table-row>
          <table:table-cell office:value-type="string"><text:p>metric</text:p></table:table-cell>
          <table:table-cell office:value-type="string"><text:p>score</text:p></table:table-cell>
        </table:table-row>
        <table:table-row>
          <table:table-cell office:value-type="string"><text:p>{sentinel}</text:p></table:table-cell>
          <table:table-cell office:value-type="float" office:value="12.5"><text:p>12.5</text:p></table:table-cell>
        </table:table-row>
      </table:table>
      <table:table table:name="HiddenCalc" table:style-name="ta_hidden">
        <table:table-row>
          <table:table-cell office:value-type="string"><text:p>flag</text:p></table:table-cell>
        </table:table-row>
        <table:table-row>
          <table:table-cell office:value-type="boolean" office:boolean-value="true"><text:p>TRUE</text:p></table:table-cell>
        </table:table-row>
      </table:table>
    </office:spreadsheet>
  </office:body>
</office:document-content>"#
    );
    write_zip(
        dir,
        name,
        &[("mimetype", mimetype), ("content.xml", content.as_bytes())],
    )
}

/// V-QLS-01: Verifies central-directory-only ZIP listing (2,050 entries + damaged local header) and `"central-directory-declared"` provenance.
#[test]
fn v_qls_01_zip_central_directory_listing_and_damaged_local_header() {
    let dir = scratch("v-qls-01");
    let entries_owned: Vec<(String, Vec<u8>)> = (0..2050)
        .map(|idx| (format!("dir/item_{idx:04}.txt"), b"x".to_vec()))
        .collect();
    let entry_refs: Vec<(&str, &[u8])> = entries_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    let big_zip = write_zip(&dir, "many.zip", &entry_refs);

    let report = inspect(&big_zip, &InspectOptions::default());
    let v3 = report.to_v3(true);
    assert_eq!(v3.status, OperationStatus::Complete);
    assert_eq!(v3.readiness.extractable, "identification_only");
    assert_eq!(v3.structure.counts.get("entries"), Some(&2050));
    assert!(v3.structure.shape.is_none());
    assert!(
        v3.provenance
            .as_ref()
            .unwrap()
            .iter()
            .any(|p| { p.reader == "zip-directory" && p.stage == "central-directory-declared" }),
        "missing central-directory-declared provenance: {:?}",
        v3.provenance
    );

    // Damage the first local file header signature (`PK\x03\x04` -> `XXXX`); central directory listing must still succeed.
    let small_zip = write_zip(&dir, "damaged.zip", &[("alpha.txt", b"hello")]);
    let mut raw = std::fs::read(&small_zip).unwrap();
    assert_eq!(&raw[0..4], b"PK\x03\x04");
    raw[0..4].copy_from_slice(b"XXXX");
    std::fs::write(&small_zip, &raw).unwrap();

    let damaged_report = inspect(&small_zip, &InspectOptions::default());
    let damaged_v3 = damaged_report.to_v3(true);
    assert_eq!(damaged_v3.status, OperationStatus::Complete);
    assert_eq!(damaged_v3.structure.counts.get("entries"), Some(&1));
    assert_eq!(
        damaged_v3.structure.names.as_ref().unwrap().entries,
        vec!["alpha.txt".to_owned()]
    );
    assert!(
        damaged_v3
            .provenance
            .as_ref()
            .unwrap()
            .iter()
            .any(|p| p.stage == "central-directory-declared")
    );
}

/// V-QLS-02: Verifies JSON determinism, contiguous bands, int+float widening, 50k-key map collapse, 2k heterogeneous cap, and polymorphic JSONL/NDJSON.
#[test]
fn v_qls_02_json_and_jsonl_ndjson_shape_determinism_caps_and_isolation() {
    let dir = scratch("v-qls-02");
    assert_eq!(format_type_for_extension("ndjson"), "structured_data");
    assert_eq!(format_type_for_extension("jsonl"), "structured_data");

    let sentinel = "QLS_JSON_SECRET_SENTINEL_8842";
    let medium_str = format!("{sentinel}_{}", "m".repeat(40));
    let dump_str = format!("{sentinel}_{}", "d".repeat(600));
    let nested_json = format!(
        r#"{{"short":"{sentinel}","medium":"{medium_str}","dump":"{dump_str}","nums":[1,2.5,3],"nested":{{"flag":true}}}}"#
    );
    let json_path = write_file(&dir, "nested.json", nested_json.as_bytes());

    let report_a = inspect(&json_path, &InspectOptions::default());
    let report_b = inspect(&json_path, &InspectOptions::default());
    let json_a = serde_json::to_string(&report_a.to_v3(true)).unwrap();
    let json_b = serde_json::to_string(&report_b.to_v3(true)).unwrap();
    assert_eq!(
        json_a, json_b,
        "v3 JSON output must be byte-identical across runs"
    );
    assert_zero_sentinel(&report_a, sentinel);

    let v3 = report_a.to_v3(true);
    assert_eq!(v3.status, OperationStatus::Complete);
    assert_eq!(v3.readiness.extractable, "supported");
    let pointers = &v3.structure.names.as_ref().unwrap().json_pointers;
    assert!(pointers.contains(&"/nums/*".to_owned()), "{pointers:?}");
    assert!(
        pointers.contains(&"/nested/flag".to_owned()),
        "{pointers:?}"
    );

    match v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::Tree { root, truncated } => {
            assert!(!truncated);
            let ShapeNode::Object { fields, .. } = root else {
                panic!("expected object root: {root:?}");
            };
            match &fields["short"].shape {
                ShapeNode::Scalar {
                    value_type,
                    telemetry,
                } => {
                    assert_eq!(*value_type, CanonicalType::String);
                    assert_eq!(telemetry.magnitude, MagnitudeBand::Short);
                }
                other => panic!("unexpected short shape: {other:?}"),
            }
            match &fields["medium"].shape {
                ShapeNode::Scalar { telemetry, .. } => {
                    assert_eq!(telemetry.magnitude, MagnitudeBand::Medium);
                }
                other => panic!("unexpected medium shape: {other:?}"),
            }
            match &fields["dump"].shape {
                ShapeNode::Scalar { telemetry, .. } => {
                    assert_eq!(telemetry.magnitude, MagnitudeBand::TextDump);
                }
                other => panic!("unexpected dump shape: {other:?}"),
            }
            match &fields["nums"].shape {
                ShapeNode::Array {
                    element_count,
                    element_shape: Some(inner),
                    ..
                } => {
                    assert_eq!(*element_count, 3);
                    match inner.as_ref() {
                        ShapeNode::Scalar { value_type, .. } => {
                            assert_eq!(*value_type, CanonicalType::Float);
                        }
                        other => panic!("expected widened float array element: {other:?}"),
                    }
                }
                other => panic!("unexpected nums shape: {other:?}"),
            }
        }
        other => panic!("expected Tree shape: {other:?}"),
    }

    // 50,000-key homogeneous map collapses into ShapeNode::Map with `*` wildcard pointer.
    let mut map_buf = String::with_capacity(50_000 * 24);
    map_buf.push('{');
    for idx in 0..50_000 {
        if idx > 0 {
            map_buf.push(',');
        }
        map_buf.push_str(&format!(r#""k{idx:05}":{{"v":{idx}}}"#));
    }
    map_buf.push('}');
    let map_path = write_file(&dir, "map50k.json", map_buf.as_bytes());
    let map_report = inspect(&map_path, &InspectOptions::default());
    let map_v3 = map_report.to_v3(false);
    assert_eq!(map_v3.status, OperationStatus::Complete);
    match map_v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::Tree {
            root: ShapeNode::Map { key_count, .. },
            truncated,
        } => {
            assert_eq!(*key_count, 50_000);
            assert!(!truncated);
        }
        other => panic!("expected collapsed 50k Map: {other:?}"),
    }
    let map_pointers = &map_v3.structure.names.as_ref().unwrap().json_pointers;
    assert!(
        map_pointers.contains(&"/*/v".to_owned()),
        "expected wildcarded map pointer: {map_pointers:?}"
    );
    assert!(summary_text(&map_report, false).contains("Map collapse:"));

    // 2,000-key heterogeneous object stops at MAX_OBJECT_KEYS = 1024 -> partial + truncated.
    let mut hetero_buf = String::with_capacity(2_000 * 32);
    hetero_buf.push('{');
    for idx in 0..2_000 {
        if idx > 0 {
            hetero_buf.push(',');
        }
        // Alternate distinct nested schemas so homogeneity never reaches 90%.
        match idx % 4 {
            0 => hetero_buf.push_str(&format!(r#""h{idx:04}":"s""#)),
            1 => hetero_buf.push_str(&format!(r#""h{idx:04}":{idx}"#)),
            2 => hetero_buf.push_str(&format!(r#""h{idx:04}":[true]"#)),
            _ => hetero_buf.push_str(&format!(r#""h{idx:04}":{{"u{idx}":1}}"#)),
        }
    }
    hetero_buf.push('}');
    let hetero_path = write_file(&dir, "hetero2k.json", hetero_buf.as_bytes());
    let hetero_report = inspect(&hetero_path, &InspectOptions::default());
    let hetero_v3 = hetero_report.to_v3(false);
    assert_eq!(hetero_v3.status, OperationStatus::Partial);
    assert!(
        hetero_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded")
    );
    match hetero_v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::Tree {
            root: ShapeNode::Object {
                fields, truncated, ..
            },
            truncated: profile_truncated,
        } => {
            assert_eq!(fields.len(), 1024);
            assert!(*truncated);
            assert!(*profile_truncated);
        }
        other => panic!("expected truncated heterogeneous Object: {other:?}"),
    }
    assert!(summary_markdown(&hetero_report, false).contains("Truncated: yes"));

    // Polymorphic JSONL and NDJSON streams.
    let ndjson_body =
        format!("{{\"id\":1,\"tag\":\"{sentinel}\"}}\n{{\"id\":2.5,\"extra\":true}}\n\n");
    for filename in ["events.jsonl", "events.ndjson"] {
        let p = write_file(&dir, filename, ndjson_body.as_bytes());
        let rep = inspect(&p, &InspectOptions::default());
        assert_zero_sentinel(&rep, sentinel);
        let rep_v3 = rep.to_v3(true);
        assert_eq!(rep_v3.status, OperationStatus::Complete);
        assert_eq!(rep_v3.format.format_type, "structured_data");
        assert_eq!(rep_v3.readiness.extractable, "identification_only");
        assert_eq!(rep_v3.structure.counts.get("records"), Some(&2));
        match rep_v3.structure.shape.as_ref().unwrap() {
            ShapeProfile::RecordStream {
                record_count,
                uniform,
                ..
            } => {
                assert_eq!(*record_count, 2);
                assert!(!uniform);
            }
            other => panic!("expected RecordStream for {filename}: {other:?}"),
        }
    }
}

/// V-QLS-03: Verifies CSV, TSV, multi-tab XLSX, and ODS shape profiling and zero-content isolation.
#[test]
fn v_qls_03_csv_tsv_xlsx_and_ods_shape_profiles() {
    let dir = scratch("v-qls-03");
    let sentinel = "QLS_TABULAR_SECRET_7731";

    let csv_path = write_file(
        &dir,
        "metrics.csv",
        format!("id,score,active,note\n1,10,true,{sentinel}\n2,12.5,false,\n").as_bytes(),
    );
    let csv_rep = inspect(&csv_path, &InspectOptions::default());
    assert_zero_sentinel(&csv_rep, sentinel);
    let csv_v3 = csv_rep.to_v3(true);
    assert_eq!(csv_v3.status, OperationStatus::Complete);
    assert_eq!(csv_v3.readiness.extractable, "supported");
    assert_eq!(csv_v3.structure.counts.get("rows"), Some(&2));
    assert_eq!(csv_v3.structure.counts.get("columns"), Some(&4));
    match csv_v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::Table { table, truncated } => {
            assert!(!truncated);
            assert_eq!(table.object_kind, Some(TabObjectKind::File));
            assert_eq!(table.rows, Some(2));
            assert_eq!(table.column_count, 4);
            assert_eq!(table.columns[0].canonical_type, CanonicalType::Integer);
            assert_eq!(table.columns[1].canonical_type, CanonicalType::Float);
            assert_eq!(table.columns[2].canonical_type, CanonicalType::Boolean);
            assert_eq!(table.columns[3].canonical_type, CanonicalType::String);
            assert_eq!(table.columns[3].nullable, Some(true));
        }
        other => panic!("expected Table shape for CSV: {other:?}"),
    }

    let tsv_path = write_file(
        &dir,
        "metrics.tsv",
        format!("k\tv\nalpha\t{sentinel}\n").as_bytes(),
    );
    let tsv_rep = inspect(&tsv_path, &InspectOptions::default());
    assert_zero_sentinel(&tsv_rep, sentinel);
    assert_eq!(tsv_rep.to_v3(false).structure.counts.get("rows"), Some(&1));

    let xlsx_path = build_synthetic_xlsx(&dir, "book.xlsx", sentinel);
    let xlsx_rep = inspect(&xlsx_path, &InspectOptions::default());
    assert_zero_sentinel(&xlsx_rep, sentinel);
    let xlsx_v3 = xlsx_rep.to_v3(true);
    assert_eq!(xlsx_v3.status, OperationStatus::Complete);
    assert_eq!(xlsx_v3.readiness.extractable, "supported");
    assert_eq!(xlsx_v3.structure.counts.get("sheets"), Some(&3));
    match xlsx_v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::MultiTable { tables, truncated } => {
            assert!(!truncated);
            assert_eq!(tables.len(), 3);
            assert_eq!(tables[0].name.as_deref(), Some("Ledger"));
            assert_eq!(tables[0].visibility, Some(SheetVisibility::Visible));
            assert_eq!(tables[0].rows, Some(2));
            assert_eq!(tables[0].columns[0].name, "account");
            assert_eq!(tables[0].columns[0].canonical_type, CanonicalType::String);
            assert_eq!(tables[0].columns[1].name, "amount");
            assert_eq!(tables[0].columns[1].canonical_type, CanonicalType::Float);
            assert_eq!(tables[0].columns[2].name, "flagged");
            assert_eq!(tables[0].columns[2].canonical_type, CanonicalType::Boolean);
            assert_eq!(tables[1].name.as_deref(), Some("AuditHidden"));
            assert_eq!(tables[1].visibility, Some(SheetVisibility::Hidden));
            assert_eq!(tables[2].name.as_deref(), Some("InternalSecret"));
            assert_eq!(tables[2].visibility, Some(SheetVisibility::VeryHidden));
        }
        other => panic!("expected MultiTable shape for XLSX: {other:?}"),
    }

    let ods_path = build_synthetic_ods(&dir, "book.ods", sentinel);
    let ods_rep = inspect(&ods_path, &InspectOptions::default());
    assert_zero_sentinel(&ods_rep, sentinel);
    let ods_v3 = ods_rep.to_v3(true);
    assert_eq!(ods_v3.status, OperationStatus::Complete);
    assert_eq!(ods_v3.readiness.extractable, "supported");
    assert_eq!(ods_v3.structure.counts.get("sheets"), Some(&2));
    match ods_v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::MultiTable { tables, truncated } => {
            assert!(!truncated);
            assert_eq!(tables.len(), 2);
            assert_eq!(tables[0].name.as_deref(), Some("Summary"));
            assert_eq!(tables[0].visibility, Some(SheetVisibility::Visible));
            assert_eq!(tables[0].columns[0].name, "metric");
            assert_eq!(tables[0].columns[1].name, "score");
            assert_eq!(tables[0].columns[1].canonical_type, CanonicalType::Float);
            assert_eq!(tables[1].name.as_deref(), Some("HiddenCalc"));
            assert_eq!(tables[1].visibility, Some(SheetVisibility::Hidden));
        }
        other => panic!("expected MultiTable shape for ODS: {other:?}"),
    }
}

/// V-QLS-04: Verifies Parquet multi-row-group nested footer profiling and `PARE` encrypted footer rejection.
#[test]
fn v_qls_04_parquet_nested_footer_and_pare_encryption_rejection() {
    use parquet_reader::data_type::{ByteArray, ByteArrayType, Int64Type};
    use parquet_reader::file::properties::WriterProperties;
    use parquet_reader::file::writer::SerializedFileWriter;
    use parquet_reader::schema::parser::parse_message_type;
    use std::sync::Arc;

    let dir = scratch("v-qls-04");
    let sentinel = "QLS_PARQUET_SECRET_5501";
    let parquet_path = dir.join("nested.parquet");

    let schema = Arc::new(
        parse_message_type(
            "message event {
                REQUIRED INT64 id;
                REQUIRED GROUP payload {
                    OPTIONAL BINARY label (UTF8);
                }
            }",
        )
        .unwrap(),
    );
    let mut writer = SerializedFileWriter::new(
        std::fs::File::create(&parquet_path).unwrap(),
        schema,
        Arc::new(WriterProperties::default()),
    )
    .unwrap();

    for batch_id in 0..2i64 {
        let mut rg = writer.next_row_group().unwrap();
        let mut c0 = rg.next_column().unwrap().unwrap();
        c0.typed::<Int64Type>()
            .write_batch(&[batch_id * 10 + 1, batch_id * 10 + 2], None, None)
            .unwrap();
        c0.close().unwrap();

        let mut c1 = rg.next_column().unwrap().unwrap();
        let vals = [ByteArray::from(sentinel), ByteArray::from(sentinel)];
        c1.typed::<ByteArrayType>()
            .write_batch(&vals, Some(&[1, 1]), None)
            .unwrap();
        c1.close().unwrap();
        rg.close().unwrap();
    }
    writer.close().unwrap();

    let report = inspect(&parquet_path, &InspectOptions::default());
    assert_zero_sentinel(&report, sentinel);
    let v3 = report.to_v3(true);
    assert_eq!(v3.status, OperationStatus::Complete);
    assert_eq!(v3.readiness.extractable, "identification_only");
    assert_eq!(v3.readiness.encrypted, "none");
    assert_eq!(v3.structure.counts.get("rows"), Some(&4));
    assert_eq!(v3.structure.counts.get("columns"), Some(&2));
    match v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::Table { table, truncated } => {
            assert!(!truncated);
            assert_eq!(table.rows, Some(4));
            assert_eq!(table.row_groups, Some(2));
            assert_eq!(table.column_count, 2);
            assert_eq!(table.columns[0].name, "id");
            assert_eq!(table.columns[0].canonical_type, CanonicalType::Integer);
            assert_eq!(table.columns[1].name, "payload.label");
            assert_eq!(table.columns[1].canonical_type, CanonicalType::String);
            assert!(table.root.is_some(), "expected nested root AST");
        }
        other => panic!("expected Table shape for Parquet: {other:?}"),
    }

    // Encrypted Parquet (`PARE`) must fail cleanly with encrypted diagnostic.
    let mut pare = b"PARE".to_vec();
    pare.extend_from_slice(&[0u8; 32]);
    pare.extend_from_slice(&4u32.to_le_bytes());
    pare.extend_from_slice(b"PARE");
    let pare_path = write_file(&dir, "encrypted.parquet", &pare);
    let pare_report = inspect(&pare_path, &InspectOptions::default());
    let pare_v3 = pare_report.to_v3(true);
    assert_eq!(pare_v3.status, OperationStatus::Failed);
    assert_eq!(pare_v3.readiness.encrypted, "locked");
    assert!(pare_v3.structure.shape.is_none());
    assert!(
        pare_v3
            .diagnostics
            .iter()
            .any(|d| d.message.contains("encrypted Parquet footer")),
        "{:?}",
        pare_v3.diagnostics
    );
}

/// V-QLS-05: Verifies read-only SQLite 3 catalog profiling in a `0555` dir (zero sidecars) and non-SQLite `.db` fallback.
#[test]
fn v_qls_05_sqlite_readonly_dir_and_non_sqlite_db_fallback() {
    let dir = scratch("v-qls-05");
    let sentinel = "QLS_SQLITE_DATA_PAGE_SECRET_9914";

    let ro_dir = dir.join("readonly_db");
    std::fs::create_dir_all(&ro_dir).unwrap();
    let db_path = write_file(&ro_dir, "catalog.db", &build_synthetic_sqlite_db(sentinel));

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    }

    let report = inspect(&db_path, &InspectOptions::default());

    let entries: Vec<String> = std::fs::read_dir(&ro_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    assert_eq!(
        entries,
        vec!["catalog.db".to_owned()],
        "read-only SQLite inspection must never create -wal/-shm/-journal sidecars"
    );
    assert_zero_sentinel(&report, sentinel);
    let v3 = report.to_v3(true);
    assert_eq!(v3.status, OperationStatus::Complete);
    assert_eq!(v3.format.format_type, "databases");
    assert_eq!(v3.format.mime.as_deref(), Some("application/vnd.sqlite3"));
    assert_eq!(v3.readiness.extractable, "identification_only");
    assert_eq!(v3.readiness.text_layer, "not_applicable");
    assert_eq!(v3.readiness.ocr, "not_needed");
    assert_eq!(v3.structure.counts.get("tables"), Some(&2));
    match v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::MultiTable { tables, truncated } => {
            assert!(!truncated);
            assert_eq!(tables.len(), 2);
            assert_eq!(tables[0].name.as_deref(), Some("accounts"));
            assert_eq!(tables[0].object_kind, Some(TabObjectKind::Table));
            assert_eq!(tables[0].rows, None);
            assert_eq!(tables[0].columns[0].name, "id");
            assert_eq!(tables[0].columns[0].canonical_type, CanonicalType::Integer);
            assert_eq!(tables[0].columns[0].nullable, Some(false));
            assert_eq!(tables[0].columns[1].name, "full name");
            assert_eq!(tables[0].columns[1].canonical_type, CanonicalType::String);
            assert_eq!(tables[0].columns[1].nullable, Some(false));
            assert_eq!(tables[0].columns[2].canonical_type, CanonicalType::Float);
            assert_eq!(tables[0].columns[3].canonical_type, CanonicalType::Boolean);
            assert_eq!(tables[0].columns[4].physical_type.as_deref(), Some("BLOB"));
            assert_eq!(tables[1].name.as_deref(), Some("active_accounts"));
            assert_eq!(tables[1].object_kind, Some(TabObjectKind::View));
        }
        other => panic!("expected MultiTable shape for SQLite: {other:?}"),
    }

    // Non-SQLite `.db` must fall through to unsupported cleanly without entering SQLite reader.
    let fake_db = write_file(&dir, "not_sqlite.db", b"Berkeley DB or custom binary blob");
    let fake_report = inspect(&fake_db, &InspectOptions::default());
    let fake_v3 = fake_report.to_v3(true);
    assert_eq!(fake_v3.status, OperationStatus::Unsupported);
    assert!(fake_v3.structure.shape.is_none());
    assert!(
        fake_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "unsupported_format"),
        "{:?}",
        fake_v3.diagnostics
    );
}

/// V-QLS-06: Verifies XML AST + namespaces, single/multi-doc YAML + anchor bomb cap, and TOML.
#[test]
fn v_qls_06_xml_yaml_anchor_bomb_and_toml() {
    let dir = scratch("v-qls-06");
    let sentinel = "QLS_MARKUP_SECRET_4419";

    // Namespaced XML with attributes.
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<ns:catalog xmlns:ns="https://example.test/catalog">
  <ns:book isbn="{sentinel}"><ns:title>{sentinel}</ns:title></ns:book>
  <ns:book isbn="978-0"><ns:title>Other</ns:title></ns:book>
</ns:catalog>"#
    );
    let xml_path = write_file(&dir, "catalog.xml", xml.as_bytes());
    let xml_rep = inspect(&xml_path, &InspectOptions::default());
    assert_zero_sentinel(&xml_rep, sentinel);
    let xml_v3 = xml_rep.to_v3(true);
    assert_eq!(xml_v3.status, OperationStatus::Complete);
    assert_eq!(xml_v3.readiness.extractable, "supported");
    let names = xml_v3.structure.names.as_ref().unwrap();
    assert!(!names.xml_paths.is_empty());
    assert_eq!(
        names.xml_namespaces.get("ns0").map(String::as_str),
        Some("https://example.test/catalog")
    );
    assert!(matches!(
        xml_v3.structure.shape.as_ref().unwrap(),
        ShapeProfile::Tree {
            truncated: false,
            ..
        }
    ));

    // Single-doc YAML -> Tree.
    let yaml_single = format!("service:\n  name: {sentinel}\n  replicas: 3\n  tls: true\n");
    let yaml_single_path = write_file(&dir, "config.yaml", yaml_single.as_bytes());
    let ys_rep = inspect(&yaml_single_path, &InspectOptions::default());
    assert_zero_sentinel(&ys_rep, sentinel);
    let ys_v3 = ys_rep.to_v3(true);
    assert_eq!(ys_v3.status, OperationStatus::Complete);
    assert_eq!(ys_v3.readiness.extractable, "identification_only");
    assert_eq!(ys_v3.structure.counts.get("documents"), Some(&1));
    assert!(matches!(
        ys_v3.structure.shape.as_ref().unwrap(),
        ShapeProfile::Tree {
            truncated: false,
            ..
        }
    ));

    // Multi-doc YAML -> MultiDoc.
    let yaml_multi = format!(
        "---\nkind: Service\nname: {sentinel}\n---\nkind: ConfigMap\ndata:\n  k: {sentinel}\n"
    );
    let yaml_multi_path = write_file(&dir, "manifests.yml", yaml_multi.as_bytes());
    let ym_rep = inspect(&yaml_multi_path, &InspectOptions::default());
    assert_zero_sentinel(&ym_rep, sentinel);
    let ym_v3 = ym_rep.to_v3(true);
    assert_eq!(ym_v3.status, OperationStatus::Complete);
    assert_eq!(ym_v3.readiness.extractable, "identification_only");
    assert_eq!(ym_v3.structure.counts.get("documents"), Some(&2));
    match ym_v3.structure.shape.as_ref().unwrap() {
        ShapeProfile::MultiDoc {
            document_count,
            uniform,
            ..
        } => {
            assert_eq!(*document_count, 2);
            assert!(!uniform);
        }
        other => panic!("expected MultiDoc for multi-document YAML: {other:?}"),
    }

    // YAML billion-laughs anchor bomb -> stops cleanly at cap with Partial + metadata_cap_exceeded.
    let yaml_bomb = "\
a: &a [\"x\", \"x\", \"x\", \"x\", \"x\", \"x\", \"x\", \"x\"]\n\
b: &b [*a, *a, *a, *a, *a, *a, *a, *a]\n\
c: &c [*b, *b, *b, *b, *b, *b, *b, *b]\n\
d: &d [*c, *c, *c, *c, *c, *c, *c, *c]\n\
e: &e [*d, *d, *d, *d, *d, *d, *d, *d]\n\
f: &f [*e, *e, *e, *e, *e, *e, *e, *e]\n";
    let bomb_path = write_file(&dir, "bomb.yaml", yaml_bomb.as_bytes());
    let bomb_rep = inspect(&bomb_path, &InspectOptions::default());
    let bomb_v3 = bomb_rep.to_v3(false);
    assert_eq!(bomb_v3.status, OperationStatus::Partial);
    assert!(
        bomb_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded"),
        "{:?}",
        bomb_v3.diagnostics
    );

    // TOML with tables, inline tables, arrays, and datetime.
    let toml_text = format!(
        "title = \"{sentinel}\"\ncreated = 2026-11-28T09:00:00Z\n[server]\nport = 8080\nmeta = {{ env = \"{sentinel}\" }}\n[[items]]\nid = 1\n"
    );
    let toml_path = write_file(&dir, "app.toml", toml_text.as_bytes());
    let toml_rep = inspect(&toml_path, &InspectOptions::default());
    assert_zero_sentinel(&toml_rep, sentinel);
    let toml_v3 = toml_rep.to_v3(true);
    assert_eq!(toml_v3.status, OperationStatus::Complete);
    assert_eq!(toml_v3.readiness.extractable, "identification_only");
    assert!(matches!(
        toml_v3.structure.shape.as_ref().unwrap(),
        ShapeProfile::Tree {
            truncated: false,
            ..
        }
    ));
}

/// V-QLS-07: Verifies non-structured formats (TXT, PDF, PNG) omit `structure.shape` completely and summaries stay compact.
#[test]
fn v_qls_07_non_structured_formats_omit_shape_and_summaries_stay_compact() {
    for name in ["hello.txt", "native.pdf", "image.png"] {
        let path = fixtures().join(name);
        let report = inspect(&path, &InspectOptions::default());
        let v3 = report.to_v3(false);
        assert!(
            v3.structure.shape.is_none(),
            "{name} must not emit structure.shape"
        );
        let json = serde_json::to_value(&v3).unwrap();
        assert!(
            json["structure"].get("shape").is_none(),
            "{name} serialized JSON must omit structure.shape key"
        );
        assert!(!summary_markdown(&report, false).contains("## Shape"));
        assert!(!summary_text(&report, false).contains("Shape:\n"));
    }
}
