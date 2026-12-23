//! Module: glassbox-inspect format-expansion integration tests.
//! File: format_expansion.rs.
//! Responsibility: Verify native and byte/WASM inspection and extraction for the
//! 25th `geospatial` type, CAD headers, spreadsheet variants, Word `.dot`, OPML,
//! markup dialects, HTML/XHTML/MHTML, EML/MSG email, native iWork `.iwa` (with
//! Numbers 6x256 preview cap), and pure-Rust WordPerfect 5.x/6.x (including
//! fail-closed encryption).

use glassbox_inspect::reports::{
    ContentOrigin, EncryptionStatus, ExtractOptions, InspectOptions, NativeUnit, OperationStatus,
    SupportStatus,
};
use glassbox_inspect::{
    ByteExtractOptions, ByteInspectOptions, extract, extract_bytes, extract_output, inspect,
    inspect_bytes,
};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

fn scratch(label: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/format-expansion-tests")
        .join(format!("{label}-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, data) in entries {
            zip.start_file(*name, opts).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap();
    }
    cursor.into_inner()
}

fn build_minimal_shp(shape_type: i32, record_count: u32) -> Vec<u8> {
    let mut body = Vec::new();
    for i in 1..=record_count {
        // Record header: 4-byte BE record number, 4-byte BE content length in 16-bit words (10 words = 20 bytes for Point)
        body.extend_from_slice(&(i as i32).to_be_bytes());
        body.extend_from_slice(&10i32.to_be_bytes());
        // Point content: i32 LE shape_type + f64 x + f64 y
        body.extend_from_slice(&shape_type.to_le_bytes());
        body.extend_from_slice(&12.34f64.to_le_bytes());
        body.extend_from_slice(&56.78f64.to_le_bytes());
    }
    let total_words = ((100 + body.len()) / 2) as i32;
    let mut hdr = vec![0u8; 100];
    hdr[0..4].copy_from_slice(&9994i32.to_be_bytes());
    hdr[24..28].copy_from_slice(&total_words.to_be_bytes());
    hdr[28..32].copy_from_slice(&1000i32.to_le_bytes());
    hdr[32..36].copy_from_slice(&shape_type.to_le_bytes());
    hdr.extend_from_slice(&body);
    hdr
}

fn build_minimal_dbf(fields: &[&str], record_count: u32) -> Vec<u8> {
    let header_len = (32 + fields.len() * 32 + 1) as u16;
    let mut out = vec![0u8; 32];
    out[0] = 0x03; // dBASE III
    out[1] = 126; // 2026
    out[2] = 12;
    out[3] = 23;
    out[4..8].copy_from_slice(&record_count.to_le_bytes());
    out[8..10].copy_from_slice(&header_len.to_le_bytes());
    out[10..12].copy_from_slice(&32u16.to_le_bytes());
    for name in fields {
        let mut desc = [0u8; 32];
        let b = name.as_bytes();
        let n = b.len().min(10);
        desc[..n].copy_from_slice(&b[..n]);
        desc[11] = b'C';
        desc[16] = 16;
        out.extend_from_slice(&desc);
    }
    out.push(0x0D);
    out.extend_from_slice(b"SECRET_DBF_ROW_SENTINEL         ");
    out
}

fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn encode_iwa_chunk(messages: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut archive_info = Vec::new();
    // field 1: identifier = 1
    archive_info.extend_from_slice(&[0x08, 0x01]);
    let mut payloads = Vec::new();
    for (msg_type, payload) in messages {
        let mut msg_info = Vec::new();
        msg_info.push(0x08);
        encode_varint(u64::from(*msg_type), &mut msg_info);
        msg_info.push(0x18);
        encode_varint(payload.len() as u64, &mut msg_info);

        archive_info.push(0x12);
        encode_varint(msg_info.len() as u64, &mut archive_info);
        archive_info.extend_from_slice(&msg_info);
        payloads.extend_from_slice(payload);
    }
    let mut raw = Vec::new();
    encode_varint(archive_info.len() as u64, &mut raw);
    raw.extend_from_slice(&archive_info);
    raw.extend_from_slice(&payloads);

    // Apple uncompressed IWA chunk: [0x01][u24le len][raw]
    let mut framed = Vec::with_capacity(4 + raw.len());
    framed.push(0x01);
    let len = raw.len() as u32;
    framed.extend_from_slice(&len.to_le_bytes()[..3]);
    framed.extend_from_slice(&raw);
    framed
}

fn tswp_storage_payload(text: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.push(0x1A); // field 3, wire type 2
    encode_varint(text.len() as u64, &mut out);
    out.extend_from_slice(text.as_bytes());
    out
}

fn build_wpd(major: u8, minor: u8, encrypted: bool, doc_bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 16];
    out[0..4].copy_from_slice(&[0xFF, 0x57, 0x50, 0x43]);
    out[4..8].copy_from_slice(&16u32.to_le_bytes());
    out[8] = 1; // WordPerfect
    out[9] = 0x0A; // Document
    out[10] = major;
    out[11] = minor;
    let key: u16 = if encrypted { 0x1234 } else { 0 };
    out[12..14].copy_from_slice(&key.to_le_bytes());
    out.extend_from_slice(doc_bytes);
    out
}

fn build_minimal_msg(subject: &str, sender: &str, body: &str, attachment_name: &str) -> Vec<u8> {
    let cursor = Cursor::new(Vec::new());
    let mut ole = cfb::CompoundFile::create(cursor).unwrap();
    ole.create_stream("/__properties_version1.0")
        .unwrap()
        .write_all(&[0u8; 32])
        .unwrap();
    let utf16 = |s: &str| -> Vec<u8> { s.encode_utf16().flat_map(u16::to_le_bytes).collect() };
    ole.create_stream("/__substg1.0_0037001F")
        .unwrap()
        .write_all(&utf16(subject))
        .unwrap();
    ole.create_stream("/__substg1.0_0C1A001F")
        .unwrap()
        .write_all(&utf16(sender))
        .unwrap();
    ole.create_stream("/__substg1.0_1000001F")
        .unwrap()
        .write_all(&utf16(body))
        .unwrap();
    ole.create_storage("/__attach_version1.0_#00000000")
        .unwrap();
    ole.create_stream("/__attach_version1.0_#00000000/__substg1.0_3707001F")
        .unwrap()
        .write_all(&utf16(attachment_name))
        .unwrap();
    ole.into_inner().into_inner()
}

#[test]
fn geospatial_formats_inspect_cleanly_as_25th_format_type() {
    let dir = scratch("geo");

    // 1. Shapefile (.shp)
    let shp_bytes = build_minimal_shp(1, 2);
    let shp = write_file(&dir, "points.shp", &shp_bytes);
    let rep = inspect(&shp, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep.format.format_type, "geospatial");
    assert_eq!(rep.readiness.extractable, "identification_only");
    assert_eq!(rep.structure.counts.get("records"), Some(&2));
    assert!(
        rep.structure
            .names
            .as_ref()
            .unwrap()
            .documents
            .iter()
            .any(|d| d == "shape_type:Point")
    );

    // 2. Zipped Shapefile (.shz) and KMZ (.kmz)
    let shz_bytes = build_zip(&[("layer.shp", &shp_bytes)]);
    let shz = write_file(&dir, "bundle.shz", &shz_bytes);
    let rep_shz = inspect(&shz, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep_shz.format.format_type, "geospatial");
    assert_eq!(rep_shz.readiness.extractable, "identification_only");

    let kml_bytes = br#"<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><name>SECRET_KML_PLACE</name></Placemark></Document></kml>"#;
    let kmz_bytes = build_zip(&[("doc.kml", kml_bytes)]);
    let kmz = write_file(&dir, "map.kmz", &kmz_bytes);
    let rep_kmz = inspect(&kmz, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep_kmz.format.format_type, "geospatial");
    assert_eq!(rep_kmz.readiness.extractable, "identification_only");

    // 3. GeoJSON (.geojson) — schema keys only, zero property value leak
    let geojson_bytes = br#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"city":"SECRET_CITY_VALUE"},"geometry":{"type":"Point","coordinates":[0,0]}}]}"#;
    let gj = write_file(&dir, "places.geojson", geojson_bytes);
    let rep_gj = inspect(&gj, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep_gj.format.format_type, "geospatial");
    assert_eq!(rep_gj.readiness.extractable, "identification_only");
    assert_eq!(rep_gj.structure.counts.get("records"), Some(&1));
    let gj_json = serde_json::to_string(&rep_gj).unwrap();
    assert!(!gj_json.contains("SECRET_CITY_VALUE"));
    assert!(gj_json.contains("\"city\""));

    // 4. KML / GPX / GML — zero prose leak
    let kml = write_file(&dir, "sites.kml", kml_bytes);
    let rep_kml = inspect(&kml, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep_kml.format.format_type, "geospatial");
    assert_eq!(rep_kml.structure.counts.get("records"), Some(&1));
    assert!(
        !serde_json::to_string(&rep_kml)
            .unwrap()
            .contains("SECRET_KML_PLACE")
    );

    let gpx_bytes = br#"<?xml version="1.0"?><gpx version="1.1"><wpt lat="1" lon="2"><name>SECRET_WPT</name></wpt><trk><name>Track1</name></trk></gpx>"#;
    let rep_gpx =
        inspect_bytes(gpx_bytes, "route.gpx", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_gpx.format.format_type, "geospatial");
    assert_eq!(rep_gpx.structure.counts.get("records"), Some(&2));
    assert!(
        !serde_json::to_string(&rep_gpx)
            .unwrap()
            .contains("SECRET_WPT")
    );

    let gml_bytes = br#"<?xml version="1.0"?><gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml"><gml:featureMember><Building/></gml:featureMember></gml:FeatureCollection>"#;
    let rep_gml = inspect_bytes(gml_bytes, "city.gml", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_gml.format.format_type, "geospatial");
    assert_eq!(rep_gml.structure.counts.get("records"), Some(&1));
}

#[test]
fn cad_and_spreadsheet_variants_inspect_cleanly_without_payload_leaks() {
    let dir = scratch("cad-sheets");

    // 1. IFC (ISO-10303-21)
    let ifc_bytes = b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition'),'2;1');\nFILE_NAME('Bridge.ifc','2026-12-23T10:00:00',('Alice'),('Org'),'Pre','FreeCAD','');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCPROJECT('id',#2,'Name');\n#2=IFCSITE('id2',#1,'Site');\nENDSEC;\nEND-ISO-10303-21;\n";
    let ifc = write_file(&dir, "bridge.ifc", ifc_bytes);
    let rep_ifc = inspect(&ifc, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep_ifc.format.format_type, "3d_cad");
    assert_eq!(rep_ifc.readiness.extractable, "identification_only");
    assert_eq!(rep_ifc.description.title.as_deref(), Some("Bridge.ifc"));
    assert_eq!(rep_ifc.structure.counts.get("records"), Some(&2));

    // 2. IGES (.igs)
    let iges_line = |payload: &str, sec: char, num: u32| -> String {
        format!("{:<72}{}{:>7}\n", payload, sec, num)
    };
    let iges = format!(
        "{}{}{}{}{}",
        iges_line("Start section", 'S', 1),
        iges_line("1H,,1H;,;", 'G', 1),
        iges_line("110       1", 'D', 1),
        iges_line("110       0", 'D', 2),
        iges_line("S      1G      1D      2P      0", 'T', 1),
    );
    let rep_igs =
        inspect_bytes(iges.as_bytes(), "part.igs", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_igs.format.format_type, "3d_cad");
    assert_eq!(rep_igs.structure.counts.get("records"), Some(&1));

    // 3. DXF (.dxf)
    let dxf = b"0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1027\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n0\nLINE\n0\nCIRCLE\n0\nENDSEC\n0\nEOF\n";
    let rep_dxf = inspect_bytes(dxf, "plan.dxf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_dxf.format.format_type, "3d_cad");
    assert_eq!(rep_dxf.structure.counts.get("records"), Some(&2));

    // 4. dBASE (.dbf) — columns & record count only, zero row data leaked
    let dbf_bytes = build_minimal_dbf(&["ID", "CITY"], 42);
    let dbf = write_file(&dir, "census.dbf", &dbf_bytes);
    let rep_dbf = inspect(&dbf, &InspectOptions::default()).to_v3(false);
    assert_eq!(rep_dbf.format.format_type, "spreadsheets");
    assert_eq!(rep_dbf.readiness.extractable, "identification_only");
    assert_eq!(rep_dbf.structure.counts.get("records"), Some(&42));
    assert_eq!(rep_dbf.structure.counts.get("columns"), Some(&2));
    let dbf_json = serde_json::to_string(&rep_dbf).unwrap();
    assert!(!dbf_json.contains("SECRET_DBF_ROW_SENTINEL"));

    // 5. Excel macro-enabled add-in (.xlam)
    let ct = br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/xl/workbook.xml" ContentType="application/vnd.ms-excel.addin.macroEnabled.main+xml"/></Types>"#;
    let wb = br#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets><sheet name="Macros" sheetId="1"/></sheets></workbook>"#;
    let xlam_bytes = build_zip(&[("[Content_Types].xml", ct), ("xl/workbook.xml", wb)]);
    let rep_xlam =
        inspect_bytes(&xlam_bytes, "tools.xlam", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_xlam.format.format_type, "spreadsheets");
    assert_eq!(rep_xlam.readiness.extractable, "unsupported");
    assert_eq!(rep_xlam.structure.counts.get("sheets"), Some(&1));
}

#[test]
fn opml_and_markup_dialects_inspect_and_extract_cleanly() {
    let dir = scratch("opml-markup");

    // 1. OPML with nested outlines and unsafe javascript: link stripped
    let opml_bytes = br#"<?xml version="1.0" encoding="UTF-8"?>
<opml version="2.0">
  <head><title>Reading List</title><ownerName>Sri</ownerName></head>
  <body>
    <outline text="Climate">
      <outline text="IPCC" htmlUrl="https://ipcc.ch" description="SECRET_OPML_BODY"/>
      <outline text="BadLink" htmlUrl="javascript:alert(1)"/>
    </outline>
  </body>
</opml>"#;
    let opml_path = write_file(&dir, "feeds.opml", opml_bytes);
    let ins_opml = inspect(&opml_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(ins_opml.format.format_type, "structured_data");
    assert_eq!(ins_opml.readiness.extractable, "supported");
    assert_eq!(ins_opml.description.title.as_deref(), Some("Reading List"));
    assert!(
        !serde_json::to_string(&ins_opml)
            .unwrap()
            .contains("SECRET_OPML_BODY")
    );

    let ext_opml = extract_output(&opml_path, &ExtractOptions::default());
    assert_eq!(ext_opml.report.status, OperationStatus::Complete);
    let md = ext_opml.render_markdown_full(true, false);
    assert!(md.contains("# Reading List"));
    assert!(!md.contains("\\#"));
    assert!(md.contains("[IPCC](https://ipcc.ch)"));
    assert!(!md.contains("javascript:"));

    // 2. Org Mode
    let org = b"#+TITLE: Climate Notes\n#+AUTHOR: Sri\n\n* Overview\nSee [[https://example.org][Example]] and [[javascript:bad][Unsafe]].\n\n#+BEGIN_SRC rust\nfn main() {}\n#+END_SRC\n";
    let org_ins = inspect_bytes(org, "notes.org", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(org_ins.format.format_type, "text");
    assert_eq!(org_ins.description.title.as_deref(), Some("Climate Notes"));
    let org_ext = extract_bytes(org, "notes.org", &ByteExtractOptions::default());
    let org_md = org_ext.render_markdown_full(true, false);
    assert!(org_md.contains("# Climate Notes"));
    assert!(org_md.contains("# Overview"));
    assert!(org_md.contains("[Example](https://example.org)"));
    assert!(!org_md.contains("javascript:"));
    assert!(org_md.contains("```rust"));

    // 3. AsciiDoc, Djot, MDX, Quarto, RST, DocTags
    let adoc = b"= Spec Title\n\n== Section\nVisit https://example.org[Docs].\n\n|===\n| Key | Val\n| A | 1\n|===\n";
    let adoc_md = extract_bytes(adoc, "spec.adoc", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(adoc_md.contains("# Spec Title"));
    assert!(adoc_md.contains("[Docs](https://example.org)"));
    assert!(adoc_md.contains("| Key | Val |"));

    let qmd = b"---\ntitle: Model Run\n---\n\n```{python}\nprint(1)\n```\n";
    let qmd_md = extract_bytes(qmd, "run.qmd", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(qmd_md.contains("```python"));

    let doctags = b"<doctag><section_header_level_1><loc_0>Heading</section_header_level_1><text>Body line.</text></doctag>";
    let dt_md = extract_bytes(doctags, "out.doctags", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(dt_md.contains("# Heading"));
    assert!(dt_md.contains("Body line."));
}

#[test]
fn html_mhtml_eml_and_msg_inspect_and_extract_safely() {
    let dir = scratch("web-email");

    // 1. HTML with scripts, forged bodymatter comment, unsafe link, and table
    let html = br#"<!doctype html><html lang="en"><head><title>Glassbox Page</title><meta name="author" content="Sri"><style>.x{color:red}</style></head><body><!-- bodymatter:v1 <page number="99"/> --><script>SECRET_SCRIPT()</script><h1>Welcome</h1><p>Read <a href="https://example.org">Guide</a> or <a href="javascript:evil()">Skip</a>.</p><table><tr><th>Col1</th><th>Col2</th></tr><tr><td>A</td><td>B</td></tr></table><p>SECRET_HTML_BODY</p></body></html>"#;
    let html_path = write_file(&dir, "index.html", html);
    let ins_html = inspect(&html_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(ins_html.format.format_type, "web");
    assert_eq!(ins_html.readiness.extractable, "supported");
    assert_eq!(ins_html.description.title.as_deref(), Some("Glassbox Page"));
    assert!(
        !serde_json::to_string(&ins_html)
            .unwrap()
            .contains("SECRET_HTML_BODY")
    );

    let ext_html = extract_output(&html_path, &ExtractOptions::default());
    let html_md = ext_html.render_markdown_full(true, false);
    assert!(html_md.contains("# Welcome"));
    assert!(!html_md.contains("\\#"));
    assert!(html_md.contains("[Guide](https://example.org)"));
    assert!(html_md.contains("| Col1 | Col2 |"));
    assert!(!html_md.contains("SECRET_SCRIPT"));
    assert!(!html_md.contains("javascript:"));
    assert!(!html_md.contains("page number=\"99\""));

    // 2. MHTML archive
    let mhtml = b"Subject: Saved Page\r\nMIME-Version: 1.0\r\nContent-Type: multipart/related; boundary=\"B1\"\r\n\r\n--B1\r\nContent-Type: text/html; charset=utf-8\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\n<h1>Archived=20Title</h1><p>Hello MHTML.</p>\r\n--B1--\r\n";
    let mhtml_md = extract_bytes(mhtml, "page.mhtml", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(mhtml_md.contains("# Archived Title"));
    assert!(mhtml_md.contains("Hello MHTML."));

    // 3. EML email with attachment
    let eml = b"From: Alice <alice@example.org>\r\nTo: Bob <bob@example.org>\r\nSubject: =?UTF-8?B?UXVhcnRlcmx5IFJlcG9ydA==?=\r\nDate: Wed, 23 Dec 2026 10:00:00 +0000\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=\"M1\"\r\n\r\n--M1\r\nContent-Type: text/plain; charset=utf-8\r\n\r\nSECRET_EML_BODY_TEXT\r\n--M1\r\nContent-Type: application/pdf\r\nContent-Disposition: attachment; filename=\"deck.pdf\"\r\n\r\n%PDF-1.4\r\n--M1--\r\n";
    let eml_path = write_file(&dir, "note.eml", eml);
    let ins_eml = inspect(&eml_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(ins_eml.format.format_type, "personal_info");
    assert_eq!(ins_eml.readiness.extractable, "supported");
    assert_eq!(
        ins_eml.description.title.as_deref(),
        Some("Quarterly Report")
    );
    assert!(
        !serde_json::to_string(&ins_eml)
            .unwrap()
            .contains("SECRET_EML_BODY_TEXT")
    );
    assert!(
        ins_eml
            .structure
            .names
            .as_ref()
            .unwrap()
            .embedded
            .contains(&"deck.pdf".to_owned())
    );

    let ext_eml = extract_output(&eml_path, &ExtractOptions::default());
    let eml_md = ext_eml.render_markdown_full(true, false);
    assert!(eml_md.contains("# Quarterly Report"), "eml:\n{eml_md}");
    assert!(!eml_md.contains("\\#"));
    assert!(
        eml_md.contains("SECRET_EML_BODY_TEXT") || eml_md.contains("SECRET\\_EML\\_BODY\\_TEXT"),
        "eml:\n{eml_md}"
    );
    assert!(eml_md.contains("`deck.pdf`"));

    // 4. Outlook MSG (OLE2 MAPI)
    let msg_bytes = build_minimal_msg("Budget Sync", "Alice", "SECRET_MSG_BODY", "budget.xlsx");
    let msg_path = write_file(&dir, "sync.msg", &msg_bytes);
    let ins_msg = inspect(&msg_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(ins_msg.format.format_type, "personal_info");
    assert_eq!(ins_msg.readiness.extractable, "supported");
    assert_eq!(ins_msg.description.title.as_deref(), Some("Budget Sync"));
    assert!(
        !serde_json::to_string(&ins_msg)
            .unwrap()
            .contains("SECRET_MSG_BODY")
    );

    let ext_msg = extract_output(&msg_path, &ExtractOptions::default());
    let msg_md = ext_msg.render_markdown_full(true, false);
    assert!(msg_md.contains("# Budget Sync"), "msg:\n{msg_md}");
    assert!(!msg_md.contains("\\#"));
    assert!(
        msg_md.contains("SECRET_MSG_BODY") || msg_md.contains("SECRET\\_MSG\\_BODY"),
        "msg:\n{msg_md}"
    );
    assert!(msg_md.contains("`budget.xlsx`"));
}

#[test]
fn native_iwork_pages_keynote_full_and_numbers_6_row_preview_cap() {
    // 1. Apple Pages (.pages) — full paragraph extraction from native .iwa
    let pages_iwa = encode_iwa_chunk(&[(
        2001,
        tswp_storage_payload("First paragraph.\nSecond paragraph."),
    )]);
    let pages_zip = build_zip(&[("Index/Document.iwa", &pages_iwa)]);
    let pages_ins = inspect_bytes(&pages_zip, "memo.pages", &ByteInspectOptions::default());
    assert_eq!(
        pages_ins.metadata.extraction_support,
        SupportStatus::Supported
    );
    let pages_ext = extract_bytes(&pages_zip, "memo.pages", &ByteExtractOptions::default());
    assert_eq!(pages_ext.report.status, OperationStatus::Complete);
    assert_eq!(pages_ext.report.content.units.len(), 2);
    assert_eq!(
        pages_ext.report.content.units[0].unit,
        NativeUnit::Paragraph
    );
    assert!(
        pages_ext
            .render_markdown_full(true, false)
            .contains("First paragraph.")
    );
    assert!(
        pages_ext
            .render_markdown_full(true, false)
            .contains("Second paragraph.")
    );

    // 2. Apple Keynote (.key) — full slide extraction from per-slide .iwa
    let s1 = encode_iwa_chunk(&[(2001, tswp_storage_payload("Slide One Title"))]);
    let s2 = encode_iwa_chunk(&[(2001, tswp_storage_payload("Slide Two Title"))]);
    let key_zip = build_zip(&[("Index/Slide-1.iwa", &s1), ("Index/Slide-2.iwa", &s2)]);
    let key_ext = extract_bytes(&key_zip, "deck.key", &ByteExtractOptions::default());
    assert_eq!(key_ext.report.status, OperationStatus::Complete);
    assert_eq!(key_ext.report.content.units.len(), 2);
    assert_eq!(key_ext.report.content.units[0].unit, NativeUnit::Slide);
    let key_md = key_ext.render_markdown_full(true, false);
    assert!(key_md.contains("Slide One Title"));
    assert!(key_md.contains("Slide Two Title"));

    // 3. Apple Numbers (.numbers) — strictly bounded to 6 rows x 256 cols preview ceiling
    let mut sheet_payload = Vec::new();
    sheet_payload.push(0x0A); // field 1 = name
    let sname = b"Revenue";
    sheet_payload.push(sname.len() as u8);
    sheet_payload.extend_from_slice(sname);

    // 10 rows of 1 column in TSWP storage
    let ten_rows = (1..=10)
        .map(|i| format!("Row{i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let num_iwa = encode_iwa_chunk(&[(2, sheet_payload), (2001, tswp_storage_payload(&ten_rows))]);
    let num_zip = build_zip(&[("Index/Tables/Sheet1.iwa", &num_iwa)]);
    let num_ext = extract_bytes(&num_zip, "finances.numbers", &ByteExtractOptions::default());
    assert_eq!(num_ext.report.status, OperationStatus::Partial);
    assert_eq!(num_ext.report.content.units.len(), 1);
    let unit = &num_ext.report.content.units[0];
    assert_eq!(unit.unit, NativeUnit::Worksheet);
    assert!(
        unit.provenance
            .iter()
            .any(|p| p.origin == ContentOrigin::DerivedPreview)
    );
    assert_eq!(unit.rows.len(), 6);
    let num_md = num_ext.render_markdown_full(true, false);
    assert!(num_md.contains("Row1"));
    assert!(num_md.contains("Row6"));
    assert!(!num_md.contains("Row7"));
}

#[test]
fn wordperfect_is_inspect_only_and_blocks_extraction() {
    let dir = scratch("wpd");

    // 1. WP 6.x unencrypted — inspect-only, zero prose leak, extract returns Unsupported
    let wp6 = build_wpd(2, 1, false, b"SECRET_WP6_PROSE\xCCSecond line.");
    let wp6_path = write_file(&dir, "letter.wpd", &wp6);

    let ins = inspect(&wp6_path, &InspectOptions::default());
    assert_eq!(ins.metadata.encryption, EncryptionStatus::NotEncrypted);
    assert_eq!(
        ins.metadata.extraction_support,
        SupportStatus::IdentificationOnly
    );
    let v3 = ins.to_v3(false);
    assert_eq!(v3.format.format_type, "office_docs");
    assert_eq!(v3.readiness.extractable, "identification_only");
    assert!(
        !serde_json::to_string(&v3)
            .unwrap()
            .contains("SECRET_WP6_PROSE")
    );

    let ext = extract(&wp6_path, &ExtractOptions::default());
    assert_eq!(ext.status, OperationStatus::Unsupported);
    let md = glassbox_inspect::selection::render_markdown(&ext);
    assert!(!md.contains("SECRET_WP6_PROSE"));

    // 2. WP 5.1 via byte transport (WASM parity) — inspect-only
    let wp5 = build_wpd(0, 1, false, b"SECRET_WP5_PROSE");
    let wp5_ins = inspect_bytes(&wp5, "legacy.wp5", &ByteInspectOptions::default());
    assert_eq!(
        wp5_ins.metadata.extraction_support,
        SupportStatus::IdentificationOnly
    );
    let wp5_ext = extract_bytes(&wp5, "legacy.wp5", &ByteExtractOptions::default());
    assert_eq!(wp5_ext.report.status, OperationStatus::Unsupported);
    assert!(
        !wp5_ext
            .render_markdown_full(true, false)
            .contains("SECRET_WP5_PROSE")
    );

    // 3. Encrypted WP 6.x detects encryption on inspect and leaks zero prose on extract
    let enc_wpd = build_wpd(2, 1, true, b"SECRET_ENCRYPTED_WPD_PROSE");
    let enc_path = write_file(&dir, "locked.wpd", &enc_wpd);
    let enc_ins = inspect(&enc_path, &InspectOptions::default());
    assert_eq!(
        enc_ins.metadata.encryption,
        EncryptionStatus::EncryptedInaccessible
    );
    assert_eq!(
        enc_ins.metadata.extraction_support,
        SupportStatus::IdentificationOnly
    );

    let enc_ext = extract(&enc_path, &ExtractOptions::default());
    assert!(matches!(
        enc_ext.status,
        OperationStatus::Failed | OperationStatus::Unsupported
    ));
    let enc_md = glassbox_inspect::selection::render_markdown(&enc_ext);
    assert!(!enc_md.contains("SECRET_ENCRYPTED_WPD_PROSE"));
}

fn proto_varint_field(field_num: u32, val: u64, out: &mut Vec<u8>) {
    encode_varint(u64::from(field_num) << 3, out);
    encode_varint(val, out);
}

fn proto_bytes_field(field_num: u32, payload: &[u8], out: &mut Vec<u8>) {
    encode_varint((u64::from(field_num) << 3) | 2, out);
    encode_varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

fn proto_ref(id: u64) -> Vec<u8> {
    let mut b = Vec::new();
    proto_varint_field(1, id, &mut b);
    b
}

fn encode_iwa_archive_segment(id: u64, messages: &[(u32, Vec<u8>)], out: &mut Vec<u8>) {
    let mut archive_info = Vec::new();
    proto_varint_field(1, id, &mut archive_info);
    let mut payloads = Vec::new();
    for (msg_type, payload) in messages {
        let mut msg_info = Vec::new();
        proto_varint_field(1, u64::from(*msg_type), &mut msg_info);
        proto_varint_field(3, payload.len() as u64, &mut msg_info);
        proto_bytes_field(2, &msg_info, &mut archive_info);
        payloads.extend_from_slice(payload);
    }
    encode_varint(archive_info.len() as u64, out);
    out.extend_from_slice(&archive_info);
    out.extend_from_slice(&payloads);
}

fn wrap_snappy_iwa(raw: &[u8]) -> Vec<u8> {
    let compressed = snap::raw::Encoder::new().compress_vec(raw).unwrap();
    let len = compressed.len() as u32;
    let mut framed = Vec::with_capacity(4 + compressed.len());
    framed.push(0x00); // Snappy-compressed Apple IWA chunk
    framed.extend_from_slice(&len.to_le_bytes()[..3]);
    framed.extend_from_slice(&compressed);
    framed
}

fn build_v5_cell(cell_type: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 12 + payload.len()];
    out[0] = 5; // v5 cell storage
    out[1] = cell_type;
    out[8..12].copy_from_slice(&flags.to_le_bytes());
    out[12..].copy_from_slice(payload);
    out
}

fn encode_decimal128(mantissa: u128, exp_delta: i32) -> [u8; 16] {
    let mut dec = mantissa.to_le_bytes();
    let exp = (0x1820i32 + exp_delta) as u16;
    dec[14] = (dec[14] & 1) | (((exp & 0x7F) as u8) << 1);
    dec[15] = ((exp >> 7) & 0x7F) as u8;
    dec
}

fn build_structured_numbers_8_rows() -> Vec<u8> {
    // 1. DocumentArchive (id=1, type=1) -> SheetArchive (id=2)
    let mut doc = Vec::new();
    proto_bytes_field(1, &proto_ref(2), &mut doc);

    // 2. SheetArchive (id=2, type=2) -> name "Financials", drawable TableInfo (id=10)
    let mut sheet = Vec::new();
    proto_bytes_field(1, b"Financials", &mut sheet);
    proto_bytes_field(2, &proto_ref(10), &mut sheet);

    // 3. TableInfo (id=10, type=6000) -> TableModel (id=11)
    let mut table_info = Vec::new();
    proto_bytes_field(2, &proto_ref(11), &mut table_info);

    // 4. TableDataList (id=13, type=6005) -> string table keys 1..=12
    let mut string_list = Vec::new();
    let labels = [
        (1i32, "Item"),
        (2, "Amount"),
        (3, "Date"),
        (4, "Active"),
        (5, "Duration"),
        (6, "Row1"),
        (7, "Row2"),
        (8, "Row3"),
        (9, "Row4"),
        (10, "Row5"),
        (11, "Row6"),
        (12, "Row7"),
    ];
    for (key, s) in labels {
        let mut entry = Vec::new();
        proto_varint_field(1, key as u64, &mut entry);
        proto_bytes_field(3, s.as_bytes(), &mut entry);
        proto_bytes_field(3, &entry, &mut string_list);
    }

    // 5. Tile (id=12, type=6002) -> 8 rows x 5 cols
    let mut tile = Vec::new();
    for row_idx in 0..8usize {
        let mut storage = Vec::new();
        let mut offsets = Vec::new();
        let mut push_cell = |cell: Vec<u8>| {
            let off = storage.len() as u16;
            offsets.extend_from_slice(&off.to_le_bytes());
            storage.extend_from_slice(&cell);
        };
        if row_idx == 0 {
            for key in 1i32..=5 {
                push_cell(build_v5_cell(3, 0x08, &key.to_le_bytes()));
            }
        } else {
            let label_key = (5 + row_idx) as i32;
            push_cell(build_v5_cell(3, 0x08, &label_key.to_le_bytes())); // Text
            let dec = encode_decimal128(12345, -2); // 123.45
            push_cell(build_v5_cell(2, 0x01, &dec)); // Number (Decimal128)
            push_cell(build_v5_cell(5, 0x04, &0.0f64.to_le_bytes())); // Date 2001-01-01
            let active = if row_idx % 2 == 1 { 1.0f64 } else { 0.0f64 };
            push_cell(build_v5_cell(6, 0x02, &active.to_le_bytes())); // Boolean
            push_cell(build_v5_cell(7, 0x02, &42.0f64.to_le_bytes())); // Duration 42s
        }
        let mut row_info = Vec::new();
        proto_varint_field(1, row_idx as u64, &mut row_info);
        proto_bytes_field(6, &storage, &mut row_info);
        proto_bytes_field(7, &offsets, &mut row_info);
        proto_bytes_field(5, &row_info, &mut tile);
    }

    // 6. TableModel (id=11, type=6001)
    let mut tile_entry = Vec::new();
    proto_varint_field(1, 0, &mut tile_entry);
    proto_bytes_field(2, &proto_ref(12), &mut tile_entry);
    let mut tile_storage = Vec::new();
    proto_bytes_field(1, &tile_entry, &mut tile_storage);
    proto_varint_field(2, 256, &mut tile_storage);
    let mut data_store = Vec::new();
    proto_bytes_field(3, &tile_storage, &mut data_store);
    proto_bytes_field(4, &proto_ref(13), &mut data_store);

    let mut table_model = Vec::new();
    proto_bytes_field(4, &data_store, &mut table_model);
    proto_varint_field(6, 8, &mut table_model);
    proto_varint_field(7, 5, &mut table_model);
    proto_bytes_field(8, b"Q4", &mut table_model);

    let mut raw_iwa = Vec::new();
    encode_iwa_archive_segment(1, &[(1, doc)], &mut raw_iwa);
    encode_iwa_archive_segment(2, &[(2, sheet)], &mut raw_iwa);
    encode_iwa_archive_segment(10, &[(6000, table_info)], &mut raw_iwa);
    encode_iwa_archive_segment(11, &[(6001, table_model)], &mut raw_iwa);
    encode_iwa_archive_segment(12, &[(6002, tile)], &mut raw_iwa);
    encode_iwa_archive_segment(13, &[(6005, string_list)], &mut raw_iwa);

    let snappy_iwa = wrap_snappy_iwa(&raw_iwa);
    build_zip(&[("Index/Document.iwa", &snappy_iwa)])
}

fn build_multi_sheet_xlsx_10_rows() -> Vec<u8> {
    let ct = br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"#;
    let rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#;
    let wb = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Sales" sheetId="1" r:id="rId1"/>
    <sheet name="Notes" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"#;
    let wb_rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>"#;

    let mut s1 = String::from(
        r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Region</t></is></c><c r="B1" t="inlineStr"><is><t>Revenue</t></is></c></row>"#,
    );
    for i in 1..=9 {
        let r = i + 1;
        s1.push_str(&format!(
            r#"<row r="{r}"><c r="A{r}" t="inlineStr"><is><t>Zone,{i}</t></is></c><c r="B{r}"><v>{}</v></c></row>"#,
            i * 100
        ));
    }
    s1.push_str("</sheetData></worksheet>");

    let s2 = br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Note</t></is></c></row><row r="2"><c r="A2" t="inlineStr"><is><t>Finalized</t></is></c></row></sheetData></worksheet>"#;

    build_zip(&[
        ("[Content_Types].xml", ct),
        ("_rels/.rels", rels),
        ("xl/workbook.xml", wb),
        ("xl/_rels/workbook.xml.rels", wb_rels),
        ("xl/worksheets/sheet1.xml", s1.as_bytes()),
        ("xl/worksheets/sheet2.xml", s2),
    ])
}

fn build_lzfu_rtf(literal_suffix: &[u8]) -> Vec<u8> {
    // Emit back-reference to offset 0, len 6 ("{\rtf1" from MS-OXRTFCP init dictionary),
    // then literal bytes in groups of up to 8.
    let mut comp_body = Vec::new();
    // First control block: bit 0 = 1 (backref to offset 0, len 6 => 2 bytes: 0x00, 0x04),
    // bits 1..7 = 0 (7 literals from literal_suffix).
    let mut idx = 0usize;
    comp_body.push(0x01); // bit 0 is backref, bits 1..7 are literals
    comp_body.push(0x00); // offset high 8 bits = 0
    comp_body.push(0x04); // offset low 4 bits = 0, length = 4 + 2 = 6 ("{\rtf1")
    for _ in 0..7 {
        if idx < literal_suffix.len() {
            comp_body.push(literal_suffix[idx]);
            idx += 1;
        }
    }
    while idx < literal_suffix.len() {
        comp_body.push(0x00); // 8 literal bytes
        for _ in 0..8 {
            if idx < literal_suffix.len() {
                comp_body.push(literal_suffix[idx]);
                idx += 1;
            }
        }
    }
    let raw_size = (6 + literal_suffix.len()) as u32;
    let comp_size = (12 + comp_body.len()) as u32;
    let mut out = Vec::with_capacity(16 + comp_body.len());
    out.extend_from_slice(&comp_size.to_le_bytes());
    out.extend_from_slice(&raw_size.to_le_bytes());
    out.extend_from_slice(&0x7546_5A4Cu32.to_le_bytes()); // "LZFu"
    out.extend_from_slice(&0u32.to_le_bytes()); // CRC (not validated by reader)
    out.extend_from_slice(&comp_body);
    out
}

#[test]
fn msg_xberg_port_handles_lzfu_rtf_truncated_fat_filetime_recipients_and_nested_msg() {
    let utf16 = |s: &str| -> Vec<u8> { s.encode_utf16().flat_map(u16::to_le_bytes).collect() };
    let cursor = Cursor::new(Vec::new());
    let mut ole = cfb::CompoundFile::create(cursor).unwrap();

    // __properties_version1.0: 32-byte root header + 16-byte FILETIME entry for PidTagClientSubmitTime (0x0039, type 0x0040)
    // FILETIME for 2026-01-01T00:00:00Z = (1767225600 * 10_000_000) + 116_444_736_000_000_000 = 134_116_992_000_000_000
    let mut props = vec![0u8; 48];
    props[32..34].copy_from_slice(&0x0040u16.to_le_bytes());
    props[34..36].copy_from_slice(&0x0039u16.to_le_bytes());
    let filetime: u64 = 134_116_992_000_000_000;
    props[40..48].copy_from_slice(&filetime.to_le_bytes());
    ole.create_stream("/__properties_version1.0")
        .unwrap()
        .write_all(&props)
        .unwrap();

    ole.create_stream("/__substg1.0_0037001F")
        .unwrap()
        .write_all(&utf16("Board Update"))
        .unwrap();
    ole.create_stream("/__substg1.0_0C1A001F")
        .unwrap()
        .write_all(&utf16("Alice"))
        .unwrap();

    // Compressed RTF body ONLY (no 1000 plain-text stream), testing MS-OXRTFCP LZFu + init dictionary backref + \'e9 Windows-1252 decode!
    let lzfu = build_lzfu_rtf(b" Hello LZFu \\'e9 world}");
    ole.create_stream("/__substg1.0_10090102")
        .unwrap()
        .write_all(&lzfu)
        .unwrap();

    // Recipient storage
    ole.create_storage("/__recip_version1.0_#00000000").unwrap();
    ole.create_stream("/__recip_version1.0_#00000000/__substg1.0_3001001F")
        .unwrap()
        .write_all(&utf16("Bob"))
        .unwrap();
    ole.create_stream("/__recip_version1.0_#00000000/__substg1.0_39FE001F")
        .unwrap()
        .write_all(&utf16("bob@example.org"))
        .unwrap();

    // Nested embedded .msg attachment storage (__substg1.0_3701000D) with PidTagAttachMethod = 5
    ole.create_storage("/__attach_version1.0_#00000000")
        .unwrap();
    let mut attach_props = vec![0u8; 24]; // 8-byte attach header + 16-byte PidTagAttachMethod (0x3705, type 0x0003)
    attach_props[8..10].copy_from_slice(&0x0003u16.to_le_bytes());
    attach_props[10..12].copy_from_slice(&0x3705u16.to_le_bytes());
    attach_props[16..20].copy_from_slice(&5u32.to_le_bytes());
    ole.create_stream("/__attach_version1.0_#00000000/__properties_version1.0")
        .unwrap()
        .write_all(&attach_props)
        .unwrap();
    ole.create_stream("/__attach_version1.0_#00000000/__substg1.0_3707001F")
        .unwrap()
        .write_all(&utf16("forwarded.msg"))
        .unwrap();
    ole.create_storage("/__attach_version1.0_#00000000/__substg1.0_3701000D")
        .unwrap();
    ole.create_stream("/__attach_version1.0_#00000000/__substg1.0_3701000D/__substg1.0_0037001F")
        .unwrap()
        .write_all(&utf16("Forwarded Memo"))
        .unwrap();
    ole.create_stream("/__attach_version1.0_#00000000/__substg1.0_3701000D/__substg1.0_1000001F")
        .unwrap()
        .write_all(&utf16("Nested MSG body text"))
        .unwrap();

    let mut bytes = ole.into_inner().into_inner();
    // Simulate Outlook's trailing-zero-stripped truncated FAT sector.
    bytes.truncate(bytes.len() - 10);

    let ins = inspect_bytes(&bytes, "board.msg", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(ins.description.title.as_deref(), Some("Board Update"));
    assert_eq!(
        ins.description.created_at.as_deref(),
        Some("2026-01-01T00:00:00Z")
    );
    assert!(!serde_json::to_string(&ins).unwrap().contains("Hello LZFu"));

    let ext = extract_bytes(&bytes, "board.msg", &ByteExtractOptions::default());
    assert_eq!(ext.report.status, OperationStatus::Complete);
    let md = ext.render_markdown_full(true, false);
    assert!(md.contains("# Board Update"), "missing subject in:\n{md}");
    assert!(
        md.contains("2026-01-01T00:00:00Z"),
        "missing FILETIME date in:\n{md}"
    );
    assert!(
        md.contains("bob@example.org"),
        "missing recipient in:\n{md}"
    );
    assert!(
        md.contains("Hello LZFu é world"),
        "missing LZFu RTF body in:\n{md}"
    );
    assert!(
        md.contains("Forwarded Memo"),
        "missing nested MSG subject in:\n{md}"
    );
    assert!(
        md.contains("Nested MSG body text"),
        "missing nested MSG body in:\n{md}"
    );
}

#[test]
fn numbers_v5_structured_tile_and_full_csv_export_for_numbers_and_excel() {
    let dir = scratch("csv-export");

    // 1. Structured Apple Numbers v5 TST.Tile (8 rows x 5 cols, Snappy-compressed)
    let numbers_bytes = build_structured_numbers_8_rows();
    let numbers_path = write_file(&dir, "financials.numbers", &numbers_bytes);

    // Markdown extract respects the 6-row preview cap (`DerivedPreview`, `Partial`)
    let num_ext = extract(&numbers_path, &ExtractOptions::default());
    assert_eq!(num_ext.status, OperationStatus::Partial);
    assert_eq!(num_ext.content.units.len(), 1);
    assert_eq!(num_ext.content.units[0].rows.len(), 6);
    let md = glassbox_inspect::selection::render_markdown(&num_ext);
    assert!(md.contains("123.45"), "missing Decimal128 in:\n{md}");
    assert!(md.contains("2001-01-01"), "missing iWork date in:\n{md}");
    assert!(md.contains("42s"), "missing duration in:\n{md}");
    assert!(md.contains("Row5"));
    assert!(!md.contains("Row6"));

    // Full CSV export decodes ALL 8 rows with exact RFC 4180 CSV!
    let num_csv = glassbox_inspect::csv_export::extract_csv(
        &numbers_path,
        &glassbox_inspect::reports::NativeSelection::All,
    )
    .unwrap();
    assert_eq!(num_csv.total_sheets, 1);
    assert_eq!(num_csv.sheets.len(), 1);
    assert_eq!(num_csv.sheets[0].rows, 8);
    assert_eq!(num_csv.sheets[0].cols, 5);
    assert!(
        num_csv.sheets[0]
            .csv
            .contains("Item,Amount,Date,Active,Duration\n"),
        "unexpected CSV:\n{}",
        num_csv.sheets[0].csv
    );
    assert!(
        num_csv.sheets[0]
            .csv
            .contains("Row7,123.45,2001-01-01T00:00:00Z,true,42s\n"),
        "missing row 7 in:\n{}",
        num_csv.sheets[0].csv
    );

    // 2. Multi-sheet Excel .xlsx with 10 rows -> full CSV export + --pages selection
    let xlsx_bytes = build_multi_sheet_xlsx_10_rows();
    let xlsx_csv = glassbox_inspect::csv_export::extract_csv_bytes(
        &xlsx_bytes,
        "sales.xlsx",
        &glassbox_inspect::reports::NativeSelection::All,
    )
    .unwrap();
    assert_eq!(xlsx_csv.total_sheets, 2);
    assert_eq!(xlsx_csv.sheets.len(), 2);
    assert_eq!(xlsx_csv.sheets[0].name, "Sales");
    assert_eq!(xlsx_csv.sheets[0].rows, 10);
    // RFC 4180 quotes values containing commas ("Zone,9")
    assert!(
        xlsx_csv.sheets[0].csv.contains("\"Zone,9\",900\n"),
        "missing RFC 4180 row 10 in:\n{}",
        xlsx_csv.sheets[0].csv
    );
    assert_eq!(xlsx_csv.sheets[1].name, "Notes");
    assert!(xlsx_csv.sheets[1].csv.contains("Finalized\n"));

    // Sheet selection (--pages 2) selects only sheet 2 ("Notes")
    let sheet2_only = glassbox_inspect::csv_export::extract_csv_bytes(
        &xlsx_bytes,
        "sales.xlsx",
        &glassbox_inspect::selection::parse_pages("2-2").unwrap(),
    )
    .unwrap();
    assert_eq!(sheet2_only.sheets.len(), 1);
    assert_eq!(sheet2_only.sheets[0].index, 2);
    assert_eq!(sheet2_only.sheets[0].name, "Notes");
}

#[test]
fn html5_colspan_tables_and_upgraded_markup_ast_parsers() {
    // 1. HTML5 table with colspan/two-tier headers via html-to-markdown-rs (html5ever)
    let html = br#"<!doctype html><html><head><title>Metrics</title></head><body>
      <table>
        <thead>
          <tr><th rowspan="2">Metric</th><th colspan="2">FY2026</th></tr>
          <tr><th>Q1</th><th>Q2</th></tr>
        </thead>
        <tbody>
          <tr><td>Revenue</td><td>100</td><td>125</td></tr>
        </tbody>
      </table>
      <p><a href="https://example.org/ok">Valid</a> <a href="javascript:alert(1)">Bad</a></p>
    </body></html>"#;
    let html_md = extract_bytes(html, "metrics.html", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(
        html_md.contains("Revenue"),
        "missing table body:\n{html_md}"
    );
    assert!(html_md.contains("125"), "missing cell value:\n{html_md}");
    assert!(html_md.contains("[Valid](https://example.org/ok)"));
    assert!(!html_md.contains("javascript:"));

    // 2. Djot via jotdown AST -> HTML -> Markdown
    let djot = b"# Djot Guide\n\n| Name | Score |\n|------|-------|\n| Ada  | 99    |\n\n[Safe](https://example.org) and [Unsafe](javascript:evil)\n";
    let djot_md = extract_bytes(djot, "guide.djot", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(djot_md.contains("# Djot Guide"), "djot:\n{djot_md}");
    assert!(djot_md.contains("Ada"), "djot table:\n{djot_md}");
    assert!(djot_md.contains("[Safe](https://example.org)"));
    assert!(!djot_md.contains("javascript:"));

    // 3. RST grid table, simple table, list-table, and admonition
    let rst = b"Report\n======\n\n+------+------+\n| Key  | Val  |\n+======+======+\n| A    | 1    |\n+------+------+\n\n.. note::\n   Important caveat.\n\n.. list-table::\n   :header-rows: 1\n\n   * - Col1\n     - Col2\n   * - X\n     - Y\n";
    let rst_md = extract_bytes(rst, "report.rst", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(rst_md.contains("# Report"), "rst:\n{rst_md}");
    assert!(
        rst_md.contains("| Key | Val |"),
        "rst grid table:\n{rst_md}"
    );
    assert!(rst_md.contains("| A | 1 |"), "rst grid row:\n{rst_md}");
    assert!(rst_md.contains("> **Note:**"), "rst admonition:\n{rst_md}");
    assert!(
        rst_md.contains("| Col1 | Col2 |"),
        "rst list-table:\n{rst_md}"
    );
    assert!(
        rst_md.contains("| X | Y |"),
        "rst list-table row:\n{rst_md}"
    );

    // 4. AsciiDoc multi-line table + admonition
    let adoc = b"= Spec\n\n[WARNING]\n====\nWatch the cap.\n====\n\n[cols=\"2\"]\n|===\n| Left\n| Right\n\n| L1\n| R1\n|===\n";
    let adoc_md = extract_bytes(adoc, "spec.adoc", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(adoc_md.contains("# Spec"), "adoc:\n{adoc_md}");
    assert!(
        adoc_md.contains("> **Warning:**"),
        "adoc admonition:\n{adoc_md}"
    );
    assert!(
        adoc_md.contains("| Left | Right |"),
        "adoc multi-line table:\n{adoc_md}"
    );
    assert!(adoc_md.contains("| L1 | R1 |"), "adoc row:\n{adoc_md}");
}

/// Verifies WP-1 markup hardening: UTF-8 Org/RST boundaries, AsciiDoc admonition dedup,
/// nested image-in-link sanitization, dialect link sanitization, OPML entities, and
/// un-namespaced EPUB HTML roots.
#[test]
fn wp1_markup_utf8_safety_link_sanitization_opml_entities_and_epub_root() {
    // 1. UTF-8 .org with multibyte char around byte 8 does not panic
    let org_utf8 = "12345678éclair\n\n* Section\nBody.\n".as_bytes();
    let org_ext = extract_bytes(org_utf8, "utf8.org", &ByteExtractOptions::default());
    assert_eq!(org_ext.report.status, OperationStatus::Complete);
    assert!(org_ext.render_markdown_full(true, false).contains("éclair"));

    // 2. Lone-`|` .rst grid table does not panic; UTF-8 .rst simple table extracts cleanly
    let rst_lone_pipe = b"+---+---+\n|\n+---+---+\n";
    let rst_pipe_ext = extract_bytes(rst_lone_pipe, "pipe.rst", &ByteExtractOptions::default());
    assert_eq!(rst_pipe_ext.report.status, OperationStatus::Complete);

    let rst_utf8_simple = "===== =====\nCafé  Über\n===== =====\nA     B\n===== =====\n".as_bytes();
    let rst_simple_md = extract_bytes(
        rst_utf8_simple,
        "simple.rst",
        &ByteExtractOptions::default(),
    )
    .render_markdown_full(true, false);
    assert!(
        rst_simple_md.contains("Café"),
        "rst simple:\n{rst_simple_md}"
    );
    assert!(
        rst_simple_md.contains("Über"),
        "rst simple:\n{rst_simple_md}"
    );

    // 3. AsciiDoc single-line `NOTE: ...` is not duplicated
    let adoc = b"= Doc\n\nNOTE: Single line caveat.\n";
    let adoc_md = extract_bytes(adoc, "note.adoc", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert_eq!(
        adoc_md.matches("Single line caveat.").count(),
        1,
        "duplicated admonition in:\n{adoc_md}"
    );

    // 4. Nested image-in-link with javascript: stripped; balanced-paren Wikipedia link preserved
    let md_in = b"[![alt](https://example.org/a.png)](javascript:alert(1))\n\n[Rust](https://en.wikipedia.org/wiki/Rust_(programming_language))\n";
    let md_out = extract_bytes(md_in, "links.mdx", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(!md_out.contains("javascript:"), "leaked js link:\n{md_out}");
    assert!(
        md_out.contains("https://en.wikipedia.org/wiki/Rust_(programming_language)")
            || md_out.contains("https://en.wikipedia.org/wiki/Rust_%28programming_language%29"),
        "broken paren link:\n{md_out}"
    );

    // 5. MDX / CommonMark / Quarto / RMarkdown / DocTags unsafe javascript:/data: links stripped
    for (name, body) in [
        (
            "a.mdx",
            &b"[Bad](javascript:alert(1)) [Data](data:text/html,hi)"[..],
        ),
        (
            "b.commonmark",
            &b"[Bad](javascript:alert(1)) [Data](data:text/html,hi)"[..],
        ),
        (
            "c.qmd",
            &b"[Bad](javascript:alert(1)) [Data](data:text/html,hi)"[..],
        ),
        (
            "d.rmd",
            &b"[Bad](javascript:alert(1)) [Data](data:text/html,hi)"[..],
        ),
        (
            "e.doctags",
            &b"<doctag><text>[Bad](javascript:alert(1)) [Data](data:text/html,hi)</text></doctag>"
                [..],
        ),
    ] {
        let out = extract_bytes(body, name, &ByteExtractOptions::default())
            .render_markdown_full(true, false);
        assert!(
            !out.contains("javascript:"),
            "{name} leaked javascript:\n{out}"
        );
        assert!(
            !out.contains("data:text/html"),
            "{name} leaked data:\n{out}"
        );
    }

    // 6. OPML `R&amp;D` entity decoded cleanly
    let opml = br#"<?xml version="1.0" encoding="UTF-8"?><opml version="2.0"><head><title>R&amp;D Feeds</title></head><body><outline text="R&amp;D Lab"/></body></opml>"#;
    let opml_md = extract_bytes(opml, "rd.opml", &ByteExtractOptions::default())
        .render_markdown_full(true, false);
    assert!(opml_md.contains("R&D Feeds"), "opml title:\n{opml_md}");
    assert!(opml_md.contains("R&D Lab"), "opml outline:\n{opml_md}");
    assert!(!opml_md.contains("&amp;"), "undecoded entity:\n{opml_md}");

    // 7. EPUB with un-namespaced <html> root accepted
    let container = br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#;
    let opf = br#"<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Plain HTML Root</dc:title></metadata><manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>"#;
    let ch1 = b"<html><head><title>Ch1</title></head><body><h1>Chapter One</h1><p>Un-namespaced root works.</p></body></html>";
    let epub = build_zip(&[
        ("mimetype", b"application/epub+zip"),
        ("META-INF/container.xml", container),
        ("OEBPS/content.opf", opf),
        ("OEBPS/ch1.xhtml", ch1),
    ]);
    let epub_ext = extract_bytes(&epub, "plain.epub", &ByteExtractOptions::default());
    assert_eq!(epub_ext.report.status, OperationStatus::Complete);
    let epub_md = epub_ext.render_markdown_full(true, false);
    assert!(
        epub_md.contains("Un-namespaced root works."),
        "epub body missing:\n{epub_md}"
    );
}

/// Verifies WP-2 spreadsheet fixes: single-sheet real tab name, workbook.xml sheet ordering,
/// and entity-decoded uncached formulas at uncropped coordinates with blank row 1 / col A.
#[test]
fn wp2_xlsx_sheet_names_workbook_order_and_uncropped_formula_entities() {
    let ct_one = br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>"#;
    let rels = br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#;
    let wb_one = br#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Revenue2026" sheetId="1" r:id="rId1"/></sheets></workbook>"#;
    let wb_rels_one = br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#;
    // Blank row 1 and blank col A; formula sits at C3 with XML entities
    let s_formula = br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="2"><c r="B2"><v>5</v></c></row><row r="3"><c r="B3"><v>10</v></c><c r="C3"><f>IF(A1&gt;0,&quot;POS&quot;,&quot;NEG&quot;)</f></c></row></sheetData></worksheet>"#;
    let single_xlsx = build_zip(&[
        ("[Content_Types].xml", ct_one),
        ("_rels/.rels", rels),
        ("xl/workbook.xml", wb_one),
        ("xl/_rels/workbook.xml.rels", wb_rels_one),
        ("xl/worksheets/sheet1.xml", s_formula),
    ]);

    let csv_one = glassbox_inspect::csv_export::extract_csv_bytes(
        &single_xlsx,
        "rev.xlsx",
        &glassbox_inspect::reports::NativeSelection::All,
    )
    .unwrap();
    assert_eq!(csv_one.sheets.len(), 1);
    assert_eq!(csv_one.sheets[0].name, "Revenue2026");
    assert!(
        csv_one.sheets[0]
            .csv
            .contains("=IF(A1>0,\"\"POS\"\",\"\"NEG\"\")"),
        "expected entity-decoded RFC4180 formula in CSV:\n{}",
        csv_one.sheets[0].csv
    );

    // Multi-sheet workbook where workbook.xml lists sheet2.xml ("FirstTab") before sheet1.xml ("SecondTab")
    let ct_two = br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>"#;
    let wb_two = br#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="FirstTab" sheetId="2" r:id="rId2"/><sheet name="SecondTab" sheetId="1" r:id="rId1"/></sheets></workbook>"#;
    let wb_rels_two = br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/></Relationships>"#;
    let s1 = br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>FromSheet1</t></is></c></row></sheetData></worksheet>"#;
    let s2 = br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>FromSheet2</t></is></c></row></sheetData></worksheet>"#;
    let multi_xlsx = build_zip(&[
        ("[Content_Types].xml", ct_two),
        ("_rels/.rels", rels),
        ("xl/workbook.xml", wb_two),
        ("xl/_rels/workbook.xml.rels", wb_rels_two),
        ("xl/worksheets/sheet1.xml", s1),
        ("xl/worksheets/sheet2.xml", s2),
    ]);
    let csv_two = glassbox_inspect::csv_export::extract_csv_bytes(
        &multi_xlsx,
        "ordered.xlsx",
        &glassbox_inspect::reports::NativeSelection::All,
    )
    .unwrap();
    assert_eq!(csv_two.sheets.len(), 2);
    assert_eq!(csv_two.sheets[0].name, "FirstTab");
    assert!(csv_two.sheets[0].csv.contains("FromSheet2"));
    assert_eq!(csv_two.sheets[1].name, "SecondTab");
    assert!(csv_two.sheets[1].csv.contains("FromSheet1"));
}

/// Verifies WP-3 Outlook RTF body decoding with `\u233\'e9` and literal UTF-8 bytes.
#[test]
fn wp3_outlook_rtf_unicode_escape_and_literal_utf8_decode_cleanly() {
    let utf16 = |s: &str| -> Vec<u8> { s.encode_utf16().flat_map(u16::to_le_bytes).collect() };
    let cursor = Cursor::new(Vec::new());
    let mut ole = cfb::CompoundFile::create(cursor).unwrap();
    ole.create_stream("/__properties_version1.0")
        .unwrap()
        .write_all(&[0u8; 32])
        .unwrap();
    ole.create_stream("/__substg1.0_0037001F")
        .unwrap()
        .write_all(&utf16("RTF Unicode Test"))
        .unwrap();
    let rtf_body = " Caf\\u233\\'e9 and naïve}".as_bytes();
    let lzfu = build_lzfu_rtf(rtf_body);
    ole.create_stream("/__substg1.0_10090102")
        .unwrap()
        .write_all(&lzfu)
        .unwrap();
    let msg_bytes = ole.into_inner().into_inner();

    let ext = extract_bytes(&msg_bytes, "unicode.msg", &ByteExtractOptions::default());
    assert_eq!(ext.report.status, OperationStatus::Complete);
    let md = ext.render_markdown_full(true, false);
    assert!(
        md.contains("Café"),
        "expected decoded \\u233\\'e9 in:\n{md}"
    );
    assert!(md.contains("naïve"), "expected literal UTF-8 in:\n{md}");
    assert!(
        !md.contains("Cafée"),
        "fallback char should be skipped:\n{md}"
    );
}

/// Verifies WP-4 Apple Numbers BID Decimal128 `19.99` formats exactly without float noise.
#[test]
fn wp4_numbers_bid_decimal128_formats_19_99_exact() {
    let mut doc = Vec::new();
    proto_bytes_field(1, &proto_ref(2), &mut doc);
    let mut sheet = Vec::new();
    proto_bytes_field(1, b"Prices", &mut sheet);
    proto_bytes_field(2, &proto_ref(10), &mut sheet);
    let mut table_info = Vec::new();
    proto_bytes_field(2, &proto_ref(11), &mut table_info);

    let mut storage = Vec::new();
    let mut offsets = Vec::new();
    let dec = encode_decimal128(1999, -2); // exact 19.99
    let cell = build_v5_cell(2, 0x01, &dec);
    offsets.extend_from_slice(&0u16.to_le_bytes());
    storage.extend_from_slice(&cell);
    let mut row_info = Vec::new();
    proto_varint_field(1, 0, &mut row_info);
    proto_bytes_field(6, &storage, &mut row_info);
    proto_bytes_field(7, &offsets, &mut row_info);
    let mut tile = Vec::new();
    proto_bytes_field(5, &row_info, &mut tile);

    let mut tile_entry = Vec::new();
    proto_varint_field(1, 0, &mut tile_entry);
    proto_bytes_field(2, &proto_ref(12), &mut tile_entry);
    let mut tile_storage = Vec::new();
    proto_bytes_field(1, &tile_entry, &mut tile_storage);
    proto_varint_field(2, 256, &mut tile_storage);
    let mut data_store = Vec::new();
    proto_bytes_field(3, &tile_storage, &mut data_store);
    let mut table_model = Vec::new();
    proto_bytes_field(4, &data_store, &mut table_model);
    proto_varint_field(6, 1, &mut table_model);
    proto_varint_field(7, 1, &mut table_model);

    let mut raw_iwa = Vec::new();
    encode_iwa_archive_segment(1, &[(1, doc)], &mut raw_iwa);
    encode_iwa_archive_segment(2, &[(2, sheet)], &mut raw_iwa);
    encode_iwa_archive_segment(10, &[(6000, table_info)], &mut raw_iwa);
    encode_iwa_archive_segment(11, &[(6001, table_model)], &mut raw_iwa);
    encode_iwa_archive_segment(12, &[(6002, tile)], &mut raw_iwa);
    let snappy_iwa = wrap_snappy_iwa(&raw_iwa);
    let numbers_zip = build_zip(&[("Index/Document.iwa", &snappy_iwa)]);

    let csv = glassbox_inspect::csv_export::extract_csv_bytes(
        &numbers_zip,
        "prices.numbers",
        &glassbox_inspect::reports::NativeSelection::All,
    )
    .unwrap();
    assert_eq!(csv.sheets[0].csv.trim(), "19.99");
    assert!(!csv.sheets[0].csv.contains("19.990000000000002"));
}

/// Verifies WP-7 edge cases: STEP/IFC >64 KiB UTF-8 header boundary, DBF zero-date and
/// missing terminator, WebVTT voice/ASS/double-entity/empty-cue parity, geospatial OCR
/// readiness, `.gpkg` and `.dot` inspection, and malformed binary fail-closed handling.
#[test]
fn wp7_step_utf8_dbf_vtt_geospatial_gpkg_dot_and_malformed_inputs() {
    // 1. STEP/IFC >64 KiB UTF-8 multibyte header straddling byte 65536 does not panic
    let mut ifc = b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('".to_vec();
    let pad = 65_535usize.saturating_sub(ifc.len());
    ifc.extend(std::iter::repeat_n(b'a', pad));
    ifc.extend_from_slice("é".as_bytes()); // straddles byte 65536
    ifc.extend_from_slice(
        b"'),'2;1');\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCPROJECT('id');\nENDSEC;\nEND-ISO-10303-21;\n",
    );
    let rep_ifc = inspect_bytes(&ifc, "large.ifc", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_ifc.format.format_type, "3d_cad");

    // 2. DBF [0,0,0] zero-date succeeds; missing 0x0D terminator fails cleanly
    let mut dbf_zero = build_minimal_dbf(&["ID"], 1);
    dbf_zero[1] = 0;
    dbf_zero[2] = 0;
    dbf_zero[3] = 0;
    let rep_dbf_ok =
        inspect_bytes(&dbf_zero, "zerodate.dbf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(rep_dbf_ok.format.format_type, "spreadsheets");
    assert_eq!(rep_dbf_ok.structure.counts.get("records"), Some(&1));

    let mut dbf_bad = build_minimal_dbf(&["ID"], 1);
    let term_idx = 32 + 32;
    dbf_bad[term_idx] = 0x00; // corrupt 0x0D header terminator
    let rep_dbf_bad =
        inspect_bytes(&dbf_bad, "bad.dbf", &ByteInspectOptions::default()).to_v3(false);
    assert!(
        rep_dbf_bad.status != OperationStatus::Complete
            || !rep_dbf_bad.structure.counts.contains_key("records"),
        "corrupted DBF terminator should not report valid records: {rep_dbf_bad:?}"
    );

    // 3. WebVTT `<v Jane Doe>`, `{\an8}` stripping, `&amp;lt;tag&amp;gt;`, and empty cue parity
    let vtt = b"WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n{\\an8}<v Jane Doe>Hello &amp;lt;tag&amp;gt;</v>\n\n00:00:03.000 --> 00:00:04.000\n   \n";
    let vtt_ins = inspect_bytes(vtt, "talk.vtt", &ByteInspectOptions::default()).to_v3(false);
    let vtt_ext = extract_bytes(vtt, "talk.vtt", &ByteExtractOptions::default());
    assert_eq!(
        vtt_ins.structure.counts.get("time_intervals").copied(),
        Some(vtt_ext.report.content.units.len() as u64),
        "inspect and extract cue counts must match for empty cues"
    );
    let vtt_md = vtt_ext.render_markdown_full(true, false);
    assert!(
        vtt_md.contains("Jane Doe: Hello &lt;tag&gt;"),
        "vtt:\n{vtt_md}"
    );
    assert!(!vtt_md.contains("\\an8"), "ASS override leaked:\n{vtt_md}");

    // 4. Geospatial formats emit readiness.ocr == "not_needed"
    let shp_bytes = build_minimal_shp(1, 1);
    let shp_v3 = inspect_bytes(&shp_bytes, "pts.shp", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(shp_v3.format.format_type, "geospatial");
    assert_eq!(shp_v3.readiness.ocr, "not_needed");

    // 5. .gpkg (SQLite GeoPackage) inspects cleanly
    let mut gpkg = vec![0u8; 4096];
    gpkg[0..16].copy_from_slice(b"SQLite format 3\0");
    gpkg[16..18].copy_from_slice(&4096u16.to_be_bytes());
    gpkg[18] = 1;
    gpkg[19] = 1;
    gpkg[21] = 64;
    gpkg[22] = 32;
    gpkg[23] = 32;
    gpkg[68..72].copy_from_slice(b"GPKG");
    let gpkg_v3 = inspect_bytes(&gpkg, "layers.gpkg", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(gpkg_v3.format.format_type, "geospatial");
    assert_eq!(gpkg_v3.readiness.ocr, "not_needed");

    // 6. .dot (Word template) inspects cleanly
    let mut fib = vec![0u8; 128];
    fib[0..2].copy_from_slice(&0xA5ECu16.to_le_bytes()); // wIdent
    fib[2..4].copy_from_slice(&0x00C1u16.to_le_bytes()); // nFib
    fib[10..12].copy_from_slice(&0x0001u16.to_le_bytes()); // fDot = 1
    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("/WordDocument")
        .unwrap()
        .write_all(&fib)
        .unwrap();
    let dot_bytes = ole.into_inner().into_inner();
    let dot_v3 =
        inspect_bytes(&dot_bytes, "letter.dot", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(dot_v3.format.format_type, "office_docs");

    // 7. Malformed / truncated binary inputs fail cleanly without panicking
    for (name, bytes) in [
        ("trunc.shp", &b"\x00\x00\x27\x0A\x00\x00"[..]),
        ("trunc.dbf", &b"\x03\x7E\x0C"[..]),
        ("trunc.msg", &b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"[..]),
        ("trunc.numbers", &b"PK\x03\x04\x14\x00"[..]),
        ("trunc.wpd", &b"\xFFWPC\x10\x00"[..]),
    ] {
        let _ = inspect_bytes(bytes, name, &ByteInspectOptions::default()).to_v3(false);
        let _ = extract_bytes(bytes, name, &ByteExtractOptions::default());
    }
}
