// Module: glassbox-inspect metadata-only behavior tests.
// File: metadata_only.rs.
// Responsibility: Prove family coverage, streamed identity, content isolation, thumbnails, and legacy adapter separation.

use glassbox_inspect::legacy_office::{
    EncryptionState, OleDocumentKind, SheetKind, SheetVisibility, inspect_ole_bytes,
    parse_biff8_workbook_directory, parse_xlsb_workbook_directory,
};
use glassbox_inspect::reports::{
    EncryptionStatus, InspectOptions, NativeUnit, OperationStatus, ReportKind, SupportStatus,
    ThumbnailOptions,
};
use glassbox_inspect::{extract_transitional, inspect};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

/// Returns the repository fixture directory without accessing external data.
///
/// Accepts no parameters. Returns the checked-in fixture path. No I/O or failure
/// states occur until a caller opens one of the fixtures.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Creates an isolated ignored directory for generated test inputs and artifacts.
///
/// Accepts no parameters. Returns a unique target-directory path. Directory
/// creation failures panic with the path; no production or source data is touched.
fn scratch() -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/settling-in-tests")
        .join(format!("metadata-only-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// Writes one generated fixture below the test-owned target directory.
///
/// Accepts a directory, file name, and bytes. Returns the written path. Open/write
/// failures panic; the helper never writes into the checked-in fixture directory.
fn fixture(directory: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Creates a minimal ZIP-family fixture with caller-selected entry names and bytes.
///
/// Accepts a directory, file name, and entries. Returns the finished archive path.
/// ZIP creation, entry writing, and finalization failures panic; entries are test
/// metadata fixtures rather than private source documents.
fn zip_fixture(directory: &Path, name: &str, entries: &[(&str, &[u8])]) -> PathBuf {
    let path = directory.join(name);
    let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for (name, bytes) in entries {
        writer
            .start_file(*name, zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// Builds a valid minimal Compact-Thrift Parquet file with two primitive columns (`id`, `name`).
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

/// Recursively rejects legacy content fields anywhere in a serialized v2 report.
///
/// Accepts a JSON value. Returns unit when no body/content/row/OCR-output fields
/// exist. Numeric/null `"rows"` count metadata inside `shape` is permitted per
/// ADR-001, while array/object `"rows"` payloads and all other content keys
/// remain strictly forbidden.
fn assert_no_content_fields(value: &Value) {
    assert_no_content_fields_inner(value, false);
}

/// Recursive helper for [`assert_no_content_fields`] tracking whether we are inside `shape`.
///
/// Accepts a JSON value and `in_shape` flag. Panics on any forbidden content key.
fn assert_no_content_fields_inner(value: &Value, in_shape: bool) {
    const FORBIDDEN: &[&str] = &[
        "text",
        "content",
        "markdown",
        "rows",
        "cells",
        "ocr_text",
        "sample_values",
        "preview",
    ];
    match value {
        Value::Object(object) => {
            for (key, child) in object {
                if key == "rows" && in_shape && (child.is_number() || child.is_null()) {
                    continue;
                }
                assert!(
                    !FORBIDDEN.contains(&key.as_str()),
                    "forbidden content key: {key}"
                );
                assert_no_content_fields_inner(child, in_shape || key == "shape");
            }
        }
        Value::Array(values) => {
            for item in values {
                assert_no_content_fields_inner(item, in_shape);
            }
        }
        _ => {}
    }
}

/// Checks the legacy v2 metadata-wrapper envelope, streamed digest, and content-free serialization.
///
/// Accepts an input path and report. Returns the serialized JSON for further
/// family-specific assertions. Mismatched schema, kind, digest, byte count, or
/// forbidden body fields panic with the source path.
fn assert_common(path: &Path, report: &glassbox_inspect::reports::MetadataReport) -> Value {
    assert_eq!(
        report.schema_version,
        glassbox_inspect::reports::LEGACY_REPORT_SCHEMA_VERSION,
        "{}",
        path.display()
    );
    assert_eq!(report.kind, ReportKind::Inspect, "{}", path.display());
    assert_ne!(
        report.metadata.status,
        OperationStatus::Failed,
        "{}: {report:#?}",
        path.display()
    );
    let bytes = std::fs::read(path).unwrap();
    let expected = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        report.metadata.digest.digest.as_deref(),
        Some(expected.as_str())
    );
    assert_eq!(
        report.metadata.digest.bytes_hashed.value,
        Some(bytes.len() as u64)
    );
    assert_eq!(report.metadata.digest.bytes_hashed.unit, NativeUnit::Byte);
    let value = serde_json::to_value(report).unwrap();
    assert_no_content_fields(&value);
    value
}

/// Exercises every supported metadata family with body sentinels where practical.
///
/// Accepts no parameters. Returns unit after checking reports and summary strings.
/// Missing fixtures, reader failures, sentinel leakage, or content fields panic.
#[test]
fn supported_families_publish_structure_without_body_values() {
    let directory = scratch();
    let sentinel = "SENTINEL_BODY_VALUE_6f27a9";
    let text = fixture(
        &directory,
        "body.txt",
        format!("first line\n{sentinel}\n").as_bytes(),
    );
    let csv = fixture(
        &directory,
        "table.csv",
        format!("name,value\nrow,{sentinel}\n").as_bytes(),
    );
    let json = fixture(
        &directory,
        "tree.json",
        format!("{{\"name\":\"{sentinel}\",\"nested\":{{\"count\":2}}}}").as_bytes(),
    );
    let xml = fixture(
        &directory,
        "tree.xml",
        format!("<root attribute=\"{sentinel}\"><child>{sentinel}</child></root>").as_bytes(),
    );
    let parquet = fixture(&directory, "identity.parquet", &valid_parquet_bytes());
    let pages = zip_fixture(
        &directory,
        "sample.pages",
        &[(
            "QuickLook/Preview.png",
            &std::fs::read(fixtures().join("image.png")).unwrap(),
        )],
    );

    let mut inputs = vec![
        fixtures().join("native.pdf"),
        fixtures().join("notes.docx"),
        fixtures().join("deck.pptx"),
        fixtures().join("grid.xlsx"),
        fixtures().join("notes.odt"),
        fixtures().join("deck.odp"),
        fixtures().join("grid.ods"),
        fixtures().join("native.epub"),
        fixtures().join("native.mobi"),
        fixtures().join("listing.zip"),
        fixtures().join("pages.cbz"),
        fixtures().join("pages4.cbr"),
        fixtures().join("image.png"),
        fixtures().join("single.djvu"),
        text.clone(),
        csv.clone(),
        json.clone(),
        xml.clone(),
        parquet,
        pages,
    ];
    let xlsm = fixture(
        &directory,
        "workbook.xlsm",
        &std::fs::read(fixtures().join("grid.xlsx")).unwrap(),
    );
    inputs.push(xlsm);

    for path in inputs {
        let report = inspect(&path, &InspectOptions::default());
        assert_common(&path, &report);
        let summary = glassbox_inspect::metadata::summary(&report);
        assert!(
            summary.contains("- Schema: 3"),
            "{} summary missing v3 schema marker: {summary}",
            path.display()
        );
        assert!(
            !summary.contains(sentinel),
            "{} leaked its body sentinel",
            path.display()
        );
        let plain = glassbox_inspect::metadata::summary_text(&report, false);
        assert!(
            plain.contains("Schema: 3\n"),
            "{} plain-text summary missing v3 schema marker: {plain}",
            path.display()
        );
        assert!(
            !plain.contains(sentinel),
            "{} plain-text summary leaked its body sentinel",
            path.display()
        );
        assert!(!serde_json::to_string(&report).unwrap().contains(sentinel));
    }

    // Literal filename suffix is preserved on misnamed files and family aliases.
    let xlsm_path = directory.join("workbook.xlsm");
    let xlsm_report = inspect(&xlsm_path, &InspectOptions::default());
    assert_eq!(xlsm_report.metadata.format.extension, "xlsm");
    assert!(!xlsm_report.metadata.format.disagreement);

    let misnamed = fixture(
        &directory,
        "report.pdf",
        &std::fs::read(fixtures().join("notes.docx")).unwrap(),
    );
    let misnamed_report = inspect(&misnamed, &InspectOptions::default());
    assert_eq!(misnamed_report.metadata.format.extension, "pdf");
    assert!(misnamed_report.metadata.format.disagreement);
    assert_eq!(misnamed_report.metadata.format.bucket, "Office Docs");
}

/// Verifies generated JSON, XML, CSV, and plain-text schema/count metadata.
///
/// Accepts no parameters. Returns unit after checking native units and identifiers.
/// Missing identifiers, incorrect counts, or retained scalar/cell/text values panic.
#[test]
fn structured_readers_expose_names_and_counts_not_values() {
    let directory = scratch();
    let sentinel = "SENTINEL_BODY_VALUE_91c2";
    let json = fixture(
        &directory,
        "tree.json",
        format!("{{\"account_id\":\"{sentinel}\",\"items\":[1,true,null]}}").as_bytes(),
    );
    let report = inspect(&json, &InspectOptions::default());
    assert_common(&json, &report);
    assert!(
        report
            .metadata
            .counts
            .iter()
            .any(|count| count.unit == NativeUnit::JsonScalar && count.value == Some(4))
    );
    assert!(
        report
            .metadata
            .schema_identifiers
            .iter()
            .any(|identifier| identifier.name.contains("account_id"))
    );

    let xml = fixture(
        &directory,
        "tree.xml",
        format!("<root><item code=\"{sentinel}\">{sentinel}</item><item/></root>").as_bytes(),
    );
    let report = inspect(&xml, &InspectOptions::default());
    assert_common(&xml, &report);
    assert!(
        report
            .metadata
            .counts
            .iter()
            .any(|count| count.unit == NativeUnit::XmlElement && count.value == Some(3))
    );
    assert!(
        report
            .metadata
            .schema_identifiers
            .iter()
            .any(|identifier| identifier.name == "/root/item")
    );

    let csv = fixture(
        &directory,
        "table.tsv",
        format!("account_id\tvalue\n1\t{sentinel}\n2\tother\n").as_bytes(),
    );
    let report = inspect(&csv, &InspectOptions::default());
    assert_common(&csv, &report);
    assert!(
        report
            .metadata
            .counts
            .iter()
            .any(|count| count.unit == NativeUnit::DatasetRow && count.value == Some(2))
    );
    assert!(
        report
            .metadata
            .schema_identifiers
            .iter()
            .any(|identifier| identifier.name == "account_id")
    );

    let text = fixture(
        &directory,
        "body.txt",
        format!("one\n{sentinel}\nthree").as_bytes(),
    );
    let report = inspect(&text, &InspectOptions::default());
    assert_common(&text, &report);
    assert!(
        report
            .metadata
            .counts
            .iter()
            .any(|count| count.unit == NativeUnit::LogicalLine && count.value == Some(3))
    );
}

/// Verifies PDF security and pure-Rust page geometry signals without text inference (ADR-003).
///
/// Accepts no parameters. Returns unit after inspecting the native PDF fixture.
/// Missing page geometry or strengthened text/OCR assessments panic.
#[test]
fn pdf_signals_use_native_geometry_and_bounded_object_kinds() {
    let path = fixtures().join("native.pdf");
    let report = inspect(&path, &InspectOptions::default());
    assert_common(&path, &report);
    assert!(report.metadata.pdf.is_some());
    assert_eq!(report.metadata.native_page_signals.len(), 2);
    let page = &report.metadata.native_page_signals[0];
    assert_eq!(page.width_points, Some(600.0));
    assert_eq!(page.height_points, Some(800.0));
    assert_eq!(
        page.text_layer,
        glassbox_inspect::reports::TextLayerStatus::Unknown
    );
    assert_eq!(
        page.ocr_recommended,
        glassbox_inspect::reports::OcrRecommendation::Unknown
    );
    // Pure-Rust structural metadata inspection does not enumerate PDFium page objects.
    assert!(page.object_counts.is_empty());
}

/// Verifies DjVu and Parquet remain explicit identification-only boundaries.
///
/// Accepts no parameters. Returns unit after checking support and operation status.
/// Accidental extraction support, content fields, or a successful body parse panic.
#[test]
fn identification_only_formats_do_not_gain_extraction_support() {
    for path in [fixtures().join("single.djvu"), {
        let directory = scratch();
        fixture(&directory, "identity.parquet", &valid_parquet_bytes())
    }] {
        let report = inspect(&path, &InspectOptions::default());
        assert_common(&path, &report);
        assert_eq!(
            report.metadata.extraction_support,
            SupportStatus::IdentificationOnly
        );
        assert_eq!(report.metadata.status, OperationStatus::Complete);
    }
}

/// Verifies corrupt input retains identity/digest evidence and a qualified failure.
///
/// Accepts no parameters. Returns unit after inspecting a malformed PDF fixture.
/// Missing diagnostics, fabricated content, or a trusted successful status panic.
#[test]
fn corrupt_pdf_is_failed_without_legacy_content_fields() {
    let path = fixtures().join("broken.pdf");
    let report = inspect(&path, &InspectOptions::default());
    let value = serde_json::to_value(&report).unwrap();
    assert_no_content_fields(&value);
    assert_eq!(report.metadata.status, OperationStatus::Failed);
    assert!(report.metadata.digest.digest.is_some());
    assert!(!report.metadata.diagnostics.is_empty());
}

/// Verifies raster thumbnails are created only by explicit options and respect the edge cap,
/// while valid PDF thumbnail requests return `pdf_thumbnail_unsupported` without writing (ADR-003).
///
/// Accepts no parameters. Returns unit after default and explicit raster/PDF inspections.
/// Default rendering, missing raster artifacts, invalid dimensions, PDF thumbnail writes,
/// or sentinel content panic.
#[test]
fn thumbnail_is_explicit_bounded_and_content_free() {
    // 1. Raster thumbnail is opt-in, bounded to `max_edge`, and content-free.
    let image_path = fixtures().join("image.png");
    let ordinary_img = inspect(&image_path, &InspectOptions::default());
    assert!(ordinary_img.metadata.artifacts.is_empty());
    let directory = scratch();
    let raster_thumb = directory.join("raster-thumb.png");
    let img_report = inspect(
        &image_path,
        &InspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: raster_thumb.clone(),
                max_edge: 64,
            }),
            ..InspectOptions::default()
        },
    );
    assert_common(&image_path, &img_report);
    assert_eq!(img_report.metadata.status, OperationStatus::Complete);
    assert_eq!(img_report.metadata.artifacts.len(), 1);
    let artifact = &img_report.metadata.artifacts[0];
    assert_eq!(artifact.path, raster_thumb);
    assert!(artifact.width.unwrap() <= 64 && artifact.height.unwrap() <= 64);
    assert!(std::fs::metadata(&raster_thumb).unwrap().len() > 0);

    // 2. Valid PDF thumbnail request emits `pdf_thumbnail_unsupported`, stays partial, and never writes.
    let pdf_path = fixtures().join("native.pdf");
    let ordinary_pdf = inspect(&pdf_path, &InspectOptions::default());
    assert!(ordinary_pdf.metadata.artifacts.is_empty());
    let pdf_thumb = directory.join("first-page.png");
    let pdf_report = inspect(
        &pdf_path,
        &InspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: pdf_thumb.clone(),
                max_edge: 64,
            }),
            ..InspectOptions::default()
        },
    );
    assert_common(&pdf_path, &pdf_report);
    assert_eq!(pdf_report.metadata.status, OperationStatus::Partial);
    assert!(pdf_report.metadata.artifacts.is_empty());
    assert!(!pdf_thumb.exists());
    assert!(
        pdf_report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "pdf_thumbnail_unsupported"),
        "{:?}",
        pdf_report.metadata.diagnostics
    );
}

/// Verifies explicit transitional extraction still returns the original body.
///
/// Accepts no parameters. Returns unit after extracting the plain-text fixture.
/// This guards migration coverage: content assertions moved to the named adapter,
/// while `inspect` remains metadata-only and never supplies this body field.
#[test]
fn transitional_adapter_retains_legacy_content_behavior() {
    let path = fixtures().join("hello.txt");
    let report = extract_transitional(&path, &glassbox_inspect::InspectOptions::default());
    assert!(
        report
            .text
            .content
            .contains("small self-authored inspection fixture")
    );
    let metadata = inspect(&path, &InspectOptions::default());
    let value = serde_json::to_value(metadata).unwrap();
    assert_no_content_fields(&value);
}

/// Builds a minimal valid OLE2 compound file in memory with the supplied root streams.
///
/// Accepts `(name, payload)` pairs. Returns deterministic MS-CFB bytes. Panics on
/// unexpected in-memory I/O failure.
fn build_ole_bytes(streams: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    for (name, payload) in streams {
        ole.create_stream(name).unwrap().write_all(payload).unwrap();
    }
    ole.into_inner().into_inner()
}

/// Packs one BIFF8 record (`<HH` header + payload).
///
/// Accepts the 16-bit record ID and payload bytes. Returns the framed BIFF8 record.
fn biff8_rec(rec_type: u16, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&rec_type.to_le_bytes());
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// Packs one MS-XLSB record with variable-length ID and 7-bit payload size.
///
/// Accepts the record ID and payload bytes. Returns the framed BIFF12 record.
fn xlsb_rec(rec_id: u16, payload: &[u8]) -> Vec<u8> {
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

/// Encodes an MS-XLSB `XLWideString` (`u32 cch` + UTF-16LE code units).
///
/// Accepts a Rust `&str`. Returns the encoded `XLWideString` byte vector.
fn xlsb_wstr(value: &str) -> Vec<u8> {
    let units: Vec<u16> = value.encode_utf16().collect();
    let mut out = (units.len() as u32).to_le_bytes().to_vec();
    for unit in units {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out
}

/// Builds a minimal OOXML ZIP package for Word, Presentation, or Spreadsheet variants.
///
/// Accepts destination `directory`, `filename`, `main_part`, exact OOXML `content_type`,
/// and `main_xml` payload. Returns the written fixture path.
fn write_ooxml_variant(
    directory: &Path,
    filename: &str,
    main_part: &str,
    content_type: &str,
    main_xml: &str,
) -> PathBuf {
    let content_types = format!(
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/><Override PartName="/{main_part}" ContentType="{content_type}"/></Types>"#
    );
    zip_fixture(
        directory,
        filename,
        &[
            ("[Content_Types].xml", content_types.as_bytes()),
            (main_part, main_xml.as_bytes()),
        ],
    )
}

/// Builds a minimal ODF ZIP package with the requested `mimetype` and `<office:body>` XML.
///
/// Accepts destination `directory`, `filename`, exact ODF `mimetype`, and inner `body_xml`.
/// Returns the written fixture path.
fn write_odf_variant(directory: &Path, filename: &str, mimetype: &str, body_xml: &str) -> PathBuf {
    let content = format!(
        r#"<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"><office:body>{body_xml}</office:body></office:document-content>"#
    );
    zip_fixture(
        directory,
        filename,
        &[
            ("mimetype", mimetype.as_bytes()),
            ("content.xml", content.as_bytes()),
        ],
    )
}

/// Builds a synthetic BIFF8 `.xls` workbook with `BoundSheet8` entries, optional `FILEPASS`,
/// and an `SST` carrying a secret cell sentinel.
///
/// Accepts `(name, state, dt, wide_utf16)` sheet specs, optional `filepass_sentinel`, and
/// `cell_sentinel`. Returns valid OLE2 `.xls` bytes.
fn build_xls_fixture(
    sheets: &[(&str, u8, u8, bool)],
    filepass_sentinel: Option<&str>,
    cell_sentinel: &str,
) -> Vec<u8> {
    let bof_body = [0x00, 0x06, 0x05, 0x00, 0, 0, 0, 0];
    let mut wb = Vec::new();
    wb.extend(biff8_rec(0x0809, &bof_body));
    wb.extend(biff8_rec(0x0042, &1252u16.to_le_bytes()));
    if let Some(sentinel) = filepass_sentinel {
        let mut fp = vec![0x01, 0x00, 0x01, 0x00];
        fp.extend_from_slice(sentinel.as_bytes());
        wb.extend(biff8_rec(0x002F, &fp));
    }
    for &(name, state, dt, wide) in sheets {
        let mut bs = Vec::new();
        bs.extend_from_slice(&0u32.to_le_bytes()); // lbPlyPos
        bs.push(state & 0x03);
        bs.push(dt);
        if wide {
            let units: Vec<u16> = name.encode_utf16().collect();
            bs.push(units.len() as u8);
            bs.push(0x01);
            for unit in units {
                bs.extend_from_slice(&unit.to_le_bytes());
            }
        } else {
            bs.push(name.len() as u8);
            bs.push(0x00);
            bs.extend_from_slice(name.as_bytes());
        }
        wb.extend(biff8_rec(0x0085, &bs));
    }
    // Embed an SST record carrying a secret cell value that metadata inspection must never leak.
    let mut sst = Vec::new();
    sst.extend_from_slice(&1u32.to_le_bytes());
    sst.extend_from_slice(&1u32.to_le_bytes());
    sst.extend_from_slice(&(cell_sentinel.len() as u16).to_le_bytes());
    sst.push(0x00);
    sst.extend_from_slice(cell_sentinel.as_bytes());
    wb.extend(biff8_rec(0x00FC, &sst));
    wb.extend(biff8_rec(0x000A, &[]));
    build_ole_bytes(&[("Workbook", &wb)])
}

/// Builds a synthetic `.xlsb` ZIP package with `BrtBundleSh` directory entries and a
/// secret cell sentinel inside `xl/worksheets/sheet1.bin`.
///
/// Accepts destination `directory`, `filename`, `(name, state, has_rel)` sheet specs, and
/// `cell_sentinel`. Returns the written fixture path.
fn write_xlsb_fixture(
    directory: &Path,
    filename: &str,
    sheets: &[(&str, u32, bool)],
    cell_sentinel: &str,
) -> PathBuf {
    let mut wb = Vec::new();
    wb.extend(xlsb_rec(153, &0u32.to_le_bytes())); // BrtWbProp
    for (idx, &(name, state, has_rel)) in sheets.iter().enumerate() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&state.to_le_bytes());
        payload.extend_from_slice(&((idx + 1) as u32).to_le_bytes());
        if has_rel {
            payload.extend(xlsb_wstr(&format!("rId{}", idx + 1)));
        } else {
            payload.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        }
        payload.extend(xlsb_wstr(name));
        wb.extend(xlsb_rec(0x009C, &payload));
    }
    let ct = concat!(
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="bin" ContentType="application/octet-stream"/>"#,
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
        r#"</Types>"#,
    );
    let mut sheet_bin = Vec::new();
    sheet_bin.extend(xlsb_rec(6, &xlsb_wstr(cell_sentinel)));
    zip_fixture(
        directory,
        filename,
        &[
            ("[Content_Types].xml", ct.as_bytes()),
            ("xl/workbook.bin", &wb),
            ("xl/worksheets/sheet1.bin", &sheet_bin),
        ],
    )
}

/// Builds a synthetic Word `.doc` OLE2 container with optional `fEncrypted` bit and prose sentinel.
///
/// Accepts `encrypted` flag and `sentinel` prose string embedded after the FIB header.
/// Returns valid OLE2 `.doc` bytes.
fn build_doc_fixture(encrypted: bool, sentinel: &str) -> Vec<u8> {
    let mut word_doc = vec![0u8; 0x0400 + sentinel.len() + 16];
    word_doc[0..2].copy_from_slice(&0xA5ECu16.to_le_bytes()); // wIdent
    word_doc[2..4].copy_from_slice(&0x00C1u16.to_le_bytes()); // nFib
    let flags: u16 = 0x0200 | if encrypted { 0x0100 } else { 0x0000 };
    word_doc[0x0A..0x0C].copy_from_slice(&flags.to_le_bytes());
    word_doc[0x0400..0x0400 + sentinel.len()].copy_from_slice(sentinel.as_bytes());
    build_ole_bytes(&[("WordDocument", &word_doc), ("1Table", &[0u8; 64])])
}

/// Builds a synthetic PowerPoint `.ppt`/`.pps`/`.pot` OLE2 container with configurable `Current User`.
///
/// Accepts optional `current_user_token` (`Some(0xE391C05F)` clear, `Some(0xF3D1C4DF)` encrypted,
/// `None` to omit `Current User`) and a `sentinel` string inside `PowerPoint Document`.
/// Returns valid OLE2 bytes.
fn build_ppt_fixture(current_user_token: Option<u32>, sentinel: &str) -> Vec<u8> {
    let mut streams: Vec<(&str, Vec<u8>)> =
        vec![("PowerPoint Document", sentinel.as_bytes().to_vec())];
    if let Some(token) = current_user_token {
        let mut cu = vec![0u8; 28];
        cu[12..16].copy_from_slice(&token.to_le_bytes());
        streams.push(("Current User", cu));
    }
    let refs: Vec<(&str, &[u8])> = streams.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    build_ole_bytes(&refs)
}

/// Verifies no sentinel string leaks into v2 JSON, v3 JSON, Markdown summary, or plain-text summary.
///
/// Accepts the inspection report and forbidden sentinel slices. Panics if any sentinel appears.
fn assert_no_sentinel_leak(report: &glassbox_inspect::reports::MetadataReport, sentinels: &[&str]) {
    let v2_json = serde_json::to_string(report).unwrap();
    let v3 = report.to_v3(true);
    let v3_json = serde_json::to_string(&v3).unwrap();
    let md = glassbox_inspect::metadata::summary(report);
    let txt = glassbox_inspect::metadata::summary_text(report, true);
    for sentinel in sentinels {
        assert!(!v2_json.contains(sentinel), "v2 JSON leaked {sentinel}");
        assert!(!v3_json.contains(sentinel), "v3 JSON leaked {sentinel}");
        assert!(!md.contains(sentinel), "Markdown summary leaked {sentinel}");
        assert!(!txt.contains(sentinel), "plain summary leaked {sentinel}");
    }
}

/// Verifies the complete G2 suffix-by-byte matrix (modern, macro, template, slideshow, binary, ODF,
/// RTF, EPUB, and PDF) reports exact canonical families, zero false extension mismatches,
/// `supported` extractability, `none` encryption, and zero prose/cell leakage.
///
/// Accepts no parameters. Panics if any advertised suffix disagrees on family, readiness, or privacy.
#[test]
fn g2_complete_suffix_by_byte_matrix_matches_without_false_mismatch_or_leaks() {
    let dir = scratch();
    let prose_sentinel = "SECRET_G2_PROSE_SENTINEL_8842";
    let cell_sentinel = "SECRET_G2_CELL_SENTINEL_7719";

    let word_xml = format!(
        r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{prose_sentinel}</w:t></w:r></w:p></w:body></w:document>"#
    );
    let ppt_xml = format!(
        r#"<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst><p:note>{prose_sentinel}</p:note></p:presentation>"#
    );
    let xlsx_xml = r#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets><sheet name="Summary" sheetId="1"/></sheets></workbook>"#;
    let odt_body = format!(r#"<office:text><text:p>{prose_sentinel}</text:p></office:text>"#);
    let odp_body = format!(
        r#"<office:presentation><draw:page draw:name="p1"><text:p>{prose_sentinel}</text:p></draw:page></office:presentation>"#
    );
    let ods_body = format!(
        r#"<office:spreadsheet><table:table table:name="Summary"><table:table-row><table:table-cell office:value-type="string"><text:p>ColumnA</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="string"><text:p>{cell_sentinel}</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet>"#
    );

    let cases: Vec<(PathBuf, &str, &str)> = vec![
        // Word & reflowable (8 suffixes)
        (
            write_ooxml_variant(
                &dir,
                "sample.docx",
                "word/document.xml",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
                &word_xml,
            ),
            "office_docs",
            "docx",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.docm",
                "word/document.xml",
                "application/vnd.ms-word.document.macroEnabled.main+xml",
                &word_xml,
            ),
            "office_docs",
            "docm",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.dotx",
                "word/document.xml",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
                &word_xml,
            ),
            "office_docs",
            "dotx",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.dotm",
                "word/document.xml",
                "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
                &word_xml,
            ),
            "office_docs",
            "dotm",
        ),
        (
            write_odf_variant(
                &dir,
                "sample.odt",
                "application/vnd.oasis.opendocument.text",
                &odt_body,
            ),
            "office_docs",
            "odt",
        ),
        (
            write_odf_variant(
                &dir,
                "sample.ott",
                "application/vnd.oasis.opendocument.text-template",
                &odt_body,
            ),
            "office_docs",
            "ott",
        ),
        (
            fixture(
                &dir,
                "sample.doc",
                &build_doc_fixture(false, prose_sentinel),
            ),
            "office_docs",
            "doc",
        ),
        (
            fixture(
                &dir,
                "sample.rtf",
                format!("{{\\rtf1\\ansi {prose_sentinel}\\par}}").as_bytes(),
            ),
            "office_docs",
            "rtf",
        ),
        // Presentations (11 suffixes)
        (
            write_ooxml_variant(
                &dir,
                "sample.pptx",
                "ppt/presentation.xml",
                "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
                &ppt_xml,
            ),
            "presentations",
            "pptx",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.pptm",
                "ppt/presentation.xml",
                "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml",
                &ppt_xml,
            ),
            "presentations",
            "pptm",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.ppsx",
                "ppt/presentation.xml",
                "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
                &ppt_xml,
            ),
            "presentations",
            "ppsx",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.ppsm",
                "ppt/presentation.xml",
                "application/vnd.ms-powerpoint.slideshow.macroEnabled.main+xml",
                &ppt_xml,
            ),
            "presentations",
            "ppsm",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.potx",
                "ppt/presentation.xml",
                "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
                &ppt_xml,
            ),
            "presentations",
            "potx",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.potm",
                "ppt/presentation.xml",
                "application/vnd.ms-powerpoint.template.macroEnabled.main+xml",
                &ppt_xml,
            ),
            "presentations",
            "potm",
        ),
        (
            write_odf_variant(
                &dir,
                "sample.odp",
                "application/vnd.oasis.opendocument.presentation",
                &odp_body,
            ),
            "presentations",
            "odp",
        ),
        (
            write_odf_variant(
                &dir,
                "sample.otp",
                "application/vnd.oasis.opendocument.presentation-template",
                &odp_body,
            ),
            "presentations",
            "otp",
        ),
        (
            fixture(
                &dir,
                "sample.ppt",
                &build_ppt_fixture(Some(0xE391_C05F), prose_sentinel),
            ),
            "presentations",
            "ppt",
        ),
        (
            fixture(
                &dir,
                "sample.pps",
                &build_ppt_fixture(Some(0xE391_C05F), prose_sentinel),
            ),
            "presentations",
            "pps",
        ),
        (
            fixture(
                &dir,
                "sample.pot",
                &build_ppt_fixture(Some(0xE391_C05F), prose_sentinel),
            ),
            "presentations",
            "pot",
        ),
        // Workbooks (5 suffixes)
        (
            write_ooxml_variant(
                &dir,
                "sample.xlsx",
                "xl/workbook.xml",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
                xlsx_xml,
            ),
            "spreadsheets",
            "xlsx",
        ),
        (
            write_ooxml_variant(
                &dir,
                "sample.xlsm",
                "xl/workbook.xml",
                "application/vnd.ms-excel.sheet.macroEnabled.main+xml",
                xlsx_xml,
            ),
            "spreadsheets",
            "xlsm",
        ),
        (
            write_odf_variant(
                &dir,
                "sample.ods",
                "application/vnd.oasis.opendocument.spreadsheet",
                &ods_body,
            ),
            "spreadsheets",
            "ods",
        ),
        (
            fixture(
                &dir,
                "sample.xls",
                &build_xls_fixture(&[("Summary", 0, 0x00, false)], None, cell_sentinel),
            ),
            "spreadsheets",
            "xls",
        ),
        (
            write_xlsb_fixture(&dir, "sample.xlsb", &[("Summary", 0, true)], cell_sentinel),
            "spreadsheets",
            "xlsb",
        ),
        // Books & Pages controls
        (fixtures().join("native.epub"), "ebooks", "epub"),
        (fixtures().join("native.pdf"), "pdf", "pdf"),
    ];

    for (path, expected_type, expected_ext) in cases {
        let report = inspect(&path, &InspectOptions::default());
        assert_common(&path, &report);
        let v3 = report.to_v3(false);
        assert_eq!(
            v3.format.format_type,
            expected_type,
            "wrong format.type for {}",
            path.display()
        );
        assert_eq!(
            v3.format.extension.as_deref(),
            Some(expected_ext),
            "wrong literal extension for {}",
            path.display()
        );
        assert_eq!(
            v3.format.extension_mismatch, None,
            "false extension_mismatch on valid .{expected_ext}: {v3:#?}"
        );
        assert_eq!(
            v3.readiness.extractable, "supported",
            "expected supported readiness for .{expected_ext}: {v3:#?}"
        );
        assert_eq!(
            v3.readiness.encrypted, "none",
            "expected unencrypted readiness for .{expected_ext}: {v3:#?}"
        );
        assert_no_sentinel_leak(&report, &[prose_sentinel, cell_sentinel]);
    }
}

/// Verifies out-of-scope spreadsheet templates (`.xltx`, `.xltm`, `.ots`) never falsely gain
/// extraction support and never leak cell values.
///
/// Accepts no parameters. Panics if any spreadsheet template reports `supported` extractability.
#[test]
fn spreadsheet_templates_remain_outside_supported_extraction_scope() {
    let dir = scratch();
    let sentinel = "SECRET_TEMPLATE_CELL_SENTINEL";
    let wb_xml = r#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets><sheet name="Template" sheetId="1"/></sheets></workbook>"#;
    let ots_body = format!(
        r#"<office:spreadsheet><table:table table:name="Template"><table:table-row><table:table-cell office:value-type="string"><text:p>ColumnA</text:p></table:table-cell></table:table-row><table:table-row><table:table-cell office:value-type="string"><text:p>{sentinel}</text:p></table:table-cell></table:table-row></table:table></office:spreadsheet>"#
    );

    let xltx = write_ooxml_variant(
        &dir,
        "budget.xltx",
        "xl/workbook.xml",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.template.main+xml",
        wb_xml,
    );
    let xltm = write_ooxml_variant(
        &dir,
        "budget.xltm",
        "xl/workbook.xml",
        "application/vnd.ms-excel.template.macroEnabled.main+xml",
        wb_xml,
    );
    let ots = write_odf_variant(
        &dir,
        "budget.ots",
        "application/vnd.oasis.opendocument.spreadsheet-template",
        &ots_body,
    );

    for (path, ext) in [(xltx, "xltx"), (xltm, "xltm"), (ots, "ots")] {
        let report = inspect(&path, &InspectOptions::default());
        assert_common(&path, &report);
        let v3 = report.to_v3(false);
        assert_eq!(v3.format.extension.as_deref(), Some(ext));
        assert_eq!(v3.format.extension_mismatch, None);
        assert_eq!(
            report.metadata.extraction_support,
            SupportStatus::Unsupported,
            ".{ext} must stay outside supported extraction scope"
        );
        assert_eq!(v3.readiness.extractable, "unsupported");
        assert_no_sentinel_leak(&report, &[sentinel]);
    }
}

/// Verifies genuine extension mismatches (PNG named `.docx`, RTF named `.pdf`, generic ZIP
/// without OOXML/ODF markers named `.docx`, and OLE2 Word named `.pdf`) are preserved.
///
/// Accepts no parameters. Panics if any disguised input fails to flag `extension_mismatch: true`.
#[test]
fn genuine_extension_mismatches_are_preserved() {
    let dir = scratch();

    // 1. PNG bytes named `.docx`
    let png_as_docx = fixture(
        &dir,
        "mismatch_png.docx",
        &std::fs::read(fixtures().join("image.png")).unwrap(),
    );
    let png_v3 = inspect(&png_as_docx, &InspectOptions::default()).to_v3(false);
    assert_eq!(png_v3.format.format_type, "images");
    assert_eq!(png_v3.format.extension.as_deref(), Some("docx"));
    assert_eq!(png_v3.format.extension_mismatch, Some(true));

    // 2. RTF bytes named `.pdf` (including minimal `{\rtf` header without version digit)
    let rtf_as_pdf = fixture(&dir, "mismatch_rtf.pdf", b"{\\rtf\\ansi Secret prose}");
    let rtf_report = inspect(&rtf_as_pdf, &InspectOptions::default());
    let rtf_v3 = rtf_report.to_v3(false);
    assert_eq!(rtf_v3.format.format_type, "office_docs");
    assert_eq!(rtf_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(rtf_v3.format.extension_mismatch, Some(true));
    assert_no_sentinel_leak(&rtf_report, &["Secret prose"]);

    // 3. Generic ZIP without valid OOXML/ODF markers named `.docx`
    let zip_as_docx = zip_fixture(&dir, "plain_zip.docx", &[("readme.txt", b"just text")]);
    let zip_v3 = inspect(&zip_as_docx, &InspectOptions::default()).to_v3(false);
    assert_eq!(zip_v3.format.format_type, "archives");
    assert_eq!(zip_v3.format.extension.as_deref(), Some("docx"));
    assert_eq!(zip_v3.format.extension_mismatch, Some(true));
    assert_eq!(zip_v3.readiness.extractable, "identification_only");

    // 4. OLE2 WordDocument bytes named `.pdf`
    let doc_as_pdf = fixture(
        &dir,
        "word_as.pdf",
        &build_doc_fixture(false, "HIDDEN_BODY"),
    );
    let doc_report = inspect(&doc_as_pdf, &InspectOptions::default());
    let doc_v3 = doc_report.to_v3(false);
    assert_eq!(doc_v3.format.format_type, "office_docs");
    assert_eq!(doc_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(doc_v3.format.extension_mismatch, Some(true));
    assert_no_sentinel_leak(&doc_report, &["HIDDEN_BODY"]);
}

/// Verifies all four encryption cases (`EncryptedPackage`, BIFF8 `FILEPASS`, Word FIB
/// `fEncrypted`, and unknown encryption) report accurate `readiness.encrypted`, preserve
/// format capability in `readiness.extractable`, and leak zero sentinels or prose.
///
/// Accepts no parameters. Panics on wrong encryption/extractability status or any sentinel leak.
#[test]
fn encryption_matrix_preserves_capability_and_leaks_zero_sentinels() {
    let dir = scratch();
    let ooxml_sentinel = "SECRET_OOXML_SENTINEL";
    let xls_sentinel = "SECRET_XLS_SENTINEL";
    let word_sentinel = "SECRET_WORD_SENTINEL";
    let cell_sentinel = "SECRET_LOCKED_CELL_VALUE";

    // 1. OOXML EncryptedPackage preserving suffix family (.docx, .pptx, .xlsx)
    let enc_pkg_bytes = build_ole_bytes(&[
        ("EncryptionInfo", &[4, 0, 4, 0, 0x40, 0, 0, 0]),
        (
            "EncryptedPackage",
            format!("PAYLOAD:{ooxml_sentinel}").as_bytes(),
        ),
    ]);
    for (name, expected_family) in [
        ("locked.docx", "office_docs"),
        ("locked.pptx", "presentations"),
        ("locked.xlsx", "spreadsheets"),
    ] {
        let path = fixture(&dir, name, &enc_pkg_bytes);
        let report = inspect(&path, &InspectOptions::default());
        assert_common(&path, &report);
        let v3 = report.to_v3(false);
        assert_eq!(v3.format.format_type, expected_family);
        assert_eq!(v3.format.extension_mismatch, None);
        assert_eq!(
            report.metadata.encryption,
            EncryptionStatus::EncryptedInaccessible
        );
        assert_eq!(v3.readiness.encrypted, "locked");
        assert_eq!(v3.readiness.extractable, "supported");
        assert_no_sentinel_leak(&report, &[ooxml_sentinel]);
    }

    // 2. BIFF8 FILEPASS .xls
    let enc_xls = fixture(
        &dir,
        "locked.xls",
        &build_xls_fixture(
            &[("LockedTab", 0, 0x00, false)],
            Some(xls_sentinel),
            cell_sentinel,
        ),
    );
    let xls_report = inspect(&enc_xls, &InspectOptions::default());
    assert_common(&enc_xls, &xls_report);
    let xls_v3 = xls_report.to_v3(false);
    assert_eq!(xls_v3.format.format_type, "spreadsheets");
    assert_eq!(xls_v3.format.extension_mismatch, None);
    assert_eq!(xls_v3.readiness.encrypted, "locked");
    assert_eq!(xls_v3.readiness.extractable, "supported");
    assert!(xls_v3.structure.shape.is_none());
    assert_no_sentinel_leak(&xls_report, &[xls_sentinel, cell_sentinel]);

    // 3. Word FIB fEncrypted .doc
    let enc_doc = fixture(&dir, "locked.doc", &build_doc_fixture(true, word_sentinel));
    let doc_report = inspect(&enc_doc, &InspectOptions::default());
    assert_common(&enc_doc, &doc_report);
    let doc_v3 = doc_report.to_v3(false);
    assert_eq!(doc_v3.format.format_type, "office_docs");
    assert_eq!(doc_v3.format.extension_mismatch, None);
    assert_eq!(doc_v3.readiness.encrypted, "locked");
    assert_eq!(doc_v3.readiness.extractable, "supported");
    assert_no_sentinel_leak(&doc_report, &[word_sentinel]);

    // 4. Unknown encryption cases (never falsely report "none")
    // 4a. Truncated Word FIB
    let unknown_doc = fixture(
        &dir,
        "unknown_fib.doc",
        &build_ole_bytes(&[("WordDocument", &[0xEC, 0xA5, 0x00])]),
    );
    let unk_doc_report = inspect(&unknown_doc, &InspectOptions::default());
    assert_common(&unknown_doc, &unk_doc_report);
    let unk_doc_v3 = unk_doc_report.to_v3(false);
    assert_eq!(unk_doc_v3.format.format_type, "office_docs");
    assert_eq!(unk_doc_v3.readiness.encrypted, "unknown");
    assert_eq!(unk_doc_v3.readiness.extractable, "supported");

    // 4b. PowerPoint missing `Current User`
    let unknown_ppt = fixture(
        &dir,
        "unknown_cu.ppt",
        &build_ppt_fixture(None, word_sentinel),
    );
    let unk_ppt_report = inspect(&unknown_ppt, &InspectOptions::default());
    assert_common(&unknown_ppt, &unk_ppt_report);
    let unk_ppt_v3 = unk_ppt_report.to_v3(false);
    assert_eq!(unk_ppt_v3.format.format_type, "presentations");
    assert_eq!(unk_ppt_v3.readiness.encrypted, "unknown");
    assert_eq!(unk_ppt_v3.readiness.extractable, "supported");
    assert_no_sentinel_leak(&unk_ppt_report, &[word_sentinel]);

    // 4c. Unrecognized OLE2 streams
    let unknown_ole = fixture(
        &dir,
        "opaque.bin",
        &build_ole_bytes(&[("OpaqueControl", b"opaque-header")]),
    );
    let unk_ole_report = inspect(&unknown_ole, &InspectOptions::default());
    assert_common(&unknown_ole, &unk_ole_report);
    let unk_ole_v3 = unk_ole_report.to_v3(false);
    assert_eq!(unk_ole_v3.readiness.encrypted, "unknown");
    assert_ne!(unk_ole_v3.readiness.encrypted, "none");
}

/// Verifies XLS (`BoundSheet8`) and XLSB (`BrtBundleSh`) sheet directories preserve original
/// 1-based positions, visibility, sheet kinds, and permitted names while deferring legacy
/// `ShapeProfile::MultiTable` and leaking zero cell values.
///
/// Accepts no parameters. Panics on ordering, visibility, kind, MultiTable, or privacy errors.
#[test]
fn xls_and_xlsb_directories_preserve_order_and_defer_legacy_multitable() {
    let dir = scratch();
    let xls_cell_sentinel = "SECRET_BIFF_CELL_9021";
    let xlsb_cell_sentinel = "SECRET_XLSB_CELL_4108";

    // Multi-sheet BIFF8 XLS: visible, hidden UTF-16LE, veryHidden chart, visible macro, visible worksheet.
    let xls_bytes = build_xls_fixture(
        &[
            ("Summary", 0, 0x00, false),
            ("Données", 1, 0x00, true),
            ("ChartTab", 2, 0x02, false),
            ("MacroTab", 0, 0x01, false),
            ("Metrics", 0, 0x00, false),
        ],
        None,
        xls_cell_sentinel,
    );
    let ole_info = inspect_ole_bytes(&xls_bytes).unwrap();
    assert_eq!(ole_info.kind, OleDocumentKind::ExcelXls);
    assert_eq!(ole_info.encrypted, EncryptionState::None);
    let biff_dir = ole_info.sheet_directory.expect("BIFF sheet directory");
    assert_eq!(biff_dir.entries.len(), 5);
    assert_eq!(biff_dir.entries[0].index, 1);
    assert_eq!(biff_dir.entries[0].name, "Summary");
    assert_eq!(biff_dir.entries[0].visibility, SheetVisibility::Visible);
    assert_eq!(biff_dir.entries[0].kind, SheetKind::Worksheet);
    assert_eq!(biff_dir.entries[1].index, 2);
    assert_eq!(biff_dir.entries[1].name, "Données");
    assert_eq!(biff_dir.entries[1].visibility, SheetVisibility::Hidden);
    assert_eq!(biff_dir.entries[2].index, 3);
    assert_eq!(biff_dir.entries[2].name, "ChartTab");
    assert_eq!(biff_dir.entries[2].visibility, SheetVisibility::VeryHidden);
    assert_eq!(biff_dir.entries[2].kind, SheetKind::Chart);
    assert_eq!(biff_dir.entries[3].index, 4);
    assert_eq!(biff_dir.entries[3].kind, SheetKind::Macro);
    assert_eq!(biff_dir.entries[4].index, 5);
    assert_eq!(biff_dir.entries[4].name, "Metrics");

    let xls_path = fixture(&dir, "workbook_multi.xls", &xls_bytes);
    let xls_report = inspect(&xls_path, &InspectOptions::default());
    assert_common(&xls_path, &xls_report);
    let xls_v3 = xls_report.to_v3(false);
    assert_eq!(xls_v3.format.format_type, "spreadsheets");
    assert_eq!(xls_v3.readiness.extractable, "supported");
    assert_eq!(xls_v3.readiness.encrypted, "none");
    assert_eq!(xls_v3.structure.counts.get("sheets"), Some(&5));
    assert_eq!(
        xls_v3.structure.names.as_ref().map(|n| n.sheets.as_slice()),
        Some(
            &[
                "Summary".to_owned(),
                "Données".to_owned(),
                "ChartTab".to_owned(),
                "MacroTab".to_owned(),
                "Metrics".to_owned(),
            ][..]
        )
    );
    assert!(
        xls_v3.structure.shape.is_none(),
        "legacy XLS must defer ShapeProfile::MultiTable"
    );
    assert_no_sentinel_leak(&xls_report, &[xls_cell_sentinel]);

    // Direct BIFF8 parser check on truncated stream (no EOF -> Unknown encryption).
    let truncated_biff = biff8_rec(0x0809, &[0x00, 0x06, 0x05, 0x00, 0, 0, 0, 0]);
    let trunc_dir = parse_biff8_workbook_directory(&truncated_biff).unwrap();
    assert!(matches!(trunc_dir.encrypted, EncryptionState::Unknown(_)));

    // Multi-sheet XLSB: visible, hidden, veryHidden, visible.
    let xlsb_path = write_xlsb_fixture(
        &dir,
        "workbook_multi.xlsb",
        &[
            ("Summary", 0, true),
            ("HiddenData", 1, true),
            ("VeryHiddenData", 2, false),
            ("Details", 0, true),
        ],
        xlsb_cell_sentinel,
    );
    let xlsb_report = inspect(&xlsb_path, &InspectOptions::default());
    assert_common(&xlsb_path, &xlsb_report);
    let xlsb_v3 = xlsb_report.to_v3(false);
    assert_eq!(xlsb_v3.format.format_type, "spreadsheets");
    assert_eq!(xlsb_v3.format.extension_mismatch, None);
    assert_eq!(xlsb_v3.readiness.extractable, "supported");
    assert_eq!(xlsb_v3.readiness.encrypted, "none");
    assert_eq!(xlsb_v3.structure.counts.get("sheets"), Some(&4));
    assert_eq!(
        xlsb_v3
            .structure
            .names
            .as_ref()
            .map(|n| n.sheets.as_slice()),
        Some(
            &[
                "Summary".to_owned(),
                "HiddenData".to_owned(),
                "VeryHiddenData".to_owned(),
                "Details".to_owned(),
            ][..]
        )
    );
    assert!(
        xlsb_v3.structure.shape.is_none(),
        "legacy XLSB must defer ShapeProfile::MultiTable"
    );
    assert_no_sentinel_leak(&xlsb_report, &[xlsb_cell_sentinel]);

    // Direct XLSB parser check preserving original 1-based positions, visibility, and kind.
    let mut wb_bin = Vec::new();
    wb_bin.extend(xlsb_rec(153, &0u32.to_le_bytes()));
    let add_sh = |buf: &mut Vec<u8>, state: u32, id: u32, rid: Option<&str>, name: &str| {
        let mut p = Vec::new();
        p.extend_from_slice(&state.to_le_bytes());
        p.extend_from_slice(&id.to_le_bytes());
        match rid {
            Some(r) => p.extend(xlsb_wstr(r)),
            None => p.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()),
        }
        p.extend(xlsb_wstr(name));
        buf.extend(xlsb_rec(0x009C, &p));
    };
    add_sh(&mut wb_bin, 0, 1, Some("rId1"), "Summary");
    add_sh(&mut wb_bin, 1, 2, Some("rId2"), "HiddenData");
    add_sh(&mut wb_bin, 2, 3, None, "VeryHiddenData");
    add_sh(&mut wb_bin, 0, 4, Some("rId4"), "Details");
    let xlsb_dir = parse_xlsb_workbook_directory(&wb_bin).unwrap();
    assert_eq!(xlsb_dir.encrypted, EncryptionState::None);
    assert_eq!(xlsb_dir.entries.len(), 4);
    assert_eq!(xlsb_dir.entries[0].index, 1);
    assert_eq!(xlsb_dir.entries[0].visibility, SheetVisibility::Visible);
    assert_eq!(xlsb_dir.entries[1].index, 2);
    assert_eq!(xlsb_dir.entries[1].visibility, SheetVisibility::Hidden);
    assert_eq!(xlsb_dir.entries[2].index, 3);
    assert_eq!(xlsb_dir.entries[2].visibility, SheetVisibility::VeryHidden);
    assert_eq!(xlsb_dir.entries[2].kind, SheetKind::Unknown);
    assert_eq!(xlsb_dir.entries[3].index, 4);
    assert_eq!(xlsb_dir.entries[3].name, "Details");
}

/// AOE-05: Verifies a corrupt/undecodable `BoundSheet8` (XLS) or `BrtBundleSh` (XLSB) at
/// declaration #1 preserves ordinal 1 as unreadable and keeps `"SecondSheet"` at ordinal 2
/// during metadata-only inspection without leaking body sentinels.
///
/// Accepts no parameters. Panics if ordinals shift or the unreadable entry is dropped.
#[test]
fn aoe_05_undecodable_directory_entry_preserves_second_sheet_ordinal_in_metadata() {
    let dir = scratch();

    // 1. BIFF8 XLS: corrupt BoundSheet8 #1 + valid "SecondSheet" #2.
    let mut biff_stream = Vec::new();
    biff_stream.extend(biff8_rec(0x0809, &[0x00, 0x06, 0x05, 0x00, 0, 0, 0, 0]));
    biff_stream.extend(biff8_rec(0x0085, &[0x00, 0x00, 0x00])); // truncated BoundSheet8 #1
    let mut bs2 = vec![0, 0, 0, 0, 0x00, 0x00, 11, 0x00];
    bs2.extend_from_slice(b"SecondSheet");
    biff_stream.extend(biff8_rec(0x0085, &bs2));
    biff_stream.extend(biff8_rec(0x000A, &[]));

    let biff_dir = parse_biff8_workbook_directory(&biff_stream).unwrap();
    assert_eq!(biff_dir.entries.len(), 2);
    assert_eq!(biff_dir.entries[0].index, 1);
    assert!(biff_dir.entries[0].is_undecodable_placeholder());
    assert_eq!(biff_dir.entries[1].index, 2);
    assert_eq!(biff_dir.entries[1].name, "SecondSheet");

    let xls_path = fixture(
        &dir,
        "corrupt_first_sheet.xls",
        &build_ole_bytes(&[("Workbook", &biff_stream)]),
    );
    let xls_report = inspect(&xls_path, &InspectOptions::default());
    assert_common(&xls_path, &xls_report);
    let xls_v3 = xls_report.to_v3(false);
    assert_eq!(xls_v3.structure.counts.get("sheets"), Some(&2));
    assert_eq!(
        xls_v3.structure.names.as_ref().map(|n| n.sheets.as_slice()),
        Some(&["SecondSheet".to_owned()][..])
    );
    assert!(
        xls_report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "sheet_directory_entry_unreadable" && d.unit_index == Some(1))
    );

    // 2. BIFF12 XLSB: corrupt BrtBundleSh #1 + valid "SecondSheet" #2.
    let mut wb_bin = Vec::new();
    wb_bin.extend(xlsb_rec(153, &0u32.to_le_bytes()));
    wb_bin.extend(xlsb_rec(0x009C, &[0x00, 0x00, 0x00, 0x00])); // truncated BrtBundleSh #1
    let mut sh2 = Vec::new();
    sh2.extend_from_slice(&0u32.to_le_bytes());
    sh2.extend_from_slice(&2u32.to_le_bytes());
    sh2.extend(xlsb_wstr("rId2"));
    sh2.extend(xlsb_wstr("SecondSheet"));
    wb_bin.extend(xlsb_rec(0x009C, &sh2));

    let xlsb_dir = parse_xlsb_workbook_directory(&wb_bin).unwrap();
    assert_eq!(xlsb_dir.entries.len(), 2);
    assert_eq!(xlsb_dir.entries[0].index, 1);
    assert!(xlsb_dir.entries[0].is_undecodable_placeholder());
    assert_eq!(xlsb_dir.entries[1].index, 2);
    assert_eq!(xlsb_dir.entries[1].name, "SecondSheet");

    let ct_xml = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.bin"/></Relationships>"#;
    let xlsb_path = zip_fixture(
        &dir,
        "corrupt_first_sheet.xlsb",
        &[
            ("[Content_Types].xml", ct_xml),
            ("_rels/.rels", root_rels),
            ("xl/workbook.bin", &wb_bin),
        ],
    );
    let xlsb_report = inspect(&xlsb_path, &InspectOptions::default());
    assert_common(&xlsb_path, &xlsb_report);
    let xlsb_v3 = xlsb_report.to_v3(false);
    assert_eq!(xlsb_v3.structure.counts.get("sheets"), Some(&2));
    assert_eq!(
        xlsb_v3
            .structure
            .names
            .as_ref()
            .map(|n| n.sheets.as_slice()),
        Some(&["SecondSheet".to_owned()][..])
    );
    assert!(
        xlsb_report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "sheet_directory_entry_unreadable" && d.unit_index == Some(1))
    );
}

/// Audit Follow-up #4: Verifies uppercase/mixed-case XLSX/XLSM content types and non-default
/// XLSB workbook part path (`xl/custom_workbook.bin` via `_rels/.rels`) resolve canonically
/// during metadata-only inspection.
///
/// Accepts no parameters. Panics if readiness or canonical sheet names diverge.
#[test]
fn follow_up_4_metadata_resolves_mixed_case_ooxml_and_canonical_xlsb_part() {
    let dir = scratch();

    // Uppercase XLSX content type + custom workbook path via `_rels/.rels`.
    let xlsx_ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="APPLICATION/VND.OPENXMLFORMATS-OFFICEDOCUMENT.SPREADSHEETML.SHEET.MAIN+XML"/></Types>"#;
    let xlsx_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#;
    let xlsx_wb = br#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="CaseTest" sheetId="1" r:id="rId1"/></sheets></workbook>"#;
    let xlsx_path = zip_fixture(
        &dir,
        "mixed_case.xlsx",
        &[
            ("[Content_Types].xml", xlsx_ct),
            ("_rels/.rels", xlsx_rels),
            ("xl/workbook.xml", xlsx_wb),
        ],
    );
    let xlsx_v3 = inspect(&xlsx_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(xlsx_v3.readiness.extractable, "supported");
    assert_eq!(xlsx_v3.structure.counts.get("sheets"), Some(&1));
    assert_eq!(
        xlsx_v3
            .structure
            .names
            .as_ref()
            .map(|n| n.sheets.as_slice()),
        Some(&["CaseTest".to_owned()][..])
    );

    // Non-default XLSB workbook part (`xl/custom_workbook.bin`) winning over disagreeing decoy.
    let make_wb = |name: &str| {
        let mut wb = Vec::new();
        wb.extend(xlsb_rec(153, &0u32.to_le_bytes()));
        let mut p = Vec::new();
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend(xlsb_wstr("rId1"));
        p.extend(xlsb_wstr(name));
        wb.extend(xlsb_rec(0x009C, &p));
        wb
    };
    let custom_wb = make_wb("CanonicalTab");
    let decoy_wb = make_wb("DecoyTab");
    let xlsb_ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/decoy.bin" ContentType="APPLICATION/VND.MS-EXCEL.SHEET.BINARY.MACROENABLED.MAIN"/></Types>"#;
    let xlsb_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/custom_workbook.bin"/></Relationships>"#;
    let xlsb_path = zip_fixture(
        &dir,
        "custom_part.xlsb",
        &[
            ("[Content_Types].xml", xlsb_ct),
            ("_rels/.rels", xlsb_rels),
            ("xl/custom_workbook.bin", &custom_wb),
            ("xl/decoy.bin", &decoy_wb),
        ],
    );
    let xlsb_v3 = inspect(&xlsb_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(xlsb_v3.readiness.extractable, "supported");
    assert_eq!(xlsb_v3.structure.counts.get("sheets"), Some(&1));
    assert_eq!(
        xlsb_v3
            .structure
            .names
            .as_ref()
            .map(|n| n.sheets.as_slice()),
        Some(&["CanonicalTab".to_owned()][..])
    );
}
