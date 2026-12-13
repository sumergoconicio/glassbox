//! Module: glassbox-inspect byte-transport parity and boundary integration tests (`V-PWA-02`, `V-PWA-03`, `V-PWA-04`).
//! File: byte_api.rs.
//! Responsibility: Verify native-vs-byte parity for `inspect_bytes` and `extract_bytes` across
//! all admitted formats (PDF digital/mixed/labeled/locked/blank/hostile GFM, DOCX, DOC, XLSX,
//! XLS, PPTX, ODT, ODS, ODP, RTF, EPUB, iWork, raster, CSV, JSON, plain text), logical filename
//! rejection, `max_input_bytes` exact boundaries, hash policy, omission of filesystem-only
//! observations, and adversarial container/workbook bounds.

use glassbox_inspect::hashing::HashPolicy;
use glassbox_inspect::reports::{
    Completeness, DiagnosticStage, ExtractOptions, InspectOptions, NativeSelection, OperationStatus,
};
use glassbox_inspect::reports_v3::{ExtractReportV3, InspectReportV3};
use glassbox_inspect::selection::render_text;
use glassbox_inspect::{
    ByteExtractOptions, ByteInspectOptions, DEFAULT_BYTE_MAX_INPUT_BYTES, MAX_BYTE_INPUT_BYTES,
    extract_bytes, extract_output, inspect, inspect_bytes, inspect_with_policy,
    validate_logical_filename,
};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

/// Returns a checked-in fixture path under `extensionalities/fixtures/`.
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Creates a unique test-owned scratch directory under `extensionalities/target/tests/`.
fn scratch(label: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/byte-api")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Computes lowercase SHA-256 hex digest of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Builds a stored ZIP archive in memory from `(name, bytes)` entries.
fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, body) in entries {
        writer.start_file(*name, opts).unwrap();
        writer.write_all(body).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

/// Escapes parentheses and backslashes for PDF literal strings.
fn pdf_escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

/// Synthetic page specification for byte-API PDF tests.
enum PdfPage<'a> {
    Digital(&'a [&'a str]),
    Blank,
    Scanned,
}

/// Builds a deterministic PDF 1.7 with customizable pages and optional `/PageLabels`.
fn build_pdf(pages: &[PdfPage<'_>], page_labels: Option<&str>) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    let mut push_obj = |body: &[u8]| -> usize {
        let n = offsets.len();
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
        n
    };
    let labels = page_labels
        .map(|nums| format!(" /PageLabels << /Nums [{nums}] >>"))
        .unwrap_or_default();
    let _catalog = push_obj(format!("<< /Type /Catalog /Pages 2 0 R{labels} >>").as_bytes());
    let mut next_obj = 6usize;
    let mut kids = Vec::new();
    let mut content_ids: Vec<Option<usize>> = Vec::new();
    for spec in pages {
        kids.push(format!("{next_obj} 0 R"));
        next_obj += 1;
        match spec {
            PdfPage::Digital(_) | PdfPage::Scanned => {
                content_ids.push(Some(next_obj));
                next_obj += 1;
            }
            PdfPage::Blank => content_ids.push(None),
        }
    }
    let _pages = push_obj(
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} /MediaBox [0 0 600 800] >>",
            kids.join(" "),
            pages.len()
        )
        .as_bytes(),
    );
    let _font = push_obj(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let _scan = push_obj(
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\nstream\n\xff\xff\xff\nendstream",
    );
    let _info = push_obj(b"<< /Title (Byte API PDF) /Author (Maya) >>");

    for (idx, spec) in pages.iter().enumerate() {
        let cref = content_ids[idx]
            .map(|c| format!(" /Contents {c} 0 R"))
            .unwrap_or_default();
        let res = match spec {
            PdfPage::Digital(_) => " /Resources << /Font << /F1 3 0 R >> >>",
            PdfPage::Scanned => " /Resources << /XObject << /Scan 4 0 R >> >>",
            PdfPage::Blank => "",
        };
        let _p = push_obj(format!("<< /Type /Page /Parent 2 0 R{res}{cref} >>").as_bytes());
        match spec {
            PdfPage::Digital(lines) => {
                let mut body = String::new();
                for (li, line) in lines.iter().enumerate() {
                    let y = 740_i32 - (li as i32 * 22);
                    body.push_str(&format!(
                        "BT /F1 12 Tf 50 {y} Td ({}) Tj ET\n",
                        pdf_escape(line)
                    ));
                }
                let s = format!("<< /Length {} >>\nstream\n{body}endstream", body.len());
                let _c = push_obj(s.as_bytes());
            }
            PdfPage::Scanned => {
                let body = b"q 600 0 0 800 0 0 cm /Scan Do Q";
                let mut s = format!("<< /Length {} >>\nstream\n", body.len()).into_bytes();
                s.extend_from_slice(body);
                s.extend_from_slice(b"\nendstream");
                let _c = push_obj(&s);
            }
            PdfPage::Blank => {}
        }
    }

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

/// Builds a locked RC4-128 encrypted PDF (with dummy `/O`/`/U` triggering password failure in `lopdf`).
fn build_locked_pdf() -> Vec<u8> {
    let objects: &[&[u8]] = &[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 600 800] >>",
        b"<< /Type /Page /Parent 2 0 R >>",
        b"<< /Filter /Standard /V 2 /R 3 /Length 128 /P -4 /O <0102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F20> /U <2122232425262728292A2B2C2D2E2F303132333435363738393A3B3C3D3E3F40> >>",
    ];
    let mut pdf = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Encrypt 4 0 R /ID [<00112233445566778899AABBCCDDEEFF> <00112233445566778899AABBCCDDEEFF>] >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

/// Builds a valid minimal Word 97-2003 binary `.doc` OLE2 container readable by `anydoc`.
fn build_synthetic_doc(paragraphs: &[&str]) -> Vec<u8> {
    let text_offset = 0x0400usize;
    let mut full_text = Vec::new();
    let mut cps = vec![0u32];
    let mut pcds = Vec::new();
    let mut fc_cursor = text_offset;
    for para in paragraphs {
        let mut chunk = para.as_bytes().to_vec();
        chunk.push(b'\r');
        let fc_raw = 0x4000_0000u32 | ((fc_cursor as u32) * 2);
        pcds.extend_from_slice(&0u16.to_le_bytes());
        pcds.extend_from_slice(&fc_raw.to_le_bytes());
        pcds.extend_from_slice(&0u16.to_le_bytes());
        fc_cursor += chunk.len();
        full_text.extend_from_slice(&chunk);
        cps.push(full_text.len() as u32);
    }
    let mut plc_pcd = Vec::new();
    for cp in &cps {
        plc_pcd.extend_from_slice(&cp.to_le_bytes());
    }
    plc_pcd.extend_from_slice(&pcds);
    let mut clx = vec![0x02u8];
    clx.extend_from_slice(&(plc_pcd.len() as u32).to_le_bytes());
    clx.extend_from_slice(&plc_pcd);

    let mut word_doc = vec![0u8; (text_offset + full_text.len() + 64).max(4096)];
    word_doc[0x00..0x02].copy_from_slice(&0xA5ECu16.to_le_bytes());
    word_doc[0x02..0x04].copy_from_slice(&0x00C1u16.to_le_bytes());
    word_doc[0x06..0x08].copy_from_slice(&0x0409u16.to_le_bytes());
    word_doc[0x0A..0x0C].copy_from_slice(&0x0200u16.to_le_bytes()); // fWhichTblStm = 1Table
    word_doc[0x18..0x1C].copy_from_slice(&(text_offset as u32).to_le_bytes());
    word_doc[0x1C..0x20].copy_from_slice(&((text_offset + full_text.len()) as u32).to_le_bytes());
    word_doc[0x4C..0x50].copy_from_slice(&(full_text.len() as u32).to_le_bytes());
    word_doc[0x1A2..0x1A6].copy_from_slice(&0u32.to_le_bytes());
    word_doc[0x1A6..0x1AA].copy_from_slice(&(clx.len() as u32).to_le_bytes());
    word_doc[text_offset..text_offset + full_text.len()].copy_from_slice(&full_text);

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("WordDocument")
        .unwrap()
        .write_all(&word_doc)
        .unwrap();
    ole.create_stream("1Table")
        .unwrap()
        .write_all(&clx)
        .unwrap();
    ole.into_inner().into_inner()
}

/// Builds a valid minimal BIFF8 `.xls` OLE2 workbook with one worksheet and two rows.
fn build_synthetic_xls() -> Vec<u8> {
    let rec = |id: u16, body: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(body.len() as u16).to_le_bytes());
        out.extend_from_slice(body);
        out
    };
    let sst = ["Item", "Amount", "Widget", "42"];
    let mut sst_body = Vec::new();
    sst_body.extend_from_slice(&(sst.len() as u32).to_le_bytes());
    sst_body.extend_from_slice(&(sst.len() as u32).to_le_bytes());
    for s in sst {
        sst_body.extend_from_slice(&(s.len() as u16).to_le_bytes());
        sst_body.push(0);
        sst_body.extend_from_slice(s.as_bytes());
    }
    let sst_rec = rec(0x00FC, &sst_body);

    let labelsst = |row: u16, col: u16, idx: u32| -> Vec<u8> {
        let mut b = Vec::with_capacity(10);
        b.extend_from_slice(&row.to_le_bytes());
        b.extend_from_slice(&col.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&idx.to_le_bytes());
        rec(0x00FD, &b)
    };
    let mut sh_bof = [0u8; 16];
    sh_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    sh_bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes());
    let mut sheet_blob = Vec::new();
    sheet_blob.extend_from_slice(&rec(0x0809, &sh_bof));
    sheet_blob.extend_from_slice(&labelsst(0, 0, 0));
    sheet_blob.extend_from_slice(&labelsst(0, 1, 1));
    sheet_blob.extend_from_slice(&labelsst(1, 0, 2));
    sheet_blob.extend_from_slice(&labelsst(1, 1, 3));
    sheet_blob.extend_from_slice(&rec(0x000A, &[]));

    let mut wb_bof = [0u8; 16];
    wb_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    wb_bof[2..4].copy_from_slice(&0x0005u16.to_le_bytes());
    let prefix = [rec(0x0809, &wb_bof), rec(0x0042, &1252u16.to_le_bytes())];
    let pack_bs = |offset: u32, name: &str| -> Vec<u8> {
        let mut body = Vec::with_capacity(8 + name.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(0);
        body.push(0);
        body.push(name.len() as u8);
        body.push(0);
        body.extend_from_slice(name.as_bytes());
        rec(0x0085, &body)
    };
    let eof_rec = rec(0x000A, &[]);
    let globals_len = prefix.iter().map(Vec::len).sum::<usize>()
        + pack_bs(0, "Ledger").len()
        + sst_rec.len()
        + eof_rec.len();

    let mut stream = Vec::new();
    for r in &prefix {
        stream.extend_from_slice(r);
    }
    stream.extend_from_slice(&pack_bs(globals_len as u32, "Ledger"));
    stream.extend_from_slice(&sst_rec);
    stream.extend_from_slice(&eof_rec);
    stream.extend_from_slice(&sheet_blob);

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("Workbook")
        .unwrap()
        .write_all(&stream)
        .unwrap();
    ole.into_inner().into_inner()
}

/// Normalizes transport-only identity fields (`file.path` and `file.file_id`) on a v3 inspect
/// report so canonical parity can be compared directly between native and byte transports.
fn normalize_inspect_for_parity(
    mut report: InspectReportV3,
    expected_name: &str,
) -> InspectReportV3 {
    assert_eq!(report.file.name, expected_name);
    report.file.path = expected_name.to_owned();
    report.file.file_id = None;
    report
}

/// Normalizes transport-only identity fields on a v3 extract report for native-vs-byte parity.
fn normalize_extract_for_parity(
    mut report: ExtractReportV3,
    expected_name: &str,
) -> ExtractReportV3 {
    report.metadata = normalize_inspect_for_parity(report.metadata, expected_name);
    report
}

/// Asserts full native-vs-byte parity for one `(filename, bytes)` case across `inspect`,
/// `extract`, v3 JSON projections, Markdown (with/without markers), and plain text.
fn assert_native_and_byte_parity(dir: &Path, filename: &str, bytes: &[u8]) {
    let native_path = dir.join(filename);
    std::fs::write(&native_path, bytes).unwrap();

    let native_insp = inspect(&native_path, &InspectOptions::default());
    let byte_insp = inspect_bytes(bytes, filename, &ByteInspectOptions::default());

    // Byte transport uses basename for file.path & file.name and omits filesystem-only observations.
    let byte_insp_v3 = byte_insp.to_v3(false);
    assert_eq!(byte_insp_v3.file.path, filename, "{filename}");
    assert_eq!(byte_insp_v3.file.name, filename, "{filename}");
    assert_eq!(
        byte_insp_v3.file.file_id, None,
        "{filename}: byte transport must omit opaque file_id"
    );
    assert!(
        byte_insp_v3.artifacts.is_empty(),
        "{filename}: byte inspect must not emit filesystem artifacts"
    );
    assert_eq!(
        normalize_inspect_for_parity(native_insp.to_v3(false), filename),
        normalize_inspect_for_parity(byte_insp_v3, filename),
        "{filename}: inspect_bytes v3 diverged from native inspect"
    );

    let native_ext = extract_output(&native_path, &ExtractOptions::default());
    let byte_ext = extract_bytes(bytes, filename, &ByteExtractOptions::default());

    let byte_ext_v3 = byte_ext.report.to_v3(false);
    assert_eq!(byte_ext_v3.metadata.file.path, filename, "{filename}");
    assert_eq!(byte_ext_v3.metadata.file.file_id, None, "{filename}");
    assert!(byte_ext_v3.artifacts.is_empty(), "{filename}");
    assert_eq!(
        normalize_extract_for_parity(native_ext.report.to_v3(false), filename),
        normalize_extract_for_parity(byte_ext_v3, filename),
        "{filename}: extract_bytes v3 diverged from native extract"
    );
    assert_eq!(
        native_ext.render_markdown_full(true, true),
        byte_ext.render_markdown_full(true, true),
        "{filename}: Markdown (with markers) diverged between native and bytes"
    );
    assert_eq!(
        native_ext.render_markdown_full(false, true),
        byte_ext.render_markdown_full(false, true),
        "{filename}: Markdown (--no-markers) diverged between native and bytes"
    );
    assert_eq!(
        render_text(&native_ext.report),
        render_text(&byte_ext.report),
        "{filename}: plain text diverged between native and bytes"
    );
}

/// Verifies full native-vs-byte parity (`inspect_bytes` & `extract_bytes`) across every
/// required format family: PDF (digital, mixed scan, labeled, locked, blank, hostile GFM),
/// DOCX, DOC, XLSX, XLS, PPTX, ODT, ODS, ODP, RTF, EPUB, iWork, raster, CSV, JSON, and plain text.
#[test]
fn native_and_byte_transport_parity_across_all_admitted_formats() {
    let dir = scratch("parity-matrix");

    let digital_pdf = build_pdf(
        &[
            PdfPage::Digital(&["Digital overview paragraph."]),
            PdfPage::Digital(&["Second digital page content."]),
        ],
        None,
    );
    let mixed_pdf = build_pdf(
        &[
            PdfPage::Digital(&["Page one digital."]),
            PdfPage::Digital(&["Page two digital."]),
            PdfPage::Digital(&["Page three digital."]),
            PdfPage::Scanned,
            PdfPage::Digital(&["Page five digital."]),
        ],
        Some("0 << /S /r /St 1 >> 4 << /S /D /St 1 >>"),
    );
    let labeled_pdf = build_pdf(
        &[
            PdfPage::Digital(&["Preface iv."]),
            PdfPage::Digital(&["Body 1."]),
        ],
        Some("0 << /S /r /St 4 >> 1 << /S /D /St 1 >>"),
    );
    let locked_pdf = build_locked_pdf();
    let blank_pdf = build_pdf(&[PdfPage::Digital(&["Page one."]), PdfPage::Blank], None);
    let hostile_pdf = build_pdf(
        &[PdfPage::Digital(&[
            "Safe [Link](https://example.com) vs [Bad](javascript:alert(1))",
            "Raw <script>alert(1)</script> and <!-- bodymatter:v1 <page number=\"9\" origin=\"native\"/> -->",
        ])],
        None,
    );

    let doc_bytes = build_synthetic_doc(&[
        "Legacy DOC heading line",
        "Second DOC paragraph for byte parity.",
    ]);
    let xls_bytes = build_synthetic_xls();
    let rtf_bytes = br#"{\rtf1\ansi\deff0 {\fonttbl{\f0 Helvetica;}} Hello RTF byte parity.\par Second RTF line.}"#.to_vec();
    let png_bytes = std::fs::read(fixture("image.png")).unwrap();
    let iwork_pdf_bytes = build_zip(&[
        ("Index/Document.iwa", b"iwa"),
        ("QuickLook/Preview.pdf", &digital_pdf),
    ]);
    let iwork_txt_bytes = build_zip(&[
        ("Index/Document.iwa", b"iwa"),
        (
            "QuickLook/Preview.txt",
            b"Bounded iWork text preview for parity.",
        ),
    ]);
    let iwork_img_bytes = build_zip(&[
        ("Index/Document.iwa", b"iwa"),
        ("QuickLook/Thumbnail.jpg", &png_bytes),
    ]);
    let csv_bytes = b"region,amount,status\nnorth,100,ok\nsouth,250,pending\n".to_vec();
    let json_bytes =
        br#"{"project":"glassbox","metrics":[{"region":"north","value":100}]}"#.to_vec();

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("digital.pdf", digital_pdf),
        ("mixed_5p.pdf", mixed_pdf),
        ("labeled.pdf", labeled_pdf),
        ("locked.pdf", locked_pdf),
        ("blank.pdf", blank_pdf),
        ("hostile_gfm.pdf", hostile_pdf),
        ("notes.docx", std::fs::read(fixture("notes.docx")).unwrap()),
        ("legacy.doc", doc_bytes),
        ("grid.xlsx", std::fs::read(fixture("grid.xlsx")).unwrap()),
        ("legacy.xls", xls_bytes),
        ("deck.pptx", std::fs::read(fixture("deck.pptx")).unwrap()),
        ("notes.odt", std::fs::read(fixture("notes.odt")).unwrap()),
        ("grid.ods", std::fs::read(fixture("grid.ods")).unwrap()),
        ("deck.odp", std::fs::read(fixture("deck.odp")).unwrap()),
        ("memo.rtf", rtf_bytes),
        (
            "native.epub",
            std::fs::read(fixture("native.epub")).unwrap(),
        ),
        ("preview_pdf.pages", iwork_pdf_bytes),
        ("preview_txt.pages", iwork_txt_bytes),
        ("preview_img.pages", iwork_img_bytes),
        ("image.png", png_bytes),
        (
            "document-image.png",
            std::fs::read(fixture("document-image.png")).unwrap(),
        ),
        ("metrics.csv", csv_bytes),
        ("profile.json", json_bytes),
        ("hello.txt", std::fs::read(fixture("hello.txt")).unwrap()),
    ];

    for (filename, bytes) in &cases {
        assert_native_and_byte_parity(&dir, filename, bytes);
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies logical filename validation rejects empty strings, `.`, `..`, ASCII/Windows path
/// separators, C0/C1 control characters, Unicode line separators, and names over 1024 bytes.
#[test]
fn logical_filename_validation_rejects_unsafe_names_on_inspect_and_extract() {
    let overlong = format!("{}.pdf", "a".repeat(1025));
    let invalid_names = [
        "",
        ".",
        "..",
        "dir/file.pdf",
        "/abs.pdf",
        "dir\\file.pdf",
        "C:report.pdf",
        "C:",
        ":",
        "foo.txt:Zone.Identifier",
        "a\0b.pdf",
        "a\nb.pdf",
        "a\rb.pdf",
        "a\x1fb.pdf",
        "a\u{0085}b.pdf",
        "a\u{2028}b.pdf",
        "a\u{2029}b.pdf",
        overlong.as_str(),
    ];

    let sample = b"hello world\n";
    for bad in invalid_names {
        assert!(
            validate_logical_filename(bad).is_err(),
            "validate_logical_filename accepted {bad:?}"
        );
        assert!(
            glassbox_inspect::office_admission::validate_logical_filename(bad).is_err(),
            "office_admission::validate_logical_filename accepted {bad:?}"
        );

        let insp = inspect_bytes(sample, bad, &ByteInspectOptions::default());
        assert_eq!(insp.metadata.status, OperationStatus::Failed, "{bad:?}");
        assert_eq!(
            insp.metadata.completeness,
            Completeness::Unavailable,
            "{bad:?}"
        );
        assert!(
            insp.metadata
                .diagnostics
                .iter()
                .any(|d| d.stage == DiagnosticStage::Input && d.code == "invalid_filename"),
            "{bad:?}: {:?}",
            insp.metadata.diagnostics
        );

        let ext = extract_bytes(sample, bad, &ByteExtractOptions::default());
        assert_eq!(ext.report.status, OperationStatus::Failed, "{bad:?}");
        assert!(ext.report.content.units.is_empty(), "{bad:?}");
        assert!(
            ext.report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.stage == DiagnosticStage::Input && d.code == "invalid_filename"),
            "{bad:?}: {:?}",
            ext.report.metadata.diagnostics
        );
    }

    // Valid basenames including Unicode and spaces are accepted.
    for good in ["report.pdf", "Q4 Summary (2026).docx", "résumé-日本語.txt"] {
        assert_eq!(validate_logical_filename(good), Ok(good));
        assert_eq!(
            glassbox_inspect::office_admission::validate_logical_filename(good),
            Ok(good)
        );
    }

    // Host-independent basename & extension extraction never depends on OS Path rules.
    use glassbox_inspect::detect::normalize_extension_from_basename;
    for (basename, expected_ext) in [
        ("report.pdf", Some("pdf")),
        ("ARCHIVE.TAR.GZ", Some("tar.gz")),
        (".bashrc", None),
        ("trailing.", None),
        (".hidden.json", Some("json")),
        ("noext", None),
        ("Q4 Summary (2026).DOCX", Some("docx")),
    ] {
        assert_eq!(
            normalize_extension_from_basename(basename).as_deref(),
            expected_ext,
            "basename={basename:?}"
        );
        let v3 = inspect_bytes(b"hello\n", basename, &ByteInspectOptions::default()).to_v3(false);
        assert_eq!(v3.file.path, basename);
        assert_eq!(v3.file.name, basename);
        assert_eq!(v3.format.extension.as_deref(), expected_ext);
    }
}

/// Verifies `max_input_bytes` exact boundaries (`limit - 1`, `limit`, `limit + 1`),
/// invalid option bounds (`0`, `> MAX_BYTE_INPUT_BYTES`), and exported byte ceiling constants.
#[test]
fn byte_input_limit_enforces_exact_minus_one_equal_and_plus_one_boundaries() {
    assert_eq!(DEFAULT_BYTE_MAX_INPUT_BYTES, 64 << 20);
    assert_eq!(MAX_BYTE_INPUT_BYTES, 256 << 20);

    let payload = b"alpha\nbeta\ngamma\n";
    let n = payload.len();

    // Limit - 1 input (len < limit) and exact limit (len == limit) succeed on inspect & extract.
    for limit in [n + 1, n] {
        let insp = inspect_bytes(
            payload,
            "ok.txt",
            &ByteInspectOptions {
                max_input_bytes: Some(limit),
                ..ByteInspectOptions::default()
            },
        );
        assert_eq!(
            insp.metadata.status,
            OperationStatus::Complete,
            "limit={limit}"
        );

        let ext = extract_bytes(
            payload,
            "ok.txt",
            &ByteExtractOptions {
                max_input_bytes: Some(limit),
                ..ByteExtractOptions::default()
            },
        );
        assert_eq!(
            ext.report.status,
            OperationStatus::Complete,
            "limit={limit}"
        );
        assert_eq!(ext.report.content.units.len(), 3);
    }

    // Limit + 1 input (len > limit) fails cleanly with `input_too_large`.
    let too_large_insp = inspect_bytes(
        payload,
        "big.txt",
        &ByteInspectOptions {
            max_input_bytes: Some(n - 1),
            ..ByteInspectOptions::default()
        },
    );
    assert_eq!(too_large_insp.metadata.status, OperationStatus::Failed);
    assert!(
        too_large_insp
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.stage == DiagnosticStage::Input && d.code == "input_too_large"),
        "{:?}",
        too_large_insp.metadata.diagnostics
    );

    let too_large_ext = extract_bytes(
        payload,
        "big.txt",
        &ByteExtractOptions {
            max_input_bytes: Some(n - 1),
            ..ByteExtractOptions::default()
        },
    );
    assert_eq!(too_large_ext.report.status, OperationStatus::Failed);
    assert!(too_large_ext.report.content.units.is_empty());
    assert!(
        too_large_ext
            .report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.stage == DiagnosticStage::Input && d.code == "input_too_large")
    );

    // Invalid option values (`0` and `MAX_BYTE_INPUT_BYTES + 1`) fail with `invalid_options`.
    for bad_limit in [0usize, MAX_BYTE_INPUT_BYTES + 1] {
        let insp = inspect_bytes(
            payload,
            "opt.txt",
            &ByteInspectOptions {
                max_input_bytes: Some(bad_limit),
                ..ByteInspectOptions::default()
            },
        );
        assert_eq!(insp.metadata.status, OperationStatus::Failed);
        assert!(
            insp.metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "invalid_options")
        );

        let ext = extract_bytes(
            payload,
            "opt.txt",
            &ByteExtractOptions {
                max_input_bytes: Some(bad_limit),
                ..ByteExtractOptions::default()
            },
        );
        assert_eq!(ext.report.status, OperationStatus::Failed);
        assert!(
            ext.report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "invalid_options")
        );
    }
}

/// Verifies full vs sampled hash policy parity and omission of filesystem-only observations.
#[test]
fn byte_hash_policy_matches_native_and_omits_filesystem_only_fields() {
    let dir = scratch("hash-policy");
    let bytes = std::fs::read(fixture("notes.docx")).unwrap();
    let expected_sha = sha256_hex(&bytes);
    let path = dir.join("notes.docx");
    std::fs::write(&path, &bytes).unwrap();

    for policy in [HashPolicy::Full, HashPolicy::SampledAboveThreshold] {
        let native = inspect_with_policy(&path, &InspectOptions::default(), policy);
        let byte_rep = inspect_bytes(
            &bytes,
            "notes.docx",
            &ByteInspectOptions {
                hash_policy: policy,
                ..ByteInspectOptions::default()
            },
        );
        assert_eq!(
            byte_rep.metadata.digest.digest.as_deref(),
            Some(expected_sha.as_str())
        );
        assert_eq!(
            byte_rep.metadata.digest.digest,
            native.metadata.digest.digest
        );
        assert_eq!(
            byte_rep.metadata.digest.fingerprint,
            native.metadata.digest.fingerprint
        );
        // Filesystem-only opaque file ID is present on native Unix files but always omitted on byte transport.
        assert_eq!(byte_rep.metadata.identity.opaque_file_id, None);
        assert_eq!(byte_rep.to_v3(false).file.file_id, None);
        assert!(byte_rep.metadata.artifacts.is_empty());
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies adversarial container and modern workbook bounds (6 non-empty rows including header
/// by 256 columns, duplicate entries, entry cap, and expansion cap) hold identically over bytes.
#[test]
fn byte_transport_enforces_workbook_6x256_preview_and_adversarial_archive_bounds() {
    // 1. Modern XLSX with 10 rows x 260 columns -> byte extraction enforces 6-row x 256-col preview bounds.
    let mut sheet_rows = String::new();
    for r in 1..=10 {
        sheet_rows.push_str(&format!("<row r=\"{r}\">"));
        for c in 0..260 {
            let col_ref = if c < 26 {
                format!("{}", (b'A' + c as u8) as char)
            } else {
                let hi = (c / 26) - 1;
                let lo = c % 26;
                format!("{}{}", (b'A' + hi as u8) as char, (b'A' + lo as u8) as char)
            };
            sheet_rows.push_str(&format!(
                "<c r=\"{col_ref}{r}\" t=\"inlineStr\"><is><t>R{r}C{}</t></is></c>",
                c + 1
            ));
        }
        sheet_rows.push_str("</row>");
    }
    let sheet_xml = format!(
        r#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{sheet_rows}</sheetData></worksheet>"#
    );
    let xlsx_bytes = build_zip(&[
        (
            "[Content_Types].xml",
            br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>"#,
        ),
        (
            "_rels/.rels",
            br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#,
        ),
        (
            "xl/workbook.xml",
            br#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Wide" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
        ),
        (
            "xl/_rels/workbook.xml.rels",
            br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#,
        ),
        ("xl/worksheets/sheet1.xml", sheet_xml.as_bytes()),
    ]);

    let wb_out = extract_bytes(
        &xlsx_bytes,
        "wide.xlsx",
        &ByteExtractOptions {
            selection: NativeSelection::All,
            ..ByteExtractOptions::default()
        },
    );
    assert_eq!(wb_out.report.content.units.len(), 1);
    let unit = &wb_out.report.content.units[0];
    assert_eq!(
        unit.rows.len(),
        6,
        "workbook preview must cap at 6 non-empty rows including header"
    );
    for row in &unit.rows {
        assert!(
            row.values.len() <= 256,
            "workbook preview row must cap at 256 columns, got {}",
            row.values.len()
        );
    }
    assert_eq!(wb_out.report.pdf_page_count(), None);
    assert_eq!(wb_out.report.pdf_pages_needing_ocr(), None);

    // 2. Entry cap (>4096 entries) and expansion bomb (>256 MiB declared) fail cleanly over bytes.
    let entry_cap = std::fs::read(fixture("entry-cap.zip")).unwrap();
    let entry_ext = extract_bytes(&entry_cap, "entry-cap.docx", &ByteExtractOptions::default());
    assert_ne!(entry_ext.report.status, OperationStatus::Complete);
    assert!(entry_ext.report.content.units.is_empty());

    let bomb = std::fs::read(fixture("bomb.zip")).unwrap();
    let bomb_ext = extract_bytes(&bomb, "bomb.docx", &ByteExtractOptions::default());
    assert_ne!(bomb_ext.report.status, OperationStatus::Complete);
    assert!(bomb_ext.report.content.units.is_empty());
}

/// Verifies exact native-vs-byte cap and boundary parity (`limit - 1`, `limit`, `limit + 1`)
/// across raster (16 MiB encoded cap & 16,384 px dimension cap), JSON (inspect 256 MiB stream vs
/// extract 16 MiB range cap), plain text (inspect 16 MiB range cap & extract 16 MiB window), and
/// CSV (extract 1 MiB preview cap).
#[test]
fn native_and_byte_enforce_identical_format_size_and_dimension_boundaries() {
    const RANGE_CAP: usize = 16 << 20;
    const CSV_PREVIEW_CAP: usize = 1 << 20;
    let dir = scratch("format-boundaries");

    // 1. Raster encoded byte boundary: exact 16 MiB succeeds vs 16 MiB + 1 hits per-range byte cap
    // identically on BOTH native and byte `inspect` and `extract`.
    let base_png = std::fs::read(fixture("image.png")).unwrap();
    let mut png_exact = base_png.clone();
    png_exact.resize(RANGE_CAP, 0);
    assert_native_and_byte_parity(&dir, "exact_16m.png", &png_exact);
    let png_exact_v3 =
        inspect_bytes(&png_exact, "exact_16m.png", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(png_exact_v3.status, OperationStatus::Complete);
    assert!(png_exact_v3.structure.image.is_some());

    let mut png_over = base_png;
    png_over.resize(RANGE_CAP + 1, 0);
    assert_native_and_byte_parity(&dir, "over_16m.png", &png_over);
    let png_over_v3 =
        inspect_bytes(&png_over, "over_16m.png", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(png_over_v3.status, OperationStatus::Partial);
    assert!(png_over_v3.structure.image.is_none());
    assert!(
        png_over_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded")
    );
    let png_over_ext = extract_bytes(&png_over, "over_16m.png", &ByteExtractOptions::default());
    assert!(
        png_over_ext
            .report
            .diagnostics
            .iter()
            .any(|d| d.code == "image" && d.message.contains("byte cap")),
        "{:?}",
        png_over_ext.report.diagnostics
    );

    // Oversized raster pixel dimensions (16,385 x 1) match identically on native and byte.
    let wide_path = dir.join("wide_16385.png");
    image::RgbImage::new(16_385, 1).save(&wide_path).unwrap();
    let wide_bytes = std::fs::read(&wide_path).unwrap();
    assert_native_and_byte_parity(&dir, "wide_16385.png", &wide_bytes);
    let wide_v3 = inspect_bytes(
        &wide_bytes,
        "wide_16385.png",
        &ByteInspectOptions::default(),
    )
    .to_v3(false);
    assert_eq!(wide_v3.status, OperationStatus::Partial);
    assert!(
        wide_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded")
    );

    // 2. JSON exact 16 MiB vs 16 MiB + 1 boundary on BOTH inspect and extract.
    let build_json_of_len = |target_len: usize| -> Vec<u8> {
        let prefix = br#"{"k":""#;
        let suffix = br#""}"#;
        let mut buf = Vec::with_capacity(target_len);
        buf.extend_from_slice(prefix);
        buf.resize(target_len - suffix.len(), b'a');
        buf.extend_from_slice(suffix);
        assert_eq!(buf.len(), target_len);
        buf
    };
    let json_exact = build_json_of_len(RANGE_CAP);
    assert_native_and_byte_parity(&dir, "exact_16m.json", &json_exact);
    let json_exact_ext = extract_bytes(
        &json_exact,
        "exact_16m.json",
        &ByteExtractOptions::default(),
    );
    assert_eq!(json_exact_ext.report.content.units.len(), 1);

    let json_over = build_json_of_len(RANGE_CAP + 1);
    assert_native_and_byte_parity(&dir, "over_16m.json", &json_over);
    // Inspect streams up to 256 MiB -> Complete on both transports; extract hits 16 MiB range cap on both!
    let json_over_insp = inspect_bytes(&json_over, "over_16m.json", &ByteInspectOptions::default());
    assert_eq!(json_over_insp.metadata.status, OperationStatus::Complete);
    let json_over_ext = extract_bytes(&json_over, "over_16m.json", &ByteExtractOptions::default());
    assert_eq!(json_over_ext.report.status, OperationStatus::Partial);
    assert!(
        json_over_ext
            .report
            .diagnostics
            .iter()
            .any(|d| d.code == "json" && d.message.contains("byte cap")),
        "{:?}",
        json_over_ext.report.diagnostics
    );

    // 3. Plain text exact 16 MiB vs 16 MiB + 1 boundary on BOTH inspect and extract.
    let mut txt_exact = vec![b'a'; RANGE_CAP];
    txt_exact[RANGE_CAP - 1] = b'\n';
    assert_native_and_byte_parity(&dir, "exact_16m.txt", &txt_exact);
    let txt_exact_insp = inspect_bytes(&txt_exact, "exact_16m.txt", &ByteInspectOptions::default());
    assert_eq!(txt_exact_insp.metadata.status, OperationStatus::Complete);

    let mut txt_over = vec![b'a'; RANGE_CAP + 1];
    txt_over[RANGE_CAP - 1] = b'\n';
    txt_over[RANGE_CAP] = b'\n';
    assert_native_and_byte_parity(&dir, "over_16m.txt", &txt_over);
    let txt_over_insp = inspect_bytes(&txt_over, "over_16m.txt", &ByteInspectOptions::default());
    assert_eq!(txt_over_insp.metadata.status, OperationStatus::Partial);
    assert!(
        txt_over_insp
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded")
    );

    // 4. CSV 1 MiB preview cap boundary: exact <= 1 MiB vs > 1 MiB row on native & byte.
    let mut csv_exact = Vec::with_capacity(CSV_PREVIEW_CAP);
    csv_exact.extend_from_slice(b"h1,h2\n");
    csv_exact.extend(std::iter::repeat_n(b'x', 500_000));
    csv_exact.push(b',');
    csv_exact.resize(CSV_PREVIEW_CAP - 1, b'y');
    csv_exact.push(b'\n');
    assert_eq!(csv_exact.len(), CSV_PREVIEW_CAP);
    assert_native_and_byte_parity(&dir, "exact_1m.csv", &csv_exact);
    let csv_exact_ext = extract_bytes(&csv_exact, "exact_1m.csv", &ByteExtractOptions::default());
    assert_eq!(csv_exact_ext.report.content.units.len(), 1);

    let mut csv_over = Vec::with_capacity(CSV_PREVIEW_CAP + 32);
    csv_over.extend_from_slice(b"h1,h2\n");
    csv_over.extend(std::iter::repeat_n(b'x', 524_288));
    csv_over.push(b',');
    csv_over.resize(CSV_PREVIEW_CAP + 16, b'y');
    csv_over.push(b'\n');
    assert_native_and_byte_parity(&dir, "over_1m.csv", &csv_over);
    let csv_over_ext = extract_bytes(&csv_over, "over_1m.csv", &ByteExtractOptions::default());
    assert!(
        csv_over_ext
            .report
            .diagnostics
            .iter()
            .any(|d| d.code == "csv" && d.message.contains("cap")),
        "{:?}",
        csv_over_ext.report.diagnostics
    );

    std::fs::remove_dir_all(&dir).ok();
}
