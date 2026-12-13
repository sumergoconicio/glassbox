//! Integration tests for end-to-end `bodymatter:v1` Markdown structure markers
//! (`V-IO-05`, `V-IO-06`).
//!
//! Exercises PDF `/PageLabels` extraction, multi-sheet XLSX (including hostile
//! sheet names), CSV tabular grouping, PPTX slides, DOCX tables and explicit
//! `<w:br w:type="page"/>` page breaks (ignoring `<w:lastRenderedPageBreak/>`),
//! EPUB spine chapters, anti-forgery `<!--` neutralization in real extracted
//! documents, XML round-trip verification through `quick_xml::Reader`, and
//! `render_markdown_with_options(report, false)` marker-stripping parity.

use glassbox_inspect::bodymatter::BODYMATTER_PREFIX;
use glassbox_inspect::extract;
use glassbox_inspect::reports::{
    ExtractOptions, ExtractReport, NativeRange, NativeSelection, OcrOptions, OperationStatus,
};
use glassbox_inspect::selection::{render_markdown, render_markdown_with_options};
use quick_xml::{Reader, XmlVersion, events::Event};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Returns the checked-in fixture path for `name`.
///
/// Accepts a fixture filename under `extensionalities/fixtures/`. Returns its
/// absolute path. Cannot fail.
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Creates a unique test-owned scratch directory inside `extensionalities/target/tests/`.
///
/// Accepts a short tag identifying the test case. Returns the created directory
/// path. Panics on filesystem errors.
fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/extract-markers")
        .join(format!(
            "{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes UTF-8 entries into a stored ZIP archive fixture.
///
/// Accepts a target directory, archive filename, and `(entry_name, xml_body)`
/// pairs. Returns the written file path. Panics on I/O or ZIP errors.
fn write_zip_fixture(dir: &Path, name: &str, entries: &[(&str, &str)]) -> PathBuf {
    let path = dir.join(name);
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for (entry_name, body) in entries {
        zip.start_file(
            *entry_name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        zip.write_all(body.as_bytes()).unwrap();
    }
    zip.finish().unwrap();
    path
}

/// Returns deterministic extraction options with OCR disabled.
///
/// Accepts a native unit selection. Returns [`ExtractOptions`] with OCR off so
/// tests remain offline and deterministic. Cannot fail.
fn extract_options(selection: NativeSelection) -> ExtractOptions {
    ExtractOptions {
        selection,
        ocr: OcrOptions {
            enabled: false,
            ..OcrOptions::default()
        },
        ..ExtractOptions::default()
    }
}

/// Builds a valid synthetic PDF with optional `/PageLabels` tree and per-page text.
///
/// Accepts per-page ASCII text lines and an optional raw `/PageLabels` PDF
/// dictionary string (for example `"<< /Nums [ 0 << /S /r /St 4 >> 1 << /S /D /St 1 >> ] >>"`).
/// Returns valid PDF 1.7 bytes with exact xref offsets. Cannot fail.
fn build_labeled_pdf(pages: &[&str], page_labels_dict: Option<&str>) -> Vec<u8> {
    let catalog = match page_labels_dict {
        Some(labels) => format!("<< /Type /Catalog /Pages 2 0 R /PageLabels {labels} >>"),
        None => "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
    };
    let mut objects: Vec<Vec<u8>> = vec![
        catalog.into_bytes(),
        Vec::new(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut kids = Vec::new();
    for text in pages {
        let escaped = text
            .replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)");
        let content = format!("BT /F1 16 Tf 50 700 Td ({escaped}) Tj ET").into_bytes();
        objects.push(format!("<< /Length {} >>\nstream\n", content.len()).into_bytes());
        let content_obj = objects.len();
        objects[content_obj - 1].extend_from_slice(&content);
        objects[content_obj - 1].extend_from_slice(b"\nendstream");
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj} 0 R >>"
            )
            .into_bytes(),
        );
        kids.push(objects.len());
    }
    objects[1] = format!(
        "<< /Type /Pages /Kids [{}] /Count {} >>",
        kids.iter()
            .map(|n| format!("{n} 0 R"))
            .collect::<Vec<_>>()
            .join(" "),
        kids.len()
    )
    .into_bytes();

    let mut data = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    for (index, object) in objects.iter().enumerate() {
        offsets.push(data.len());
        data.extend(format!("{} 0 obj\n", index + 1).into_bytes());
        data.extend(object);
        data.extend(b"\nendobj\n");
    }
    let xref = data.len();
    data.extend(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).into_bytes());
    for offset in &offsets[1..] {
        data.extend(format!("{offset:010} 00000 n \n").into_bytes());
    }
    data.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .into_bytes(),
    );
    data
}

/// Extracts the inner XML element from one line matching `^ *<!-- bodymatter:v1 (<.*/>) -->$`.
///
/// Accepts a single line, trimming leading ASCII spaces (`0x20`) used to keep
/// in-list `<page-break/>` markers inside an open CommonMark list item while
/// rejecting tabs, trailing spaces, and multi-line strings. Returns
/// `Some(xml_element)` when the line matches the `bodymatter:v1` consumer
/// recipe, else `None`. Cannot fail.
fn match_marker_line(line: &str) -> Option<&str> {
    if line.contains('\n') || line.contains('\r') {
        return None;
    }
    let trimmed = line.trim_start_matches(' ');
    let inner = trimmed
        .strip_prefix("<!-- ")?
        .strip_prefix(BODYMATTER_PREFIX)?
        .strip_prefix(' ')?
        .strip_suffix(" -->")?;
    (inner.starts_with('<') && inner.ends_with("/>")).then_some(inner)
}

/// Parses every `bodymatter:v1` marker line in `markdown` via `quick_xml::Reader`.
///
/// Accepts rendered Markdown output. Returns a vector of `(tag_name, attributes)`
/// with XML-decoded attribute values for every matched marker line. Panics if
/// any marker line contains `--` inside its HTML comment payload or fails
/// strict XML parsing.
fn parse_all_markers(markdown: &str) -> Vec<(String, Vec<(String, String)>)> {
    let mut parsed = Vec::new();
    for line in markdown.lines() {
        let Some(xml) = match_marker_line(line) else {
            continue;
        };
        let comment_body = line
            .trim_start_matches(' ')
            .strip_prefix("<!-- ")
            .and_then(|rest| rest.strip_suffix(" -->"))
            .unwrap();
        assert!(
            !comment_body.contains("--"),
            "marker comment payload must never contain `--`: {line:?}"
        );
        let mut reader = Reader::from_str(xml);
        let event = reader
            .read_event()
            .unwrap_or_else(|error| panic!("quick_xml failed on {xml:?}: {error}"));
        let Event::Empty(element) = event else {
            panic!("expected self-closing marker element in {xml:?}, got {event:?}");
        };
        let tag = element.name().as_ref().to_owned();
        let mut attrs = Vec::new();
        for attr in element.attributes() {
            let attr = attr.unwrap_or_else(|error| panic!("invalid attribute in {xml:?}: {error}"));
            let key = attr.key.as_ref().to_owned();
            let value = attr
                .normalized_value(XmlVersion::default())
                .unwrap_or_else(|error| panic!("failed decoding attr `{key}` in {xml:?}: {error}"))
                .into_owned();
            attrs.push((key, value));
        }
        assert!(matches!(reader.read_event().unwrap(), Event::Eof));
        parsed.push((tag, attrs));
    }
    parsed
}

/// Verifies that stripping marker lines from `render_markdown(report)` yields
/// identical content blocks to `render_markdown_with_options(report, false)`
/// and that neither contains synthetic legacy headings or preamble.
///
/// Accepts an [`ExtractReport`]. Panics if marker stripping and `--no-markers`
/// diverge or if legacy preamble/headings appear.
fn assert_no_markers_parity(report: &ExtractReport) {
    let with_markers = render_markdown(report);
    let without_markers = render_markdown_with_options(report, false);
    assert!(
        !with_markers.contains("# Glassbox extraction"),
        "synthetic title must not appear: {with_markers}"
    );
    assert!(
        !with_markers.contains("## Unit "),
        "synthetic unit headings must not appear: {with_markers}"
    );
    assert!(
        parse_all_markers(&without_markers).is_empty()
            && !without_markers.contains("<!-- bodymatter:v1"),
        "--no-markers output must contain zero bodymatter marker comments: {without_markers}"
    );

    let stripped_blocks: Vec<&str> = with_markers
        .trim_end_matches('\n')
        .split("\n\n")
        .filter(|block| !block.is_empty() && match_marker_line(block).is_none())
        .collect();
    let no_marker_blocks: Vec<&str> = if without_markers.is_empty() {
        Vec::new()
    } else {
        without_markers
            .trim_end_matches('\n')
            .split("\n\n")
            .collect()
    };
    assert_eq!(
        stripped_blocks, no_marker_blocks,
        "stripping marker lines from default output must match --no-markers"
    );
}

/// Verifies PDF `/PageLabels` (`iv`, `1`, `2`), partial `--pages 2` coordinate
/// preservation, `--max-chars` `completeness="partial"`, and unlabeled PDFs.
#[test]
fn pdf_markers_preserve_page_labels_physical_numbers_and_partial_flag() {
    let dir = scratch("pdf-labels");
    let labeled_path = dir.join("labeled.pdf");
    std::fs::write(
        &labeled_path,
        build_labeled_pdf(
            &[
                "Preface Roman page four",
                "Chapter one decimal page one",
                "Chapter one decimal page two",
            ],
            Some("<< /Nums [ 0 << /S /r /St 4 >> 1 << /S /D /St 1 >> ] >>"),
        ),
    )
    .unwrap();

    let full = extract(&labeled_path, &extract_options(NativeSelection::All));
    assert_eq!(full.metadata.status, OperationStatus::Complete);
    let md = render_markdown(&full);
    let markers = parse_all_markers(&md);
    assert_eq!(
        markers,
        vec![
            (
                "page".into(),
                vec![
                    ("number".into(), "1".into()),
                    ("label".into(), "iv".into()),
                    ("origin".into(), "native".into()),
                ],
            ),
            (
                "page".into(),
                vec![
                    ("number".into(), "2".into()),
                    ("label".into(), "1".into()),
                    ("origin".into(), "native".into()),
                ],
            ),
            (
                "page".into(),
                vec![
                    ("number".into(), "3".into()),
                    ("label".into(), "2".into()),
                    ("origin".into(), "native".into()),
                ],
            ),
        ]
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <page number=\"1\" label=\"iv\" origin=\"native\"/> -->")
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <page number=\"2\" label=\"1\" origin=\"native\"/> -->")
    );
    assert!(md.contains("Preface Roman page four"));
    assert_no_markers_parity(&full);

    // Partial selection `--pages 2` preserves true physical page number 2 and label "1".
    let page_two = extract(
        &labeled_path,
        &extract_options(NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 2 }],
        }),
    );
    assert_eq!(page_two.metadata.status, OperationStatus::Complete);
    let page_two_md = render_markdown(&page_two);
    assert_eq!(
        parse_all_markers(&page_two_md),
        vec![(
            "page".into(),
            vec![
                ("number".into(), "2".into()),
                ("label".into(), "1".into()),
                ("origin".into(), "native".into()),
            ],
        )]
    );
    assert!(page_two_md.contains("Chapter one decimal page one"));
    assert_no_markers_parity(&page_two);

    // Truncation via `--max-chars` emits `completeness="partial"` on truncated page markers.
    let mut truncated_opts = extract_options(NativeSelection::Ranges {
        ranges: vec![NativeRange { start: 2, end: 2 }],
    });
    truncated_opts.max_chars = 7;
    let truncated = extract(&labeled_path, &truncated_opts);
    let truncated_md = render_markdown(&truncated);
    assert_eq!(
        parse_all_markers(&truncated_md),
        vec![(
            "page".into(),
            vec![
                ("number".into(), "2".into()),
                ("label".into(), "1".into()),
                ("origin".into(), "native".into()),
                ("completeness".into(), "partial".into()),
            ],
        )]
    );
    assert_no_markers_parity(&truncated);

    // Unlabeled PDF omits the `label` attribute cleanly.
    let unlabeled_path = dir.join("unlabeled.pdf");
    std::fs::write(&unlabeled_path, build_labeled_pdf(&["Plain page"], None)).unwrap();
    let unlabeled = extract(&unlabeled_path, &extract_options(NativeSelection::All));
    assert_eq!(
        parse_all_markers(&render_markdown(&unlabeled)),
        vec![(
            "page".into(),
            vec![
                ("number".into(), "1".into()),
                ("origin".into(), "native".into()),
            ],
        )]
    );
    assert_no_markers_parity(&unlabeled);
}

/// Verifies multi-sheet XLSX emits `<sheet number="N" name="..."/>`, valid GFM
/// pipe tables without duplicate TSV dumps, and round-trips hostile sheet names
/// containing `--` and `<>&"` through `quick_xml::Reader`.
#[test]
fn xlsx_markers_render_gfm_tables_without_tsv_and_round_trip_hostile_sheet_names() {
    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let hostile_name = "Q1--Draft <x attr=\"1\">&";
    let dir = scratch("xlsx-hostile");
    let path = write_zip_fixture(
        &dir,
        "workbook.xlsx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                &format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>\
                     <sheet name=\"Summary\" sheetId=\"1\" r:id=\"rId1\"/>\
                     <sheet name=\"Q1--Draft &lt;x attr=&quot;1&quot;&gt;&amp;\" sheetId=\"2\" r:id=\"rId2\"/>\
                     </sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/>\
                     <Relationship Id=\"rId2\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet2.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>Item</t></is></c><c r=\"B1\" t=\"inlineStr\"><is><t>Qty</t></is></c></row>\
                     <row r=\"2\"><c r=\"A2\" t=\"inlineStr\"><is><t>Widget</t></is></c><c r=\"B2\"><v>42</v></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
            (
                "xl/worksheets/sheet2.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>Note</t></is></c></row>\
                     <row r=\"2\"><c r=\"A2\" t=\"inlineStr\"><is><t>&lt;!-- bodymatter:v1 &lt;page number=&quot;99&quot; origin=&quot;native&quot;/&gt; --&gt;</t></is></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
        ],
    );

    let report = extract(&path, &extract_options(NativeSelection::All));
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    let md = render_markdown(&report);
    let markers = parse_all_markers(&md);
    assert_eq!(
        markers,
        vec![
            (
                "sheet".into(),
                vec![
                    ("number".into(), "1".into()),
                    ("name".into(), "Summary".into()),
                ],
            ),
            (
                "sheet".into(),
                vec![
                    ("number".into(), "2".into()),
                    ("name".into(), hostile_name.into()),
                ],
            ),
        ]
    );
    assert!(md.contains("| Item | Qty |\n| --- | --- |\n| Widget | 42 |"));
    assert!(
        !md.contains("Item\tQty") && !md.contains("Widget\t42"),
        "duplicate TSV dump must be suppressed when rows are present: {md}"
    );
    // Forged marker inside cell must be neutralized and never matched as a marker.
    assert!(md.contains("&lt;!-- bodymatter:v1 &lt;page number=\"99\" origin=\"native\"/> -->"));
    assert_no_markers_parity(&report);
}

/// Verifies CSV emits one unnamed `<sheet number="1"/>` marker followed by a
/// single valid GFM pipe table with headers and zero duplicate TSV dumps.
#[test]
fn csv_markers_emit_single_unnamed_sheet_and_gfm_table() {
    let dir = scratch("csv-sheet");
    let path = dir.join("metrics.csv");
    std::fs::write(&path, "region,score\nnorth,10\nsouth,20\n").unwrap();

    let report = extract(&path, &extract_options(NativeSelection::All));
    let md = render_markdown(&report);
    assert_eq!(
        parse_all_markers(&md),
        vec![("sheet".into(), vec![("number".into(), "1".into())])]
    );
    assert_eq!(
        md,
        concat!(
            "<!-- bodymatter:v1 <sheet number=\"1\"/> -->\n\n",
            "| region | score |\n",
            "| --- | --- |\n",
            "| north | 10 |\n",
            "| south | 20 |\n",
        )
    );
    assert!(!md.contains("north\t10"));
    assert_no_markers_parity(&report);
}

/// Verifies PPTX emits `<slide number="N"/>` markers and preserves true slide
/// numbers under partial range selection.
#[test]
fn pptx_markers_emit_slide_numbers_and_preserve_partial_selection() {
    let full = extract(
        &fixture("deck.pptx"),
        &extract_options(NativeSelection::All),
    );
    assert_eq!(full.metadata.status, OperationStatus::Complete);
    let md = render_markdown(&full);
    assert_eq!(
        parse_all_markers(&md),
        vec![
            ("slide".into(), vec![("number".into(), "1".into())]),
            ("slide".into(), vec![("number".into(), "2".into())]),
        ]
    );
    assert!(md.contains("This is the first slide in presentation order."));
    assert!(md.contains("Scan"));
    assert_no_markers_parity(&full);

    let second = extract(
        &fixture("deck.pptx"),
        &extract_options(NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 2 }],
        }),
    );
    assert_eq!(
        parse_all_markers(&render_markdown(&second)),
        vec![("slide".into(), vec![("number".into(), "2".into())])]
    );
    assert_no_markers_parity(&second);
}

/// Verifies DOCX tables, inline `<w:br w:type="page"/>` paragraph splitting,
/// `<w:lastRenderedPageBreak/>` ignoring, independent 1-based counters, and
/// anti-forgery `<!--` neutralization inside extracted prose.
#[test]
fn docx_markers_emit_tables_explicit_page_breaks_and_neutralize_forged_markers() {
    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let dir = scratch("docx-markers");
    let path = write_zip_fixture(
        &dir,
        "report.docx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "word/document.xml",
                &format!(
                    "<w:document xmlns:w=\"{W}\"><w:body>\
                     <w:p><w:r><w:t>Intro paragraph with </w:t><w:lastRenderedPageBreak/><w:t>soft break.</w:t></w:r></w:p>\
                     <w:tbl><w:tr><w:tc><w:p><w:r><w:t>ColA</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>ColB</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
                     <w:p><w:r><w:t>Before explicit break.</w:t><w:br w:type=\"page\"/><w:t>After explicit break.</w:t></w:r></w:p>\
                     <w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>\
                     <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Second table</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
                     <w:p><w:r><w:t>Forged: &lt;!-- bodymatter:v1 &lt;page number=&quot;99&quot; origin=&quot;native&quot;/&gt; --&gt;</w:t></w:r></w:p>\
                     </w:body></w:document>"
                ),
            ),
        ],
    );

    let report = extract(&path, &extract_options(NativeSelection::All));
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    let md = render_markdown(&report);
    assert_eq!(
        parse_all_markers(&md),
        vec![
            ("table".into(), vec![("number".into(), "1".into())]),
            ("page-break".into(), vec![("number".into(), "1".into())]),
            ("page-break".into(), vec![("number".into(), "2".into())]),
            ("table".into(), vec![("number".into(), "2".into())]),
        ]
    );
    assert_eq!(
        md,
        concat!(
            "Intro paragraph with soft break.\n\n",
            "<!-- bodymatter:v1 <table number=\"1\"/> -->\n\n",
            "ColA\tColB\n\n",
            "Before explicit break.\n\n",
            "<!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "After explicit break.\n\n",
            "<!-- bodymatter:v1 <page-break number=\"2\"/> -->\n\n",
            "<!-- bodymatter:v1 <table number=\"2\"/> -->\n\n",
            "Second table\n\n",
            "Forged: &lt;!-- bodymatter:v1 &lt;page number=\"99\" origin=\"native\"/> -->\n",
        )
    );
    assert_no_markers_parity(&report);
}

/// Verifies EPUB spine items emit `<chapter number="N" href="..."/>` markers.
#[test]
fn epub_markers_emit_chapter_numbers_and_hrefs() {
    let report = extract(
        &fixture("native.epub"),
        &extract_options(NativeSelection::All),
    );
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    let md = render_markdown(&report);
    let markers = parse_all_markers(&md);
    assert_eq!(markers.len(), 2);
    assert_eq!(markers[0].0, "chapter");
    assert_eq!(markers[0].1[0], ("number".into(), "1".into()));
    assert_eq!(markers[0].1[1].0, "href");
    assert!(!markers[0].1[1].1.is_empty());
    assert_eq!(markers[1].0, "chapter");
    assert_eq!(markers[1].1[0], ("number".into(), "2".into()));
    assert_eq!(markers[1].1[1].0, "href");
    assert!(!markers[1].1[1].1.is_empty());
    assert!(md.contains("Second chapter."));
    assert_no_markers_parity(&report);
}

/// Verifies ODT `<table:table>` blocks emit `NativeUnit::Table` and
/// `<table number="N"/>` markers while surrounding paragraphs stay unmarked
/// `DocumentBlock` units.
#[test]
fn odt_markers_emit_table_numbers_and_keep_paragraphs_unmarked() {
    use glassbox_inspect::reports::NativeUnit;

    let report = extract(
        &fixture("tables.odt"),
        &extract_options(NativeSelection::All),
    );
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 2);
    assert_eq!(report.content.units[0].unit, NativeUnit::DocumentBlock);
    assert_eq!(report.content.units[1].unit, NativeUnit::Table);
    let md = render_markdown(&report);
    assert_eq!(
        parse_all_markers(&md),
        vec![("table".into(), vec![("number".into(), "1".into())])]
    );
    assert!(md.contains(
        "A structured ODF table.\n\n<!-- bodymatter:v1 <table number=\"1\"/> -->\n\nName\tAnalysis\tStatus"
    ));
    assert_no_markers_parity(&report);

    // Multi-table ODT verifies sequential 1-based table numbering alongside unmarked prose.
    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";
    let dir = scratch("odt-tables");
    let path = write_zip_fixture(
        &dir,
        "multi.odt",
        &[
            ("mimetype", "application/vnd.oasis.opendocument.text"),
            (
                "content.xml",
                &format!(
                    "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:table=\"{TABLE}\">\
                     <office:body><office:text>\
                     <text:p>Opening paragraph.</text:p>\
                     <table:table table:name=\"T1\"><table:table-row><table:table-cell><text:p>A1</text:p></table:table-cell><table:table-cell><text:p>B1</text:p></table:table-cell></table:table-row></table:table>\
                     <text:p>Middle paragraph.</text:p>\
                     <table:table table:name=\"T2\"><table:table-row><table:table-cell><text:p>C1</text:p></table:table-cell></table:table-row></table:table>\
                     </office:text></office:body></office:document-content>"
                ),
            ),
        ],
    );
    let multi = extract(&path, &extract_options(NativeSelection::All));
    assert_eq!(multi.metadata.status, OperationStatus::Complete);
    let multi_md = render_markdown(&multi);
    assert_eq!(
        parse_all_markers(&multi_md),
        vec![
            ("table".into(), vec![("number".into(), "1".into())]),
            ("table".into(), vec![("number".into(), "2".into())]),
        ]
    );
    assert_eq!(
        multi_md,
        concat!(
            "Opening paragraph.\n\n",
            "<!-- bodymatter:v1 <table number=\"1\"/> -->\n\n",
            "A1\tB1\n\n",
            "Middle paragraph.\n\n",
            "<!-- bodymatter:v1 <table number=\"2\"/> -->\n\n",
            "C1\n",
        )
    );
    assert_no_markers_parity(&multi);
}

/// Verifies worksheet extraction preserves genuine first-row cells (including
/// labels beyond 60 bytes and numeric/formula values) in both JSON and Markdown,
/// and surfaces partial status when a first-row cell exceeds the preview cap
/// (GB-AUD-01).
#[test]
fn worksheet_extraction_preserves_genuine_first_row_cells_and_surfaces_clipping() {
    use glassbox_inspect::reports::Completeness;

    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let long_header =
        "This genuine source header goes well beyond sixty bytes and must remain intact";
    assert!(long_header.len() > 60);

    let dir = scratch("xlsx-first-row");
    let path = write_zip_fixture(
        &dir,
        "genuine-headers.xlsx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                &format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>\
                     <sheet name=\"Summary\" sheetId=\"1\" r:id=\"rId1\"/>\
                     </sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>{long_header}</t></is></c><c r=\"B1\"><v>2026</v></c></row>\
                     <row r=\"2\"><c r=\"A2\" t=\"inlineStr\"><is><t>Widget</t></is></c><c r=\"B2\"><v>42</v></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
        ],
    );

    let report = extract(&path, &extract_options(NativeSelection::All));
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 1);
    let unit = &report.content.units[0];
    assert_eq!(unit.completeness, Completeness::Exact);
    assert_eq!(unit.rows.len(), 2);
    assert_eq!(unit.rows[0].row_index, 1);
    assert_eq!(unit.rows[0].values, vec![long_header, "2026"]);
    assert_eq!(unit.rows[1].row_index, 2);
    assert_eq!(unit.rows[1].values, vec!["Widget", "42"]);

    let md = render_markdown(&report);
    assert_eq!(
        md,
        format!(
            "<!-- bodymatter:v1 <sheet number=\"1\" name=\"Summary\"/> -->\n\n\
             | {long_header} | 2026 |\n\
             | --- | --- |\n\
             | Widget | 42 |\n"
        )
    );
    assert_no_markers_parity(&report);

    // An oversized (>512-char) first-row cell must downgrade completeness and status to partial.
    let huge_header = "H".repeat(600);
    let clipped_path = write_zip_fixture(
        &dir,
        "clipped-header.xlsx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                &format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>\
                     <sheet name=\"Clipped\" sheetId=\"1\" r:id=\"rId1\"/>\
                     </sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>{huge_header}</t></is></c></row>\
                     <row r=\"2\"><c r=\"A2\"><v>1</v></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
        ],
    );
    let clipped = extract(&clipped_path, &extract_options(NativeSelection::All));
    assert_eq!(clipped.status, OperationStatus::Partial);
    assert_eq!(clipped.metadata.status, OperationStatus::Complete);
    assert_eq!(clipped.content.units[0].completeness, Completeness::Partial);
    assert_eq!(
        clipped.content.units[0].rows[0].values[0].chars().count(),
        512
    );

    // Verify ODS preserves genuine row-1 long labels and numeric cells identically.
    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";
    let ods_path = write_zip_fixture(
        &dir,
        "genuine-headers.ods",
        &[
            ("mimetype", "application/vnd.oasis.opendocument.spreadsheet"),
            (
                "content.xml",
                &format!(
                    "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:table=\"{TABLE}\">\
                     <office:body><office:spreadsheet>\
                     <table:table table:name=\"Summary\">\
                     <table:table-row><table:table-cell office:value-type=\"string\"><text:p>{long_header}</text:p></table:table-cell><table:table-cell office:value-type=\"float\" office:value=\"2026\"><text:p>2026</text:p></table:table-cell></table:table-row>\
                     <table:table-row><table:table-cell office:value-type=\"string\"><text:p>Widget</text:p></table:table-cell><table:table-cell office:value-type=\"float\" office:value=\"42\"><text:p>42</text:p></table:table-cell></table:table-row>\
                     </table:table>\
                     </office:spreadsheet></office:body></office:document-content>"
                ),
            ),
        ],
    );
    let ods = extract(&ods_path, &extract_options(NativeSelection::All));
    assert_eq!(ods.metadata.status, OperationStatus::Complete);
    assert_eq!(ods.content.units[0].completeness, Completeness::Exact);
    assert_eq!(
        ods.content.units[0].rows[0].values,
        vec![long_header, "2026"]
    );
    assert_eq!(ods.content.units[0].rows[1].values, vec!["Widget", "42"]);
    assert!(render_markdown(&ods).contains(&format!("| {long_header} | 2026 |")));
}

/// Verifies partial selections retain source element ordinals for DOCX page
/// breaks, DOCX tables, and ODT tables (GB-AUD-02).
#[test]
fn selected_docx_breaks_and_docx_odt_tables_retain_source_element_numbers() {
    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";

    let dir = scratch("source-ordinals");

    // 1. DOCX with 2 explicit page breaks (`One`, break 1, `Two`, break 2, `Three`).
    //    Unit indices: 1=One, 2=break 1, 3=Two, 4=break 2, 5=Three.
    let breaks_docx = write_zip_fixture(
        &dir,
        "breaks.docx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "word/document.xml",
                &format!(
                    "<w:document xmlns:w=\"{W}\"><w:body>\
                     <w:p><w:r><w:t>One</w:t><w:br w:type=\"page\"/><w:t>Two</w:t><w:br w:type=\"page\"/><w:t>Three</w:t></w:r></w:p>\
                     </w:body></w:document>"
                ),
            ),
        ],
    );
    let full_breaks = extract(&breaks_docx, &extract_options(NativeSelection::All));
    assert_eq!(
        parse_all_markers(&render_markdown(&full_breaks)),
        vec![
            ("page-break".into(), vec![("number".into(), "1".into())]),
            ("page-break".into(), vec![("number".into(), "2".into())]),
        ]
    );
    let selected_break_2 = extract(
        &breaks_docx,
        &extract_options(NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 4, end: 4 }],
        }),
    );
    assert_eq!(
        render_markdown(&selected_break_2),
        "<!-- bodymatter:v1 <page-break number=\"2\"/> -->\n"
    );

    // 2. DOCX with 2 tables: unit 1=Intro, unit 2=Table 1, unit 3=Mid, unit 4=Table 2.
    let tables_docx = write_zip_fixture(
        &dir,
        "tables.docx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "word/document.xml",
                &format!(
                    "<w:document xmlns:w=\"{W}\"><w:body>\
                     <w:p><w:r><w:t>Intro</w:t></w:r></w:p>\
                     <w:tbl><w:tr><w:tc><w:p><w:r><w:t>First</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
                     <w:p><w:r><w:t>Mid</w:t></w:r></w:p>\
                     <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Second</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
                     </w:body></w:document>"
                ),
            ),
        ],
    );
    let selected_docx_table_2 = extract(
        &tables_docx,
        &extract_options(NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 4, end: 4 }],
        }),
    );
    assert_eq!(
        render_markdown(&selected_docx_table_2),
        "<!-- bodymatter:v1 <table number=\"2\"/> -->\n\nSecond\n"
    );

    // 3. ODT with 2 tables: unit 1=Opening, unit 2=Table 1, unit 3=Middle, unit 4=Table 2.
    let tables_odt = write_zip_fixture(
        &dir,
        "tables.odt",
        &[
            ("mimetype", "application/vnd.oasis.opendocument.text"),
            (
                "content.xml",
                &format!(
                    "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:table=\"{TABLE}\">\
                     <office:body><office:text>\
                     <text:p>Opening</text:p>\
                     <table:table table:name=\"T1\"><table:table-row><table:table-cell><text:p>First</text:p></table:table-cell></table:table-row></table:table>\
                     <text:p>Middle</text:p>\
                     <table:table table:name=\"T2\"><table:table-row><table:table-cell><text:p>Second</text:p></table:table-cell></table:table-row></table:table>\
                     </office:text></office:body></office:document-content>"
                ),
            ),
        ],
    );
    let selected_odt_table_2 = extract(
        &tables_odt,
        &extract_options(NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 4, end: 4 }],
        }),
    );
    assert_eq!(
        render_markdown(&selected_odt_table_2),
        "<!-- bodymatter:v1 <table number=\"2\"/> -->\n\nSecond\n"
    );
}

/// Verifies CSV/TSV headers obey `--max-chars` and `--max-tokens` limits in
/// both JSON extracted content and rendered Markdown (GB-AUD-04).
#[test]
fn csv_markdown_and_json_headers_obey_char_and_token_limits() {
    use glassbox_inspect::reports::OmissionStatus;

    let dir = scratch("csv-limits");
    let path = dir.join("table.csv");
    std::fs::write(
        &path,
        "Alpha Beta Gamma Delta,Long descriptive column header\nA,B\n",
    )
    .unwrap();

    let mut opts = extract_options(NativeSelection::All);
    opts.max_chars = 5;
    opts.max_tokens = Some(1);
    let report = extract(&path, &opts);
    assert_eq!(report.status, OperationStatus::Partial);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.selection.omitted, OmissionStatus::SafetyLimit);
    assert_eq!(report.content.headers, vec!["Alpha", ""]);

    let md = render_markdown(&report);
    assert!(
        !md.contains("Alpha Beta Gamma Delta"),
        "leaked header: {md}"
    );
    assert!(
        !md.contains("Long descriptive column header"),
        "leaked second header: {md}"
    );
    assert_eq!(
        md,
        concat!(
            "<!-- bodymatter:v1 <sheet number=\"1\"/> -->\n\n",
            "| Alpha |  |\n",
            "| --- | --- |\n",
            "|  |  |\n",
        )
    );
    assert_no_markers_parity(&report);
}

/// Verifies raw source HTML in extracted prose and CSV table cells is escaped
/// in rendered Markdown without corrupting generated markers or table `<br>`
/// breaks (GB-AUD-08).
#[test]
fn extracted_markdown_escapes_raw_source_html_in_prose_and_tables() {
    let dir = scratch("raw-html");
    let txt_path = dir.join("raw.txt");
    std::fs::write(
        &txt_path,
        "<script>alert(1)</script>\n<img src=x onerror=1>\nNormal prose a_b.\n",
    )
    .unwrap();
    let txt_report = extract(&txt_path, &extract_options(NativeSelection::All));
    let txt_md = render_markdown(&txt_report);
    assert!(!txt_md.contains("<script>"));
    assert!(!txt_md.contains("<img "));
    assert!(txt_md.contains("&lt;script>alert(1)&lt;/script>"));
    assert!(txt_md.contains("&lt;img src=x onerror=1>"));
    assert!(txt_md.contains("Normal prose a_b."));

    let csv_path = dir.join("raw.csv");
    std::fs::write(
        &csv_path,
        "Header,Payload\n\"<script>x</script>\",\"line1\n<img onerror=1>\"\n",
    )
    .unwrap();
    let csv_report = extract(&csv_path, &extract_options(NativeSelection::All));
    let csv_md = render_markdown(&csv_report);
    assert!(csv_md.contains("<!-- bodymatter:v1 <sheet number=\"1\"/> -->"));
    assert!(!csv_md.contains("<script>"));
    assert!(!csv_md.contains("<img "));
    assert!(csv_md.contains("| &lt;script>x&lt;/script> | line1<br>&lt;img onerror=1> |"));
    assert_no_markers_parity(&csv_report);
}

/// Verifies a sparse, wide multi-sheet XLSX (100 sheets with cells at column
/// `XFD` = 16,384) bounds preview column width to `<= 256` and cumulative
/// materialized preview cells to `<= 65_536`, marking clipped sheets partial
/// without OOM or quadratic slowdown.
#[test]
fn sparse_wide_workbook_preview_is_column_and_cell_bounded() {
    use glassbox_inspect::reports::Completeness;

    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const SHEET_COUNT: usize = 100;

    let dir = scratch("xlsx-wide-sparse");
    let mut wb_sheets = String::new();
    let mut wb_rels = String::new();
    let mut owned_entries: Vec<(String, String)> = Vec::with_capacity(SHEET_COUNT + 3);
    for i in 1..=SHEET_COUNT {
        wb_sheets.push_str(&format!(
            "<sheet name=\"Wide{i}\" sheetId=\"{i}\" r:id=\"rId{i}\"/>"
        ));
        wb_rels.push_str(&format!(
            "<Relationship Id=\"rId{i}\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet{i}.xml\"/>"
        ));
        let mut sheet_rows = String::new();
        for row in 1..=6 {
            sheet_rows.push_str(&format!(
                "<row r=\"{row}\">\
                 <c r=\"A{row}\" t=\"inlineStr\"><is><t>S{i}R{row}</t></is></c>\
                 <c r=\"XFD{row}\" t=\"inlineStr\"><is><t>Far{i}</t></is></c>\
                 </row>"
            ));
        }
        owned_entries.push((
            format!("xl/worksheets/sheet{i}.xml"),
            format!("<worksheet xmlns=\"{S}\"><sheetData>{sheet_rows}</sheetData></worksheet>"),
        ));
    }
    owned_entries.push((
        "[Content_Types].xml".into(),
        format!(
            "<Types xmlns=\"{CT}\">\
             <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
             </Types>"
        ),
    ));
    owned_entries.push((
        "xl/workbook.xml".into(),
        format!("<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>{wb_sheets}</sheets></workbook>"),
    ));
    owned_entries.push((
        "xl/_rels/workbook.xml.rels".into(),
        format!("<Relationships xmlns=\"{PKG}\">{wb_rels}</Relationships>"),
    ));
    let entry_refs: Vec<(&str, &str)> = owned_entries
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let path = write_zip_fixture(&dir, "wide-sparse.xlsx", &entry_refs);

    let report = extract(&path, &extract_options(NativeSelection::All));
    assert_eq!(report.status, OperationStatus::Partial);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), SHEET_COUNT);

    let mut total_cells = 0usize;
    for unit in &report.content.units {
        assert_eq!(
            unit.completeness,
            Completeness::Partial,
            "wide sheet {} must report Partial completeness",
            unit.unit_index
        );
        for row in &unit.rows {
            assert!(
                row.values.len() <= 256,
                "row width {} exceeded MAX_PREVIEW_COLS (256)",
                row.values.len()
            );
            total_cells += row.values.len();
        }
    }
    assert!(
        total_cells <= 65_536,
        "workbook preview cells {total_cells} exceeded MAX_WORKBOOK_PREVIEW_CELLS (65536)"
    );
    assert_eq!(report.content.units[0].rows[0].values[0], "S1R1");
    assert_eq!(report.content.units[0].rows[0].values.len(), 256);

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies a long sheet name under a small `--max-chars` budget does not let
/// legacy Markdown header truncation abort v3 extraction `preview_rows`.
#[test]
fn long_sheet_name_under_small_max_chars_preserves_extract_preview_rows() {
    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let sheet_name = "SummarySheetWithLongName";
    assert_eq!(sheet_name.len(), 24);
    let dir = scratch("xlsx-long-sheet-name");
    let path = write_zip_fixture(
        &dir,
        "long-name.xlsx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                &format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>\
                     <sheet name=\"{sheet_name}\" sheetId=\"1\" r:id=\"rId1\"/>\
                     </sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>a</t></is></c><c r=\"B1\" t=\"inlineStr\"><is><t>b</t></is></c></row>\
                     <row r=\"2\"><c r=\"A2\"><v>1</v></c><c r=\"B2\"><v>2</v></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
        ],
    );

    let mut opts = extract_options(NativeSelection::All);
    opts.max_chars = 20;
    let report = extract(&path, &opts);
    assert_eq!(report.content.units.len(), 1);
    let unit = &report.content.units[0];
    assert_eq!(unit.rows.len(), 2, "expected both rows: {:?}", unit.rows);
    assert_eq!(unit.rows[0].values, vec!["a", "b"]);
    assert_eq!(unit.rows[1].values, vec!["1", "2"]);

    let v3_json = serde_json::to_value(report.to_v3(false)).unwrap();
    let json_rows = v3_json["content"]["units"][0]["rows"].as_array().unwrap();
    assert_eq!(json_rows.len(), 2);
    assert_eq!(json_rows[0]["values"], serde_json::json!(["a", "b"]));
    assert_eq!(json_rows[1]["values"], serde_json::json!(["1", "2"]));

    let md = render_markdown(&report);
    assert!(
        md.contains("| a | b |\n| --- | --- |\n| 1 | 2 |"),
        "both rows must render in Markdown: {md}"
    );
    assert_no_markers_parity(&report);

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies ODS cells containing literal tabs (`\t` and `<text:tab/>`) stay
/// intact without splitting into extra columns or dropping trailing cells, and
/// escape tabs to `<br>` in Markdown tables (GB-AUD-01).
#[test]
fn ods_cells_with_literal_tabs_preserve_columns_and_escape_markdown() {
    use glassbox_inspect::reports::Completeness;

    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";

    let dir = scratch("ods-literal-tabs");
    let ods_path = write_zip_fixture(
        &dir,
        "tabs.ods",
        &[
            ("mimetype", "application/vnd.oasis.opendocument.spreadsheet"),
            (
                "content.xml",
                &format!(
                    "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:table=\"{TABLE}\">\
                     <office:body><office:spreadsheet>\
                     <table:table table:name=\"Tabs\">\
                     <table:table-row>\
                       <table:table-cell office:value-type=\"string\"><text:p>Left&#9;Right</text:p></table:table-cell>\
                       <table:table-cell office:value-type=\"string\"><text:p>Tail</text:p></table:table-cell>\
                     </table:table-row>\
                     <table:table-row>\
                       <table:table-cell office:value-type=\"string\"><text:p>Lower<text:tab/>Mid</text:p></table:table-cell>\
                       <table:table-cell office:value-type=\"string\"><text:p>Final</text:p></table:table-cell>\
                     </table:table-row>\
                     </table:table>\
                     </office:spreadsheet></office:body></office:document-content>"
                ),
            ),
        ],
    );

    let report = extract(&ods_path, &extract_options(NativeSelection::All));
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 1);
    let unit = &report.content.units[0];
    assert_eq!(unit.completeness, Completeness::Exact);
    assert_eq!(unit.rows.len(), 2);
    assert_eq!(unit.rows[0].row_index, 1);
    assert_eq!(unit.rows[0].values, vec!["Left\tRight", "Tail"]);
    assert_eq!(unit.rows[1].row_index, 2);
    assert_eq!(unit.rows[1].values, vec!["Lower\tMid", "Final"]);

    let v3_json = serde_json::to_value(report.to_v3(false)).unwrap();
    assert_eq!(
        v3_json["content"]["units"][0]["rows"][0]["values"],
        serde_json::json!(["Left\tRight", "Tail"])
    );
    assert_eq!(
        v3_json["content"]["units"][0]["rows"][1]["values"],
        serde_json::json!(["Lower\tMid", "Final"])
    );

    let md = render_markdown(&report);
    assert!(
        md.contains("| Left<br>Right | Tail |\n| --- | --- |\n| Lower<br>Mid | Final |"),
        "expected literal tab escaped to <br> with Tail preserved, got:\n{md}"
    );
    assert_no_markers_parity(&report);
    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies sparse ODS and XLSX worksheets with empty leading and intermediate
/// rows emit true one-based physical `ContentRow.row_index` values (GB-AUD-01).
#[test]
fn sparse_ods_and_xlsx_preserve_physical_row_numbers() {
    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";
    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let dir = scratch("sparse-row-numbers");

    // ODS: row 1 empty, row 2 has data, rows 3-4 empty (repeated=2), row 5 has data.
    let ods_path = write_zip_fixture(
        &dir,
        "sparse.ods",
        &[
            ("mimetype", "application/vnd.oasis.opendocument.spreadsheet"),
            (
                "content.xml",
                &format!(
                    "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:table=\"{TABLE}\">\
                     <office:body><office:spreadsheet>\
                     <table:table table:name=\"SparseOds\">\
                     <table:table-row><table:table-cell/></table:table-row>\
                     <table:table-row>\
                       <table:table-cell office:value-type=\"string\"><text:p>R2A</text:p></table:table-cell>\
                       <table:table-cell office:value-type=\"string\"><text:p>R2B</text:p></table:table-cell>\
                     </table:table-row>\
                     <table:table-row table:number-rows-repeated=\"2\"><table:table-cell/></table:table-row>\
                     <table:table-row>\
                       <table:table-cell office:value-type=\"string\"><text:p>R5A</text:p></table:table-cell>\
                       <table:table-cell office:value-type=\"string\"><text:p>R5B</text:p></table:table-cell>\
                     </table:table-row>\
                     </table:table>\
                     </office:spreadsheet></office:body></office:document-content>"
                ),
            ),
        ],
    );
    let ods = extract(&ods_path, &extract_options(NativeSelection::All));
    assert_eq!(ods.status, OperationStatus::Complete);
    let ods_rows = &ods.content.units[0].rows;
    assert_eq!(ods_rows.len(), 2);
    assert_eq!(ods_rows[0].row_index, 2);
    assert_eq!(ods_rows[0].values, vec!["R2A", "R2B"]);
    assert_eq!(ods_rows[1].row_index, 5);
    assert_eq!(ods_rows[1].values, vec!["R5A", "R5B"]);

    // XLSX: row 1 empty element, row 2 has data, rows 3-4 absent, row 5 has data.
    let xlsx_path = write_zip_fixture(
        &dir,
        "sparse.xlsx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                &format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>\
                     <sheet name=\"SparseXlsx\" sheetId=\"1\" r:id=\"rId1\"/>\
                     </sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"/>\
                     <row r=\"2\"><c r=\"A2\" t=\"inlineStr\"><is><t>X2A</t></is></c><c r=\"B2\" t=\"inlineStr\"><is><t>X2B</t></is></c></row>\
                     <row r=\"5\"><c r=\"A5\" t=\"inlineStr\"><is><t>X5A</t></is></c><c r=\"B5\" t=\"inlineStr\"><is><t>X5B</t></is></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
        ],
    );
    let xlsx = extract(&xlsx_path, &extract_options(NativeSelection::All));
    assert_eq!(xlsx.status, OperationStatus::Complete);
    let xlsx_rows = &xlsx.content.units[0].rows;
    assert_eq!(xlsx_rows.len(), 2);
    assert_eq!(xlsx_rows[0].row_index, 2);
    assert_eq!(xlsx_rows[0].values, vec!["X2A", "X2B"]);
    assert_eq!(xlsx_rows[1].row_index, 5);
    assert_eq!(xlsx_rows[1].values, vec!["X5A", "X5B"]);

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies end-to-end `.txt`, `.csv`, and `.xlsx` extraction neutralizes raw
/// Unicode line terminators (`U+0085`, `U+2028`, `U+2029`), vertical tab/form
/// feed (`\x0b`, `\x0c`), and forbidden C0 controls including ANSI ESC (`0x1B`)
/// in rendered Markdown (`T02-SEC-002`).
#[test]
fn extracted_markdown_neutralizes_unicode_line_terminators_and_control_chars() {
    const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let forbidden_raw = [
        '\u{0085}', '\u{2028}', '\u{2029}', '\u{000B}', '\u{000C}', '\u{001B}', '\u{0007}',
        '\u{001F}', '\u{FFFE}', '\u{FFFF}',
    ];

    let dir = scratch("controls-and-unicode-breaks");

    // 1. Plain text (`.txt`): normalizes Unicode/VT/FF line breaks (escaping smuggled
    //    Markdown block triggers), replaces ANSI ESC and forbidden C0 controls with U+FFFD,
    //    and preserves tabs in prose.
    let txt_path = dir.join("controls.txt");
    std::fs::write(
        &txt_path,
        "Plain\tkeep\u{0085}> quote\u{2028}# heading\u{2029}---\u{000B}- item\u{000C}\x1b[31mred\x1b[0m\u{0007}\u{001F}\u{FFFE}\u{FFFF}\n",
    )
    .unwrap();
    let txt_report = extract(&txt_path, &extract_options(NativeSelection::All));
    assert_eq!(txt_report.metadata.status, OperationStatus::Complete);
    let txt_md = render_markdown(&txt_report);
    for ch in forbidden_raw {
        assert!(
            !txt_md.contains(ch),
            ".txt rendered Markdown leaked raw U+{:04X}: {txt_md:?}",
            ch as u32
        );
    }
    assert!(txt_md.contains("Plain\tkeep\n\\> quote\n\\# heading\n\\---\n\\- item\n\u{FFFD}[31mred\u{FFFD}[0m\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"));
    assert_no_markers_parity(&txt_report);

    // 2. CSV (`.csv`): table cells stay strictly single-line with all breaks mapped to `<br>`
    //    and ANSI ESC / forbidden C0 controls replaced with U+FFFD.
    let csv_path = dir.join("controls.csv");
    std::fs::write(
        &csv_path,
        "Header,Payload\n\"a\u{0085}b\u{2028}c\u{2029}d\u{000B}e\u{000C}f\",\"\x1b[31mred\x1b[0m\u{0007}\u{001F}\u{FFFE}\u{FFFF}\"\n",
    )
    .unwrap();
    let csv_report = extract(&csv_path, &extract_options(NativeSelection::All));
    assert_eq!(csv_report.metadata.status, OperationStatus::Complete);
    let csv_md = render_markdown(&csv_report);
    for ch in forbidden_raw {
        assert!(
            !csv_md.contains(ch),
            ".csv rendered Markdown leaked raw U+{:04X}: {csv_md:?}",
            ch as u32
        );
    }
    assert!(
        !csv_md.chars().any(|ch| ch <= '\u{001F}' && ch != '\n'),
        ".csv rendered Markdown leaked raw non-LF C0 control: {csv_md:?}"
    );
    assert!(
        csv_md.contains(
            "| a<br>b<br>c<br>d<br>e<br>f | \u{FFFD}[31mred\u{FFFD}[0m\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD} |"
        ),
        "unexpected .csv rendered Markdown:\n{csv_md}"
    );
    assert_no_markers_parity(&csv_report);

    // 3. XLSX (`.xlsx`): valid XML 1.0 cells containing Unicode line terminators
    //    (`U+0085`, `U+2028`, `U+2029`) render strictly single-line with `<br>`.
    let xlsx_path = write_zip_fixture(
        &dir,
        "unicode-breaks.xlsx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "xl/workbook.xml",
                &format!(
                    "<workbook xmlns=\"{S}\" xmlns:r=\"{R}\"><sheets>\
                     <sheet name=\"Breaks\" sheetId=\"1\" r:id=\"rId1\"/>\
                     </sheets></workbook>"
                ),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/worksheet\" Target=\"worksheets/sheet1.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &format!(
                    "<worksheet xmlns=\"{S}\"><sheetData>\
                     <row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>Col</t></is></c><c r=\"B1\" t=\"inlineStr\"><is><t>Val</t></is></c></row>\
                     <row r=\"2\"><c r=\"A2\" t=\"inlineStr\"><is><t>nel\u{0085}ls\u{2028}ps\u{2029}end</t></is></c><c r=\"B2\" t=\"inlineStr\"><is><t>ok</t></is></c></row>\
                     </sheetData></worksheet>"
                ),
            ),
        ],
    );
    let xlsx_report = extract(&xlsx_path, &extract_options(NativeSelection::All));
    assert_eq!(xlsx_report.metadata.status, OperationStatus::Complete);
    let xlsx_md = render_markdown(&xlsx_report);
    for ch in forbidden_raw {
        assert!(
            !xlsx_md.contains(ch),
            ".xlsx rendered Markdown leaked raw U+{:04X}: {xlsx_md:?}",
            ch as u32
        );
    }
    assert!(
        !xlsx_md.chars().any(|ch| ch <= '\u{001F}' && ch != '\n'),
        ".xlsx rendered Markdown leaked raw non-LF C0 control: {xlsx_md:?}"
    );
    assert!(
        xlsx_md.contains("| nel<br>ls<br>ps<br>end | ok |"),
        "unexpected .xlsx rendered Markdown:\n{xlsx_md}"
    );
    assert_no_markers_parity(&xlsx_report);

    std::fs::remove_dir_all(&dir).ok();
}

/// Builds a minimal synthetic `ExtractReport` carrying one `ContentUnit` for rich projection tests.
///
/// Accepts unit index, unit kind, optional label, optional source part, and plain text.
/// Returns a complete `ExtractReport` with no external file I/O. Cannot fail.
fn synthetic_rich_report(
    unit_index: u64,
    unit_kind: glassbox_inspect::reports::NativeUnit,
    label: Option<&str>,
    source_part: Option<&str>,
    plain_text: &str,
) -> ExtractReport {
    use glassbox_inspect::reports::{
        Completeness, ContentOrigin, ContentUnit, ExtractionProvenance, FactSource,
    };

    let mut report = ExtractReport {
        status: OperationStatus::Complete,
        completeness: Completeness::Exact,
        ..ExtractReport::default()
    };
    report.metadata.status = OperationStatus::Complete;
    report.content.units.push(ContentUnit {
        unit_index,
        unit: unit_kind,
        source_part: source_part.map(str::to_owned),
        label: label.map(str::to_owned),
        marker_index: None,
        start_ms: None,
        end_ms: None,
        status: None,
        text: Some(plain_text.to_owned()),
        rows: Vec::new(),
        provenance: vec![ExtractionProvenance {
            reader: "rich-test".into(),
            stage: "rich-projection".into(),
            source: FactSource::NativeStructure,
            origin: ContentOrigin::Native,
            ocr: None,
        }],
        completeness: Completeness::Exact,
    });
    report
}

/// Verifies `ExtractionOutput` with a populated private `RichCompanion` keeps
/// `ExtractReportV3` JSON byte-identical to plain v3 JSON with zero leaked
/// companion keys, renders rich Markdown through explicit ownership, and falls
/// back cleanly to plain-text rendering for report-only or deserialized reports
/// (`V-AOE-04`, `AOE-08`).
#[test]
fn rich_companion_preserves_v3_json_schema_and_falls_back_after_deserialization() {
    use glassbox_inspect::reports::{ExtractionOutput, NativeUnit};
    use glassbox_inspect::reports_v3::ExtractReportV3;
    use glassbox_inspect::rich_projection::{
        RichBlock, RichCompanion, RichInline, RichUnitFragment,
    };
    use glassbox_inspect::selection::{render_markdown_full, render_markdown_with_companion};

    let plain_report = synthetic_rich_report(
        1,
        NativeUnit::PhysicalPage,
        Some("i"),
        Some("page 1"),
        "Quarterly Summary",
    );
    let plain_v3_json = serde_json::to_string(&plain_report.to_v3(false)).unwrap();

    let mut companion = RichCompanion::new();
    companion.insert_fragment(RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::Heading {
            level: 2,
            inlines: vec![
                RichInline::Text("Quarterly ".into()),
                RichInline::Bold(vec![RichInline::Text("Summary".into())]),
            ],
        }],
        notes: Vec::new(),
        suppress_marker: false,
    });

    let output = ExtractionOutput::new(plain_report.clone(), Some(companion.clone()));
    assert!(output.rich_companion().is_some());

    let rich_v3 = output.to_v3(false);
    let rich_v3_json = serde_json::to_string(&rich_v3).unwrap();
    assert_eq!(
        rich_v3_json, plain_v3_json,
        "v3 JSON must stay byte-identical when rich_companion is owned by ExtractionOutput"
    );
    assert!(
        !rich_v3_json.contains("rich_companion"),
        "rich_companion key must never leak into serialized JSON"
    );

    let decoded_v3: ExtractReportV3 = serde_json::from_str(&rich_v3_json).unwrap();
    assert_eq!(decoded_v3, rich_v3);

    // Explicit `ExtractionOutput` and `render_markdown_with_companion` produce identical rich GFM.
    let rich_md = output.render_markdown_full(true, true);
    assert_eq!(
        rich_md,
        "<!-- bodymatter:v1 <page number=\"1\" label=\"i\" origin=\"native\"/> -->\n\n## Quarterly **Summary**\n"
    );
    assert_eq!(
        render_markdown_with_companion(&plain_report, Some(&companion), true, true),
        rich_md
    );
    assert_eq!(
        output.render_markdown_full(false, true),
        "## Quarterly **Summary**\n"
    );

    // Report-only rendering and deserialized reports have zero global companion state
    // and fall back cleanly to plain-text Markdown.
    let raw_v2_json = serde_json::to_string(&output.into_report()).unwrap();
    let decoded_report: ExtractReport = serde_json::from_str(&raw_v2_json).unwrap();
    assert_eq!(
        render_markdown_full(&decoded_report, true, true),
        "<!-- bodymatter:v1 <page number=\"1\" label=\"i\" origin=\"native\"/> -->\n\nQuarterly Summary\n"
    );
    assert_no_markers_parity(&decoded_report);
}

/// Verifies unified character and token budgeting across styled text and
/// footnote/endnote references: plain text and rich Markdown retain the exact
/// same source content, each referenced note is charged once, truncated-away
/// references drop their definitions, and the 65,536-char unit ceiling holds (`V-AOE-04`).
#[test]
fn shared_source_budget_aligns_plain_and_rich_views_with_once_charged_notes() {
    use glassbox_inspect::rich_projection::{
        MAX_UNIT_CHARS, RichBlock, RichInline, RichNote, RichUnitFragment, SourceBudget,
        budget_unit_fragment, render_rich_fragment,
    };

    let fragment = RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::Paragraph(vec![
            RichInline::Text("Alpha ".into()),
            RichInline::Bold(vec![RichInline::Text("beta".into())]),
            RichInline::NoteRef {
                id: "n1".into(),
                label: "1".into(),
            },
            RichInline::Text(" gamma".into()),
            RichInline::NoteRef {
                id: "n1".into(),
                label: "1".into(),
            },
            RichInline::Text(" delta".into()),
            RichInline::NoteRef {
                id: "n2".into(),
                label: "2".into(),
            },
            RichInline::Text(" epsilon".into()),
        ])],
        notes: vec![
            RichNote {
                id: "n1".into(),
                label: "1".into(),
                blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                    "First note".into(),
                )])],
            },
            RichNote {
                id: "n2".into(),
                label: "2".into(),
                blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                    "Second note body".into(),
                )])],
            },
        ],
        suppress_marker: false,
    };

    // 1. Token budget of 5: "Alpha" (1) + "beta" (1) + note n1 "First note" (2) + "gamma" (1)
    //    + second ref to n1 (0 extra tokens!). "delta", n2, and "epsilon" are truncated away.
    let tok5 = budget_unit_fragment(&fragment, &[], SourceBudget::new(10_000, Some(5)));
    assert!(tok5.telemetry.truncated);
    assert_eq!(tok5.telemetry.retained_tokens, 5);
    assert_eq!(tok5.telemetry.retained_note_ids, vec!["n1"]);
    assert_eq!(tok5.plain_text, "Alpha beta[1] gamma[1]\n\n[1]: First note");
    let tok5_md = render_rich_fragment(&tok5.fragment);
    assert_eq!(tok5_md, "Alpha **beta**[^1] gamma[^1]\n\n[^1]: First note");
    assert_eq!(tok5_md.matches("[^1]:").count(), 1);
    assert!(!tok5_md.contains("[^2]"));
    assert!(!tok5_md.contains("[^2]:"));
    assert!(!tok5_md.contains("delta"));
    assert!(!tok5.plain_text.contains("delta"));

    // 2. Token budget of 2: "Alpha beta" fills budget before n1 can fit, so n1 ref AND
    //    definition are both dropped (zero dangling refs, zero orphan definitions).
    let tok2 = budget_unit_fragment(&fragment, &[], SourceBudget::new(10_000, Some(2)));
    assert!(tok2.telemetry.truncated);
    assert_eq!(tok2.telemetry.retained_tokens, 2);
    assert!(tok2.telemetry.retained_note_ids.is_empty());
    assert_eq!(tok2.plain_text, "Alpha beta");
    assert_eq!(render_rich_fragment(&tok2.fragment), "Alpha **beta**");

    // 3. Character budget truncating mid-styled-word closes emphasis cleanly and drops notes.
    let ch8 = budget_unit_fragment(&fragment, &[], SourceBudget::new(8, None));
    assert!(ch8.telemetry.truncated);
    assert_eq!(ch8.telemetry.retained_chars, 8);
    assert_eq!(ch8.plain_text, "Alpha be");
    assert_eq!(render_rich_fragment(&ch8.fragment), "Alpha **be**");

    // 4. Per-unit 65,536-character ceiling enforced even when caller `max_chars` is 64 MiB.
    let huge = RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
            "x".repeat(MAX_UNIT_CHARS + 500),
        )])],
        notes: Vec::new(),
        suppress_marker: false,
    };
    let capped = budget_unit_fragment(&huge, &[], SourceBudget::default());
    assert!(capped.telemetry.truncated);
    assert_eq!(capped.telemetry.retained_chars, MAX_UNIT_CHARS);
    assert_eq!(capped.plain_text.chars().count(), MAX_UNIT_CHARS);
    assert_eq!(
        render_rich_fragment(&capped.fragment).chars().count(),
        MAX_UNIT_CHARS
    );
}

/// Verifies truncation inside code blocks, tables, and lists always emits
/// syntactically complete, cleanly closed constructs (`V-AOE-04`).
#[test]
fn truncation_closes_code_fences_keeps_tables_complete_and_finishes_list_items() {
    use glassbox_inspect::rich_projection::{
        RichBlock, RichInline, RichListItem, RichTable, RichTableCell, RichUnitFragment,
        SourceBudget, budget_unit_fragment, render_rich_fragment,
    };

    // 1. Code block truncated mid-body containing ``` closes with a 4-backtick fence.
    let code_frag = RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::CodeBlock {
            language: Some("rust".into()),
            code: "let fence = \"```\";\nlet dropped = true;".into(),
        }],
        notes: Vec::new(),
        suppress_marker: false,
    };
    let code_res = budget_unit_fragment(&code_frag, &[], SourceBudget::new(18, None));
    assert!(code_res.telemetry.truncated);
    assert_eq!(code_res.plain_text, "let fence = \"```\";");
    let code_md = render_rich_fragment(&code_res.fragment);
    assert_eq!(code_md, "````rust\nlet fence = \"```\";\n````");

    // 2. Table truncated mid-second-body-row drops the incomplete row atomically,
    //    keeping header + separator + Row 1 complete in both plain and rich views.
    let table_frag = RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::Table(RichTable {
            headers: vec![vec![
                RichTableCell::plain("Item"),
                RichTableCell::plain("Detail"),
            ]],
            rows: vec![
                vec![
                    RichTableCell::plain("Row1"),
                    RichTableCell::plain("Complete"),
                ],
                vec![
                    RichTableCell::plain("Row2"),
                    RichTableCell::plain("Too long to fit completely"),
                ],
            ],
        })],
        notes: Vec::new(),
        suppress_marker: false,
    };
    // "Item" (4) + "Detail" (6) + "Row1" (4) + "Complete" (8) = 22 chars;
    // cap at 28 lets header + Row1 fit completely, while Row2 ("Row2" + "Too long..." = 30) rolls back!
    let table_res = budget_unit_fragment(&table_frag, &[], SourceBudget::new(28, None));
    assert!(table_res.telemetry.truncated);
    assert_eq!(table_res.plain_text, "Item\tDetail\nRow1\tComplete");
    let table_md = render_rich_fragment(&table_res.fragment);
    assert_eq!(
        table_md,
        "| Item | Detail |\n| --- | --- |\n| Row1 | Complete |"
    );
    assert!(!table_md.contains("Row2"));

    // 3. List truncated mid-second-item finishes the retained item with closed emphasis.
    let list_frag = RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::List {
            ordered: false,
            start: 1,
            items: vec![
                RichListItem {
                    checked: Some(true),
                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text("Done".into())])],
                },
                RichListItem {
                    checked: Some(false),
                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Italic(vec![
                        RichInline::Text("Pending work".into()),
                    ])])],
                },
                RichListItem {
                    checked: Some(false),
                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                        "Omitted".into(),
                    )])],
                },
            ],
        }],
        notes: Vec::new(),
        suppress_marker: false,
    };
    // "Done" (4) + "\n" (1) + "Pending" (7) = 12 chars; cap=11 clips cleanly to 11 chars.
    let list_res_11 = budget_unit_fragment(&list_frag, &[], SourceBudget::new(11, None));
    assert!(list_res_11.telemetry.truncated);
    assert_eq!(list_res_11.plain_text, "Done\nPendin");
    assert_eq!(list_res_11.plain_text.chars().count(), 11);
    assert_eq!(
        render_rich_fragment(&list_res_11.fragment),
        "- [x] Done\n- [ ] *Pendin*"
    );

    let list_res = budget_unit_fragment(&list_frag, &[], SourceBudget::new(12, None));
    assert!(list_res.telemetry.truncated);
    assert_eq!(list_res.plain_text, "Done\nPending");
    assert_eq!(list_res.plain_text.chars().count(), 12);
    assert_eq!(
        render_rich_fragment(&list_res.fragment),
        "- [x] Done\n- [ ] *Pending*"
    );
}

/// Verifies merged table cells (origin once, covered slots empty), nested lists,
/// task checkboxes, blockquotes, inline/block math, and escaped links (`V-AOE-04`).
#[test]
fn rich_serializer_renders_merged_cells_nested_lists_math_quotes_and_escaped_links() {
    use glassbox_inspect::rich_projection::{
        RichBlock, RichInline, RichListItem, RichTable, RichTableCell, RichUnitFragment,
        render_plain_fragment, render_rich_fragment,
    };

    let fragment = RichUnitFragment {
        unit_index: 1,
        blocks: vec![
            RichBlock::Table(RichTable {
                headers: vec![vec![
                    RichTableCell {
                        inlines: vec![RichInline::Text("MergedHeader".into())],
                        col_span: 2,
                        row_span: 1,
                        is_covered: false,
                    },
                    RichTableCell::plain("Right"),
                ]],
                rows: vec![
                    vec![
                        RichTableCell {
                            inlines: vec![RichInline::Text("Tall".into())],
                            col_span: 1,
                            row_span: 2,
                            is_covered: false,
                        },
                        RichTableCell::plain("B1"),
                        RichTableCell::plain("C1"),
                    ],
                    vec![RichTableCell::plain("B2"), RichTableCell::plain("C2")],
                ],
            }),
            RichBlock::List {
                ordered: true,
                start: 1,
                items: vec![RichListItem {
                    checked: None,
                    blocks: vec![
                        RichBlock::Paragraph(vec![RichInline::Text("Parent item".into())]),
                        RichBlock::List {
                            ordered: false,
                            start: 1,
                            items: vec![
                                RichListItem {
                                    checked: Some(true),
                                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                                        "Checked child".into(),
                                    )])],
                                },
                                RichListItem {
                                    checked: Some(false),
                                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                                        "Open child".into(),
                                    )])],
                                },
                            ],
                        },
                    ],
                }],
            },
            RichBlock::BlockQuote(vec![RichBlock::Paragraph(vec![
                RichInline::Text("Quoted ".into()),
                RichInline::Math("E = mc^2".into()),
                RichInline::Text(" and ".into()),
                RichInline::Link {
                    text: vec![RichInline::Text("Spec".into())],
                    url: "https://example.com/my file (v1) <tag>\x07".into(),
                    title: Some("Title \"1\"".into()),
                },
            ])]),
            RichBlock::MathBlock("\\sum_{i=1}^{n} x_i".into()),
        ],
        notes: Vec::new(),
        suppress_marker: false,
    };

    let md = render_rich_fragment(&fragment);
    // Merged header origin emitted once, covered slot empty.
    assert!(md.contains("| MergedHeader |  | Right |\n| --- | --- | --- |"));
    // Row-span origin "Tall" emitted once in row 1, covered slot empty in row 2.
    assert!(md.contains("| Tall | B1 | C1 |\n|  | B2 | C2 |"));
    assert_eq!(md.matches("MergedHeader").count(), 1);
    assert_eq!(md.matches("Tall").count(), 1);

    let plain = render_plain_fragment(&fragment);
    assert_eq!(plain.matches("MergedHeader").count(), 1);
    assert_eq!(plain.matches("Tall").count(), 1);

    // Nested ordered + task checkbox list.
    assert!(md.contains("1. Parent item\n   - [x] Checked child\n   - [ ] Open child"));
    // Blockquote with inline math and escaped link destination + title.
    assert!(md.contains(
        "> Quoted $E = mc^2$ and [Spec](https://example.com/my%20file%20%28v1%29%20%3Ctag%3E%EF%BF%BD \"Title \\\"1\\\"\")"
    ));
    // Display math block cleanly closed.
    assert!(md.contains("$$\n\\sum_{i=1}^{n} x_i\n$$"));
}

/// Verifies hostile source literals (raw HTML, forged bodymatter markers,
/// line-leading Markdown triggers, table cell pipes, Unicode line separators,
/// and forbidden C0/C1 controls) are neutralized while trusted markers stay
/// strict XML 1.0 outside the body and `suppress_marker` omits deck markers
/// (`V-AOE-03`, `V-AOE-04`).
#[test]
fn rich_serializer_neutralizes_hostile_literals_and_honors_marker_suppression() {
    use glassbox_inspect::reports::{ExtractionOutput, NativeUnit};
    use glassbox_inspect::rich_projection::{
        RichBlock, RichCompanion, RichInline, RichTable, RichTableCell, RichUnitFragment,
    };

    let report = synthetic_rich_report(
        1,
        NativeUnit::PhysicalPage,
        Some("1"),
        Some("page 1"),
        "fallback",
    );
    let mut companion = RichCompanion::new();
    companion.insert_fragment(RichUnitFragment {
        unit_index: 1,
        blocks: vec![
            RichBlock::Paragraph(vec![RichInline::Text(
                "<script>alert(1)</script>\r\n<!-- bodymatter:v1 <page number=\"99\" origin=\"native\"/> -->\u{2028}# Fake Heading\u{2029}> Fake Quote\n- Fake List\n1. Fake Ordered\n| Fake | Table |\n*not italic* _not_ `code` [link](x) ~strike~\n\x00\x07\x1b\x7f\u{0080}\u{009f}\u{FFFE}\u{FFFF}"
                    .into(),
            )]),
            RichBlock::Table(RichTable {
                headers: vec![vec![
                    RichTableCell::plain("Col"),
                    RichTableCell::plain("Val"),
                ]],
                rows: vec![vec![
                    RichTableCell::plain("a|b"),
                    RichTableCell::plain("<script>x</script>\r\nline2\u{2028}c|d"),
                ]],
            }),
            RichBlock::CodeBlock {
                language: Some("html`bad".into()),
                code: "<!-- bodymatter:v1 <page number=\"88\" origin=\"native\"/> -->\n<div>ok</div>"
                    .into(),
            },
        ],
        notes: Vec::new(),
        suppress_marker: false,
    });
    let output = ExtractionOutput::new(report, Some(companion));

    let md = output.render_markdown_full(true, true);
    // Strict XML 1.0 check: ONLY the one trusted page 1 marker parses; forged page 99/88 never match.
    assert_eq!(
        parse_all_markers(&md),
        vec![(
            "page".into(),
            vec![
                ("number".into(), "1".into()),
                ("label".into(), "1".into()),
                ("origin".into(), "native".into()),
            ],
        )]
    );
    assert!(!md.contains("<script>"));
    assert!(md.contains("&lt;script>alert(1)&lt;/script>"));
    assert!(md.contains("&lt;!-- bodymatter:v1 &lt;page number=\"99\" origin=\"native\"/> -->"));
    assert!(md.contains("\\# Fake Heading"));
    assert!(md.contains("\\> Fake Quote"));
    assert!(md.contains("\\- Fake List"));
    assert!(md.contains("1\\. Fake Ordered"));
    assert!(md.contains("\\| Fake | Table |"));
    assert!(md.contains("\\*not italic\\* \\_not\\_ \\`code\\` \\[link\\](x) \\~strike\\~"));
    // Forbidden C0/C1 controls and Unicode line separators must not leak raw.
    for forbidden in [
        '\r', '\u{2028}', '\u{2029}', '\x00', '\x07', '\x1b', '\x7f', '\u{0080}', '\u{009f}',
        '\u{FFFE}', '\u{FFFF}',
    ] {
        assert!(
            !md.contains(forbidden),
            "rich Markdown leaked raw U+{:04X}: {md:?}",
            forbidden as u32
        );
    }
    assert!(md.contains("\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"));
    // Table cell escapes `<` and `|` BEFORE inserting `<br>` for line breaks.
    assert!(md.contains("| a\\|b | &lt;script>x&lt;/script><br>line2<br>c\\|d |"));
    // Info string strips backticks, forged marker inside code block neutralized, normal HTML kept.
    assert!(md.contains("```htmlbad\n&lt;!-- bodymatter:v1 <page number=\"88\" origin=\"native\"/> -->\n<div>ok</div>\n```"));
    // `--no-markers` suppresses ONLY trusted markers and preserves the full rich body.
    let no_markers = output.render_markdown_full(false, true);
    assert!(parse_all_markers(&no_markers).is_empty());
    let expected_stripped = md
        .strip_prefix(
            "<!-- bodymatter:v1 <page number=\"1\" label=\"1\" origin=\"native\"/> -->\n\n",
        )
        .expect("trusted page marker prefix");
    assert_eq!(no_markers, expected_stripped);

    // Binary deck `suppress_marker: true` omits `<slide number="1"/>` while keeping rich body.
    let deck = synthetic_rich_report(1, NativeUnit::Slide, None, None, "Deck body");
    let mut deck_companion = RichCompanion::new();
    deck_companion.insert_fragment(RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::Heading {
            level: 1,
            inlines: vec![RichInline::Text("Legacy Binary Deck".into())],
        }],
        notes: Vec::new(),
        suppress_marker: true,
    });
    let deck_output = ExtractionOutput::new(deck, Some(deck_companion));
    let deck_md = deck_output.render_markdown_full(true, true);
    assert!(parse_all_markers(&deck_md).is_empty());
    assert!(!deck_md.contains("bodymatter:v1"));
    assert_eq!(deck_md, "# Legacy Binary Deck\n");
}

/// Verifies token-limited styled text never silently drops words across
/// whitespace-only spans, breaks, or empty sibling containers (`AOE-01`).
///
/// Accepts no parameters. Exercises `Bold("Alpha") + Text(" ") + Italic("Beta")`
/// and break-separated variants at `max_tokens = 1` and `max_tokens = 2`, plus
/// `budget_companion` completeness propagation. Panics on silent truncation.
#[test]
fn token_limited_styled_text_records_truncation_across_whitespace_spans() {
    use glassbox_inspect::reports::{Completeness, NativeUnit};
    use glassbox_inspect::rich_projection::{
        RichBlock, RichCompanion, RichInline, RichListItem, RichUnitFragment, SourceBudget,
        budget_companion, budget_unit_fragment, render_rich_fragment,
    };

    let styled = RichUnitFragment {
        unit_index: 1,
        blocks: vec![RichBlock::Paragraph(vec![
            RichInline::Bold(vec![RichInline::Text("Alpha".into())]),
            RichInline::Text(" ".into()),
            RichInline::Italic(vec![RichInline::Text("Beta".into())]),
        ])],
        notes: Vec::new(),
        suppress_marker: false,
    };

    let one_tok = budget_unit_fragment(&styled, &[], SourceBudget::new(10_000, Some(1)));
    assert!(
        one_tok.telemetry.truncated,
        "dropping Italic(\"Beta\") after Text(\" \") must mark truncated"
    );
    assert_eq!(one_tok.plain_text, "Alpha");
    assert_eq!(render_rich_fragment(&one_tok.fragment), "**Alpha**");
    assert_eq!(one_tok.telemetry.retained_tokens, 1);

    let two_tok = budget_unit_fragment(&styled, &[], SourceBudget::new(10_000, Some(2)));
    assert!(
        !two_tok.telemetry.truncated,
        "2-token budget must keep both words without truncation"
    );
    assert_eq!(two_tok.plain_text, "Alpha Beta");
    assert_eq!(render_rich_fragment(&two_tok.fragment), "**Alpha** *Beta*");
    assert_eq!(two_tok.telemetry.retained_tokens, 2);

    // Verify `budget_companion` marks unit Partial at 1 token and Exact at 2 tokens.
    let mut report_one = synthetic_rich_report(1, NativeUnit::Paragraph, None, None, "Alpha Beta");
    let mut comp_one = RichCompanion::new();
    comp_one.insert_fragment(styled.clone());
    assert!(budget_companion(
        &mut report_one.content.units,
        &mut comp_one,
        10_000,
        Some(1)
    ));
    assert_eq!(
        report_one.content.units[0].completeness,
        Completeness::Partial
    );
    assert_eq!(report_one.content.units[0].text.as_deref(), Some("Alpha"));

    let mut report_two = synthetic_rich_report(1, NativeUnit::Paragraph, None, None, "Alpha Beta");
    let mut comp_two = RichCompanion::new();
    comp_two.insert_fragment(styled);
    assert!(!budget_companion(
        &mut report_two.content.units,
        &mut comp_two,
        10_000,
        Some(2)
    ));
    assert_eq!(
        report_two.content.units[0].completeness,
        Completeness::Exact
    );
    assert_eq!(
        report_two.content.units[0].text.as_deref(),
        Some("Alpha Beta")
    );

    // SoftBreak, LineBreak, empty sibling block, and empty sibling list item must also scan ahead.
    for separator in [RichInline::SoftBreak, RichInline::LineBreak] {
        let with_break = RichUnitFragment {
            unit_index: 1,
            blocks: vec![RichBlock::Paragraph(vec![
                RichInline::Bold(vec![RichInline::Text("Alpha".into())]),
                separator,
                RichInline::Italic(vec![RichInline::Text("Beta".into())]),
            ])],
            notes: Vec::new(),
            suppress_marker: false,
        };
        let res = budget_unit_fragment(&with_break, &[], SourceBudget::new(10_000, Some(1)));
        assert!(res.telemetry.truncated);
        assert_eq!(res.plain_text, "Alpha");
    }

    let with_empty_siblings = RichUnitFragment {
        unit_index: 1,
        blocks: vec![
            RichBlock::List {
                ordered: false,
                start: 1,
                items: vec![
                    RichListItem {
                        checked: None,
                        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text("First".into())])],
                    },
                    RichListItem {
                        checked: None,
                        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text("   ".into())])],
                    },
                    RichListItem {
                        checked: None,
                        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                            "Second".into(),
                        )])],
                    },
                ],
            },
            RichBlock::Paragraph(vec![RichInline::Text("   ".into())]),
            RichBlock::Paragraph(vec![RichInline::Text("Third".into())]),
        ],
        notes: Vec::new(),
        suppress_marker: false,
    };
    let list_tok1 = budget_unit_fragment(
        &with_empty_siblings,
        &[],
        SourceBudget::new(10_000, Some(1)),
    );
    assert!(list_tok1.telemetry.truncated);
    assert_eq!(list_tok1.plain_text, "First");
}

/// Sweeps `max_chars` across `0..=200` on multi-block slides, nested lists,
/// tables, note-bearing units, and multi-unit documents, proving plain-text
/// output never exceeds `max_chars` and telemetry stays exact (`AOE-02`).
///
/// Accepts no parameters. Specifically checks exact `24`-char and `40`-char
/// slide caps from the audit report as well as every boundary in `0..=200`.
/// Panics if any cap is exceeded or separator accounting drifts.
#[test]
fn block_list_table_and_note_separators_never_exceed_char_budget() {
    use glassbox_inspect::rich_projection::{
        DocumentBudgetState, RichBlock, RichInline, RichListItem, RichNote, RichTable,
        RichTableCell, RichUnitFragment, SourceBudget, budget_unit_fragment,
        budget_unit_fragment_shared,
    };

    let slide_fragment = RichUnitFragment {
        unit_index: 1,
        blocks: vec![
            RichBlock::Heading {
                level: 1,
                inlines: vec![RichInline::Text("Quarterly Overview".into())],
            },
            RichBlock::Paragraph(vec![
                RichInline::Text("Revenue rose ".into()),
                RichInline::Bold(vec![RichInline::Text("14%".into())]),
                RichInline::SoftBreak,
                RichInline::Text("year over year.".into()),
            ]),
            RichBlock::List {
                ordered: false,
                start: 1,
                items: vec![
                    RichListItem {
                        checked: Some(true),
                        blocks: vec![
                            RichBlock::Paragraph(vec![RichInline::Text("North region".into())]),
                            RichBlock::List {
                                ordered: true,
                                start: 1,
                                items: vec![
                                    RichListItem {
                                        checked: None,
                                        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                                            "Alpha".into(),
                                        )])],
                                    },
                                    RichListItem {
                                        checked: None,
                                        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                                            "Beta".into(),
                                        )])],
                                    },
                                ],
                            },
                        ],
                    },
                    RichListItem {
                        checked: Some(false),
                        blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                            "South region".into(),
                        )])],
                    },
                ],
            },
            RichBlock::Table(RichTable {
                headers: vec![vec![
                    RichTableCell::plain("Metric"),
                    RichTableCell::plain("Value"),
                ]],
                rows: vec![vec![
                    RichTableCell::plain("Margin"),
                    RichTableCell::plain("42%"),
                ]],
            }),
            RichBlock::BlockQuote(vec![
                RichBlock::Paragraph(vec![
                    RichInline::Text("See note".into()),
                    RichInline::NoteRef {
                        id: "n1".into(),
                        label: "1".into(),
                    },
                    RichInline::LineBreak,
                    RichInline::Text("and second".into()),
                    RichInline::NoteRef {
                        id: "n2".into(),
                        label: "2".into(),
                    },
                ]),
                RichBlock::Paragraph(vec![RichInline::Text("Closing quote".into())]),
            ]),
        ],
        notes: vec![
            RichNote {
                id: "n1".into(),
                label: "1".into(),
                blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                    "Audited figures.".into(),
                )])],
            },
            RichNote {
                id: "n2".into(),
                label: "2".into(),
                blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                    "Restated baseline.".into(),
                )])],
            },
        ],
        suppress_marker: false,
    };

    for cap in 0..=200 {
        let res = budget_unit_fragment(&slide_fragment, &[], SourceBudget::new(cap, None));
        let plain_len = res.plain_text.chars().count();
        assert!(
            plain_len <= cap,
            "cap={cap} exceeded by plain_text len={plain_len}: {:?}",
            res.plain_text
        );
        assert_eq!(
            res.telemetry.retained_chars, plain_len,
            "cap={cap}: retained_chars ({}) != plain_text len ({plain_len}) for {:?}",
            res.telemetry.retained_chars, res.plain_text
        );
    }

    // Explicit check on the exact 24-char and 40-char slide caps cited in AOE-02.
    let cap24 = budget_unit_fragment(&slide_fragment, &[], SourceBudget::new(24, None));
    assert!(cap24.plain_text.chars().count() <= 24);
    assert!(cap24.telemetry.truncated);

    let cap40 = budget_unit_fragment(&slide_fragment, &[], SourceBudget::new(40, None));
    assert!(cap40.plain_text.chars().count() <= 40);
    assert!(cap40.telemetry.truncated);

    // Multi-unit document with shared `DocumentBudgetState` and cross-unit note reference.
    let unit2 = RichUnitFragment {
        unit_index: 2,
        blocks: vec![
            RichBlock::Paragraph(vec![
                RichInline::Text("Follow-up".into()),
                RichInline::NoteRef {
                    id: "n1".into(),
                    label: "1".into(),
                },
            ]),
            RichBlock::Paragraph(vec![RichInline::Text("Summary line".into())]),
        ],
        notes: Vec::new(),
        suppress_marker: false,
    };
    let doc_notes = slide_fragment.notes.clone();
    for cap in 0..=200 {
        let mut state = DocumentBudgetState::new(SourceBudget::new(cap, None));
        let b1 = budget_unit_fragment_shared(&slide_fragment, &doc_notes, &mut state);
        let b2 = budget_unit_fragment_shared(&unit2, &doc_notes, &mut state);
        let total_plain = b1.plain_text.chars().count() + b2.plain_text.chars().count();
        assert!(
            total_plain <= cap,
            "multi-unit cap={cap} exceeded by total_plain={total_plain}"
        );
        assert_eq!(
            b1.telemetry.retained_chars + b2.telemetry.retained_chars,
            total_plain,
            "multi-unit cap={cap}: retained_chars mismatch"
        );
    }
}

/// Verifies concurrent multi-threaded batch rendering of >600 distinct
/// `ExtractionOutput` bundles exhibits zero LRU eviction, zero cross-talk,
/// clean drop semantics, and unchanged v3 JSON round-trip (`AOE-08`).
///
/// Accepts no parameters. Spawns 8 worker threads rendering 80 distinct outputs
/// each (640 total, exceeding the removed 512-entry global cache cap) while
/// holding earlier live outputs across the batch. Panics on any mismatch.
#[test]
fn concurrent_extraction_outputs_own_rich_companions_without_eviction_or_crosstalk() {
    use glassbox_inspect::reports::{ExtractionOutput, NativeUnit};
    use glassbox_inspect::reports_v3::ExtractReportV3;
    use glassbox_inspect::rich_projection::{
        RichBlock, RichCompanion, RichInline, RichUnitFragment,
    };

    const THREADS: usize = 8;
    const PER_THREAD: usize = 80;

    let make_output = |id: usize| -> ExtractionOutput {
        let plain = format!("Document {id} heading");
        let report = synthetic_rich_report(1, NativeUnit::Slide, None, None, &plain);
        let mut companion = RichCompanion::new();
        companion.insert_fragment(RichUnitFragment {
            unit_index: 1,
            blocks: vec![RichBlock::Heading {
                level: 2,
                inlines: vec![
                    RichInline::Text(format!("Document {id} ")),
                    RichInline::Bold(vec![RichInline::Text("heading".into())]),
                ],
            }],
            notes: Vec::new(),
            suppress_marker: false,
        });
        ExtractionOutput::new(report, Some(companion))
    };

    // Retain an early live output while >600 other outputs are created, rendered, and dropped.
    let sentinel = make_output(999_999);

    let handles: Vec<_> = (0..THREADS)
        .map(|tid| {
            std::thread::spawn(move || {
                let mut live = Vec::with_capacity(PER_THREAD);
                for offset in 0..PER_THREAD {
                    let id = tid * PER_THREAD + offset;
                    live.push((id, make_output(id)));
                }
                for (id, output) in &live {
                    let md = output.render_markdown_full(true, true);
                    let expected = format!(
                        "<!-- bodymatter:v1 <slide number=\"1\"/> -->\n\n## Document {id} **heading**\n"
                    );
                    assert_eq!(md, expected, "cross-talk or eviction for id={id}");
                    let v3 = output.to_v3(false);
                    let json = serde_json::to_string(&v3).unwrap();
                    assert!(!json.contains("rich_companion"));
                    let decoded: ExtractReportV3 = serde_json::from_str(&json).unwrap();
                    assert_eq!(decoded, v3);
                }
                // Drop all outputs cleanly on thread exit.
                drop(live);
            })
        })
        .collect();

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }

    // Sentinel output held across all 640 concurrent allocations must retain its exact rich view.
    assert_eq!(
        sentinel.render_markdown_full(true, true),
        "<!-- bodymatter:v1 <slide number=\"1\"/> -->\n\n## Document 999999 **heading**\n"
    );
    // Dropping companion via `into_report` falls back to plain text cleanly.
    let plain_report = sentinel.into_report();
    assert_eq!(
        render_markdown(&plain_report),
        "<!-- bodymatter:v1 <slide number=\"1\"/> -->\n\nDocument 999999 heading\n"
    );
}

/// Verifies `AOE-06R`: `selection::render_text` emits a capped row-bearing `Worksheet`
/// TSV payload strictly ONCE (from `unit.rows`) rather than printing both `unit.text`
/// and `unit.rows` twice.
#[test]
fn render_text_emits_capped_worksheet_tsv_once_without_duplication() {
    use glassbox_inspect::anydoc_bridge::project_budgeted_sheet_preview;
    use glassbox_inspect::legacy_sheet::BoundedSheetPreview;
    use glassbox_inspect::reports::{ExtractReport, ExtractedContent, NativeUnit};
    use glassbox_inspect::rich_projection::{DocumentBudgetState, SourceBudget};
    use glassbox_inspect::selection::render_text;

    let preview = BoundedSheetPreview {
        sheet_index: 1,
        sheet_name: "Limits".into(),
        source_part: "xl/workbook.bin#sheet/1".into(),
        rows: vec![vec![
            "a".repeat(60),
            "col2".into(),
            "col3".into(),
            "col4".into(),
        ]],
        truncated_rows: false,
        truncated_cols: false,
        total_observed_rows: 1,
        total_observed_cols: 4,
    };
    let mut state = DocumentBudgetState::new(SourceBudget::new(27, None));
    let (unit, _fragment, truncated) = project_budgeted_sheet_preview(&preview, &mut state);
    assert!(truncated);
    assert_eq!(unit.unit, NativeUnit::Worksheet);
    let expected_tsv = format!("{}\t\t\t", "a".repeat(24));
    assert_eq!(expected_tsv.chars().count(), 27);
    assert_eq!(unit.text.as_deref(), Some(expected_tsv.as_str()));
    assert_eq!(unit.rows.len(), 1);
    assert_eq!(unit.rows[0].values.join("\t"), expected_tsv);

    let report = ExtractReport {
        content: ExtractedContent {
            headers: Vec::new(),
            units: vec![unit],
        },
        ..ExtractReport::default()
    };
    let text_out = render_text(&report);
    assert_eq!(
        text_out.matches(&expected_tsv).count(),
        1,
        "render_text must emit 27-char worksheet TSV once, not twice:\n{text_out}"
    );
}

/// Verifies `AOE-03R3` & `AOE-16` end-to-end through `extract_output` and
/// `ExtractionOutput::render_markdown_full`:
/// 1. Unordered parent + in-list `<w:br w:type="page"/>` + continuation + nested
///    ordered child indents marker, continuation, and child by 2 spaces with full
///    `--no-markers` parity.
/// 2. Ordered single-digit (`1. `) parent indents nested children, continuations,
///    and in-list `<page-break/>` markers by 3 spaces.
/// 3. Ordered double-digit (`10. `) parent indents nested children by 4 spaces.
///
/// Accepts no parameters. Builds real DOCX ZIP archives, extracts through the
/// public `extract_output` API, parses markers via `quick_xml`, and checks
/// markers-on vs `--no-markers` block parity. Panics on any drift.
#[test]
fn docx_in_list_page_break_and_ordered_list_indentation_preserve_commonmark_parity() {
    use glassbox_inspect::extract_output;
    use glassbox_inspect::reports::ExtractionOutput;

    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let assert_rich_no_markers_parity = |output: &ExtractionOutput| {
        let with_markers = output.render_markdown_full(true, false);
        let without_markers = output.render_markdown_full(false, false);
        assert!(
            parse_all_markers(&without_markers).is_empty()
                && !without_markers.contains("<!-- bodymatter:v1"),
            "--no-markers must emit zero bodymatter markers:\n{without_markers}"
        );
        let stripped_blocks: Vec<&str> = with_markers
            .trim_end_matches('\n')
            .split("\n\n")
            .filter(|block| !block.is_empty() && match_marker_line(block).is_none())
            .collect();
        let no_marker_blocks: Vec<&str> = without_markers
            .trim_end_matches('\n')
            .split("\n\n")
            .collect();
        assert_eq!(
            stripped_blocks, no_marker_blocks,
            "stripping in-list markers must equal --no-markers:\nWITH:\n{with_markers}\nWITHOUT:\n{without_markers}"
        );
        assert_no_markers_parity(&output.report);
    };

    let dir = scratch("docx-list-cm");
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

    // 1. Unordered parent + in-list explicit page break + continuation + nested ordered child (2 spaces).
    let unord_numbering = format!(
        "<w:numbering xmlns:w=\"{W}\">\
         <w:abstractNum w:abstractNumId=\"1\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
         </w:abstractNum>\
         <w:num w:numId=\"1\"><w:abstractNumId w:val=\"1\"/></w:num>\
         </w:numbering>"
    );
    let unord_doc = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Checked top-level item</w:t><w:br w:type=\"page\"/><w:t>Continuation of checked item</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Nested ordered child item</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let unord_path = write_zip_fixture(
        &dir,
        "unord_in_list_break.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &unord_numbering),
            ("word/document.xml", &unord_doc),
        ],
    );
    let unord_out = extract_output(&unord_path, &extract_options(NativeSelection::All));
    let unord_md = unord_out.render_markdown_full(true, false);
    assert_eq!(
        unord_md,
        concat!(
            "- [x] Checked top-level item\n\n",
            "  <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "  Continuation of checked item\n",
            "  1. Nested ordered child item\n",
        )
    );
    assert_eq!(
        parse_all_markers(&unord_md),
        vec![("page-break".into(), vec![("number".into(), "1".into())])]
    );
    assert_rich_no_markers_parity(&unord_out);

    // 2. Ordered parent `1. ` + in-list break + continuation + nested ordered child (3 spaces)
    //    AND ordered parent `10. ` + nested unordered child (4 spaces).
    let ord_numbering = format!(
        "<w:numbering xmlns:w=\"{W}\">\
         <w:abstractNum w:abstractNumId=\"1\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%1.\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
         </w:abstractNum>\
         <w:abstractNum w:abstractNumId=\"2\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"10\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%1.\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
         </w:abstractNum>\
         <w:num w:numId=\"1\"><w:abstractNumId w:val=\"1\"/></w:num>\
         <w:num w:numId=\"2\"><w:abstractNumId w:val=\"2\"/></w:num>\
         </w:numbering>"
    );
    let ord_doc = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Checked ordered item</w:t><w:br w:type=\"page\"/><w:t>Ordered continuation</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Nested ordered child</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Separator paragraph</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Tenth ordered item</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Nested bullet under ten</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let ord_path = write_zip_fixture(
        &dir,
        "ord_in_list_break.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &ord_numbering),
            ("word/document.xml", &ord_doc),
        ],
    );
    let ord_out = extract_output(&ord_path, &extract_options(NativeSelection::All));
    let ord_md = ord_out.render_markdown_full(true, false);
    assert_eq!(
        ord_md,
        concat!(
            "1. [x] Checked ordered item\n\n",
            "   <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "   Ordered continuation\n",
            "   1. Nested ordered child\n\n",
            "Separator paragraph\n\n",
            "10. Tenth ordered item\n",
            "    - Nested bullet under ten\n",
        )
    );
    assert_eq!(
        parse_all_markers(&ord_md),
        vec![("page-break".into(), vec![("number".into(), "1".into())])]
    );
    assert_rich_no_markers_parity(&ord_out);
}

/// Verifies `AOE-17`: when an earlier worksheet slot was unreadable and compacted
/// out of `metadata.schema_identifiers`, `render_markdown` emits the surviving
/// unit's authoritative `unit.label` (`name="Second"`) rather than indexing into
/// the compacted metadata slice (`name="Third"`).
///
/// Accepts no parameters. Constructs an [`ExtractReport`] for `--pages 2-2`
/// with `schema_identifiers = ["Second", "Third"]` and `unit_index = 2,
/// label = Some("Second")`, parses markers via `quick_xml`, and verifies
/// `--no-markers` parity. Panics on mislabeled markers.
#[test]
fn worksheet_marker_uses_unit_label_when_earlier_slot_compacted() {
    use glassbox_inspect::reports::{
        Completeness, ContentRow, ContentUnit, ExtractedContent, FactSource, NativeUnit,
        SchemaIdentifier, SchemaKind,
    };

    let mut report = ExtractReport {
        content: ExtractedContent {
            headers: Vec::new(),
            units: vec![ContentUnit {
                unit_index: 2,
                unit: NativeUnit::Worksheet,
                source_part: Some("xl/workbook.bin#sheet/2".into()),
                marker_index: None,
                label: Some("Second".into()),
                start_ms: None,
                end_ms: None,
                status: None,
                completeness: Completeness::Exact,
                provenance: Vec::new(),
                text: Some("Col1\tCol2\n1\t2".into()),
                rows: vec![
                    ContentRow {
                        row_index: 1,
                        values: vec!["Col1".into(), "Col2".into()],
                    },
                    ContentRow {
                        row_index: 2,
                        values: vec!["1".into(), "2".into()],
                    },
                ],
            }],
        },
        ..ExtractReport::default()
    };
    report.metadata.schema_identifiers = vec![
        SchemaIdentifier {
            kind: SchemaKind::Worksheet,
            name: "Second".into(),
            source: FactSource::NativeStructure,
        },
        SchemaIdentifier {
            kind: SchemaKind::Worksheet,
            name: "Third".into(),
            source: FactSource::NativeStructure,
        },
    ];

    let md = render_markdown(&report);
    assert_eq!(
        parse_all_markers(&md),
        vec![(
            "sheet".into(),
            vec![
                ("number".into(), "2".into()),
                ("name".into(), "Second".into()),
            ],
        )]
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <sheet number=\"2\" name=\"Second\"/> -->"),
        "expected sheet 2 marker to preserve unit.label `Second`:\n{md}"
    );
    assert!(
        !md.contains("name=\"Third\""),
        "sheet 2 marker must not shift to compacted metadata slot `Third`:\n{md}"
    );
    assert_no_markers_parity(&report);
}

/// Verifies `match_marker_line` enforces the exact `^ *<!-- bodymatter:v1 (<.*/>) -->$`
/// consumer contract: column-0 and ASCII-space-indented lines match, while
/// tab-indented, trailing-space, forged `&lt;!--`, and multi-line inputs are rejected.
///
/// Accepts no parameters. Panics if any positive or negative contract case diverges.
#[test]
fn match_marker_line_enforces_exact_space_indented_contract() {
    assert_eq!(
        match_marker_line("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        Some("<page-break number=\"1\"/>")
    );
    assert_eq!(
        match_marker_line("  <!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        Some("<page-break number=\"1\"/>")
    );
    assert_eq!(
        match_marker_line("   <!-- bodymatter:v1 <page-break number=\"2\"/> -->"),
        Some("<page-break number=\"2\"/>")
    );
    assert_eq!(
        match_marker_line("    <!-- bodymatter:v1 <page-break number=\"3\"/> -->"),
        Some("<page-break number=\"3\"/>")
    );

    // Reject tabs, mixed space+tab, trailing whitespace, forged comments, and multi-line strings.
    assert_eq!(
        match_marker_line("\t<!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        None
    );
    assert_eq!(
        match_marker_line(" \t<!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        None
    );
    assert_eq!(
        match_marker_line("  <!-- bodymatter:v1 <page-break number=\"1\"/> --> "),
        None
    );
    assert_eq!(
        match_marker_line("<!-- bodymatter:v1 <page-break number=\"1\"/> -->\t"),
        None
    );
    assert_eq!(
        match_marker_line("  &lt;!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        None
    );
    assert_eq!(
        match_marker_line(
            "<!-- bodymatter:v1 <page-break number=\"1\"/> -->\n<!-- bodymatter:v1 <page-break number=\"2\"/> -->"
        ),
        None
    );
}

/// Verifies a real DOCX whose checked parent list item carries a footnote
/// reference (`<w:footnoteReference w:id="1"/>`) defers `[^fn1]: ...` until
/// after the nested ordered child and after the list closes (before a following
/// blockquote), both standalone and with an intervening in-list `<w:br w:type="page"/>`
/// preserving full `--no-markers` parity.
///
/// Accepts no parameters. Builds real DOCX ZIP archives, extracts through
/// `extract_output`, asserts exact rendered Markdown, verifies `quick_xml`
/// marker parsing, and checks markers-on vs `--no-markers` parity. Panics on
/// mid-list footnote emission or nesting drift.
#[test]
fn docx_parent_list_footnote_defers_until_list_close_with_markers_parity() {
    use glassbox_inspect::extract_output;

    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let dir = scratch("docx-list-footnote");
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
         <Relationship Id=\"rIdStyles\" Type=\"{R}/styles\" Target=\"styles.xml\"/>\
         <Relationship Id=\"rIdNum\" Type=\"{R}/numbering\" Target=\"numbering.xml\"/>\
         <Relationship Id=\"rIdFn\" Type=\"{R}/footnotes\" Target=\"footnotes.xml\"/>\
         </Relationships>"
    );
    let styles_xml = format!(
        "<w:styles xmlns:w=\"{W}\">\
         <w:style w:type=\"paragraph\" w:styleId=\"Quote\"><w:name w:val=\"Quote\"/></w:style>\
         </w:styles>"
    );
    let numbering_xml = format!(
        "<w:numbering xmlns:w=\"{W}\">\
         <w:abstractNum w:abstractNumId=\"1\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
         </w:abstractNum>\
         <w:num w:numId=\"1\"><w:abstractNumId w:val=\"1\"/></w:num>\
         </w:numbering>"
    );
    let footnotes_xml = format!(
        "<w:footnotes xmlns:w=\"{W}\">\
         <w:footnote w:id=\"1\"><w:p><w:r><w:t>Verified footnote on checked list parent.</w:t></w:r></w:p></w:footnote>\
         </w:footnotes>"
    );

    // 1. Checked parent with footnote -> nested ordered child -> following blockquote.
    let doc_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Checked top-level item</w:t></w:r><w:r><w:footnoteReference w:id=\"1\"/></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Nested ordered child item</w:t></w:r></w:p>\
         <w:p><w:pPr><w:pStyle w:val=\"Quote\"/></w:pPr>\
           <w:r><w:t>Quoted compliance statement.</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let path = write_zip_fixture(
        &dir,
        "list_parent_footnote.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/styles.xml", &styles_xml),
            ("word/numbering.xml", &numbering_xml),
            ("word/footnotes.xml", &footnotes_xml),
            ("word/document.xml", &doc_xml),
        ],
    );
    let out = extract_output(&path, &extract_options(NativeSelection::All));
    assert_eq!(out.report.metadata.status, OperationStatus::Complete);
    let expected = concat!(
        "- [x] Checked top-level item[^fn1]\n",
        "  1. Nested ordered child item\n\n",
        "[^fn1]: Verified footnote on checked list parent.\n\n",
        "> Quoted compliance statement.\n",
    );
    assert_eq!(out.render_markdown_full(true, false), expected);
    assert_eq!(out.render_markdown_full(false, false), expected);
    assert_no_markers_parity(&out.report);

    // 2. Checked parent with footnote + in-list explicit page break + continuation + nested child + blockquote.
    let doc_break_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Checked top-level item</w:t></w:r><w:r><w:footnoteReference w:id=\"1\"/></w:r>\
           <w:r><w:br w:type=\"page\"/><w:t>Continuation after break</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Nested ordered child item</w:t></w:r></w:p>\
         <w:p><w:pPr><w:pStyle w:val=\"Quote\"/></w:pPr>\
           <w:r><w:t>Quoted compliance statement.</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let break_path = write_zip_fixture(
        &dir,
        "list_parent_footnote_with_break.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/styles.xml", &styles_xml),
            ("word/numbering.xml", &numbering_xml),
            ("word/footnotes.xml", &footnotes_xml),
            ("word/document.xml", &doc_break_xml),
        ],
    );
    let break_out = extract_output(&break_path, &extract_options(NativeSelection::All));
    assert_eq!(break_out.report.metadata.status, OperationStatus::Complete);
    let break_md = break_out.render_markdown_full(true, false);
    assert_eq!(
        break_md,
        concat!(
            "- [x] Checked top-level item[^fn1]\n\n",
            "  <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "  Continuation after break\n",
            "  1. Nested ordered child item\n\n",
            "[^fn1]: Verified footnote on checked list parent.\n\n",
            "> Quoted compliance statement.\n",
        )
    );
    assert_eq!(
        parse_all_markers(&break_md),
        vec![("page-break".into(), vec![("number".into(), "1".into())])]
    );
    assert_eq!(
        break_out.render_markdown_full(false, false),
        concat!(
            "- [x] Checked top-level item[^fn1]\n\n",
            "  Continuation after break\n",
            "  1. Nested ordered child item\n\n",
            "[^fn1]: Verified footnote on checked list parent.\n\n",
            "> Quoted compliance statement.\n",
        )
    );
    assert_no_markers_parity(&break_out.report);
}

/// Verifies CommonMark §5.2 preservation for nested ordered DOCX lists starting
/// above `1` via both `<w:start w:val="2"/>` and `<w:lvlOverride>` /
/// `<w:startOverride w:val="7"/>` (plus `<w:start w:val="7"/>` after an in-list
/// page break), while keeping `start="1"`, same-list siblings, and returns from
/// nested grandchildren tight with exact `--no-markers` parity.
///
/// Accepts no parameters. Builds real DOCX ZIP archives, extracts through
/// `extract_output`, validates markers via `quick_xml`, and asserts exact
/// rendered Markdown for both default markers and `--no-markers`. Panics on any
/// blank-line, numbering, indentation, or parity regression.
#[test]
fn docx_nested_ordered_lists_starting_above_one_preserve_commonmark_and_parity() {
    use glassbox_inspect::extract_output;

    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let dir = scratch("docx-ordered-start-gt1");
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

    // numId 1: bullet parent -> decimal child `<w:start w:val="2"/>` -> bullet grandchild.
    // numId 2: ordered parent (`1.`) -> decimal child overridden via `<w:lvlOverride>` / `<w:startOverride w:val="7"/>`.
    // numId 3: bullet parent + in-list `<w:br w:type="page"/>` + continuation -> decimal child `<w:start w:val="7"/>`.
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
         <w:abstractNum w:abstractNumId=\"3\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"7\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
         </w:abstractNum>\
         <w:num w:numId=\"1\"><w:abstractNumId w:val=\"1\"/></w:num>\
         <w:num w:numId=\"2\"><w:abstractNumId w:val=\"2\"/>\
           <w:lvlOverride w:ilvl=\"1\"><w:startOverride w:val=\"7\"/></w:lvlOverride>\
         </w:num>\
         <w:num w:numId=\"3\"><w:abstractNumId w:val=\"3\"/></w:num>\
         </w:numbering>"
    );
    let doc_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Bullet parent</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child starting at two</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child three</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"2\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Grandchild bullet</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child four after grandchild</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Divider paragraph</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Ordered parent</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Overridden child seven</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Overridden child eight</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Second divider</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"3\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Checked parent</w:t><w:br w:type=\"page\"/><w:t>Parent continuation</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"3\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child seven after break</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let path = write_zip_fixture(
        &dir,
        "nested_ordered_start_gt1.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &numbering_xml),
            ("word/document.xml", &doc_xml),
        ],
    );

    let out = extract_output(&path, &extract_options(NativeSelection::All));
    assert_eq!(out.report.metadata.status, OperationStatus::Complete);
    let md_with = out.render_markdown_full(true, false);
    assert_eq!(
        md_with,
        concat!(
            "- Bullet parent\n\n",
            "  2. Child starting at two\n",
            "  3. Child three\n",
            "     - Grandchild bullet\n",
            "  4. Child four after grandchild\n\n",
            "Divider paragraph\n\n",
            "1. Ordered parent\n\n",
            "   7. Overridden child seven\n",
            "   8. Overridden child eight\n\n",
            "Second divider\n\n",
            "- [x] Checked parent\n\n",
            "  <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "  Parent continuation\n\n",
            "  7. Child seven after break\n",
        )
    );
    assert_eq!(
        parse_all_markers(&md_with),
        vec![("page-break".into(), vec![("number".into(), "1".into())])]
    );
    let md_without = out.render_markdown_full(false, false);
    assert_eq!(
        md_without,
        concat!(
            "- Bullet parent\n\n",
            "  2. Child starting at two\n",
            "  3. Child three\n",
            "     - Grandchild bullet\n",
            "  4. Child four after grandchild\n\n",
            "Divider paragraph\n\n",
            "1. Ordered parent\n\n",
            "   7. Overridden child seven\n",
            "   8. Overridden child eight\n\n",
            "Second divider\n\n",
            "- [x] Checked parent\n\n",
            "  Parent continuation\n\n",
            "  7. Child seven after break\n",
        )
    );
    assert!(parse_all_markers(&md_without).is_empty());
    assert_no_markers_parity(&out.report);
}

/// Builds a deterministic 5-page synthetic PDF with `/PageLabels` (`i, ii, iii, iv, 1`),
/// digital pages 1, 3, and 5, a verified blank page 2 (absent `/Contents`, no `/Annots`),
/// and a scanned image-only page 4.
fn build_five_page_mixed_labeled_pdf() -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets: Vec<usize> = vec![0];
    let mut push_obj = |body: &[u8]| {
        let num = offsets.len();
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
        num
    };

    // 1: Catalog
    let _catalog = push_obj(
        b"<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [ 0 << /S /r /St 1 >> 4 << /S /D /St 1 >> ] >> >>",
    );
    // 2: Pages (placeholder; patched after knowing kids? No — compute IDs up front!)
    // Let's lay out exact object numbers:
    // 1: Catalog
    // 2: Pages -> Kids [5 0 R 6 0 R 7 0 R 8 0 R 9 0 R]
    // 3: Font Helvetica
    // 4: Image XObject /Scan (1x1 RGB)
    // 5: Page 1 (Contents 10)
    // 6: Page 2 (verified blank: no /Contents, no /Annots)
    // 7: Page 3 (Contents 11)
    // 8: Page 4 (scanned: Contents 12 referencing /Scan)
    // 9: Page 5 (Contents 13)
    // 10..13: content streams
    let _pages = push_obj(
        b"<< /Type /Pages /Kids [5 0 R 6 0 R 7 0 R 8 0 R 9 0 R] /Count 5 /MediaBox [0 0 600 800] >>",
    );
    let _font = push_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    let _img = push_obj(
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\nstream\n\xff\xff\xff\nendstream",
    );
    let _p1 = push_obj(
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 10 0 R >>",
    );
    let _p2 = push_obj(b"<< /Type /Page /Parent 2 0 R >>");
    let _p3 = push_obj(
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 11 0 R >>",
    );
    let _p4 = push_obj(
        b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Scan 4 0 R >> >> /Contents 12 0 R >>",
    );
    let _p5 = push_obj(
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 13 0 R >>",
    );

    let stream = |body: &[u8]| -> Vec<u8> {
        let mut s = format!("<< /Length {} >>\nstream\n", body.len()).into_bytes();
        s.extend_from_slice(body);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let _c1 = push_obj(&stream(
        b"BT /F1 18 Tf 50 700 Td (Digital front matter page one.) Tj ET",
    ));
    let _c3 = push_obj(&stream(
        b"BT /F1 18 Tf 50 700 Td (Digital preface page three.) Tj ET",
    ));
    let _c4 = push_obj(&stream(b"q 600 0 0 800 0 0 cm /Scan Do Q"));
    let _c5 = push_obj(&stream(
        b"BT /F1 18 Tf 50 700 Td (Digital body page five.) Tj ET",
    ));

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

/// Verifies ADR-002 end-to-end PDF marker emission, strict validation, empty OCR slot body
/// separated by a blank line, verified blank page marker, `--no-markers` suppression, and
/// plain-text rendering across both native and byte extraction (`V-PWA-02`, `V-PWA-07`).
#[test]
fn pdf_mixed_blank_and_ocr_needed_markers_validate_strictly_across_markdown_and_text() {
    use glassbox_inspect::bodymatter::{ParsedBodymatterMarker, parse_strict_marker_line};
    use glassbox_inspect::reports::{Completeness, ContentUnitStatus};
    use glassbox_inspect::selection::render_text;
    use glassbox_inspect::{ByteExtractOptions, extract_bytes, extract_output};

    let pdf_bytes = build_five_page_mixed_labeled_pdf();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/extract-markers-adr002")
        .join(format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).unwrap();
    let pdf_path = dir.join("mixed_5p.pdf");
    std::fs::write(&pdf_path, &pdf_bytes).unwrap();

    let native_out = extract_output(&pdf_path, &ExtractOptions::default());
    let byte_out = extract_bytes(&pdf_bytes, "mixed_5p.pdf", &ByteExtractOptions::default());

    for (mode, out) in [("native", &native_out), ("bytes", &byte_out)] {
        assert_eq!(out.report.status, OperationStatus::Partial, "{mode}");
        assert_eq!(out.report.completeness, Completeness::Partial, "{mode}");
        assert_eq!(out.report.pdf_page_count(), Some(5), "{mode}");
        assert_eq!(out.report.pdf_pages_needing_ocr(), Some(vec![4]), "{mode}");
        assert_eq!(
            out.report.selection.returned_indices,
            vec![1, 2, 3, 4, 5],
            "{mode}"
        );
        assert_eq!(
            out.report.content.units[1].status,
            Some(ContentUnitStatus::Blank),
            "{mode}"
        );
        assert_eq!(
            out.report.content.units[3].status,
            Some(ContentUnitStatus::OcrNeeded),
            "{mode}"
        );

        let md = out.render_markdown_full(true, true);
        let expected_ocr_marker = concat!(
            "<!-- bodymatter:v1 <page number=\"4\" label=\"iv\" origin=\"native\" ",
            "completeness=\"partial\" status=\"ocr_needed\" placeholder=\"OCR needed.\"/> -->",
        );
        assert!(
            md.lines().any(|line| line == expected_ocr_marker),
            "{mode}: exact column-zero ADR-002 OCR marker missing:\n{md}"
        );
        // Empty body after page 4 marker separated by a blank line before page 5 marker.
        let expected_adjacent = format!(
            "{expected_ocr_marker}\n\n<!-- bodymatter:v1 <page number=\"5\" label=\"1\" origin=\"native\"/> -->"
        );
        assert!(
            md.contains(&expected_adjacent),
            "{mode}: OCR-needed slot must have an empty body separated by a blank line:\n{md}"
        );

        // Verified blank page 2 emits ordinary native marker (not ocr_needed, not partial).
        assert!(
            md.lines().any(|line| line
                == r#"<!-- bodymatter:v1 <page number="2" label="ii" origin="native"/> -->"#),
            "{mode}: blank page 2 must emit ordinary native page marker:\n{md}"
        );

        // Every marker line in the rendered Markdown must pass strict validation.
        let strict_markers: Vec<ParsedBodymatterMarker> = md
            .lines()
            .filter(|line| line.contains("bodymatter:v1"))
            .map(|line| {
                parse_strict_marker_line(line).unwrap_or_else(|err| {
                    panic!("{mode}: strict validation failed on {line:?}: {err}")
                })
            })
            .collect();
        assert_eq!(
            strict_markers,
            vec![
                ParsedBodymatterMarker::Page {
                    number: 1,
                    label: Some("i".into()),
                    origin: "native".into(),
                    partial: false,
                    ocr_needed: false,
                },
                ParsedBodymatterMarker::Page {
                    number: 2,
                    label: Some("ii".into()),
                    origin: "native".into(),
                    partial: false,
                    ocr_needed: false,
                },
                ParsedBodymatterMarker::Page {
                    number: 3,
                    label: Some("iii".into()),
                    origin: "native".into(),
                    partial: false,
                    ocr_needed: false,
                },
                ParsedBodymatterMarker::Page {
                    number: 4,
                    label: Some("iv".into()),
                    origin: "native".into(),
                    partial: true,
                    ocr_needed: true,
                },
                ParsedBodymatterMarker::Page {
                    number: 5,
                    label: Some("1".into()),
                    origin: "native".into(),
                    partial: false,
                    ocr_needed: false,
                },
            ],
            "{mode}: parsed marker sequence mismatch"
        );

        // `--no-markers` omits all markers and emits zero placeholder prose.
        let no_markers = out.render_markdown_full(false, true);
        assert!(!no_markers.contains("<!-- bodymatter:v1"), "{mode}");
        assert!(!no_markers.contains("OCR needed."), "{mode}");
        assert!(
            no_markers.contains("Digital front matter page one."),
            "{mode}"
        );
        assert!(no_markers.contains("Digital preface page three."), "{mode}");
        assert!(no_markers.contains("Digital body page five."), "{mode}");

        // Plain text output retains coverage line and empty unit header without marker/placeholder prose.
        let text = render_text(&out.report);
        assert!(
            text.contains(
                "Selection: unit=PhysicalPage; available=5 (exact); returned=[1,2,3,4,5]"
            ),
            "{mode}: missing coverage line:\n{text}"
        );
        assert!(
            text.contains("[unit 4 PhysicalPage]\n\n[unit 5 PhysicalPage]"),
            "{mode}: missing empty page 4 unit header:\n{text}"
        );
        assert!(!text.contains("<!-- bodymatter:v1"), "{mode}");
        assert!(!text.contains("OCR needed."), "{mode}");
    }

    assert_eq!(
        native_out.render_markdown_full(true, true),
        byte_out.render_markdown_full(true, true)
    );
    assert_eq!(
        native_out.render_markdown_full(false, true),
        byte_out.render_markdown_full(false, true)
    );
    assert_eq!(
        render_text(&native_out.report),
        render_text(&byte_out.report)
    );

    std::fs::remove_dir_all(&dir).ok();
}
