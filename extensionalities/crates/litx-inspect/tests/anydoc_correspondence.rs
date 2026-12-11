//! Module: glassbox-inspect correspondence gate integration tests.
//! File: anydoc_correspondence.rs.
//! Responsibility: Verify pre-selection source ordinals, independent table/page-break counters, omission preservation, synthetic-anchor suppression, single-deck selection rules, and `anydoc` correspondence across all Office/ODF/RTF/EPUB formats and synthetic fixtures.

use anydoc::model::{Block, CellSlot, Inline, inlines_to_plain_text};
use glassbox_inspect::office_plan::{
    CorrespondenceOutcome, CorrespondenceStrategy, DOCX_UNIT_CAP, PlannedOfficeFormat,
    PlannedUnitStatus, correspond_doc_or_rtf, correspond_docx, correspond_docx_whole_model,
    correspond_epub, correspond_odp, correspond_odt, correspond_ppt, correspond_pptx,
    plan_binary_ppt, plan_docx, plan_epub, plan_odp, plan_odt, plan_pptx,
    validate_binary_deck_selection,
};
use glassbox_inspect::reports::{NativeRange, NativeSelection, NativeUnit};
use glassbox_inspect::selection::parse_pages;
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::process::Command;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

const NS_W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const NS_A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const NS_P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const NS_PKG_REL: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const NS_ODF_OFFICE: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
const NS_ODF_TEXT: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
const NS_ODF_DRAW: &str = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0";
const NS_ODF_PRES: &str = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0";
const NS_OPF: &str = "http://www.idpf.org/2007/opf";
const NS_CONTAINER: &str = "urn:oasis:names:tc:opendocument:xmlns:container";

/// Builds a deterministic in-memory ZIP archive from `(name, content, store_uncompressed)` entries.
///
/// Accepts a slice of entry specifications. Returns serialized ZIP bytes.
/// Panics only if in-memory ZIP serialization fails.
fn build_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for &(name, data, stored) in entries {
        let method = if stored {
            CompressionMethod::Stored
        } else {
            CompressionMethod::Deflated
        };
        writer
            .start_file(
                name,
                SimpleFileOptions::default().compression_method(method),
            )
            .expect("start zip file");
        writer.write_all(data).expect("write zip data");
    }
    writer.finish().expect("finish zip").into_inner()
}

/// Flattens `anydoc` blocks into a plain-text string for test assertions.
///
/// Accepts a slice of `anydoc` [`Block`] values. Returns concatenated text across
/// paragraphs, headings, lists, tables, block quotes, code blocks, and math.
fn flatten_blocks(blocks: &[Block]) -> String {
    let mut out = String::new();
    for block in blocks {
        match block {
            Block::Heading { content, .. } | Block::Paragraph(content) => {
                out.push_str(&inlines_to_plain_text(content));
                out.push('\n');
            }
            Block::List(list) => {
                for item in &list.items {
                    out.push_str(&flatten_blocks(&item.blocks));
                }
            }
            Block::Table(table) => {
                for row in &table.grid {
                    for slot in row {
                        if let CellSlot::Origin(cell) = slot {
                            out.push_str(&flatten_blocks(&cell.blocks));
                        }
                    }
                }
            }
            Block::BlockQuote(inner) => {
                out.push_str(&flatten_blocks(inner));
            }
            Block::CodeBlock { text, .. } | Block::Math(text) => {
                out.push_str(text);
                out.push('\n');
            }
            Block::Rule => {}
        }
    }
    out
}

/// Asserts recursively that zero synthetic `Inline::Anchor` or heading `anchor: Some(_)` nodes survive.
///
/// Accepts a slice of `anydoc` [`Block`] values. Panics if any synthetic anchor is present.
fn assert_no_synthetic_anchors(blocks: &[Block]) {
    fn check_inlines(inlines: &[Inline]) {
        for inline in inlines {
            match inline {
                Inline::Anchor(id) => panic!("unexpected synthetic Inline::Anchor({id:?}) leaked"),
                Inline::Link { content, .. } => check_inlines(content),
                _ => {}
            }
        }
    }
    for block in blocks {
        match block {
            Block::Heading {
                anchor, content, ..
            } => {
                assert!(
                    anchor.is_none(),
                    "unexpected synthetic heading anchor {anchor:?} leaked"
                );
                check_inlines(content);
            }
            Block::Paragraph(content) => check_inlines(content),
            Block::List(list) => {
                for item in &list.items {
                    assert_no_synthetic_anchors(&item.blocks);
                }
            }
            Block::Table(table) => {
                for row in &table.grid {
                    for slot in row {
                        if let CellSlot::Origin(cell) = slot {
                            assert_no_synthetic_anchors(&cell.blocks);
                        }
                    }
                }
            }
            Block::BlockQuote(inner) => assert_no_synthetic_anchors(inner),
            Block::CodeBlock { .. } | Block::Rule | Block::Math(_) => {}
        }
    }
}

/// Builds a minimal DOCX package with custom body XML and optional extra parts.
///
/// Accepts `<w:body>` inner XML and extra `(path, xml_str)` parts. Returns DOCX ZIP bytes.
fn make_docx(body_inner: &str, extra: &[(&str, &str)]) -> Vec<u8> {
    let ct = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="word/document.xml"/></Relationships>"#
    );
    let doc_xml = format!(
        r#"<w:document xmlns:w="{NS_W}" xmlns:r="{NS_R}"><w:body>{body_inner}</w:body></w:document>"#
    );
    let mut entries: Vec<(&str, &[u8], bool)> = vec![
        ("[Content_Types].xml", ct.as_bytes(), false),
        ("_rels/.rels", root_rels.as_bytes(), false),
        ("word/document.xml", doc_xml.as_bytes(), false),
    ];
    for &(name, body) in extra {
        entries.push((name, body.as_bytes(), false));
    }
    build_zip(&entries)
}

/// Builds a custom PPTX package with optional missing slide targets and speaker notes.
///
/// Accepts slide specs `(slide_file_num, title, body, notes_opt, include_slide_xml)`.
/// Returns PPTX ZIP bytes.
fn make_pptx(slides: &[(usize, &str, &str, Option<&str>, bool)]) -> Vec<u8> {
    let mut sld_ids = String::new();
    let mut pres_rels = String::new();
    let mut overrides = String::new();
    let mut owned_parts: Vec<(String, Vec<u8>)> = Vec::new();

    for (idx, &(file_num, title, body, notes, include_xml)) in slides.iter().enumerate() {
        let ordinal = idx + 1;
        let rid = format!("rIdSlide{ordinal}");
        let target = format!("slides/slide{file_num}.xml");
        sld_ids.push_str(&format!(
            r#"<p:sldId id="{}" r:id="{rid}"/>"#,
            255 + ordinal
        ));
        pres_rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/slide" Target="{target}"/>"#
        ));
        if !include_xml {
            continue;
        }
        overrides.push_str(&format!(
            r#"<Override PartName="/ppt/{target}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>"#
        ));
        let slide_xml = format!(
            r#"<p:sld xmlns:p="{NS_P}" xmlns:a="{NS_A}"><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#
        );
        owned_parts.push((format!("ppt/{target}"), slide_xml.into_bytes()));
        if let Some(note_text) = notes {
            let notes_target = format!("notesSlides/notesSlide{file_num}.xml");
            overrides.push_str(&format!(
                r#"<Override PartName="/ppt/{notes_target}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>"#
            ));
            let slide_rels = format!(
                r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rIdNotes" Type="{NS_R}/notesSlide" Target="../{notes_target}"/></Relationships>"#
            );
            owned_parts.push((
                format!("ppt/slides/_rels/slide{file_num}.xml.rels"),
                slide_rels.into_bytes(),
            ));
            let notes_xml = format!(
                r#"<p:notes xmlns:p="{NS_P}" xmlns:a="{NS_A}"><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes"/><p:cNvSpPr/><p:nvPr><p:ph type="body"/></p:nvPr></p:nvSpPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>{note_text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>"#
            );
            owned_parts.push((format!("ppt/{notes_target}"), notes_xml.into_bytes()));
        }
    }

    let ct = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="ppt/presentation.xml"/></Relationships>"#
    );
    let pres_xml = format!(
        r#"<p:presentation xmlns:p="{NS_P}" xmlns:r="{NS_R}"><p:sldIdLst>{sld_ids}</p:sldIdLst></p:presentation>"#
    );
    let pres_rels_xml =
        format!(r#"<Relationships xmlns="{NS_PKG_REL}">{pres_rels}</Relationships>"#);

    let mut entries: Vec<(&str, &[u8], bool)> = vec![
        ("[Content_Types].xml", ct.as_bytes(), false),
        ("_rels/.rels", root_rels.as_bytes(), false),
        ("ppt/presentation.xml", pres_xml.as_bytes(), false),
        (
            "ppt/_rels/presentation.xml.rels",
            pres_rels_xml.as_bytes(),
            false,
        ),
    ];
    for (name, data) in &owned_parts {
        entries.push((name.as_str(), data.as_slice(), false));
    }
    build_zip(&entries)
}

/// Ensures the deterministic synthetic fixture corpus from `build_fixtures.py` exists
/// on disk and returns the directory path holding all generated fixtures.
///
/// Accepts no parameters. Reuses Wave 1 fixtures if present or invokes
/// `extensionalities/fixtures/anydoc-office/build_fixtures.py` into an isolated
/// scratch directory under `extensionalities/target/`. Panics if fixture generation fails.
fn ensure_synthetic_corpus_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let w1_dir =
        manifest_dir.join("../../target/verification/20261211_anydoc-office-extract/w1/fixtures");
    if w1_dir.join("word_rich.docx").is_file() && w1_dir.join("book_multi.epub").is_file() {
        return w1_dir;
    }
    let out_dir = manifest_dir.join(
        "../../target/verification/20261211_anydoc-office-extract/correspondence-test-fixtures",
    );
    let script = manifest_dir.join("../../fixtures/anydoc-office/build_fixtures.py");
    let status = Command::new("python3")
        .arg("-B")
        .arg(&script)
        .arg("--out-dir")
        .arg(&out_dir)
        .status()
        .expect("run build_fixtures.py");
    assert!(status.success(), "build_fixtures.py failed with {status}");
    out_dir
}

/// Verifies DOCX mid-paragraph `<w:br w:type="page"/>` splitting vs ignored
/// `<w:lastRenderedPageBreak/>`, independent 1-based table and explicit-break counters,
/// and later-unit selection preserving original ordinals and footnotes.
#[test]
fn docx_mid_paragraph_explicit_break_and_independent_counters() {
    let footnotes = format!(
        r#"<w:footnotes xmlns:w="{NS_W}"><w:footnote w:id="1"><w:p><w:r><w:t>Footnote on final unit.</w:t></w:r></w:p></w:footnote></w:footnotes>"#
    );
    let doc_rels = format!(
        r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rIdFn" Type="{NS_R}/footnotes" Target="footnotes.xml"/></Relationships>"#
    );
    let body = r#"
        <w:p><w:r><w:t>Intro paragraph</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>T1A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>T1B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        <w:p><w:r><w:lastRenderedPageBreak/><w:t>Before explicit break</w:t><w:br w:type="page"/><w:t>After explicit break</w:t></w:r></w:p>
        <w:p><w:r><w:br w:type="page"/></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>T2A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>T2B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        <w:p><w:r><w:t>Closing cited block</w:t><w:footnoteReference w:id="1"/></w:r></w:p>
    "#;
    let bytes = make_docx(
        body,
        &[
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/footnotes.xml", &footnotes),
        ],
    );

    let plan = plan_docx(&bytes).expect("plan DOCX");
    // Expected units:
    // 1: DocumentBlock ("Intro paragraph")
    // 2: Table (marker_index = 1)
    // 3: DocumentBlock ("Before explicit break") — soft break ignored!
    // 4: PageBreak (marker_index = 1)
    // 5: DocumentBlock ("After explicit break")
    // 6: PageBreak (marker_index = 2)
    // 7: Table (marker_index = 2)
    // 8: DocumentBlock ("Closing cited block" + fn1)
    assert_eq!(plan.total_source_units, 8);
    assert_eq!(plan.table_count(), 2);
    assert_eq!(plan.explicit_page_break_count(), 2);
    assert!(!plan.capped);

    assert_eq!(plan.unit(2).unwrap().unit_kind, NativeUnit::Table);
    assert_eq!(plan.unit(2).unwrap().marker_index, Some(1));
    assert_eq!(plan.unit(3).unwrap().unit_kind, NativeUnit::DocumentBlock);
    assert_eq!(plan.unit(3).unwrap().marker_index, None);
    assert_eq!(plan.unit(4).unwrap().unit_kind, NativeUnit::PageBreak);
    assert_eq!(plan.unit(4).unwrap().marker_index, Some(1));
    assert_eq!(plan.unit(5).unwrap().unit_kind, NativeUnit::DocumentBlock);
    assert_eq!(plan.unit(6).unwrap().unit_kind, NativeUnit::PageBreak);
    assert_eq!(plan.unit(6).unwrap().marker_index, Some(2));
    assert_eq!(plan.unit(7).unwrap().unit_kind, NativeUnit::Table);
    assert_eq!(plan.unit(7).unwrap().marker_index, Some(2));

    // Whole-model correspondence MUST reject this document as ambiguous (never shift ordinals!).
    let whole_report = correspond_docx_whole_model(&bytes, &NativeSelection::All).unwrap();
    assert!(matches!(
        whole_report.strategy,
        CorrespondenceStrategy::NativeFallbackRequired { .. }
    ));
    assert!(
        whole_report
            .bindings
            .iter()
            .all(|b| matches!(b.outcome, CorrespondenceOutcome::Ambiguous { .. }))
    );

    // Selecting later units 7,8 via correspond_docx uses BoundedPartIsolation and preserves ordinals + footnote.
    let later_sel = parse_pages("7,8").unwrap();
    let later = correspond_docx(&bytes, &later_sel).unwrap();
    assert_eq!(later.strategy, CorrespondenceStrategy::BoundedPartIsolation);
    assert_eq!(later.bindings.len(), 2);

    assert_eq!(later.bindings[0].unit_index, 7);
    assert_eq!(later.bindings[0].unit_kind, NativeUnit::Table);
    assert_eq!(later.bindings[0].marker_index, Some(2));
    if let CorrespondenceOutcome::Bound { blocks, notes, .. } = &later.bindings[0].outcome {
        assert_no_synthetic_anchors(blocks);
        assert!(matches!(blocks.as_slice(), [Block::Table(_)]));
        assert!(flatten_blocks(blocks).contains("T2A"));
        assert!(notes.is_empty());
    } else {
        panic!("expected unit 7 Bound, got {:?}", later.bindings[0].outcome);
    }

    assert_eq!(later.bindings[1].unit_index, 8);
    assert_eq!(later.bindings[1].unit_kind, NativeUnit::DocumentBlock);
    if let CorrespondenceOutcome::Bound { blocks, notes, .. } = &later.bindings[1].outcome {
        assert_no_synthetic_anchors(blocks);
        assert!(flatten_blocks(blocks).contains("Closing cited block"));
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].id, "fn1");
    } else {
        panic!("expected unit 8 Bound, got {:?}", later.bindings[1].outcome);
    }

    // Selecting the split mid-paragraph range 3-5 isolates before/break/after cleanly.
    let split_sel = parse_pages("3-5").unwrap();
    let split = correspond_docx(&bytes, &split_sel).unwrap();
    assert_eq!(split.strategy, CorrespondenceStrategy::BoundedPartIsolation);
    assert_eq!(split.bindings.len(), 3);
    if let CorrespondenceOutcome::Bound { blocks, .. } = &split.bindings[0].outcome {
        let text = flatten_blocks(blocks);
        assert!(text.contains("Before explicit break"));
        assert!(!text.contains("After explicit break"));
    } else {
        panic!("expected unit 3 Bound");
    }
    assert_eq!(split.bindings[1].unit_kind, NativeUnit::PageBreak);
    assert_eq!(split.bindings[1].marker_index, Some(1));
    if let CorrespondenceOutcome::Bound { blocks, .. } = &split.bindings[2].outcome {
        let text = flatten_blocks(blocks);
        assert!(text.contains("After explicit break"));
        assert!(!text.contains("Before explicit break"));
    } else {
        panic!("expected unit 5 Bound");
    }
}

/// Verifies ambiguous DOCX whole-model correspondence detection when `anydoc`
/// collapses consecutive list paragraphs into one `Block::List`, and verifies
/// clean 1:1 `WholeModel` binding when no grouping or breaks occur.
#[test]
fn docx_ambiguous_grouped_list_rejected_and_simple_whole_model_accepted() {
    let numbering = format!(
        r#"<w:numbering xmlns:w="{NS_W}"><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>"#
    );
    let doc_rels = format!(
        r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rIdNum" Type="{NS_R}/numbering" Target="numbering.xml"/></Relationships>"#
    );
    let grouped_body = r#"
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Item one</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Item two</w:t></w:r></w:p>
        <w:p><w:r><w:t>Trailing paragraph</w:t></w:r></w:p>
    "#;
    let grouped_bytes = make_docx(
        grouped_body,
        &[
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &numbering),
        ],
    );

    let report = correspond_docx_whole_model(&grouped_bytes, &NativeSelection::All).unwrap();
    assert!(
        matches!(
            report.strategy,
            CorrespondenceStrategy::NativeFallbackRequired { .. }
        ),
        "grouped list paragraphs must fail strict whole-model check rather than shift ordinals"
    );
    assert_eq!(report.plan.total_source_units, 3);
    assert_eq!(report.bindings[2].unit_index, 3);
    assert!(matches!(
        report.bindings[2].outcome,
        CorrespondenceOutcome::Ambiguous { .. }
    ));

    // Simple 1:1 DOCX succeeds directly via WholeModel.
    let simple_body = r#"
        <w:p><w:r><w:t>First plain paragraph</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>CellA</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        <w:p><w:r><w:t>Second plain paragraph</w:t></w:r></w:p>
    "#;
    let simple_bytes = make_docx(simple_body, &[]);
    let simple_report = correspond_docx(&simple_bytes, &parse_pages("2,3").unwrap()).unwrap();
    assert_eq!(simple_report.strategy, CorrespondenceStrategy::WholeModel);
    assert_eq!(simple_report.bindings.len(), 2);
    assert_eq!(simple_report.bindings[0].unit_index, 2);
    assert_eq!(simple_report.bindings[0].marker_index, Some(1));
    assert_eq!(simple_report.bindings[1].unit_index, 3);
}

/// Verifies the 4,096-unit DOCX pre-selection cap is preserved without panicking.
#[test]
fn docx_preserves_4096_unit_cap() {
    let mut body = String::new();
    for i in 1..=4100 {
        body.push_str(&format!("<w:p><w:r><w:t>P{i}</w:t></w:r></w:p>"));
    }
    let bytes = make_docx(&body, &[]);
    let plan = plan_docx(&bytes).expect("plan large DOCX");
    assert_eq!(plan.total_source_units, DOCX_UNIT_CAP);
    assert!(plan.capped);
    assert!(
        plan.omissions
            .iter()
            .any(|o| o.code == "docx_unit_cap_exceeded"),
        "expected docx_unit_cap_exceeded omission"
    );
}

/// Verifies PPTX missing earlier slide omission preserves later slide ordinal 3,
/// `source_part`, and owning speaker notes via bounded single-slide isolation.
#[test]
fn pptx_missing_slide_two_preserves_slide_three_ordinal_and_notes() {
    let bytes = make_pptx(&[
        (1, "Slide One", "Opening body", Some("Slide one note"), true),
        (2, "Missing Slide Two", "Should be omitted", None, false),
        (
            3,
            "Slide Three",
            "Surviving third slide body",
            Some("Slide three speaker note"),
            true,
        ),
    ]);

    let plan = plan_pptx(&bytes).expect("plan PPTX");
    assert_eq!(plan.total_source_units, 3);
    assert_eq!(plan.omissions.len(), 1);
    assert_eq!(plan.omissions[0].unit_index, 2);
    assert_eq!(
        plan.omissions[0].source_part.as_deref(),
        Some("ppt/slides/slide2.xml")
    );
    assert!(matches!(
        plan.unit(2).unwrap().status,
        PlannedUnitStatus::Omitted { .. }
    ));
    assert_eq!(
        plan.unit(3).unwrap().source_part.as_deref(),
        Some("ppt/slides/slide3.xml")
    );
    assert_eq!(
        plan.unit(3).unwrap().notes_part.as_deref(),
        Some("ppt/notesSlides/notesSlide3.xml")
    );

    // Selecting 2-3 records explicit omission for 2 and binds 3 with its notes!
    let report = correspond_pptx(&bytes, &parse_pages("2-3").unwrap()).unwrap();
    assert_eq!(
        report.strategy,
        CorrespondenceStrategy::BoundedPartIsolation
    );
    assert_eq!(report.bindings.len(), 2);

    assert_eq!(report.bindings[0].unit_index, 2);
    assert_eq!(report.bindings[0].marker_index, Some(2));
    assert!(matches!(
        report.bindings[0].outcome,
        CorrespondenceOutcome::Omitted { .. }
    ));

    assert_eq!(report.bindings[1].unit_index, 3);
    assert_eq!(report.bindings[1].marker_index, Some(3));
    assert_eq!(
        report.bindings[1].source_part.as_deref(),
        Some("ppt/slides/slide3.xml")
    );
    assert_eq!(
        report.bindings[1].notes_part.as_deref(),
        Some("ppt/notesSlides/notesSlide3.xml")
    );
    if let CorrespondenceOutcome::Bound { blocks, .. } = &report.bindings[1].outcome {
        assert_no_synthetic_anchors(blocks);
        let text = flatten_blocks(blocks);
        assert!(text.contains("Surviving third slide body"));
        assert!(text.contains("Slide three speaker note"));
        assert!(!text.contains("Opening body"));
        assert!(!text.contains("Slide one note"));
        assert!(blocks.iter().any(|b| matches!(b, Block::BlockQuote(_))));
    } else {
        panic!("expected slide 3 Bound");
    }
}

/// Verifies ODP multi-slide planning and bounded single-slide isolation keep
/// later slide ordinals and owning `<presentation:notes>` intact.
#[test]
fn odp_later_slide_preserves_ordinal_and_notes() {
    let content = format!(
        r#"<office:document-content xmlns:office="{NS_ODF_OFFICE}" xmlns:text="{NS_ODF_TEXT}" xmlns:draw="{NS_ODF_DRAW}" xmlns:presentation="{NS_ODF_PRES}">
        <office:body><office:presentation>
          <draw:page draw:name="slide1"><draw:frame><draw:text-box><text:p>ODP First Body</text:p></draw:text-box></draw:frame>
            <presentation:notes><draw:frame><draw:text-box><text:p>Notes for slide one</text:p></draw:text-box></draw:frame></presentation:notes>
          </draw:page>
          <draw:page draw:name="slide2"><draw:frame><draw:text-box><text:p>ODP Second Body</text:p></draw:text-box></draw:frame></draw:page>
          <draw:page draw:name="slide3"><draw:frame><draw:text-box><text:p>ODP Third Body</text:p></draw:text-box></draw:frame>
            <presentation:notes><draw:frame><draw:text-box><text:p>Notes for slide three</text:p></draw:text-box></draw:frame></presentation:notes>
          </draw:page>
        </office:presentation></office:body></office:document-content>"#
    );
    let mime = "application/vnd.oasis.opendocument.presentation";
    let bytes = build_zip(&[
        ("mimetype", mime.as_bytes(), true),
        ("content.xml", content.as_bytes(), false),
    ]);

    let plan = plan_odp(&bytes).expect("plan ODP");
    assert_eq!(plan.total_source_units, 3);
    assert_eq!(
        plan.unit(3).unwrap().notes_part.as_deref(),
        Some("content.xml#slide/3/notes")
    );

    let report = correspond_odp(&bytes, &parse_pages("3-3").unwrap()).unwrap();
    assert_eq!(
        report.strategy,
        CorrespondenceStrategy::BoundedPartIsolation
    );
    assert_eq!(report.bindings.len(), 1);
    assert_eq!(report.bindings[0].unit_index, 3);
    assert_eq!(report.bindings[0].marker_index, Some(3));
    if let CorrespondenceOutcome::Bound { blocks, .. } = &report.bindings[0].outcome {
        assert_no_synthetic_anchors(blocks);
        let text = flatten_blocks(blocks);
        assert!(text.contains("ODP Third Body"));
        assert!(text.contains("Notes for slide three"));
        assert!(!text.contains("ODP First Body"));
        assert!(!text.contains("Notes for slide one"));
        assert!(blocks.iter().any(|b| matches!(b, Block::BlockQuote(_))));
    } else {
        panic!("expected ODP slide 3 Bound");
    }
}

/// Verifies EPUB with empty and missing earlier spine items records explicit
/// omissions and preserves chapter 4's original ordinal and `href` without
/// synthetic book titles or chapter-start anchors.
#[test]
fn epub_empty_and_missing_spine_items_preserve_later_chapter_ordinal_and_href() {
    let container = format!(
        r#"<container version="1.0" xmlns="{NS_CONTAINER}"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#
    );
    let opf = format!(
        r#"<package xmlns="{NS_OPF}" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Book Title Should Not Leak Into Chapter</dc:title></metadata>
        <manifest>
          <item id="c1" href="chapters/ch1.xhtml" media-type="application/xhtml+xml"/>
          <item id="c2" href="chapters/ch2_empty.xhtml" media-type="application/xhtml+xml"/>
          <item id="c3" href="chapters/ch3_missing.xhtml" media-type="application/xhtml+xml"/>
          <item id="c4" href="chapters/ch4.xhtml" media-type="application/xhtml+xml"/>
        </manifest>
        <spine><itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/><itemref idref="c4"/></spine></package>"#
    );
    let ch1 = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>First</h1><p>Chapter one prose.</p></body></html>"#;
    let ch2 = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body>   </body></html>"#;
    let ch4 = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Fourth</h1><p>Chapter four prose.</p></body></html>"#;

    let bytes = build_zip(&[
        ("mimetype", b"application/epub+zip", true),
        ("META-INF/container.xml", container.as_bytes(), false),
        ("OEBPS/content.opf", opf.as_bytes(), false),
        ("OEBPS/chapters/ch1.xhtml", ch1.as_bytes(), false),
        ("OEBPS/chapters/ch2_empty.xhtml", ch2.as_bytes(), false),
        ("OEBPS/chapters/ch4.xhtml", ch4.as_bytes(), false),
    ]);

    let plan = plan_epub(&bytes).expect("plan EPUB");
    assert_eq!(plan.total_source_units, 4);
    assert_eq!(plan.omissions.len(), 2);
    assert_eq!(plan.omissions[0].unit_index, 2);
    assert_eq!(plan.omissions[0].code, "epub_empty_spine_item");
    assert_eq!(plan.omissions[1].unit_index, 3);
    assert_eq!(plan.omissions[1].code, "epub_missing_spine_part");

    let report = correspond_epub(&bytes, &parse_pages("2-4").unwrap()).unwrap();
    assert_eq!(
        report.strategy,
        CorrespondenceStrategy::BoundedPartIsolation
    );
    assert_eq!(report.bindings.len(), 3);

    assert_eq!(report.bindings[0].unit_index, 2);
    assert!(matches!(
        report.bindings[0].outcome,
        CorrespondenceOutcome::Omitted { ref code, .. } if code == "epub_empty_spine_item"
    ));
    assert_eq!(report.bindings[1].unit_index, 3);
    assert!(matches!(
        report.bindings[1].outcome,
        CorrespondenceOutcome::Omitted { ref code, .. } if code == "epub_missing_spine_part"
    ));
    assert_eq!(report.bindings[2].unit_index, 4);
    assert_eq!(report.bindings[2].marker_index, Some(4));
    assert_eq!(
        report.bindings[2].source_part.as_deref(),
        Some("OEBPS/chapters/ch4.xhtml")
    );
    assert_eq!(
        report.bindings[2].label.as_deref(),
        Some("chapters/ch4.xhtml")
    );
    if let CorrespondenceOutcome::Bound { blocks, .. } = &report.bindings[2].outcome {
        assert_no_synthetic_anchors(blocks);
        let text = flatten_blocks(blocks);
        assert!(text.contains("Chapter four prose."));
        assert!(!text.contains("Book Title Should Not Leak Into Chapter"));
        assert!(!text.contains("Chapter one prose."));
    } else {
        panic!("expected chapter 4 Bound");
    }
}

/// Verifies repeated/identical slide titles and chapter headings never confuse
/// part-identity binding in PPTX, ODP, or EPUB.
#[test]
fn repeated_identical_labels_preserve_exact_part_identity() {
    // PPTX: three slides all titled "Summary" with distinct bodies and notes.
    let pptx = make_pptx(&[
        (1, "Summary", "Alpha payload", Some("Note Alpha"), true),
        (2, "Summary", "Beta payload", Some("Note Beta"), true),
        (3, "Summary", "Gamma payload", Some("Note Gamma"), true),
    ]);
    let s2 = correspond_pptx(&pptx, &parse_pages("2-2").unwrap()).unwrap();
    assert_eq!(s2.bindings.len(), 1);
    assert_eq!(s2.bindings[0].unit_index, 2);
    assert_eq!(s2.bindings[0].label.as_deref(), Some("Summary"));
    if let CorrespondenceOutcome::Bound { blocks, .. } = &s2.bindings[0].outcome {
        let text = flatten_blocks(blocks);
        assert!(text.contains("Beta payload") && text.contains("Note Beta"));
        assert!(!text.contains("Alpha payload") && !text.contains("Gamma payload"));
    } else {
        panic!("expected PPTX slide 2 Bound");
    }

    // EPUB: three chapters all titled "Overview" with distinct bodies.
    let container = format!(
        r#"<container version="1.0" xmlns="{NS_CONTAINER}"><rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#
    );
    let opf = format!(
        r#"<package xmlns="{NS_OPF}" version="3.0"><metadata/><manifest>
          <item id="a" href="a.xhtml" media-type="application/xhtml+xml"/>
          <item id="b" href="b.xhtml" media-type="application/xhtml+xml"/>
          <item id="c" href="c.xhtml" media-type="application/xhtml+xml"/>
        </manifest><spine><itemref idref="a"/><itemref idref="b"/><itemref idref="c"/></spine></package>"#
    );
    let a = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Overview</h1><p>Unique First</p></body></html>"#;
    let b = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Overview</h1><p>Unique Second</p></body></html>"#;
    let c = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Overview</h1><p>Unique Third</p></body></html>"#;
    let epub = build_zip(&[
        ("mimetype", b"application/epub+zip", true),
        ("META-INF/container.xml", container.as_bytes(), false),
        ("content.opf", opf.as_bytes(), false),
        ("a.xhtml", a.as_bytes(), false),
        ("b.xhtml", b.as_bytes(), false),
        ("c.xhtml", c.as_bytes(), false),
    ]);
    let ch3 = correspond_epub(&epub, &parse_pages("3-3").unwrap()).unwrap();
    assert_eq!(ch3.bindings.len(), 1);
    assert_eq!(ch3.bindings[0].unit_index, 3);
    assert_eq!(ch3.bindings[0].label.as_deref(), Some("c.xhtml"));
    if let CorrespondenceOutcome::Bound { blocks, .. } = &ch3.bindings[0].outcome {
        assert_no_synthetic_anchors(blocks);
        let text = flatten_blocks(blocks);
        assert!(text.contains("Unique Third"));
        assert!(!text.contains("Unique First") && !text.contains("Unique Second"));
    } else {
        panic!("expected EPUB chapter 3 Bound");
    }
}

/// Verifies PPT/PPS/POT single-document selection semantics per ADR-002:
/// bare positive first-N saturates at 1, explicit `1-1` succeeds, and explicit
/// ranges addressing >1 (`2`, `1-2`, `1,3`) are rejected with an unsupported error.
#[test]
fn binary_ppt_single_document_selection_rules() {
    let plan = plan_binary_ppt();
    assert_eq!(plan.total_source_units, 1);
    assert_eq!(plan.primary_unit_kind, NativeUnit::Document);
    assert_eq!(plan.unit(1).unwrap().marker_index, None);

    // Allowed selections.
    assert!(validate_binary_deck_selection(&NativeSelection::All).is_ok());
    assert!(validate_binary_deck_selection(&NativeSelection::FirstN { count: 1 }).is_ok());
    assert!(validate_binary_deck_selection(&NativeSelection::FirstN { count: 5 }).is_ok());
    assert!(validate_binary_deck_selection(&parse_pages("1").unwrap()).is_ok());
    assert!(validate_binary_deck_selection(&parse_pages("1-1").unwrap()).is_ok());

    // Rejected explicit ranges beyond unit 1.
    let err_two = validate_binary_deck_selection(&NativeSelection::Ranges {
        ranges: vec![NativeRange { start: 2, end: 2 }],
    })
    .unwrap_err();
    assert!(err_two.contains("unsupported selection"));

    let err_one_two = validate_binary_deck_selection(&parse_pages("1-2").unwrap()).unwrap_err();
    assert!(err_one_two.contains("unsupported selection"));

    let err_disjoint = validate_binary_deck_selection(&parse_pages("1,3").unwrap()).unwrap_err();
    assert!(err_disjoint.contains("unsupported selection"));

    // FirstN(0) rejected.
    assert!(validate_binary_deck_selection(&NativeSelection::FirstN { count: 0 }).is_err());
}

/// Verifies RTF logical top-level block planning numbers data tables independently (1-based).
#[test]
fn rtf_logical_blocks_number_data_tables_independently() {
    let rtf = br#"{\rtf1\ansi\deff0
\pard First paragraph.\par
\trowd\cellx2000\cellx4000\intbl H1\cell H2\cell\row
\trowd\cellx2000\cellx4000\intbl A1\cell A2\cell\row
\pard Middle paragraph.\par
\trowd\cellx2000\cellx4000\intbl K1\cell K2\cell\row
\trowd\cellx2000\cellx4000\intbl B1\cell B2\cell\row
\pard Final paragraph.\par
}"#;

    let report = correspond_doc_or_rtf(rtf, PlannedOfficeFormat::Rtf, &NativeSelection::All)
        .expect("correspond RTF");
    assert_eq!(report.strategy, CorrespondenceStrategy::WholeModel);
    assert_eq!(report.plan.table_count(), 2);

    let tables: Vec<_> = report
        .bindings
        .iter()
        .filter(|b| b.unit_kind == NativeUnit::Table)
        .collect();
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0].marker_index, Some(1));
    assert_eq!(tables[1].marker_index, Some(2));
    assert!(tables[1].unit_index > tables[0].unit_index);

    // Selecting ONLY the second table preserves its original unit_index AND marker_index == Some(2).
    let second_idx = tables[1].unit_index;
    let single = correspond_doc_or_rtf(
        rtf,
        PlannedOfficeFormat::Rtf,
        &parse_pages(&format!("{second_idx}-{second_idx}")).unwrap(),
    )
    .unwrap();
    assert_eq!(single.bindings.len(), 1);
    assert_eq!(single.bindings[0].unit_index, second_idx);
    assert_eq!(single.bindings[0].marker_index, Some(2));
}

/// Exercises EVERY synthetic Office/ODF/RTF/EPUB fixture produced by `build_fixtures.py`
/// through `office_plan` + `anydoc::to_document` as the Wave 2 Correspondence Gate.
#[test]
fn synthetic_corpus_correspondence_gate_all_required_journeys() {
    let dir = ensure_synthetic_corpus_dir();

    // 1. Rich DOCX (tables=2, explicit_page_breaks=1, soft break ignored, footnotes + endnotes + math)
    let word_rich = std::fs::read(dir.join("word_rich.docx")).expect("read word_rich.docx");
    let docx_report =
        correspond_docx(&word_rich, &NativeSelection::All).expect("correspond word_rich");
    assert_eq!(docx_report.plan.table_count(), 2);
    assert_eq!(docx_report.plan.explicit_page_break_count(), 1);
    assert_eq!(
        docx_report.strategy,
        CorrespondenceStrategy::BoundedPartIsolation,
        "word_rich.docx has grouped list + explicit mid-paragraph break and resolves cleanly via bounded isolation"
    );
    let mut saw_fn = false;
    let mut saw_en = false;
    let mut saw_math = false;
    for binding in &docx_report.bindings {
        if let CorrespondenceOutcome::Bound { blocks, notes, .. } = &binding.outcome {
            assert_no_synthetic_anchors(blocks);
            for note in notes {
                if note.id == "fn1" {
                    saw_fn = true;
                }
                if note.id == "en1" {
                    saw_en = true;
                }
            }
            if blocks.iter().any(|b| match b {
                Block::Math(tex) => tex.contains("E=mc"),
                Block::Paragraph(inlines) => inlines
                    .iter()
                    .any(|i| matches!(i, Inline::Math(tex) if tex.contains("E=mc"))),
                _ => false,
            }) {
                saw_math = true;
            }
        } else {
            panic!(
                "word_rich.docx unit {} failed correspondence: {:?}",
                binding.unit_index, binding.outcome
            );
        }
    }
    assert!(saw_fn, "word_rich.docx must bind footnote fn1");
    assert!(saw_en, "word_rich.docx must bind endnote en1");
    assert!(saw_math, "word_rich.docx must bind OMML math");

    // 2. Word OOXML variants (.docm, .dotx, .dotm)
    for variant in [
        "macro_doc.docm",
        "template_doc.dotx",
        "macro_template_doc.dotm",
    ] {
        let bytes = std::fs::read(dir.join(variant)).unwrap();
        let rep = correspond_docx(&bytes, &NativeSelection::All).expect(variant);
        assert_eq!(
            rep.strategy,
            CorrespondenceStrategy::WholeModel,
            "{variant} should bind cleanly via WholeModel"
        );
        assert!(rep.plan.total_source_units >= 2, "{variant} unit count");
    }

    // 3. ODT / OTT
    for (name, min_tables) in [("word_odf.odt", 1usize), ("template_odf.ott", 0usize)] {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let plan = plan_odt(&bytes).expect(name);
        assert_eq!(plan.table_count(), min_tables, "{name} table count");
        let rep = correspond_odt(&bytes, &NativeSelection::All).expect(name);
        assert!(
            matches!(
                rep.strategy,
                CorrespondenceStrategy::WholeModel | CorrespondenceStrategy::BoundedPartIsolation
            ),
            "{name} correspondence strategy: {:?}",
            rep.strategy
        );
        for binding in &rep.bindings {
            assert!(
                matches!(binding.outcome, CorrespondenceOutcome::Bound { .. }),
                "{name} unit {} must bind cleanly",
                binding.unit_index
            );
        }
    }

    // 4. Legacy DOC & RTF
    let doc_bytes = std::fs::read(dir.join("legacy_word.doc")).unwrap();
    let doc_rep =
        correspond_doc_or_rtf(&doc_bytes, PlannedOfficeFormat::Doc, &NativeSelection::All)
            .expect("legacy_word.doc");
    assert_eq!(doc_rep.strategy, CorrespondenceStrategy::WholeModel);
    assert!(doc_rep.plan.total_source_units >= 3);

    let rtf_bytes = std::fs::read(dir.join("rich_memo.rtf")).unwrap();
    let rtf_rep =
        correspond_doc_or_rtf(&rtf_bytes, PlannedOfficeFormat::Rtf, &NativeSelection::All)
            .expect("rich_memo.rtf");
    assert_eq!(rtf_rep.strategy, CorrespondenceStrategy::WholeModel);
    assert_eq!(rtf_rep.plan.table_count(), 1);
    assert!(rtf_rep.plan.total_source_units >= 4);

    // 5. Modern presentations (.pptx, .pptm, .ppsx, .ppsm, .potx, .potm)
    for (name, expected_slides) in [
        ("deck_modern.pptx", 3usize),
        ("deck_macro.pptm", 2usize),
        ("show_modern.ppsx", 2usize),
        ("show_macro.ppsm", 2usize),
        ("template_deck.potx", 2usize),
        ("template_macro_deck.potm", 2usize),
    ] {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let rep = correspond_pptx(&bytes, &NativeSelection::All).expect(name);
        assert_eq!(rep.strategy, CorrespondenceStrategy::BoundedPartIsolation);
        assert_eq!(rep.plan.total_source_units, expected_slides, "{name}");
        for binding in &rep.bindings {
            if let CorrespondenceOutcome::Bound { blocks, .. } = &binding.outcome {
                assert_no_synthetic_anchors(blocks);
                assert!(
                    !blocks.is_empty(),
                    "{name} slide {} empty",
                    binding.unit_index
                );
            } else {
                panic!("{name} slide {} not bound", binding.unit_index);
            }
        }
    }

    // Check deck_modern.pptx reversed-filename presentation order + notes ownership on slides 1 & 3.
    let deck_modern = std::fs::read(dir.join("deck_modern.pptx")).unwrap();
    let dm_rep = correspond_pptx(&deck_modern, &NativeSelection::All).unwrap();
    assert_eq!(
        dm_rep.bindings[0].source_part.as_deref(),
        Some("ppt/slides/slide3.xml")
    );
    assert!(dm_rep.bindings[0].notes_part.is_some());
    assert!(dm_rep.bindings[1].notes_part.is_none());
    assert_eq!(
        dm_rep.bindings[2].source_part.as_deref(),
        Some("ppt/slides/slide1.xml")
    );
    assert!(dm_rep.bindings[2].notes_part.is_some());

    // 6. Fallback missing slide PPTX (slide 1 omitted, slide 2 bound at ordinal 2 with note)
    let missing_pptx = std::fs::read(dir.join("fallback_missing_slide.pptx")).unwrap();
    let miss_rep = correspond_pptx(&missing_pptx, &NativeSelection::All).unwrap();
    assert_eq!(miss_rep.plan.total_source_units, 2);
    assert_eq!(miss_rep.plan.omissions.len(), 1);
    assert_eq!(miss_rep.plan.omissions[0].unit_index, 1);
    assert!(matches!(
        miss_rep.bindings[0].outcome,
        CorrespondenceOutcome::Omitted { .. }
    ));
    assert_eq!(miss_rep.bindings[1].unit_index, 2);
    assert_eq!(miss_rep.bindings[1].marker_index, Some(2));
    if let CorrespondenceOutcome::Bound { blocks, .. } = &miss_rep.bindings[1].outcome {
        let text = flatten_blocks(blocks);
        assert!(text.contains("Preserves original ordinal two."));
        assert!(text.contains("Slide two note."));
    } else {
        panic!("expected surviving slide 2 Bound");
    }

    // 7. ODP / OTP
    for (name, expected_slides) in [("deck_odf.odp", 3usize), ("template_odp.otp", 2usize)] {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let rep = correspond_odp(&bytes, &NativeSelection::All).expect(name);
        assert_eq!(rep.strategy, CorrespondenceStrategy::BoundedPartIsolation);
        assert_eq!(rep.plan.total_source_units, expected_slides, "{name}");
        for binding in &rep.bindings {
            if let CorrespondenceOutcome::Bound { blocks, .. } = &binding.outcome {
                assert_no_synthetic_anchors(blocks);
                assert!(
                    !blocks.is_empty(),
                    "{name} slide {} empty",
                    binding.unit_index
                );
            } else {
                panic!("{name} slide {} not bound", binding.unit_index);
            }
        }
    }

    // 8. Binary decks (.ppt, .pps, .pot)
    for name in ["legacy_deck.ppt", "legacy_show.pps", "legacy_template.pot"] {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let rep = correspond_ppt(&bytes, &NativeSelection::FirstN { count: 5 }).expect(name);
        assert_eq!(rep.strategy, CorrespondenceStrategy::WholeModel);
        assert_eq!(rep.plan.total_source_units, 1);
        assert_eq!(rep.bindings.len(), 1);
        assert_eq!(rep.bindings[0].unit_index, 1);
        assert_eq!(rep.bindings[0].unit_kind, NativeUnit::Document);
        assert_eq!(rep.bindings[0].marker_index, None);
        if let CorrespondenceOutcome::Bound { blocks, .. } = &rep.bindings[0].outcome {
            assert_no_synthetic_anchors(blocks);
            assert!(!blocks.is_empty(), "{name} blocks must not be empty");
        } else {
            panic!("{name} not bound");
        }
        assert!(
            correspond_ppt(&bytes, &parse_pages("1-2").unwrap()).is_err(),
            "{name} must reject 1-2"
        );
    }

    // 9. Multi-chapter EPUB (item 2 empty omitted; items 1, 3, 4 bound with original ordinals + hrefs)
    let epub_bytes = std::fs::read(dir.join("book_multi.epub")).unwrap();
    let epub_rep = correspond_epub(&epub_bytes, &NativeSelection::All).expect("book_multi.epub");
    assert_eq!(
        epub_rep.strategy,
        CorrespondenceStrategy::BoundedPartIsolation
    );
    assert_eq!(epub_rep.plan.total_source_units, 4);
    assert_eq!(epub_rep.plan.omissions.len(), 1);
    assert_eq!(epub_rep.plan.omissions[0].unit_index, 2);
    assert!(matches!(
        epub_rep.bindings[1].outcome,
        CorrespondenceOutcome::Omitted { .. }
    ));
    assert_eq!(epub_rep.bindings[2].unit_index, 3);
    assert_eq!(
        epub_rep.bindings[2].label.as_deref(),
        Some("chapters/ch3.xhtml")
    );
    assert_eq!(epub_rep.bindings[3].unit_index, 4);
    assert_eq!(
        epub_rep.bindings[3].label.as_deref(),
        Some("chapters/ch4.xhtml")
    );
    for idx in [0, 2, 3] {
        if let CorrespondenceOutcome::Bound { blocks, .. } = &epub_rep.bindings[idx].outcome {
            assert_no_synthetic_anchors(blocks);
            assert!(!blocks.is_empty());
        } else {
            panic!("book_multi.epub item {} not bound", idx + 1);
        }
    }
}
