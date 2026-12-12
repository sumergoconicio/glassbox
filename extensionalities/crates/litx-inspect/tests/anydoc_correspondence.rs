//! Module: glassbox-inspect correspondence gate integration tests.
//! File: anydoc_correspondence.rs.
//! Responsibility: Verify pre-selection source ordinals, independent table/page-break counters, omission preservation, synthetic-anchor suppression, single-deck selection rules, and `anydoc` correspondence across all Office/ODF/RTF/EPUB formats and synthetic fixtures.

use anydoc::model::{Block, CellSlot, Inline, inlines_to_plain_text};
use glassbox_inspect::office_plan::{
    CorrespondenceOutcome, CorrespondenceStrategy, DOCX_UNIT_CAP, MAX_CUMULATIVE_ISOLATION_BYTES,
    PlannedOfficeFormat, PlannedUnitStatus, correspond_doc_or_rtf, correspond_docx,
    correspond_docx_whole_model, correspond_epub, correspond_odp, correspond_odt, correspond_ppt,
    correspond_pptx, plan_binary_ppt, plan_docx, plan_epub, plan_odp, plan_odt, plan_pptx,
    validate_binary_deck_selection,
};
use glassbox_inspect::reports::{NativeRange, NativeSelection, NativeUnit};
use glassbox_inspect::selection::parse_pages;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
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
const NS_ODF_TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";
const NS_ODF_STYLE: &str = "urn:oasis:names:tc:opendocument:xmlns:style:1.0";
const NS_ODF_FO: &str = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0";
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

/// Generates the deterministic synthetic fixture corpus from `build_fixtures.py`
/// once per test binary under `extensionalities/target/tests/anydoc_correspondence_corpus`.
///
/// Accepts no parameters. Returns the directory path holding all generated fixtures.
/// Panics if `python3` or `build_fixtures.py` fails.
fn ensure_synthetic_corpus_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let script = manifest_dir.join("../../fixtures/anydoc-office/build_fixtures.py");
        let out_dir = manifest_dir.join("../../target/tests/anydoc_correspondence_corpus");
        std::fs::create_dir_all(&out_dir).expect("create anydoc_correspondence corpus dir");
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
/// coalesces consecutive `Quote`-styled paragraphs into one `Block::BlockQuote`,
/// and verifies clean 1:1 `WholeModel` binding for grouped list runs and simple blocks.
#[test]
fn docx_ambiguous_grouped_list_rejected_and_simple_whole_model_accepted() {
    // 1. Consecutive `Quote`-styled paragraphs coalesce in `anydoc` into a single
    //    `Block::BlockQuote` (3 planned units -> 2 emitted blocks), so strict whole-model
    //    correspondence MUST reject rather than shift unit 3's ordinal!
    let styles = format!(
        r#"<w:styles xmlns:w="{NS_W}"><w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/></w:style></w:styles>"#
    );
    let styles_rels = format!(
        r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rIdStyles" Type="{NS_R}/styles" Target="styles.xml"/></Relationships>"#
    );
    let coalesced_quote_body = r#"
        <w:p><w:pPr><w:pStyle w:val="Quote"/></w:pPr><w:r><w:t>Quote line one</w:t></w:r></w:p>
        <w:p><w:pPr><w:pStyle w:val="Quote"/></w:pPr><w:r><w:t>Quote line two</w:t></w:r></w:p>
        <w:p><w:r><w:t>Trailing paragraph</w:t></w:r></w:p>
    "#;
    let coalesced_bytes = make_docx(
        coalesced_quote_body,
        &[
            ("word/_rels/document.xml.rels", &styles_rels),
            ("word/styles.xml", &styles),
        ],
    );

    let report = correspond_docx_whole_model(&coalesced_bytes, &NativeSelection::All).unwrap();
    assert!(
        matches!(
            report.strategy,
            CorrespondenceStrategy::NativeFallbackRequired { .. }
        ),
        "coalesced quote paragraphs must fail strict whole-model check rather than shift ordinals"
    );
    assert_eq!(report.anydoc_calls, 1);
    assert_eq!(report.plan.total_source_units, 3);
    assert_eq!(report.bindings[2].unit_index, 3);
    assert!(matches!(
        report.bindings[2].outcome,
        CorrespondenceOutcome::Ambiguous { .. }
    ));

    // 2. Contiguous list paragraphs preserve exact 1:1 paragraph source identity
    //    (3 planned units -> 2 whole-model blocks), so strict whole-model rejects
    //    coalescing while `correspond_docx` isolates every item 1:1 with `list_context`.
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
    let grouped_whole = correspond_docx_whole_model(&grouped_bytes, &NativeSelection::All).unwrap();
    assert!(
        matches!(
            grouped_whole.strategy,
            CorrespondenceStrategy::NativeFallbackRequired { .. }
        ),
        "coalesced list paragraphs must fail strict whole-model check rather than shift unit 3"
    );
    assert_eq!(grouped_whole.anydoc_calls, 1);
    assert_eq!(grouped_whole.plan.total_source_units, 3);
    assert_eq!(grouped_whole.bindings[2].unit_index, 3);

    let grouped_rep = correspond_docx(&grouped_bytes, &NativeSelection::All).unwrap();
    assert_eq!(
        grouped_rep.strategy,
        CorrespondenceStrategy::BoundedPartIsolation
    );
    assert_eq!(grouped_rep.plan.total_source_units, 3);
    assert_eq!(grouped_rep.bindings.len(), 3);
    assert_eq!(
        grouped_rep.bindings[0].list_context.as_ref().map(|c| (
            c.depth,
            c.ordered,
            c.item_number,
            c.is_continuation
        )),
        Some((0, false, 1, false))
    );
    assert_eq!(
        grouped_rep.bindings[1].list_context.as_ref().map(|c| (
            c.depth,
            c.ordered,
            c.item_number,
            c.is_continuation
        )),
        Some((0, false, 2, false))
    );
    assert!(grouped_rep.bindings[2].list_context.is_none());

    // 3. Simple 1:1 DOCX succeeds directly via WholeModel.
    let simple_body = r#"
        <w:p><w:r><w:t>First plain paragraph</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>CellA</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        <w:p><w:r><w:t>Second plain paragraph</w:t></w:r></w:p>
    "#;
    let simple_bytes = make_docx(simple_body, &[]);
    let simple_report = correspond_docx(&simple_bytes, &parse_pages("2,3").unwrap()).unwrap();
    assert_eq!(simple_report.strategy, CorrespondenceStrategy::WholeModel);
    assert_eq!(simple_report.anydoc_calls, 1);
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

    // 1. Rich DOCX (14 1:1 units, tables=2, explicit_page_breaks=1, soft break ignored, footnotes + endnotes + math)
    let word_rich = std::fs::read(dir.join("word_rich.docx")).expect("read word_rich.docx");
    let docx_report =
        correspond_docx(&word_rich, &NativeSelection::All).expect("correspond word_rich");
    assert_eq!(docx_report.plan.total_source_units, 14);
    assert_eq!(docx_report.plan.table_count(), 2);
    assert_eq!(docx_report.plan.explicit_page_break_count(), 1);
    assert_eq!(
        docx_report.strategy,
        CorrespondenceStrategy::BoundedPartIsolation,
        "word_rich.docx has nested list items + explicit mid-paragraph break and resolves 1:1 via bounded isolation"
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
    let u3_ctx = docx_report.bindings[2]
        .list_context
        .as_ref()
        .expect("unit 3 must carry parent RichListContext");
    assert_eq!(u3_ctx.depth, 0);
    assert!(!u3_ctx.ordered);
    assert!(!u3_ctx.is_continuation);
    let u4_ctx = docx_report.bindings[3]
        .list_context
        .as_ref()
        .expect("unit 4 must carry nested child RichListContext");
    assert_eq!(u4_ctx.depth, 1);
    assert!(u4_ctx.ordered);
    assert_eq!(u4_ctx.item_number, 1);
    assert!(!u4_ctx.is_continuation);
    assert_eq!(u3_ctx.list_group_id, u4_ctx.list_group_id);
    assert!(
        docx_report.bindings[4].list_context.is_none(),
        "unit 5 quote must not carry list context"
    );
    assert_eq!(
        docx_report.anydoc_calls, 13,
        "word_rich.docx must invoke anydoc once per non-PageBreak unit (13 of 14)"
    );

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

/// Verifies `AOE-03` & `AOE-03R`: DOCX preserves exact 1:1 paragraph/table/page-break
/// source identity matching `main` (`word_rich.docx` has 14 units; `--pages 4-4` selects
/// `"Nested ordered child item"`) while carrying authoritative `RichListContext` across
/// normal adjacent items, subset selections, 3-level hierarchies, and explicit
/// `<w:br w:type="page"/>` breaks inside a list item (where continuation segments strip
/// `<w:numPr>` and parse as `Block::Paragraph`, never a fabricated bullet).
#[test]
fn docx_nested_list_hierarchy_preserved_across_whole_subset_and_explicit_breaks() {
    let dir = ensure_synthetic_corpus_dir();
    let word_rich = std::fs::read(dir.join("word_rich.docx")).expect("read word_rich.docx");

    // 1. Whole-document extraction on word_rich.docx preserves exact 14-unit 1:1 identity
    //    AND independent table (1, 2) and explicit page-break (1) markers.
    let full = correspond_docx(&word_rich, &NativeSelection::All).expect("full word_rich");
    assert_eq!(full.strategy, CorrespondenceStrategy::BoundedPartIsolation);
    assert_eq!(full.plan.total_source_units, 14);
    assert_eq!(full.plan.table_count(), 2);
    assert_eq!(full.plan.explicit_page_break_count(), 1);

    let tables: Vec<_> = full
        .bindings
        .iter()
        .filter(|b| b.unit_kind == NativeUnit::Table)
        .collect();
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0].unit_index, 8);
    assert_eq!(tables[0].marker_index, Some(1));
    assert_eq!(tables[1].unit_index, 13);
    assert_eq!(tables[1].marker_index, Some(2));
    let breaks: Vec<_> = full
        .bindings
        .iter()
        .filter(|b| b.unit_kind == NativeUnit::PageBreak)
        .collect();
    assert_eq!(breaks.len(), 1);
    assert_eq!(breaks[0].unit_index, 10);
    assert_eq!(breaks[0].marker_index, Some(1));

    // Unit 3 = "Checked top-level item" (depth=0, bullet),
    // Unit 4 = "Nested ordered child item" (depth=1, ordered, item_number=1),
    // Unit 5 = "Quoted compliance statement." (no list context).
    assert_eq!(full.bindings[2].unit_index, 3);
    assert_eq!(full.bindings[3].unit_index, 4);
    assert_eq!(full.bindings[4].unit_index, 5);
    let u3_ctx = full.bindings[2].list_context.as_ref().expect("unit 3 ctx");
    assert_eq!(u3_ctx.depth, 0);
    assert!(!u3_ctx.ordered);
    assert!(!u3_ctx.is_continuation);
    let u4_ctx = full.bindings[3].list_context.as_ref().expect("unit 4 ctx");
    assert_eq!(u4_ctx.depth, 1);
    assert!(u4_ctx.ordered);
    assert_eq!(u4_ctx.item_number, 1);
    assert!(!u4_ctx.is_continuation);
    assert_eq!(u3_ctx.list_group_id, u4_ctx.list_group_id);
    assert!(full.bindings[4].list_context.is_none());

    if let CorrespondenceOutcome::Bound { blocks, .. } = &full.bindings[2].outcome {
        assert!(flatten_blocks(blocks).contains("Checked top-level item"));
    } else {
        panic!("expected unit 3 Bound");
    }
    if let CorrespondenceOutcome::Bound { blocks, .. } = &full.bindings[3].outcome {
        assert!(flatten_blocks(blocks).contains("Nested ordered child item"));
    } else {
        panic!("expected unit 4 Bound");
    }
    if let CorrespondenceOutcome::Bound { blocks, .. } = &full.bindings[4].outcome {
        assert!(flatten_blocks(blocks).contains("Quoted compliance statement."));
    } else {
        panic!("expected unit 5 Bound");
    }

    // 2. `--pages 4-4` selects unit 4 ("Nested ordered child item", available == 14) in 1 call,
    //    and `--pages 3-4` renders `- [x] Checked top-level item\n  1. Nested ordered child item`!
    let subset_4 = correspond_docx(&word_rich, &parse_pages("4-4").unwrap()).expect("subset 4-4");
    assert_eq!(subset_4.plan.total_source_units, 14);
    assert_eq!(subset_4.anydoc_calls, 1);
    assert_eq!(subset_4.bindings.len(), 1);
    assert_eq!(subset_4.bindings[0].unit_index, 4);
    if let CorrespondenceOutcome::Bound { blocks, .. } = &subset_4.bindings[0].outcome {
        assert!(flatten_blocks(blocks).contains("Nested ordered child item"));
    } else {
        panic!("expected subset unit 4 Bound");
    }

    let pinned_word_rich =
        glassbox_inspect::office_admission::PinnedSource::open(&dir.join("word_rich.docx"))
            .expect("pin word_rich.docx");
    let render_rich = |outcome: &glassbox_inspect::anydoc_bridge::AnydocExtractOutcome| {
        let rep = glassbox_inspect::reports::ExtractReport {
            content: glassbox_inspect::reports::ExtractedContent {
                headers: Vec::new(),
                units: outcome.units.clone(),
            },
            ..glassbox_inspect::reports::ExtractReport::default()
        };
        glassbox_inspect::selection::render_markdown_with_companion(
            &rep,
            Some(&outcome.companion),
            true,
            false,
        )
    };
    let word_rich_4 = glassbox_inspect::anydoc_bridge::extract_anydoc(
        &glassbox_inspect::anydoc_bridge::AnydocExtractRequest {
            source: &pinned_word_rich,
            format: glassbox_inspect::anydoc_bridge::AssignedAnydocFormat::Docx,
            selection: parse_pages("4-4").unwrap(),
            max_chars: 64 << 20,
            max_tokens: None,
            encryption_status: glassbox_inspect::reports::EncryptionStatus::NotEncrypted,
        },
    );
    assert_eq!(word_rich_4.available.value, Some(14));
    assert_eq!(word_rich_4.units.len(), 1);
    assert_eq!(word_rich_4.units[0].unit_index, 4);
    assert_eq!(
        word_rich_4.units[0].text.as_deref(),
        Some("Nested ordered child item")
    );
    assert_eq!(render_rich(&word_rich_4), "1. Nested ordered child item\n");

    let word_rich_3_4 = glassbox_inspect::anydoc_bridge::extract_anydoc(
        &glassbox_inspect::anydoc_bridge::AnydocExtractRequest {
            source: &pinned_word_rich,
            format: glassbox_inspect::anydoc_bridge::AssignedAnydocFormat::Docx,
            selection: parse_pages("3-4").unwrap(),
            max_chars: 64 << 20,
            max_tokens: None,
            encryption_status: glassbox_inspect::reports::EncryptionStatus::NotEncrypted,
        },
    );
    assert_eq!(word_rich_3_4.available.value, Some(14));
    assert_eq!(
        render_rich(&word_rich_3_4),
        "- [x] Checked top-level item\n  1. Nested ordered child item\n"
    );

    // 3. Explicit `<w:br w:type="page"/>` INSIDE the checked parent list item produces:
    //    Unit 3: "Checked top-level item" (depth=0, is_continuation=false)
    //    Unit 4: PageBreak (marker_index=1)
    //    Unit 5: "Continuation of checked item" (depth=0, is_continuation=true, Block::Paragraph!)
    //    Unit 6: "Nested ordered child item" (depth=1, ordered=true, is_continuation=false)
    let numbering = format!(
        r#"<w:numbering xmlns:w="{NS_W}"><w:abstractNum w:abstractNumId="1">
            <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>
            <w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl>
            <w:lvl w:ilvl="2"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl>
        </w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>"#
    );
    let doc_rels = format!(
        r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rIdNum" Type="{NS_R}/numbering" Target="numbering.xml"/></Relationships>"#
    );
    let in_list_break_body = r#"
        <w:p><w:r><w:t>Title paragraph</w:t></w:r></w:p>
        <w:p><w:r><w:t>Intro paragraph</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t><w:br w:type="page"/><w:t>Continuation of checked item</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p>
    "#;
    let in_list_break_docx = make_docx(
        in_list_break_body,
        &[
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &numbering),
        ],
    );
    let split_list_rep = correspond_docx(&in_list_break_docx, &NativeSelection::All)
        .expect("in-list break correspondence");
    assert_eq!(split_list_rep.plan.total_source_units, 6);
    assert_eq!(split_list_rep.bindings[2].unit_index, 3);
    assert_eq!(
        split_list_rep.bindings[2].list_context.as_ref().map(|c| (
            c.depth,
            c.ordered,
            c.is_continuation
        )),
        Some((0, false, false))
    );
    assert_eq!(split_list_rep.bindings[3].unit_index, 4);
    assert_eq!(split_list_rep.bindings[3].unit_kind, NativeUnit::PageBreak);
    assert_eq!(split_list_rep.bindings[3].marker_index, Some(1));
    assert!(split_list_rep.bindings[3].list_context.is_none());

    assert_eq!(split_list_rep.bindings[4].unit_index, 5);
    assert_eq!(
        split_list_rep.bindings[4].list_context.as_ref().map(|c| (
            c.depth,
            c.ordered,
            c.is_continuation
        )),
        Some((0, false, true))
    );
    if let CorrespondenceOutcome::Bound { blocks, .. } = &split_list_rep.bindings[4].outcome {
        assert!(
            matches!(blocks.as_slice(), [Block::Paragraph(_)]),
            "continuation segment must strip <w:numPr> and parse as Block::Paragraph, got {blocks:?}"
        );
        assert!(flatten_blocks(blocks).contains("Continuation of checked item"));
    } else {
        panic!("expected continuation unit 5 Bound");
    }

    assert_eq!(split_list_rep.bindings[5].unit_index, 6);
    assert_eq!(
        split_list_rep.bindings[5].list_context.as_ref().map(|c| (
            c.depth,
            c.ordered,
            c.item_number,
            c.is_continuation
        )),
        Some((1, true, 1, false))
    );
    assert_eq!(
        split_list_rep.bindings[2]
            .list_context
            .as_ref()
            .and_then(|c| c.list_group_id.as_deref()),
        split_list_rep.bindings[5]
            .list_context
            .as_ref()
            .and_then(|c| c.list_group_id.as_deref())
    );

    // 4. Synthetic DOCX WITHOUT explicit page breaks containing a 3-level nested list + table
    //    preserves 4 exact 1:1 source units (depths 0, 1, 2 + Table 1).
    let body = r#"
        <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Level zero root</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Level one child</w:t></w:r></w:p>
        <w:p><w:pPr><w:numPr><w:ilvl w:val="2"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Level two grandchild</w:t></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>AfterListCell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
    "#;
    let no_break_docx = make_docx(
        body,
        &[
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &numbering),
        ],
    );
    let no_break_rep =
        correspond_docx(&no_break_docx, &NativeSelection::All).expect("no-break nested DOCX");
    assert_eq!(
        no_break_rep.strategy,
        CorrespondenceStrategy::BoundedPartIsolation
    );
    assert_eq!(no_break_rep.plan.total_source_units, 4);
    assert_eq!(
        no_break_rep.bindings[0]
            .list_context
            .as_ref()
            .map(|c| (c.depth, c.ordered)),
        Some((0, false))
    );
    assert_eq!(
        no_break_rep.bindings[1]
            .list_context
            .as_ref()
            .map(|c| (c.depth, c.ordered)),
        Some((1, true))
    );
    assert_eq!(
        no_break_rep.bindings[2]
            .list_context
            .as_ref()
            .map(|c| (c.depth, c.ordered)),
        Some((2, false))
    );
    assert_eq!(no_break_rep.bindings[3].unit_kind, NativeUnit::Table);
    assert_eq!(no_break_rep.bindings[3].marker_index, Some(1));
}

/// Verifies `AOE-13`: `CorrespondenceReport.anydoc_calls` reflects the exact measured
/// `anydoc::to_document` invocation count across omitted, pre-rejected, whole-model,
/// and isolated multi-unit sequences.
#[test]
fn observed_anydoc_calls_reports_exact_runtime_invocations() {
    // 1. PPTX selecting ONLY a missing (omitted) slide makes ZERO anydoc calls.
    let pptx = make_pptx(&[
        (1, "Slide 1", "Body 1", None, true),
        (2, "Missing 2", "Missing", None, false),
        (3, "Slide 3", "Body 3", None, true),
    ]);
    let omitted_only = correspond_pptx(&pptx, &parse_pages("2-2").unwrap()).unwrap();
    assert_eq!(
        omitted_only.anydoc_calls, 0,
        "omitted-only PPTX selection must record 0 anydoc calls"
    );
    assert!(matches!(
        omitted_only.bindings[0].outcome,
        CorrespondenceOutcome::Omitted { .. }
    ));

    // Selecting all 3 slides parses only the 2 ready slides -> exactly 2 calls.
    let all_slides = correspond_pptx(&pptx, &NativeSelection::All).unwrap();
    assert_eq!(all_slides.anydoc_calls, 2);

    // 2. EPUB selecting ONLY omitted empty/missing spine items makes ZERO anydoc calls.
    let container = format!(
        r#"<container version="1.0" xmlns="{NS_CONTAINER}"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#
    );
    let opf = format!(
        r#"<package xmlns="{NS_OPF}" version="3.0"><metadata/>
        <manifest>
          <item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/>
          <item id="c2" href="c2.xhtml" media-type="application/xhtml+xml"/>
          <item id="c3" href="c3.xhtml" media-type="application/xhtml+xml"/>
        </manifest>
        <spine><itemref idref="c1"/><itemref idref="c2"/><itemref idref="c3"/></spine></package>"#
    );
    let c1 =
        r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Ready chapter</p></body></html>"#;
    let c2 = r#"<html xmlns="http://www.w3.org/1999/xhtml"><body>  </body></html>"#;
    let epub = build_zip(&[
        ("mimetype", b"application/epub+zip", true),
        ("META-INF/container.xml", container.as_bytes(), false),
        ("OEBPS/content.opf", opf.as_bytes(), false),
        ("OEBPS/c1.xhtml", c1.as_bytes(), false),
        ("OEBPS/c2.xhtml", c2.as_bytes(), false),
    ]);
    let epub_omitted = correspond_epub(&epub, &parse_pages("2-3").unwrap()).unwrap();
    assert_eq!(
        epub_omitted.anydoc_calls, 0,
        "omitted-only EPUB selection must record 0 anydoc calls"
    );
    let epub_all = correspond_epub(&epub, &NativeSelection::All).unwrap();
    assert_eq!(epub_all.anydoc_calls, 1);

    // 3. DOCX selecting ONLY an explicit PageBreak unit makes ZERO anydoc calls;
    //    whole-model pre-rejection on explicit page breaks also makes ZERO calls.
    let break_docx = make_docx(
        r#"<w:p><w:r><w:t>Before</w:t><w:br w:type="page"/><w:t>After</w:t></w:r></w:p>"#,
        &[],
    );
    let break_only = correspond_docx(&break_docx, &parse_pages("2-2").unwrap()).unwrap();
    assert_eq!(break_only.bindings[0].unit_kind, NativeUnit::PageBreak);
    assert_eq!(
        break_only.anydoc_calls, 0,
        "PageBreak-only selection must record 0 anydoc calls"
    );
    let whole_rejected = correspond_docx_whole_model(&break_docx, &NativeSelection::All).unwrap();
    assert_eq!(
        whole_rejected.anydoc_calls, 0,
        "pre-rejected whole-model DOCX with explicit breaks must record 0 anydoc calls"
    );

    // 4. Simple 1:1 DOCX via WholeModel makes exactly 1 call.
    let simple_docx = make_docx(
        r#"<w:p><w:r><w:t>One</w:t></w:r></w:p><w:p><w:r><w:t>Two</w:t></w:r></w:p>"#,
        &[],
    );
    let simple_rep = correspond_docx(&simple_docx, &NativeSelection::All).unwrap();
    assert_eq!(simple_rep.strategy, CorrespondenceStrategy::WholeModel);
    assert_eq!(simple_rep.anydoc_calls, 1);
}

/// Verifies Audit Follow-up #1: ODP and ODT documents using non-default XML namespace
/// prefix aliases (`o:`, `t:`, `d:`, `p:`, `tbl:`, `st:`, `f:`) isolate cleanly via
/// `NsReader` URI resolution with ZERO native fallback and preserved speaker-note blocks.
#[test]
fn odp_and_odt_xml_namespace_aliases_isolate_without_fallback() {
    // 1. ODP using non-default `o:`, `t:`, `d:`, `p:` namespace prefixes.
    let odp_content = format!(
        r#"<o:document-content xmlns:o="{NS_ODF_OFFICE}" xmlns:t="{NS_ODF_TEXT}" xmlns:d="{NS_ODF_DRAW}" xmlns:p="{NS_ODF_PRES}">
        <o:body><o:presentation>
          <d:page d:name="aliasSlide1">
            <d:frame><d:text-box><t:p>Alias Slide One Body</t:p></d:text-box></d:frame>
            <p:notes><d:frame><d:text-box><t:p>Alias note one</t:p></d:text-box></d:frame></p:notes>
          </d:page>
          <d:page d:name="aliasSlide2">
            <d:frame><d:text-box><t:p>Alias Slide Two Body</t:p></d:text-box></d:frame>
            <p:notes><d:frame><d:text-box><t:p>Alias note two preserved as blockquote</t:p></d:text-box></d:frame></p:notes>
          </d:page>
        </o:presentation></o:body></o:document-content>"#
    );
    let odp_bytes = build_zip(&[
        (
            "mimetype",
            b"application/vnd.oasis.opendocument.presentation",
            true,
        ),
        ("content.xml", odp_content.as_bytes(), false),
    ]);

    let odp_plan = plan_odp(&odp_bytes).expect("plan aliased ODP");
    assert_eq!(odp_plan.total_source_units, 2);
    assert_eq!(
        odp_plan.unit(2).unwrap().notes_part.as_deref(),
        Some("content.xml#slide/2/notes")
    );

    let odp_rep = correspond_odp(&odp_bytes, &parse_pages("2-2").unwrap()).expect("correspond ODP");
    assert_eq!(
        odp_rep.strategy,
        CorrespondenceStrategy::BoundedPartIsolation,
        "aliased ODP must isolate without native fallback"
    );
    assert_eq!(odp_rep.anydoc_calls, 1);
    assert_eq!(odp_rep.bindings.len(), 1);
    assert_eq!(odp_rep.bindings[0].unit_index, 2);
    if let CorrespondenceOutcome::Bound { blocks, .. } = &odp_rep.bindings[0].outcome {
        assert_no_synthetic_anchors(blocks);
        let text = flatten_blocks(blocks);
        assert!(text.contains("Alias Slide Two Body"), "text={text}");
        assert!(
            text.contains("Alias note two preserved as blockquote"),
            "text={text}"
        );
        assert!(!text.contains("Alias Slide One Body"));
        assert!(!text.contains("Alias note one"));
        assert!(
            blocks.iter().any(|b| matches!(b, Block::BlockQuote(_))),
            "ODP speaker notes must retain BlockQuote formatting: {blocks:?}"
        );
    } else {
        panic!("expected aliased ODP slide 2 Bound");
    }

    // 2. ODT using non-default `o:`, `t:`, `tbl:`, `st:`, `f:` namespace prefixes with an
    //    explicit `f:break-before="page"` forcing BoundedPartIsolation.
    let odt_content = format!(
        r#"<o:document-content xmlns:o="{NS_ODF_OFFICE}" xmlns:t="{NS_ODF_TEXT}" xmlns:tbl="{NS_ODF_TABLE}" xmlns:st="{NS_ODF_STYLE}" xmlns:f="{NS_ODF_FO}">
        <o:automatic-styles>
          <st:style st:name="BreakStyle" st:family="paragraph">
            <st:paragraph-properties f:break-before="page"/>
          </st:style>
        </o:automatic-styles>
        <o:body><o:text>
          <t:p>Aliased intro paragraph</t:p>
          <t:p t:style-name="BreakStyle">Aliased paragraph after break</t:p>
          <t:section>
            <tbl:table tbl:name="AliasedTable">
              <tbl:table-row>
                <tbl:table-cell><t:p>ColA</t:p></tbl:table-cell>
                <tbl:table-cell><t:p>ColB</t:p></tbl:table-cell>
              </tbl:table-row>
            </tbl:table>
          </t:section>
        </o:text></o:body></o:document-content>"#
    );
    let odt_bytes = build_zip(&[
        ("mimetype", b"application/vnd.oasis.opendocument.text", true),
        ("content.xml", odt_content.as_bytes(), false),
    ]);

    let odt_plan = plan_odt(&odt_bytes).expect("plan aliased ODT");
    assert_eq!(odt_plan.total_source_units, 4);
    assert_eq!(odt_plan.explicit_page_break_count(), 1);
    assert_eq!(odt_plan.table_count(), 1);

    let odt_rep = correspond_odt(&odt_bytes, &NativeSelection::All).expect("correspond ODT");
    assert_eq!(
        odt_rep.strategy,
        CorrespondenceStrategy::BoundedPartIsolation,
        "aliased ODT with explicit break must isolate without native fallback"
    );
    assert_eq!(
        odt_rep.anydoc_calls, 3,
        "3 non-break blocks parsed; 1 PageBreak skipped"
    );
    assert_eq!(odt_rep.bindings[1].unit_kind, NativeUnit::PageBreak);
    assert_eq!(odt_rep.bindings[1].marker_index, Some(1));
    assert_eq!(odt_rep.bindings[3].unit_kind, NativeUnit::Table);
    assert_eq!(odt_rep.bindings[3].marker_index, Some(1));
    if let CorrespondenceOutcome::Bound { blocks, .. } = &odt_rep.bindings[3].outcome {
        assert!(matches!(blocks.as_slice(), [Block::Table(_)]));
        let text = flatten_blocks(blocks);
        assert!(text.contains("ColA") && text.contains("ColB"));
    } else {
        panic!("expected aliased ODT table Bound");
    }
}

/// Verifies Audit Follow-up #3: isolating a multi-slide PPTX sharing a large reused asset
/// enforces `MAX_CUMULATIVE_ISOLATION_BYTES` (256 MiB) before copying/allocating beyond the cap
/// and stops invoking `anydoc` on capped slides.
#[test]
fn cumulative_isolation_byte_cap_stops_shared_asset_amplification() {
    assert_eq!(MAX_CUMULATIVE_ISOLATION_BYTES, 256 << 20);

    // 15 MiB shared media asset (under 16 MiB per-entry cap and 32 MiB per-isolate cap).
    // 20 slides referencing the same asset -> 17 * 15 MiB = 255 MiB <= 256 MiB,
    // slide 18 would reach 270 MiB > 256 MiB and MUST stop cleanly before copying/parsing!
    let shared_asset = vec![0u8; 15 << 20];
    let mut sld_ids = String::new();
    let mut pres_rels = String::new();
    let mut overrides = String::new();
    let mut owned_parts: Vec<(String, Vec<u8>)> = Vec::new();

    for ordinal in 1..=20usize {
        let rid = format!("rIdSlide{ordinal}");
        let target = format!("slides/slide{ordinal}.xml");
        sld_ids.push_str(&format!(
            r#"<p:sldId id="{}" r:id="{rid}"/>"#,
            255 + ordinal
        ));
        pres_rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/slide" Target="{target}"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/ppt/{target}" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>"#
        ));
        let slide_xml = format!(
            r#"<p:sld xmlns:p="{NS_P}" xmlns:a="{NS_A}"><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id="2" name="Body"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:txBody><a:bodyPr/><a:p><a:r><a:t>Shared asset slide {ordinal}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#
        );
        let slide_rels = format!(
            r#"<Relationships xmlns="{NS_PKG_REL}"><Relationship Id="rIdAsset" Type="{NS_R}/image" Target="../media/shared.bin"/></Relationships>"#
        );
        owned_parts.push((format!("ppt/{target}"), slide_xml.into_bytes()));
        owned_parts.push((
            format!("ppt/slides/_rels/slide{ordinal}.xml.rels"),
            slide_rels.into_bytes(),
        ));
    }

    let ct = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>{overrides}</Types>"#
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
        ("ppt/media/shared.bin", shared_asset.as_slice(), false),
    ];
    for (name, data) in &owned_parts {
        entries.push((name.as_str(), data.as_slice(), false));
    }
    let pptx_bytes = build_zip(&entries);

    let report = correspond_pptx(&pptx_bytes, &NativeSelection::All).expect("correspond capped");
    assert_eq!(report.plan.total_source_units, 20);
    assert_eq!(
        report.anydoc_calls, 17,
        "17 slides fit in 256 MiB (255 MiB); slides 18..20 must stop before anydoc"
    );
    assert_eq!(report.bindings.len(), 20);
    for (idx, binding) in report.bindings.iter().enumerate().take(17) {
        assert!(
            matches!(binding.outcome, CorrespondenceOutcome::Bound { .. }),
            "slide {} should bind before cumulative cap",
            idx + 1
        );
    }
    for (idx, binding) in report.bindings.iter().enumerate().take(20).skip(17) {
        match &binding.outcome {
            CorrespondenceOutcome::Ambiguous { reason } => {
                assert!(
                    reason.contains("cumulative isolation byte cap exceeded"),
                    "slide {} expected cumulative cap error, got {reason}",
                    idx + 1
                );
            }
            other => panic!("slide {} expected Ambiguous cap, got {other:?}", idx + 1),
        }
    }
    assert!(matches!(
        report.strategy,
        CorrespondenceStrategy::NativeFallbackRequired { ref reason }
            if reason.contains("cumulative isolation byte cap exceeded")
    ));
}
