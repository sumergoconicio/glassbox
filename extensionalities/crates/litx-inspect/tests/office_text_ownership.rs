// Module: glassbox-inspect OOXML text-ownership integration tests.
// File: office_text_ownership.rs.
// Responsibility: Prove nested OOXML constructs emit each owned fragment
// exactly once through the public extraction APIs, with bounded accumulation
// and explicit partials on clipping.
use glassbox_inspect::reports::{
    Completeness, ExtractOptions, NativeSelection, NativeUnit, OcrOptions,
};
use glassbox_inspect::{InspectOptions, extract, extract_transitional};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The payload size of the nesting probes, matching the audited 30x
/// multiplication shapes at a compact scale.
const PAYLOAD_CHARS: usize = 2_000;
/// How many nested wrappers each probe stacks around the payload.
const NESTING_DEPTH: usize = 30;

/// Creates one unique test-owned directory under the ignored target tree.
///
/// Accepts a test label. Returns the created directory path. Filesystem
/// failures panic; checked-in fixtures and production data are untouched.
fn directory(label: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/office-text-ownership")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// Writes string entries into a stored ZIP fixture.
///
/// Accepts a directory, file name, and entry name/body pairs. Returns the
/// fixture path; filesystem or ZIP encoding failures panic.
fn zip_fixture(directory: &Path, name: &str, entries: &[(&str, &str)]) -> PathBuf {
    let path = directory.join(name);
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for (name, body) in entries {
        zip.start_file(
            name,
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        zip.write_all(body.as_bytes()).unwrap();
    }
    zip.finish().unwrap();
    path
}

/// Wraps `inner` in `depth` layers of the given element.
///
/// Accepts the element name and the innermost markup. Returns the nested
/// markup string; never fails.
fn nested(element: &str, depth: usize, inner: String) -> String {
    let mut value = inner;
    for _ in 0..depth {
        value = format!("<{element}>{value}</{element}>");
    }
    value
}

/// Builds a minimal single-slide PPTX whose slide nests `depth` `a:p`
/// paragraphs around one `a:t` payload.
///
/// Accepts a directory and nesting depth. Returns the fixture path.
fn nested_ap_pptx(directory: &Path, depth: usize) -> PathBuf {
    let inner = nested("a:p", depth, format!("<a:r><a:t>{}</a:t></a:r>", payload()));
    slide_fixture(directory, "nested-ap.pptx", &inner)
}

/// Builds a minimal single-slide PPTX whose slide nests `depth` `a:t` text
/// elements around one payload.
///
/// Accepts a directory and nesting depth. Returns the fixture path.
fn nested_at_pptx(directory: &Path, depth: usize) -> PathBuf {
    let inner = nested("a:t", depth, payload());
    slide_fixture(
        directory,
        "nested-at.pptx",
        &format!("<a:p><a:r>{inner}</a:r></a:p>"),
    )
}

/// Assembles the shared PPTX package parts around slide body markup.
///
/// Accepts a directory, file name, and the slide's `spTree` markup. Returns
/// the written fixture path; ZIP failures panic.
fn slide_fixture(directory: &Path, name: &str, sp_tree: &str) -> PathBuf {
    const P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
    const A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    zip_fixture(
        directory,
        name,
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/\
                     vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "ppt/presentation.xml",
                &format!(
                    "<p:presentation xmlns:p=\"{P}\" xmlns:r=\"{R}\">\
                     <p:sldIdLst><p:sldId r:id=\"rId1\"/></p:sldIdLst></p:presentation>"
                ),
            ),
            (
                "ppt/_rels/presentation.xml.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/slide\" Target=\"slides/slide1.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "ppt/slides/slide1.xml",
                &format!(
                    "<p:sld xmlns:p=\"{P}\" xmlns:a=\"{A}\">\
                     <p:cSld><p:spTree>{sp_tree}</p:spTree></p:cSld></p:sld>"
                ),
            ),
        ],
    )
}

/// Builds a DOCX whose body nests `depth` `w:p` paragraphs and `depth` `w:t`
/// text elements around separate payloads.
///
/// Accepts a directory. Returns the fixture path with three body blocks:
/// a paragraph nesting `w:t` elements, a paragraph nesting `w:p` elements,
/// and a plain trailing paragraph.
fn nested_paragraphs_docx(directory: &Path) -> PathBuf {
    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    let nested_text = nested("w:t", NESTING_DEPTH, payload());
    let nested_p = nested(
        "w:p",
        NESTING_DEPTH,
        format!("<w:r><w:t>{}</w:t></w:r>", payload()),
    );
    zip_fixture(
        directory,
        "nested.docx",
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Override PartName=\"/word/document.xml\" ContentType=\"application/\
                     vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
                     </Types>"
                ),
            ),
            (
                "word/document.xml",
                &format!(
                    "<w:document xmlns:w=\"{W}\"><w:body>\
                     <w:p><w:r>{nested_text}</w:r></w:p>\
                     <w:p>{nested_p}</w:p>\
                     <w:p><w:r><w:t>tail</w:t></w:r></w:p>\
                     </w:body></w:document>"
                ),
            ),
        ],
    )
}

/// Returns the probe payload: `PAYLOAD_CHARS` ASCII `A` characters.
fn payload() -> String {
    "A".repeat(PAYLOAD_CHARS)
}

/// Creates extraction controls with OCR disabled for deterministic tests.
///
/// Accepts a native selection. Returns default character/token controls with
/// the requested selection. No file, model, or network access occurs.
fn options(selection: NativeSelection) -> ExtractOptions {
    ExtractOptions {
        selection,
        ocr: OcrOptions {
            enabled: false,
            ..OcrOptions::default()
        },
        ..ExtractOptions::default()
    }
}

/// Counts how many times `needle` occurs in `haystack`.
fn count(haystack: &str, needle: char) -> usize {
    haystack.matches(needle).count()
}

/// Nested `a:p` paragraphs each emit only their own fragments: the slide unit
/// holds exactly one payload, not one per nesting level.
#[test]
fn pptx_nested_paragraphs_extract_payload_once() {
    let path = nested_ap_pptx(&directory("nested-ap"), NESTING_DEPTH);
    let report = extract(&path, &options(NativeSelection::All));
    assert_eq!(report.selection.available.value, Some(1));
    assert_eq!(report.content.units.len(), 1);
    let unit = &report.content.units[0];
    assert_eq!(unit.unit, NativeUnit::Slide);
    let text = unit.text.as_deref().expect("slide keeps its text");
    assert_eq!(count(text, 'A'), PAYLOAD_CHARS);
    assert_eq!(unit.completeness, Completeness::Exact);
}

/// Nested `a:t` text elements each contribute only their direct character
/// data: the slide unit holds exactly one payload, not one per level.
#[test]
fn pptx_nested_text_elements_extract_payload_once() {
    let path = nested_at_pptx(&directory("nested-at"), NESTING_DEPTH);
    let report = extract(&path, &options(NativeSelection::All));
    assert_eq!(report.content.units.len(), 1);
    let unit = &report.content.units[0];
    let text = unit.text.as_deref().expect("slide keeps its text");
    assert_eq!(count(text, 'A'), PAYLOAD_CHARS);
    assert_eq!(unit.completeness, Completeness::Exact);
}

/// A paragraph block nesting `w:t` elements extracts its payload exactly
/// once; a paragraph block nesting malformed `w:p` blocks skips the nested
/// content cleanly without multiplying it or injecting legacy truncation
/// sentinel prose into body text.
#[test]
fn docx_nested_paragraph_units_own_their_fragments_once() {
    let path = nested_paragraphs_docx(&directory("nested-docx"));
    let report = extract(&path, &options(NativeSelection::All));
    assert_eq!(report.selection.available.value, Some(3));
    let units = &report.content.units;
    assert_eq!(units.len(), 3);

    let nested_text = units[0].text.as_deref().expect("block keeps text");
    assert_eq!(count(nested_text, 'A'), PAYLOAD_CHARS);
    assert_eq!(units[0].completeness, Completeness::Exact);

    let nested_block = units[1].text.as_deref().expect("block keeps text");
    assert_eq!(count(nested_block, 'A'), 0);
    assert!(
        nested_block.chars().count() <= 65_536,
        "skipped nested paragraph block must stay within the 65,536-char per-unit ceiling"
    );
    assert!(
        !nested_block.contains("[unit text truncated]"),
        "ADR-003 extraction must not inject legacy sentinel prose into body text"
    );
    assert_eq!(units[1].completeness, Completeness::Exact);

    assert_eq!(units[2].text.as_deref(), Some("tail"));
    assert_eq!(units[2].completeness, Completeness::Exact);
}

/// The legacy Word text body streams each nested fragment exactly once: both
/// payloads survive, counts stay linear, and no clip is reported.
#[test]
fn docx_legacy_text_emits_nested_fragments_once() {
    let path = nested_paragraphs_docx(&directory("nested-docx-legacy"));
    let report = extract_transitional(&path, &InspectOptions::default());
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let text = &report.text.content;
    assert_eq!(count(text, 'A'), 2 * PAYLOAD_CHARS);
    assert_eq!(report.counts.chars, text.chars().count());
    assert!(!report.text.truncated);
    assert_eq!(report.counts.paragraphs, Some(NESTING_DEPTH + 3));
}

/// Builds a WordprocessingML fixture (`.docx`, `.docm`, `.dotx`, `.dotm`) with
/// soft and explicit page breaks plus multiple tables to verify independent counters.
///
/// Accepts a directory, file name, OOXML main content type, and `<w:body>` inner XML.
/// Returns the written fixture path; ZIP failures panic.
fn word_variant_fixture(dir: &Path, name: &str, content_type: &str, body_inner: &str) -> PathBuf {
    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    zip_fixture(
        dir,
        name,
        &[
            (
                "[Content_Types].xml",
                &format!(
                    "<Types xmlns=\"{CT}\">\
                     <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
                     <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
                     <Override PartName=\"/word/document.xml\" ContentType=\"{content_type}\"/>\
                     </Types>"
                ),
            ),
            (
                "_rels/.rels",
                &format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rId1\" Type=\"{R}/officeDocument\" Target=\"word/document.xml\"/>\
                     </Relationships>"
                ),
            ),
            (
                "word/document.xml",
                &format!("<w:document xmlns:w=\"{W}\"><w:body>{body_inner}</w:body></w:document>"),
            ),
        ],
    )
}

/// Builds a PresentationML fixture (`.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`)
/// with optional missing earlier slides and per-slide speaker notes.
///
/// Accepts a directory, file name, main content type, and slice of slide specs
/// `(file_num, title, body, notes_opt, include_slide_xml)`. Returns fixture path.
fn presentation_variant_fixture(
    dir: &Path,
    name: &str,
    content_type: &str,
    slides: &[(usize, &str, &str, Option<&str>, bool)],
) -> PathBuf {
    const P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
    const A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";

    let mut sld_ids = String::new();
    let mut pres_rels = String::new();
    let mut overrides = String::new();
    let mut owned: Vec<(String, String)> = Vec::new();

    for (idx, &(file_num, title, body, notes, include_xml)) in slides.iter().enumerate() {
        let ordinal = idx + 1;
        let rid = format!("rIdSlide{ordinal}");
        let target = format!("slides/slide{file_num}.xml");
        sld_ids.push_str(&format!(
            "<p:sldId id=\"{}\" r:id=\"{rid}\"/>",
            255 + ordinal
        ));
        pres_rels.push_str(&format!(
            "<Relationship Id=\"{rid}\" Type=\"{R}/slide\" Target=\"{target}\"/>"
        ));
        if !include_xml {
            continue;
        }
        overrides.push_str(&format!(
            "<Override PartName=\"/ppt/{target}\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>"
        ));
        owned.push((
            format!("ppt/{target}"),
            format!(
                "<p:sld xmlns:p=\"{P}\" xmlns:a=\"{A}\"><p:cSld><p:spTree>\
                 <p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"Title\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr>\
                 <p:txBody><a:bodyPr/><a:p><a:r><a:t>{title}</a:t></a:r></a:p></p:txBody></p:sp>\
                 <p:sp><p:nvSpPr><p:cNvPr id=\"3\" name=\"Body\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>\
                 <p:txBody><a:bodyPr/><a:p><a:r><a:t>{body}</a:t></a:r></a:p></p:txBody></p:sp>\
                 </p:spTree></p:cSld></p:sld>"
            ),
        ));
        if let Some(note_text) = notes {
            let notes_target = format!("notesSlides/notesSlide{file_num}.xml");
            overrides.push_str(&format!(
                "<Override PartName=\"/ppt/{notes_target}\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml\"/>"
            ));
            owned.push((
                format!("ppt/slides/_rels/slide{file_num}.xml.rels"),
                format!(
                    "<Relationships xmlns=\"{PKG}\">\
                     <Relationship Id=\"rIdNotes\" Type=\"{R}/notesSlide\" Target=\"../{notes_target}\"/>\
                     </Relationships>"
                ),
            ));
            owned.push((
                format!("ppt/{notes_target}"),
                format!(
                    "<p:notes xmlns:p=\"{P}\" xmlns:a=\"{A}\"><p:cSld><p:spTree>\
                     <p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"Notes\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"body\"/></p:nvPr></p:nvSpPr>\
                     <p:txBody><a:bodyPr/><a:p><a:r><a:t>{note_text}</a:t></a:r></a:p></p:txBody></p:sp>\
                     <p:sp><p:nvSpPr><p:cNvPr id=\"3\" name=\"SlideNum\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"sldNum\"/></p:nvPr></p:nvSpPr>\
                     <p:txBody><a:bodyPr/><a:p><a:r><a:t>{ordinal}</a:t></a:r></a:p></p:txBody></p:sp>\
                     </p:spTree></p:cSld></p:notes>"
                ),
            ));
        }
    }

    let ct = format!(
        "<Types xmlns=\"{CT}\">\
         <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
         <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
         <Override PartName=\"/ppt/presentation.xml\" ContentType=\"{content_type}\"/>\
         {overrides}</Types>"
    );
    let root_rels = format!(
        "<Relationships xmlns=\"{PKG}\">\
         <Relationship Id=\"rId1\" Type=\"{R}/officeDocument\" Target=\"ppt/presentation.xml\"/>\
         </Relationships>"
    );
    let pres_xml = format!(
        "<p:presentation xmlns:p=\"{P}\" xmlns:r=\"{R}\"><p:sldIdLst>{sld_ids}</p:sldIdLst></p:presentation>"
    );
    let pres_rels_xml = format!("<Relationships xmlns=\"{PKG}\">{pres_rels}</Relationships>");

    let mut entries: Vec<(&str, &str)> = vec![
        ("[Content_Types].xml", &ct),
        ("_rels/.rels", &root_rels),
        ("ppt/presentation.xml", &pres_xml),
        ("ppt/_rels/presentation.xml.rels", &pres_rels_xml),
    ];
    for (k, v) in &owned {
        entries.push((k.as_str(), v.as_str()));
    }
    zip_fixture(dir, name, &entries)
}

/// Verifies DOCX/DOCM/DOTX/DOTM preserve independent 1-based table and explicit
/// page-break counters across mid-paragraph `<w:br w:type="page"/>` splits while
/// ignoring `<w:lastRenderedPageBreak/>`, across both `extract()` and pinned native recovery.
#[test]
fn word_variants_preserve_independent_table_and_explicit_break_counters() {
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::office_plan::{
        NativeRecoveryBudget, PlannedOfficeFormat, plan_modern_from_pinned, recover_modern_units,
    };
    use glassbox_inspect::selection::parse_pages;
    use std::collections::BTreeSet;

    let body = concat!(
        "<w:p><w:r><w:t>Intro with </w:t><w:lastRenderedPageBreak/><w:t>soft break</w:t></w:r></w:p>",
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>T1A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>T1B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
        "<w:p><w:r><w:t>Before explicit</w:t><w:br w:type=\"page\"/><w:t>After explicit</w:t></w:r></w:p>",
        "<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>",
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>T2A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>T2B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>",
    );

    let variants = [
        (
            "sample.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
        ),
        (
            "macro.docm",
            "application/vnd.ms-word.document.macroEnabled.main+xml",
        ),
        (
            "template.dotx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
        ),
        (
            "macro_template.dotm",
            "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
        ),
    ];

    let dir = directory("word-variants-counters");
    for (filename, ct) in variants {
        let path = word_variant_fixture(&dir, filename, ct, body);

        // Select later units 5-7:
        // 5: DocumentBlock ("After explicit")
        // 6: PageBreak (marker_index = 2)
        // 7: Table (marker_index = 2)
        let report = extract(&path, &options(parse_pages("5-7").unwrap()));
        assert_eq!(report.selection.available.value, Some(7), "{filename}");
        assert_eq!(report.content.units.len(), 3, "{filename}");

        assert_eq!(report.content.units[0].unit_index, 5, "{filename}");
        assert_eq!(
            report.content.units[0].unit,
            NativeUnit::DocumentBlock,
            "{filename}"
        );
        assert_eq!(
            report.content.units[0].text.as_deref(),
            Some("After explicit"),
            "{filename}"
        );
        assert_eq!(report.content.units[0].marker_index, None, "{filename}");

        assert_eq!(report.content.units[1].unit_index, 6, "{filename}");
        assert_eq!(
            report.content.units[1].unit,
            NativeUnit::PageBreak,
            "{filename}"
        );
        assert_eq!(report.content.units[1].marker_index, Some(2), "{filename}");

        assert_eq!(report.content.units[2].unit_index, 7, "{filename}");
        assert_eq!(
            report.content.units[2].unit,
            NativeUnit::Table,
            "{filename}"
        );
        assert_eq!(report.content.units[2].marker_index, Some(2), "{filename}");
        assert_eq!(
            report.content.units[2].text.as_deref(),
            Some("T2A\tT2B"),
            "{filename}"
        );

        // Same ordinals & structured table rows via pinned planning + single bounded recovery.
        let pinned = PinnedSource::open(&path).expect("pin word variant");
        let plan =
            plan_modern_from_pinned(PlannedOfficeFormat::Docx, &pinned).expect("plan word variant");
        assert_eq!(plan.total_source_units, 7, "{filename}");
        assert_eq!(plan.table_count(), 2, "{filename}");
        assert_eq!(plan.explicit_page_break_count(), 2, "{filename}");

        let rec = recover_modern_units(
            PlannedOfficeFormat::Docx,
            &pinned,
            &plan,
            &[5, 6, 7],
            &BTreeSet::new(),
            NativeRecoveryBudget::default(),
            "correspondence_ambiguous",
            "test trigger",
        )
        .expect("recover word variant");
        assert_eq!(rec.engine, "native-ooxml-word");
        assert!(rec.omissions.is_empty(), "{filename}: {:?}", rec.omissions);
        assert_eq!(rec.recovered_units.len(), 3, "{filename}");
        assert_eq!(rec.recovered_units[0].unit_index, 5);
        assert_eq!(rec.recovered_units[0].text, "After explicit");
        assert_eq!(rec.recovered_units[1].unit_index, 6);
        assert_eq!(rec.recovered_units[1].unit_kind, NativeUnit::PageBreak);
        assert_eq!(rec.recovered_units[1].marker_index, Some(2));
        assert_eq!(rec.recovered_units[2].unit_index, 7);
        assert_eq!(rec.recovered_units[2].unit_kind, NativeUnit::Table);
        assert_eq!(rec.recovered_units[2].marker_index, Some(2));
        assert_eq!(
            rec.recovered_units[2].rows,
            Some(vec![vec!["T2A".to_string(), "T2B".to_string()]])
        );
    }
}

/// Verifies ODT and OTT align native block enumeration with `plan_odt` (including
/// direct `<text:list>` children inside `<office:text>`, nested `<text:section>`,
/// explicit `fo:break-before="page"` page breaks, and ignored `<text:soft-page-break/>`)
/// while preserving independent 1-based table and explicit-break counters.
#[test]
fn odf_odt_and_ott_align_list_blocks_tables_and_explicit_breaks_1_to_1() {
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::office_plan::{
        NativeRecoveryBudget, PlannedOfficeFormat, plan_modern_from_pinned, recover_modern_units,
    };
    use glassbox_inspect::selection::parse_pages;
    use std::collections::BTreeSet;

    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";
    const STYLE: &str = "urn:oasis:names:tc:opendocument:xmlns:style:1.0";
    const FO: &str = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0";

    let content_xml = format!(
        "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:table=\"{TABLE}\" xmlns:style=\"{STYLE}\" xmlns:fo=\"{FO}\">\
         <office:automatic-styles>\
           <style:style style:name=\"BreakBefore\" style:family=\"paragraph\">\
             <style:paragraph-properties fo:break-before=\"page\"/>\
           </style:style>\
         </office:automatic-styles>\
         <office:body><office:text>\
           <text:p>Opening<text:soft-page-break/> sentence</text:p>\
           <text:list><text:list-item><text:p>Bullet one</text:p></text:list-item><text:list-item><text:p>Bullet two</text:p></text:list-item></text:list>\
           <table:table table:name=\"FirstTable\"><table:table-row><table:table-cell><text:p>C1</text:p></table:table-cell></table:table-row></table:table>\
           <text:p text:style-name=\"BreakBefore\">After explicit ODF break</text:p>\
           <text:section><table:table table:name=\"SecondTable\"><table:table-row><table:table-cell><text:p>D1</text:p></table:table-cell><table:table-cell><text:p>D2</text:p></table:table-cell></table:table-row></table:table></text:section>\
         </office:text></office:body></office:document-content>"
    );

    let dir = directory("odt-ott-parity");
    for (filename, mime) in [
        ("doc.odt", "application/vnd.oasis.opendocument.text"),
        (
            "template.ott",
            "application/vnd.oasis.opendocument.text-template",
        ),
    ] {
        let path = zip_fixture(
            &dir,
            filename,
            &[("mimetype", mime), ("content.xml", &content_xml)],
        );

        // Expected 6 planned units:
        // 1: DocumentBlock ("Opening sentence") — soft break ignored
        // 2: DocumentBlock (<text:list>: "Bullet one\nBullet two")
        // 3: Table ("C1", marker_index = 1, label = "FirstTable")
        // 4: PageBreak (marker_index = 1)
        // 5: DocumentBlock ("After explicit ODF break")
        // 6: Table ("D1\tD2", marker_index = 2, label = "SecondTable")
        let pinned = PinnedSource::open(&path).expect("pin odf");
        let plan = plan_modern_from_pinned(PlannedOfficeFormat::Odt, &pinned).expect("plan odt");
        assert_eq!(plan.total_source_units, 6, "{filename}");
        assert_eq!(plan.table_count(), 2, "{filename}");
        assert_eq!(plan.explicit_page_break_count(), 1, "{filename}");

        let extracted = extract(&path, &options(parse_pages("2,4-6").unwrap()));
        assert_eq!(extracted.selection.available.value, Some(6), "{filename}");
        assert_eq!(extracted.content.units.len(), 4, "{filename}");
        assert_eq!(extracted.content.units[0].unit_index, 2);
        assert_eq!(
            extracted.content.units[0].text.as_deref(),
            Some("Bullet one\nBullet two")
        );
        assert_eq!(extracted.content.units[1].unit_index, 4);
        assert_eq!(extracted.content.units[1].unit, NativeUnit::PageBreak);
        assert_eq!(extracted.content.units[1].marker_index, Some(1));
        assert_eq!(extracted.content.units[2].unit_index, 5);
        assert_eq!(
            extracted.content.units[2].text.as_deref(),
            Some("After explicit ODF break")
        );
        assert_eq!(extracted.content.units[3].unit_index, 6);
        assert_eq!(extracted.content.units[3].unit, NativeUnit::Table);
        assert_eq!(extracted.content.units[3].marker_index, Some(2));
        assert_eq!(
            extracted.content.units[3].label.as_deref(),
            Some("SecondTable")
        );

        let rec = recover_modern_units(
            PlannedOfficeFormat::Odt,
            &pinned,
            &plan,
            &[2, 4, 5, 6],
            &BTreeSet::new(),
            NativeRecoveryBudget::default(),
            "odt_fallback",
            "test parity",
        )
        .expect("recover odt");
        assert_eq!(rec.engine, "native-odf-text");
        assert!(rec.omissions.is_empty(), "{filename}: {:?}", rec.omissions);
        assert_eq!(rec.recovered_units.len(), 4);
        assert_eq!(rec.recovered_units[0].unit_index, 2);
        assert_eq!(rec.recovered_units[0].text, "Bullet one\nBullet two");
        assert_eq!(rec.recovered_units[1].unit_index, 4);
        assert_eq!(rec.recovered_units[1].unit_kind, NativeUnit::PageBreak);
        assert_eq!(rec.recovered_units[1].marker_index, Some(1));
        assert_eq!(rec.recovered_units[3].unit_index, 6);
        assert_eq!(rec.recovered_units[3].unit_kind, NativeUnit::Table);
        assert_eq!(rec.recovered_units[3].marker_index, Some(2));
        assert_eq!(
            rec.recovered_units[3].rows,
            Some(vec![vec!["D1".to_string(), "D2".to_string()]])
        );
    }
}

/// Verifies PPTX/PPTM/PPSX/POTX and ODP/OTP preserve original slide ordinals,
/// `source_part`, explicit omissions for missing earlier slides, and owning
/// speaker notes attached exclusively to their owning slide.
#[test]
fn presentations_preserve_later_slide_ordinals_and_owning_speaker_notes() {
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::office_plan::{
        NativeRecoveryBudget, PlannedOfficeFormat, plan_modern_from_pinned, recover_modern_units,
    };
    use glassbox_inspect::selection::parse_pages;
    use std::collections::BTreeSet;

    let dir = directory("presentation-notes-ownership");
    let slide_specs = [
        (1, "Opening", "Slide one body", Some("Slide one note"), true),
        (2, "Missing", "Never written", None, false),
        (
            3,
            "Closing",
            "Slide three body",
            Some("Slide three speaker note"),
            true,
        ),
    ];

    for (filename, ct) in [
        (
            "deck.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
        ),
        (
            "macro.pptm",
            "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml",
        ),
        (
            "show.ppsx",
            "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
        ),
        (
            "template.potx",
            "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
        ),
    ] {
        let path = presentation_variant_fixture(&dir, filename, ct, &slide_specs);

        let extracted = extract(&path, &options(parse_pages("2-3").unwrap()));
        assert_eq!(extracted.selection.available.value, Some(3), "{filename}");
        assert_eq!(extracted.content.units.len(), 1, "{filename}");
        let slide3 = &extracted.content.units[0];
        assert_eq!(slide3.unit_index, 3, "{filename}");
        assert_eq!(slide3.marker_index, Some(3), "{filename}");
        assert_eq!(
            slide3.source_part.as_deref(),
            Some("ppt/slides/slide3.xml"),
            "{filename}"
        );
        let text = slide3.text.as_deref().unwrap();
        assert!(text.contains("Slide three body"), "{filename}: {text}");
        assert!(
            text.contains("Slide three speaker note"),
            "{filename}: {text}"
        );
        assert!(!text.contains("Slide one note"), "{filename}: {text}");

        let pinned = PinnedSource::open(&path).expect("pin presentation");
        let plan = plan_modern_from_pinned(PlannedOfficeFormat::Pptx, &pinned).expect("plan pptx");
        assert_eq!(plan.total_source_units, 3);
        assert_eq!(plan.omissions.len(), 1);
        assert_eq!(plan.omissions[0].unit_index, 2);

        let rec = recover_modern_units(
            PlannedOfficeFormat::Pptx,
            &pinned,
            &plan,
            &[2, 3],
            &BTreeSet::new(),
            NativeRecoveryBudget::default(),
            "pptx_recovery",
            "missing slide test",
        )
        .expect("recover pptx");
        assert_eq!(rec.engine, "native-ooxml-presentation");
        assert_eq!(rec.omissions.len(), 1);
        assert_eq!(rec.omissions[0].unit_index, 2);
        assert_eq!(rec.omissions[0].code, "pptx_missing_slide_part");
        assert_eq!(rec.recovered_units.len(), 1);
        assert_eq!(rec.recovered_units[0].unit_index, 3);
        assert_eq!(rec.recovered_units[0].marker_index, Some(3));
        assert_eq!(
            rec.recovered_units[0].source_part.as_deref(),
            Some("ppt/slides/slide3.xml")
        );
        assert_eq!(rec.recovered_units[0].label.as_deref(), Some("Closing"));
        assert!(rec.recovered_units[0].text.contains("Slide three body"));
        assert_eq!(
            rec.recovered_units[0].notes_text.as_deref(),
            Some("Slide three speaker note")
        );
    }

    // ODP & OTP speaker-notes ownership on later slide selection.
    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const DRAW: &str = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0";
    const PRES: &str = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0";

    let odp_content = format!(
        "<office:document-content xmlns:office=\"{O}\" xmlns:text=\"{T}\" xmlns:draw=\"{DRAW}\" xmlns:presentation=\"{PRES}\">\
         <office:body><office:presentation>\
           <draw:page draw:name=\"slide1\"><draw:frame><draw:text-box><text:p>ODP First Body</text:p></draw:text-box></draw:frame>\
             <presentation:notes><draw:frame><draw:text-box><text:p>ODP note one</text:p></draw:text-box></draw:frame></presentation:notes>\
           </draw:page>\
           <draw:page draw:name=\"slide2\"><draw:frame><draw:text-box><text:p>ODP Second Body</text:p></draw:text-box></draw:frame></draw:page>\
           <draw:page draw:name=\"slide3\"><draw:frame><draw:text-box><text:p>ODP Third Body</text:p></draw:text-box></draw:frame>\
             <presentation:notes><draw:frame><draw:text-box><text:p>ODP note three</text:p></draw:text-box></draw:frame></presentation:notes>\
           </draw:page>\
         </office:presentation></office:body></office:document-content>"
    );

    for (filename, mime) in [
        (
            "deck.odp",
            "application/vnd.oasis.opendocument.presentation",
        ),
        (
            "template.otp",
            "application/vnd.oasis.opendocument.presentation-template",
        ),
    ] {
        let path = zip_fixture(
            &dir,
            filename,
            &[("mimetype", mime), ("content.xml", &odp_content)],
        );

        let extracted = extract(&path, &options(parse_pages("3-3").unwrap()));
        assert_eq!(extracted.content.units.len(), 1, "{filename}");
        assert_eq!(extracted.content.units[0].unit_index, 3, "{filename}");
        assert_eq!(
            extracted.content.units[0].marker_index,
            Some(3),
            "{filename}"
        );
        let text = extracted.content.units[0].text.as_deref().unwrap();
        assert!(text.contains("ODP Third Body"), "{filename}: {text}");
        assert!(text.contains("ODP note three"), "{filename}: {text}");
        assert!(!text.contains("ODP note one"), "{filename}: {text}");

        let pinned = PinnedSource::open(&path).expect("pin odp");
        let plan = plan_modern_from_pinned(PlannedOfficeFormat::Odp, &pinned).expect("plan odp");
        let rec = recover_modern_units(
            PlannedOfficeFormat::Odp,
            &pinned,
            &plan,
            &[3],
            &BTreeSet::new(),
            NativeRecoveryBudget::default(),
            "odp_recovery",
            "notes check",
        )
        .expect("recover odp");
        assert_eq!(rec.engine, "native-odf-presentation");
        assert_eq!(rec.recovered_units.len(), 1);
        assert_eq!(rec.recovered_units[0].unit_index, 3);
        assert_eq!(rec.recovered_units[0].marker_index, Some(3));
        assert_eq!(
            rec.recovered_units[0].source_part.as_deref(),
            Some("content.xml#slide/slide3")
        );
        assert_eq!(rec.recovered_units[0].text, "ODP Third Body");
        assert_eq!(
            rec.recovered_units[0].notes_text.as_deref(),
            Some("ODP note three")
        );
    }
}

/// Verifies EPUB later chapter selection after empty and missing earlier spine items
/// preserves original 1-based chapter ordinals, `source_part`, and `href`, while
/// recording explicit omissions for the skipped spine items.
#[test]
fn epub_later_chapter_preserves_ordinal_and_href_after_empty_and_missing_items() {
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::office_plan::{
        NativeRecoveryBudget, PlannedOfficeFormat, plan_modern_from_pinned, recover_modern_units,
    };
    use glassbox_inspect::selection::parse_pages;
    use std::collections::BTreeSet;

    let container = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
        <container version=\"1.0\" xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\">\
          <rootfiles><rootfile full-path=\"OEBPS/content.opf\" media-type=\"application/oebps-package+xml\"/></rootfiles>\
        </container>";
    let opf = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\
        <package xmlns=\"http://www.idpf.org/2007/opf\" version=\"3.0\">\
          <metadata/>\
          <manifest>\
            <item id=\"c1\" href=\"chapters/ch1.xhtml\" media-type=\"application/xhtml+xml\"/>\
            <item id=\"c2\" href=\"chapters/ch2_empty.xhtml\" media-type=\"application/xhtml+xml\"/>\
            <item id=\"c3\" href=\"chapters/ch3_missing.xhtml\" media-type=\"application/xhtml+xml\"/>\
            <item id=\"c4\" href=\"chapters/ch4.xhtml\" media-type=\"application/xhtml+xml\"/>\
          </manifest>\
          <spine>\
            <itemref idref=\"c1\"/>\
            <itemref idref=\"c2\"/>\
            <itemref idref=\"c3\"/>\
            <itemref idref=\"c4\"/>\
          </spine>\
        </package>";
    let ch1 =
        "<html xmlns=\"http://www.w3.org/1999/xhtml\"><body><p>First chapter.</p></body></html>";
    let ch2 = "<html xmlns=\"http://www.w3.org/1999/xhtml\"><body>   </body></html>";
    let ch4 = "<html xmlns=\"http://www.w3.org/1999/xhtml\"><body><h1>Four</h1><p>Chapter four retained prose.</p></body></html>";

    let dir = directory("epub-omissions");
    let path = zip_fixture(
        &dir,
        "book.epub",
        &[
            ("mimetype", "application/epub+zip"),
            ("META-INF/container.xml", container),
            ("OEBPS/content.opf", opf),
            ("OEBPS/chapters/ch1.xhtml", ch1),
            ("OEBPS/chapters/ch2_empty.xhtml", ch2),
            ("OEBPS/chapters/ch4.xhtml", ch4),
        ],
    );

    let extracted = extract(&path, &options(parse_pages("2-4").unwrap()));
    assert_eq!(extracted.selection.available.value, Some(4));
    assert_eq!(extracted.content.units.len(), 1);
    let ch = &extracted.content.units[0];
    assert_eq!(ch.unit_index, 4);
    assert_eq!(ch.marker_index, Some(4));
    assert_eq!(ch.source_part.as_deref(), Some("OEBPS/chapters/ch4.xhtml"));
    assert_eq!(ch.label.as_deref(), Some("chapters/ch4.xhtml"));
    assert!(
        ch.text
            .as_deref()
            .unwrap()
            .contains("Chapter four retained prose.")
    );
    assert!(
        extracted
            .diagnostics
            .iter()
            .any(|d| d.message.contains("ch2_empty.xhtml")),
        "expected omission diagnostic for empty spine item 2: {:?}",
        extracted.diagnostics
    );
    assert!(
        extracted
            .diagnostics
            .iter()
            .any(|d| d.message.contains("ch3_missing.xhtml")),
        "expected omission diagnostic for missing spine item 3: {:?}",
        extracted.diagnostics
    );

    let pinned = PinnedSource::open(&path).expect("pin epub");
    let plan = plan_modern_from_pinned(PlannedOfficeFormat::Epub, &pinned).expect("plan epub");
    let rec = recover_modern_units(
        PlannedOfficeFormat::Epub,
        &pinned,
        &plan,
        &[2, 3, 4],
        &BTreeSet::new(),
        NativeRecoveryBudget::default(),
        "epub_fallback",
        "spine omission check",
    )
    .expect("recover epub");
    assert_eq!(rec.engine, "native-epub");
    assert_eq!(rec.omissions.len(), 2);
    assert_eq!(rec.omissions[0].unit_index, 2);
    assert_eq!(rec.omissions[0].code, "epub_empty_spine_item");
    assert_eq!(rec.omissions[1].unit_index, 3);
    assert_eq!(rec.omissions[1].code, "epub_missing_spine_part");
    assert_eq!(rec.recovered_units.len(), 1);
    assert_eq!(rec.recovered_units[0].unit_index, 4);
    assert_eq!(rec.recovered_units[0].marker_index, Some(4));
    assert_eq!(
        rec.recovered_units[0].source_part.as_deref(),
        Some("OEBPS/chapters/ch4.xhtml")
    );
    assert_eq!(
        rec.recovered_units[0].label.as_deref(),
        Some("chapters/ch4.xhtml")
    );
    assert!(
        rec.recovered_units[0]
            .text
            .contains("Chapter four retained prose.")
    );
}

/// Verifies single bounded native recovery (`recover_modern_units`) operates strictly
/// on the pinned descriptor even after the pathname is replaced on disk, enforces
/// `already_committed` deduplication, enforces remaining char/token budgets, preserves
/// sanitized trigger diagnostics, and rejects legacy binary/RTF formats (ADR-004).
#[test]
fn single_bounded_native_recovery_honors_pinned_fd_dedup_and_budgets() {
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::office_plan::{
        NativeRecoveryBudget, PlannedOfficeFormat, inspect_modern_from_pinned, plan_binary_ppt,
        plan_modern_from_pinned, recover_modern_units,
    };
    use std::collections::BTreeSet;

    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let dir = directory("pinned-recovery-budget");
    let path = word_variant_fixture(
        &dir,
        "target.docx",
        DOCX_CT,
        concat!(
            "<w:p><w:r><w:t>Alpha one two</w:t></w:r></w:p>",
            "<w:p><w:r><w:t>Beta three four</w:t></w:r></w:p>",
            "<w:p><w:r><w:t>Gamma five six</w:t></w:r></w:p>",
            "<w:p><w:r><w:t>Delta seven eight</w:t></w:r></w:p>",
        ),
    );

    // Admit and pin original file A.
    let pinned = PinnedSource::open(&path).expect("pin original docx");
    let plan = plan_modern_from_pinned(PlannedOfficeFormat::Docx, &pinned).expect("plan original");
    assert_eq!(plan.total_source_units, 4);

    // Replace `path` on disk via atomic rename with completely different file B!
    let replacement = word_variant_fixture(
        &dir,
        "replacement.docx",
        DOCX_CT,
        "<w:p><w:r><w:t>REPLACED_EVIL_CONTENT</w:t></w:r></w:p>",
    );
    std::fs::rename(&replacement, &path).expect("replace path on disk");

    // 1. Verify `inspect_modern_from_pinned` reads original pinned FD, never the replaced path.
    let mut inspect_report = glassbox_inspect::InspectReport::default();
    let handled = inspect_modern_from_pinned(
        PlannedOfficeFormat::Docx,
        &pinned,
        &mut inspect_report,
        &InspectOptions::default(),
    )
    .expect("inspect pinned original");
    assert!(handled);
    assert!(inspect_report.text.content.contains("Alpha one two"));
    assert!(
        !inspect_report
            .text
            .content
            .contains("REPLACED_EVIL_CONTENT")
    );

    // 2. Verify `recover_modern_units`:
    //    - skips unit 1 (`already_committed`)
    //    - deduplicates requested `[2, 2]`
    //    - enforces remaining_chars = 18 and remaining_tokens = Some(4):
    //      * unit 2 ("Beta three four", 15 chars, 3 tokens) fits completely -> rem chars = 3, rem tokens = 1
    //      * unit 3 ("Gamma five six") clips to 3 chars ("Gam", 1 token) -> rem chars = 0, rem tokens = 0, truncated = true
    //      * unit 4 sees exhausted budget -> recorded as explicit `recovery_budget_exhausted` omission!
    let mut committed = BTreeSet::new();
    committed.insert(1);
    let rec = recover_modern_units(
        PlannedOfficeFormat::Docx,
        &pinned,
        &plan,
        &[1, 2, 2, 3, 4],
        &committed,
        NativeRecoveryBudget {
            remaining_chars: 18,
            remaining_tokens: Some(4),
            per_unit_char_cap: 65_536,
        },
        "anydoc_correspondence_ambiguous",
        "grouped list shifted count\n\tcontrol",
    )
    .expect("recover from pinned fd");

    assert_eq!(rec.engine, "native-ooxml-word");
    assert_eq!(rec.trigger_code, "anydoc_correspondence_ambiguous");
    assert_eq!(rec.trigger_reason, "grouped list shifted count control");
    assert!(rec.capped);
    assert_eq!(rec.remaining_chars, 0);
    assert_eq!(rec.remaining_tokens, Some(0));

    assert_eq!(rec.recovered_units.len(), 2);
    assert_eq!(rec.recovered_units[0].unit_index, 2);
    assert_eq!(rec.recovered_units[0].text, "Beta three four");
    assert!(!rec.recovered_units[0].truncated);

    assert_eq!(rec.recovered_units[1].unit_index, 3);
    assert_eq!(rec.recovered_units[1].text, "Gam");
    assert!(rec.recovered_units[1].truncated);

    // Ensure original FD content was used and zero replaced content leaked.
    for u in &rec.recovered_units {
        assert!(!u.text.contains("REPLACED_EVIL_CONTENT"));
    }

    assert_eq!(rec.omissions.len(), 1);
    assert_eq!(rec.omissions[0].unit_index, 4);
    assert_eq!(rec.omissions[0].code, "recovery_budget_exhausted");

    // 3. Verify legacy formats are rejected by ADR-004 modern recovery boundary.
    let legacy_err = recover_modern_units(
        PlannedOfficeFormat::Ppt,
        &pinned,
        &plan_binary_ppt(),
        &[1],
        &BTreeSet::new(),
        NativeRecoveryBudget::default(),
        "legacy_fail",
        "must reject legacy",
    )
    .unwrap_err();
    assert!(legacy_err.contains("prohibited"));
}

/// Verifies end-to-end `extract()` and rich `extract_anydoc()` + Markdown rendering preserve
/// nested DOCX list indentation alongside explicit `<w:br w:type="page"/>` breaks and
/// independent table counters (`AOE-03`), and preserve ODP speaker-note blockquote formatting
/// without native fallback when non-default XML namespace prefix aliases are used (Follow-up #1).
#[test]
fn docx_nested_list_and_odp_namespace_alias_render_rich_markdown_without_fallback() {
    use glassbox_inspect::anydoc_bridge::{
        AnydocExtractRequest, AssignedAnydocFormat, extract_anydoc,
    };
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::reports::{
        EncryptionStatus, ExtractReport, ExtractedContent, OperationStatus,
    };
    use glassbox_inspect::selection::{parse_pages, render_markdown_with_companion};

    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let dir = directory("nested-list-and-odf-alias");

    let numbering_xml = format!(
        "<w:numbering xmlns:w=\"{W}\">\
         <w:abstractNum w:abstractNumId=\"1\">\
           <w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/><w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"-\"/></w:lvl>\
           <w:lvl w:ilvl=\"1\"><w:start w:val=\"1\"/><w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%2.\"/></w:lvl>\
         </w:abstractNum>\
         <w:num w:numId=\"1\"><w:abstractNumId w:val=\"1\"/></w:num>\
         </w:numbering>"
    );
    let doc_rels = format!(
        "<Relationships xmlns=\"{PKG}\">\
         <Relationship Id=\"rIdNum\" Type=\"{R}/numbering\" Target=\"numbering.xml\"/>\
         </Relationships>"
    );
    let doc_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:r><w:t>Lead paragraph</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p>\
         <w:tbl><w:tr><w:tc><w:p><w:r><w:t>T1A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>T1B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
         <w:p><w:r><w:t>Before explicit break</w:t><w:br w:type=\"page\"/><w:t>After explicit break</w:t></w:r></w:p>\
         <w:tbl><w:tr><w:tc><w:p><w:r><w:t>T2A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>T2B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
         </w:body></w:document>"
    );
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

    let docx_path = zip_fixture(
        &dir,
        "nested_with_break.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/document.xml", &doc_xml),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &numbering_xml),
        ],
    );

    let full = extract(&docx_path, &options(NativeSelection::All));
    assert_eq!(full.status, OperationStatus::Complete);
    assert!(
        full.diagnostics.iter().all(|d| d.code != "native_fallback"),
        "nested list DOCX must not trigger native fallback: {:?}",
        full.diagnostics
    );

    let render_rich = |outcome: &glassbox_inspect::anydoc_bridge::AnydocExtractOutcome| {
        let rep = ExtractReport {
            content: ExtractedContent {
                headers: Vec::new(),
                units: outcome.units.clone(),
            },
            ..ExtractReport::default()
        };
        render_markdown_with_companion(&rep, Some(&outcome.companion), true, false)
    };

    let pinned_docx = PinnedSource::open(&docx_path).expect("pin nested docx");
    let rich_full = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_docx,
        AssignedAnydocFormat::Docx,
    ));
    assert!(!rich_full.recovery_used);
    assert_eq!(rich_full.completeness, Completeness::Exact);
    let full_md = render_rich(&rich_full);
    assert!(
        full_md.contains("- [x] Checked top-level item\n  1. Nested ordered child item"),
        "expected authentic indented nested Markdown list, got:\n{full_md}"
    );
    assert!(
        full_md.contains("<!-- bodymatter:v1 <table number=\"1\"/> -->"),
        "missing table 1 marker:\n{full_md}"
    );
    assert!(
        full_md.contains("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        "missing page-break 1 marker:\n{full_md}"
    );
    assert!(
        full_md.contains("<!-- bodymatter:v1 <table number=\"2\"/> -->"),
        "missing table 2 marker:\n{full_md}"
    );

    // Exact 1:1 DOCX paragraph/table/page-break source identity (8 units total):
    // 1: Lead paragraph, 2: Checked top-level item, 3: Nested ordered child item,
    // 4: Table 1, 5: Before explicit break, 6: PageBreak 1, 7: After explicit break, 8: Table 2.
    assert_eq!(rich_full.available.value, Some(8));
    assert_eq!(rich_full.units.len(), 8);
    assert_eq!(
        rich_full.units[2].text.as_deref(),
        Some("Nested ordered child item")
    );

    // Subset selection `--pages 3-3` selects ONLY unit 3 ("Nested ordered child item", available == 8)
    // and renders cleanly at column 0 without orphan leading indentation.
    let subset_child_extract = extract(&docx_path, &options(parse_pages("3-3").unwrap()));
    assert!(
        subset_child_extract
            .diagnostics
            .iter()
            .all(|d| d.code != "native_fallback"),
        "subset child list item must not trigger native fallback: {:?}",
        subset_child_extract.diagnostics
    );
    assert_eq!(subset_child_extract.selection.available.value, Some(8));
    assert_eq!(subset_child_extract.content.units.len(), 1);
    assert_eq!(subset_child_extract.content.units[0].unit_index, 3);
    assert_eq!(
        subset_child_extract.content.units[0].text.as_deref(),
        Some("Nested ordered child item")
    );
    let rich_child_only = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_docx,
        format: AssignedAnydocFormat::Docx,
        selection: parse_pages("3-3").unwrap(),
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert!(!rich_child_only.recovery_used);
    assert_eq!(
        render_rich(&rich_child_only),
        "1. Nested ordered child item\n",
        "single nested child range must normalize to column 0"
    );

    // Subset selection `--pages 2-3` covering parent + nested child preserves exact indentation.
    let rich_subset = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_docx,
        format: AssignedAnydocFormat::Docx,
        selection: parse_pages("2-3").unwrap(),
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert!(!rich_subset.recovery_used);
    let subset_md = render_rich(&rich_subset);
    assert_eq!(
        subset_md, "- [x] Checked top-level item\n  1. Nested ordered child item\n",
        "expected indented nested list on adjacent range 2-3, got:\n{subset_md}"
    );

    // Explicit `<w:br w:type="page"/>` INSIDE the checked parent list item (`AOE-03R`):
    // Unit 1: Title, Unit 2: Intro, Unit 3: Checked top-level item (depth=0, is_continuation=false),
    // Unit 4: PageBreak (marker_index=1), Unit 5: Continuation of checked item (depth=0, is_continuation=true),
    // Unit 6: Nested ordered child item (depth=1, ordered=true, item_number=1), Unit 7: Trailing quote.
    let in_list_break_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:r><w:t>Title paragraph</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Intro paragraph</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t><w:br w:type=\"page\"/><w:t>Continuation of checked item</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Trailing prose.</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let in_list_path = zip_fixture(
        &dir,
        "in_list_break.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/document.xml", &in_list_break_xml),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &numbering_xml),
        ],
    );
    let pinned_in_list = PinnedSource::open(&in_list_path).expect("pin in-list break docx");
    let rich_in_list = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_in_list,
        AssignedAnydocFormat::Docx,
    ));
    assert!(!rich_in_list.recovery_used);
    assert_eq!(rich_in_list.available.value, Some(7));
    assert_eq!(rich_in_list.units.len(), 7);
    assert_eq!(rich_in_list.units[3].unit, NativeUnit::PageBreak);
    assert_eq!(rich_in_list.units[3].marker_index, Some(1));
    let in_list_md = render_rich(&rich_in_list);
    let expected_list_block = concat!(
        "- [x] Checked top-level item\n\n",
        "  <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
        "  Continuation of checked item\n",
        "  1. Nested ordered child item",
    );
    assert!(
        in_list_md.contains(expected_list_block),
        "in-list explicit break must emit indented marker + indented continuation paragraph + indented ordered child:\n{in_list_md}"
    );
    assert!(
        !in_list_md.contains("- Continuation"),
        "continuation segment must never fabricate a second bullet:\n{in_list_md}"
    );
    assert!(
        !in_list_md.contains("\n1. Nested ordered child item"),
        "nested ordered child must remain indented under parent list:\n{in_list_md}"
    );

    // Ordered parent (`1. ` -> 3 cols) with in-list break + continuation + nested child,
    // plus double-digit ordered parent (`10. ` -> 4 cols) with nested child (`AOE-16`, `AOE-03R3`).
    let ordered_numbering_xml = format!(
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
    let ordered_break_xml = format!(
        "<w:document xmlns:w=\"{W}\"><w:body>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>[x] Checked ordered parent</w:t><w:br w:type=\"page\"/><w:t>Continuation under ordered parent</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"1\"/></w:numPr></w:pPr>\
           <w:r><w:t>Ordered child under ordered parent</w:t></w:r></w:p>\
         <w:p><w:r><w:t>Break between lists</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Tenth parent</w:t></w:r></w:p>\
         <w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/><w:numId w:val=\"2\"/></w:numPr></w:pPr>\
           <w:r><w:t>Child under tenth parent</w:t></w:r></w:p>\
         </w:body></w:document>"
    );
    let ordered_path = zip_fixture(
        &dir,
        "ordered_in_list_break.docx",
        &[
            ("[Content_Types].xml", &ct_xml),
            ("_rels/.rels", &root_rels),
            ("word/document.xml", &ordered_break_xml),
            ("word/_rels/document.xml.rels", &doc_rels),
            ("word/numbering.xml", &ordered_numbering_xml),
        ],
    );
    let pinned_ordered = PinnedSource::open(&ordered_path).expect("pin ordered in-list docx");
    let rich_ordered = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_ordered,
        AssignedAnydocFormat::Docx,
    ));
    assert!(!rich_ordered.recovery_used);
    assert_eq!(rich_ordered.available.value, Some(7));
    let ordered_md = render_rich(&rich_ordered);
    assert_eq!(
        ordered_md,
        concat!(
            "1. [x] Checked ordered parent\n\n",
            "   <!-- bodymatter:v1 <page-break number=\"1\"/> -->\n\n",
            "   Continuation under ordered parent\n",
            "   1. Ordered child under ordered parent\n\n",
            "Break between lists\n\n",
            "10. Tenth parent\n",
            "    - Child under tenth parent\n",
        ),
        "ordered parents must indent children, continuations, and in-list breaks by exact marker width"
    );

    // ODP using non-default namespace prefixes `o:`, `t:`, `d:`, `p:` must retain
    // speaker-note blockquote formatting with zero native fallback diagnostics.
    const O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
    const T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
    const DRAW: &str = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0";
    const PRES: &str = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0";
    let aliased_odp = format!(
        "<o:document-content xmlns:o=\"{O}\" xmlns:t=\"{T}\" xmlns:d=\"{DRAW}\" xmlns:p=\"{PRES}\">\
         <o:body><o:presentation>\
           <d:page d:name=\"s1\"><d:frame><d:text-box><t:p>Aliased Slide One</t:p></d:text-box></d:frame>\
             <p:notes><d:frame><d:text-box><t:p>Aliased speaker note blockquote</t:p></d:text-box></d:frame></p:notes>\
           </d:page>\
         </o:presentation></o:body></o:document-content>"
    );
    let odp_path = zip_fixture(
        &dir,
        "aliased.odp",
        &[
            (
                "mimetype",
                "application/vnd.oasis.opendocument.presentation",
            ),
            ("content.xml", &aliased_odp),
        ],
    );
    let odp_report = extract(&odp_path, &options(NativeSelection::All));
    assert_eq!(odp_report.status, OperationStatus::Complete);
    assert!(
        odp_report
            .diagnostics
            .iter()
            .all(|d| d.code != "native_fallback"),
        "aliased ODP must not trigger native fallback: {:?}",
        odp_report.diagnostics
    );
    let pinned_odp = PinnedSource::open(&odp_path).expect("pin aliased odp");
    let rich_odp = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_odp,
        AssignedAnydocFormat::Odp,
    ));
    assert!(!rich_odp.recovery_used);
    let odp_md = render_rich(&rich_odp);
    assert!(
        odp_md.contains("> Aliased speaker note blockquote"),
        "aliased ODP must preserve speaker-note blockquote formatting:\n{odp_md}"
    );
}

/// Verifies a real DOCX whose checked list parent carries a footnote reference
/// (`<w:footnoteReference w:id="1"/>`) followed by a nested ordered child and a
/// blockquote defers `[^fn1]: ...` until after the list closes so CommonMark
/// preserves the nested child at list depth 2 (`<ul><li>...<ol><li>...</li></ol></li></ul>`).
///
/// Accepts no parameters. Builds a real DOCX package, runs both `extract_output`
/// and `extract_anydoc`, asserts zero `native_fallback`, and checks the exact
/// rendered Markdown with markers enabled and disabled. Panics on nesting drift
/// or mid-list footnote emission.
#[test]
fn docx_parent_list_footnote_defers_definition_until_after_nested_child() {
    use glassbox_inspect::anydoc_bridge::{
        AnydocExtractRequest, AssignedAnydocFormat, extract_anydoc,
    };
    use glassbox_inspect::extract_output;
    use glassbox_inspect::office_admission::PinnedSource;
    use glassbox_inspect::reports::{ExtractReport, ExtractedContent, OperationStatus};
    use glassbox_inspect::selection::render_markdown_with_companion;

    const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
    const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    const PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const DOCX_CT: &str =
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";

    let dir = directory("docx-parent-list-footnote");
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
         <w:footnote w:id=\"1\"><w:p><w:r><w:t>Deferred parent list footnote.</w:t></w:r></w:p></w:footnote>\
         </w:footnotes>"
    );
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
    let path = zip_fixture(
        &dir,
        "parent_list_footnote.docx",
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

    let output = extract_output(&path, &options(NativeSelection::All));
    assert_eq!(output.report.status, OperationStatus::Complete);
    assert!(
        output
            .report
            .diagnostics
            .iter()
            .all(|d| d.code != "native_fallback"),
        "parent-note list DOCX must not trigger native fallback: {:?}",
        output.report.diagnostics
    );

    let expected = concat!(
        "- [x] Checked top-level item[^fn1]\n",
        "  1. Nested ordered child item\n\n",
        "[^fn1]: Deferred parent list footnote.\n\n",
        "> Quoted compliance statement.\n",
    );
    assert_eq!(output.render_markdown_full(true, false), expected);
    assert_eq!(output.render_markdown_full(false, false), expected);

    let pinned = PinnedSource::open(&path).expect("pin parent-note docx");
    let outcome = extract_anydoc(&AnydocExtractRequest::new(
        &pinned,
        AssignedAnydocFormat::Docx,
    ));
    assert!(!outcome.recovery_used);
    assert_eq!(outcome.completeness, Completeness::Exact);
    assert_eq!(outcome.available.value, Some(3));
    let report = ExtractReport {
        content: ExtractedContent {
            headers: Vec::new(),
            units: outcome.units,
        },
        ..ExtractReport::default()
    };
    let rendered = render_markdown_with_companion(&report, Some(&outcome.companion), true, false);
    assert_eq!(rendered, expected);
}
