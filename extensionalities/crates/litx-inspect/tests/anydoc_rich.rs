//! Module: glassbox-inspect integration tests for the `anydoc` Office/ODF/RTF/EPUB/legacy-workbook adapter and rich Markdown renderer.
//! File: tests/anydoc_rich.rs.
//! Responsibility: Verify V-AOE-02, V-AOE-03, V-AOE-04, V-AOE-06, V-AOE-07, and Frank's rich offline extraction journeys across assigned formats, exclusions, source ordinals, merged tables, anti-forgery escaping, single native recovery, and ADR-004 admission/cap/encryption controls.

use glassbox_inspect::anydoc_bridge::{
    AnydocExtractRequest, AssignedAnydocFormat, apply_anydoc_extraction_to_report, extract_anydoc,
};
use glassbox_inspect::office_admission::{PinnedSource, TerminalOutcome};
use glassbox_inspect::reports::{
    Completeness, ContentOrigin, EncryptionStatus, ExtractReport, ExtractedContent, NativeRange,
    NativeSelection, NativeUnit,
};
use glassbox_inspect::rich_projection::render_rich_fragment;
use glassbox_inspect::selection::render_markdown_with_companion;
use glassbox_inspect::{InspectOptions, InspectReport};
use std::collections::BTreeSet;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Generates the deterministic W1 synthetic Office/ODF/RTF/EPUB/legacy corpus once per test run
/// under `extensionalities/target/tests/anydoc_rich_corpus` using `build_fixtures.py`.
///
/// Accepts no parameters. Returns the directory path containing all generated fixtures.
/// Panics if Python or `build_fixtures.py` fails.
fn fixture_corpus_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let script = manifest_dir.join("../../fixtures/anydoc-office/build_fixtures.py");
        let out_dir = manifest_dir.join("../../target/tests/anydoc_rich_corpus");
        std::fs::create_dir_all(&out_dir).expect("create test corpus dir");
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

/// Writes an in-memory byte slice to a unique scratch file under `extensionalities/target/tests/`
/// and returns its [`PinnedSource`].
///
/// Accepts a short label, filename, and raw payload bytes. Returns an admitted [`PinnedSource`].
/// Panics on test I/O failure.
fn write_pinned_scratch(label: &str, filename: &str, bytes: &[u8]) -> PinnedSource {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "anydoc-rich-{label}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    let path = dir.join(filename);
    std::fs::write(&path, bytes).expect("write scratch fixture");
    PinnedSource::open(&path).expect("admit scratch regular file")
}

/// Builds an in-memory ZIP archive from `(name, bytes, store_uncompressed)` entries.
///
/// Accepts ordered entries. Returns deterministic ZIP bytes. Panics on serialization failure.
fn make_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for &(name, data, store) in entries {
        let opts = SimpleFileOptions::default().compression_method(if store {
            CompressionMethod::Stored
        } else {
            CompressionMethod::Deflated
        });
        writer.start_file(name, opts).expect("start zip entry");
        writer.write_all(data).expect("write zip entry");
    }
    writer.finish().expect("finish zip").into_inner()
}

/// Renders an [`AnydocExtractOutcome`] through `selection::render_markdown_with_companion` so
/// outer `bodymatter:v1` markers and rich fragments are verified identically to CLI publication.
///
/// Accepts `outcome` and `include_markers`. Returns rendered GFM Markdown.
fn render_outcome_markdown(
    outcome: &glassbox_inspect::anydoc_bridge::AnydocExtractOutcome,
    include_markers: bool,
) -> String {
    let report = ExtractReport {
        content: ExtractedContent {
            headers: Vec::new(),
            units: outcome.units.clone(),
        },
        ..ExtractReport::default()
    };
    render_markdown_with_companion(&report, Some(&outcome.companion), include_markers, false)
}

/// Verifies that [`AssignedAnydocFormat::from_metadata`] accepts every assigned Office/ODF/RTF/EPUB/legacy-workbook
/// suffix and MIME while strictly excluding PDF, images, XLSX, XLSM, ODS, XLTX, XLTM, OTS, and genuine mismatches.
#[test]
fn format_resolver_allows_only_assigned_formats_and_excludes_others() {
    let assigned_cases = [
        (
            "docx",
            Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Docx,
        ),
        (
            "docm",
            Some("application/vnd.ms-word.document.macroEnabled.12"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Docx,
        ),
        (
            "dotx",
            Some("application/vnd.openxmlformats-officedocument.wordprocessingml.template"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Docx,
        ),
        (
            "dotm",
            Some("application/vnd.ms-word.template.macroEnabled.12"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Docx,
        ),
        (
            "pptx",
            Some("application/vnd.openxmlformats-officedocument.presentationml.presentation"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Pptx,
        ),
        (
            "pptm",
            Some("application/vnd.ms-powerpoint.presentation.macroEnabled.12"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Pptx,
        ),
        (
            "ppsx",
            Some("application/vnd.openxmlformats-officedocument.presentationml.slideshow"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Pptx,
        ),
        (
            "ppsm",
            Some("application/vnd.ms-powerpoint.slideshow.macroEnabled.12"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Pptx,
        ),
        (
            "potx",
            Some("application/vnd.openxmlformats-officedocument.presentationml.template"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Pptx,
        ),
        (
            "potm",
            Some("application/vnd.ms-powerpoint.template.macroEnabled.12"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Pptx,
        ),
        (
            "odt",
            Some("application/vnd.oasis.opendocument.text"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Odt,
        ),
        (
            "ott",
            Some("application/vnd.oasis.opendocument.text-template"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Odt,
        ),
        (
            "odp",
            Some("application/vnd.oasis.opendocument.presentation"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Odp,
        ),
        (
            "otp",
            Some("application/vnd.oasis.opendocument.presentation-template"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Odp,
        ),
        (
            "epub",
            Some("application/epub+zip"),
            "Ebooks",
            "bytes",
            AssignedAnydocFormat::Epub,
        ),
        (
            "doc",
            Some("application/msword"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Doc,
        ),
        (
            "rtf",
            Some("application/rtf"),
            "Office Docs",
            "bytes",
            AssignedAnydocFormat::Rtf,
        ),
        (
            "ppt",
            Some("application/vnd.ms-powerpoint"),
            "Presentations",
            "bytes",
            AssignedAnydocFormat::Ppt,
        ),
        (
            "pps",
            Some("application/x-cfb"),
            "Presentations",
            "extension",
            AssignedAnydocFormat::Ppt,
        ),
        (
            "pot",
            Some("application/x-cfb"),
            "Presentations",
            "extension",
            AssignedAnydocFormat::Ppt,
        ),
        (
            "xls",
            Some("application/vnd.ms-excel"),
            "Spreadsheets",
            "bytes",
            AssignedAnydocFormat::Xls,
        ),
        (
            "xlsb",
            Some("application/vnd.ms-excel.sheet.binary.macroEnabled.12"),
            "Spreadsheets",
            "bytes",
            AssignedAnydocFormat::Xlsb,
        ),
    ];

    for (ext, mime, bucket, basis, expected) in assigned_cases {
        let mut report = InspectReport::default();
        report.format.extension = ext.to_owned();
        report.format.detected_mime = mime.map(str::to_owned);
        report.format.bucket = bucket.to_owned();
        report.format.basis = basis.to_owned();
        assert_eq!(
            AssignedAnydocFormat::from_metadata(&report),
            Some(expected),
            "expected {ext} ({mime:?}) -> {expected:?}"
        );
    }

    let excluded_cases = [
        ("pdf", Some("application/pdf"), "PDF", "bytes"),
        ("png", Some("image/png"), "Images", "bytes"),
        ("jpg", Some("image/jpeg"), "Images", "bytes"),
        (
            "xlsx",
            Some("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            "Spreadsheets",
            "bytes",
        ),
        (
            "xlsm",
            Some("application/vnd.ms-excel.sheet.macroEnabled.12"),
            "Spreadsheets",
            "bytes",
        ),
        (
            "ods",
            Some("application/vnd.oasis.opendocument.spreadsheet"),
            "Spreadsheets",
            "bytes",
        ),
        (
            "xltx",
            Some("application/vnd.openxmlformats-officedocument.spreadsheetml.template"),
            "Spreadsheets",
            "bytes",
        ),
        (
            "xltm",
            Some("application/vnd.ms-excel.template.macroEnabled.12"),
            "Spreadsheets",
            "bytes",
        ),
        (
            "ots",
            Some("application/vnd.oasis.opendocument.spreadsheet-template"),
            "Spreadsheets",
            "bytes",
        ),
        ("zip", Some("application/zip"), "Archives", "bytes"),
        ("txt", Some("text/plain"), "Text", "extension"),
        // Genuine extension mismatch: PNG bytes renamed to `.docx` must NEVER enter anydoc.
        ("docx", Some("image/png"), "Images", "bytes"),
        // Genuine extension mismatch: JSON bytes renamed to `.rtf`.
        ("rtf", Some("application/json"), "Structured Data", "bytes"),
    ];

    for (ext, mime, bucket, basis) in excluded_cases {
        let mut report = InspectReport::default();
        report.format.extension = ext.to_owned();
        report.format.detected_mime = mime.map(str::to_owned);
        report.format.bucket = bucket.to_owned();
        report.format.basis = basis.to_owned();
        assert_eq!(
            AssignedAnydocFormat::from_metadata(&report),
            None,
            "excluded format {ext} ({mime:?}) must never resolve to anydoc"
        );
    }
}

/// Verifies Frank's rich DOCX extraction: headings, bold/italic/code, hyperlinks, checkboxes,
/// blockquotes, OMML math, footnotes & endnotes, merged table cells with origin emitted once
/// and covered slots empty, escaped pipes/fences/HTML/forged markers, explicit vs soft page
/// breaks, subset range deduplication, and all Word OOXML/ODF template variants.
#[test]
fn rich_docx_and_word_variants_preserve_typed_semantics_ordinals_and_safety() {
    let corpus = fixture_corpus_dir();
    let pinned = PinnedSource::open(&corpus.join("word_rich.docx")).unwrap();
    let req = AnydocExtractRequest::new(&pinned, AssignedAnydocFormat::Docx);
    let outcome = extract_anydoc(&req);

    assert!(
        outcome.terminal.is_none(),
        "unexpected terminal: {:?}",
        outcome.terminal
    );
    assert!(!outcome.recovery_used);
    assert_eq!(outcome.completeness, Completeness::Exact);
    assert!(outcome.anydoc_calls >= 1);

    // Explicit mid-paragraph break emitted as PageBreak with independent marker_index = 1,
    // while soft `<w:lastRenderedPageBreak/>` produces ZERO page breaks.
    let page_breaks: Vec<_> = outcome
        .units
        .iter()
        .filter(|u| u.unit == NativeUnit::PageBreak)
        .collect();
    assert_eq!(
        page_breaks.len(),
        1,
        "only explicit break should emit PageBreak"
    );
    assert_eq!(page_breaks[0].marker_index, Some(1));
    assert_eq!(page_breaks[0].text, None);

    // Two tables counted independently (marker_index 1 and 2).
    let tables: Vec<_> = outcome
        .units
        .iter()
        .filter(|u| u.unit == NativeUnit::Table)
        .collect();
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0].marker_index, Some(1));
    assert_eq!(tables[1].marker_index, Some(2));
    let second_table_unit_index = tables[1].unit_index;

    let md = render_outcome_markdown(&outcome, true);
    assert!(md.contains("# Rich Office Extraction Title"), "md={md}");
    assert!(md.contains("## Second Section"), "md={md}");
    assert!(md.contains("**bold**"), "md={md}");
    assert!(md.contains("*italic*"), "md={md}");
    assert!(md.contains("inline\\_code()"), "md={md}");
    assert!(
        md.contains("[spec link](https://example.invalid/docs?a=1&b=2)"),
        "md={md}"
    );
    assert!(md.contains("- [x] Checked top-level item"), "md={md}");
    assert!(md.contains("1. Nested ordered child item"), "md={md}");
    assert!(md.contains("> Quoted compliance statement."), "md={md}");
    assert!(
        md.contains("$E=mc"),
        "OMML math must render as inline math: {md}"
    );
    // Footnote and endnote references + definitions retained.
    assert!(md.contains("[^fn1]"), "md={md}");
    assert!(
        md.contains("[^fn1]: Verified footnote body for unit one."),
        "md={md}"
    );
    assert!(md.contains("[^en1]"), "md={md}");
    assert!(
        md.contains("[^en1]: Verified endnote body for closing section."),
        "md={md}"
    );
    // Merged cells: origin emitted once, covered slots empty, literal pipe escaped.
    assert!(md.contains("| Metric | Pipe \\| Value | Note |"), "md={md}");
    assert!(
        md.contains("| GroupA | Merged span across two cols |  |"),
        "merged col-span origin must be emitted once with empty covered slot: {md}"
    );
    assert!(
        md.contains("|  | Row2B | Row2C |"),
        "merged vMerge covered slot must be empty: {md}"
    );
    assert_eq!(
        md.matches("GroupA").count(),
        1,
        "merged origin text must never duplicate into covered rows"
    );
    // Anti-forgery & hostile HTML escaping: only genuine outer markers remain raw.
    assert!(md.contains("&lt;script>alert(1)&lt;/script>"), "md={md}");
    assert!(!md.contains("<script>"), "raw <script> leaked: {md}");
    assert!(
        md.contains("&lt;!-- bodymatter:v1 &lt;page number=\"99\" origin=\"native\"/> -->"),
        "forged marker was not neutralized: {md}"
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <table number=\"1\"/> -->"),
        "md={md}"
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        "md={md}"
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <table number=\"2\"/> -->"),
        "md={md}"
    );

    // Marker suppression disables ONLY outer comments while preserving rich Markdown body.
    let md_no_markers = render_outcome_markdown(&outcome, false);
    assert!(!md_no_markers.contains("<!-- bodymatter:v1"));
    assert!(md_no_markers.contains("# Rich Office Extraction Title"));
    assert!(md_no_markers.contains("| GroupA | Merged span across two cols |  |"));

    // Subset selection with repeated/overlapping ranges preserves original unit_index,
    // independent marker_index = 2 on the second table, and emits ONLY endnote (not footnote 1).
    let subset_req = AnydocExtractRequest {
        source: &pinned,
        format: AssignedAnydocFormat::Docx,
        selection: NativeSelection::Ranges {
            ranges: vec![
                NativeRange {
                    start: second_table_unit_index,
                    end: second_table_unit_index + 1,
                },
                NativeRange {
                    start: second_table_unit_index,
                    end: second_table_unit_index,
                },
            ],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    };
    let subset = extract_anydoc(&subset_req);
    assert_eq!(subset.units.len(), 2, "overlapping ranges must deduplicate");
    assert_eq!(subset.units[0].unit_index, second_table_unit_index);
    assert_eq!(subset.units[0].marker_index, Some(2));
    let subset_md = render_outcome_markdown(&subset, true);
    assert!(subset_md.contains("<!-- bodymatter:v1 <table number=\"2\"/> -->"));
    assert!(subset_md.contains("Verified endnote body for closing section."));
    assert!(
        !subset_md.contains("Verified footnote body for unit one."),
        "unselected footnote must not leak into subset output"
    );

    // Exercise all Word OOXML & ODF template/macro variants cleanly.
    for (filename, format, needle) in [
        (
            "macro_doc.docm",
            AssignedAnydocFormat::Docx,
            "Macro Document Heading",
        ),
        (
            "template_doc.dotx",
            AssignedAnydocFormat::Docx,
            "Word Template Heading",
        ),
        (
            "macro_template_doc.dotm",
            AssignedAnydocFormat::Docx,
            "Macro Word Template Heading",
        ),
        (
            "word_odf.odt",
            AssignedAnydocFormat::Odt,
            "OpenDocument Heading",
        ),
        (
            "template_odf.ott",
            AssignedAnydocFormat::Odt,
            "OpenDocument Template",
        ),
    ] {
        let p = PinnedSource::open(&corpus.join(filename)).unwrap();
        let out = extract_anydoc(&AnydocExtractRequest::new(&p, format));
        assert!(
            out.terminal.is_none(),
            "{filename} failed: {:?}",
            out.terminal
        );
        assert_eq!(out.completeness, Completeness::Exact, "{filename}");
        let rendered = render_outcome_markdown(&out, true);
        assert!(rendered.contains(needle), "{filename}: {rendered}");
        assert!(!rendered.contains("<!-- bodymatter:v1 <table number=\"99\"/> -->"));
    }
}

/// Verifies PPTX/PPTM/PPSX/PPSM/POTX/POTM and ODP/OTP presentations preserve presentation order
/// even with reversed filenames, retain speaker notes on owning slides, and preserve original
/// slide ordinals across missing earlier slides.
#[test]
fn presentations_preserve_slide_order_missing_slide_hole_and_owning_notes() {
    let corpus = fixture_corpus_dir();

    // Reversed slide filenames in deck_modern.pptx must follow presentation order 1..3.
    let pptx = PinnedSource::open(&corpus.join("deck_modern.pptx")).unwrap();
    let out = extract_anydoc(&AnydocExtractRequest::new(
        &pptx,
        AssignedAnydocFormat::Pptx,
    ));
    assert!(out.terminal.is_none());
    assert_eq!(out.completeness, Completeness::Exact);
    assert_eq!(out.units.len(), 3);
    assert_eq!(out.units[0].unit_index, 1);
    assert_eq!(out.units[1].unit_index, 2);
    assert_eq!(out.units[2].unit_index, 3);
    let slide1_text = out.units[0].text.as_deref().unwrap_or("");
    let slide2_text = out.units[1].text.as_deref().unwrap_or("");
    let slide3_text = out.units[2].text.as_deref().unwrap_or("");
    assert!(slide1_text.contains("Slide One Agenda"), "{slide1_text}");
    assert!(
        slide1_text.contains("Speaker note owned by slide one."),
        "slide 1 must retain its own notes: {slide1_text}"
    );
    assert!(
        !slide2_text.contains("Speaker note owned by slide"),
        "slide 2 has no notes: {slide2_text}"
    );
    assert!(
        slide3_text.contains("Speaker note owned by slide three."),
        "slide 3 must retain its own notes: {slide3_text}"
    );

    // Missing slide 1 produces an explicit omission at ordinal 1 while surviving slide stays ordinal 2.
    let missing = PinnedSource::open(&corpus.join("fallback_missing_slide.pptx")).unwrap();
    let missing_out = extract_anydoc(&AnydocExtractRequest::new(
        &missing,
        AssignedAnydocFormat::Pptx,
    ));
    assert_eq!(missing_out.completeness, Completeness::Partial);
    assert_eq!(missing_out.omissions.len(), 1);
    assert_eq!(missing_out.omissions[0].unit_index, 1);
    assert_eq!(missing_out.units.len(), 1);
    assert_eq!(missing_out.units[0].unit_index, 2);
    assert!(
        missing_out.units[0]
            .text
            .as_deref()
            .unwrap_or("")
            .contains("Slide two note.")
    );
    let missing_md = render_outcome_markdown(&missing_out, true);
    assert!(missing_md.contains("<!-- bodymatter:v1 <slide number=\"2\"/> -->"));
    assert!(!missing_md.contains("<!-- bodymatter:v1 <slide number=\"1\"/> -->"));

    // ODP preserves slides + owning notes, and all presentation variants succeed.
    for (filename, format, needle) in [
        (
            "deck_macro.pptm",
            AssignedAnydocFormat::Pptx,
            "Macro slide one note.",
        ),
        (
            "show_modern.ppsx",
            AssignedAnydocFormat::Pptx,
            "PPSX speaker note.",
        ),
        (
            "show_macro.ppsm",
            AssignedAnydocFormat::Pptx,
            "PPSM slide two note.",
        ),
        (
            "template_deck.potx",
            AssignedAnydocFormat::Pptx,
            "POTX slide one.",
        ),
        (
            "template_macro_deck.potm",
            AssignedAnydocFormat::Pptx,
            "POTM slide two.",
        ),
        (
            "deck_odf.odp",
            AssignedAnydocFormat::Odp,
            "ODP slide one notes.",
        ),
        (
            "template_odp.otp",
            AssignedAnydocFormat::Odp,
            "OTP Template Slide One",
        ),
    ] {
        let p = PinnedSource::open(&corpus.join(filename)).unwrap();
        let o = extract_anydoc(&AnydocExtractRequest::new(&p, format));
        assert!(o.terminal.is_none(), "{filename} failed: {:?}", o.terminal);
        assert_eq!(o.completeness, Completeness::Exact, "{filename}");
        let md = render_outcome_markdown(&o, true);
        assert!(md.contains(needle), "{filename}: {md}");
    }
}

/// Verifies EPUB spine order, empty spine omission hole, preserved `href`, neutralized hostile
/// markers, and complete suppression of synthetic chapter anchors.
#[test]
fn epub_preserves_spine_order_empty_hole_href_and_suppresses_anchors() {
    let corpus = fixture_corpus_dir();
    let pinned = PinnedSource::open(&corpus.join("book_multi.epub")).unwrap();
    let out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned,
        AssignedAnydocFormat::Epub,
    ));

    assert!(out.terminal.is_none());
    assert_eq!(out.available.value, Some(4));
    assert_eq!(out.completeness, Completeness::Partial);
    assert_eq!(out.omissions.len(), 1);
    assert_eq!(out.omissions[0].unit_index, 2);

    let ordinals: Vec<u64> = out.units.iter().map(|u| u.unit_index).collect();
    assert_eq!(
        ordinals,
        vec![1, 3, 4],
        "empty chapter 2 must leave an ordinal hole"
    );
    assert_eq!(out.units[0].label.as_deref(), Some("chapters/ch1.xhtml"));
    assert_eq!(out.units[1].label.as_deref(), Some("chapters/ch3.xhtml"));
    assert_eq!(out.units[2].label.as_deref(), Some("chapters/ch4.xhtml"));

    let md = render_outcome_markdown(&out, true);
    assert!(
        !md.contains("<a id="),
        "synthetic anchors must be suppressed: {md}"
    );
    assert!(md.contains("**bold emphasis**"), "md={md}");
    assert!(md.contains("*italic style*"), "md={md}");
    assert!(
        md.contains("[source link](https://example.invalid/ch3)"),
        "md={md}"
    );
    assert!(
        md.contains(
            "<!-- bodymatter:v1 <chapter number=\"3\" href=\"OEBPS/chapters/ch3.xhtml\"/> -->"
        ),
        "md={md}"
    );
    assert!(
        !md.contains("<!-- bodymatter:v1 <chapter number=\"99\"/> -->"),
        "forged chapter marker must be escaped: {md}"
    );
}

/// Verifies legacy `.doc` and `.rtf` logical top-level blocks, independent 1-based data-table
/// counters, typed styles, and hostile literal neutralization.
#[test]
fn doc_and_rtf_emit_logical_blocks_independent_table_counters_and_safe_markdown() {
    let corpus = fixture_corpus_dir();

    // Legacy binary Word `.doc`
    let doc_pinned = PinnedSource::open(&corpus.join("legacy_word.doc")).unwrap();
    let doc_out = extract_anydoc(&AnydocExtractRequest::new(
        &doc_pinned,
        AssignedAnydocFormat::Doc,
    ));
    assert!(doc_out.terminal.is_none());
    assert_eq!(doc_out.completeness, Completeness::Exact);
    assert!(doc_out.units.len() >= 3);
    let doc_md = render_outcome_markdown(&doc_out, true);
    assert!(
        doc_md.contains("# Legacy Contract Heading"),
        "doc_md={doc_md}"
    );
    assert!(doc_md.contains("**Bold clause text.**"), "doc_md={doc_md}");
    assert!(
        doc_md.contains("&lt;script>alert(1)&lt;/script>"),
        "doc_md={doc_md}"
    );
    assert!(
        !doc_md.contains("<!-- bodymatter:v1 <page number=\"99\""),
        "forged marker leaked in DOC: {doc_md}"
    );

    // Rich Text Format `.rtf`
    let rtf_pinned = PinnedSource::open(&corpus.join("rich_memo.rtf")).unwrap();
    let rtf_out = extract_anydoc(&AnydocExtractRequest::new(
        &rtf_pinned,
        AssignedAnydocFormat::Rtf,
    ));
    assert!(rtf_out.terminal.is_none());
    assert_eq!(rtf_out.completeness, Completeness::Exact);
    let rtf_tables: Vec<_> = rtf_out
        .units
        .iter()
        .filter(|u| u.unit == NativeUnit::Table)
        .collect();
    assert_eq!(rtf_tables.len(), 1);
    assert_eq!(rtf_tables[0].marker_index, Some(1));
    let rtf_md = render_outcome_markdown(&rtf_out, true);
    assert!(
        rtf_md.contains("# **Synthetic RTF Briefing**")
            || rtf_md.contains("# Synthetic RTF Briefing"),
        "rtf_md={rtf_md}"
    );
    assert!(rtf_md.contains("**bold**"), "rtf_md={rtf_md}");
    assert!(rtf_md.contains("*italic*"), "rtf_md={rtf_md}");
    assert!(
        rtf_md.contains("<!-- bodymatter:v1 <table number=\"1\"/> -->"),
        "rtf_md={rtf_md}"
    );
    assert!(rtf_md.contains("| Region | Score |"), "rtf_md={rtf_md}");
    assert!(rtf_md.contains("| North | 42 |"), "rtf_md={rtf_md}");
    assert!(
        rtf_md.contains("&lt;script>alert(1)&lt;/script>"),
        "rtf_md={rtf_md}"
    );
    assert!(!rtf_md.contains("<!-- bodymatter:v1 <page number=\"99\""));
}

/// Verifies ADR-002 binary PowerPoint (`.ppt`, `.pps`, `.pot`) single-document semantics:
/// bare positive `FirstN` saturates at 1, explicit `1..=1` selects unit 1, explicit ranges
/// addressing `> 1` are rejected with zero `anydoc` calls, and zero slide markers are emitted.
#[test]
fn binary_ppt_pps_pot_enforce_single_document_semantics_and_omit_slide_markers() {
    let corpus = fixture_corpus_dir();

    for (filename, expected_text) in [
        ("legacy_deck.ppt", "Legacy Deck Slide One"),
        ("legacy_show.pps", "Legacy Show Slide One"),
        ("legacy_template.pot", "Legacy Template Slide One"),
    ] {
        let pinned = PinnedSource::open(&corpus.join(filename)).unwrap();

        // Bare positive FirstN (e.g., 5) saturates at 1 document.
        let first_n_req = AnydocExtractRequest {
            source: &pinned,
            format: AssignedAnydocFormat::Ppt,
            selection: NativeSelection::FirstN { count: 5 },
            max_chars: 64 << 20,
            max_tokens: None,
            encryption_status: EncryptionStatus::NotEncrypted,
        };
        let out = extract_anydoc(&first_n_req);
        assert!(out.terminal.is_none(), "{filename}: {:?}", out.terminal);
        assert_eq!(out.primary_unit, NativeUnit::Document);
        assert_eq!(out.units.len(), 1);
        assert_eq!(out.units[0].unit_index, 1);
        assert_eq!(out.units[0].unit, NativeUnit::Document);
        assert_eq!(out.units[0].marker_index, None);
        assert!(out.companion.get_fragment(1).unwrap().suppress_marker);
        let md = render_outcome_markdown(&out, true);
        assert!(md.contains(expected_text), "{filename}: {md}");
        assert!(
            !md.contains("bodymatter:v1"),
            "{filename} must never emit slide markers: {md}"
        );

        // Explicit range 1..=1 succeeds.
        let one_req = AnydocExtractRequest {
            source: &pinned,
            format: AssignedAnydocFormat::Ppt,
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 1, end: 1 }],
            },
            max_chars: 64 << 20,
            max_tokens: None,
            encryption_status: EncryptionStatus::NotEncrypted,
        };
        let one_out = extract_anydoc(&one_req);
        assert!(one_out.terminal.is_none());
        assert_eq!(one_out.units.len(), 1);

        // Explicit ranges beyond 1 (`2` and `1-2`) are rejected BEFORE calling anydoc!
        for bad_range in [
            NativeRange { start: 2, end: 2 },
            NativeRange { start: 1, end: 2 },
        ] {
            let bad_req = AnydocExtractRequest {
                source: &pinned,
                format: AssignedAnydocFormat::Ppt,
                selection: NativeSelection::Ranges {
                    ranges: vec![bad_range],
                },
                max_chars: 64 << 20,
                max_tokens: None,
                encryption_status: EncryptionStatus::NotEncrypted,
            };
            let bad_out = extract_anydoc(&bad_req);
            assert_eq!(
                bad_out.anydoc_calls, 0,
                "rejected range must not invoke anydoc"
            );
            assert!(bad_out.units.is_empty());
            assert!(matches!(
                bad_out.terminal,
                Some(TerminalOutcome::LegacyFailure {
                    code: "unsupported_binary_deck_selection",
                    ..
                })
            ));
        }
    }
}

/// Verifies legacy `.xls` and `.xlsb` workbook previews enforce directory pairing, original
/// 1-based sheet ordinals, 6-row / 256-column caps, `DerivedPreview` provenance, typed
/// `RichBlock::Table` companion fragments, and explicit omission diagnostics.
#[test]
fn legacy_xls_and_xlsb_workbooks_enforce_pairing_caps_provenance_and_omissions() {
    let corpus = fixture_corpus_dir();

    // Multi-sheet XLS: Summary (8 rows -> capped 6), HiddenSheet (omitted 2), ChartTab (omitted 3),
    // EmptyTab (omitted 4), Metrics (4 rows -> ordinal 5).
    let xls_multi = PinnedSource::open(&corpus.join("workbook_multi.xls")).unwrap();
    let xls_out = extract_anydoc(&AnydocExtractRequest::new(
        &xls_multi,
        AssignedAnydocFormat::Xls,
    ));
    assert!(xls_out.terminal.is_none());
    assert_eq!(xls_out.primary_unit, NativeUnit::Worksheet);
    assert_eq!(xls_out.available.value, Some(5));
    assert_eq!(xls_out.completeness, Completeness::Partial);
    assert!(xls_out.truncated);
    let ordinals: Vec<u64> = xls_out.units.iter().map(|u| u.unit_index).collect();
    assert_eq!(ordinals, vec![1, 5]);
    assert_eq!(xls_out.units[0].label.as_deref(), Some("Summary"));
    assert_eq!(
        xls_out.units[0].rows.len(),
        6,
        "8 rows must cap to 6 preview rows"
    );
    assert_eq!(xls_out.units[0].completeness, Completeness::Partial);
    assert_eq!(
        xls_out.units[0].provenance[0].origin,
        ContentOrigin::DerivedPreview
    );
    assert_eq!(xls_out.units[1].label.as_deref(), Some("Metrics"));
    assert_eq!(xls_out.units[1].rows.len(), 4);
    assert_eq!(xls_out.units[1].completeness, Completeness::Exact);

    let omitted_ordinals: Vec<usize> = xls_out.omissions.iter().map(|o| o.unit_index).collect();
    assert_eq!(omitted_ordinals, vec![2, 3, 4]);

    // Verify RichCompanion carries typed RichBlock::Table for XLS previews.
    let frag1 = xls_out.companion.get_fragment(1).expect("sheet 1 fragment");
    let frag1_md = render_rich_fragment(frag1);
    assert!(
        frag1_md.contains("| --- |"),
        "rich fragment must render GFM table: {frag1_md}"
    );

    // Single-sheet XLS completes cleanly as Exact.
    let xls_single = PinnedSource::open(&corpus.join("workbook_single.xls")).unwrap();
    let single_out = extract_anydoc(&AnydocExtractRequest::new(
        &xls_single,
        AssignedAnydocFormat::Xls,
    ));
    assert_eq!(single_out.completeness, Completeness::Exact);
    assert!(!single_out.truncated);
    assert_eq!(single_out.units.len(), 1);
    assert_eq!(single_out.units[0].label.as_deref(), Some("SingleBudget"));

    // Multi-sheet XLSB: Summary (1), HiddenData (omitted 2), EmptyData (omitted 3), Details (4).
    let xlsb_multi = PinnedSource::open(&corpus.join("workbook_multi.xlsb")).unwrap();
    let xlsb_out = extract_anydoc(&AnydocExtractRequest::new(
        &xlsb_multi,
        AssignedAnydocFormat::Xlsb,
    ));
    assert!(xlsb_out.terminal.is_none());
    assert_eq!(xlsb_out.completeness, Completeness::Partial);
    assert_eq!(
        xlsb_out
            .units
            .iter()
            .map(|u| u.unit_index)
            .collect::<Vec<_>>(),
        vec![1, 4]
    );
    assert_eq!(xlsb_out.units[1].label.as_deref(), Some("Details"));

    // Wide 257-column XLSB caps cleanly to 256 columns and reports Partial.
    let xlsb_wide = PinnedSource::open(&corpus.join("workbook_wide.xlsb")).unwrap();
    let wide_out = extract_anydoc(&AnydocExtractRequest::new(
        &xlsb_wide,
        AssignedAnydocFormat::Xlsb,
    ));
    assert_eq!(wide_out.completeness, Completeness::Partial);
    assert_eq!(wide_out.units.len(), 1);
    assert_eq!(wide_out.units[0].rows[0].values.len(), 256);
}

/// Verifies ADR-004 pre-parser controls: confirmed encrypted packages (OOXML OLE2, BIFF FILEPASS,
/// Word FIB, ODF manifest encryption, and metadata-stage `EncryptedInaccessible`) and rejected
/// duplicate-entry ZIPs stop immediately with ZERO `anydoc::to_document` calls and zero prose leaks.
#[test]
fn adr004_confirmed_encryption_and_rejected_zip_stop_with_zero_anydoc_calls() {
    let corpus = fixture_corpus_dir();

    for (filename, format, sentinel) in [
        (
            "encrypted_ooxml.docx",
            AssignedAnydocFormat::Docx,
            "SECRET_OOXML_SENTINEL_4401",
        ),
        (
            "encrypted_biff.xls",
            AssignedAnydocFormat::Xls,
            "SECRET_XLS_SENTINEL_7733",
        ),
        (
            "encrypted_word.doc",
            AssignedAnydocFormat::Doc,
            "SECRET_WORD_SENTINEL_9911",
        ),
    ] {
        let pinned = PinnedSource::open(&corpus.join(filename)).unwrap();
        let out = extract_anydoc(&AnydocExtractRequest::new(&pinned, format));
        assert_eq!(
            out.anydoc_calls, 0,
            "{filename} must stop before calling anydoc"
        );
        assert!(out.units.is_empty());
        assert!(!out.recovery_used);
        assert!(
            matches!(
                out.terminal,
                Some(TerminalOutcome::ConfirmedEncrypted { .. })
            ),
            "{filename} terminal: {:?}",
            out.terminal
        );
        for diag in &out.diagnostics {
            assert!(
                !diag.message.contains(sentinel),
                "sentinel leaked in diagnostic"
            );
        }
    }

    // ODF manifest `<manifest:encryption-data>` stops before calling anydoc.
    let encrypted_odt = make_zip(&[
        ("mimetype", b"application/vnd.oasis.opendocument.text", true),
        (
            "META-INF/manifest.xml",
            br#"<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0"><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"><manifest:encryption-data/></manifest:file-entry></manifest:manifest>"#,
            false,
        ),
        (
            "content.xml",
            b"<office:document-content/>",
            false,
        ),
    ]);
    let pinned_odt = write_pinned_scratch("enc-odt", "locked.odt", &encrypted_odt);
    let odt_out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_odt,
        AssignedAnydocFormat::Odt,
    ));
    assert_eq!(odt_out.anydoc_calls, 0);
    assert!(matches!(
        odt_out.terminal,
        Some(TerminalOutcome::ConfirmedEncrypted { .. })
    ));

    // Metadata-stage `EncryptedInaccessible` short-circuits even before ZIP audit.
    let plain_docx = PinnedSource::open(&corpus.join("word_rich.docx")).unwrap();
    let locked_meta_req = AnydocExtractRequest {
        source: &plain_docx,
        format: AssignedAnydocFormat::Docx,
        selection: NativeSelection::All,
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::EncryptedInaccessible,
    };
    let locked_meta_out = extract_anydoc(&locked_meta_req);
    assert_eq!(locked_meta_out.anydoc_calls, 0);
    assert!(matches!(
        locked_meta_out.terminal,
        Some(TerminalOutcome::ConfirmedEncrypted { .. })
    ));

    // Duplicate ZIP entry rejected by `PinnedSource::audit_zip()` with ZERO anydoc calls.
    let dup_docx = PinnedSource::open(&corpus.join("rejected_duplicate.docx")).unwrap();
    let dup_out = extract_anydoc(&AnydocExtractRequest::new(
        &dup_docx,
        AssignedAnydocFormat::Docx,
    ));
    assert_eq!(dup_out.anydoc_calls, 0);
    assert!(dup_out.units.is_empty());
    assert!(!dup_out.recovery_used);
    assert!(matches!(
        dup_out.terminal,
        Some(TerminalOutcome::AdmissionRejected { .. })
    ));
}

/// Verifies ADR-004 single bounded native recovery on admitted modern DOCX inputs:
/// 1. Full recovery (malformed `word/_rels/document.xml.rels` causes `anydoc` to fail while
///    `plan_docx` and `native-ooxml-word` succeed): recovers 100% of selected units, retains the
///    first `native_fallback` diagnostic unconditionally, and enforces tight remaining budgets.
/// 2. Partial recovery (units 1 and 3 commit rich via `anydoc`, unit 2 is an empty table that
///    triggers `Ambiguous`): commits each `unit_index` at most once (units 1 and 3 are never
///    overwritten or duplicated) and passes the exact remaining budget to native recovery.
#[test]
fn adr004_single_native_recovery_retains_first_diagnostic_commits_once_and_respects_budget() {
    let ct_custom = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/custom_main.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#;
    let ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;
    let document_xml = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>First recovered paragraph</w:t></w:r></w:p><w:p><w:r><w:t>Second recovered paragraph</w:t></w:r></w:p><w:p><w:r><w:t>Third recovered paragraph</w:t></w:r></w:p></w:body></w:document>"#;

    // Case 1: Full 100% native recovery — OOXML main part declared via `[Content_Types].xml`
    // at `word/custom_main.xml` without `_rels/.rels` causes `anydoc` to fail with
    // `MissingPart("word/document.xml")` while `plan_docx` and `native-ooxml-word` succeed.
    let bytes = make_zip(&[
        ("[Content_Types].xml", ct_custom, false),
        ("word/custom_main.xml", document_xml, false),
    ]);

    let pinned = write_pinned_scratch("recovery", "custom_main.docx", &bytes);
    let out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned,
        AssignedAnydocFormat::Docx,
    ));

    assert!(
        out.recovery_used,
        "native fallback must run once on recoverable modern failure"
    );
    assert_eq!(out.units.len(), 3, "100% of selected units should recover");
    let unique_indices: BTreeSet<u64> = out.units.iter().map(|u| u.unit_index).collect();
    assert_eq!(
        unique_indices,
        BTreeSet::from([1, 2, 3]),
        "each unit committed at most once"
    );
    assert_eq!(
        out.units[0].text.as_deref(),
        Some("First recovered paragraph")
    );
    assert_eq!(
        out.units[1].text.as_deref(),
        Some("Second recovered paragraph")
    );
    assert_eq!(
        out.units[2].text.as_deref(),
        Some("Third recovered paragraph")
    );
    assert!(out.omissions.is_empty());

    // First diagnostic MUST be retained even though 100% of selected units recovered!
    let first = out
        .diagnostics
        .first()
        .expect("first diagnostic must be retained");
    assert_eq!(first.code, "native_fallback");
    assert!(
        first.message.contains("engine=native_fallback"),
        "msg={}",
        first.message
    );
    assert!(
        first.message.contains("recovered_units=3"),
        "msg={}",
        first.message
    );
    assert!(
        first.message.contains("remaining_omissions=0"),
        "msg={}",
        first.message
    );

    // Repeat with a tight character budget to prove remaining budget bounds recovery.
    let tight_req = AnydocExtractRequest {
        source: &pinned,
        format: AssignedAnydocFormat::Docx,
        selection: NativeSelection::All,
        max_chars: 30,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    };
    let tight = extract_anydoc(&tight_req);
    assert!(tight.recovery_used);
    assert!(tight.truncated);
    assert_eq!(tight.completeness, Completeness::Partial);
    let total_chars: usize = tight
        .units
        .iter()
        .filter_map(|u| u.text.as_deref())
        .map(|s| s.chars().count())
        .sum();
    assert!(
        total_chars <= 30,
        "recovery must honor remaining char budget: {total_chars}"
    );
    assert!(
        tight
            .diagnostics
            .iter()
            .any(|d| d.code == "native_fallback"),
        "first fallback diagnostic must remain present under tight budget"
    );

    // Case 2: Partial recovery — units 1 & 3 commit rich via anydoc; unit 2 (empty table)
    // triggers Ambiguous and recovers via native reader without overwriting units 1 & 3.
    let partial_doc_xml = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Rich unit one</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p/></w:tc></w:tr></w:tbl><w:p><w:r><w:rPr><w:i/></w:rPr><w:t>Rich unit three</w:t></w:r></w:p></w:body></w:document>"#;
    let partial_bytes = make_zip(&[
        ("[Content_Types].xml", ct, false),
        ("_rels/.rels", root_rels, false),
        ("word/document.xml", partial_doc_xml, false),
    ]);
    let partial_pinned = write_pinned_scratch("partial-recovery", "partial.docx", &partial_bytes);
    let partial_out = extract_anydoc(&AnydocExtractRequest::new(
        &partial_pinned,
        AssignedAnydocFormat::Docx,
    ));
    assert!(partial_out.recovery_used);
    let indices: Vec<u64> = partial_out.units.iter().map(|u| u.unit_index).collect();
    assert_eq!(
        indices,
        vec![1, 2, 3],
        "each unit committed exactly once in source order"
    );
    assert_eq!(partial_out.units[0].provenance[0].reader, "anydoc");
    assert_eq!(partial_out.units[1].provenance[0].stage, "native_fallback");
    assert_eq!(partial_out.units[2].provenance[0].reader, "anydoc");
    let partial_md = render_outcome_markdown(&partial_out, true);
    assert!(
        partial_md.contains("**Rich unit one**"),
        "rich unit 1 preserved: {partial_md}"
    );
    assert!(
        partial_md.contains("*Rich unit three*"),
        "rich unit 3 preserved: {partial_md}"
    );
}

/// Verifies ADR-004 cap rule: when a resource cap (the 4,096-unit DOCX source plan cap) stops
/// enumeration, verified units are kept, `Completeness::Partial` and `TerminalOutcome::ResourceCap`
/// are reported, and native recovery is NEVER invoked.
#[test]
fn adr004_resource_cap_preserves_verified_units_and_never_falls_back() {
    let ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;
    let mut doc_xml = String::from(
        r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>"#,
    );
    for i in 1..=4105 {
        doc_xml.push_str(&format!("<w:p><w:r><w:t>P{i}</w:t></w:r></w:p>"));
    }
    doc_xml.push_str("</w:body></w:document>");

    let bytes = make_zip(&[
        ("[Content_Types].xml", ct, false),
        ("_rels/.rels", root_rels, false),
        ("word/document.xml", doc_xml.as_bytes(), false),
    ]);
    let pinned = write_pinned_scratch("cap-docx", "over_4096.docx", &bytes);
    let req = AnydocExtractRequest {
        source: &pinned,
        format: AssignedAnydocFormat::Docx,
        selection: NativeSelection::FirstN { count: 3 },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    };
    let out = extract_anydoc(&req);

    assert!(
        !out.recovery_used,
        "resource cap must NEVER trigger native fallback"
    );
    assert_eq!(out.completeness, Completeness::Partial);
    assert!(out.truncated);
    assert!(matches!(
        out.terminal,
        Some(TerminalOutcome::ResourceCap { .. })
    ));
    assert_eq!(
        out.units.len(),
        3,
        "verified selected units up to cap must be retained"
    );
    assert_eq!(out.units[0].text.as_deref(), Some("P1"));
    assert_eq!(out.units[2].text.as_deref(), Some("P3"));
}

/// Verifies shared source budgeting (single-charge referenced notes) and the Wave 5 report
/// integration helper [`apply_anydoc_extraction_to_report`].
#[test]
fn shared_budget_and_apply_anydoc_extraction_to_report_seam() {
    let corpus = fixture_corpus_dir();
    let docx = PinnedSource::open(&corpus.join("word_rich.docx")).unwrap();

    // Budget tightly across units 1..=2: unit 2 references fn1; when budget cuts off before fn1,
    // fn1 definition is omitted and both plain text and rich Markdown stay aligned.
    let tight_req = AnydocExtractRequest {
        source: &docx,
        format: AssignedAnydocFormat::Docx,
        selection: NativeSelection::FirstN { count: 2 },
        max_chars: 40,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    };
    let tight = extract_anydoc(&tight_req);
    assert!(tight.truncated);
    assert_eq!(tight.completeness, Completeness::Partial);
    let total_plain_chars: usize = tight
        .units
        .iter()
        .filter_map(|u| u.text.as_deref())
        .map(|s| s.chars().count())
        .sum();
    assert!(
        total_plain_chars <= 40,
        "plain text exceeded shared budget: {total_plain_chars}"
    );
    let tight_md = render_outcome_markdown(&tight, false);
    assert!(
        !tight_md.contains("[^fn1]:"),
        "note cut off by budget must not emit dangling definition: {tight_md}"
    );

    // Exercise Wave 5 helper on assigned DOCX -> Ok(true) with populated native_units & rich_companion.
    let mut report = InspectReport::default();
    report.format.extension = "docx".to_owned();
    report.format.detected_mime =
        Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document".to_owned());
    report.format.bucket = "Office Docs".to_owned();
    report.format.basis = "bytes".to_owned();

    let options = InspectOptions {
        native_selection: Some(NativeSelection::FirstN { count: 2 }),
        ..InspectOptions::default()
    };
    let handled = apply_anydoc_extraction_to_report(&docx, &mut report, &options).unwrap();
    assert!(handled);
    assert!(report.counts.paragraphs.is_some());
    assert!(report.text.content.contains("Rich Office Extraction Title"));
    assert!(
        report
            .text
            .content
            .contains("Verified footnote body for unit one.")
    );

    // Excluded format (XLSX) returns Ok(false) untouched.
    let xlsx = PinnedSource::open(&corpus.join("workbook_multi.xlsx")).unwrap();
    let mut xlsx_report = InspectReport::default();
    xlsx_report.format.extension = "xlsx".to_owned();
    xlsx_report.format.detected_mime =
        Some("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet".to_owned());
    xlsx_report.format.bucket = "Spreadsheets".to_owned();
    xlsx_report.format.basis = "bytes".to_owned();
    let handled_xlsx =
        apply_anydoc_extraction_to_report(&xlsx, &mut xlsx_report, &InspectOptions::default())
            .unwrap();
    assert!(
        !handled_xlsx,
        "XLSX must remain on native spreadsheet reader"
    );
}

/// Packs one MS-XLSB binary record (`rec_id`, VLQ payload length, payload bytes).
///
/// Accepts record ID and payload slice. Returns encoded XLSB record bytes. Cannot fail.
fn encode_xlsb_record(rec_id: u16, payload: &[u8]) -> Vec<u8> {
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

/// Encodes one MS-XLSB `XLWideString` (`u32` UTF-16 code-unit count + UTF-16LE units).
///
/// Accepts `&str`. Returns encoded wide-string bytes. Cannot fail.
fn encode_xlsb_wstr(value: &str) -> Vec<u8> {
    let units: Vec<u16> = value.encode_utf16().collect();
    let mut out = (units.len() as u32).to_le_bytes().to_vec();
    for unit in units {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    out
}

/// Builds a minimal single-sheet synthetic `.xlsb` OPC ZIP package with inline cell strings.
///
/// Accepts sheet tab name and rectangular row strings. Returns valid `.xlsb` ZIP bytes
/// readable by both `legacy_office` and `anydoc`. Panics only on in-memory ZIP error.
fn build_single_sheet_xlsb(sheet_name: &str, rows: &[Vec<String>]) -> Vec<u8> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(encode_xlsb_wstr(""));
    wb_recs.extend(encode_xlsb_record(153, &prop)); // BrtWbProp

    let mut sheet_decl = Vec::new();
    sheet_decl.extend_from_slice(&0u32.to_le_bytes()); // visible
    sheet_decl.extend_from_slice(&1u32.to_le_bytes()); // sheetId 1
    sheet_decl.extend(encode_xlsb_wstr("rId1"));
    sheet_decl.extend(encode_xlsb_wstr(sheet_name));
    wb_recs.extend(encode_xlsb_record(156, &sheet_decl)); // BrtBundleSh

    let mut sheet_recs = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        let mut rh = (r_idx as u32).to_le_bytes().to_vec();
        rh.extend_from_slice(&[0u8; 13]);
        sheet_recs.extend(encode_xlsb_record(0, &rh)); // BrtRowHdr
        for (c_idx, value) in row.iter().enumerate() {
            let mut cell = Vec::new();
            cell.extend_from_slice(&(c_idx as u32).to_le_bytes());
            cell.extend_from_slice(&0u32.to_le_bytes());
            cell.extend(encode_xlsb_wstr(value));
            sheet_recs.extend(encode_xlsb_record(6, &cell)); // BrtCellSt
        }
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/><Override PartName="/xl/worksheets/sheet1.bin" ContentType="application/vnd.ms-excel.worksheet"/></Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/worksheet" Target="worksheets/sheet1.bin"/></Relationships>"#
    );

    make_zip(&[
        ("[Content_Types].xml", ct_xml.as_bytes(), false),
        ("_rels/.rels", root_rels.as_bytes(), false),
        ("xl/_rels/workbook.bin.rels", wb_rels.as_bytes(), false),
        ("xl/workbook.bin", &wb_recs, false),
        ("xl/worksheets/sheet1.bin", &sheet_recs, false),
    ])
}

/// Verifies `AOE-06`: a multi-cell legacy worksheet preview crossing the 65,536-character
/// per-unit ceiling budgets ONE retained row set and projects it consistently into JSON
/// `rows`, plain text (`unit.text`), and rendered Markdown so all three stay `<= 65,536`
/// characters, agree 100%, and report `Completeness::Partial`.
///
/// Accepts no parameters. Exercises both [`project_budgeted_sheet_preview`] directly and
/// full end-to-end `.xlsb` extraction through `extract_anydoc` and `extract_output`.
/// Panics if any view exceeds `MAX_UNIT_CHARS`, diverges in retained rows, or reports `Exact`.
#[test]
fn legacy_sheet_preview_enforces_65536_unit_ceiling_across_rows_text_and_markdown() {
    use glassbox_inspect::anydoc_bridge::project_budgeted_sheet_preview;
    use glassbox_inspect::legacy_sheet::BoundedSheetPreview;
    use glassbox_inspect::rich_projection::{
        DocumentBudgetState, MAX_UNIT_CHARS, RichCompanion, SourceBudget,
    };

    let rows = vec![
        vec!["Metric".to_owned(), "Payload".to_owned()],
        vec!["RowOne".to_owned(), "A".repeat(25_000)],
        vec!["RowTwo".to_owned(), "B".repeat(25_000)],
        vec!["RowThree".to_owned(), "C".repeat(25_000)],
    ];

    // Direct projection check on a BoundedSheetPreview crossing 65,536 chars with a 64 MiB doc cap.
    let preview = BoundedSheetPreview {
        sheet_index: 1,
        sheet_name: "LargeLedger".to_owned(),
        source_part: "xl/workbook.bin#sheet/1".to_owned(),
        rows: rows.clone(),
        truncated_rows: false,
        truncated_cols: false,
        total_observed_rows: 4,
        total_observed_cols: 2,
    };
    let mut state = DocumentBudgetState::new(SourceBudget::new(64 << 20, None));
    let (unit, fragment, truncated) = project_budgeted_sheet_preview(&preview, &mut state);
    assert!(truncated, "crossing 65,536 chars must mark truncated");
    assert_eq!(unit.completeness, Completeness::Partial);
    assert_eq!(
        unit.rows.len(),
        3,
        "RowThree crossing 65,536 chars must be omitted from unit.rows"
    );
    let row_chars: usize = unit
        .rows
        .iter()
        .flat_map(|r| r.values.iter())
        .map(|v| v.chars().count())
        .sum();
    assert!(
        row_chars <= MAX_UNIT_CHARS,
        "rows exceeded cap: {row_chars}"
    );
    let plain = unit.text.as_deref().expect("aligned plain text present");
    assert!(
        plain.chars().count() <= MAX_UNIT_CHARS,
        "plain text exceeded cap: {}",
        plain.chars().count()
    );
    let expected_plain = unit
        .rows
        .iter()
        .map(|r| r.values.join("\t"))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(plain, expected_plain);

    let frag_md = render_rich_fragment(&fragment);
    assert!(
        frag_md.chars().count() <= MAX_UNIT_CHARS,
        "rich fragment markdown exceeded cap: {}",
        frag_md.chars().count()
    );
    assert!(frag_md.contains("RowOne") && frag_md.contains("RowTwo"));
    assert!(!frag_md.contains("RowThree") && !frag_md.contains(&"C".repeat(32)));

    let mut companion = RichCompanion::new();
    companion.insert_fragment(fragment);
    let report = ExtractReport {
        content: ExtractedContent {
            headers: Vec::new(),
            units: vec![unit],
        },
        ..ExtractReport::default()
    };
    let rendered_md = render_markdown_with_companion(&report, Some(&companion), false, false);
    assert!(
        rendered_md.chars().count() <= MAX_UNIT_CHARS,
        "rendered markdown exceeded cap: {}",
        rendered_md.chars().count()
    );
    assert!(rendered_md.contains("RowOne") && rendered_md.contains("RowTwo"));
    assert!(!rendered_md.contains("RowThree"));

    // End-to-end synthetic .xlsb file crossing 65,536 chars through extract_anydoc & extract_output.
    let xlsb_bytes = build_single_sheet_xlsb("LargeLedger", &rows);
    let pinned = write_pinned_scratch("aoe06-xlsb", "large_ledger.xlsb", &xlsb_bytes);
    let out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned,
        AssignedAnydocFormat::Xlsb,
    ));
    assert!(out.terminal.is_none());
    assert_eq!(out.completeness, Completeness::Partial);
    assert!(out.truncated);
    assert_eq!(out.units.len(), 1);
    assert_eq!(out.units[0].completeness, Completeness::Partial);
    assert_eq!(out.units[0].rows.len(), 3);
    let e2e_plain = out.units[0].text.as_deref().unwrap();
    assert!(e2e_plain.chars().count() <= MAX_UNIT_CHARS);
    assert!(!e2e_plain.contains("RowThree"));
    let e2e_md = render_outcome_markdown(&out, true);
    assert!(e2e_md.chars().count() <= MAX_UNIT_CHARS);
    assert!(e2e_md.contains("RowOne") && e2e_md.contains("RowTwo"));
    assert!(!e2e_md.contains("RowThree"));

    let full_output = glassbox_inspect::extract_output(
        pinned.path(),
        &glassbox_inspect::reports::ExtractOptions::default(),
    );
    assert_eq!(full_output.report.completeness, Completeness::Partial);
    assert_eq!(full_output.report.content.units[0].rows.len(), 3);
    let full_md = full_output.render_markdown_full(true, true);
    assert!(full_md.chars().count() <= MAX_UNIT_CHARS);
    assert!(!full_md.contains("RowThree"));

    // Tight caller --max-chars / --max-tokens budget clips rows, text, and Markdown identically.
    let tight_req = AnydocExtractRequest {
        source: &pinned,
        format: AssignedAnydocFormat::Xlsb,
        selection: NativeSelection::All,
        max_chars: 20,
        max_tokens: Some(2),
        encryption_status: EncryptionStatus::NotEncrypted,
    };
    let tight_out = extract_anydoc(&tight_req);
    assert_eq!(tight_out.completeness, Completeness::Partial);
    assert!(tight_out.truncated);
    assert_eq!(tight_out.units[0].rows.len(), 1);
    assert_eq!(tight_out.units[0].text.as_deref(), Some("Metric\tPayload"));
    let tight_md = render_outcome_markdown(&tight_out, false);
    assert!(tight_md.contains("| Metric | Payload |"));
    assert!(!tight_md.contains("RowOne"));
}

/// Verifies `AOE-07`: a binary `.doc` whose FIB declares `ccpText > MAX_DOC_DECLARED_CHARS`
/// stops cleanly before `anydoc::to_document` with `TerminalOutcome::ResourceCap` and
/// `anydoc_calls == 0`, while an ordinary `.doc` succeeds with `anydoc_calls == 1`.
///
/// Accepts no parameters. Constructs a minimal OLE2 `.doc` with `ccpText = 20_000_000`
/// and runs `extract_anydoc` alongside the corpus `legacy_word.doc`. Panics if the cap
/// fails to fire, `anydoc_calls != 0` on the capped `.doc`, or the ordinary `.doc` regresses.
#[test]
fn doc_pre_allocation_work_budget_stops_oversized_fib_with_zero_anydoc_calls() {
    let mut fib = vec![0u8; 128];
    fib[0..2].copy_from_slice(&0xA5ECu16.to_le_bytes()); // Word 97+ FIB magic
    fib[0x0A..0x0C].copy_from_slice(&0x0200u16.to_le_bytes()); // fWhichTblStm = 1Table
    fib[0x4C..0x50].copy_from_slice(&20_000_000u32.to_le_bytes()); // ccpText > 16M cap

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("WordDocument")
        .unwrap()
        .write_all(&fib)
        .unwrap();
    ole.create_stream("1Table")
        .unwrap()
        .write_all(&[0u8; 128])
        .unwrap();
    let doc_bytes = ole.into_inner().into_inner();

    let pinned = write_pinned_scratch("aoe07-doc-cap", "huge_fib.doc", &doc_bytes);
    let capped = extract_anydoc(&AnydocExtractRequest::new(
        &pinned,
        AssignedAnydocFormat::Doc,
    ));
    assert_eq!(
        capped.anydoc_calls, 0,
        "oversized FIB .doc must stop BEFORE calling anydoc"
    );
    assert!(capped.units.is_empty());
    assert_eq!(capped.completeness, Completeness::Partial);
    assert!(capped.truncated);
    assert!(
        matches!(
            capped.terminal,
            Some(TerminalOutcome::ResourceCap {
                code: "doc_work_budget_exceeded",
                ..
            })
        ),
        "expected doc_work_budget_exceeded ResourceCap, got {:?}",
        capped.terminal
    );

    // Ordinary corpus .doc succeeds with exact observed anydoc_calls == 1.
    let corpus = fixture_corpus_dir();
    let ok_doc = PinnedSource::open(&corpus.join("legacy_word.doc")).unwrap();
    let ok_out = extract_anydoc(&AnydocExtractRequest::new(
        &ok_doc,
        AssignedAnydocFormat::Doc,
    ));
    assert!(ok_out.terminal.is_none());
    assert!(!ok_out.units.is_empty());
    assert_eq!(ok_out.anydoc_calls, 1);
}

/// Verifies `AOE-13`: `anydoc_calls` reports exact observed runtime invocations rather than
/// correspondence estimates — `0` on encrypted, rejected, invalid-selection, and omitted-only
/// selections; exact count on successful conversions; and exact observed count alongside
/// `recovery_used == true` on single modern native recovery.
///
/// Accepts no parameters. Exercises EPUB omitted-only spine selection, XLS/XLSB omitted-only
/// tab selections, encrypted/rejected/invalid-range stops, multi-slide/multi-sheet conversions,
/// and modern native recovery. Panics on any call-count mismatch.
#[test]
fn observed_anydoc_calls_track_exact_runtime_invocations_across_paths() {
    let corpus = fixture_corpus_dir();

    // 1. Omitted-only selections execute ZERO anydoc::to_document calls.
    let epub = PinnedSource::open(&corpus.join("book_multi.epub")).unwrap();
    let epub_omitted = extract_anydoc(&AnydocExtractRequest {
        source: &epub,
        format: AssignedAnydocFormat::Epub,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 2 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(
        epub_omitted.anydoc_calls, 0,
        "omitted-only EPUB spine selection must observe 0 anydoc calls"
    );
    assert!(epub_omitted.units.is_empty());
    assert_eq!(epub_omitted.omissions.len(), 1);

    let xls_multi = PinnedSource::open(&corpus.join("workbook_multi.xls")).unwrap();
    let xls_omitted = extract_anydoc(&AnydocExtractRequest {
        source: &xls_multi,
        format: AssignedAnydocFormat::Xls,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 4 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(
        xls_omitted.anydoc_calls, 0,
        "selecting only hidden/chart/empty XLS sheets must observe 0 anydoc calls"
    );
    assert!(xls_omitted.units.is_empty());
    assert_eq!(xls_omitted.omissions.len(), 3);

    let xlsb_multi = PinnedSource::open(&corpus.join("workbook_multi.xlsb")).unwrap();
    let xlsb_omitted = extract_anydoc(&AnydocExtractRequest {
        source: &xlsb_multi,
        format: AssignedAnydocFormat::Xlsb,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 3 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(
        xlsb_omitted.anydoc_calls, 0,
        "selecting only hidden/empty XLSB sheets must observe 0 anydoc calls"
    );
    assert!(xlsb_omitted.units.is_empty());
    assert_eq!(xlsb_omitted.omissions.len(), 2);

    // 2. Rejected ZIP and invalid binary-deck selection execute ZERO anydoc calls.
    let dup_zip = PinnedSource::open(&corpus.join("rejected_duplicate.docx")).unwrap();
    let dup_out = extract_anydoc(&AnydocExtractRequest::new(
        &dup_zip,
        AssignedAnydocFormat::Docx,
    ));
    assert_eq!(dup_out.anydoc_calls, 0);

    let ppt = PinnedSource::open(&corpus.join("legacy_deck.ppt")).unwrap();
    let ppt_bad = extract_anydoc(&AnydocExtractRequest {
        source: &ppt,
        format: AssignedAnydocFormat::Ppt,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 3 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(ppt_bad.anydoc_calls, 0);

    // 3. Successful conversions report exact observed invocation counts.
    let xls_full = extract_anydoc(&AnydocExtractRequest::new(
        &xls_multi,
        AssignedAnydocFormat::Xls,
    ));
    assert_eq!(
        xls_full.anydoc_calls, 2,
        "workbook_multi.xls has exactly 2 visible non-empty sheets"
    );

    let xlsb_full = extract_anydoc(&AnydocExtractRequest::new(
        &xlsb_multi,
        AssignedAnydocFormat::Xlsb,
    ));
    assert_eq!(
        xlsb_full.anydoc_calls, 2,
        "workbook_multi.xlsb has exactly 2 visible non-empty sheets"
    );

    let pptx = PinnedSource::open(&corpus.join("deck_modern.pptx")).unwrap();
    let pptx_subset = extract_anydoc(&AnydocExtractRequest {
        source: &pptx,
        format: AssignedAnydocFormat::Pptx,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 2, end: 3 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(
        pptx_subset.anydoc_calls, 2,
        "2 selected slides execute exactly 2 isolated anydoc calls"
    );

    let ppt_ok = extract_anydoc(&AnydocExtractRequest::new(&ppt, AssignedAnydocFormat::Ppt));
    assert_eq!(ppt_ok.anydoc_calls, 1);

    // 4. Single modern recovery reports exact observed anydoc calls plus recovery_used == true.
    let ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;
    let partial_doc_xml = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Unit one</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p/></w:tc></w:tr></w:tbl><w:p><w:r><w:t>Unit three</w:t></w:r></w:p></w:body></w:document>"#;
    let partial_bytes = make_zip(&[
        ("[Content_Types].xml", ct, false),
        ("_rels/.rels", root_rels, false),
        ("word/document.xml", partial_doc_xml, false),
    ]);
    let partial_pinned =
        write_pinned_scratch("aoe13-recovery", "partial_calls.docx", &partial_bytes);
    let partial_out = extract_anydoc(&AnydocExtractRequest::new(
        &partial_pinned,
        AssignedAnydocFormat::Docx,
    ));
    assert!(partial_out.recovery_used);
    assert_eq!(partial_out.units.len(), 3);
    assert!(
        partial_out.anydoc_calls >= 1 && partial_out.anydoc_calls <= 4,
        "expected observed anydoc attempts (whole-model + isolated) before single recovery, got {}",
        partial_out.anydoc_calls
    );
}

/// Packs one BIFF8 record (`rec_type`, `u16` length, `body`) for synthetic `.xls` bridge tests.
///
/// Accepts record identifier and payload bytes. Returns concatenated BIFF record bytes.
fn rich_biff_rec(rec_type: u16, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&rec_type.to_le_bytes());
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// Packs one BIFF8 `COLINFO` (`0x007D`) record marking columns `[first, last]` hidden or visible.
///
/// Accepts inclusive 0-based column bounds and hidden flag. Returns encoded BIFF record bytes.
fn rich_biff_colinfo(first: u16, last: u16, hidden: bool) -> Vec<u8> {
    let mut body = [0u8; 12];
    body[0..2].copy_from_slice(&first.to_le_bytes());
    body[2..4].copy_from_slice(&last.to_le_bytes());
    let flags: u16 = if hidden { 0x0001 } else { 0x0000 };
    body[8..10].copy_from_slice(&flags.to_le_bytes());
    rich_biff_rec(0x007D, &body)
}

/// Packs one BIFF8 `ROW` (`0x0208`) record marking `row` hidden (`0x20`) or visible.
///
/// Accepts 0-based row index and hidden flag. Returns encoded BIFF record bytes.
fn rich_biff_row_rec(row: u16, hidden: bool) -> Vec<u8> {
    let mut body = [0u8; 16];
    body[0..2].copy_from_slice(&row.to_le_bytes());
    if hidden {
        body[12] = 0x20;
    }
    rich_biff_rec(0x0208, &body)
}

/// Packs one BIFF8 `LABELSST` (`0x00FD`) cell record at `(row, col)` referencing `isst`.
///
/// Accepts 0-based coordinates and SST index. Returns encoded BIFF record bytes.
fn rich_biff_labelsst(row: u16, col: u16, isst: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(10);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&isst.to_le_bytes());
    rich_biff_rec(0x00FD, &body)
}

/// Packs one BIFF8 `MULRK` (`0x00BD`) record for `row` starting at `col_first` with integer RK values.
///
/// Accepts 0-based row, starting column, and integer values. Returns encoded BIFF record bytes.
fn rich_biff_mulrk(row: u16, col_first: u16, values: &[i32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(6 + values.len() * 6);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col_first.to_le_bytes());
    for &v in values {
        body.extend_from_slice(&0u16.to_le_bytes());
        let rk = ((v as u32) << 2) | 0x02;
        body.extend_from_slice(&rk.to_le_bytes());
    }
    let col_last = col_first + values.len().saturating_sub(1) as u16;
    body.extend_from_slice(&col_last.to_le_bytes());
    rich_biff_rec(0x00BD, &body)
}

/// Wraps a BIFF8 worksheet record sequence with a valid worksheet `BOF` and closing `EOF`.
///
/// Accepts ordered BIFF record slices. Returns a complete BIFF8 worksheet substream.
fn rich_wrap_biff_worksheet(body_records: &[Vec<u8>]) -> Vec<u8> {
    let mut blob = Vec::new();
    let mut bof = [0u8; 16];
    bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes());
    blob.extend(rich_biff_rec(0x0809, &bof));
    for rec in body_records {
        blob.extend_from_slice(rec);
    }
    blob.extend(rich_biff_rec(0x000A, &[]));
    blob
}

/// Builds a synthetic BIFF8 `.xls` OLE2 container from raw worksheet substreams and an SST table.
///
/// Accepts `(sheet_name, state, substream_bytes)` specs and shared strings. Returns OLE2 bytes
/// readable by both `legacy_office` and `anydoc`. Panics only on in-memory CFB errors.
fn rich_build_xls_from_raw_sheets(sheets: &[(&str, u8, Vec<u8>)], sst: &[&str]) -> Vec<u8> {
    let mut sst_records: Vec<Vec<u8>> = Vec::new();
    if !sst.is_empty() {
        let mut chunk = Vec::new();
        let total = sst.len() as u32;
        chunk.extend_from_slice(&total.to_le_bytes());
        chunk.extend_from_slice(&total.to_le_bytes());
        let mut rec_type = 0x00FCu16;
        for s in sst {
            let raw = s.as_bytes();
            let mut item = Vec::with_capacity(3 + raw.len());
            item.extend_from_slice(&(raw.len() as u16).to_le_bytes());
            item.push(0);
            item.extend_from_slice(raw);
            if chunk.len() + item.len() > 8000 && !chunk.is_empty() {
                sst_records.push(rich_biff_rec(rec_type, &chunk));
                chunk.clear();
                rec_type = 0x003C;
            }
            chunk.extend_from_slice(&item);
        }
        if !chunk.is_empty() {
            sst_records.push(rich_biff_rec(rec_type, &chunk));
        }
    }

    let mut wb_bof = [0u8; 16];
    wb_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    wb_bof[2..4].copy_from_slice(&0x0005u16.to_le_bytes());
    let prefix = [
        rich_biff_rec(0x0809, &wb_bof),
        rich_biff_rec(0x0042, &1252u16.to_le_bytes()),
    ];
    let pack_bs = |offset: u32, name: &str, state: u8| -> Vec<u8> {
        let raw = name.as_bytes();
        let mut body = Vec::with_capacity(8 + raw.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(state & 0x03);
        body.push(0x00);
        body.push(raw.len() as u8);
        body.push(0);
        body.extend_from_slice(raw);
        rich_biff_rec(0x0085, &body)
    };
    let bs_len: usize = sheets.iter().map(|(n, s, _)| pack_bs(0, n, *s).len()).sum();
    let eof_rec = rich_biff_rec(0x000A, &[]);
    let globals_len: usize = prefix.iter().map(Vec::len).sum::<usize>()
        + bs_len
        + sst_records.iter().map(Vec::len).sum::<usize>()
        + eof_rec.len();

    let mut stream = Vec::new();
    for rec in &prefix {
        stream.extend_from_slice(rec);
    }
    let mut cursor = globals_len as u32;
    for (name, state, blob) in sheets {
        stream.extend_from_slice(&pack_bs(cursor, name, *state));
        cursor += blob.len() as u32;
    }
    for rec in &sst_records {
        stream.extend_from_slice(rec);
    }
    stream.extend_from_slice(&eof_rec);
    for (_, _, blob) in sheets {
        stream.extend_from_slice(blob);
    }

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("Workbook")
        .unwrap()
        .write_all(&stream)
        .unwrap();
    ole.into_inner().into_inner()
}

/// Packs one MS-XLSB `BrtColInfo` (`60`) record marking columns `[first, last]` hidden or visible.
///
/// Accepts inclusive 0-based column bounds and hidden flag. Returns encoded XLSB record bytes.
fn rich_xlsb_col_info(first: u32, last: u32, hidden: bool) -> Vec<u8> {
    let mut p = Vec::with_capacity(18);
    p.extend_from_slice(&first.to_le_bytes());
    p.extend_from_slice(&last.to_le_bytes());
    p.extend_from_slice(&[0u8; 8]);
    p.extend_from_slice(&u16::from(hidden).to_le_bytes());
    encode_xlsb_record(60, &p)
}

/// Packs one MS-XLSB `BrtRowHdr` (`0`) record marking row `rw` hidden (`0x10`) or visible.
///
/// Accepts 0-based row index and hidden flag. Returns encoded XLSB record bytes.
fn rich_xlsb_row_hdr(rw: u32, hidden: bool) -> Vec<u8> {
    let mut p = rw.to_le_bytes().to_vec();
    p.extend_from_slice(&[0u8; 7]);
    p.push(if hidden { 0x10 } else { 0x00 });
    p.extend_from_slice(&[0u8; 5]);
    encode_xlsb_record(0, &p)
}

/// Packs one MS-XLSB `BrtCellSt` (`6`) inline-string cell record at column `col`.
///
/// Accepts 0-based column index and cell value. Returns encoded XLSB record bytes.
fn rich_xlsb_cell_st(col: u32, value: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend(encode_xlsb_wstr(value));
    encode_xlsb_record(6, &p)
}

/// Packs one MS-XLSB `BrtCellRk` (`2`) integer RK cell record at column `col`.
///
/// Accepts 0-based column index and signed 30-bit integer value. Returns encoded XLSB record bytes.
fn rich_xlsb_cell_rk(col: u32, value: i32) -> Vec<u8> {
    let mut p = Vec::with_capacity(12);
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    let rk = ((value as u32) << 2) | 0x02;
    p.extend_from_slice(&rk.to_le_bytes());
    encode_xlsb_record(2, &p)
}

/// Builds a multi-sheet synthetic `.xlsb` OPC ZIP package from raw BIFF12 worksheet streams.
///
/// Accepts `(sheet_name, state, sheet_bytes)` specs. Returns valid `.xlsb` ZIP bytes.
fn rich_build_xlsb_from_raw_sheets(sheets: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(encode_xlsb_wstr(""));
    wb_recs.extend(encode_xlsb_record(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, state, body)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut p = Vec::new();
        p.extend_from_slice(&state.to_le_bytes());
        p.extend_from_slice(&(num as u32).to_le_bytes());
        p.extend(encode_xlsb_wstr(&rid));
        p.extend(encode_xlsb_wstr(name));
        wb_recs.extend(encode_xlsb_record(156, &p));
        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));
        owned.push((format!("xl/worksheets/sheet{num}.bin"), body.clone()));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut all: Vec<(String, Vec<u8>)> = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    all.extend(owned);
    let borrowed: Vec<(&str, &[u8], bool)> = all
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice(), false))
        .collect();
    make_zip(&borrowed)
}

/// Verifies `AOE-04R` through `extract_anydoc`: XLS and XLSB worksheets where 7 leading rows
/// have values ONLY in a hidden column and row 8 carries visible `"Inventory"` complete as
/// `Completeness::Exact` with `"Inventory"` extracted (never empty).
///
/// Accepts no parameters. Exercises pinned XLS and XLSB inputs through `extract_anydoc`.
/// Panics if hidden-column-only rows exhaust preview quotas or omit `"Inventory"`.
#[test]
fn aoe_04r_extract_anydoc_xls_and_xlsb_hidden_column_rows_extract_inventory() {
    // 1. XLS: col 0 hidden; rows 0..7 have values only in col 0; row 7 (8th row) has visible "Inventory" in col 1.
    let mut xls_recs = vec![rich_biff_colinfo(0, 0, true)];
    for r in 0..7u16 {
        xls_recs.push(rich_biff_labelsst(r, 0, 0));
    }
    xls_recs.push(rich_biff_labelsst(7, 0, 0));
    xls_recs.push(rich_biff_labelsst(7, 1, 1));
    let xls_bytes = rich_build_xls_from_raw_sheets(
        &[("Inventory", 0, rich_wrap_biff_worksheet(&xls_recs))],
        &["HiddenId", "Inventory"],
    );
    let pinned_xls = write_pinned_scratch("aoe04r-xls", "hidden_col_7.xls", &xls_bytes);
    let xls_out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_xls,
        AssignedAnydocFormat::Xls,
    ));
    assert!(xls_out.terminal.is_none(), "xls: {:?}", xls_out.terminal);
    assert_eq!(xls_out.completeness, Completeness::Exact);
    assert!(!xls_out.truncated);
    assert!(xls_out.omissions.is_empty());
    assert_eq!(xls_out.anydoc_calls, 1);
    assert_eq!(xls_out.units.len(), 1);
    assert_eq!(xls_out.units[0].label.as_deref(), Some("Inventory"));
    assert_eq!(xls_out.units[0].text.as_deref(), Some("Inventory"));
    assert_eq!(xls_out.units[0].rows.len(), 1);
    assert_eq!(xls_out.units[0].rows[0].values, vec!["Inventory"]);

    // 2. XLSB: col 0 hidden; rows 0..7 have values only in col 0; row 7 (8th row) has visible "Inventory" in col 1.
    let mut xlsb_recs = rich_xlsb_col_info(0, 0, true);
    for r in 0..7u32 {
        xlsb_recs.extend(rich_xlsb_row_hdr(r, false));
        xlsb_recs.extend(rich_xlsb_cell_st(0, "HiddenId"));
    }
    xlsb_recs.extend(rich_xlsb_row_hdr(7, false));
    xlsb_recs.extend(rich_xlsb_cell_st(0, "HiddenId"));
    xlsb_recs.extend(rich_xlsb_cell_st(1, "Inventory"));
    let xlsb_bytes = rich_build_xlsb_from_raw_sheets(&[("Inventory", 0, xlsb_recs)]);
    let pinned_xlsb = write_pinned_scratch("aoe04r-xlsb", "hidden_col_7.xlsb", &xlsb_bytes);
    let xlsb_out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_xlsb,
        AssignedAnydocFormat::Xlsb,
    ));
    assert!(xlsb_out.terminal.is_none(), "xlsb: {:?}", xlsb_out.terminal);
    assert_eq!(xlsb_out.completeness, Completeness::Exact);
    assert!(!xlsb_out.truncated);
    assert!(xlsb_out.omissions.is_empty());
    assert_eq!(xlsb_out.anydoc_calls, 1);
    assert_eq!(xlsb_out.units.len(), 1);
    assert_eq!(xlsb_out.units[0].label.as_deref(), Some("Inventory"));
    assert_eq!(xlsb_out.units[0].text.as_deref(), Some("Inventory"));
    assert_eq!(xlsb_out.units[0].rows.len(), 1);
    assert_eq!(xlsb_out.units[0].rows[0].values, vec!["Inventory"]);
}

/// Verifies `AOE-07R` and `AOE-13R` through `extract_anydoc`:
/// 1. 2-sheet XLS and XLSB where Sheet 1 (`Summary`) succeeds and Sheet 2 exceeds 262,144 cells:
///    selecting Sheet 1 alone completes `Exact` with `anydoc_calls == 1`; whole-workbook extraction
///    preserves Sheet 1 (`units.len() == 1`), reports `Completeness::Partial`, surfaces BOTH
///    `legacy_workbook_cell_cap` and `sheet_resource_cap_omitted` in `diagnostics`, sets
///    `terminal == Some(ResourceCap { code: "legacy_workbook_cell_cap", .. })`, and reports exact
///    `anydoc_calls == 1`.
/// 2. Pre-conversion malformed/corrupt container failures report exact `anydoc_calls == 0`.
/// 3. Tight `max_chars` / `max_tokens` across multi-sheet XLS and XLSB stop before materializing
///    later sheets (`anydoc_calls == 1`) and never emit empty trailing units.
///
/// Accepts no parameters. Panics if verified earlier sheets are dropped, call counts drift,
/// cap diagnostics are lost, or empty trailing units appear.
#[test]
fn aoe_07r_and_aoe_13r_extract_anydoc_later_sheet_cap_exact_calls_and_budget_stop() {
    // --- 1. 2-sheet XLS: Sheet 1 "Summary" valid, Sheet 2 > 262,144 cells ---
    let xls_summary = rich_wrap_biff_worksheet(&[rich_biff_labelsst(0, 0, 0)]);
    let mut xls_bomb_recs = Vec::with_capacity(2_700);
    let mulrk_vals = vec![1i32; 200];
    for r in 0u16..1_350 {
        xls_bomb_recs.push(rich_biff_row_rec(r, true));
        xls_bomb_recs.push(rich_biff_mulrk(r, 0, &mulrk_vals));
    }
    let xls_bomb = rich_wrap_biff_worksheet(&xls_bomb_recs);
    let two_sheet_xls = rich_build_xls_from_raw_sheets(
        &[("Summary", 0, xls_summary), ("Archive Grid", 0, xls_bomb)],
        &["Verified summary"],
    );
    let pinned_xls = write_pinned_scratch("aoe07r-xls", "later_cap.xls", &two_sheet_xls);

    // Sheet 1 alone -> Exact, Summary present, anydoc_calls == 1.
    let xls_sel1 = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_xls,
        format: AssignedAnydocFormat::Xls,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 1, end: 1 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert!(xls_sel1.terminal.is_none());
    assert_eq!(xls_sel1.completeness, Completeness::Exact);
    assert_eq!(xls_sel1.anydoc_calls, 1);
    assert_eq!(xls_sel1.units.len(), 1);
    assert_eq!(xls_sel1.units[0].label.as_deref(), Some("Summary"));
    assert_eq!(xls_sel1.units[0].text.as_deref(), Some("Verified summary"));

    // Whole workbook -> Partial, Sheet 1 preserved, both diagnostics present, exact anydoc_calls == 1.
    let xls_all = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_xls,
        AssignedAnydocFormat::Xls,
    ));
    assert_eq!(xls_all.completeness, Completeness::Partial);
    assert!(xls_all.truncated);
    assert_eq!(xls_all.anydoc_calls, 1);
    assert_eq!(xls_all.units.len(), 1);
    assert_eq!(xls_all.units[0].unit_index, 1);
    assert_eq!(xls_all.units[0].label.as_deref(), Some("Summary"));
    assert_eq!(xls_all.units[0].text.as_deref(), Some("Verified summary"));
    assert!(matches!(
        xls_all.terminal,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_cell_cap",
            ..
        })
    ));
    assert!(
        xls_all
            .diagnostics
            .iter()
            .any(|d| d.code == "legacy_workbook_cell_cap" && d.unit_index == Some(2)),
        "diagnostics={:?}",
        xls_all.diagnostics
    );
    assert!(
        xls_all
            .diagnostics
            .iter()
            .any(|d| d.code == "sheet_resource_cap_omitted" && d.unit_index == Some(2)),
        "diagnostics={:?}",
        xls_all.diagnostics
    );

    // --- 2. 2-sheet XLSB: Sheet 1 "Summary" valid, Sheet 2 > 262,144 cells ---
    let mut xlsb_summary = rich_xlsb_row_hdr(0, false);
    xlsb_summary.extend(rich_xlsb_cell_st(0, "Verified summary"));
    let mut xlsb_bomb = Vec::new();
    for r in 0u32..27 {
        xlsb_bomb.extend(rich_xlsb_row_hdr(r, true));
        for c in 0u32..10_000 {
            xlsb_bomb.extend(rich_xlsb_cell_rk(c, 1));
        }
    }
    let two_sheet_xlsb = rich_build_xlsb_from_raw_sheets(&[
        ("Summary", 0, xlsb_summary),
        ("Archive Grid", 0, xlsb_bomb),
    ]);
    let pinned_xlsb = write_pinned_scratch("aoe07r-xlsb", "later_cap.xlsb", &two_sheet_xlsb);

    let xlsb_sel1 = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_xlsb,
        format: AssignedAnydocFormat::Xlsb,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 1, end: 1 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert!(xlsb_sel1.terminal.is_none());
    assert_eq!(xlsb_sel1.completeness, Completeness::Exact);
    assert_eq!(xlsb_sel1.anydoc_calls, 1);
    assert_eq!(xlsb_sel1.units.len(), 1);
    assert_eq!(xlsb_sel1.units[0].label.as_deref(), Some("Summary"));
    assert_eq!(xlsb_sel1.units[0].text.as_deref(), Some("Verified summary"));

    let xlsb_all = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_xlsb,
        AssignedAnydocFormat::Xlsb,
    ));
    assert_eq!(xlsb_all.completeness, Completeness::Partial);
    assert!(xlsb_all.truncated);
    assert_eq!(xlsb_all.anydoc_calls, 1);
    assert_eq!(xlsb_all.units.len(), 1);
    assert_eq!(xlsb_all.units[0].unit_index, 1);
    assert_eq!(xlsb_all.units[0].label.as_deref(), Some("Summary"));
    assert_eq!(xlsb_all.units[0].text.as_deref(), Some("Verified summary"));
    assert!(matches!(
        xlsb_all.terminal,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_cell_cap",
            ..
        })
    ));
    assert!(
        xlsb_all
            .diagnostics
            .iter()
            .any(|d| d.code == "legacy_workbook_cell_cap" && d.unit_index == Some(2)),
        "diagnostics={:?}",
        xlsb_all.diagnostics
    );
    assert!(
        xlsb_all
            .diagnostics
            .iter()
            .any(|d| d.code == "sheet_resource_cap_omitted" && d.unit_index == Some(2)),
        "diagnostics={:?}",
        xlsb_all.diagnostics
    );

    // --- 3. Pre-conversion malformed containers report exact anydoc_calls == 0 ---
    let bad_xls = write_pinned_scratch("aoe13r-bad-xls", "corrupt.xls", b"not an ole2 file");
    let bad_xls_out = extract_anydoc(&AnydocExtractRequest::new(
        &bad_xls,
        AssignedAnydocFormat::Xls,
    ));
    assert_eq!(bad_xls_out.anydoc_calls, 0);
    assert!(bad_xls_out.units.is_empty());
    assert!(bad_xls_out.terminal.is_some());

    let bad_xlsb = write_pinned_scratch("aoe13r-bad-xlsb", "corrupt.xlsb", b"not a zip file");
    let bad_xlsb_out = extract_anydoc(&AnydocExtractRequest::new(
        &bad_xlsb,
        AssignedAnydocFormat::Xlsb,
    ));
    assert_eq!(bad_xlsb_out.anydoc_calls, 0);
    assert!(bad_xlsb_out.units.is_empty());
    assert!(bad_xlsb_out.terminal.is_some());

    // --- 4. Tight max_chars / max_tokens across multi-sheet XLS/XLSB stop early with 0 empty units ---
    let xls_s1 =
        rich_wrap_biff_worksheet(&[rich_biff_labelsst(0, 0, 0), rich_biff_labelsst(0, 1, 1)]);
    let xls_s2 =
        rich_wrap_biff_worksheet(&[rich_biff_labelsst(0, 0, 2), rich_biff_labelsst(0, 1, 3)]);
    let xls_s3 =
        rich_wrap_biff_worksheet(&[rich_biff_labelsst(0, 0, 4), rich_biff_labelsst(0, 1, 5)]);
    let multi_xls = rich_build_xls_from_raw_sheets(
        &[
            ("First", 0, xls_s1),
            ("Second", 0, xls_s2),
            ("Third", 0, xls_s3),
        ],
        &[
            "AlphaHeader",
            "BetaHeader",
            "GammaData",
            "DeltaData",
            "EpsilonData",
            "ZetaData",
        ],
    );
    let pinned_multi_xls = write_pinned_scratch("aoe13r-budget-xls", "multi.xls", &multi_xls);
    let xls_budget_out = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_multi_xls,
        format: AssignedAnydocFormat::Xls,
        selection: NativeSelection::All,
        max_chars: 12,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(
        xls_budget_out.anydoc_calls, 1,
        "tight max_chars must stop before materializing later XLS sheets"
    );
    assert_eq!(xls_budget_out.completeness, Completeness::Partial);
    assert!(xls_budget_out.truncated);
    assert_eq!(xls_budget_out.units.len(), 1, "no empty trailing XLS units");
    assert!(!xls_budget_out.units[0].rows.is_empty());
    assert_eq!(xls_budget_out.omissions.len(), 2);
    assert!(
        xls_budget_out
            .omissions
            .iter()
            .all(|o| o.code == "sheet_budget_exhausted_omitted")
    );

    let mut xlsb_s1 = rich_xlsb_row_hdr(0, false);
    xlsb_s1.extend(rich_xlsb_cell_st(0, "One Two"));
    let mut xlsb_s2 = rich_xlsb_row_hdr(0, false);
    xlsb_s2.extend(rich_xlsb_cell_st(0, "Three Four"));
    let mut xlsb_s3 = rich_xlsb_row_hdr(0, false);
    xlsb_s3.extend(rich_xlsb_cell_st(0, "Five Six"));
    let multi_xlsb = rich_build_xlsb_from_raw_sheets(&[
        ("First", 0, xlsb_s1),
        ("Second", 0, xlsb_s2),
        ("Third", 0, xlsb_s3),
    ]);
    let pinned_multi_xlsb = write_pinned_scratch("aoe13r-budget-xlsb", "multi.xlsb", &multi_xlsb);
    let xlsb_budget_out = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_multi_xlsb,
        format: AssignedAnydocFormat::Xlsb,
        selection: NativeSelection::All,
        max_chars: 64 << 20,
        max_tokens: Some(2),
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(
        xlsb_budget_out.anydoc_calls, 1,
        "tight max_tokens must stop before materializing later XLSB sheets"
    );
    assert_eq!(xlsb_budget_out.completeness, Completeness::Partial);
    assert!(xlsb_budget_out.truncated);
    assert_eq!(
        xlsb_budget_out.units.len(),
        1,
        "no empty trailing XLSB units"
    );
    assert!(!xlsb_budget_out.units[0].rows.is_empty());
    assert_eq!(xlsb_budget_out.omissions.len(), 2);
    assert!(
        xlsb_budget_out
            .omissions
            .iter()
            .all(|o| o.code == "sheet_budget_exhausted_omitted")
    );
}

/// Verifies `AOE-03`/`AOE-03R` through `extract_anydoc` and `render_markdown_with_companion`:
/// 1. `word_rich.docx` has `available == 14`, `--pages 4-4` selects `unit_index == 4`
///    (`"Nested ordered child item"`, NOT `"Quoted compliance statement."`), and full render
///    preserves `- [x] Checked top-level item\n  1. Nested ordered child item`.
/// 2. An in-list explicit `<w:br w:type="page"/>` DOCX produces neither `- Continuation` nor
///    a detached top-level `\n1. Nested ordered child item`.
///
/// Accepts no parameters. Panics if list-unit ordinals collapse, nested indentation flattens,
/// or an in-list page break emits a spurious bullet on the continuation paragraph.
#[test]
fn aoe_03r_extract_anydoc_word_rich_list_ordinals_and_in_list_page_break() {
    let corpus = fixture_corpus_dir();
    let pinned = PinnedSource::open(&corpus.join("word_rich.docx")).unwrap();

    // 1. Full word_rich.docx: available == 14 and nested list hierarchy preserved.
    let full = extract_anydoc(&AnydocExtractRequest::new(
        &pinned,
        AssignedAnydocFormat::Docx,
    ));
    assert_eq!(full.available.value, Some(14));
    assert_eq!(full.units.len(), 14);
    let full_md = render_outcome_markdown(&full, true);
    assert!(
        full_md.contains("- [x] Checked top-level item\n  1. Nested ordered child item"),
        "expected indented nested ordered child directly under checked parent:\n{full_md}"
    );
    assert!(
        !full_md.contains("\n1. Nested ordered child item"),
        "nested child must never flatten to top level:\n{full_md}"
    );

    // 2. --pages 4-4 selects exact unit_index == 4 ("Nested ordered child item").
    let unit4 = extract_anydoc(&AnydocExtractRequest {
        source: &pinned,
        format: AssignedAnydocFormat::Docx,
        selection: NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 4, end: 4 }],
        },
        max_chars: 64 << 20,
        max_tokens: None,
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert_eq!(unit4.available.value, Some(14));
    assert_eq!(unit4.units.len(), 1);
    assert_eq!(unit4.units[0].unit_index, 4);
    assert_eq!(
        unit4.units[0].text.as_deref(),
        Some("Nested ordered child item")
    );
    assert_ne!(
        unit4.units[0].text.as_deref(),
        Some("Quoted compliance statement.")
    );

    // 3. Synthetic DOCX with explicit <w:br w:type="page"/> INSIDE a checked list item parent.
    let ct = br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/></Types>"#;
    let root_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;
    let doc_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/></Relationships>"#;
    let numbering = br#"<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="-"/></w:lvl><w:lvl w:ilvl="1"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%2."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>"#;
    let doc_xml = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Title paragraph</w:t></w:r></w:p><w:p><w:r><w:t>Intro paragraph</w:t></w:r></w:p><w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>[x] Checked top-level item</w:t><w:br w:type="page"/><w:t>Continuation of checked item</w:t></w:r></w:p><w:p><w:pPr><w:numPr><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>Nested ordered child item</w:t></w:r></w:p></w:body></w:document>"#;

    let in_list_bytes = make_zip(&[
        ("[Content_Types].xml", ct, false),
        ("_rels/.rels", root_rels, false),
        ("word/_rels/document.xml.rels", doc_rels, false),
        ("word/numbering.xml", numbering, false),
        ("word/document.xml", doc_xml, false),
    ]);
    let pinned_in_list =
        write_pinned_scratch("aoe03r-in-list", "in_list_break.docx", &in_list_bytes);
    let in_list_out = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_in_list,
        AssignedAnydocFormat::Docx,
    ));
    assert!(in_list_out.terminal.is_none());
    assert_eq!(in_list_out.completeness, Completeness::Exact);
    assert_eq!(in_list_out.available.value, Some(6));
    let in_list_md = render_outcome_markdown(&in_list_out, true);
    assert!(
        in_list_md.contains("- [x] Checked top-level item"),
        "in_list_md={in_list_md}"
    );
    assert!(
        in_list_md.contains("<!-- bodymatter:v1 <page-break number=\"1\"/> -->"),
        "in_list_md={in_list_md}"
    );
    assert!(
        in_list_md.contains("  Continuation of checked item"),
        "continuation paragraph must stay indented without a bullet:\n{in_list_md}"
    );
    assert!(
        !in_list_md.contains("- Continuation"),
        "continuation paragraph must NOT emit a spurious bullet:\n{in_list_md}"
    );
    assert!(
        in_list_md.contains("  1. Nested ordered child item"),
        "nested ordered child must stay indented after in-list page break:\n{in_list_md}"
    );
    assert!(
        !in_list_md.contains("\n1. Nested ordered child item"),
        "nested ordered child must NOT detach to top level:\n{in_list_md}"
    );
}

/// Builds a deflate-compressed synthetic `.xlsb` OPC ZIP from raw worksheet streams with an
/// optional `xl/styles.bin` part.
///
/// Accepts ordered `(sheet_name, state, sheet_bytes)` tuples and optional `styles.bin` bytes.
/// Returns valid `.xlsb` ZIP bytes. Panics on ZIP serialization failure.
fn rich_build_xlsb_with_styles(sheets: &[(&str, u32, Vec<u8>)], styles: Option<&[u8]>) -> Vec<u8> {
    const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
    const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
    const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(encode_xlsb_wstr(""));
    wb_recs.extend(encode_xlsb_record(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, state, body)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut p = Vec::new();
        p.extend_from_slice(&state.to_le_bytes());
        p.extend_from_slice(&(num as u32).to_le_bytes());
        p.extend(encode_xlsb_wstr(&rid));
        p.extend(encode_xlsb_wstr(name));
        wb_recs.extend(encode_xlsb_record(156, &p));
        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));
        owned.push((format!("xl/worksheets/sheet{num}.bin"), body.clone()));
    }
    if let Some(st) = styles {
        rels.push_str(&format!(
            r#"<Relationship Id="rId90" Type="{NS_R}/styles" Target="styles.bin"/>"#
        ));
        owned.push(("xl/styles.bin".to_owned(), st.to_vec()));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut all: Vec<(String, Vec<u8>)> = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    all.extend(owned);
    let borrowed: Vec<(&str, &[u8], bool)> = all
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice(), false))
        .collect();
    make_zip(&borrowed)
}

/// Verifies `AOE-20` and `AOE-21` through `extract_anydoc`:
/// 1. When Sheet 1 hits `MAX_UNIT_CHARS` (65,536) with only 2 tokens under `max_tokens: Some(100)`,
///    `extract_legacy_workbook` retains BOTH Sheet 1 and Sheet 2 (`Summary`) with zero
///    `sheet_budget_exhausted_omitted` omissions or diagnostics and `anydoc_calls == 2`.
/// 2. When a 10-sheet XLSB with a 7.8 MB `styles.bin` hits `legacy_workbook_isolation_cap` at
///    Sheet 9, `extract_anydoc` preserves Sheets 1..=8, returns `Completeness::Partial`, sets
///    `terminal == Some(ResourceCap { code: "legacy_workbook_isolation_cap", .. })`, emits both
///    `legacy_workbook_isolation_cap` and `sheet_resource_cap_omitted` diagnostics at unit 9,
///    and reports exact `anydoc_calls == 8`.
/// 3. Oversized `styles.bin` (> 8 MiB) preserves typed `TerminalOutcome::ResourceCap` with
///    `anydoc_calls == 0` (never downgraded to `LegacyFailure`).
///
/// Accepts no parameters. Panics if Sheet 2 is dropped, earlier sheets vanish on cap, or typed
/// `ResourceCap` outcomes degrade.
#[test]
fn aoe_20_and_aoe_21_extract_anydoc_per_unit_cap_and_isolation_cap() {
    // --- 1. AOE-20: Sheet 1 hits MAX_UNIT_CHARS with 2 tokens under max_tokens = Some(100) ---
    let huge_a = "A".repeat(32_768);
    let huge_b = "B".repeat(32_770);
    let mut sh1 = rich_xlsb_row_hdr(0, false);
    sh1.extend(rich_xlsb_cell_st(0, &huge_a));
    sh1.extend(rich_xlsb_cell_st(1, &huge_b));
    let mut sh2 = rich_xlsb_row_hdr(0, false);
    sh2.extend(rich_xlsb_cell_st(0, "Verified summary"));
    let aoe20_bytes = rich_build_xlsb_with_styles(&[("Giant", 0, sh1), ("Summary", 0, sh2)], None);
    let pinned_20 = write_pinned_scratch("aoe20-xlsb", "giant_and_summary.xlsb", &aoe20_bytes);
    let out_20 = extract_anydoc(&AnydocExtractRequest {
        source: &pinned_20,
        format: AssignedAnydocFormat::Xlsb,
        selection: NativeSelection::All,
        max_chars: 64 << 20,
        max_tokens: Some(100),
        encryption_status: EncryptionStatus::NotEncrypted,
    });
    assert!(out_20.terminal.is_none(), "terminal={:?}", out_20.terminal);
    assert_eq!(out_20.anydoc_calls, 2);
    assert_eq!(out_20.units.len(), 2, "both sheets must be retained");
    assert_eq!(out_20.units[0].label.as_deref(), Some("Giant"));
    assert_eq!(out_20.units[0].completeness, Completeness::Partial);
    assert_eq!(out_20.units[1].label.as_deref(), Some("Summary"));
    assert_eq!(out_20.units[1].text.as_deref(), Some("Verified summary"));
    assert_eq!(out_20.units[1].completeness, Completeness::Exact);
    assert!(
        out_20.omissions.is_empty(),
        "omissions={:?}",
        out_20.omissions
    );
    assert!(
        !out_20
            .diagnostics
            .iter()
            .any(|d| d.code == "sheet_budget_exhausted_omitted"),
        "must not emit false sheet_budget_exhausted_omitted: {:?}",
        out_20.diagnostics
    );

    // --- 2. AOE-21: Cumulative 64 MiB isolation copy cap preserves verified earlier sheets ---
    let big_styles_payload = vec![0u8; 7_800_000];
    let big_styles_bin = encode_xlsb_record(0x0001, &big_styles_payload);
    let mut ten_sheets: Vec<(String, u32, Vec<u8>)> = Vec::with_capacity(10);
    for idx in 1..=10 {
        let mut sh = rich_xlsb_row_hdr(0, false);
        sh.extend(rich_xlsb_cell_st(0, &format!("Sheet{idx}Val")));
        ten_sheets.push((format!("S{idx}"), 0, sh));
    }
    let ten_refs: Vec<(&str, u32, Vec<u8>)> = ten_sheets
        .iter()
        .map(|(n, s, b)| (n.as_str(), *s, b.clone()))
        .collect();
    let iso_bytes = rich_build_xlsb_with_styles(&ten_refs, Some(&big_styles_bin));
    let pinned_iso = write_pinned_scratch("aoe21-iso", "isolation_cap.xlsb", &iso_bytes);
    let out_iso = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_iso,
        AssignedAnydocFormat::Xlsb,
    ));
    assert_eq!(out_iso.completeness, Completeness::Partial);
    assert!(out_iso.truncated);
    assert_eq!(out_iso.anydoc_calls, 8);
    assert_eq!(out_iso.units.len(), 8);
    assert_eq!(out_iso.units[0].label.as_deref(), Some("S1"));
    assert_eq!(out_iso.units[7].label.as_deref(), Some("S8"));
    assert!(matches!(
        out_iso.terminal,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_isolation_cap",
            ..
        })
    ));
    assert!(
        out_iso
            .diagnostics
            .iter()
            .any(|d| d.code == "legacy_workbook_isolation_cap" && d.unit_index == Some(9)),
        "diagnostics={:?}",
        out_iso.diagnostics
    );
    assert!(
        out_iso
            .diagnostics
            .iter()
            .any(|d| d.code == "sheet_resource_cap_omitted" && d.unit_index == Some(9)),
        "diagnostics={:?}",
        out_iso.diagnostics
    );

    // --- 3. AOE-21: Oversized styles.bin (> 8 MiB) preserves typed ResourceCap ---
    let mut sh_small = rich_xlsb_row_hdr(0, false);
    sh_small.extend(rich_xlsb_cell_st(0, "OnlyVal"));
    let huge_styles = vec![0u8; (8 << 20) + 1024];
    let styles_cap_bytes =
        rich_build_xlsb_with_styles(&[("Only", 0, sh_small)], Some(&huge_styles));
    let pinned_styles = write_pinned_scratch("aoe21-styles", "styles_cap.xlsb", &styles_cap_bytes);
    let out_styles = extract_anydoc(&AnydocExtractRequest::new(
        &pinned_styles,
        AssignedAnydocFormat::Xlsb,
    ));
    assert_eq!(out_styles.anydoc_calls, 0);
    assert!(out_styles.units.is_empty());
    assert!(
        out_styles
            .terminal
            .as_ref()
            .is_some_and(TerminalOutcome::is_resource_cap),
        "expected typed ResourceCap for oversized styles.bin, got {:?}",
        out_styles.terminal
    );
}
