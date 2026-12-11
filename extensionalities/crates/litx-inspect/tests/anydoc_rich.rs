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
