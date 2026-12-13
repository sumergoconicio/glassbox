//! Module: glassbox-inspect canonical extraction integration tests.
//! File: extract_selection.rs.
//! Responsibility: Verify native-unit selection, independent content, limits, and coverage across readers.

use glassbox_inspect::reports::{
    Completeness, ContentUnitStatus, DiagnosticSeverity, DiagnosticStage, ExtractOptions,
    ExtractReport, NativeRange, NativeSelection, OcrOptions, OmissionStatus, OperationStatus,
};
use glassbox_inspect::{
    ByteExtractOptions, extract, extract_bytes, extract_output, selection::parse_pages,
};
use std::path::{Path, PathBuf};

/// Returns a checked-in fixture without reading or mutating its contents.
///
/// Accepts a fixture file name. Returns its absolute path. Missing fixtures fail
/// in the subsequent extraction call with a structured report diagnostic.
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Creates extraction controls with OCR disabled for deterministic native tests.
///
/// Accepts a native selection. Returns full character/token defaults with the
/// requested selection. No file, model, or network access occurs.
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

/// Extracts one checked-in fixture without OCR.
///
/// Accepts a fixture name and selection. Returns the canonical v2 report. Reader
/// failures stay inside the report so each test can assert status explicitly.
fn selected(name: &str, selection: NativeSelection) -> ExtractReport {
    extract(&fixture(name), &options(selection))
}

/// Creates a unique test-owned file under the ignored target tree.
///
/// Accepts a test label, file name, and UTF-8 contents. Returns the written path.
/// Filesystem failures panic; checked-in fixtures and production data are untouched.
fn input(label: &str, name: &str, contents: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/extract-selection")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join(name);
    std::fs::write(&path, contents).unwrap();
    path
}

/// Builds a deterministic multi-page digital PDF from per-page Helvetica text lines.
fn build_digital_pdf(pages: &[&[&str]]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets: Vec<usize> = vec![0];
    let mut push_obj = |body: &[u8]| -> usize {
        let num = offsets.len();
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
        num
    };
    let _catalog = push_obj(b"<< /Type /Catalog /Pages 2 0 R >>");
    let mut kids = Vec::new();
    let mut next_obj = 4usize;
    let mut content_ids = Vec::new();
    for _ in pages {
        kids.push(format!("{next_obj} 0 R"));
        content_ids.push(next_obj + 1);
        next_obj += 2;
    }
    let _pages = push_obj(
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} /MediaBox [0 0 600 800] >>",
            kids.join(" "),
            pages.len()
        )
        .as_bytes(),
    );
    let _font = push_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    for (idx, lines) in pages.iter().enumerate() {
        let cid = content_ids[idx];
        let _page = push_obj(
            format!(
                "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>"
            )
            .as_bytes(),
        );
        let mut body = String::new();
        for (line_idx, line) in lines.iter().enumerate() {
            let y = 740_i32 - (line_idx as i32 * 22);
            let escaped = line
                .replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)");
            body.push_str(&format!("BT /F1 12 Tf 50 {y} Td ({escaped}) Tj ET\n"));
        }
        let stream = format!("<< /Length {} >>\nstream\n{body}endstream", body.len());
        let _content = push_obj(stream.as_bytes());
    }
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
/// Verifies bare text extraction returns every logical line, including a final unterminated line.
#[test]
fn text_full_request_preserves_all_logical_lines() {
    let path = input(
        "full",
        "lines.txt",
        "zero\none\ntwo\nthree\nfour\nfive\nsix",
    );
    let report = extract(&path, &options(NativeSelection::All));
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.selection.available.value, Some(7));
    assert_eq!(
        report.selection.returned_indices,
        (1..=7).collect::<Vec<_>>()
    );
    assert_eq!(
        report
            .content
            .units
            .iter()
            .map(|unit| unit.text.as_deref().unwrap())
            .collect::<Vec<_>>(),
        ["zero", "one", "two", "three", "four", "five", "six"]
    );
    assert_eq!(report.selection.omitted, OmissionStatus::None);
}

/// Verifies valueless-five semantics, first-N beyond total, and source-order range deduplication.
#[test]
fn text_first_n_and_ranges_have_exact_coverage() {
    let path = input("selection", "lines.txt", "0\n1\n2\n3\n4\n5\n6\n");
    let first = extract(&path, &options(parse_pages("5").unwrap()));
    assert_eq!(first.selection.returned_indices, [1, 2, 3, 4, 5]);
    assert_eq!(first.status, OperationStatus::Complete);
    assert_eq!(first.metadata.status, OperationStatus::Complete);
    assert_eq!(first.completeness, Completeness::Partial);
    assert_eq!(first.selection.omitted, OmissionStatus::Selection);

    let beyond = extract(&path, &options(parse_pages("99").unwrap()));
    assert_eq!(beyond.status, OperationStatus::Complete);
    assert_eq!(beyond.metadata.status, OperationStatus::Complete);
    assert_eq!(
        beyond.selection.returned_indices,
        (1..=7).collect::<Vec<_>>()
    );
    assert_eq!(beyond.selection.omitted, OmissionStatus::None);

    let ranges = extract(&path, &options(parse_pages("2-4,6,3-4").unwrap()));
    assert_eq!(ranges.selection.returned_indices, [2, 3, 4, 6]);
    assert_eq!(
        ranges
            .content
            .units
            .iter()
            .map(|unit| unit.text.as_deref().unwrap())
            .collect::<Vec<_>>(),
        ["1", "2", "3", "5"]
    );
    assert_eq!(ranges.status, OperationStatus::Complete);
    assert_eq!(ranges.metadata.status, OperationStatus::Complete);
    assert_eq!(ranges.completeness, Completeness::Partial);
    assert_eq!(ranges.selection.omitted, OmissionStatus::Selection);
}

/// Verifies malformed selectors fail before reader dispatch and out-of-range selections fail clearly.
#[test]
fn selectors_reject_invalid_and_wholly_unavailable_indices() {
    for invalid in ["", "0", "-1", "4-2", "1,,2", " 1", "18446744073709551616"] {
        assert!(parse_pages(invalid).is_err(), "accepted {invalid:?}");
    }
    let path = input("out-of-range", "lines.txt", "only\nlines\n");
    let report = extract(
        &path,
        &options(NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 3, end: 4 }],
        }),
    );
    assert_eq!(report.status, OperationStatus::Failed);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert!(report.content.units.is_empty());
    assert_eq!(report.completeness, Completeness::Unavailable);
    assert!(
        report
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.message.contains("outside the available count"))
    );
}

/// Verifies character and token controls retain prefixes and report safety omissions.
#[test]
fn content_limits_are_partial_and_explicit() {
    let path = input("limits", "lines.txt", "alpha beta\ngamma delta\n");
    let chars = extract(
        &path,
        &ExtractOptions {
            max_chars: 7,
            ..options(NativeSelection::All)
        },
    );
    assert_eq!(chars.status, OperationStatus::Partial);
    assert_eq!(chars.metadata.status, OperationStatus::Complete);
    assert_eq!(chars.selection.omitted, OmissionStatus::SafetyLimit);
    assert_eq!(chars.content.units[0].text.as_deref(), Some("alpha b"));

    let tokens = extract(
        &path,
        &ExtractOptions {
            max_tokens: Some(2),
            ..options(NativeSelection::All)
        },
    );
    assert_eq!(tokens.status, OperationStatus::Partial);
    assert_eq!(tokens.metadata.status, OperationStatus::Complete);
    assert_eq!(tokens.selection.omitted, OmissionStatus::SafetyLimit);
    assert_eq!(tokens.content.units[0].text.as_deref(), Some("alpha beta"));
}

/// Verifies EPUB selection uses native spine items rather than chapters or flattened text.
#[test]
fn epub_spine_items_keep_independent_expected_text() {
    let report = selected("native.epub", NativeSelection::All);
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.selection.available.value, Some(2));
    assert_eq!(
        report.content.units[0].text.as_deref(),
        Some("First chapter & evidence.")
    );
    assert_eq!(
        report.content.units[1].text.as_deref(),
        Some("Second chapter.")
    );

    let second = selected("native.epub", parse_pages("2-2").unwrap());
    assert_eq!(second.selection.returned_indices, [2]);
    assert_eq!(
        second.content.units[0].text.as_deref(),
        Some("Second chapter.")
    );
}

/// Verifies MOBI selection remains a decoded PalmDB text record.
#[test]
fn mobi_decoded_record_is_not_relabelled_as_a_chapter() {
    let report = selected("native.mobi", NativeSelection::All);
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(
        report.selection.unit,
        glassbox_inspect::reports::NativeUnit::MobiTextRecord
    );
    assert_eq!(report.selection.available.value, Some(1));
    assert_eq!(
        report.content.units[0].text.as_deref(),
        Some("Native MOBI abcabc & evidence.\n")
    );
}

/// Verifies DOCX top-level blocks and PPTX slides preserve their independent text.
#[test]
fn office_blocks_and_slides_match_native_oracles() {
    let document = selected("notes.docx", NativeSelection::All);
    assert_eq!(document.selection.available.value, Some(3));
    assert_eq!(
        document
            .content
            .units
            .iter()
            .map(|unit| unit.text.as_deref().unwrap())
            .collect::<Vec<_>>(),
        [
            "This is a native text layer with an ampersand & evidence.",
            "Section one ends here.",
            "Scan",
        ]
    );

    let slides = selected("deck.pptx", parse_pages("2-2").unwrap());
    assert_eq!(slides.selection.returned_indices, [2]);
    assert_eq!(slides.content.units[0].text.as_deref(), Some("Scan\n"));
}

/// Verifies ODT section blocks and ODP slides use the same native-unit contract.
#[test]
fn open_document_blocks_and_slides_match_native_oracles() {
    let document = selected("notes.odt", NativeSelection::All);
    assert_eq!(document.selection.available.value, Some(2));
    assert_eq!(
        document.content.units[0].text.as_deref(),
        Some("Café et preuves ici. Texte  natif.")
    );
    assert_eq!(document.content.units[1].text.as_deref(), Some("Scan"));

    let slides = selected("deck.odp", parse_pages("1-1").unwrap());
    assert_eq!(slides.selection.returned_indices, [1]);
    assert_eq!(
        slides.content.units[0].text.as_deref(),
        Some("This is the first native ODF presentation slide.")
    );
}

/// Verifies PDF selection extracts physical pages, distinguishes digital pages from scanned
/// OCR-needed slots (`native.pdf` has digital page 1 and scanned page 2), and keeps clean slices complete.
#[test]
fn pdf_ranges_select_physical_pages() {
    let full = selected("native.pdf", NativeSelection::All);
    assert_eq!(full.status, OperationStatus::Partial);
    assert_eq!(full.completeness, Completeness::Partial);
    assert_eq!(full.metadata.status, OperationStatus::Complete);
    assert_eq!(full.selection.available.value, Some(2));
    assert_eq!(full.selection.returned_indices, [1, 2]);
    assert_eq!(full.pdf_page_count(), Some(2));
    assert_eq!(full.pdf_pages_needing_ocr(), Some(vec![2]));
    assert!(
        full.content.units[0]
            .text
            .as_deref()
            .unwrap()
            .contains("Native PDF evidence")
    );
    assert_eq!(full.content.units[1].unit_index, 2);
    assert_eq!(
        full.content.units[1].status,
        Some(ContentUnitStatus::OcrNeeded)
    );
    assert_eq!(full.content.units[1].text, None);
    assert!(full.content.units[1].provenance.is_empty());

    // Selecting clean digital page 1 only -> complete with partial source coverage and empty OCR list.
    let first = selected("native.pdf", parse_pages("1-1").unwrap());
    assert_eq!(first.status, OperationStatus::Complete);
    assert_eq!(first.completeness, Completeness::Partial);
    assert_eq!(first.selection.returned_indices, [1]);
    assert_eq!(first.pdf_page_count(), Some(2));
    assert_eq!(first.pdf_pages_needing_ocr(), Some(vec![]));
    assert!(
        first.content.units[0]
            .text
            .as_deref()
            .unwrap()
            .contains("Native PDF evidence")
    );

    // Selecting scanned page 2 only -> partial with retained physical ordinal 2 and needs_ocr warning.
    let second = selected("native.pdf", parse_pages("2-2").unwrap());
    assert_eq!(second.status, OperationStatus::Partial);
    assert_eq!(second.completeness, Completeness::Partial);
    assert_eq!(second.selection.returned_indices, [2]);
    assert_eq!(second.pdf_page_count(), Some(2));
    assert_eq!(second.pdf_pages_needing_ocr(), Some(vec![2]));
    assert_eq!(second.content.units.len(), 1);
    assert_eq!(second.content.units[0].unit_index, 2);
    assert_eq!(
        second.content.units[0].status,
        Some(ContentUnitStatus::OcrNeeded)
    );
    assert!(second.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
            && d.unit_index == Some(2)
    }));
}

/// Verifies CSV/TSV remains a bounded preview with selectable dataset rows.
#[test]
fn csv_preview_ranges_preserve_rows_and_values() {
    let path = input(
        "csv",
        "rows.csv",
        "name,value\nalpha,1\nbeta,2\ngamma,3\ndelta,4\nepsilon,5\nzeta,6\n",
    );
    let report = extract(&path, &options(parse_pages("2-4,3").unwrap()));
    assert_eq!(report.selection.available.value, Some(5));
    assert_eq!(report.selection.returned_indices, [2, 3, 4]);
    assert_eq!(report.status, OperationStatus::Partial);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.selection.omitted, OmissionStatus::SafetyLimit);
    assert_eq!(report.content.units[0].text.as_deref(), Some("beta\t2"));
    assert_eq!(report.content.units[0].rows[0].values, ["beta", "2"]);
    assert_eq!(
        report.selection.available.completeness,
        Completeness::Partial
    );
}

/// Verifies worksheet previews emit selected sheet units with their native values.
#[test]
fn worksheet_previews_are_not_empty_or_flattened_across_sheets() {
    for name in ["grid.xlsx", "grid.ods"] {
        let report = selected(name, NativeSelection::All);
        assert!(!report.content.units.is_empty(), "{name}");
        assert!(
            report
                .content
                .units
                .iter()
                .flat_map(|unit| unit.rows.iter())
                .flat_map(|row| row.values.iter())
                .any(|value| value.contains("We can inspect")),
            "{name}: {:?}",
            report.content.units
        );
    }
}
/// Verifies PDF selection edge cases: repeated/overlapping ranges deduplicated in ascending
/// physical order, first-N saturation beyond document total, explicit out-of-range failure,
/// and `max_chars` / `max_tokens` closing rich PDF structures cleanly (`V-PWA-02`).
#[test]
fn pdf_selection_overlapping_ranges_saturation_out_of_range_and_clean_budget_closure() {
    let pdf_bytes = build_digital_pdf(&[
        &[
            "Page One Summary",
            "- Bullet item alpha",
            "- Bullet item beta",
        ],
        &["Page Two Metrics", "Metric Value", "North 100", "South 200"],
        &[
            "Page Three Notes",
            "Third page closing paragraph with multiple words.",
        ],
        &["Page Four Appendix", "Fourth page reference text."],
        &["Page Five Final", "Fifth page verified ending."],
    ]);
    let dir = input("pdf-sel-edge", "placeholder.txt", "")
        .parent()
        .unwrap()
        .to_path_buf();
    let pdf_path = dir.join("five_digital.pdf");
    std::fs::write(&pdf_path, &pdf_bytes).unwrap();

    // 1. Repeated and overlapping ranges deduplicate in ascending physical order.
    let overlap = extract(&pdf_path, &options(parse_pages("3-4,1-2,2-3,4").unwrap()));
    assert_eq!(overlap.status, OperationStatus::Complete);
    assert_eq!(overlap.completeness, Completeness::Partial);
    assert_eq!(overlap.selection.returned_indices, [1, 2, 3, 4]);
    assert_eq!(overlap.selection.omitted, OmissionStatus::Selection);
    assert_eq!(overlap.pdf_page_count(), Some(5));
    assert_eq!(overlap.pdf_pages_needing_ocr(), Some(vec![]));
    assert_eq!(overlap.content.units.len(), 4);
    assert_eq!(
        overlap
            .content
            .units
            .iter()
            .map(|u| u.unit_index)
            .collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );

    // 2. First-N saturation past verified page count returns all 5 pages with OmissionStatus::None.
    let saturated = extract(&pdf_path, &options(parse_pages("99").unwrap()));
    assert_eq!(saturated.status, OperationStatus::Complete);
    assert_eq!(saturated.completeness, Completeness::Exact);
    assert_eq!(saturated.selection.returned_indices, [1, 2, 3, 4, 5]);
    assert_eq!(saturated.selection.omitted, OmissionStatus::None);
    assert_eq!(saturated.pdf_page_count(), Some(5));
    assert_eq!(saturated.pdf_pages_needing_ocr(), Some(vec![]));

    // 3. Explicit out-of-range selection fails clearly and omits PDF top-level fields.
    let oor = extract(&pdf_path, &options(parse_pages("6-7").unwrap()));
    assert_eq!(oor.status, OperationStatus::Failed);
    assert_eq!(oor.metadata.status, OperationStatus::Complete);
    assert_eq!(oor.completeness, Completeness::Unavailable);
    assert!(oor.content.units.is_empty());
    assert_eq!(oor.pdf_page_count(), None);
    assert_eq!(oor.pdf_pages_needing_ocr(), None);
    assert!(
        oor.diagnostics
            .iter()
            .any(|d| d.stage == DiagnosticStage::Selection)
    );

    // 4. `max_chars` and `max_tokens` truncate retained structures cleanly before rendering
    //    Markdown and plain text (balanced fences, balanced brackets, no broken pipe rows).
    let capped_chars = extract_output(
        &pdf_path,
        &ExtractOptions {
            max_chars: 45,
            ..options(NativeSelection::All)
        },
    );
    assert_eq!(capped_chars.report.status, OperationStatus::Partial);
    assert_eq!(
        capped_chars.report.selection.omitted,
        OmissionStatus::SafetyLimit
    );
    let md_chars = capped_chars.render_markdown_full(true, true);
    let total_plain_chars: usize = capped_chars
        .report
        .content
        .units
        .iter()
        .filter_map(|u| u.text.as_deref())
        .map(|s| s.chars().count())
        .sum();
    assert!(
        total_plain_chars <= 45,
        "plain chars exceeded 45: {total_plain_chars}"
    );
    assert_eq!(
        md_chars.matches("```").count() % 2,
        0,
        "unclosed code fence under max_chars:\n{md_chars}"
    );

    let capped_tokens = extract_bytes(
        &pdf_bytes,
        "five_digital.pdf",
        &ByteExtractOptions {
            max_tokens: Some(8),
            ..ByteExtractOptions::default()
        },
    );
    assert_eq!(capped_tokens.report.status, OperationStatus::Partial);
    assert_eq!(
        capped_tokens.report.selection.omitted,
        OmissionStatus::SafetyLimit
    );
    let total_words: usize = capped_tokens
        .report
        .content
        .units
        .iter()
        .filter_map(|u| u.text.as_deref())
        .map(|s| s.split_whitespace().count())
        .sum();
    assert!(total_words <= 8, "plain words exceeded 8: {total_words}");
    let md_tokens = capped_tokens.render_markdown_full(true, true);
    assert_eq!(
        md_tokens.matches("```").count() % 2,
        0,
        "unclosed code fence under max_tokens:\n{md_tokens}"
    );
    // Every GFM table row (if any rendered) must remain properly closed with `|`.
    for line in md_tokens.lines().filter(|l| l.starts_with('|')) {
        assert!(
            line.ends_with('|'),
            "unclosed GFM table row under max_tokens: {line:?}"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}
