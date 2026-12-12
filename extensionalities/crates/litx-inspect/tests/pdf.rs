//! Module: glassbox-inspect integration tests.
//! File: pdf.rs.
//! Responsibility: Exercise PDF inspection, extraction, `/PageLabels` propagation, spatial text parity,
//! and rich PDF Markdown projection with OCR provenance and anti-forgery escaping (V-AOE-05).
use glassbox_inspect::reports::{ExtractOptions, OcrOptions, OperationStatus};
use glassbox_inspect::{InspectOptions, extract, extract_transitional as inspect};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

#[test]
#[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
fn identify_pdf_samples_five_pages_and_distinguishes_text_layers_from_scans() {
    let r = inspect(
        &fixture("multipage.pdf"),
        &InspectOptions {
            identify: true,
            max_tokens: Some(10_000),
            max_chars: 100_000,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.pages, Some(6));
    assert_eq!(r.preflight.len(), 5);
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["pdf"]["digital_signal"], "mixed");
    assert_eq!(v["pdf"]["preview_complete"], true);
    assert_eq!(v["pdf"]["text_complete"], false);
    let pages = v["pdf"]["identification_pages"].as_array().unwrap();
    assert_eq!(pages.len(), 5);
    assert_eq!(pages[0]["text_layer"], "digital");
    assert_eq!(pages[1]["text_layer"], "scanned");
    assert_eq!(pages[1]["ocr_status"], "no_text_detected");
    assert_eq!(pages[2]["text_layer"], "digital");
    assert_eq!(pages[2]["ocr_status"], "not_needed");
    assert_eq!(pages[3]["text_layer"], "no_text_layer");
    assert!(
        !r.text
            .content
            .contains("Final page confirms full-document extraction.")
    );
    assert_eq!(r.pdf.unwrap().geometry.len(), 5);
}

#[test]
fn native_pdf_keeps_full_page_counts_and_normalizes_upstream_preflight() {
    let r = inspect(
        &fixture("native.pdf"),
        &InspectOptions {
            max_chars: 12,
            max_units: 2,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.pages, Some(2));
    assert!(r.quick_look().contains("2 pages"));
    assert_eq!(r.text.chars, 12);
    assert!(r.text.content.starts_with("Native PDF"));
    assert!(r.text.truncated);
    assert!(r.counts.chars > 12);
    assert_eq!(r.preflight.len(), 2);
    assert!(r.preflight[0].needs_ocr);
    assert_eq!(r.preflight[0].reasons, ["sparse-text"]);
    assert!(r.preflight[1].needs_ocr);
    assert!(r.preflight[1].coverage_available);
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["pdf"]["complexity"][1]["full_page_image"], true);
    assert_eq!(v["pdf"]["text_complete"], true);
    assert!(
        r.claims.iter().any(|c| c.key == "title"
            && c.value == "Native PDF"
            && c.source == "container_metadata")
    );
}

#[test]
fn pdf_thumbnail_is_opt_in_bounded_and_refuses_to_overwrite() {
    let path = fixture("../target/tests").join(format!(
        "pdf-preview-{}.png",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let options = InspectOptions {
        thumbnail: Some(path.clone()),
        thumbnail_max_edge: 160,
        max_units: 0,
        ..Default::default()
    };
    let r = inspect(&fixture("native.pdf"), &options);
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let thumb = r.thumbnail.unwrap();
    assert_eq!((thumb.width, thumb.height), (120, 160));
    assert_eq!(thumb.basis, "rendered");
    assert_eq!(r.counts.pages, Some(2));
    assert!(r.preflight.is_empty());
    let first = std::fs::read(&path).unwrap();
    let repeated = inspect(&fixture("native.pdf"), &options);
    assert!(repeated.errors.iter().any(|e| e.stage == "thumbnail"));
    assert_eq!(first, std::fs::read(path).unwrap());
}

/// Renders the native fixture's first page to a JPEG text image and returns
/// the encoded bytes with pixel dimensions.
fn text_jpeg(directory: &std::path::Path) -> (Vec<u8>, u32, u32) {
    let rendered = directory.join("text-source.png");
    let r = inspect(
        &fixture("native.pdf"),
        &InspectOptions {
            thumbnail: Some(rendered.clone()),
            thumbnail_max_edge: 1200,
            max_units: 0,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let decoded = image::open(&rendered).unwrap().to_rgb8();
    let (width, height) = (decoded.width(), decoded.height());
    let mut jpeg = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(decoded)
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .unwrap();
    (jpeg.into_inner(), width, height)
}

/// Builds a synthetic PDF from per-page specs: `Some(text)` draws a native
/// Helvetica text line, `None` draws the shared JPEG as a full-page scan.
fn synthetic_pdf(
    output: &std::path::Path,
    pages: &[Option<String>],
    jpeg: Option<&(Vec<u8>, u32, u32)>,
) {
    std::fs::write(output, build_pdf(pages, jpeg, b"", false)).unwrap();
}

/// Assemble the synthetic PDF bytes. `prefix` prepends raw bytes ahead of
/// the header (xref offsets are computed after it, so the file stays valid);
/// `dangling_kid` appends a page-tree kid reference to a missing object so
/// that page's extraction fails.
fn build_pdf(
    pages: &[Option<String>],
    jpeg: Option<&(Vec<u8>, u32, u32)>,
    prefix: &[u8],
    dangling_kid: bool,
) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        Vec::new(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut image_object = 0;
    if let Some((bytes, width, height)) = jpeg {
        objects.push(format!("<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n", bytes.len()).into_bytes());
        image_object = objects.len();
        objects[image_object - 1].extend_from_slice(bytes);
        objects[image_object - 1].extend_from_slice(b"\nendstream");
    }
    let mut kids = Vec::new();
    for spec in pages {
        let (content, resources) = match (spec, jpeg) {
            (Some(text), _) => (
                format!("BT /F1 20 Tf 50 700 Td ({text}) Tj ET").into_bytes(),
                "<< /Font << /F1 3 0 R >> >>".to_string(),
            ),
            (None, Some(_)) => (
                b"q 600 0 0 800 0 0 cm /Scan Do Q".to_vec(),
                format!("<< /XObject << /Scan {image_object} 0 R >> >>"),
            ),
            (None, None) => (Vec::new(), "<< >>".to_string()),
        };
        objects.push(format!("<< /Length {} >>\nstream\n", content.len()).into_bytes());
        let content_object = objects.len();
        objects[content_object - 1].extend_from_slice(&content);
        objects[content_object - 1].extend_from_slice(b"\nendstream");
        objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {resources} /Contents {content_object} 0 R >>").into_bytes());
        kids.push(objects.len());
    }
    if dangling_kid {
        kids.push(999);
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
    let mut data = prefix.to_vec();
    data.extend_from_slice(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");
    let mut offsets = vec![0];
    for (n, object) in objects.iter().enumerate() {
        offsets.push(data.len());
        data.extend(format!("{} 0 obj\n", n + 1).into_bytes());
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

#[test]
fn page_extraction_error_marks_the_text_payload_partial() {
    // LITX-AUD-014: a page whose extraction fails must mark the text payload
    // partial (text.truncated), not only pdf.text_complete.
    let directory = scratch("extract-error");
    let path = directory.join("broken.pdf");
    std::fs::write(
        &path,
        build_pdf(&[Some("First page text".to_string())], None, b"", true),
    )
    .unwrap();
    let r = inspect(
        &path,
        &InspectOptions {
            max_units: 0,
            ..Default::default()
        },
    );
    assert_eq!(r.counts.pages, Some(2), "{:?}", r.errors);
    assert!(
        r.errors.iter().any(|e| e.stage == "pdf_text"),
        "{:?}",
        r.errors
    );
    assert!(!r.pdf.as_ref().unwrap().text_complete);
    assert!(r.text.truncated);
}

#[test]
fn space_prefixed_pdf_bytes_inspect_without_conversion_fallback() {
    // LITX-AUD-014: the default (!identify, max_units > 0) path must compute
    // complexity from the byte-verified document it already parsed, never
    // through the upstream conversion fallback. A 16-space prefix defeats the
    // detector, so extension routing (.pdf) delivers the file to the PDF
    // inspector, where the upstream byte sniff would misread the spaced
    // payload as ".bin" and fail conversion (the audit's live repro).
    let directory = scratch("prefixed-pdf");
    let path = directory.join("prefixed.pdf");
    std::fs::write(
        &path,
        build_pdf(
            &[Some("Hello native text".to_string())],
            None,
            b"                ",
            false,
        ),
    )
    .unwrap();
    let r = inspect(
        &path,
        &InspectOptions {
            max_units: 8,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.pages, Some(1));
    assert!(r.text.content.contains("Hello native text"));
    assert_eq!(r.pdf.as_ref().unwrap().complexity.len(), 1);
    assert_eq!(r.preflight.len(), 1);
}

fn scratch(tag: &str) -> PathBuf {
    let directory = fixture("../target/tests").join(format!(
        "pdf-{tag}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

#[test]
#[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
fn pure_scan_pdf_reports_ocr_provenance() {
    // LITX-AUD-019: a PDF whose text comes only from OCR must say so.
    let directory = scratch("pure-scan");
    let path = directory.join("scan.pdf");
    synthetic_pdf(&path, &[None, None], Some(&text_jpeg(&directory)));
    let r = inspect(
        &path,
        &InspectOptions {
            identify: true,
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(r.text.content.contains("Native PDF"));
    assert_eq!(r.text.origin, "ocr");
    assert_eq!(r.markdown.basis, "ocr_text_fallback");
    let pdf = r.pdf.as_ref().unwrap();
    assert!(pdf.text_complete);
    for page in &pdf.identification_pages {
        assert_eq!(page.text_layer, "scanned");
        assert_eq!(page.ocr_status, "text_detected");
    }
}

#[test]
#[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
fn mixed_pdf_reports_native_and_ocr_provenance() {
    // LITX-AUD-019: native text pages plus OCR'd scans are native_and_ocr.
    let directory = scratch("mixed");
    let path = directory.join("mixed.pdf");
    let dense = |page: usize| {
        format!("Native page {page} provides digital evidence for the mixed provenance check. ")
            .repeat(9)
    };
    let pages = [Some(dense(1)), None, Some(dense(3)), None];
    synthetic_pdf(&path, &pages, Some(&text_jpeg(&directory)));
    let r = inspect(
        &path,
        &InspectOptions {
            identify: true,
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(
        r.text.content.contains("Native page 1"),
        "{}",
        r.text.content
    );
    assert!(r.text.content.contains("Native PDF"));
    assert_eq!(r.text.origin, "native_and_ocr");
    assert_eq!(r.markdown.basis, "mixed");
    let pdf = r.pdf.as_ref().unwrap();
    assert_eq!(pdf.identification_pages[0].text_layer, "digital");
    assert_eq!(pdf.identification_pages[0].ocr_status, "not_needed");
    assert_eq!(pdf.identification_pages[1].text_layer, "scanned");
    assert_eq!(pdf.identification_pages[1].ocr_status, "text_detected");
}

#[test]
#[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
fn pdf_ocr_continues_beyond_page_five() {
    // LITX-AUD-019: full extraction OCRs every scanned page, not just the
    // first identification preview window.
    let directory = scratch("seven");
    let path = directory.join("seven.pdf");
    synthetic_pdf(&path, &vec![None; 7], Some(&text_jpeg(&directory)));
    let full = inspect(
        &path,
        &InspectOptions {
            identify: true,
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(full.errors.is_empty(), "{:?}", full.errors);
    let pdf = full.pdf.as_ref().unwrap();
    assert!(pdf.text_complete);
    assert_eq!(pdf.identification_pages.len(), 7);
    for page in &pdf.identification_pages {
        assert_eq!(page.ocr_status, "text_detected");
    }
    assert!(full.markdown.content.contains("## Page 7"));
    let preview = inspect(
        &path,
        &InspectOptions {
            identify: true,
            ..Default::default()
        },
    );
    assert!(preview.errors.is_empty(), "{:?}", preview.errors);
    let pdf = preview.pdf.as_ref().unwrap();
    assert!(!pdf.text_complete);
    assert_eq!(pdf.identification_pages.len(), 5);
    assert!(preview.text.truncated);
}

#[test]
fn byte_verified_pdf_works_inside_an_existing_async_runtime() {
    let path = fixture("../target/tests").join(format!(
        "renamed-pdf-{}.bin",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, std::fs::read(fixture("native.pdf")).unwrap()).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let r = runtime.block_on(async {
        inspect(
            &path,
            &InspectOptions {
                max_units: 0,
                ..Default::default()
            },
        )
    });
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.pages, Some(2));
    assert!(r.preflight.is_empty());
    assert!(r.pdf.unwrap().text_complete);
    assert!(r.text.content.contains("Native PDF"));
    let broken = inspect(&fixture("broken.pdf"), &Default::default());
    assert!(broken.errors.iter().any(|e| e.stage == "pdf"));
}

#[test]
fn at_least_five_pages_are_checked_while_full_six_page_counts_survive_preview_limits() {
    let r = inspect(
        &fixture("multipage.pdf"),
        &InspectOptions {
            max_chars: 12,
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.pages, Some(6));
    assert_eq!(r.preflight.len(), 5);
    for (index, page) in r.preflight.iter().enumerate() {
        assert_eq!(page.page_number, index + 1);
        assert!(page.coverage_available);
    }
    assert_eq!(r.preflight[1].reasons, ["scanned"]);
    assert!(!r.preflight[2].needs_ocr);
    assert_eq!(r.preflight[3].reasons, ["no-text"]);
    assert_eq!(r.text.chars, 12);
    assert!(r.text.truncated);
    let pdf = r.pdf.as_ref().unwrap();
    assert!(pdf.text_complete);
    assert_eq!(pdf.geometry.len(), 6);
    assert_eq!(pdf.complexity.len(), 5);
    assert_eq!(pdf.geometry[5].width_points, 800.0);
    assert_eq!(pdf.geometry[5].height_points, 600.0);
    let full = inspect(
        &fixture("multipage.pdf"),
        &InspectOptions {
            max_chars: 4096,
            max_pages: None,
            max_units: usize::MAX,
            ..Default::default()
        },
    );
    assert!(full.errors.is_empty(), "{:?}", full.errors);
    assert_eq!(full.preflight.len(), 6);
    assert_eq!(r.counts.chars, full.counts.chars);
    assert!(
        full.text
            .content
            .contains("Final page confirms full-document extraction.")
    );
}

/// Writes one minimal single-page PDF with a caller-supplied `/Info` string.
///
/// Accepts the output path, the raw `/Info` dictionary body, and an optional
/// marker placed in the content stream. Returns unit. PDF construction or
/// write failures panic; cross-reference offsets are computed exactly.
fn info_pdf(path: &std::path::Path, info_body: &str, marker: &str) {
    let objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] >>".to_vec(),
        format!("BT /F1 12 Tf 50 700 Td ({marker}) Tj ET").into_bytes(),
        format!("<< /Title ({info_body}) >>").into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
        pdf.extend_from_slice(object);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 000000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    std::fs::write(path, pdf).unwrap();
}

/// Verifies bounded, sourced `/Info` properties are published for PDFs.
///
/// Accepts no parameters. Returns unit after v2 inspection of the native PDF
/// fixture. Missing title/author properties, wrong source, or body-text
/// leakage into the metadata report panics.
#[test]
fn pdf_info_dictionary_publishes_bounded_embedded_properties() {
    let path = fixture("native.pdf");
    let report =
        glassbox_inspect::inspect(&path, &glassbox_inspect::reports::InspectOptions::default());
    assert_eq!(
        report.metadata.status,
        glassbox_inspect::reports::OperationStatus::Complete
    );
    let value = |field: glassbox_inspect::reports::EmbeddedMetadataField| {
        report
            .metadata
            .embedded_metadata
            .iter()
            .find(|property| property.field == field)
            .map(|property| property.value.clone())
    };
    assert_eq!(
        value(glassbox_inspect::reports::EmbeddedMetadataField::Title),
        Some("Native PDF".to_owned())
    );
    assert_eq!(
        value(glassbox_inspect::reports::EmbeddedMetadataField::Author),
        Some("Example Author".to_owned())
    );
    for property in &report.metadata.embedded_metadata {
        assert_eq!(
            property.completeness,
            glassbox_inspect::reports::Completeness::Exact
        );
    }
    // Body text stays out of the metadata-only report.
    assert!(
        !serde_json::to_string(&report)
            .unwrap()
            .contains("bounded preview")
    );
}

/// Verifies oversized `/Info` values are clipped and disclosed as partial.
///
/// Accepts no parameters. Returns unit after v2 inspection of a generated PDF
/// with an oversized title. Retaining the whole value, missing cap diagnostic,
/// or a complete status for a clipped property panics.
#[test]
fn oversized_pdf_info_values_are_clipped_and_disclosed() {
    let directory = scratch("oversized-info");
    let long_title = "T".repeat(5000);
    let path = directory.join("oversized-info.pdf");
    info_pdf(&path, &long_title, "BODY_SENTINEL_x9f2");
    let report =
        glassbox_inspect::inspect(&path, &glassbox_inspect::reports::InspectOptions::default());
    let title = report
        .metadata
        .embedded_metadata
        .iter()
        .find(|property| property.field == glassbox_inspect::reports::EmbeddedMetadataField::Title)
        .expect("clipped title property");
    assert_eq!(title.value.chars().count(), 1024);
    assert_eq!(title.value, "T".repeat(1024));
    assert_eq!(
        title.completeness,
        glassbox_inspect::reports::Completeness::Partial
    );
    assert!(
        report
            .metadata
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "metadata_cap_exceeded"),
        "{:#?}",
        report.metadata.diagnostics
    );
    assert_eq!(
        report.metadata.status,
        glassbox_inspect::reports::OperationStatus::Partial
    );
    assert!(
        !serde_json::to_string(&report)
            .unwrap()
            .contains("BODY_SENTINEL_x9f2")
    );
}

/// Verifies an invalid OCR language keeps v2 PDF extraction partial with native text.
///
/// Accepts no parameters. Returns unit after v2 extraction of a synthetic
/// text PDF with an invalid OCR language expression. A failed status,
/// discarded native text, a missing `pdf_ocr` diagnostic, or fabricated OCR
/// provenance panics. No model lookup, tessdata directory, or network access
/// is required because normalization rejects the expression first.
#[test]
fn pdf_extract_with_invalid_ocr_language_keeps_native_text_partial() {
    // COND-10: the PDF path normalizes the requested language before any model
    // lookup, so an invalid expression keeps the established partial
    // semantics: native text is retained, the report stays partial, and no
    // OCR claim is fabricated.
    let directory = scratch("invalid-ocr-language");
    let path = directory.join("native.pdf");
    synthetic_pdf(&path, &[Some("Native PDF text line".to_owned())], None);
    let extracted = extract(
        &path,
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: true,
                language: "eñ".to_owned(),
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    assert_eq!(extracted.status, OperationStatus::Partial);
    assert_eq!(extracted.metadata.status, OperationStatus::Complete);
    assert!(
        extracted
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "pdf_ocr"
                && diagnostic
                    .message
                    .contains("invalid local OCR language model name")),
        "{:#?}",
        extracted.diagnostics
    );
    assert_eq!(extracted.content.units.len(), 1);
    let unit = &extracted.content.units[0];
    assert!(
        unit.text
            .as_deref()
            .is_some_and(|text| text.contains("Native PDF text line"))
    );
    assert!(
        unit.provenance
            .iter()
            .all(|provenance| provenance.ocr.is_none())
    );
}

/// Verifies an OCR alias initializes and reports the canonical model language.
///
/// Accepts no parameters. Returns unit after v2 extraction of a synthetic
/// scanned PDF with the alias language `en`. A `pdf_ocr` diagnostic, a status
/// below complete, non-canonical provenance language, or missing recognized
/// text panics.
#[test]
#[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
fn pdf_ocr_alias_language_inits_and_reports_the_canonical_model() {
    // COND-10: the recognizer and the reported provenance share one canonical
    // model expression, so `en` initializes `eng` and provenance says `eng`
    // instead of failing against a missing non-canonical model.
    let directory = scratch("alias-language");
    let path = directory.join("scan.pdf");
    synthetic_pdf(&path, &[None, None], Some(&text_jpeg(&directory)));
    let extracted = extract(
        &path,
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: true,
                language: "en".to_owned(),
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    assert!(
        extracted
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.code != "pdf_ocr"),
        "{:#?}",
        extracted.diagnostics
    );
    assert_eq!(extracted.status, OperationStatus::Complete);
    assert_eq!(extracted.metadata.status, OperationStatus::Complete);
    let languages: Vec<&str> = extracted
        .content
        .units
        .iter()
        .flat_map(|unit| unit.provenance.iter())
        .filter_map(|provenance| provenance.ocr.as_ref())
        .map(|ocr| ocr.language.as_str())
        .collect();
    assert!(!languages.is_empty());
    for language in &languages {
        assert_eq!(language, &"eng");
    }
    assert!(
        extracted.content.units.iter().any(|unit| unit
            .text
            .as_deref()
            .is_some_and(|text| text.contains("Native PDF"))),
        "{:#?}",
        extracted.content.units
    );
}

/// Verifies `extract` copies PDF `/PageLabels` printed labels onto `ContentUnit.label`
/// and leaves `label` as `None` when the catalog defines no `/PageLabels` tree.
#[test]
fn pdf_extract_populates_page_labels_from_catalog() {
    let directory = scratch("page-labels");
    let labeled = directory.join("labeled.pdf");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [ 0 << /S /r /St 4 >> 1 << /S /D /St 1 >> ] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [5 0 R 7 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Length 44 >>\nstream\nBT /F1 18 Tf 50 700 Td (Roman page iv) Tj ET\nendstream".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>".to_vec(),
        b"<< /Length 45 >>\nstream\nBT /F1 18 Tf 50 700 Td (Decimal page 1) Tj ET\nendstream".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 3 0 R >> >> /Contents 6 0 R >>".to_vec(),
    ];
    let mut raw = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    for (idx, obj) in objects.iter().enumerate() {
        offsets.push(raw.len());
        raw.extend(format!("{} 0 obj\n", idx + 1).into_bytes());
        raw.extend(obj);
        raw.extend(b"\nendobj\n");
    }
    let xref = raw.len();
    raw.extend(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).into_bytes());
    for offset in &offsets[1..] {
        raw.extend(format!("{offset:010} 00000 n \n").into_bytes());
    }
    raw.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .into_bytes(),
    );
    std::fs::write(&labeled, &raw).unwrap();

    let report = extract(
        &labeled,
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 2);
    assert_eq!(report.content.units[0].label.as_deref(), Some("iv"));
    assert_eq!(report.content.units[1].label.as_deref(), Some("1"));

    let unlabeled = extract(
        &fixture("native.pdf"),
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    assert!(unlabeled.content.units.iter().all(|u| u.label.is_none()));
}

/// Escapes parentheses and backslashes inside a PDF literal string `(...)`.
///
/// Accepts raw ASCII text. Returns a PDF-literal-safe string. Cannot fail.
fn pdf_escape_literal(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

/// Builds a rich 3-page synthetic PDF exercising `/PageLabels`, `/Outlines`,
/// a `/Link` annotation with a spaced/parenthesized URI, a 3-column table,
/// monospace code containing triple backticks, a repeating running header,
/// and hostile Markdown/HTML/marker literals.
///
/// Accepts no parameters. Returns valid PDF 1.7 bytes with exact xref offsets.
/// Cannot fail.
fn build_rich_v_aoe_05_pdf() -> Vec<u8> {
    // Object layout:
    // 1: Catalog (Pages=2, Outlines=6, PageLabels)
    // 2: Pages (Kids=[10, 12, 14])
    // 3: Font /F1 Helvetica
    // 4: Font /F2 Helvetica-Bold
    // 5: Font /F3 Courier
    // 6: Outlines root (First=7, Last=8, Count=2)
    // 7: Outline item 1 -> page 1 ("Preface Overview")
    // 8: Outline item 2 -> page 3 ("Financial Summary")
    // 9: Page 1 content stream
    // 10: Page 1 dict (Annots=[15])
    // 11: Page 2 content stream
    // 12: Page 2 dict
    // 13: Page 3 content stream
    // 14: Page 3 dict
    // 15: Link annotation on Page 1 covering "Read specification"
    let p1_content = format!(
        concat!(
            "BT /F1 9 Tf 50 760 Td ({}) Tj ET\n",
            "BT /F2 22 Tf 50 700 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 640 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 580 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 520 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 460 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 400 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 340 Td ({}) Tj ET\n",
        ),
        pdf_escape_literal("Annual Report 2026"),
        pdf_escape_literal("Preface Overview"),
        pdf_escape_literal("Read specification"),
        pdf_escape_literal("# Literal Heading"),
        pdf_escape_literal("```rust"),
        pdf_escape_literal("[not a link](https://evil.example)"),
        pdf_escape_literal("<script>alert(1)</script>"),
        pdf_escape_literal("<!-- bodymatter:v1 <page number=\"99\" origin=\"native\"/> -->"),
    );

    let p2_content = concat!(
        "BT /F1 9 Tf 50 760 Td (Annual Report 2026) Tj ET\n",
        "BT /F2 12 Tf 50 650 Td (Metric) Tj ET\n",
        "BT /F2 12 Tf 220 650 Td (Region) Tj ET\n",
        "BT /F2 12 Tf 390 650 Td (Value) Tj ET\n",
        "BT /F1 12 Tf 50 625 Td (Revenue) Tj ET\n",
        "BT /F1 12 Tf 220 625 Td (North) Tj ET\n",
        "BT /F1 12 Tf 390 625 Td (120) Tj ET\n",
        "BT /F1 12 Tf 50 600 Td (Margin) Tj ET\n",
        "BT /F1 12 Tf 220 600 Td (South) Tj ET\n",
        "BT /F1 12 Tf 390 600 Td (45) Tj ET\n",
    )
    .to_owned();

    let p3_content = format!(
        concat!(
            "BT /F1 9 Tf 50 760 Td ({}) Tj ET\n",
            "BT /F2 18 Tf 50 700 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 640 Td ({}) Tj ET\n",
            "BT /F3 11 Tf 50 560 Td ({}) Tj ET\n",
            "BT /F3 11 Tf 50 542 Td ({}) Tj ET\n",
            "BT /F3 11 Tf 50 524 Td ({}) Tj ET\n",
        ),
        pdf_escape_literal("Annual Report 2026"),
        pdf_escape_literal("Financial Summary"),
        pdf_escape_literal("Quarterly findings confirm steady expansion across all regions."),
        pdf_escape_literal("fn ok() -> i32 {"),
        pdf_escape_literal("    // ``` fence inside code"),
        pdf_escape_literal("    42 }"),
    );

    let resources = "<< /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >>";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R /PageLabels << /Nums [ 0 << /S /r /St 1 >> 2 << /S /D /St 1 >> ] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [10 0 R 12 0 R 14 0 R] /Count 3 >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
        b"<< /Type /Outlines /First 7 0 R /Last 8 0 R /Count 2 >>".to_vec(),
        b"<< /Title (Preface Overview) /Parent 6 0 R /Next 8 0 R /Dest [10 0 R /XYZ 0 720 0] >>".to_vec(),
        b"<< /Title (Financial Summary) /Parent 6 0 R /Prev 7 0 R /Dest [14 0 R /XYZ 0 720 0] >>".to_vec(),
        format!(
            "<< /Length {} >>\nstream\n{p1_content}endstream",
            p1_content.len()
        )
        .into_bytes(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {resources} /Contents 9 0 R /Annots [15 0 R] >>"
        )
        .into_bytes(),
        format!(
            "<< /Length {} >>\nstream\n{p2_content}endstream",
            p2_content.len()
        )
        .into_bytes(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {resources} /Contents 11 0 R >>"
        )
        .into_bytes(),
        format!(
            "<< /Length {} >>\nstream\n{p3_content}endstream",
            p3_content.len()
        )
        .into_bytes(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {resources} /Contents 13 0 R >>"
        )
        .into_bytes(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [45 635 210 658] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
            pdf_escape_literal("https://example.com/spec v1 (draft).pdf")
        )
        .into_bytes(),
    ];

    let mut raw = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    for (idx, obj) in objects.iter().enumerate() {
        offsets.push(raw.len());
        raw.extend(format!("{} 0 obj\n", idx + 1).into_bytes());
        raw.extend(obj);
        raw.extend(b"\nendobj\n");
    }
    let xref = raw.len();
    raw.extend(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).into_bytes());
    for offset in &offsets[1..] {
        raw.extend(format!("{offset:010} 00000 n \n").into_bytes());
    }
    raw.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .into_bytes(),
    );
    raw
}

/// Computes the exact upstream `liteparse::stages::project` baseline spatial text
/// for `target_pages` of `pdf_bytes`.
///
/// Accepts raw PDF bytes and optional 1-based target page slice. Returns
/// `(page_number, spatial_text)` pairs in source order. Panics on PDFium open
/// or extraction failure.
fn liteparse_spatial_baseline(
    pdf_bytes: &[u8],
    target_pages: Option<&[u32]>,
) -> Vec<(usize, String)> {
    use liteparse::{extract::ExtractionOutputOptions, stages, types::PdfInput};

    let input = PdfInput::Bytes(pdf_bytes.to_vec());
    let library = stages::Library::init();
    let document = stages::open(&library, &input, None, &[]).expect("open baseline pdf");
    let max_pages = target_pages.map_or(usize::MAX, <[u32]>::len);
    let extracted = stages::extract(
        &document,
        &stages::ExtractRequest {
            target_pages,
            max_pages,
            extract_links: true,
            output: ExtractionOutputOptions {
                continue_on_page_error: true,
                emit_word_boxes: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("extract baseline pdf");
    drop(document);
    stages::project(extracted.pages)
        .into_iter()
        .map(|page| (page.page_number, page.text))
        .collect()
}

/// Verifies V-AOE-05 full-document native rich PDF Markdown projection:
/// - spatial `ContentUnit.text` matches `stages::project` baseline verbatim;
/// - `/PageLabels`, physical page ordinals, and `origin="native"` survive;
/// - authentic headings (including outline-backed), context-escaped spaced/parenthesized
///   hyperlinks, GFM pipe tables, and collision-safe code fences are emitted;
/// - hostile literals (`#`, ```` ``` ````, `[not a link](...)`, `<script>`,
///   `<!-- bodymatter:v1 ... -->`) are escaped and never forge markup or markers;
/// - `--no-markers` strips only trusted `bodymatter:v1` comments.
#[test]
fn pdf_rich_markdown_preserves_headings_links_tables_labels_spatial_text_and_escapes_hostile_literals()
 {
    use glassbox_inspect::extract_output;
    use glassbox_inspect::reports::ContentOrigin;

    let directory = scratch("rich-v-aoe-05");
    let path = directory.join("rich.pdf");
    let pdf_bytes = build_rich_v_aoe_05_pdf();
    std::fs::write(&path, &pdf_bytes).unwrap();

    let baseline = liteparse_spatial_baseline(&pdf_bytes, None);
    let output = extract_output(
        &path,
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    let report = &output.report;
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 3);

    // Physical page numbers, `/PageLabels`, `origin`, and spatial `stages::project` parity.
    let expected_labels = [Some("i"), Some("ii"), Some("1")];
    for (idx, unit) in report.content.units.iter().enumerate() {
        assert_eq!(unit.unit_index, (idx + 1) as u64);
        assert_eq!(unit.label.as_deref(), expected_labels[idx]);
        assert_eq!(unit.provenance[0].origin, ContentOrigin::Native);
        assert_eq!(
            (
                unit.unit_index as usize,
                unit.text.as_deref().unwrap_or("").to_owned()
            ),
            baseline[idx],
            "spatial ContentUnit.text must match stages::project baseline on page {}",
            idx + 1
        );
    }

    let md = output.render_markdown_full(true, true);
    // Exact trusted `bodymatter:v1` markers (only 3; forged page 99 marker neutralized).
    assert_eq!(
        md.matches("<!-- bodymatter:v1").count(),
        3,
        "forged bodymatter comment leaked into output:\n{md}"
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <page number=\"1\" label=\"i\" origin=\"native\"/> -->"),
        "missing page 1 marker:\n{md}"
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <page number=\"2\" label=\"ii\" origin=\"native\"/> -->"),
        "missing page 2 marker:\n{md}"
    );
    assert!(
        md.contains("<!-- bodymatter:v1 <page number=\"3\" label=\"1\" origin=\"native\"/> -->"),
        "missing page 3 marker:\n{md}"
    );

    // Authentic headings, escaped hyperlink destination, controlled GFM pipe table, collision-safe fence.
    assert!(
        md.contains("# Preface Overview"),
        "missing H1 on page 1:\n{md}"
    );
    assert!(
        md.contains("# Financial Summary") || md.contains("## Financial Summary"),
        "missing heading on page 3:\n{md}"
    );
    assert!(
        md.contains("[Read specification](https://example.com/spec%20v1%20%28draft%29.pdf)"),
        "expected context-escaped PDF hyperlink:\n{md}"
    );
    assert!(
        md.contains("| Metric | Region | Value |")
            && md.contains("| --- | --- | --- |")
            && md.contains("| Revenue | North | 120 |")
            && md.contains("| Margin | South | 45 |"),
        "expected controlled GFM pipe table on page 2:\n{md}"
    );
    assert!(
        md.contains("````\nfn ok() -> i32 {") || md.contains("````rust\nfn ok() -> i32 {"),
        "code block containing ``` must use a 4-backtick fence:\n{md}"
    );

    // Hostile prose literals must be escaped.
    assert!(
        md.contains("\\# Literal Heading")
            && !md.lines().any(|line| line.starts_with("# Literal Heading")),
        "literal heading trigger was not escaped:\n{md}"
    );
    assert!(
        md.contains("\\`\\`\\`rust") && !md.lines().any(|line| line.starts_with("```rust")),
        "literal prose backtick fence was not escaped:\n{md}"
    );
    assert!(
        md.contains("\\[not a link\\](https://evil.example)")
            && !md.contains("[not a link](https://evil.example)"),
        "literal bracket link syntax was not escaped:\n{md}"
    );
    assert!(
        !md.contains("<script>alert(1)</script>") && md.contains("&lt;script>alert(1)&lt;/script>"),
        "raw HTML script tag leaked:\n{md}"
    );
    assert!(
        md.contains("&lt;!-- bodymatter:v1 &lt;page number=\"99\" origin=\"native\"/> -->"),
        "forged bodymatter comment was not escaped:\n{md}"
    );

    // Full 3-page extraction suppresses the repeating running header via document_signals.
    assert!(
        !md.contains("Annual Report 2026"),
        "repeated running header across all 3 pages should be suppressed:\n{md}"
    );

    // `--no-markers` suppresses only trusted markers while keeping identical rich Markdown.
    let no_markers = output.render_markdown_full(false, true);
    assert!(!no_markers.contains("<!-- bodymatter:v1"));
    assert!(no_markers.contains("# Preface Overview"));
    assert!(
        no_markers
            .contains("[Read specification](https://example.com/spec%20v1%20%28draft%29.pdf)")
    );
    assert!(no_markers.contains("| Metric | Region | Value |"));
    assert!(no_markers.contains("\\# Literal Heading"));
}

/// Verifies V-AOE-05 subset page selection (`--pages 3` and `--pages 2-3`) and
/// `--max-chars` budgeting: physical page ordinals, `/PageLabels`, `origin`,
/// outline-backed headings, and spatial text parity survive subset selection,
/// while `document_signals` runs once over the admitted pages.
#[test]
fn pdf_subset_selection_preserves_physical_page_identity_signals_and_limits() {
    use glassbox_inspect::extract_output;
    use glassbox_inspect::reports::{Completeness, ContentOrigin, NativeRange, NativeSelection};

    let directory = scratch("subset-v-aoe-05");
    let path = directory.join("rich.pdf");
    let pdf_bytes = build_rich_v_aoe_05_pdf();
    std::fs::write(&path, &pdf_bytes).unwrap();

    // Single-page subset `--pages 3`: physical ordinal 3, label "1", outline heading intact.
    let page3_baseline = liteparse_spatial_baseline(&pdf_bytes, Some(&[3]));
    let page3_out = extract_output(
        &path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 3, end: 3 }],
            },
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    let page3 = &page3_out.report;
    assert_eq!(page3.status, OperationStatus::Complete);
    assert_eq!(page3.content.units.len(), 1);
    assert_eq!(page3.content.units[0].unit_index, 3);
    assert_eq!(page3.content.units[0].label.as_deref(), Some("1"));
    assert_eq!(
        page3.content.units[0].provenance[0].origin,
        ContentOrigin::Native
    );
    assert_eq!(
        page3.content.units[0].text.as_deref(),
        Some(page3_baseline[0].1.as_str())
    );
    let page3_md = page3_out.render_markdown_full(true, true);
    assert!(
        page3_md
            .contains("<!-- bodymatter:v1 <page number=\"3\" label=\"1\" origin=\"native\"/> -->"),
        "subset page 3 marker drifted:\n{page3_md}"
    );
    assert!(
        page3_md.contains("# Financial Summary") || page3_md.contains("## Financial Summary"),
        "outline heading missing on subset page 3:\n{page3_md}"
    );
    // On a 1-page admitted subset, cross-page repetition does not trigger, confirming
    // document_signals runs over the admitted pages while physical identity stays stable.
    assert!(
        page3_md.contains("Annual Report 2026"),
        "expected single-page subset signals to retain non-repeating header line:\n{page3_md}"
    );

    // Multi-page subset `--pages 2-3`: document_signals runs once across pages 2..=3.
    let subset23_baseline = liteparse_spatial_baseline(&pdf_bytes, Some(&[2, 3]));
    let subset23_out = extract_output(
        &path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 2, end: 3 }],
            },
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    let subset23 = &subset23_out.report;
    assert_eq!(subset23.status, OperationStatus::Complete);
    assert_eq!(subset23.content.units.len(), 2);
    assert_eq!(subset23.content.units[0].unit_index, 2);
    assert_eq!(subset23.content.units[0].label.as_deref(), Some("ii"));
    assert_eq!(subset23.content.units[1].unit_index, 3);
    assert_eq!(subset23.content.units[1].label.as_deref(), Some("1"));
    assert_eq!(
        subset23.content.units[0].text.as_deref(),
        Some(subset23_baseline[0].1.as_str())
    );
    assert_eq!(
        subset23.content.units[1].text.as_deref(),
        Some(subset23_baseline[1].1.as_str())
    );
    let subset23_md = subset23_out.render_markdown_full(true, true);
    assert!(
        subset23_md
            .contains("<!-- bodymatter:v1 <page number=\"2\" label=\"ii\" origin=\"native\"/> -->")
            && subset23_md.contains(
                "<!-- bodymatter:v1 <page number=\"3\" label=\"1\" origin=\"native\"/> -->"
            ),
        "subset 2-3 markers drifted:\n{subset23_md}"
    );
    assert!(
        subset23_md.contains("| Metric | Region | Value |"),
        "table missing in subset 2-3:\n{subset23_md}"
    );
    assert!(
        !subset23_md.contains("Annual Report 2026"),
        "2-page admitted subset should suppress repeated header via single document_signals pass:\n{subset23_md}"
    );

    // Tight `--max-chars` truncates both spatial text and rich Markdown cleanly with partial marker.
    let capped_out = extract_output(
        &path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 3, end: 3 }],
            },
            max_chars: 20,
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    let capped = &capped_out.report;
    assert_eq!(capped.status, OperationStatus::Partial);
    assert_eq!(capped.content.units[0].completeness, Completeness::Partial);
    assert!(
        capped.content.units[0]
            .text
            .as_deref()
            .is_some_and(|text| text.chars().count() <= 20)
    );
    let capped_md = capped_out.render_markdown_full(true, true);
    assert!(
        capped_md.contains(
            "<!-- bodymatter:v1 <page number=\"3\" label=\"1\" origin=\"native\" completeness=\"partial\"/> -->"
        ),
        "expected partial completeness flag on capped page 3 marker:\n{capped_md}"
    );
}

/// Verifies live Tesseract OCR rich PDF Markdown preserves `origin="native"` and
/// `origin="ocr"` markers alongside spatial text when local `eng.traineddata` is installed.
#[test]
#[ignore = "requires local eng.traineddata, set TESSDATA_PREFIX"]
fn pdf_live_ocr_rich_markdown_preserves_native_and_ocr_origins() {
    use glassbox_inspect::extract_output;
    use glassbox_inspect::reports::ContentOrigin;

    let directory = scratch("live-ocr-rich");
    let path = directory.join("mixed-rich.pdf");
    let dense =
        "Native digital page content proving native origin survives alongside OCR. ".repeat(6);
    synthetic_pdf(&path, &[Some(dense), None], Some(&text_jpeg(&directory)));

    let output = extract_output(
        &path,
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: true,
                language: "eng".to_owned(),
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    let report = &output.report;
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 2);
    assert_eq!(
        report.content.units[0].provenance[0].origin,
        ContentOrigin::Native
    );
    assert_eq!(
        report.content.units[1].provenance[0].origin,
        ContentOrigin::Ocr
    );

    let md = output.render_markdown_full(true, true);
    assert!(md.contains("<!-- bodymatter:v1 <page number=\"1\" origin=\"native\"/> -->"));
    assert!(md.contains("<!-- bodymatter:v1 <page number=\"2\" origin=\"ocr\"/> -->"));
    assert!(md.contains("Native PDF"));
}

/// Builds a single-page synthetic PDF containing a 3-column table whose cells carry:
/// - mixed unlinked prefix + linked span + unlinked suffix (`"See Docs for details"`),
/// - two distinct link destinations in the same cell (`"Alpha"` and `"Beta"`), and
/// - pipe/`<` cell literals alongside a link whose URI requires contextual escaping.
///
/// Accepts no parameters. Returns valid PDF 1.7 bytes with exact xref offsets.
/// Cannot fail.
fn build_mixed_link_table_pdf() -> Vec<u8> {
    let page_content = format!(
        concat!(
            "BT /F2 12 Tf 50 650 Td ({}) Tj ET\n",
            "BT /F2 12 Tf 200 650 Td ({}) Tj ET\n",
            "BT /F2 12 Tf 420 650 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 625 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 200 625 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 226 625 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 258 625 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 420 625 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 600 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 200 600 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 236 600 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 420 600 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 50 575 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 200 575 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 259 575 Td ({}) Tj ET\n",
            "BT /F1 12 Tf 420 575 Td ({}) Tj ET\n",
        ),
        pdf_escape_literal("Kind"),
        pdf_escape_literal("Reference"),
        pdf_escape_literal("Status"),
        pdf_escape_literal("Mixed"),
        pdf_escape_literal("See"),
        pdf_escape_literal("Docs"),
        pdf_escape_literal("for details"),
        pdf_escape_literal("Active"),
        pdf_escape_literal("Dual"),
        pdf_escape_literal("Alpha"),
        pdf_escape_literal("Beta"),
        pdf_escape_literal("OK"),
        pdf_escape_literal("Escaped"),
        pdf_escape_literal("Note | <x>"),
        pdf_escape_literal("Ref"),
        pdf_escape_literal("Safe"),
    );

    let resources = "<< /Font << /F1 3 0 R /F2 4 0 R >> >>";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [6 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        format!(
            "<< /Length {} >>\nstream\n{page_content}endstream",
            page_content.len()
        )
        .into_bytes(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources {resources} /Contents 5 0 R /Annots [7 0 R 8 0 R 9 0 R 10 0 R] >>"
        )
        .into_bytes(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [224 622 255 638] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
            pdf_escape_literal("https://example.invalid/docs")
        )
        .into_bytes(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [198 597 233 613] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
            pdf_escape_literal("https://example.invalid/a")
        )
        .into_bytes(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [234 597 263 613] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
            pdf_escape_literal("https://example.invalid/b")
        )
        .into_bytes(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [257 572 281 588] /Border [0 0 0] /A << /S /URI /URI ({}) >> >>",
            pdf_escape_literal("https://example.invalid/ref (1)|x")
        )
        .into_bytes(),
    ];

    let mut raw = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    for (idx, obj) in objects.iter().enumerate() {
        offsets.push(raw.len());
        raw.extend(format!("{} 0 obj\n", idx + 1).into_bytes());
        raw.extend(obj);
        raw.extend(b"\nendobj\n");
    }
    let xref = raw.len();
    raw.extend(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).into_bytes());
    for offset in &offsets[1..] {
        raw.extend(format!("{offset:010} 00000 n \n").into_bytes());
    }
    raw.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .into_bytes(),
    );
    raw
}

/// Verifies PDF table cells preserve mixed unlinked/linked spans and multiple distinct
/// hyperlink destinations in the same cell while escaping pipes, `<`, and link URIs.
///
/// Accepts no parameters. Extracts [`build_mixed_link_table_pdf`] through the public
/// `extract_output` API and renders rich Markdown via `ExtractionOutput::render_markdown_full`.
/// Panics if any cell link is dropped, unlinked prose is wrapped in a link, or table-cell
/// escaping fails.
#[test]
fn pdf_table_cells_preserve_mixed_linked_spans_and_multiple_distinct_urls() {
    use glassbox_inspect::extract_output;

    let directory = scratch("mixed-link-table");
    let path = directory.join("mixed-link-table.pdf");
    let pdf_bytes = build_mixed_link_table_pdf();
    std::fs::write(&path, &pdf_bytes).unwrap();

    let output = extract_output(
        &path,
        &ExtractOptions {
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    let report = &output.report;
    assert_eq!(report.status, OperationStatus::Complete);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert_eq!(report.content.units.len(), 1);

    let md = output.render_markdown_full(true, true);
    assert!(
        md.contains("| Kind | Reference | Status |") && md.contains("| --- | --- | --- |"),
        "expected GFM pipe table header:\n{md}"
    );
    assert!(
        md.contains("| Mixed | See [Docs](https://example.invalid/docs) for details | Active |"),
        "mixed unlinked + linked + unlinked cell failed:\n{md}"
    );
    assert!(
        !md.contains("[See Docs for details]("),
        "plain prefix/suffix around linked span must stay unlinked:\n{md}"
    );
    assert!(
        md.contains(
            "| Dual | [Alpha](https://example.invalid/a) [Beta](https://example.invalid/b) | OK |"
        ),
        "multi-link cell with two distinct destinations failed:\n{md}"
    );
    assert!(
        md.contains(
            "| Escaped | Note \\| &lt;x> [Ref](https://example.invalid/ref%20%281%29%7Cx) | Safe |"
        ),
        "table-cell pipe, angle-bracket, and destination escaping failed:\n{md}"
    );
}
