//! Module: glassbox-inspect Apple iWork embedded-preview reader.
//! File: iwork.rs.
//! Responsibility: Extract bounded QuickLook derived previews for iWork packages using
//! pure-Rust PDF/text decoding without emitting native document pages or running local OCR.
use crate::{
    InspectOptions, InspectReport,
    archive::Archive,
    reports::{
        Completeness, ContentOrigin, ContentUnit, Diagnostic, DiagnosticSeverity, DiagnosticStage,
        ExtractionProvenance, FactSource, NativeUnit,
    },
};
use serde::Serialize;
use std::io::{Read, Seek};

/// Maximum Unicode scalar characters retained from one embedded iWork preview.
const IWORK_PREVIEW_MAX_CHARS: usize = 4_000;

/// Metadata describing an embedded QuickLook preview inside an iWork package.
#[derive(Debug, Serialize)]
pub struct DerivedPreview {
    pub source_part: String,
    pub content_type: &'static str,
    pub partial: bool,
}

/// Reports whether a ZIP central directory contains a structural Apple iWork marker.
///
/// Accepts the archive entry names collected from the ZIP central directory.
/// Returns `true` when at least one entry matches an Apple iWork package layout
/// marker (`Index/*.iwa`, `index.xml`, `index.apxl`, `QuickLook/*`,
/// `preview.png`, or `preview.jpg`), and `false` for generic ZIP archives
/// lacking iWork structure. Performs no I/O and cannot fail.
pub(crate) fn has_iwork_marker(names: &[String]) -> bool {
    names.iter().any(|name| {
        (name.starts_with("Index/") && name.ends_with(".iwa"))
            || name
                .rsplit('/')
                .next()
                .is_some_and(|leaf| leaf.eq_ignore_ascii_case("Index.zip"))
            || matches!(
                name.as_str(),
                "index.xml" | "index.apxl" | "preview.png" | "preview.jpg"
            )
            || name.starts_with("QuickLook/")
    })
}

/// Extracts a bounded QuickLook preview for `.pages`, `.numbers`, and `.key` packages.
///
/// Accepts an open ZIP archive over any seekable reader, destination report, and extraction
/// options. Returns `false` when the extension is not `pages`, `numbers`, or `key`, or when
/// the archive lacks a structural iWork marker. For usable text or pure-Rust PDF previews,
/// emits one bounded [`NativeUnit::DatasetPreview`] unit (1 page, <= 4000 chars) without
/// leaking PDF-only `page_count` or `PhysicalPage` identity. For image-only or OCR-needed
/// previews on canonical extraction, emits `unsupported` (`extraction_unsupported = true`)
/// with a `needs_ocr` warning directing callers to OCR on the embedded preview.
pub(crate) fn inspect<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> bool {
    inspect_with_limits(archive, report, options, None)
}

/// Calls the shared pure-Rust PDF preview extractor with either production or explicit GFM limits.
fn extract_preview_pdf(
    bytes: &[u8],
    max_chars: usize,
    retention_limits: Option<crate::pdf::PdfRetentionLimits>,
) -> Result<crate::pdf::IworkPdfPreviewOutcome, String> {
    match retention_limits {
        Some(limits) => {
            crate::pdf::extract_iwork_preview_bytes_with_limits(bytes, max_chars, limits)
        }
        None => crate::pdf::extract_iwork_preview_bytes(bytes, max_chars),
    }
}

/// Records typed safety-limit diagnostics and resource-cap state when embedded PDF preview
/// retention or character budgeting clips page-1 text.
fn record_pdf_preview_limits(
    report: &mut InspectReport,
    name: &str,
    max_chars: usize,
    retention: crate::pdf_gfm::PdfRetentionOutcome,
    budget_truncated: bool,
    unit_index: Option<u64>,
) {
    if retention.is_truncated() {
        let terminal = crate::office_admission::TerminalOutcome::ResourceCap {
            code: "pdf_gfm_retention_limit",
            message: format!(
                "iWork embedded PDF preview `{name}` exceeded PDF Markdown retention safety limit ({}); retained bounded partial preview",
                retention.reason_summary()
            ),
        };
        report
            .structured_diagnostics
            .push(terminal.to_diagnostic(unit_index));
        report.terminal_outcome = Some(terminal);
        report.text.truncated = true;
    }
    if budget_truncated {
        let terminal = crate::office_admission::TerminalOutcome::ResourceCap {
            code: "content_limit",
            message: format!(
                "iWork embedded PDF preview `{name}` was truncated to the {max_chars}-character preview budget"
            ),
        };
        report
            .structured_diagnostics
            .push(terminal.to_diagnostic(unit_index));
        if report.terminal_outcome.is_none() {
            report.terminal_outcome = Some(terminal);
        }
        report.text.truncated = true;
    }
}

/// Extracts a bounded QuickLook preview for `.pages`, `.numbers`, and `.key` packages
/// with optional explicit PDF GFM retention limits.
fn inspect_with_limits<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
    retention_limits: Option<crate::pdf::PdfRetentionLimits>,
) -> bool {
    if !matches!(
        report.format.extension.as_str(),
        "pages" | "numbers" | "key"
    ) || !has_iwork_marker(&archive.names)
    {
        return false;
    }
    // Prefer native pure-Rust `.iwa` decoding for modern 2013+ iWork packages when present
    // (extracting Pages & Keynote in full and Numbers under the 6x256 bounded preview ceiling).
    // Packages lacking `.iwa` streams fall through to the existing QuickLook preview path.
    if retention_limits.is_none()
        && crate::iwork_native::extract_native_iwa(archive, report, options)
    {
        if options.native_selection.is_none() && report.markdown.content.is_empty() {
            let text = report.text.content.clone();
            if !text.is_empty() {
                if report.format.extension == "numbers" {
                    crate::markdown::append(report, &text, options, "native_structure");
                } else {
                    crate::markdown::append(
                        report,
                        &crate::markdown::escape(&text),
                        options,
                        "text_fallback",
                    );
                }
            }
            if report.markdown.basis.is_empty() {
                report.markdown.basis = "native_structure";
            }
            report.markdown.truncated |= report.text.truncated;
        }
        return true;
    }
    for name in [
        "QuickLook/Preview.pdf",
        "QuickLook/Preview.txt",
        "QuickLook/Preview.png",
        "QuickLook/Preview.jpg",
        "preview.png",
        "preview.jpg",
        "QuickLook/Thumbnail.jpg",
    ] {
        match archive.read(name) {
            Ok(Some(bytes)) => {
                let pdf = name.ends_with(".pdf");
                let text = name.ends_with(".txt");
                report.derived_preview = Some(DerivedPreview {
                    source_part: name.into(),
                    content_type: if pdf {
                        "application/pdf"
                    } else if text {
                        "text/plain"
                    } else {
                        "image"
                    },
                    partial: true,
                });
                let max_chars = options.max_chars.min(IWORK_PREVIEW_MAX_CHARS);

                if let Some(selection) = &options.native_selection {
                    if !pdf && !text {
                        // Image-only iWork preview requires OCR; do not run local OCR in extract.
                        crate::selection::unsupported(report);
                        report.extraction_unsupported = true;
                        report.structured_diagnostics.push(Diagnostic {
                            stage: DiagnosticStage::Ocr,
                            severity: DiagnosticSeverity::Warning,
                            code: "needs_ocr".into(),
                            message: format!(
                                "iWork embedded preview `{name}` is image-only and requires OCR on the embedded preview"
                            ),
                            unit_index: None,
                        });
                        return true;
                    }

                    let plan_result =
                        crate::selection::begin(report, selection, NativeUnit::DatasetPreview, 1);
                    report.native_available.source = FactSource::DerivedPreview;
                    report.native_available.completeness = Completeness::Partial;
                    report.text.origin = "embedded_preview".into();
                    report.text.truncated = true;
                    let Ok(plan) = plan_result else {
                        return true;
                    };
                    if !plan.contains(1) {
                        return true;
                    }

                    let preview_text = if pdf {
                        match extract_preview_pdf(&bytes, max_chars, retention_limits) {
                            Ok(crate::pdf::IworkPdfPreviewOutcome::Usable {
                                text: extracted_text,
                                retention,
                                budget_truncated,
                            }) => {
                                record_pdf_preview_limits(
                                    report,
                                    name,
                                    max_chars,
                                    retention,
                                    budget_truncated,
                                    Some(1),
                                );
                                extracted_text
                            }
                            Ok(crate::pdf::IworkPdfPreviewOutcome::NeedsOcr) => {
                                // Embedded PDF preview page 1 is scanned / needs OCR.
                                crate::selection::unsupported(report);
                                report.extraction_unsupported = true;
                                report.structured_diagnostics.push(Diagnostic {
                                    stage: DiagnosticStage::Ocr,
                                    severity: DiagnosticSeverity::Warning,
                                    code: "needs_ocr".into(),
                                    message: format!(
                                        "iWork embedded preview `{name}` requires OCR on the embedded preview"
                                    ),
                                    unit_index: None,
                                });
                                return true;
                            }
                            Err(error) => {
                                report.error("iwork_preview", error);
                                return true;
                            }
                        }
                    } else {
                        match std::str::from_utf8(&bytes) {
                            Ok(raw) => raw.chars().take(max_chars).collect(),
                            Err(error) => {
                                report.error("iwork_preview", error);
                                return true;
                            }
                        }
                    };

                    report.native_units.push(ContentUnit {
                        unit_index: 1,
                        unit: NativeUnit::DatasetPreview,
                        source_part: Some(name.into()),
                        label: None,
                        marker_index: None,
                        start_ms: None,
                        end_ms: None,
                        status: None,
                        text: Some(preview_text),
                        rows: Vec::new(),
                        provenance: vec![ExtractionProvenance {
                            reader: "iwork-preview".into(),
                            stage: "embedded-preview".into(),
                            source: FactSource::DerivedPreview,
                            origin: ContentOrigin::DerivedPreview,
                            ocr: None,
                        }],
                        completeness: Completeness::Partial,
                    });
                    return true;
                }

                // Transitional legacy path (`native_selection == None`).
                let mut preview_options = options.clone();
                preview_options.max_pages = Some(options.max_pages.unwrap_or(1).min(1));
                preview_options.max_units = options.max_units.min(1);
                preview_options.max_chars = max_chars;
                preview_options.native_selection = None;
                crate::markdown::append(
                    report,
                    &format!(
                        "> Partial iWork preview from {name}. Original document structure was not decoded.\n\n> Bounded embedded preview: first page/image, at most 4000 characters.\n\n"
                    ),
                    &preview_options,
                    "",
                );
                if pdf {
                    match extract_preview_pdf(&bytes, max_chars, retention_limits) {
                        Ok(crate::pdf::IworkPdfPreviewOutcome::Usable {
                            text: extracted_text,
                            retention,
                            budget_truncated,
                        }) => {
                            record_pdf_preview_limits(
                                report,
                                name,
                                max_chars,
                                retention,
                                budget_truncated,
                                None,
                            );
                            if !extracted_text.is_empty() {
                                report.append_text(&extracted_text, preview_options.max_chars);
                                crate::markdown::append(
                                    report,
                                    &crate::markdown::escape(&report.text.content),
                                    &preview_options,
                                    "text_fallback",
                                );
                            }
                        }
                        Ok(crate::pdf::IworkPdfPreviewOutcome::NeedsOcr) => {}
                        Err(error) => report.error("iwork_preview", error),
                    }
                } else if text {
                    match std::str::from_utf8(&bytes) {
                        Ok(text) => {
                            report.append_text(text, preview_options.max_chars);
                            crate::markdown::append(
                                report,
                                &crate::markdown::escape(&report.text.content),
                                &preview_options,
                                "text_fallback",
                            );
                        }
                        Err(error) => report.error("iwork_preview", error),
                    }
                } else {
                    preview_options.thumbnail = None;
                    crate::images::inspect_bytes(&bytes, report, &preview_options);
                    crate::thumbnail::write(
                        std::io::Cursor::new(bytes),
                        "embedded",
                        options,
                        report,
                    );
                }
                if report.markdown.basis.is_empty() {
                    report.markdown.basis = "text_fallback";
                }
                report.text.origin = "embedded_preview".into();
                report.text.truncated = true;
                return true;
            }
            Ok(None) => {}
            Err(error) => {
                report.error("iwork_preview", error);
                return true;
            }
        }
    }
    report.error(
        "iwork_preview",
        "no supported embedded QuickLook preview; native IWA extraction is unavailable",
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::PdfRetentionLimits;
    use crate::reports::{ExtractOptions, NativeSelection, OmissionStatus, OperationStatus};
    use std::io::{Cursor, Write};

    fn build_iwork_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut cursor);
            for (name, bytes) in entries {
                writer
                    .start_file(
                        *name,
                        zip::write::SimpleFileOptions::default()
                            .compression_method(zip::CompressionMethod::Stored),
                    )
                    .unwrap();
                writer.write_all(bytes).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    fn build_digital_pdf(lines: &[&str]) -> Vec<u8> {
        let mut stream_body = String::new();
        for (idx, line) in lines.iter().enumerate() {
            let y = 740 - (idx as i32 * 40);
            let escaped = line
                .replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)");
            stream_body.push_str(&format!("BT /F1 12 Tf 50 {y} Td ({escaped}) Tj ET\n"));
        }
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>"
                .to_vec(),
            format!(
                "<< /Length {} >>\nstream\n{stream_body}endstream",
                stream_body.len()
            )
            .into_bytes(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = vec![0usize];
        for (idx, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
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

    fn build_scanned_pdf() -> Vec<u8> {
        let content = b"q 600 0 0 800 0 0 cm /Scan Do Q";
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 600 800] >>".to_vec(),
            b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\nstream\n\xff\xff\xff\nendstream"
                .to_vec(),
            b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Scan 3 0 R >> >> /Contents 5 0 R >>"
                .to_vec(),
            format!(
                "<< /Length {} >>\nstream\n{}\nendstream",
                content.len(),
                std::str::from_utf8(content).unwrap()
            )
            .into_bytes(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = vec![0usize];
        for (idx, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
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

    struct IworkTestResult {
        derived_preview: Option<DerivedPreview>,
        legacy_pdf_leaked: bool,
        legacy_counts_pages: Option<usize>,
        report: crate::reports::ExtractReport,
    }

    fn run_iwork_canonical(
        zip_bytes: &[u8],
        max_chars: usize,
        retention_limits: Option<PdfRetentionLimits>,
    ) -> IworkTestResult {
        let meta = crate::inspect_bytes(
            zip_bytes,
            "sample.pages",
            &crate::ByteInspectOptions::default(),
        );
        let mut legacy = InspectReport::default();
        legacy.format.extension = "pages".into();
        let mut archive = Archive::open_reader(
            Cursor::new(zip_bytes.to_vec()),
            zip_bytes.len() as u64,
            &mut legacy,
        )
        .unwrap();
        let options = InspectOptions {
            native_selection: Some(NativeSelection::All),
            max_chars,
            ..InspectOptions::default()
        };
        assert!(inspect_with_limits(
            &mut archive,
            &mut legacy,
            &options,
            retention_limits,
        ));
        let derived_preview = legacy.derived_preview.take();
        let legacy_pdf_leaked = legacy.pdf.is_some();
        let legacy_counts_pages = legacy.counts.pages;
        let extract_opts = ExtractOptions {
            selection: NativeSelection::All,
            max_chars,
            ..ExtractOptions::default()
        };
        let report = crate::selection::assemble_output(meta, legacy, &extract_opts).into_report();
        IworkTestResult {
            derived_preview,
            legacy_pdf_leaked,
            legacy_counts_pages,
            report,
        }
    }

    #[test]
    fn iwork_pdf_preview_intact_clipped_empty_clipped_and_scanned_preserve_identity_and_limits() {
        let digital_pdf = build_digital_pdf(&[
            "First paragraph of embedded iWork PDF preview.",
            "Second paragraph for event retention boundary checks.",
        ]);
        let digital_zip = build_iwork_zip(&[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &digital_pdf),
        ]);

        // (a) Intact digital preview: DatasetPreview + DerivedPreview, no pdf_gfm_retention_limit,
        // no PDF-only page_count or PhysicalPage leakage.
        let intact = run_iwork_canonical(&digital_zip, 4000, None);
        assert!(!intact.legacy_pdf_leaked);
        assert_eq!(intact.legacy_counts_pages, None);
        let dp = intact.derived_preview.expect("derived_preview present");
        assert_eq!(dp.source_part, "QuickLook/Preview.pdf");
        assert_eq!(dp.content_type, "application/pdf");
        assert!(dp.partial);
        assert_eq!(intact.report.status, OperationStatus::Partial);
        assert_eq!(intact.report.selection.unit, NativeUnit::DatasetPreview);
        assert_eq!(intact.report.content.units.len(), 1);
        assert_eq!(
            intact.report.content.units[0].unit,
            NativeUnit::DatasetPreview
        );
        assert!(
            intact.report.content.units[0]
                .text
                .as_deref()
                .unwrap_or("")
                .contains("First paragraph of embedded iWork PDF preview.")
        );
        assert!(
            !intact.report.diagnostics.iter().any(|d| matches!(
                d.code.as_str(),
                "pdf_gfm_retention_limit" | "content_limit" | "needs_ocr"
            )),
            "unexpected diagnostics on intact preview: {:?}",
            intact.report.diagnostics
        );
        let intact_v3 = serde_json::to_value(intact.report.to_v3(false)).unwrap();
        assert!(intact_v3.get("page_count").is_none());
        assert!(intact_v3.get("pages_needing_ocr").is_none());

        // (b) Clipped with remaining text (byte limit and event limit): preserves DatasetPreview +
        // DerivedPreview + SafetyLimit + pdf_gfm_retention_limit warning + status Partial.
        for (label, limits, expected_reason) in [
            (
                "byte_limit",
                PdfRetentionLimits {
                    max_extracted_bytes: 20,
                    ..PdfRetentionLimits::default()
                },
                "byte_limit",
            ),
            (
                "event_limit",
                PdfRetentionLimits {
                    max_gfm_events: 3,
                    ..PdfRetentionLimits::default()
                },
                "event_limit",
            ),
        ] {
            let clipped = run_iwork_canonical(&digital_zip, 4000, Some(limits));
            assert!(!clipped.legacy_pdf_leaked, "{label}");
            assert_eq!(clipped.legacy_counts_pages, None, "{label}");
            let dp = clipped.derived_preview.expect("derived_preview present");
            assert_eq!(dp.source_part, "QuickLook/Preview.pdf", "{label}");
            assert_eq!(dp.content_type, "application/pdf", "{label}");
            assert!(dp.partial, "{label}");
            assert_eq!(clipped.report.status, OperationStatus::Partial, "{label}");
            assert_eq!(
                clipped.report.completeness,
                Completeness::Partial,
                "{label}"
            );
            assert_eq!(
                clipped.report.selection.omitted,
                OmissionStatus::SafetyLimit,
                "{label}"
            );
            assert_eq!(
                clipped.report.selection.unit,
                NativeUnit::DatasetPreview,
                "{label}"
            );
            assert_eq!(clipped.report.content.units.len(), 1, "{label}");
            assert_eq!(
                clipped.report.content.units[0].unit,
                NativeUnit::DatasetPreview,
                "{label}"
            );
            let retained = clipped.report.content.units[0]
                .text
                .as_deref()
                .unwrap_or("");
            assert!(
                !retained.is_empty(),
                "{label}: expected partial retained text"
            );
            assert!(
                clipped.report.diagnostics.iter().any(|d| {
                    d.stage == DiagnosticStage::Extraction
                        && d.severity == DiagnosticSeverity::Warning
                        && d.code == "pdf_gfm_retention_limit"
                        && d.unit_index == Some(1)
                        && d.message.contains(expected_reason)
                }),
                "{label}: expected pdf_gfm_retention_limit ({expected_reason}), got {:?}",
                clipped.report.diagnostics
            );
            assert!(
                !clipped
                    .report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "needs_ocr"),
                "{label}: clipped preview must not emit needs_ocr"
            );
        }

        // (c) Clipped to empty (depth cap, event cap, byte cap removing EVERY retained fragment):
        // STILL produces Partial + SafetyLimit + DatasetPreview(text: Some("")) +
        // pdf_gfm_retention_limit, and NEVER falsely emits unsupported / needs_ocr!
        for (label, limits, expected_reason) in [
            (
                "depth_empty",
                PdfRetentionLimits {
                    max_gfm_depth: 1,
                    ..PdfRetentionLimits::default()
                },
                "depth_limit",
            ),
            (
                "event_empty",
                PdfRetentionLimits {
                    max_gfm_events: 1,
                    ..PdfRetentionLimits::default()
                },
                "event_limit",
            ),
            (
                "byte_empty",
                PdfRetentionLimits {
                    max_extracted_bytes: 0,
                    ..PdfRetentionLimits::default()
                },
                "byte_limit",
            ),
        ] {
            let empty_clipped = run_iwork_canonical(&digital_zip, 4000, Some(limits));
            assert!(!empty_clipped.legacy_pdf_leaked, "{label}");
            assert_eq!(empty_clipped.legacy_counts_pages, None, "{label}");
            assert_eq!(
                empty_clipped.report.status,
                OperationStatus::Partial,
                "{label}: clipped-to-empty preview must not become unsupported"
            );
            assert_eq!(
                empty_clipped.report.completeness,
                Completeness::Partial,
                "{label}"
            );
            assert_eq!(
                empty_clipped.report.selection.omitted,
                OmissionStatus::SafetyLimit,
                "{label}"
            );
            assert_eq!(
                empty_clipped.report.selection.unit,
                NativeUnit::DatasetPreview,
                "{label}"
            );
            assert_eq!(empty_clipped.report.content.units.len(), 1, "{label}");
            assert_eq!(
                empty_clipped.report.content.units[0].unit,
                NativeUnit::DatasetPreview,
                "{label}"
            );
            assert_eq!(
                empty_clipped.report.content.units[0].text.as_deref(),
                Some(""),
                "{label}"
            );
            assert!(
                empty_clipped.report.diagnostics.iter().any(|d| {
                    d.stage == DiagnosticStage::Extraction
                        && d.severity == DiagnosticSeverity::Warning
                        && d.code == "pdf_gfm_retention_limit"
                        && d.unit_index == Some(1)
                        && d.message.contains(expected_reason)
                }),
                "{label}: expected pdf_gfm_retention_limit ({expected_reason}), got {:?}",
                empty_clipped.report.diagnostics
            );
            assert!(
                !empty_clipped
                    .report
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "needs_ocr"),
                "{label}: clipped-to-empty preview must never emit needs_ocr"
            );
        }

        // (d) Caller max_chars = 0 clipping every fragment to empty also stays Partial + SafetyLimit.
        let zero_budget = run_iwork_canonical(&digital_zip, 0, None);
        assert_eq!(zero_budget.report.status, OperationStatus::Partial);
        assert_eq!(
            zero_budget.report.selection.omitted,
            OmissionStatus::SafetyLimit
        );
        assert_eq!(zero_budget.report.content.units.len(), 1);
        assert_eq!(
            zero_budget.report.content.units[0].unit,
            NativeUnit::DatasetPreview
        );
        assert_eq!(
            zero_budget.report.content.units[0].text.as_deref(),
            Some("")
        );
        assert!(zero_budget.report.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Extraction
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "content_limit"
                && d.unit_index == Some(1)
        }));
        assert!(
            !zero_budget
                .report
                .diagnostics
                .iter()
                .any(|d| d.code == "needs_ocr")
        );

        // (e) Transitional legacy path (`native_selection == None`) also records retention warning.
        let mut transitional = InspectReport::default();
        transitional.format.extension = "pages".into();
        let digital_len = digital_zip.len() as u64;
        let mut archive =
            Archive::open_reader(Cursor::new(digital_zip), digital_len, &mut transitional).unwrap();
        let legacy_opts = InspectOptions {
            native_selection: None,
            ..InspectOptions::default()
        };
        assert!(inspect_with_limits(
            &mut archive,
            &mut transitional,
            &legacy_opts,
            Some(PdfRetentionLimits {
                max_gfm_depth: 1,
                ..PdfRetentionLimits::default()
            }),
        ));
        assert!(transitional.text.truncated);
        assert!(
            transitional
                .derived_preview
                .as_ref()
                .is_some_and(|d| d.partial)
        );
        assert!(transitional.structured_diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Extraction
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "pdf_gfm_retention_limit"
                && d.message.contains("depth_limit")
        }));

        // (f) True scanned / image-only PDF preview still emits unsupported + needs_ocr.
        let scanned_pdf = build_scanned_pdf();
        let scanned_zip = build_iwork_zip(&[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &scanned_pdf),
        ]);
        let scanned = run_iwork_canonical(&scanned_zip, 4000, None);
        assert_eq!(scanned.report.status, OperationStatus::Unsupported);
        assert_eq!(scanned.report.completeness, Completeness::Unavailable);
        assert!(scanned.report.content.units.is_empty());
        assert!(scanned.report.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Ocr
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "needs_ocr"
        }));
    }
}
