// Module: glassbox-inspect integration tests.
// File: archives.rs.
// Responsibility: Exercise archive preview and bounds behavior without changing reader behavior.
use glassbox_inspect::{InspectOptions, extract_transitional as inspect};
use std::{io::Write, path::PathBuf};

fn archive(extension: &str, entries: &[(&str, &[u8])]) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "archive-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join(format!("sample.{extension}"));
    let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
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
    path
}

#[test]
fn word_preview_stops_after_five_sections_and_full_extract_reads_all() {
    let paragraphs: String = (1..=6)
        .map(|i| {
            let section = if i < 6 {
                "<w:pPr><w:sectPr/></w:pPr>"
            } else {
                ""
            };
            format!("<w:p>{section}<w:r><w:t>Section{i}</w:t></w:r></w:p>")
        })
        .collect();
    let xml = format!(
        r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{paragraphs}<w:sectPr/></w:body></w:document>"#
    );
    let path = archive("docx", &[
        ("[Content_Types].xml", br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#),
        ("word/document.xml", xml.as_bytes()),
    ]);
    let preview = inspect(&path, &InspectOptions::default());
    assert!(preview.errors.is_empty(), "{:?}", preview.errors);
    assert_eq!(preview.counts.paragraphs, Some(6));
    assert!(preview.text.content.contains("Section5"));
    assert!(!preview.text.content.contains("Section6"));
    assert!(!preview.markdown.content.contains("Section6"));
    assert!(preview.text.truncated);
    let full = inspect(
        &path,
        &InspectOptions {
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(full.errors.is_empty(), "{:?}", full.errors);
    assert!(full.text.content.contains("Section6"));
    assert!(full.markdown.content.contains("Section6"));
    assert!(!full.text.truncated);
}

#[test]
fn odf_document_previews_stop_at_five_units_without_limiting_full_text() {
    for (ext, mime, body, unit) in [
        ("odp", "presentation", "presentation", "draw:page"),
        ("odt", "text", "text", "text:section"),
    ] {
        let units: String = (1..=6)
            .map(|i| format!("<{unit}><text:p>Unit{i}</text:p></{unit}>"))
            .collect();
        let content = format!(
            r#"<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"><office:body><office:{body}>{units}</office:{body}></office:body></office:document-content>"#
        );
        let mime = format!("application/vnd.oasis.opendocument.{mime}");
        let path = archive(
            ext,
            &[
                ("mimetype", mime.as_bytes()),
                ("content.xml", content.as_bytes()),
            ],
        );
        let preview = inspect(&path, &InspectOptions::default());
        assert!(preview.errors.is_empty(), "{ext}: {:?}", preview.errors);
        assert!(preview.text.content.contains("Unit5"));
        assert!(!preview.text.content.contains("Unit6"), "{ext}");
        assert!(!preview.markdown.content.contains("Unit6"), "{ext}");
        assert!(preview.text.truncated);
        let full = inspect(
            &path,
            &InspectOptions {
                max_pages: None,
                ..Default::default()
            },
        );
        assert!(full.errors.is_empty(), "{ext}: {:?}", full.errors);
        assert!(full.text.content.contains("Unit6"), "{ext}");
        assert!(!full.text.truncated);
    }
}

#[test]
fn presentation_preview_reads_five_slides_and_full_extract_reads_all() {
    let mut ids = String::new();
    let mut rels = String::new();
    let mut entries = vec![(
        "[Content_Types].xml".to_string(),
        br#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/></Types>"#.to_vec(),
    )];
    for index in 1..=6 {
        ids.push_str(&format!(r#"<p:sldId id="{index}" r:id="rId{index}"/>"#));
        rels.push_str(&format!(r#"<Relationship Id="rId{index}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/s{index}.xml"/>"#));
        entries.push((
            format!("ppt/slides/s{index}.xml"),
            format!(r#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>Slide{index}</a:t></a:r></a:p></p:sld>"#).into_bytes(),
        ));
    }
    entries.push(("ppt/presentation.xml".to_string(), format!(r#"<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst>{ids}</p:sldIdLst></p:presentation>"#).into_bytes()));
    entries.push(("ppt/_rels/presentation.xml.rels".to_string(), format!(r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>"#).into_bytes()));
    let entries: Vec<_> = entries
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let path = archive("pptx", &entries);
    let preview = inspect(&path, &InspectOptions::default());
    assert!(preview.errors.is_empty(), "{:?}", preview.errors);
    assert_eq!(preview.counts.slides, Some(6));
    assert!(preview.text.content.contains("Slide5"));
    assert!(!preview.text.content.contains("Slide6"));
    assert!(!preview.markdown.content.contains("Slide6"));
    assert!(preview.text.truncated);
    let full = inspect(
        &path,
        &InspectOptions {
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(full.errors.is_empty(), "{:?}", full.errors);
    assert!(full.text.content.contains("Slide6"));
    assert!(!full.text.truncated);
}

#[test]
fn epub_preview_reads_five_spine_items_and_full_extract_reads_all() {
    let mut manifest = String::new();
    let mut spine = String::new();
    let mut entries = vec![
        ("mimetype".to_string(), b"application/epub+zip".to_vec()),
        (
            "META-INF/container.xml".to_string(),
            br#"<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#.to_vec(),
        ),
    ];
    for index in 1..=6 {
        manifest.push_str(&format!(
            r#"<item id="c{index}" href="c{index}.xhtml" media-type="application/xhtml+xml"/>"#
        ));
        spine.push_str(&format!(r#"<itemref idref="c{index}"/>"#));
        entries.push((
            format!("c{index}.xhtml"),
            format!(r#"<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Chapter{index}</p></body></html>"#).into_bytes(),
        ));
    }
    entries.push((
        "book.opf".to_string(),
        format!(r#"<package xmlns="http://www.idpf.org/2007/opf"><metadata/><manifest>{manifest}</manifest><spine>{spine}</spine></package>"#).into_bytes(),
    ));
    let entries: Vec<_> = entries
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let path = archive("epub", &entries);
    let preview = inspect(&path, &InspectOptions::default());
    assert!(preview.errors.is_empty(), "{:?}", preview.errors);
    assert_eq!(preview.counts.spine_items, Some(6));
    assert!(preview.text.content.contains("Chapter5"));
    assert!(!preview.text.content.contains("Chapter6"));
    assert!(!preview.markdown.content.contains("Chapter6"));
    assert!(preview.text.truncated);
    let full = inspect(
        &path,
        &InspectOptions {
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(full.errors.is_empty(), "{:?}", full.errors);
    assert!(full.text.content.contains("Chapter6"));
    assert!(full.markdown.content.contains("Chapter6"));
    assert!(!full.text.truncated);
}

#[test]
fn cbz_skips_macos_metadata_without_dropping_real_pages() {
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(64, 80)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let path = archive(
        "cbz",
        &[
            ("__MACOSX/cover.png", b"macOS metadata"),
            ("nested/__MACOSX/cover.png", b"macOS metadata"),
            ("._cover.png", b"AppleDouble metadata"),
            ("nested/._page.png", b"AppleDouble metadata"),
            (".DS_Store", b"Finder metadata"),
            ("cover.png", png.get_ref()),
            ("pages/02.png", png.get_ref()),
            ("pages/__MACOSXish.png", png.get_ref()),
        ],
    );
    let r = inspect(&path, &InspectOptions::default());
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.entries, Some(8));
    assert_eq!(r.counts.pages, Some(3));
    assert_eq!(
        r.pages
            .iter()
            .map(|p| p.source_part.as_str())
            .collect::<Vec<_>>(),
        ["cover.png", "pages/02.png", "pages/__MACOSXish.png"]
    );
    assert_eq!(r.pages[0].width, Some(64));
    assert_eq!(r.pages[2].height, Some(80));
    assert!(
        r.claims
            .iter()
            .any(|c| c.key == "cover_entry" && c.value == "cover.png")
    );
}

#[test]
fn zip_markdown_lists_file_count_and_names_without_reading_contents() {
    let path = archive(
        "zip",
        &[
            ("one.txt", b"PRIVATE_CONTENT"),
            ("folder/two.md", b"ALSO_PRIVATE"),
        ],
    );
    let r = inspect(&path, &InspectOptions::default());
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert_eq!(r.counts.entries, Some(2));
    assert!(
        r.markdown.content.contains("Entries: 2"),
        "{}",
        r.markdown.content
    );
    assert!(r.markdown.content.contains("one.txt"));
    assert!(r.markdown.content.contains("folder/two.md"));
    assert!(!r.markdown.content.contains("PRIVATE"));
    assert!(r.text.content.is_empty());
}

#[test]
fn iwork_pdf_is_extracted_as_an_explicitly_partial_derived_preview() {
    let bytes =
        std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/native.pdf"))
            .unwrap();
    for extension in ["pages", "key"] {
        let path = archive(
            extension,
            &[
                ("Index/Document.iwa", b"NOT_DECODED"),
                ("QuickLook/Preview.pdf", &bytes),
            ],
        );
        let r = inspect(&path, &InspectOptions::default());
        assert!(r.errors.is_empty(), "{:?}", r.errors);
        assert!(r.text.content.contains("Native PDF"), "{}", r.text.content);
        let value = serde_json::to_value(&r).unwrap();
        assert_eq!(
            value["derived_preview"]["source_part"],
            "QuickLook/Preview.pdf"
        );
        assert_eq!(value["derived_preview"]["partial"], true);
        assert!(
            r.markdown.content.contains("Partial iWork preview"),
            "{}",
            r.markdown.content
        );
        assert!(r.markdown.truncated);
    }
}

#[test]
fn numbers_pdf_preview_extracts_text_but_stays_within_one_page() {
    let bytes =
        std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/native.pdf"))
            .unwrap();
    let path = archive(
        "numbers",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &bytes),
        ],
    );
    let r = inspect(
        &path,
        &InspectOptions {
            max_pages: None,
            max_chars: 64 << 20,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(
        r.text.content.contains("Native PDF"),
        "Numbers should expose bounded preview text: {}",
        r.text.content
    );
    assert!(
        r.markdown.content.contains("Bounded embedded preview"),
        "{}",
        r.markdown.content
    );
    // Outer iWork report must not leak inner PDF analysis or PDF-only v3 fields.
    assert!(r.pdf.is_none());
    assert!(r.text.chars <= 4000);
    assert!(r.derived_preview.unwrap().partial);

    let v3 = glassbox_inspect::extract(
        &path,
        &v2_extract_options(glassbox_inspect::reports::NativeSelection::All),
    )
    .to_v3(false);
    let json = serde_json::to_value(&v3).unwrap();
    assert!(json.get("page_count").is_none());
    assert!(json.get("pages_needing_ocr").is_none());
    assert!(
        v3.content.units[0]
            .text
            .as_deref()
            .unwrap_or("")
            .contains("Native PDF")
    );
}

#[test]
fn iwork_image_preview_retains_provenance_and_preserves_thumbnail_bytes() {
    let bytes =
        std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/image.png"))
            .unwrap();
    let path = archive(
        "pages",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("preview.png", &bytes),
        ],
    );
    let output = path.with_extension("thumbnail.png");
    let r = inspect(
        &path,
        &InspectOptions {
            thumbnail: Some(output.clone()),
            thumbnail_max_edge: 1024,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let value = serde_json::to_value(&r).unwrap();
    assert_eq!(value["derived_preview"]["source_part"], "preview.png");
    assert_eq!(value["derived_preview"]["partial"], true);
    assert_eq!(r.image.unwrap().width, 640);
    assert_eq!(r.thumbnail.unwrap().basis, "embedded");
    assert_eq!(std::fs::read(output).unwrap(), bytes);
    assert!(r.markdown.content.contains("Partial iWork preview"));
}

/// Builds a synthetic full-page-scan PDF (no digital text layer) as raw bytes.
fn scanned_pdf_bytes(pages: usize) -> Vec<u8> {
    let mut jpeg = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(64, 64)
        .write_to(&mut jpeg, image::ImageFormat::Jpeg)
        .unwrap();
    let jpeg = jpeg.into_inner();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        Vec::new(),
        format!(
            "<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {} >>\nstream\n",
            jpeg.len()
        )
        .into_bytes(),
    ];
    objects[2].extend_from_slice(&jpeg);
    objects[2].extend_from_slice(b"\nendstream");
    let mut kids = Vec::new();
    for _ in 0..pages {
        let content = b"q 600 0 0 800 0 0 cm /Scan Do Q".to_vec();
        objects.push(format!("<< /Length {} >>\nstream\n", content.len()).into_bytes());
        let content_object = objects.len();
        objects[content_object - 1].extend_from_slice(&content);
        objects[content_object - 1].extend_from_slice(b"\nendstream");
        objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /XObject << /Scan 3 0 R >> >> /Contents {content_object} 0 R >>").into_bytes());
        kids.push(objects.len());
    }
    objects[1] = format!(
        "<< /Type /Pages /Kids [{}] /Count {pages} >>",
        kids.iter()
            .map(|n| format!("{n} 0 R"))
            .collect::<Vec<_>>()
            .join(" ")
    )
    .into_bytes();
    let mut data = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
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
fn zip_thumbnail_falls_back_only_when_no_thumbnail_was_written() {
    // LITX-AUD-012: archives whose cover already produced a thumbnail must
    // not fail a second write attempt for docProps/thumbnail.jpeg.
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(64, 80)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    for (extension, entries) in [
        (
            "cbz",
            vec![
                ("ComicInfo.xml", &b"<ComicInfo/>"[..]),
                ("cover.png", png.get_ref().as_slice()),
                ("docProps/thumbnail.jpeg", png.get_ref().as_slice()),
            ],
        ),
        (
            "epub",
            vec![
                ("mimetype", &b"application/epub+zip"[..]),
                ("META-INF/container.xml", br#"<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#),
                ("book.opf", br#"<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><meta name="cover" content="cover"/></metadata><manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/><item id="cover" href="images/cover.png" media-type="image/png"/></manifest><spine><itemref idref="c1"/></spine></package>"#),
                ("c1.xhtml", br#"<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Chapter one.</p></body></html>"#),
                ("images/cover.png", png.get_ref().as_slice()),
                ("docProps/thumbnail.jpeg", png.get_ref().as_slice()),
            ],
        ),
    ] {
        let path = archive(extension, &entries);
        let output = path.with_extension("thumb.png");
        let r = inspect(
            &path,
            &InspectOptions {
                thumbnail: Some(output.clone()),
                ..Default::default()
            },
        );
        assert!(
            !r.errors.iter().any(|e| e.stage == "thumbnail"),
            "{extension}: {:?}",
            r.errors
        );
        let thumbnail = r.thumbnail.as_ref().unwrap_or_else(|| {
            panic!("{extension}: thumbnail missing: {:?}", r.errors)
        });
        assert_eq!(thumbnail.written_to, output);
    }
}

#[test]
fn iwork_image_preview_without_ocr_text_is_not_labeled_ocr() {
    // LITX-AUD-019: a blank embedded preview image yields no OCR text, so the
    // Markdown provenance must not claim an OCR fallback.
    let bytes =
        std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/image.png"))
            .unwrap();
    let path = archive("pages", &[("preview.png", &bytes)]);
    let r = inspect(&path, &Default::default());
    assert!(
        !r.errors.iter().any(|e| e.stage == "iwork_preview"),
        "{:?}",
        r.errors
    );
    assert!(r.markdown.content.contains("Partial iWork preview"));
    assert_ne!(r.markdown.basis, "ocr_text_fallback");
}

/// Verifies Confirmed B1 and ADR-002 iWork behavior across all three preview topologies:
/// 1. Raster-only (`QuickLook/Thumbnail.jpg`): thumbnail succeeds; extraction is `unsupported` + `needs_ocr`.
/// 2. Both-present (`QuickLook/Thumbnail.jpg` + `QuickLook/Preview.pdf`): thumbnail prefers raster
///    and succeeds; extraction returns usable pure-Rust PDF preview text within bounds.
/// 3. PDF-only (`QuickLook/Preview.pdf` sole source): thumbnail returns `pdf_thumbnail_unsupported`,
///    `partial`, leaving absent and pre-existing destinations untouched (SHA-256 unchanged), while
///    extraction returns usable pure-Rust PDF preview text (or `unsupported` + `needs_ocr` for a
///    scanned PDF preview) and always omits PDF-only top-level `page_count`/`pages_needing_ocr`.
#[test]
fn iwork_b1_thumbnail_preference_and_adr002_preview_extraction_boundaries() {
    use glassbox_inspect::reports::{
        Completeness, ContentOrigin, DiagnosticSeverity, DiagnosticStage,
        InspectOptions as MetadataInspectOptions, NativeSelection, NativeUnit, OperationStatus,
        ThumbnailOptions,
    };
    use sha2::{Digest, Sha256};

    let sha256 = |bytes: &[u8]| -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        format!("{:x}", h.finalize())
    };

    let mut jpg = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(160, 120)
        .write_to(&mut jpg, image::ImageFormat::Jpeg)
        .unwrap();
    let jpg_bytes = jpg.into_inner();
    let digital_pdf_bytes = std::fs::read(fixture("native.pdf")).unwrap();
    let scanned_pdf = scanned_pdf_bytes(2);

    // 1. Raster-only iWork (`QuickLook/Thumbnail.jpg`): thumbnail writes; extract -> unsupported + needs_ocr.
    let raster_only = archive(
        "pages",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Thumbnail.jpg", &jpg_bytes),
        ],
    );
    let thumb_raster = raster_only.with_extension("thumb.png");
    let insp_raster = glassbox_inspect::inspect(
        &raster_only,
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: thumb_raster.clone(),
                max_edge: 128,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(insp_raster.metadata.status, OperationStatus::Complete);
    assert_eq!(insp_raster.metadata.artifacts.len(), 1);
    assert!(thumb_raster.is_file());

    let ext_raster =
        glassbox_inspect::extract(&raster_only, &v2_extract_options(NativeSelection::All));
    assert_eq!(ext_raster.status, OperationStatus::Unsupported);
    assert_eq!(ext_raster.completeness, Completeness::Unavailable);
    assert!(ext_raster.content.units.is_empty());
    assert_eq!(ext_raster.pdf_page_count(), None);
    assert_eq!(ext_raster.pdf_pages_needing_ocr(), None);
    assert!(ext_raster.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
            && d.message.contains("embedded preview")
    }));

    // 2. Both-present iWork (`QuickLook/Thumbnail.jpg` + `QuickLook/Preview.pdf`):
    //    prefers raster thumbnail AND extracts pure-Rust PDF preview text without PDF-only fields.
    let both_present = archive(
        "key",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Thumbnail.jpg", &jpg_bytes),
            ("QuickLook/Preview.pdf", &digital_pdf_bytes),
        ],
    );
    let thumb_both = both_present.with_extension("thumb.png");
    let insp_both = glassbox_inspect::inspect(
        &both_present,
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: thumb_both.clone(),
                max_edge: 128,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(insp_both.metadata.status, OperationStatus::Complete);
    assert_eq!(insp_both.metadata.artifacts.len(), 1);
    assert!(thumb_both.is_file());
    assert!(
        !insp_both
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "pdf_thumbnail_unsupported")
    );

    let ext_both =
        glassbox_inspect::extract(&both_present, &v2_extract_options(NativeSelection::All));
    assert_eq!(ext_both.status, OperationStatus::Partial);
    assert_eq!(ext_both.content.units.len(), 1);
    assert_eq!(ext_both.content.units[0].unit, NativeUnit::DatasetPreview);
    assert_eq!(
        ext_both.content.units[0].provenance[0].origin,
        ContentOrigin::DerivedPreview
    );
    assert!(
        ext_both.content.units[0]
            .text
            .as_deref()
            .unwrap_or("")
            .contains("Native PDF")
    );
    let ext_both_v3_json = serde_json::to_value(ext_both.to_v3(false)).unwrap();
    assert!(ext_both_v3_json.get("page_count").is_none());
    assert!(ext_both_v3_json.get("pages_needing_ocr").is_none());

    // 3. PDF-only iWork (`QuickLook/Preview.pdf` sole source):
    //    inspect --thumbnail -> pdf_thumbnail_unsupported, partial, destination untouched (absent & existing).
    let pdf_only = archive(
        "pages",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &digital_pdf_bytes),
        ],
    );
    let absent_dest = pdf_only.with_extension("absent.png");
    let insp_pdf_absent = glassbox_inspect::inspect(
        &pdf_only,
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: absent_dest.clone(),
                max_edge: 128,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(insp_pdf_absent.metadata.status, OperationStatus::Partial);
    assert!(insp_pdf_absent.metadata.artifacts.is_empty());
    assert!(!absent_dest.exists());
    assert!(insp_pdf_absent.metadata.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Thumbnail
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "pdf_thumbnail_unsupported"
            && d.message.contains("glassbox screenshot")
    }));

    let sentinel_dest = pdf_only.with_extension("sentinel.png");
    let sentinel_payload = b"IWORK_B1_SENTINEL_MUST_NOT_CHANGE";
    std::fs::write(&sentinel_dest, sentinel_payload).unwrap();
    let expected_hash = sha256(sentinel_payload);
    let insp_pdf_existing = glassbox_inspect::inspect(
        &pdf_only,
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: sentinel_dest.clone(),
                max_edge: 128,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(insp_pdf_existing.metadata.status, OperationStatus::Partial);
    assert!(insp_pdf_existing.metadata.artifacts.is_empty());
    assert_eq!(
        sha256(&std::fs::read(&sentinel_dest).unwrap()),
        expected_hash
    );
    assert!(insp_pdf_existing.metadata.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Thumbnail
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "pdf_thumbnail_unsupported"
    }));

    // PDF-only iWork extraction still returns usable pure-Rust PDF preview text within preview bounds.
    let ext_pdf_only =
        glassbox_inspect::extract(&pdf_only, &v2_extract_options(NativeSelection::All));
    assert_eq!(ext_pdf_only.status, OperationStatus::Partial);
    assert_eq!(ext_pdf_only.content.units.len(), 1);
    assert!(
        ext_pdf_only.content.units[0]
            .text
            .as_deref()
            .unwrap_or("")
            .contains("Native PDF")
    );
    assert_eq!(ext_pdf_only.pdf_page_count(), None);
    assert_eq!(ext_pdf_only.pdf_pages_needing_ocr(), None);

    // Scanned PDF-only iWork preview -> unsupported + unavailable + needs_ocr pointing to embedded preview.
    let scanned_pdf_iwork = archive(
        "key",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &scanned_pdf),
        ],
    );
    let ext_scanned_iwork = glassbox_inspect::extract(
        &scanned_pdf_iwork,
        &v2_extract_options(NativeSelection::All),
    );
    assert_eq!(ext_scanned_iwork.status, OperationStatus::Unsupported);
    assert_eq!(ext_scanned_iwork.completeness, Completeness::Unavailable);
    assert!(ext_scanned_iwork.content.units.is_empty());
    assert_eq!(ext_scanned_iwork.pdf_page_count(), None);
    assert_eq!(ext_scanned_iwork.pdf_pages_needing_ocr(), None);
    assert!(ext_scanned_iwork.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
            && d.message.contains("embedded preview")
    }));
}

#[test]
fn iwork_text_preview_is_bounded_and_labeled_as_derived_text() {
    let bytes = "preview words ".repeat(1000);
    let path = archive("pages", &[("QuickLook/Preview.txt", bytes.as_bytes())]);
    let r = inspect(
        &path,
        &InspectOptions {
            max_chars: 64 << 20,
            max_pages: None,
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(r.text.content.starts_with("preview words"));
    assert_eq!(r.text.chars, 4000);
    assert_eq!(r.derived_preview.unwrap().content_type, "text/plain");
    assert!(r.markdown.truncated);
}

/// Returns a checked-in fixture path without reading or mutating its contents.
///
/// Accepts a fixture file name. Returns its absolute path. Missing fixtures
/// fail in the subsequent reader call with a structured report diagnostic.
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Builds v2 extraction controls with OCR disabled for deterministic native tests.
///
/// Accepts a native selection. Returns extraction options with the requested
/// selection. No file, model, or network access occurs.
fn v2_extract_options(
    selection: glassbox_inspect::reports::NativeSelection,
) -> glassbox_inspect::reports::ExtractOptions {
    glassbox_inspect::reports::ExtractOptions {
        selection,
        ocr: glassbox_inspect::reports::OcrOptions {
            enabled: false,
            ..glassbox_inspect::reports::OcrOptions::default()
        },
        ..glassbox_inspect::reports::ExtractOptions::default()
    }
}

/// Verifies generic ZIP and CBZ support agrees with actual extraction.
///
/// Accepts no parameters. Returns unit after v2 inspect/extract of a generic
/// ZIP and a CBZ. Inspect over-reporting extraction support, or extract
/// disagreeing with the reported boundary, panics.
#[test]
fn generic_zip_and_cbz_support_agrees_with_extraction() {
    let zip = archive(
        "zip",
        &[
            ("one.txt", b"PRIVATE_CONTENT"),
            ("folder/two.md", b"ALSO_PRIVATE"),
        ],
    );
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(64, 80)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let cbz = archive("cbz", &[("cover.png", png.get_ref())]);

    for path in [&zip, &cbz] {
        let inspected =
            glassbox_inspect::inspect(path, &glassbox_inspect::reports::InspectOptions::default());
        // Identification completed, and the support fact must state the same
        // boundary extraction actually enforces: no native content units.
        assert_eq!(
            inspected.metadata.status,
            glassbox_inspect::reports::OperationStatus::Complete,
            "{:?}",
            path
        );
        assert_eq!(
            inspected.metadata.extraction_support,
            glassbox_inspect::reports::SupportStatus::IdentificationOnly,
            "{:?}",
            path
        );
        let extracted = glassbox_inspect::extract(
            path,
            &v2_extract_options(glassbox_inspect::reports::NativeSelection::All),
        );
        assert_eq!(
            extracted.status,
            glassbox_inspect::reports::OperationStatus::Unsupported,
            "{:?}",
            path
        );
        assert_eq!(
            extracted.metadata.status,
            glassbox_inspect::reports::OperationStatus::Complete,
            "{:?}",
            path
        );
        assert_eq!(
            extracted.selection.omitted,
            glassbox_inspect::reports::OmissionStatus::Unsupported,
            "{:?}",
            path
        );
        assert!(extracted.content.units.is_empty(), "{:?}", path);
    }
}

/// Verifies EPUB and Office packages keep supported extraction after the
/// generic ZIP/CBZ support alignment.
///
/// Accepts no parameters. Returns unit after v2 inspect/extract of an EPUB
/// and a DOCX. Downgraded support, missing content units, or a failed
/// extraction panics.
#[test]
fn epub_and_office_packages_keep_supported_extraction() {
    for (name, expected_units) in [("native.epub", 2), ("notes.docx", 3)] {
        let path = fixture(name);
        let inspected =
            glassbox_inspect::inspect(&path, &glassbox_inspect::reports::InspectOptions::default());
        assert_eq!(
            inspected.metadata.extraction_support,
            glassbox_inspect::reports::SupportStatus::Supported,
            "{name}"
        );
        let extracted = glassbox_inspect::extract(
            &path,
            &v2_extract_options(glassbox_inspect::reports::NativeSelection::All),
        );
        assert_eq!(
            extracted.status,
            glassbox_inspect::reports::OperationStatus::Complete,
            "{name}: {extracted:#?}"
        );
        assert_eq!(
            extracted.metadata.status,
            glassbox_inspect::reports::OperationStatus::Complete,
            "{name}: {extracted:#?}"
        );
        assert_eq!(extracted.content.units.len(), expected_units, "{name}");
    }
}

/// Verifies generic ZIPs renamed `.cbz` or `.pages` identify as generic ZIPs with disagreement.
///
/// Accepts no parameters. Returns unit after inspecting stored ZIP archives
/// containing only `readme.txt` under `generic.cbz` and `generic.pages` via
/// `extract_transitional`. Panics if bucket, byte basis, disagreement, or
/// diagnostic stages diverge from the generic ZIP fallback contract.
#[test]
fn generic_zip_named_cbz_or_pages_identifies_as_generic_zip_without_reader_errors() {
    for filename in ["generic.cbz", "generic.pages"] {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "archive-generic-{filename}-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(filename);
        let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        writer
            .start_file(
                "readme.txt",
                zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        writer.write_all(b"plain zip entry").unwrap();
        writer.finish().unwrap();

        let report = inspect(&path, &InspectOptions::default());
        assert_eq!(report.format.bucket, "Archives", "{filename}");
        assert_eq!(report.format.basis, "bytes", "{filename}");
        assert!(report.format.disagreement, "{filename}");
        assert!(
            !report
                .errors
                .iter()
                .any(|e| matches!(e.stage, "comic" | "comic_page" | "iwork_preview")),
            "{filename}: {:?}",
            report.errors
        );
    }
}

/// Verifies a valid DOCX renamed `.pages` short-circuits before iWork preview inspection.
///
/// Accepts no parameters. Returns unit after copying `notes.docx` to
/// `spoof.pages` and inspecting it via `extract_transitional`. Panics if format
/// bucket, extension disagreement, extracted DOCX text, or diagnostic stages
/// diverge.
#[test]
fn spoofed_docx_named_pages_short_circuits_before_iwork_reader() {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "archive-spoof-docx-pages-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("spoof.pages");
    std::fs::copy(fixture("notes.docx"), &path).unwrap();

    let report = inspect(&path, &InspectOptions::default());
    assert_eq!(report.format.bucket, "Office Docs");
    assert_eq!(report.format.basis, "bytes");
    assert!(report.format.disagreement);
    assert!(
        report
            .text
            .content
            .contains("This is a native text layer with an ampersand & evidence."),
        "expected DOCX text, got: {:?}",
        report.text.content
    );
    assert!(
        !report
            .errors
            .iter()
            .any(|e| matches!(e.stage, "comic" | "comic_page" | "iwork_preview")),
        "unexpected specialized archive error: {:?}",
        report.errors
    );
}

/// Verifies V-PWA-02/04 iWork embedded PDF preview bounds across native and byte transports:
/// intact text extracts cleanly without retention/budget warnings, partial and clip-to-empty
/// bounds emit a visible `partial` + `safety_limit` `DatasetPreview` outcome (NEVER `needs_ocr`),
/// and true scanned previews still emit `unsupported` + `needs_ocr`.
#[test]
fn iwork_pdf_preview_clipping_preserves_bounded_partial_outcome_and_never_falsely_emits_needs_ocr()
{
    use glassbox_inspect::reports::{
        Completeness, DiagnosticSeverity, DiagnosticStage, ExtractOptions, NativeSelection,
        NativeUnit, OmissionStatus, OperationStatus,
    };
    use glassbox_inspect::{ByteExtractOptions, extract, extract_bytes};

    let digital_pdf = std::fs::read(fixture("native.pdf")).unwrap();
    let digital_path = archive(
        "pages",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &digital_pdf),
        ],
    );
    let digital_bytes = std::fs::read(&digital_path).unwrap();

    // 1. Intact digital preview: clean DatasetPreview without retention/budget/OCR warnings.
    for (transport, rep) in [
        ("native", extract(&digital_path, &ExtractOptions::default())),
        (
            "bytes",
            extract_bytes(
                &digital_bytes,
                "sample.pages",
                &ByteExtractOptions::default(),
            )
            .report,
        ),
    ] {
        assert_eq!(rep.status, OperationStatus::Partial, "{transport}");
        assert_eq!(
            rep.selection.unit,
            NativeUnit::DatasetPreview,
            "{transport}"
        );
        assert_eq!(rep.content.units.len(), 1, "{transport}");
        assert!(
            rep.content.units[0]
                .text
                .as_deref()
                .unwrap_or("")
                .contains("Native PDF"),
            "{transport}"
        );
        assert!(
            !rep.diagnostics.iter().any(|d| matches!(
                d.code.as_str(),
                "pdf_gfm_retention_limit" | "content_limit" | "needs_ocr"
            )),
            "{transport}: {:?}",
            rep.diagnostics
        );
        let v3 = serde_json::to_value(rep.to_v3(false)).unwrap();
        assert!(v3.get("page_count").is_none(), "{transport}");
        assert!(v3.get("pages_needing_ocr").is_none(), "{transport}");
    }

    // 2. Partial character clip (max_chars = 10): keeps DatasetPreview + SafetyLimit + warning.
    let partial_opts = ExtractOptions {
        selection: NativeSelection::All,
        max_chars: 10,
        ..ExtractOptions::default()
    };
    let partial_byte_opts = ByteExtractOptions {
        selection: NativeSelection::All,
        max_chars: 10,
        ..ByteExtractOptions::default()
    };
    for (transport, rep) in [
        ("native", extract(&digital_path, &partial_opts)),
        (
            "bytes",
            extract_bytes(&digital_bytes, "sample.pages", &partial_byte_opts).report,
        ),
    ] {
        assert_eq!(rep.status, OperationStatus::Partial, "{transport}");
        assert_eq!(rep.completeness, Completeness::Partial, "{transport}");
        assert_eq!(
            rep.selection.omitted,
            OmissionStatus::SafetyLimit,
            "{transport}"
        );
        assert_eq!(rep.content.units.len(), 1, "{transport}");
        assert_eq!(
            rep.content.units[0].unit,
            NativeUnit::DatasetPreview,
            "{transport}"
        );
        let text = rep.content.units[0].text.as_deref().unwrap_or("");
        assert!(
            !text.is_empty() && text.chars().count() <= 10,
            "{transport}: {text:?}"
        );
        assert!(
            rep.diagnostics.iter().any(|d| {
                d.stage == DiagnosticStage::Extraction
                    && d.severity == DiagnosticSeverity::Warning
                    && d.code == "content_limit"
                    && d.unit_index == Some(1)
            }),
            "{transport}: {:?}",
            rep.diagnostics
        );
        assert!(
            !rep.diagnostics.iter().any(|d| d.code == "needs_ocr"),
            "{transport}: clipped preview must not emit needs_ocr"
        );
    }

    // 3. Clipping removing EVERY retained fragment (max_chars = 0): STILL Partial + SafetyLimit
    //    + DatasetPreview(text: Some("")), NEVER Unsupported / needs_ocr.
    let zero_opts = ExtractOptions {
        selection: NativeSelection::All,
        max_chars: 0,
        ..ExtractOptions::default()
    };
    let zero_byte_opts = ByteExtractOptions {
        selection: NativeSelection::All,
        max_chars: 0,
        ..ByteExtractOptions::default()
    };
    for (transport, rep) in [
        ("native", extract(&digital_path, &zero_opts)),
        (
            "bytes",
            extract_bytes(&digital_bytes, "sample.pages", &zero_byte_opts).report,
        ),
    ] {
        assert_eq!(rep.status, OperationStatus::Partial, "{transport}");
        assert_eq!(rep.completeness, Completeness::Partial, "{transport}");
        assert_eq!(
            rep.selection.omitted,
            OmissionStatus::SafetyLimit,
            "{transport}"
        );
        assert_eq!(rep.content.units.len(), 1, "{transport}");
        assert_eq!(
            rep.content.units[0].unit,
            NativeUnit::DatasetPreview,
            "{transport}"
        );
        assert_eq!(
            rep.content.units[0].text.as_deref(),
            Some(""),
            "{transport}"
        );
        assert!(
            rep.diagnostics.iter().any(|d| {
                d.stage == DiagnosticStage::Extraction
                    && d.severity == DiagnosticSeverity::Warning
                    && d.code == "content_limit"
                    && d.unit_index == Some(1)
            }),
            "{transport}: {:?}",
            rep.diagnostics
        );
        assert!(
            !rep.diagnostics.iter().any(|d| d.code == "needs_ocr"),
            "{transport}: clip-to-empty preview must not emit needs_ocr"
        );
    }

    // 4. Scanned PDF preview fallback still emits Unsupported + Unavailable + needs_ocr.
    let scanned_pdf = scanned_pdf_bytes(1);
    let scanned_path = archive(
        "pages",
        &[
            ("Index/Document.iwa", b"NOT_DECODED"),
            ("QuickLook/Preview.pdf", &scanned_pdf),
        ],
    );
    let scanned_bytes = std::fs::read(&scanned_path).unwrap();
    for (transport, rep) in [
        ("native", extract(&scanned_path, &ExtractOptions::default())),
        (
            "bytes",
            extract_bytes(
                &scanned_bytes,
                "scanned.pages",
                &ByteExtractOptions::default(),
            )
            .report,
        ),
    ] {
        assert_eq!(rep.status, OperationStatus::Unsupported, "{transport}");
        assert_eq!(rep.completeness, Completeness::Unavailable, "{transport}");
        assert!(rep.content.units.is_empty(), "{transport}");
        assert!(
            rep.diagnostics.iter().any(|d| {
                d.stage == DiagnosticStage::Ocr
                    && d.severity == DiagnosticSeverity::Warning
                    && d.code == "needs_ocr"
            }),
            "{transport}: {:?}",
            rep.diagnostics
        );
    }
}
