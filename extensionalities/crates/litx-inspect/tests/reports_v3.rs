//! Module: glassbox-inspect schema v3 projection and format classification tests.
//! File: reports_v3.rs.
//! Responsibility: Verify the 24-family `format.type` table, literal filename suffix preservation, mismatch rules, RFC 3339 date normalization, envelope omission rules, `structure.model` projection, inspect-only early-stop extraction, readiness mappings, ExtractReportV3 projection, and v3 text/Markdown summaries.

use file_format::{FileFormat, Kind};
use glassbox_inspect::hashing::{HashPolicy, SAMPLED_FINGERPRINT_SCHEME};
use glassbox_inspect::metadata::{summary, summary_markdown, summary_text};
use glassbox_inspect::reports::{
    Completeness, Diagnostic, DiagnosticSeverity, DiagnosticStage, DocumentMetadata,
    EmbeddedMetadataField, EncryptionStatus, ExtractOptions, FactSource, InspectOptions,
    MetadataProvenance, MetadataReport, NativePageSignal, NativeUnit, OcrRecommendation,
    OperationStatus, PdfDocumentSignals, QualifiedCount, RasterDimensions, SampledFingerprint,
    SchemaIdentifier, SchemaKind, SourcedMetadata, SupportStatus, TextLayerStatus,
};
use glassbox_inspect::reports_v3::{
    ALL_FORMAT_TYPES, ExtractReportV3, InspectReportV3, REPORT_SCHEMA_VERSION_V3, extract_to_v3,
    format_type_for_extension, format_type_for_file_format, inspect_to_v3, normalize_extension,
    normalize_metadata_date,
};
use glassbox_inspect::{Inspector, extract, inspect};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Returns the checked-in repository fixture directory.
///
/// Accepts no parameters. Returns the absolute path to `extensionalities/fixtures`.
fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

/// Creates a unique isolated scratch directory inside `extensionalities/target/settling-in-tests`.
///
/// Accepts a short label. Returns the created directory path. Creation failures panic.
fn scratch(label: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/settling-in-tests")
        .join(format!(
            "reports-v3-{label}-{}-{unique}",
            std::process::id()
        ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

/// Writes one synthetic fixture file under a test-owned scratch directory.
///
/// Accepts directory, filename, and bytes. Returns the written file path. Panics on I/O failure.
fn write_fixture(directory: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Verifies all 24 canonical `format.type` identifiers and every documented suffix mapping.
///
/// Accepts no parameters. Panics if any suffix from `design.md` or any `FileFormat`
/// variant maps outside the exact 24 lowercase identifiers.
#[test]
fn all_24_format_types_and_every_file_format_variant_map_cleanly() {
    let expected_types: BTreeSet<&str> = [
        "pdf",
        "office_docs",
        "presentations",
        "spreadsheets",
        "text",
        "tabular_data",
        "structured_data",
        "images",
        "vector_graphics",
        "ebooks",
        "comics",
        "audio",
        "video",
        "archives",
        "source_code",
        "web",
        "databases",
        "personal_info",
        "subtitles",
        "fonts",
        "3d_cad",
        "applications",
        "ai_models",
        "geospatial",
        "other",
    ]
    .into_iter()
    .collect();
    assert_eq!(ALL_FORMAT_TYPES.len(), 25);
    assert_eq!(ALL_FORMAT_TYPES.last().copied(), Some("other"));
    let actual_types: BTreeSet<&str> = ALL_FORMAT_TYPES.iter().copied().collect();
    assert_eq!(actual_types, expected_types);

    let extension_cases = [
        ("pdf", "pdf"),
        ("doc", "office_docs"),
        ("dot", "office_docs"),
        ("docx", "office_docs"),
        ("odt", "office_docs"),
        ("rtf", "office_docs"),
        ("pages", "office_docs"),
        ("wpd", "office_docs"),
        ("wp", "office_docs"),
        ("wp5", "office_docs"),
        ("wp6", "office_docs"),
        ("ppt", "presentations"),
        ("pptx", "presentations"),
        ("odp", "presentations"),
        ("key", "presentations"),
        ("xls", "spreadsheets"),
        ("xlt", "spreadsheets"),
        ("xla", "spreadsheets"),
        ("xlsx", "spreadsheets"),
        ("xlsm", "spreadsheets"),
        ("xltx", "spreadsheets"),
        ("xltm", "spreadsheets"),
        ("xlam", "spreadsheets"),
        ("ods", "spreadsheets"),
        ("ots", "spreadsheets"),
        ("numbers", "spreadsheets"),
        ("dbf", "spreadsheets"),
        ("txt", "text"),
        ("md", "text"),
        ("markdown", "text"),
        ("commonmark", "text"),
        ("rst", "text"),
        ("tex", "text"),
        ("org", "text"),
        ("adoc", "text"),
        ("asciidoc", "text"),
        ("dj", "text"),
        ("djot", "text"),
        ("mdx", "text"),
        ("qmd", "text"),
        ("rmd", "text"),
        ("doctags", "text"),
        ("csv", "tabular_data"),
        ("tsv", "tabular_data"),
        ("parquet", "tabular_data"),
        ("arrow", "tabular_data"),
        ("feather", "tabular_data"),
        ("arrows", "tabular_data"),
        ("ipc", "tabular_data"),
        ("json", "structured_data"),
        ("jsonl", "structured_data"),
        ("xml", "structured_data"),
        ("opml", "structured_data"),
        ("yaml", "structured_data"),
        ("yml", "structured_data"),
        ("toml", "structured_data"),
        ("shp", "geospatial"),
        ("shz", "geospatial"),
        ("geojson", "geospatial"),
        ("kml", "geospatial"),
        ("kmz", "geospatial"),
        ("gpx", "geospatial"),
        ("gml", "geospatial"),
        ("gpkg", "geospatial"),
        ("gpkx", "geospatial"),
        ("ifc", "3d_cad"),
        ("igs", "3d_cad"),
        ("iges", "3d_cad"),
        ("xhtml", "web"),
        ("xht", "web"),
        ("jpg", "images"),
        ("jpeg", "images"),
        ("png", "images"),
        ("gif", "images"),
        ("webp", "images"),
        ("heic", "images"),
        ("avif", "images"),
        ("tif", "images"),
        ("tiff", "images"),
        ("bmp", "images"),
        ("svg", "vector_graphics"),
        ("eps", "vector_graphics"),
        ("epub", "ebooks"),
        ("mobi", "ebooks"),
        ("azw", "ebooks"),
        ("azw3", "ebooks"),
        ("prc", "ebooks"),
        ("djvu", "ebooks"),
        ("djv", "ebooks"),
        ("cbz", "comics"),
        ("cbr", "comics"),
        ("mp3", "audio"),
        ("m4a", "audio"),
        ("aac", "audio"),
        ("flac", "audio"),
        ("wav", "audio"),
        ("ogg", "audio"),
        ("opus", "audio"),
        ("aiff", "audio"),
        ("mp4", "video"),
        ("mkv", "video"),
        ("mov", "video"),
        ("avi", "video"),
        ("webm", "video"),
        ("m4v", "video"),
        ("mpeg", "video"),
        ("tar.gz", "archives"),
        ("tar.bz2", "archives"),
        ("tar.xz", "archives"),
        ("tar.zst", "archives"),
        ("zip", "archives"),
        ("rar", "archives"),
        ("7z", "archives"),
        ("tar", "archives"),
        ("gz", "archives"),
        ("bz2", "archives"),
        ("xz", "archives"),
        ("zst", "archives"),
        ("py", "source_code"),
        ("go", "source_code"),
        ("js", "source_code"),
        ("ts", "source_code"),
        ("jsx", "source_code"),
        ("tsx", "source_code"),
        ("java", "source_code"),
        ("c", "source_code"),
        ("cpp", "source_code"),
        ("rs", "source_code"),
        ("sh", "source_code"),
        ("sql", "source_code"),
        ("html", "web"),
        ("htm", "web"),
        ("css", "web"),
        ("mhtml", "web"),
        ("sqlite", "databases"),
        ("sqlite3", "databases"),
        ("db", "databases"),
        ("mdb", "databases"),
        ("accdb", "databases"),
        ("eml", "personal_info"),
        ("msg", "personal_info"),
        ("mbox", "personal_info"),
        ("ics", "personal_info"),
        ("vcf", "personal_info"),
        ("srt", "subtitles"),
        ("vtt", "subtitles"),
        ("ass", "subtitles"),
        ("ttf", "fonts"),
        ("otf", "fonts"),
        ("woff", "fonts"),
        ("woff2", "fonts"),
        ("stl", "3d_cad"),
        ("obj", "3d_cad"),
        ("gltf", "3d_cad"),
        ("glb", "3d_cad"),
        ("step", "3d_cad"),
        ("stp", "3d_cad"),
        ("dwg", "3d_cad"),
        ("dxf", "3d_cad"),
        ("exe", "applications"),
        ("msi", "applications"),
        ("apk", "applications"),
        ("deb", "applications"),
        ("rpm", "applications"),
        ("appimage", "applications"),
        ("safetensors", "ai_models"),
        ("gguf", "ai_models"),
        ("onnx", "ai_models"),
        ("unknownext", "other"),
        ("", "other"),
    ];
    let mut covered_types = BTreeSet::new();
    for (ext, expected) in extension_cases {
        let actual = format_type_for_extension(ext);
        assert_eq!(actual, expected, "extension `{ext}` mapped to `{actual}`");
        covered_types.insert(actual);
    }
    assert_eq!(covered_types, expected_types);

    // Exhaustively check every FileFormat variant across every Kind.
    let all_kinds = [
        Kind::Archive,
        Kind::Audio,
        Kind::Compressed,
        Kind::Database,
        Kind::Diagram,
        Kind::Disk,
        Kind::Document,
        Kind::Ebook,
        Kind::Executable,
        Kind::Font,
        Kind::Formula,
        Kind::Geospatial,
        Kind::Image,
        Kind::Metadata,
        Kind::Model,
        Kind::Other,
        Kind::Package,
        Kind::Playlist,
        Kind::Presentation,
        Kind::Rom,
        Kind::Spreadsheet,
        Kind::Subtitle,
        Kind::Video,
    ];
    let mut variant_count = 0usize;
    for kind in all_kinds {
        for format in FileFormat::from_kind(kind) {
            variant_count += 1;
            let mapped = format_type_for_file_format(*format);
            assert!(
                expected_types.contains(mapped),
                "FileFormat::{format:?} mapped to invalid format.type `{mapped}`"
            );
        }
    }
    assert!(variant_count > 100, "expected full FileFormat enum sweep");

    // Verify collision disambiguations.
    assert_eq!(format_type_for_file_format(FileFormat::Djvu), "ebooks");
    assert_eq!(
        format_type_for_file_format(FileFormat::Mpeg2TransportStream),
        "video"
    );
    assert_eq!(
        format_type_for_file_format(FileFormat::MegaDriveRom),
        "other"
    );
    assert_eq!(
        format_type_for_file_format(FileFormat::PemPrivateKey),
        "other"
    );
    assert_eq!(
        format_type_for_file_format(FileFormat::ScalableVectorGraphics),
        "vector_graphics"
    );
    assert_eq!(
        format_type_for_file_format(FileFormat::EncapsulatedPostscript),
        "vector_graphics"
    );
    assert_eq!(
        format_type_for_file_format(FileFormat::HypertextMarkupLanguage),
        "web"
    );
    assert_eq!(
        format_type_for_file_format(FileFormat::PortableDocumentFormat),
        "pdf"
    );
}

/// Verifies longest compound suffix normalization and extensionless filename handling.
///
/// Accepts no parameters. Panics if compound archive suffixes, dotfiles, or
/// extensionless files emit wrong suffixes in v3 JSON.
#[test]
fn compound_and_extensionless_suffix_normalization() {
    assert_eq!(
        normalize_extension(Path::new("/in/backup.tar.gz")).as_deref(),
        Some("tar.gz")
    );
    assert_eq!(
        normalize_extension(Path::new("/in/backup.TAR.BZ2")).as_deref(),
        Some("tar.bz2")
    );
    assert_eq!(
        normalize_extension(Path::new("/in/backup.tar.xz")).as_deref(),
        Some("tar.xz")
    );
    assert_eq!(
        normalize_extension(Path::new("/in/backup.tar.zst")).as_deref(),
        Some("tar.zst")
    );
    assert_eq!(normalize_extension(Path::new("/in/README")), None);
    assert_eq!(normalize_extension(Path::new("/in/.bashrc")), None);
    assert_eq!(
        normalize_extension(Path::new("/in/.tar.gz")).as_deref(),
        Some("gz")
    );
    assert_eq!(normalize_extension(Path::new("/in/trailing.")), None);
    assert_eq!(
        normalize_extension(Path::new("/in/.config.JSON")).as_deref(),
        Some("json")
    );

    let dir = scratch("compound");
    // Minimal gzip header bytes.
    let tar_gz = write_fixture(
        &dir,
        "archive.tar.gz",
        &[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03],
    );
    let report = inspect(&tar_gz, &InspectOptions::default());
    let v3 = report.to_v3(false);
    assert_eq!(v3.format.format_type, "archives");
    assert_eq!(v3.format.extension.as_deref(), Some("tar.gz"));
    assert_eq!(v3.format.extension_mismatch, None);
    let json = serde_json::to_value(&v3).unwrap();
    assert_eq!(json["format"]["type"], "archives");
    assert_eq!(json["format"]["extension"], "tar.gz");
    assert!(json["format"].get("extension_mismatch").is_none());

    // Extensionless file omits `format.extension`.
    let readme = write_fixture(&dir, "README", b"plain extensionless text\n");
    let v3_readme = inspect(&readme, &InspectOptions::default()).to_v3(false);
    assert_eq!(v3_readme.format.format_type, "other");
    assert_eq!(v3_readme.format.extension, None);
    assert_eq!(v3_readme.format.extension_mismatch, None);
    let json_readme = serde_json::to_value(&v3_readme).unwrap();
    assert!(json_readme["format"].get("extension").is_none());
    assert!(json_readme["format"].get("extension_mismatch").is_none());

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies misnamed files preserve literal filename suffixes and flag `extension_mismatch: true` while aliases do not false-flag.
///
/// Accepts no parameters. Panics if misnamed HTML/DOCX files named `report.pdf`
/// lose their `"pdf"` suffix or fail to flag mismatch, or if valid family aliases false-flag.
#[test]
fn misnamed_files_flag_mismatch_and_aliases_never_false_flag() {
    let dir = scratch("mismatch");

    // 1. HTML bytes named `report.pdf` -> type: "web", extension: "pdf", extension_mismatch: true.
    let html_as_pdf = write_fixture(
        &dir,
        "report.pdf",
        b"<!DOCTYPE html><html><head><title>Login</title></head><body>Hi</body></html>",
    );
    let html_report = inspect(&html_as_pdf, &InspectOptions::default());
    assert_ne!(html_report.metadata.status, OperationStatus::Failed);
    let html_v3 = html_report.to_v3(false);
    assert_eq!(html_v3.format.format_type, "web");
    assert_eq!(html_v3.format.mime.as_deref(), Some("text/html"));
    assert_eq!(html_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(html_v3.format.extension_mismatch, Some(true));
    let html_json = serde_json::to_value(&html_v3).unwrap();
    assert_eq!(html_json["format"]["type"], "web");
    assert_eq!(html_json["format"]["extension"], "pdf");
    assert_eq!(html_json["format"]["extension_mismatch"], true);

    // 2. DOCX bytes named `contract.pdf` -> type: "office_docs", extension: "pdf", extension_mismatch: true.
    let docx_bytes = std::fs::read(fixtures().join("notes.docx")).unwrap();
    let docx_as_pdf = write_fixture(&dir, "contract.pdf", &docx_bytes);
    let docx_report = inspect(&docx_as_pdf, &InspectOptions::default());
    assert_eq!(docx_report.metadata.status, OperationStatus::Complete);
    let docx_v3 = docx_report.to_v3(false);
    assert_eq!(docx_v3.format.format_type, "office_docs");
    assert_eq!(docx_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(docx_v3.format.extension_mismatch, Some(true));

    // 2b. RAR magic bytes and full RAR archive bytes named `report.pdf` must preserve
    //     `type: "archives"`, `extension: "pdf"`, and `extension_mismatch: true`.
    let rar_magic_dir = dir.join("rar-magic");
    std::fs::create_dir_all(&rar_magic_dir).unwrap();
    let rar_magic_as_pdf = write_fixture(&rar_magic_dir, "report.pdf", b"Rar!\x1a\x07\x00");
    let rar_magic_v3 = inspect(&rar_magic_as_pdf, &InspectOptions::default()).to_v3(false);
    assert_eq!(rar_magic_v3.format.format_type, "archives");
    assert_eq!(rar_magic_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(rar_magic_v3.format.extension_mismatch, Some(true));
    let rar_magic_json = serde_json::to_value(&rar_magic_v3).unwrap();
    assert_eq!(rar_magic_json["format"]["type"], "archives");
    assert_eq!(rar_magic_json["format"]["extension"], "pdf");
    assert_eq!(rar_magic_json["format"]["extension_mismatch"], true);

    let rar_archive_dir = dir.join("rar-archive");
    std::fs::create_dir_all(&rar_archive_dir).unwrap();
    let rar_bytes = std::fs::read(fixtures().join("pages5.cbr")).unwrap();
    let rar_archive_as_pdf = write_fixture(&rar_archive_dir, "report.pdf", &rar_bytes);
    let rar_archive_report = inspect(&rar_archive_as_pdf, &InspectOptions::default());
    assert_eq!(
        rar_archive_report.metadata.status,
        OperationStatus::Complete
    );
    let rar_archive_v3 = rar_archive_report.to_v3(false);
    assert_eq!(rar_archive_v3.format.format_type, "archives");
    assert_eq!(rar_archive_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(rar_archive_v3.format.extension_mismatch, Some(true));

    // Genuine `.cbr` RAR comic book must NOT false-flag `extension_mismatch`.
    let comic_cbr = write_fixture(&dir, "comic.cbr", &rar_bytes);
    let comic_v3 = inspect(&comic_cbr, &InspectOptions::default()).to_v3(false);
    assert_eq!(comic_v3.format.format_type, "comics");
    assert_eq!(comic_v3.format.extension.as_deref(), Some("cbr"));
    assert_eq!(comic_v3.format.extension_mismatch, None);

    // 3. Family aliases must NEVER false-flag `extension_mismatch`.
    let jpeg_bytes = [
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00,
    ];
    let photo_jpeg = write_fixture(&dir, "photo.jpeg", &jpeg_bytes);
    let photo_v3 = inspect(&photo_jpeg, &InspectOptions::default()).to_v3(false);
    assert_eq!(photo_v3.format.format_type, "images");
    assert_eq!(photo_v3.format.extension.as_deref(), Some("jpeg"));
    assert_eq!(photo_v3.format.extension_mismatch, None);

    let mobi_bytes = std::fs::read(fixtures().join("native.mobi")).unwrap();
    for ext in ["azw3", "prc"] {
        let alias = write_fixture(&dir, &format!("ebook.{ext}"), &mobi_bytes);
        let alias_v3 = inspect(&alias, &InspectOptions::default()).to_v3(false);
        assert_eq!(alias_v3.format.format_type, "ebooks");
        assert_eq!(alias_v3.format.extension.as_deref(), Some(ext));
        assert_eq!(alias_v3.format.extension_mismatch, None);
    }

    let djvu_bytes = std::fs::read(fixtures().join("single.djvu")).unwrap();
    let djv = write_fixture(&dir, "scan.djv", &djvu_bytes);
    let djv_v3 = inspect(&djv, &InspectOptions::default()).to_v3(false);
    assert_eq!(djv_v3.format.format_type, "ebooks");
    assert_eq!(djv_v3.format.extension.as_deref(), Some("djv"));
    assert_eq!(djv_v3.format.extension_mismatch, None);

    let xlsx_bytes = std::fs::read(fixtures().join("grid.xlsx")).unwrap();
    let xlsm = write_fixture(&dir, "workbook.xlsm", &xlsx_bytes);
    let xlsm_v3 = inspect(&xlsm, &InspectOptions::default()).to_v3(false);
    assert_eq!(xlsm_v3.format.format_type, "spreadsheets");
    assert_eq!(xlsm_v3.format.extension.as_deref(), Some("xlsm"));
    assert_eq!(xlsm_v3.format.extension_mismatch, None);

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies zero-dependency RFC 3339 date normalization, date-only retention, and `date_unnormalized` diagnostics.
///
/// Accepts no parameters. Panics if valid PDF/ISO timestamps fail to normalize,
/// valid date-only strings emit diagnostics, or invalid dates fail to retain raw text + diagnostic.
#[test]
fn date_normalization_handles_pdf_iso_date_only_and_malformed_values() {
    // Valid PDF dates.
    assert_eq!(
        normalize_metadata_date("D:20240229143000+02'00'").as_deref(),
        Some("2024-02-29T14:30:00+02:00")
    );
    assert_eq!(
        normalize_metadata_date("D:20240229143000-05'00").as_deref(),
        Some("2024-02-29T14:30:00-05:00")
    );
    assert_eq!(
        normalize_metadata_date("D:20240229143000Z").as_deref(),
        Some("2024-02-29T14:30:00Z")
    );
    assert_eq!(
        normalize_metadata_date("D:20240229143000+02").as_deref(),
        Some("2024-02-29T14:30:00+02:00")
    );
    assert_eq!(
        normalize_metadata_date("D:20240229").as_deref(),
        Some("2024-02-29")
    );
    assert_eq!(
        normalize_metadata_date("20240229143000Z").as_deref(),
        Some("2024-02-29T14:30:00Z")
    );

    // Valid ISO-8601 / W3CDTF timestamps.
    assert_eq!(
        normalize_metadata_date("2023-11-05T09:15:00Z").as_deref(),
        Some("2023-11-05T09:15:00Z")
    );
    assert_eq!(
        normalize_metadata_date("2023-11-05 09:15:00+0100").as_deref(),
        Some("2023-11-05T09:15:00+01:00")
    );
    assert_eq!(
        normalize_metadata_date("2023-11-05T09:15:00.250-04:00").as_deref(),
        Some("2023-11-05T09:15:00.250-04:00")
    );
    assert_eq!(
        normalize_metadata_date("2023-11-05T09:15:00").as_deref(),
        Some("2023-11-05T09:15:00Z")
    );

    // Valid date-only strings kept verbatim.
    assert_eq!(
        normalize_metadata_date("2023-11-05").as_deref(),
        Some("2023-11-05")
    );
    assert_eq!(
        normalize_metadata_date("2023-11").as_deref(),
        Some("2023-11")
    );
    assert_eq!(normalize_metadata_date("2023").as_deref(), Some("2023"));
    assert_eq!(
        normalize_metadata_date("2024-02-29").as_deref(),
        Some("2024-02-29")
    );

    // Malformed / invalid calendar bounds / non-ASCII UTF-8 / fractional minutes without seconds.
    for bad in [
        "2023-02-30",
        "2023-02-29",
        "2023-13",
        "not-a-date",
        "D:20231399",
        "2023-11-05T25:00:00Z",
        "2023-11-05T09:15:00+25:00",
        "2024-01-01T12:34.5Z",
        "2023-11-05T09:€",
        "2023-11-05T09:15:€",
        "D:20240229143000+😀",
        "2024-01-01T12:00+😀",
    ] {
        assert_eq!(
            normalize_metadata_date(bad),
            None,
            "expected invalid date `{bad}` to fail"
        );
    }

    // End-to-end projection: valid date-only emits 0 diagnostics; malformed retains raw + info diagnostic.
    let mut valid_report = MetadataReport::default();
    valid_report.metadata.status = OperationStatus::Complete;
    valid_report
        .metadata
        .embedded_metadata
        .push(SourcedMetadata {
            field: EmbeddedMetadataField::CreatedAt,
            value: "2023-11-05".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        });
    valid_report
        .metadata
        .embedded_metadata
        .push(SourcedMetadata {
            field: EmbeddedMetadataField::ModifiedAt,
            value: "D:20240229143000+02'00'".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        });
    let valid_v3 = inspect_to_v3(&valid_report, false);
    assert_eq!(
        valid_v3.description.created_at.as_deref(),
        Some("2023-11-05")
    );
    assert_eq!(
        valid_v3.description.modified_at.as_deref(),
        Some("2024-02-29T14:30:00+02:00")
    );
    assert!(valid_v3.diagnostics.is_empty());

    let mut invalid_report = MetadataReport::default();
    invalid_report.metadata.status = OperationStatus::Complete;
    invalid_report
        .metadata
        .embedded_metadata
        .push(SourcedMetadata {
            field: EmbeddedMetadataField::CreatedAt,
            value: "2023-02-30".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        });
    invalid_report
        .metadata
        .embedded_metadata
        .push(SourcedMetadata {
            field: EmbeddedMetadataField::ModifiedAt,
            value: "not-a-date".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        });
    let invalid_v3 = inspect_to_v3(&invalid_report, false);
    assert_eq!(
        invalid_v3.description.created_at.as_deref(),
        Some("2023-02-30")
    );
    assert_eq!(
        invalid_v3.description.modified_at.as_deref(),
        Some("not-a-date")
    );
    assert_eq!(invalid_v3.diagnostics.len(), 2);
    assert!(invalid_v3.diagnostics.iter().all(|d| {
        d.stage == DiagnosticStage::Metadata
            && d.severity == DiagnosticSeverity::Info
            && d.code == "date_unnormalized"
    }));

    // Non-ASCII embedded dates retain verbatim raw strings and emit info diagnostics without panicking.
    for (created_raw, modified_raw) in [
        ("2023-11-05T09:€", "2023-11-05T09:15:€"),
        ("D:20240229143000+😀", "2024-01-01T12:00+😀"),
    ] {
        let mut utf8_report = MetadataReport::default();
        utf8_report.metadata.status = OperationStatus::Complete;
        utf8_report
            .metadata
            .embedded_metadata
            .push(SourcedMetadata {
                field: EmbeddedMetadataField::CreatedAt,
                value: created_raw.into(),
                source: FactSource::EmbeddedProperty,
                completeness: Completeness::Exact,
            });
        utf8_report
            .metadata
            .embedded_metadata
            .push(SourcedMetadata {
                field: EmbeddedMetadataField::ModifiedAt,
                value: modified_raw.into(),
                source: FactSource::EmbeddedProperty,
                completeness: Completeness::Exact,
            });
        let utf8_v3 = inspect_to_v3(&utf8_report, false);
        assert_eq!(utf8_v3.description.created_at.as_deref(), Some(created_raw));
        assert_eq!(
            utf8_v3.description.modified_at.as_deref(),
            Some(modified_raw)
        );
        assert_eq!(utf8_v3.diagnostics.len(), 2);
        assert!(utf8_v3.diagnostics.iter().all(|d| {
            d.stage == DiagnosticStage::Metadata
                && d.severity == DiagnosticSeverity::Info
                && d.code == "date_unnormalized"
        }));
    }
}

/// Verifies v3 envelope omission rules, software/author separation, keyed structure, and serde round-trip.
///
/// Accepts no parameters. Panics if forbidden legacy fields appear, empty blocks
/// fail to omit, or verbose provenance toggles fail.
#[test]
fn envelope_omission_rules_description_separation_and_round_trip() {
    let pdf_path = fixtures().join("native.pdf");
    let report = inspect(&pdf_path, &InspectOptions::default());

    let quiet = report.to_v3(false);
    let quiet_json = serde_json::to_value(&quiet).unwrap();
    assert_eq!(quiet_json["schema_version"], REPORT_SCHEMA_VERSION_V3);
    assert_eq!(quiet_json["kind"], "inspect");
    assert_eq!(quiet_json["status"], "complete");
    assert!(quiet_json.get("next_step").is_none());
    assert!(quiet_json.get("advice").is_none());
    assert!(quiet_json["file"].get("consistent").is_none());
    assert!(quiet_json["file"].get("sha256").is_some());
    assert!(quiet_json["file"].get("fingerprint").is_none());
    assert!(quiet_json.get("diagnostics").is_none());
    assert!(quiet_json.get("artifacts").is_none());
    assert!(quiet_json.get("provenance").is_none());
    assert_eq!(quiet_json["format"]["type"], "pdf");
    assert_eq!(quiet_json["format"]["extension"], "pdf");
    assert!(quiet_json["format"].get("extension_mismatch").is_none());
    assert!(quiet_json["structure"]["counts"]["pages"].as_u64().unwrap() >= 1);
    assert!(quiet_json["structure"]["pdf"].is_object());
    assert!(quiet_json["structure"].get("image").is_none());

    // Round-trip deserialize InspectReportV3.
    let decoded: InspectReportV3 = serde_json::from_value(quiet_json).unwrap();
    assert_eq!(decoded, quiet);

    // Verbose projection includes reader provenance.
    let verbose = report.to_v3(true);
    let verbose_json = serde_json::to_value(&verbose).unwrap();
    assert!(
        verbose_json["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    );

    // Description keeps software separate from authors and omits software when absent.
    let mut synthetic = MetadataReport::default();
    synthetic.metadata.status = OperationStatus::Complete;
    synthetic.metadata.identity.path = PathBuf::from("/in/report.pdf");
    synthetic.metadata.identity.byte_size = Some(482_113);
    synthetic.metadata.format.bucket = "PDF".into();
    synthetic.metadata.format.extension = "pdf".into();
    synthetic.metadata.embedded_metadata = vec![
        SourcedMetadata {
            field: EmbeddedMetadataField::Title,
            value: "Annual Report".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Author,
            value: "J. Doe".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Author,
            value: "A. Smith".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Author,
            value: "J. Doe".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Creator,
            value: "LibreOffice Writer".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Producer,
            value: "Acrobat".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Application,
            value: "Writer 24".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
        SourcedMetadata {
            field: EmbeddedMetadataField::Keywords,
            value: "climate, finance; risk, climate; finance".into(),
            source: FactSource::EmbeddedProperty,
            completeness: Completeness::Exact,
        },
    ];
    let projected = synthetic.to_v3(false);
    assert_eq!(
        projected.description.title.as_deref(),
        Some("Annual Report")
    );
    assert_eq!(projected.description.authors, vec!["J. Doe", "A. Smith"]);
    assert_eq!(
        projected.description.keywords,
        vec!["climate", "finance", "risk"]
    );
    let software = projected
        .description
        .software
        .as_ref()
        .expect("software block expected");
    assert_eq!(software.creator_tool.as_deref(), Some("LibreOffice Writer"));
    assert_eq!(software.producer.as_deref(), Some("Acrobat"));
    assert_eq!(software.application.as_deref(), Some("Writer 24"));
    let projected_json = serde_json::to_value(&projected).unwrap();
    assert_eq!(
        projected_json["description"]["software"]["creator_tool"],
        "LibreOffice Writer"
    );
    assert!(
        projected_json["description"]["software"]
            .get("creator")
            .is_none()
    );

    // Empty description serializes as `{}`.
    let empty_desc_v3 = MetadataReport::default().to_v3(false);
    let empty_desc_json = serde_json::to_value(&empty_desc_v3).unwrap();
    assert_eq!(
        empty_desc_json["description"],
        Value::Object(Default::default())
    );

    // Image geometry appears under `structure.image` for raster images.
    let img_v3 = inspect(&fixtures().join("image.png"), &InspectOptions::default()).to_v3(false);
    let img_json = serde_json::to_value(&img_v3).unwrap();
    assert_eq!(img_json["format"]["type"], "images");
    assert!(
        img_json["structure"]["image"]["width_pixels"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(
        img_json["structure"]["image"]["height_pixels"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(img_json["structure"].get("pdf").is_none());
}

/// Verifies every readiness branch (`extractable`, `encrypted`, `text_layer`, `ocr`) and keyed `structure`.
///
/// Accepts no parameters. Panics if any readiness mapping diverges from `spec.md`.
#[test]
fn readiness_mappings_and_structure_counts_match_spec() {
    let make = |bucket: &str,
                support: SupportStatus,
                encryption: EncryptionStatus,
                text_layer: TextLayerStatus,
                ocr: OcrRecommendation| {
        let mut report = MetadataReport::default();
        report.metadata.format.bucket = bucket.into();
        report.metadata.extraction_support = support;
        report.metadata.encryption = encryption;
        report.metadata.text_layer = text_layer;
        report.metadata.ocr_recommended = ocr;
        report.to_v3(false).readiness
    };

    // Archive: text_layer -> not_applicable, ocr Unknown -> not_needed.
    let archive = make(
        "Archives",
        SupportStatus::IdentificationOnly,
        EncryptionStatus::NotEncrypted,
        TextLayerStatus::Unknown,
        OcrRecommendation::Unknown,
    );
    assert_eq!(archive.extractable, "identification_only");
    assert_eq!(archive.encrypted, "none");
    assert_eq!(archive.text_layer, "not_applicable");
    assert_eq!(archive.ocr, "not_needed");

    // Scanned PDF: Absent text layer + Recommended OCR -> ocr: "required".
    let scanned = make(
        "PDF",
        SupportStatus::Supported,
        EncryptionStatus::EncryptedAccessible,
        TextLayerStatus::Absent,
        OcrRecommendation::Recommended,
    );
    assert_eq!(scanned.extractable, "supported");
    assert_eq!(scanned.encrypted, "accessible");
    assert_eq!(scanned.text_layer, "absent");
    assert_eq!(scanned.ocr, "required");

    // Mixed PDF: Mixed text layer + Recommended OCR -> ocr: "recommended".
    let mixed = make(
        "PDF",
        SupportStatus::Supported,
        EncryptionStatus::EncryptedInaccessible,
        TextLayerStatus::Mixed,
        OcrRecommendation::Recommended,
    );
    assert_eq!(mixed.encrypted, "locked");
    assert_eq!(mixed.text_layer, "mixed");
    assert_eq!(mixed.ocr, "recommended");

    // Clean native PDF: Present + NotRecommended -> ocr: "not_needed".
    let native = make(
        "PDF",
        SupportStatus::Supported,
        EncryptionStatus::NotEncrypted,
        TextLayerStatus::Present,
        OcrRecommendation::NotRecommended,
    );
    assert_eq!(native.text_layer, "present");
    assert_eq!(native.ocr, "not_needed");

    // Unknown other binary with zero signals -> not_applicable + not_needed.
    let other = make(
        "Other",
        SupportStatus::Unsupported,
        EncryptionStatus::Unknown,
        TextLayerStatus::Unknown,
        OcrRecommendation::Unknown,
    );
    assert_eq!(other.extractable, "unsupported");
    assert_eq!(other.encrypted, "unknown");
    assert_eq!(other.text_layer, "not_applicable");
    assert_eq!(other.ocr, "not_needed");

    // Verify all NativeUnit count keys & column count derivation.
    let mut structure_report = MetadataReport::default();
    structure_report.metadata.counts = vec![
        QualifiedCount {
            unit: NativeUnit::PhysicalPage,
            value: Some(12),
            source: FactSource::NativeStructure,
            completeness: Completeness::Exact,
        },
        QualifiedCount {
            unit: NativeUnit::Worksheet,
            value: Some(3),
            source: FactSource::NativeStructure,
            completeness: Completeness::Exact,
        },
        QualifiedCount {
            unit: NativeUnit::Slide,
            value: Some(5),
            source: FactSource::NativeStructure,
            completeness: Completeness::Exact,
        },
        QualifiedCount {
            unit: NativeUnit::Table,
            value: Some(2),
            source: FactSource::NativeStructure,
            completeness: Completeness::Exact,
        },
        QualifiedCount {
            unit: NativeUnit::SpineItem,
            value: Some(8),
            source: FactSource::ContainerIndex,
            completeness: Completeness::Exact,
        },
        QualifiedCount {
            unit: NativeUnit::DatasetRow,
            value: Some(42),
            source: FactSource::NativeStructure,
            completeness: Completeness::Exact,
        },
    ];
    structure_report.metadata.schema_identifiers = vec![
        SchemaIdentifier {
            kind: SchemaKind::Column,
            name: "id".into(),
            source: FactSource::NativeStructure,
        },
        SchemaIdentifier {
            kind: SchemaKind::Column,
            name: "amount".into(),
            source: FactSource::NativeStructure,
        },
        SchemaIdentifier {
            kind: SchemaKind::Worksheet,
            name: "Summary".into(),
            source: FactSource::NativeStructure,
        },
    ];
    let st = structure_report.to_v3(false).structure;
    assert_eq!(st.counts.get("pages"), Some(&12));
    assert_eq!(st.counts.get("sheets"), Some(&3));
    assert_eq!(st.counts.get("slides"), Some(&5));
    assert_eq!(st.counts.get("tables"), Some(&2));
    assert_eq!(st.counts.get("chapters"), Some(&8));
    assert_eq!(st.counts.get("rows"), Some(&42));
    assert_eq!(st.counts.get("columns"), Some(&2));
    let names = st.names.expect("structure names expected");
    assert_eq!(names.columns, vec!["id", "amount"]);
    assert_eq!(names.sheets, vec!["Summary"]);
}

/// Verifies `ExtractReportV3` projection, `Inspector::with_full_hash`, and v3 Markdown/text summaries.
///
/// Accepts no parameters. Panics if extract v3 schema, inspector hash policy plumbing,
/// or sampled/verbose summary rendering diverges from contract.
#[test]
fn extract_report_v3_inspector_hash_policy_and_v3_summaries() {
    // Inspector hash policy builder.
    let default_inspector = Inspector::default();
    assert_eq!(
        default_inspector.hash_policy(),
        HashPolicy::SampledAboveThreshold
    );
    let full_inspector = Inspector::default().with_full_hash(true);
    assert_eq!(full_inspector.hash_policy(), HashPolicy::Full);
    let back_to_sampled = full_inspector.with_full_hash(false);
    assert_eq!(
        back_to_sampled.hash_policy(),
        HashPolicy::SampledAboveThreshold
    );

    // ExtractReportV3 projection + round-trip.
    let extract_report = extract(&fixtures().join("hello.txt"), &ExtractOptions::default());
    let extract_v3 = extract_to_v3(&extract_report, false);
    assert_eq!(extract_v3.schema_version, REPORT_SCHEMA_VERSION_V3);
    assert_eq!(extract_v3.kind, "extract");
    assert_eq!(extract_v3.metadata.schema_version, REPORT_SCHEMA_VERSION_V3);
    assert_eq!(extract_v3.metadata.kind, "inspect");
    assert_eq!(extract_v3.metadata.format.format_type, "text");
    assert!(extract_v3.provenance.is_none());
    let extract_json = serde_json::to_value(&extract_v3).unwrap();
    assert!(extract_json.get("provenance").is_none());
    let decoded_extract: ExtractReportV3 = serde_json::from_value(extract_json).unwrap();
    assert_eq!(decoded_extract, extract_v3);

    let extract_v3_verbose = extract_report.to_v3(true);
    assert!(extract_v3_verbose.provenance.is_some());
    assert!(extract_v3_verbose.metadata.provenance.is_some());

    // v3 Markdown and plain-text summaries: sampled fingerprint, empty-section omission, verbose provenance.
    let mut sampled_report = MetadataReport {
        metadata: DocumentMetadata {
            status: OperationStatus::Complete,
            extraction_support: SupportStatus::Unsupported,
            encryption: EncryptionStatus::NotEncrypted,
            ..DocumentMetadata::default()
        },
        ..MetadataReport::default()
    };
    sampled_report.metadata.identity.path = PathBuf::from("/in/clip.mp4");
    sampled_report.metadata.identity.byte_size = Some(4_000_000_000);
    sampled_report.metadata.format.bucket = "Video".into();
    sampled_report.metadata.format.extension = "mp4".into();
    sampled_report.metadata.format.detected_mime = Some("video/mp4".into());
    sampled_report.metadata.digest.fingerprint = Some(SampledFingerprint {
        scheme: SAMPLED_FINGERPRINT_SCHEME.to_owned(),
        value: "a".repeat(64),
    });
    sampled_report.metadata.diagnostics.push(Diagnostic {
        stage: DiagnosticStage::Hashing,
        severity: DiagnosticSeverity::Info,
        code: "fingerprint_sampled".into(),
        message: "change detection used size and modification time only.".into(),
        unit_index: None,
    });
    sampled_report.metadata.provenance.push(MetadataProvenance {
        reader: "file-format".into(),
        stage: "prefix-signature".into(),
        source: FactSource::ByteScan,
    });

    let md_default = summary(&sampled_report);
    assert!(md_default.contains("- Schema: 3"));
    assert!(md_default.contains("- Format: video (video/mp4, .mp4)"));
    assert!(md_default.contains(&format!("- Fingerprint ({SAMPLED_FINGERPRINT_SCHEME}):")));
    assert!(!md_default.contains("SHA-256:"));
    assert!(!md_default.contains("## Description"));
    assert!(!md_default.contains("## Counts"));
    assert!(!md_default.contains("## Artifacts"));
    assert!(!md_default.contains("## Provenance"));
    assert!(md_default.contains("## Diagnostics"));

    let md_verbose = summary_markdown(&sampled_report, true);
    assert!(md_verbose.contains("## Provenance"));
    assert!(md_verbose.contains("file-format"));

    let txt_default = summary_text(&sampled_report, false);
    assert!(txt_default.contains("Schema: 3\n"));
    assert!(txt_default.contains("Format: video (video/mp4, .mp4)\n"));
    assert!(txt_default.contains(&format!("Fingerprint ({SAMPLED_FINGERPRINT_SCHEME}):")));
    assert!(!txt_default.contains("# Glassbox"));
    assert!(!txt_default.contains("Provenance:"));

    let txt_verbose = summary_text(&sampled_report, true);
    assert!(txt_verbose.contains("Provenance:\n"));
    assert!(txt_verbose.contains("file-format"));

    // Verify PDF geometry + image geometry summaries render cleanly without leaking empty sections.
    let mut geo_report = MetadataReport::default();
    geo_report.metadata.status = OperationStatus::Complete;
    geo_report.metadata.format.bucket = "PDF".into();
    geo_report.metadata.pdf = Some(PdfDocumentSignals {
        version: None,
        security_handler_revision: None,
        permissions: Some(0xffff),
        ..PdfDocumentSignals::default()
    });
    geo_report.metadata.native_page_signals = vec![NativePageSignal {
        page_index: 0,
        text_layer: TextLayerStatus::Present,
        ocr_recommended: OcrRecommendation::NotRecommended,
        object_counts: vec![],
        coverage: Completeness::Exact,
        uncertainties: vec![],
        width_points: Some(612.0),
        height_points: Some(792.0),
        rotation_quarter_turns: Some(0),
    }];
    geo_report.metadata.raster = Some(RasterDimensions {
        width_pixels: 800,
        height_pixels: 600,
    });
    let geo_md = summary_markdown(&geo_report, false);
    assert!(geo_md.contains("## PDF geometry"));
    assert!(geo_md.contains("612.00 x 792.00 pt (uniform)"));
    assert!(geo_md.contains("## Image geometry"));
    assert!(geo_md.contains("800 x 600 decoded pixels"));
}

/// Verifies legacy Rust report structs serialize under schema version 2 while
/// canonical v3 projections exclusively stamp schema version 3 with the five
/// top-level v3 blocks (GB-AUD-03).
#[test]
fn legacy_rust_reports_and_v3_projections_use_distinct_schema_versions() {
    use glassbox_inspect::reports::{LEGACY_REPORT_SCHEMA_VERSION, REPORT_SCHEMA_VERSION};

    assert_eq!(LEGACY_REPORT_SCHEMA_VERSION, 2);
    assert_eq!(REPORT_SCHEMA_VERSION, 3);
    assert_eq!(REPORT_SCHEMA_VERSION_V3, REPORT_SCHEMA_VERSION);

    let inspect_report = inspect(&fixtures().join("hello.txt"), &InspectOptions::default());
    let legacy_inspect_json = serde_json::to_value(&inspect_report).unwrap();
    assert_eq!(legacy_inspect_json["schema_version"], 2);
    assert!(legacy_inspect_json.get("metadata").is_some());
    assert!(legacy_inspect_json.get("file").is_none());

    let v3_inspect_json = serde_json::to_value(inspect_report.to_v3(false)).unwrap();
    assert_eq!(v3_inspect_json["schema_version"], 3);
    for key in ["file", "format", "description", "structure", "readiness"] {
        assert!(
            v3_inspect_json.get(key).is_some(),
            "missing v3 inspect block `{key}`: {v3_inspect_json}"
        );
    }

    let extract_report = extract(&fixtures().join("hello.txt"), &ExtractOptions::default());
    let legacy_extract_json = serde_json::to_value(&extract_report).unwrap();
    assert_eq!(legacy_extract_json["schema_version"], 2);

    let v3_extract_json = serde_json::to_value(extract_report.to_v3(false)).unwrap();
    assert_eq!(v3_extract_json["schema_version"], 3);
    assert_eq!(v3_extract_json["metadata"]["schema_version"], 3);
    for key in ["file", "format", "description", "structure", "readiness"] {
        assert!(
            v3_extract_json["metadata"].get(key).is_some(),
            "missing v3 extract metadata block `{key}`: {v3_extract_json}"
        );
    }
}

/// Verifies `structure.pdf.uniform_page_size` is true only on complete uniform
/// scans, false when observed dimensions differ, and omitted when scan coverage
/// is incomplete (GB-AUD-05).
#[test]
fn pdf_uniform_page_size_respects_scan_coverage_and_observed_differences() {
    let make_signal = |page_index: u64, w: f32, h: f32| NativePageSignal {
        page_index,
        text_layer: TextLayerStatus::Present,
        ocr_recommended: OcrRecommendation::NotRecommended,
        object_counts: vec![],
        coverage: Completeness::Exact,
        uncertainties: vec![],
        width_points: Some(w),
        height_points: Some(h),
        rotation_quarter_turns: Some(0),
    };

    // (a) Complete uniform 2-page scan -> Some(true).
    let mut complete = MetadataReport::default();
    complete.metadata.format.bucket = "PDF".into();
    complete.metadata.counts.push(QualifiedCount {
        unit: NativeUnit::PhysicalPage,
        value: Some(2),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    });
    complete.metadata.native_page_signals =
        vec![make_signal(1, 612.0, 792.0), make_signal(2, 612.0, 792.0)];
    let complete_v3 = complete.to_v3(false);
    assert_eq!(
        complete_v3
            .structure
            .pdf
            .as_ref()
            .unwrap()
            .uniform_page_size,
        Some(true)
    );

    // (b) Partial capped scan (4,097 declared pages, uniform scanned prefix) -> None (omitted).
    let mut partial_uniform = MetadataReport::default();
    partial_uniform.metadata.format.bucket = "PDF".into();
    partial_uniform.metadata.counts.push(QualifiedCount {
        unit: NativeUnit::PhysicalPage,
        value: Some(4097),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    });
    partial_uniform.metadata.native_page_signals =
        vec![make_signal(1, 612.0, 792.0), make_signal(2, 612.0, 792.0)];
    partial_uniform.metadata.diagnostics.push(Diagnostic {
        stage: DiagnosticStage::NativeSignals,
        severity: DiagnosticSeverity::Warning,
        code: "pdf_page_signals_capped".into(),
        message: "page signals capped at 4096 pages; remaining pages are unscanned".into(),
        unit_index: None,
    });
    let partial_v3 = partial_uniform.to_v3(false);
    assert_eq!(
        partial_v3.structure.pdf.as_ref().unwrap().uniform_page_size,
        None
    );
    let partial_json = serde_json::to_value(&partial_v3).unwrap();
    assert!(
        partial_json["structure"]["pdf"]
            .get("uniform_page_size")
            .is_none(),
        "incomplete scan must omit uniform_page_size: {partial_json}"
    );

    // (c) Partial capped scan with differing observed pages -> Some(false).
    let mut partial_varying = partial_uniform;
    partial_varying.metadata.native_page_signals[1].width_points = Some(842.0);
    let varying_v3 = partial_varying.to_v3(false);
    assert_eq!(
        varying_v3.structure.pdf.as_ref().unwrap().uniform_page_size,
        Some(false)
    );
}

/// Verifies format classification, detection confidence, and reader eligibility
/// are decoupled for generic ZIPs with Office suffixes, unsupported raster
/// formats (PSD), and conclusive signatures mapped to `other` or `applications`
/// wearing misleading suffixes (GB-AUD-06).
#[test]
fn format_classification_confidence_and_reader_eligibility_are_decoupled() {
    use std::io::Write;

    let dir = scratch("format-decoupling");

    // 1. Generic ZIP named `listing.docx` -> type: "archives", extension: "docx", extension_mismatch: true.
    let listing_docx = dir.join("listing.docx");
    {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&listing_docx).unwrap());
        zip.start_file(
            "notes.txt",
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored),
        )
        .unwrap();
        zip.write_all(b"plain zip payload").unwrap();
        zip.finish().unwrap();
    }
    let zip_report = inspect(&listing_docx, &InspectOptions::default());
    assert_eq!(zip_report.metadata.status, OperationStatus::Complete);
    let zip_v3 = zip_report.to_v3(false);
    assert_eq!(zip_v3.format.format_type, "archives");
    assert_eq!(zip_v3.format.mime.as_deref(), Some("application/zip"));
    assert_eq!(zip_v3.format.extension.as_deref(), Some("docx"));
    assert_eq!(zip_v3.format.extension_mismatch, Some(true));

    // 2. Valid minimal PSD (`8BPS` header) named `regular.psd` -> type: "images",
    //    not failed, no `metadata_reader_failed`, unsupported decoder diagnostic.
    let mut psd_bytes = vec![0u8; 26];
    psd_bytes[0..4].copy_from_slice(b"8BPS");
    psd_bytes[4..6].copy_from_slice(&1u16.to_be_bytes()); // version 1
    psd_bytes[12..14].copy_from_slice(&3u16.to_be_bytes()); // 3 channels (RGB)
    psd_bytes[14..18].copy_from_slice(&16u32.to_be_bytes()); // height
    psd_bytes[18..22].copy_from_slice(&16u32.to_be_bytes()); // width
    psd_bytes[22..24].copy_from_slice(&8u16.to_be_bytes()); // 8-bit depth
    psd_bytes[24..26].copy_from_slice(&3u16.to_be_bytes()); // RGB mode
    let regular_psd = write_fixture(&dir, "regular.psd", &psd_bytes);
    let psd_report = inspect(&regular_psd, &InspectOptions::default());
    assert_ne!(psd_report.metadata.status, OperationStatus::Failed);
    assert_eq!(psd_report.metadata.status, OperationStatus::Unsupported);
    assert!(
        !psd_report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_reader_failed"),
        "PSD must not fail raster reader: {:?}",
        psd_report.metadata.diagnostics
    );
    assert!(
        psd_report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "unsupported_image_format")
    );
    let psd_v3 = psd_report.to_v3(false);
    assert_eq!(psd_v3.format.format_type, "images");
    assert_eq!(
        psd_v3.format.mime.as_deref(),
        Some("image/vnd.adobe.photoshop")
    );
    assert_eq!(psd_v3.format.extension.as_deref(), Some("psd"));
    assert_eq!(psd_v3.format.extension_mismatch, None);

    // Extracting PSD must also report unsupported cleanly rather than failed.
    let psd_extract = extract(&regular_psd, &ExtractOptions::default());
    assert_eq!(psd_extract.metadata.status, OperationStatus::Unsupported);

    // 3a. Conclusive `"other"` signature (PEM private key) named `fake.pdf` ->
    //     type: "other", extension: "pdf", extension_mismatch: true.
    let pem_as_pdf = write_fixture(
        &dir,
        "fake.pdf",
        b"-----BEGIN PRIVATE KEY-----\nMIIBVQIBADANBgkqhkiG9w0BAQEFAASCAT8wggE7AgEAAkEA\n-----END PRIVATE KEY-----\n",
    );
    let pem_v3 = inspect(&pem_as_pdf, &InspectOptions::default()).to_v3(false);
    assert_eq!(pem_v3.format.format_type, "other");
    assert_eq!(pem_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(pem_v3.format.extension_mismatch, Some(true));

    // 3b. Conclusive ELF binary named `binary.pdf` ->
    //     type: "applications", extension: "pdf", extension_mismatch: true.
    let mut elf_bytes = vec![0u8; 64];
    elf_bytes[0..4].copy_from_slice(b"\x7fELF");
    elf_bytes[4] = 2; // 64-bit
    elf_bytes[5] = 1; // little-endian
    elf_bytes[6] = 1; // ELF version 1
    let elf_as_pdf = write_fixture(&dir, "binary.pdf", &elf_bytes);
    let elf_v3 = inspect(&elf_as_pdf, &InspectOptions::default()).to_v3(false);
    assert_eq!(elf_v3.format.format_type, "applications");
    assert_eq!(elf_v3.format.extension.as_deref(), Some("pdf"));
    assert_eq!(elf_v3.format.extension_mismatch, Some(true));

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies a byte-confirmed PSD (`8BPS` header) disguised with a `.png`
/// extension reports `format.type == "images"`, preserves `extension == Some("png")`,
/// never fails inspection or extraction, and produces zero raster decode errors.
#[test]
fn misnamed_psd_with_png_extension_never_triggers_raster_decode_failure() {
    let dir = scratch("misnamed-psd-png");
    let mut psd_bytes = vec![0u8; 26];
    psd_bytes[0..4].copy_from_slice(b"8BPS");
    psd_bytes[4..6].copy_from_slice(&1u16.to_be_bytes());
    psd_bytes[12..14].copy_from_slice(&3u16.to_be_bytes());
    psd_bytes[14..18].copy_from_slice(&16u32.to_be_bytes());
    psd_bytes[18..22].copy_from_slice(&16u32.to_be_bytes());
    psd_bytes[22..24].copy_from_slice(&8u16.to_be_bytes());
    psd_bytes[24..26].copy_from_slice(&3u16.to_be_bytes());
    let misnamed_psd = write_fixture(&dir, "misnamed_psd.png", &psd_bytes);

    let inspected = inspect(&misnamed_psd, &InspectOptions::default());
    assert_ne!(inspected.metadata.status, OperationStatus::Failed);
    assert_eq!(inspected.metadata.status, OperationStatus::Unsupported);
    assert!(
        !inspected
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error),
        "inspect must produce zero error diagnostics: {:?}",
        inspected.metadata.diagnostics
    );
    let inspect_v3 = inspected.to_v3(false);
    assert_eq!(inspect_v3.format.format_type, "images");
    assert_eq!(inspect_v3.format.extension.as_deref(), Some("png"));
    assert_eq!(
        inspect_v3.format.mime.as_deref(),
        Some("image/vnd.adobe.photoshop")
    );

    let mut inspector = Inspector::default();
    let extracted = inspector.extract(&misnamed_psd, &ExtractOptions::default());
    assert_ne!(extracted.metadata.status, OperationStatus::Failed);
    assert_eq!(extracted.metadata.status, OperationStatus::Unsupported);
    assert!(
        !extracted
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.severity == DiagnosticSeverity::Error || d.code == "image"),
        "extract must produce zero images::inspect decode errors: {:?}",
        extracted.metadata.diagnostics
    );
    let extract_v3 = extracted.to_v3(false);
    assert_eq!(extract_v3.metadata.format.format_type, "images");
    assert_eq!(extract_v3.metadata.format.extension.as_deref(), Some("png"));
    assert_eq!(
        extract_v3.metadata.format.mime.as_deref(),
        Some("image/vnd.adobe.photoshop")
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies out-of-range extraction selection fails the top-level extraction
/// operation while preserving the nested standalone inspection status as
/// `complete` with zero metadata diagnostics (GB-AUD-17).
#[test]
fn out_of_range_extract_keeps_nested_inspection_status_complete() {
    use glassbox_inspect::reports::{NativeRange, NativeSelection, OcrOptions};

    let pdf = fixtures().join("native.pdf");
    let standalone = inspect(&pdf, &InspectOptions::default()).to_v3(false);
    assert_eq!(standalone.status, OperationStatus::Complete);
    assert!(standalone.diagnostics.is_empty());

    let report = extract(
        &pdf,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 99, end: 99 }],
            },
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    assert_eq!(report.status, OperationStatus::Failed);
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    assert!(report.metadata.diagnostics.is_empty());
    assert!(
        report
            .diagnostics
            .iter()
            .any(|d| d.stage == DiagnosticStage::Selection)
    );

    let v3 = report.to_v3(false);
    assert_eq!(v3.status, OperationStatus::Failed);
    assert_eq!(v3.metadata.status, OperationStatus::Complete);
    assert!(v3.metadata.diagnostics.is_empty());
    assert!(
        v3.diagnostics
            .iter()
            .any(|d| d.stage == DiagnosticStage::Selection)
    );
    let json = serde_json::to_value(&v3).unwrap();
    assert_eq!(json["status"], "failed");
    assert_eq!(json["metadata"]["status"], "complete");
    assert!(json["metadata"].get("diagnostics").is_none());
    assert!(
        json["diagnostics"]
            .as_array()
            .is_some_and(|d| !d.is_empty())
    );
}

/// Verifies `structure.names.json_pointers` emits unambiguous RFC 6901-escaped
/// schema pointers with `*` array wildcards and `structure.names.xml_namespaces`
/// publishes the prefix-to-URI map for generated `nsN` XML prefixes (GB-AUD-18).
#[test]
fn structured_json_pointers_and_xml_namespaces_are_unambiguous() {
    let dir = scratch("structured-paths");

    // JSON with dotted key vs nested object, array wildcard, and RFC 6901 escapes (`/` and `~`).
    let json_path = write_fixture(
        &dir,
        "schema.json",
        br#"{"a.b": 1, "a": {"b": 2}, "items": [{"id": 3}], "k/s~t": 4}"#,
    );
    let json_v3 = inspect(&json_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(json_v3.status, OperationStatus::Complete);
    let json_names = json_v3
        .structure
        .names
        .as_ref()
        .expect("structure.names expected for JSON");
    assert!(json_names.xml_namespaces.is_empty());
    let mut pointers = json_names.json_pointers.clone();
    pointers.sort();
    assert_eq!(
        pointers,
        vec![
            "/a.b".to_owned(),
            "/a/b".to_owned(),
            "/items/*/id".to_owned(),
            "/k~1s~0t".to_owned(),
        ]
    );

    // Namespaced XML must publish the exact `nsN` -> URI map alongside `xml_paths`.
    let xml_path = write_fixture(
        &dir,
        "namespaced.xml",
        br#"<?xml version="1.0" encoding="UTF-8"?>
<root xmlns:a="urn:example:alpha" xmlns:b="urn:example:beta">
  <a:item><b:code>42</b:code></a:item>
</root>"#,
    );
    let xml_v3 = inspect(&xml_path, &InspectOptions::default()).to_v3(false);
    assert_eq!(xml_v3.status, OperationStatus::Complete);
    let xml_names = xml_v3
        .structure
        .names
        .as_ref()
        .expect("structure.names expected for XML");
    assert!(
        xml_names
            .xml_paths
            .iter()
            .any(|path| path.contains("ns0:item") && path.contains("ns1:code")),
        "expected generated ns0/ns1 prefixes in xml_paths: {:?}",
        xml_names.xml_paths
    );
    assert_eq!(
        xml_names.xml_namespaces.get("ns0").map(String::as_str),
        Some("urn:example:alpha")
    );
    assert_eq!(
        xml_names.xml_namespaces.get("ns1").map(String::as_str),
        Some("urn:example:beta")
    );
    let xml_json = serde_json::to_value(&xml_v3).unwrap();
    assert_eq!(
        xml_json["structure"]["names"]["xml_namespaces"],
        serde_json::json!({
            "ns0": "urn:example:alpha",
            "ns1": "urn:example:beta",
        })
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Writes a synthetic ZIP archive under a test-owned scratch directory.
///
/// Accepts destination directory, filename, and `(entry_name, bytes)` pairs.
/// Returns the written archive path. ZIP creation or I/O failures panic.
fn write_zip_fixture(directory: &Path, name: &str, entries: &[(&str, &[u8])]) -> PathBuf {
    use std::io::Write;
    let path = directory.join(name);
    let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for (entry_name, bytes) in entries {
        writer
            .start_file(*entry_name, zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap();
    path
}

/// Builds a minimal 64-byte little-endian ELF64 executable header for spoofing tests.
///
/// Accepts no parameters. Returns a byte vector matching the ELF magic signature
/// without invoking any external toolchain. Cannot fail.
fn minimal_elf64_bytes() -> Vec<u8> {
    let mut bytes = vec![0u8; 64];
    bytes[0..4].copy_from_slice(b"\x7fELF");
    bytes[4] = 2; // 64-bit
    bytes[5] = 1; // little-endian
    bytes[6] = 1; // ELF version 1
    bytes[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    bytes[18..20].copy_from_slice(&0x3eu16.to_le_bytes()); // EM_X86_64
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    bytes
}

/// Verifies byte-confirmed HTML and ELF payloads disguised as `.parquet` report
/// their true format with `extension_mismatch: true` and never route to Parquet.
///
/// Accepts no parameters. Panics if spoofed HTML/ELF `.parquet` files lose
/// byte-confirmed identity, fail to mark `extension_mismatch`, report Parquet
/// diagnostics or provenance, or misroute into `parquet-identity`.
#[test]
fn spoofed_html_and_elf_named_parquet_do_not_misroute_to_parquet() {
    let dir = scratch("spoofed-parquet");

    let html_path = write_fixture(
        &dir,
        "spoof.parquet",
        b"<!doctype html><html><body>hi</body></html>",
    );
    let html_report = inspect(&html_path, &InspectOptions::default());
    let html_v3 = html_report.to_v3(true);
    assert_eq!(html_v3.format.format_type, "web");
    assert_eq!(html_v3.format.extension.as_deref(), Some("parquet"));
    assert_eq!(html_v3.format.extension_mismatch, Some(true));
    assert_eq!(html_v3.readiness.extractable, "supported");
    assert!(
        !html_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "parquet_identification_only"),
        "spoofed HTML must not emit parquet_identification_only: {:?}",
        html_v3.diagnostics
    );
    assert!(
        !html_report
            .metadata
            .provenance
            .iter()
            .any(|p| p.reader == "parquet-identity"),
        "spoofed HTML must not record parquet-identity provenance: {:?}",
        html_report.metadata.provenance
    );

    let elf_path = write_fixture(&dir, "spoof_elf.parquet", &minimal_elf64_bytes());
    let elf_report = inspect(&elf_path, &InspectOptions::default());
    let elf_v3 = elf_report.to_v3(true);
    assert_eq!(elf_v3.format.format_type, "applications");
    assert_eq!(elf_v3.format.extension.as_deref(), Some("parquet"));
    assert_eq!(elf_v3.format.extension_mismatch, Some(true));
    assert_eq!(elf_v3.readiness.extractable, "unsupported");
    assert!(
        !elf_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "parquet_identification_only"),
        "spoofed ELF must not emit parquet_identification_only: {:?}",
        elf_v3.diagnostics
    );
    assert!(
        !elf_report
            .metadata
            .provenance
            .iter()
            .any(|p| p.reader == "parquet-identity"),
        "spoofed ELF must not record parquet-identity provenance: {:?}",
        elf_report.metadata.provenance
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies generic ZIP archives named `.pages`, `.numbers`, `.key`, or `.cbz`
/// fall through to generic ZIP identification with `extension_mismatch: true`,
/// while legitimate iWork and CBZ archives retain their specialized identities.
///
/// Accepts no parameters. Panics if generic ZIPs are misclassified as iWork or
/// CBZ, fail to flag `extension_mismatch`, emit `iwork_preview` errors on
/// extraction, or if valid iWork/CBZ archives regress.
#[test]
fn generic_zips_named_iwork_or_cbz_fall_through_while_legitimate_archives_match() {
    let dir = scratch("zip-container-validation");
    let mut inspector = Inspector::default();

    for ext in ["pages", "numbers", "key", "cbz"] {
        let generic = write_zip_fixture(
            &dir,
            &format!("generic.{ext}"),
            &[("readme.txt", b"just a generic zip archive")],
        );
        let inspected = inspect(&generic, &InspectOptions::default());
        let v3 = inspected.to_v3(true);
        assert_eq!(
            v3.format.format_type, "archives",
            "generic.{ext} must resolve to archives"
        );
        assert_eq!(v3.format.extension.as_deref(), Some(ext));
        assert_eq!(v3.format.extension_mismatch, Some(true));
        assert_eq!(v3.readiness.extractable, "identification_only");
        assert!(
            inspected
                .metadata
                .provenance
                .iter()
                .any(|p| p.reader == "zip-directory"),
            "generic.{ext} should record zip-directory provenance: {:?}",
            inspected.metadata.provenance
        );
        assert!(
            !inspected
                .metadata
                .provenance
                .iter()
                .any(|p| matches!(p.reader.as_str(), "iwork-archive" | "cbz-index")),
            "generic.{ext} must not record iwork-archive or cbz-index provenance: {:?}",
            inspected.metadata.provenance
        );

        let extracted = inspector.extract(&generic, &ExtractOptions::default());
        assert!(
            !extracted
                .diagnostics
                .iter()
                .any(|d| d.code == "iwork_preview"),
            "generic.{ext} extraction must not emit iwork_preview error: {:?}",
            extracted.diagnostics
        );
    }

    // A `.cbz` containing only macOS resource-fork image entries must also fall through to generic ZIP.
    let macos_only_cbz = write_zip_fixture(
        &dir,
        "macos_only.cbz",
        &[("__MACOSX/._01.png", b"resource fork")],
    );
    let macos_v3 = inspect(&macos_only_cbz, &InspectOptions::default()).to_v3(false);
    assert_eq!(macos_v3.format.format_type, "archives");
    assert_eq!(macos_v3.format.extension.as_deref(), Some("cbz"));
    assert_eq!(macos_v3.format.extension_mismatch, Some(true));
    assert_eq!(macos_v3.readiness.extractable, "identification_only");

    // Positive iWork case: Index/Document.iwa without QuickLook preview is still recognized as office_docs.
    let valid_pages = write_zip_fixture(&dir, "doc.pages", &[("Index/Document.iwa", b"iwa-bytes")]);
    let pages_report = inspect(&valid_pages, &InspectOptions::default());
    let pages_v3 = pages_report.to_v3(true);
    assert_eq!(pages_v3.format.format_type, "office_docs");
    assert_eq!(pages_v3.format.extension.as_deref(), Some("pages"));
    assert_eq!(pages_v3.format.extension_mismatch, None);
    assert!(
        pages_report
            .metadata
            .provenance
            .iter()
            .any(|p| p.reader == "iwork-archive")
    );

    // Positive CBZ case: archive with a real image entry is recognized as comics.
    let png_bytes = std::fs::read(fixtures().join("image.png")).unwrap();
    let valid_cbz = write_zip_fixture(&dir, "comic.cbz", &[("01.png", &png_bytes)]);
    let cbz_report = inspect(&valid_cbz, &InspectOptions::default());
    let cbz_v3 = cbz_report.to_v3(true);
    assert_eq!(cbz_v3.format.format_type, "comics");
    assert_eq!(cbz_v3.format.extension.as_deref(), Some("cbz"));
    assert_eq!(cbz_v3.format.extension_mismatch, None);
    assert!(
        cbz_report
            .metadata
            .provenance
            .iter()
            .any(|p| p.reader == "cbz-index")
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies `structure.model` is omitted on non-model reports and projects cleanly on model reports
/// with `companion_files` emitted by default, `sources` gated on `verbose`, and new `NativeUnit` counts.
///
/// Accepts no parameters. Panics if non-model JSON contains `structure.model`, if verbose gating
/// leaks `sources` in quiet mode, or if round-trip serde fails.
#[test]
fn structure_model_omission_and_verbose_sources_projection() {
    use glassbox_inspect::models::{
        ModelFactSource, ModelFormatKind, ModelMetadata, ModelModalities, ModelShard, OnnxSummary,
        OnnxTensorDesc,
    };
    use std::collections::BTreeMap;

    // 1. Non-model report must omit `structure.model` completely.
    let pdf_v3 = inspect(&fixtures().join("native.pdf"), &InspectOptions::default()).to_v3(false);
    let pdf_json = serde_json::to_value(&pdf_v3).unwrap();
    assert!(pdf_json["structure"].get("model").is_none());

    // 2. Populated model report projects all fields and gates `sources` behind `verbose == true`.
    let mut model = ModelMetadata::new(ModelFormatKind::Onnx);
    model.format_version = Some("ir_v10".to_owned());
    model.architecture = Some("qwen3".to_owned());
    model.task = Some("text_generation".to_owned());
    model.modalities = Some(ModelModalities {
        inputs: vec!["text".to_owned()],
        outputs: vec!["text".to_owned()],
    });
    model.capabilities = vec!["quantized".to_owned(), "reasoning".to_owned()];
    model.parameter_count = Some(7_600_000_000);
    model.quantization = Some("Q4_K_M".to_owned());
    model.dtypes.insert("Q4_K".to_owned(), 291);
    model.context_length = Some(32_768);
    model.vocab_size = Some(151_936);
    model.license = Some("apache-2.0".to_owned());
    model.base_model = Some("Qwen/Qwen3-8B".to_owned());
    model.huggingface_repo = Some("https://huggingface.co/Qwen/Qwen3-8B".to_owned());
    model.package_bytes = Some(4_500_000_000);
    model.shard = Some(ModelShard {
        index: 1,
        count: 2,
        complete: true,
    });
    model.onnx = Some(OnnxSummary {
        opsets: BTreeMap::from([("".to_owned(), 17)]),
        node_count: Some(120),
        initializer_count: Some(64),
        inputs: vec![OnnxTensorDesc {
            name: "input_ids".to_owned(),
            dtype: Some("INT64".to_owned()),
            dims: vec!["batch".to_owned(), "seq".to_owned()],
        }],
        outputs: vec![OnnxTensorDesc {
            name: "logits".to_owned(),
            dtype: Some("FLOAT".to_owned()),
            dims: vec!["batch".to_owned(), "seq".to_owned(), "vocab".to_owned()],
        }],
        external_weights: true,
        io_truncated: false,
    });
    model.companion_files = vec!["README.md".to_owned(), "config.json".to_owned()];
    model
        .sources
        .insert("architecture".to_owned(), ModelFactSource::SiblingConfig);
    model
        .sources
        .insert("license".to_owned(), ModelFactSource::ReadmeFrontmatter);

    let mut report = MetadataReport::default();
    report.metadata.status = OperationStatus::Complete;
    report.metadata.identity.path = PathBuf::from("/models/model.onnx");
    report.metadata.format.bucket = "AI Models".to_owned();
    report.metadata.format.extension = "onnx".to_owned();
    report.metadata.extraction_support = SupportStatus::IdentificationOnly;
    report.metadata.counts.push(QualifiedCount {
        unit: NativeUnit::Tensor,
        value: Some(291),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    });
    report.metadata.counts.push(QualifiedCount {
        unit: NativeUnit::ModelShard,
        value: Some(2),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    });
    report.metadata.counts.push(QualifiedCount {
        unit: NativeUnit::RecordBatch,
        value: Some(5),
        source: FactSource::NativeStructure,
        completeness: Completeness::Exact,
    });
    report.metadata.model = Some(model);

    let quiet = report.to_v3(false);
    let quiet_json = serde_json::to_value(&quiet).unwrap();
    assert_eq!(quiet_json["format"]["type"], "ai_models");
    assert_eq!(quiet_json["structure"]["counts"]["tensors"], 291);
    assert_eq!(quiet_json["structure"]["counts"]["shards"], 2);
    assert_eq!(quiet_json["structure"]["counts"]["record_batches"], 5);
    assert_eq!(quiet_json["structure"]["model"]["format"], "onnx");
    assert_eq!(
        quiet_json["structure"]["model"]["companion_files"],
        serde_json::json!(["README.md", "config.json"])
    );
    assert!(quiet_json["structure"]["model"].get("sources").is_none());
    assert!(
        quiet_json["structure"]["model"]["onnx"]
            .get("io_truncated")
            .is_none()
    );
    assert_eq!(quiet_json["structure"]["model"]["onnx"]["node_count"], 120);
    assert_eq!(
        quiet_json["structure"]["model"]["onnx"]["initializer_count"],
        64
    );
    let round_trip: InspectReportV3 = serde_json::from_value(quiet_json).unwrap();
    assert_eq!(round_trip, quiet);

    let verbose = report.to_v3(true);
    let verbose_json = serde_json::to_value(&verbose).unwrap();
    assert_eq!(
        verbose_json["structure"]["model"]["sources"],
        serde_json::json!({
            "architecture": "sibling_config",
            "license": "readme_frontmatter"
        })
    );
    let verbose_round_trip: InspectReportV3 = serde_json::from_value(verbose_json).unwrap();
    assert_eq!(verbose_round_trip, verbose);
}

/// Builds a minimal valid FlatBuffers Arrow IPC Stream `Schema` message prefixed by `0xFFFFFFFF + meta_len`.
///
/// Accepts no parameters. Returns a valid Arrow IPC Stream header byte vector whose
/// `Message` root table has `version = V5 (4)`, `header_type = Schema (1)`, and a
/// valid in-bounds `Schema` subtable. Cannot fail.
fn minimal_arrow_stream_schema_bytes() -> Vec<u8> {
    // 0..4: root uoffset = 4 (Message table starts at 4)
    // Message table at 4 (table_len = 16):
    //   4..8:   soffset to vtable = -(16) => vtable at 20
    //   8..10:  version (i16) = 4 (V5)
    //   10:     header_type (u8) = 1 (Schema)
    //   11:     pad
    //   12..16: header uoffset = 24 => Schema table at 12 + 24 = 36
    // Message vtable at 20 (vtable_len = 10, padded to 16 bytes -> 20..36):
    //   20..22: vtable_len = 10
    //   22..24: table_len = 16
    //   24..26: field 0 (version) offset = 4
    //   26..28: field 1 (header_type) offset = 6
    //   28..30: field 2 (header) offset = 8
    // Schema table at 36 (table_len = 4):
    //   36..40: soffset to vtable = -4 => vtable at 40
    // Schema vtable at 40 (vtable_len = 4):
    //   40..42: vtable_len = 4
    //   42..44: table_len = 4
    let mut fb = vec![0u8; 44];
    fb[0..4].copy_from_slice(&4u32.to_le_bytes());
    fb[4..8].copy_from_slice(&(-16i32).to_le_bytes());
    fb[8..10].copy_from_slice(&4i16.to_le_bytes());
    fb[10] = 1u8;
    fb[12..16].copy_from_slice(&24u32.to_le_bytes());
    fb[20..22].copy_from_slice(&10u16.to_le_bytes());
    fb[22..24].copy_from_slice(&16u16.to_le_bytes());
    fb[24..26].copy_from_slice(&4u16.to_le_bytes());
    fb[26..28].copy_from_slice(&6u16.to_le_bytes());
    fb[28..30].copy_from_slice(&8u16.to_le_bytes());
    fb[36..40].copy_from_slice(&(-4i32).to_le_bytes());
    fb[40..42].copy_from_slice(&4u16.to_le_bytes());
    fb[42..44].copy_from_slice(&4u16.to_le_bytes());

    let mut stream = Vec::with_capacity(8 + fb.len());
    stream.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    stream.extend_from_slice(&(fb.len() as u32).to_le_bytes());
    stream.extend_from_slice(&fb);
    stream
}

/// Builds a minimal valid 0-batch Apache Arrow IPC File (`ARROW1\0\0` + EOS + `Footer` + trailer).
///
/// Accepts no parameters. Returns a valid Arrow IPC File byte vector whose FlatBuffers `Footer`
/// carries `version = V5 (4)`, an empty `Schema` table, and an empty `recordBatches` vector.
/// Cannot fail.
fn minimal_arrow_ipc_file_bytes() -> Vec<u8> {
    // Footer FlatBuffer (52 bytes):
    //   0..4:   root uoffset = 4 (Footer table at 4)
    //   Footer table at 4 (table_len = 16):
    //     4..8:   soffset to vtable = -16 => vtable at 20
    //     8..10:  version (i16) = 4 (V5)
    //     10..12: pad
    //     12..16: schema uoffset = 24 => Schema table at 12 + 24 = 36
    //     (recordBatches omitted / default empty, or vtable slot 3 -> 0)
    //   Footer vtable at 20 (vtable_len = 12, padded to 16 -> 20..36):
    //     20..22: vtable_len = 12
    //     22..24: table_len = 16
    //     24..26: field 0 (version) offset = 4
    //     26..28: field 1 (schema) offset = 8
    //     28..30: field 2 (dictionaries) offset = 0
    //     30..32: field 3 (recordBatches) offset = 0
    //   Schema table at 36 (table_len = 4):
    //     36..40: soffset to vtable = -4 => vtable at 40
    //   Schema vtable at 40 (vtable_len = 4):
    //     40..42: vtable_len = 4
    //     42..44: table_len = 4
    let mut footer = vec![0u8; 44];
    footer[0..4].copy_from_slice(&4u32.to_le_bytes());
    footer[4..8].copy_from_slice(&(-16i32).to_le_bytes());
    footer[8..10].copy_from_slice(&4i16.to_le_bytes());
    footer[12..16].copy_from_slice(&24u32.to_le_bytes());
    footer[20..22].copy_from_slice(&12u16.to_le_bytes());
    footer[22..24].copy_from_slice(&16u16.to_le_bytes());
    footer[24..26].copy_from_slice(&4u16.to_le_bytes());
    footer[26..28].copy_from_slice(&8u16.to_le_bytes());
    footer[36..40].copy_from_slice(&(-4i32).to_le_bytes());
    footer[40..42].copy_from_slice(&4u16.to_le_bytes());
    footer[42..44].copy_from_slice(&4u16.to_le_bytes());

    let mut file = Vec::new();
    file.extend_from_slice(b"ARROW1\0\0");
    file.extend_from_slice(&minimal_arrow_stream_schema_bytes());
    file.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0]);
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(b"ARROW1");
    file
}

/// Verifies Tier A bounded magic detection (GGUF, Arrow IPC File, Feather v1, Arrow IPC Stream)
/// and `Inspector::extract` early-stop ahead of legacy content readers on model and Arrow inputs.
///
/// Accepts no parameters. Panics if Tier A magic fails to classify extensionless GGUF/Arrow files,
/// fails to flag suffix mismatches, or if `extract` runs legacy content readers instead of returning
/// `status: Unsupported`, empty `content.units`, and `identification_only` readiness.
#[test]
fn tier_a_magic_detection_and_extract_early_stop_on_models_and_arrow() {
    use glassbox_inspect::reports::OmissionStatus;

    let dir = scratch("model-arrow-detect-extract");

    let mut gguf_bytes = Vec::new();
    gguf_bytes.extend_from_slice(b"GGUF");
    gguf_bytes.extend_from_slice(&3u32.to_le_bytes());
    gguf_bytes.extend_from_slice(&[0u8; 32]);

    // Extensionless Ollama-style GGUF blob classifies as ai_models with no mismatch.
    let ollama_blob = write_fixture(&dir, "sha256-deadbeef", &gguf_bytes);
    let ollama_v3 = inspect(&ollama_blob, &InspectOptions::default()).to_v3(false);
    assert_eq!(ollama_v3.format.format_type, "ai_models");
    assert_eq!(ollama_v3.format.mime.as_deref(), Some("application/x-gguf"));
    assert_eq!(ollama_v3.format.extension, None);
    assert_eq!(ollama_v3.format.extension_mismatch, None);

    // GGUF bytes renamed to `.txt` flags extension_mismatch: true and stops extract early.
    let gguf_as_txt = write_fixture(&dir, "disguised.txt", &gguf_bytes);
    let gguf_txt_v3 = inspect(&gguf_as_txt, &InspectOptions::default()).to_v3(false);
    assert_eq!(gguf_txt_v3.format.format_type, "ai_models");
    assert_eq!(gguf_txt_v3.format.extension.as_deref(), Some("txt"));
    assert_eq!(gguf_txt_v3.format.extension_mismatch, Some(true));

    // Arrow IPC File, Feather v1, and Arrow IPC Stream magic detection.
    let arrow_file = write_fixture(&dir, "data.arrow", &minimal_arrow_ipc_file_bytes());
    let arrow_v3 = inspect(&arrow_file, &InspectOptions::default()).to_v3(false);
    assert_eq!(arrow_v3.format.format_type, "tabular_data");
    assert_eq!(
        arrow_v3.format.mime.as_deref(),
        Some("application/vnd.apache.arrow.file")
    );
    assert_eq!(arrow_v3.format.extension_mismatch, None);

    let feather_file = write_fixture(&dir, "legacy.feather", b"FEA1stub");
    let feather_v3 = inspect(&feather_file, &InspectOptions::default()).to_v3(false);
    assert_eq!(feather_v3.format.format_type, "tabular_data");
    assert_eq!(
        feather_v3.format.mime.as_deref(),
        Some("application/vnd.apache.arrow.feather")
    );

    let stream_file = write_fixture(&dir, "stream_no_ext", &minimal_arrow_stream_schema_bytes());
    let stream_v3 = inspect(&stream_file, &InspectOptions::default()).to_v3(false);
    assert_eq!(stream_v3.format.format_type, "tabular_data");
    assert_eq!(
        stream_v3.format.mime.as_deref(),
        Some("application/vnd.apache.arrow.stream")
    );
    assert_eq!(stream_v3.format.extension, None);

    // `extract` early-stop on `.gguf`, `.safetensors`, `.onnx`, `.arrow`, and disguised GGUF `.txt`.
    let gguf_file = write_fixture(&dir, "model.gguf", &gguf_bytes);
    let safetensors_file = write_fixture(
        &dir,
        "weights.safetensors",
        b"\x02\x00\x00\x00\x00\x00\x00\x00{}",
    );
    let onnx_file = write_fixture(
        &dir,
        "graph.onnx",
        &[
            0x08, 0x0A, // ir_version = 10
            0x12, 0x04, b't', b'e', b's', b't', // producer_name = "test"
            0x42, 0x02, 0x10, 0x11, // opset_import { version: 17 }
        ],
    );

    for target in [
        &gguf_file,
        &gguf_as_txt,
        &safetensors_file,
        &onnx_file,
        &arrow_file,
    ] {
        let extracted = extract(target, &ExtractOptions::default());
        assert_eq!(
            extracted.status,
            OperationStatus::Unsupported,
            "expected Unsupported for {}",
            target.display()
        );
        assert_eq!(extracted.selection.omitted, OmissionStatus::Unsupported);
        assert!(extracted.content.units.is_empty());
        assert_eq!(
            extracted.metadata.extraction_support,
            SupportStatus::IdentificationOnly
        );
        let extracted_v3 = extracted.to_v3(false);
        assert_eq!(extracted_v3.status, OperationStatus::Unsupported);
        assert_eq!(
            extracted_v3.metadata.readiness.extractable,
            "identification_only"
        );
        assert!(
            extracted_v3
                .diagnostics
                .iter()
                .any(|d| d.code == "extract_unsupported_format"),
            "expected content-free extract_unsupported_format diagnostic for {}",
            target.display()
        );
    }

    // [B6]: A byte-confirmed PAR1 Parquet file named `misnamed.arrow` must NOT trigger the
    // Arrow early-stop; it preserves Parquet byte identity and Parquet reader provenance.
    {
        use parquet_reader::data_type::Int64Type;
        use parquet_reader::file::properties::WriterProperties;
        use parquet_reader::file::writer::SerializedFileWriter;
        use parquet_reader::schema::parser::parse_message_type;
        use std::sync::Arc;

        let misnamed_parquet = dir.join("misnamed.arrow");
        let schema = Arc::new(parse_message_type("message row { REQUIRED INT64 id; }").unwrap());
        let mut writer = SerializedFileWriter::new(
            std::fs::File::create(&misnamed_parquet).unwrap(),
            schema,
            Arc::new(WriterProperties::default()),
        )
        .unwrap();
        let mut rg = writer.next_row_group().unwrap();
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<Int64Type>()
            .write_batch(&[1, 2, 3], None, None)
            .unwrap();
        col.close().unwrap();
        rg.close().unwrap();
        writer.close().unwrap();

        let extracted_pq = extract(&misnamed_parquet, &ExtractOptions::default());
        assert_eq!(
            extracted_pq.metadata.format.detected_mime.as_deref(),
            Some("application/vnd.apache.parquet")
        );
        assert!(
            extracted_pq
                .metadata
                .provenance
                .iter()
                .any(|p| p.reader == "parquet-footer"),
            "expected parquet-footer provenance: {:?}",
            extracted_pq.metadata.provenance
        );
        assert!(extracted_pq.metadata.shape.is_some());
        assert!(
            !extracted_pq
                .diagnostics
                .iter()
                .any(|d| d.code == "extract_unsupported_format"),
            "byte-confirmed Parquet named .arrow must not trigger Arrow early-stop: {:?}",
            extracted_pq.diagnostics
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies external callers can construct `ExtractReportV3` using both full
/// struct literals and struct update syntax with zero private fields and
/// unchanged schema v3 JSON (`AOE-09`).
///
/// Accepts no parameters. Constructs `ExtractReportV3` directly from this
/// external integration test crate via full literal and `..base` update syntax
/// and asserts byte-identical JSON round-trip. Panics on schema drift.
#[test]
fn extract_report_v3_allows_external_struct_literal_and_update_construction() {
    use glassbox_inspect::reports::{ExtractedContent, SelectionReport};

    let base_meta = inspect_to_v3(&MetadataReport::default(), false);
    let constructed = ExtractReportV3 {
        schema_version: REPORT_SCHEMA_VERSION_V3,
        kind: "extract".to_owned(),
        status: OperationStatus::Complete,
        completeness: Completeness::Exact,
        page_count: None,
        pages_needing_ocr: None,
        metadata: base_meta,
        selection: SelectionReport::default(),
        content: ExtractedContent::default(),
        diagnostics: Vec::new(),
        artifacts: Vec::new(),
        provenance: None,
        media: None,
    };
    let updated = ExtractReportV3 {
        status: OperationStatus::Partial,
        completeness: Completeness::Partial,
        page_count: Some(5),
        pages_needing_ocr: Some(vec![4]),
        ..constructed.clone()
    };
    assert_eq!(constructed.status, OperationStatus::Complete);
    assert_eq!(updated.status, OperationStatus::Partial);
    assert_eq!(updated.completeness, Completeness::Partial);
    assert_eq!(updated.schema_version, REPORT_SCHEMA_VERSION_V3);
    assert_eq!(updated.page_count, Some(5));
    assert_eq!(updated.pages_needing_ocr, Some(vec![4]));

    let constructed_json = serde_json::to_value(&constructed).unwrap();
    assert!(constructed_json.get("page_count").is_none());
    assert!(constructed_json.get("pages_needing_ocr").is_none());

    let json = serde_json::to_string(&updated).unwrap();
    assert!(!json.contains("rich_companion"));
    let updated_val: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(updated_val["page_count"], 5);
    assert_eq!(updated_val["pages_needing_ocr"], serde_json::json!([4]));
    let decoded: ExtractReportV3 = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, updated);
}

/// Builds a compact deterministic PDF for v3 wire contract tests.
///
/// Each page spec is `(Option<digital_text>, draw_scan_image)`.
fn build_v3_test_pdf(pages: &[(Option<&str>, bool)], page_labels: Option<&str>) -> Vec<u8> {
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

    let labels = page_labels
        .map(|nums| format!(" /PageLabels << /Nums [{nums}] >>"))
        .unwrap_or_default();
    let _catalog = push_obj(format!("<< /Type /Catalog /Pages 2 0 R{labels} >>").as_bytes());
    let first_page_obj = 5usize;
    let mut kids = Vec::new();
    let mut next_obj = first_page_obj;
    let mut page_ids = Vec::new();
    let mut content_ids: Vec<Option<usize>> = Vec::new();
    for &(text, scan) in pages {
        let pid = next_obj;
        next_obj += 1;
        page_ids.push(pid);
        kids.push(format!("{pid} 0 R"));
        if text.is_some() || scan {
            content_ids.push(Some(next_obj));
            next_obj += 1;
        } else {
            content_ids.push(None);
        }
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
    let _img = push_obj(
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\nstream\n\xff\xff\xff\nendstream",
    );

    for (idx, &(text, scan)) in pages.iter().enumerate() {
        let _pid = page_ids[idx];
        let contents_ref = content_ids[idx]
            .map(|cid| format!(" /Contents {cid} 0 R"))
            .unwrap_or_default();
        let res = match (text.is_some(), scan) {
            (true, true) => " /Resources << /Font << /F1 3 0 R >> /XObject << /Scan 4 0 R >> >>",
            (true, false) => " /Resources << /Font << /F1 3 0 R >> >>",
            (false, true) => " /Resources << /XObject << /Scan 4 0 R >> >>",
            (false, false) => "",
        };
        let _ = push_obj(format!("<< /Type /Page /Parent 2 0 R{res}{contents_ref} >>").as_bytes());
        if content_ids[idx].is_some() {
            let mut body = String::new();
            if scan {
                body.push_str("q 600 0 0 800 0 0 cm /Scan Do Q\n");
            }
            if let Some(t) = text {
                body.push_str(&format!("BT /F1 18 Tf 50 700 Td ({t}) Tj ET"));
            }
            let stream = format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len());
            let _ = push_obj(stream.as_bytes());
        }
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

/// Verifies ADR-002 and ADR-003 schema v3 semantics across digital, blank, mixed-scan,
/// clean-subset, all-scanned, fatal-PDF, raster, iWork, and non-PDF extractions (`V-PWA-02`, `V-PWA-03`, `V-PWA-04`).
#[test]
fn adr002_and_adr003_v3_pdf_slots_omissions_and_unsupported_boundaries() {
    use glassbox_inspect::reports::{NativeRange, NativeSelection, ThumbnailOptions};
    use glassbox_inspect::{ByteExtractOptions, extract_bytes};

    let dir = scratch("adr002-v3");

    // 1. Clean 2-page digital PDF (page 1 digital, page 2 verified blank).
    let digital_blank_pdf =
        build_v3_test_pdf(&[(Some("Clean digital text."), false), (None, false)], None);
    let digital_v3 = extract_bytes(
        &digital_blank_pdf,
        "digital_blank.pdf",
        &ByteExtractOptions::default(),
    )
    .report
    .to_v3(false);
    let digital_json = serde_json::to_value(&digital_v3).unwrap();
    assert_eq!(digital_json["status"], "complete");
    assert_eq!(digital_json["completeness"], "exact");
    assert_eq!(digital_json["page_count"], 2);
    assert_eq!(digital_json["pages_needing_ocr"], serde_json::json!([]));
    assert_eq!(digital_json["content"]["units"][0]["unit"], "physical_page");
    assert_eq!(digital_json["content"]["units"][0]["unit_index"], 1);
    assert_eq!(digital_json["content"]["units"][0]["source_part"], "page 1");
    assert!(digital_json["content"]["units"][0].get("status").is_none());
    assert_eq!(digital_json["content"]["units"][1]["status"], "blank");
    assert_eq!(digital_json["content"]["units"][1]["text"], "");
    assert_eq!(digital_json["content"]["units"][1]["completeness"], "exact");

    // 2. Mixed 5-page labeled PDF with scanned page 4 (`i, ii, iii, iv, 1`).
    let mixed_pdf = build_v3_test_pdf(
        &[
            (Some("Page one digital"), false),
            (Some("Page two digital"), false),
            (Some("Page three digital"), false),
            (None, true),
            (Some("Page five digital"), false),
        ],
        Some("0 << /S /r /St 1 >> 4 << /S /D /St 1 >>"),
    );
    let mixed_full_v3 = extract_bytes(&mixed_pdf, "mixed.pdf", &ByteExtractOptions::default())
        .report
        .to_v3(false);
    let mixed_json = serde_json::to_value(&mixed_full_v3).unwrap();
    assert_eq!(mixed_json["status"], "partial");
    assert_eq!(mixed_json["completeness"], "partial");
    assert_eq!(mixed_json["page_count"], 5);
    assert_eq!(mixed_json["pages_needing_ocr"], serde_json::json!([4]));
    assert_eq!(
        mixed_json["selection"]["returned_indices"],
        serde_json::json!([1, 2, 3, 4, 5])
    );
    let u4 = &mixed_json["content"]["units"][3];
    assert_eq!(u4["unit"], "physical_page");
    assert_eq!(u4["unit_index"], 4);
    assert_eq!(u4["source_part"], "page 4");
    assert_eq!(u4["label"], "iv");
    assert_eq!(u4["status"], "ocr_needed");
    assert!(u4["text"].is_null());
    assert_eq!(u4["rows"], serde_json::json!([]));
    assert_eq!(u4["provenance"], serde_json::json!([]));
    assert_eq!(u4["completeness"], "partial");
    assert!(
        mixed_full_v3.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Ocr
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "needs_ocr"
                && d.unit_index == Some(4)
        }),
        "missing needs_ocr warning for page 4: {:?}",
        mixed_full_v3.diagnostics
    );

    // 3. Clean subset excluding page 4 (`1-3,5`): Complete, pages_needing_ocr == [], source completeness partial.
    let subset_v3 = extract_bytes(
        &mixed_pdf,
        "mixed.pdf",
        &ByteExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![
                    NativeRange { start: 1, end: 3 },
                    NativeRange { start: 5, end: 5 },
                ],
            },
            ..ByteExtractOptions::default()
        },
    )
    .report
    .to_v3(false);
    let subset_json = serde_json::to_value(&subset_v3).unwrap();
    assert_eq!(subset_json["status"], "complete");
    assert_eq!(subset_json["completeness"], "partial");
    assert_eq!(subset_json["page_count"], 5);
    assert_eq!(subset_json["pages_needing_ocr"], serde_json::json!([]));

    // 4. All-scanned 2-page PDF: Partial, pages_needing_ocr == [1, 2].
    let all_scanned_pdf = build_v3_test_pdf(&[(None, true), (None, true)], None);
    let scanned_v3 = extract_bytes(&all_scanned_pdf, "scan.pdf", &ByteExtractOptions::default())
        .report
        .to_v3(false);
    let scanned_json = serde_json::to_value(&scanned_v3).unwrap();
    assert_eq!(scanned_json["status"], "partial");
    assert_eq!(scanned_json["completeness"], "partial");
    assert_eq!(scanned_json["page_count"], 2);
    assert_eq!(scanned_json["pages_needing_ocr"], serde_json::json!([1, 2]));

    // 5. Fatal PDF failures (corrupt PDF and out-of-range selection) MUST omit page_count & pages_needing_ocr.
    let broken_v3 =
        extract(&fixtures().join("broken.pdf"), &ExtractOptions::default()).to_v3(false);
    let broken_json = serde_json::to_value(&broken_v3).unwrap();
    assert_eq!(broken_json["status"], "failed");
    assert!(broken_json.get("page_count").is_none());
    assert!(broken_json.get("pages_needing_ocr").is_none());

    let oor_v3 = extract_bytes(
        &mixed_pdf,
        "mixed.pdf",
        &ByteExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 9, end: 10 }],
            },
            ..ByteExtractOptions::default()
        },
    )
    .report
    .to_v3(false);
    let oor_json = serde_json::to_value(&oor_v3).unwrap();
    assert_eq!(oor_json["status"], "failed");
    assert!(oor_json.get("page_count").is_none());
    assert!(oor_json.get("pages_needing_ocr").is_none());

    // 6. Non-PDF reports (including outer iWork packages with Preview.pdf) MUST omit page_count & pages_needing_ocr.
    for fixture_name in ["notes.docx", "hello.txt", "grid.xlsx", "image.png"] {
        let non_pdf_v3 =
            extract(&fixtures().join(fixture_name), &ExtractOptions::default()).to_v3(false);
        let non_pdf_json = serde_json::to_value(&non_pdf_v3).unwrap();
        assert!(
            non_pdf_json.get("page_count").is_none(),
            "{fixture_name} must omit page_count"
        );
        assert!(
            non_pdf_json.get("pages_needing_ocr").is_none(),
            "{fixture_name} must omit pages_needing_ocr"
        );
    }

    // Standalone raster extraction: unsupported + unavailable + needs_ocr.
    let raster_v3 = extract(&fixtures().join("image.png"), &ExtractOptions::default()).to_v3(false);
    let raster_json = serde_json::to_value(&raster_v3).unwrap();
    assert_eq!(raster_json["status"], "unsupported");
    assert_eq!(raster_json["completeness"], "unavailable");
    assert!(raster_v3.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
            && d.message.contains("glassbox parse")
    }));

    // Outer iWork package with Preview.pdf: omits page_count & pages_needing_ocr.
    let iwork_pdf_path = write_zip_fixture(
        &dir,
        "memo.pages",
        &[
            ("Index/Document.iwa", b"iwa"),
            ("QuickLook/Preview.pdf", &digital_blank_pdf),
        ],
    );
    let iwork_pdf_v3 = extract(&iwork_pdf_path, &ExtractOptions::default()).to_v3(false);
    let iwork_pdf_json = serde_json::to_value(&iwork_pdf_v3).unwrap();
    assert!(iwork_pdf_json.get("page_count").is_none());
    assert!(iwork_pdf_json.get("pages_needing_ocr").is_none());
    assert_eq!(iwork_pdf_json["status"], "partial");

    // Image-only iWork extraction: unsupported + unavailable + needs_ocr + omits PDF fields.
    let png_bytes = std::fs::read(fixtures().join("image.png")).unwrap();
    let iwork_img_path = write_zip_fixture(
        &dir,
        "scan.pages",
        &[
            ("Index/Document.iwa", b"iwa"),
            ("QuickLook/Thumbnail.jpg", &png_bytes),
        ],
    );
    let iwork_img_v3 = extract(&iwork_img_path, &ExtractOptions::default()).to_v3(false);
    let iwork_img_json = serde_json::to_value(&iwork_img_v3).unwrap();
    assert_eq!(iwork_img_json["status"], "unsupported");
    assert_eq!(iwork_img_json["completeness"], "unavailable");
    assert!(iwork_img_json.get("page_count").is_none());
    assert!(iwork_img_json.get("pages_needing_ocr").is_none());
    assert!(iwork_img_v3.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
    }));

    // 7. Valid PDF inspect --thumbnail: partial, pdf_thumbnail_unsupported, destination untouched.
    let absent_thumb = dir.join("never-created.png");
    let pdf_thumb_v3 = inspect(
        &fixtures().join("native.pdf"),
        &InspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: absent_thumb.clone(),
                max_edge: 320,
            }),
            ..InspectOptions::default()
        },
    )
    .to_v3(false);
    assert_eq!(pdf_thumb_v3.status, OperationStatus::Partial);
    assert!(pdf_thumb_v3.artifacts.is_empty());
    assert!(!absent_thumb.exists());
    assert!(pdf_thumb_v3.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Thumbnail
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "pdf_thumbnail_unsupported"
            && d.message.contains("glassbox screenshot")
    }));

    std::fs::remove_dir_all(&dir).ok();
}
