//! Module: glassbox-inspect integration tests.
//! File: images.rs.
//! Responsibility: Verify standalone raster header/heuristic inspection, native thumbnail
//! downscaling with no-overwrite guarantees, and ADR-002 OCR-needed unsupported extraction
//! boundaries across native and byte transports (`V-PWA-04`).

use glassbox_inspect::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, ExtractOptions,
    InspectOptions as MetadataInspectOptions, OcrOptions, OperationStatus, RasterDimensions,
    ThumbnailOptions,
};
use glassbox_inspect::{
    ByteExtractOptions, InspectOptions, extract, extract_bytes,
    extract_transitional as inspect_transitional, inspect,
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// Returns a checked-in fixture path under `extensionalities/fixtures/`.
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Creates a unique test-owned directory under the ignored target tree.
fn workdir(label: &str) -> PathBuf {
    let directory = fixture("../target/tests").join(format!(
        "{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

/// Computes lowercase SHA-256 hex digest of a byte slice.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

#[test]
fn scan_like_histogram_and_dpi_are_heuristics_not_ocr_evidence() {
    let r = inspect_transitional(&fixture("document-image.png"), &Default::default());
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let v = serde_json::to_value(&r).unwrap();
    let a = &v["image"];
    assert_eq!(a["classification"], "document_scan_like");
    assert!((a["dpi"][0].as_f64().unwrap() - 300.0).abs() < 0.1);
    assert!(a["white_fraction"].as_f64().unwrap() > 0.8);
    assert_eq!(
        a["histogram"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap())
            .sum::<u64>(),
        a["sampled_pixels"].as_u64().unwrap()
    );
    assert!(r.preflight[0].needs_ocr);
    assert!(!r.preflight[0].coverage_available);
    let zero = inspect_transitional(
        &fixture("document-image.png"),
        &InspectOptions {
            max_units: 0,
            ..Default::default()
        },
    );
    assert!(zero.preflight.is_empty());
    assert!(zero.image.is_some());
}

#[test]
fn image_heuristics_run_without_thumbnail_or_ocr() {
    let r = inspect_transitional(&fixture("image.png"), &Default::default());
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["image"]["width"], 640);
    assert_eq!(v["image"]["height"], 400);
    assert_eq!(v["image"]["basis"], "heuristic");
    assert_eq!(v["image"]["white_fraction"], 1.0);
    assert_eq!(v["image"]["classification"], "blank_or_near_blank");
    assert_eq!(v["image"]["ocr_status"], "ocr_needed");
    assert!(v["image"]["probe"].is_null());
    assert_eq!(r.counts.pages, Some(1));
    assert_eq!(r.preflight[0].confidence, "heuristic");
    assert!(r.preflight[0].needs_ocr);
    assert!(r.quick_look().contains("blank_or_near_blank [heuristic]"));
}

#[test]
fn jpeg_density_units_distinguish_dpi_from_pixel_aspect_ratio() {
    use image::codecs::jpeg::{JpegEncoder, PixelDensity, PixelDensityUnit};
    let directory = workdir("jpeg-density");
    for (index, unit, expected) in [
        (0, PixelDensityUnit::Inches, Some([100.0, 100.0])),
        (1, PixelDensityUnit::Centimeters, Some([254.0, 254.0])),
        (2, PixelDensityUnit::PixelAspectRatio, None),
    ] {
        let mut bytes = Vec::new();
        let mut encoder = JpegEncoder::new(&mut bytes);
        encoder.set_pixel_density(PixelDensity {
            density: (100, 100),
            unit,
        });
        encoder
            .encode(&[255; 8 * 8 * 3], 8, 8, image::ExtendedColorType::Rgb8)
            .unwrap();
        let path = directory.join(format!("{index}.jpg"));
        std::fs::write(&path, bytes).unwrap();
        let r = inspect_transitional(&path, &Default::default());
        assert!(r.errors.is_empty(), "{:?}", r.errors);
        assert_eq!(r.image.as_ref().unwrap().sampled_pixels, 64);
        assert_eq!(r.image.unwrap().dpi, expected);
    }
    std::fs::remove_dir_all(&directory).ok();
}

#[test]
fn transparent_background_is_composited_as_white() {
    let directory = workdir("alpha-image");
    let path = directory.join("transparent.png");
    image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 0, 0]))
        .save(&path)
        .unwrap();
    let r = inspect_transitional(&path, &Default::default());
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let image = r.image.unwrap();
    assert_eq!(image.white_fraction, 1.0);
    assert_eq!(image.sampled_pixels, 64);
    std::fs::remove_dir_all(&directory).ok();
}

/// Verifies ADR-002 standalone raster extraction returns `unsupported`, `unavailable` completeness,
/// and a `needs_ocr` warning pointing to `glassbox parse` regardless of legacy `ocr.enabled` flags,
/// while omitting PDF-only top-level fields and matching byte transport parity.
#[test]
fn standalone_raster_extract_returns_unsupported_needs_ocr_without_running_local_ocr() {
    for (fixture_name, expected_dims) in [
        (
            "image.png",
            RasterDimensions {
                width_pixels: 640,
                height_pixels: 400,
            },
        ),
        (
            "document-image.png",
            RasterDimensions {
                width_pixels: 600,
                height_pixels: 800,
            },
        ),
    ] {
        let path = fixture(fixture_name);
        for (ocr_enabled, language) in [(false, "eng"), (true, "eng"), (true, "zz")] {
            let report = extract(
                &path,
                &ExtractOptions {
                    ocr: OcrOptions {
                        enabled: ocr_enabled,
                        language: language.into(),
                        ..OcrOptions::default()
                    },
                    ..ExtractOptions::default()
                },
            );
            assert_eq!(
                report.status,
                OperationStatus::Unsupported,
                "{fixture_name}"
            );
            assert_eq!(
                report.completeness,
                Completeness::Unavailable,
                "{fixture_name}"
            );
            assert_eq!(
                report.metadata.status,
                OperationStatus::Complete,
                "{fixture_name}"
            );
            assert_eq!(
                report.metadata.raster,
                Some(expected_dims),
                "{fixture_name}"
            );
            assert!(report.content.units.is_empty(), "{fixture_name}");
            assert_eq!(report.pdf_page_count(), None, "{fixture_name}");
            assert_eq!(report.pdf_pages_needing_ocr(), None, "{fixture_name}");
            assert!(
                report.diagnostics.iter().any(|d| {
                    d.stage == DiagnosticStage::Ocr
                        && d.severity == DiagnosticSeverity::Warning
                        && d.code == "needs_ocr"
                        && d.message.contains("glassbox parse")
                }),
                "{fixture_name}: expected needs_ocr warning pointing to glassbox parse, got {:?}",
                report.diagnostics
            );

            let v3 = report.to_v3(false);
            let json = serde_json::to_value(&v3).unwrap();
            assert_eq!(json["status"], "unsupported");
            assert_eq!(json["completeness"], "unavailable");
            assert!(json.get("page_count").is_none());
            assert!(json.get("pages_needing_ocr").is_none());
        }

        // Byte-backed extraction matches native ADR-002 raster boundary.
        let bytes = std::fs::read(&path).unwrap();
        let byte_out = extract_bytes(&bytes, fixture_name, &ByteExtractOptions::default());
        assert_eq!(byte_out.report.status, OperationStatus::Unsupported);
        assert_eq!(byte_out.report.completeness, Completeness::Unavailable);
        assert_eq!(byte_out.report.metadata.raster, Some(expected_dims));
        assert!(byte_out.report.content.units.is_empty());
        assert!(byte_out.report.diagnostics.iter().any(|d| {
            d.stage == DiagnosticStage::Ocr
                && d.severity == DiagnosticSeverity::Warning
                && d.code == "needs_ocr"
                && d.message.contains("glassbox parse")
        }));
    }
}

/// Verifies native raster `inspect --thumbnail` continues to write bounded thumbnails cleanly
/// while refusing to overwrite a pre-existing destination file (preserving its SHA-256).
#[test]
fn raster_inspect_thumbnail_writes_bounded_output_and_preserves_existing_destination() {
    let dir = workdir("raster-thumb");
    let dest = dir.join("thumb.png");

    let first = inspect(
        &fixture("image.png"),
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: dest.clone(),
                max_edge: 160,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(first.metadata.status, OperationStatus::Complete);
    assert_eq!(first.metadata.artifacts.len(), 1);
    assert_eq!(first.metadata.artifacts[0].width, Some(160));
    assert_eq!(first.metadata.artifacts[0].height, Some(100));
    assert!(dest.is_file());

    // Pre-existing sentinel destination must stay untouched on collision.
    let sentinel = dir.join("existing.png");
    let sentinel_bytes = b"PRE_EXISTING_THUMBNAIL_SENTINEL_BYTES";
    std::fs::write(&sentinel, sentinel_bytes).unwrap();
    let before_hash = sha256_hex(sentinel_bytes);

    let collision = inspect(
        &fixture("image.png"),
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: sentinel.clone(),
                max_edge: 160,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(collision.metadata.status, OperationStatus::Partial);
    assert!(collision.metadata.artifacts.is_empty());
    assert_eq!(sha256_hex(&std::fs::read(&sentinel).unwrap()), before_hash);

    std::fs::remove_dir_all(&dir).ok();
}
