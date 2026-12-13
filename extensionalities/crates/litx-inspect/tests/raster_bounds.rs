// Module: glassbox-inspect integration tests.
// File: raster_bounds.rs.
// Responsibility: Exercise raster input safety bounds without changing reader behavior.
use glassbox_inspect::reports::{
    ExtractOptions, OmissionStatus, OperationStatus, ThumbnailOptions,
};
use glassbox_inspect::{InspectOptions, extract, extract_transitional as inspect};
use std::{io::Write, path::PathBuf};

#[test]
fn image_and_pdf_encoded_byte_caps_fail_without_creating_outputs() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../");
    let directory = root.join("target/tests").join(format!(
        "raster-cap-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();

    // 1. Raster encoded input cap remains 16 MiB.
    let large_png = directory.join("large.png");
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&large_png)
        .unwrap();
    file.write_all(&std::fs::read(root.join("fixtures/image.png")).unwrap()[..32])
        .unwrap();
    file.set_len((16 << 20) + 1).unwrap();
    drop(file);
    let png_output = directory.join("large.png.preview.png");
    let r = inspect(
        &large_png,
        &InspectOptions {
            thumbnail: Some(png_output.clone()),
            ..Default::default()
        },
    );
    assert!(
        r.errors
            .iter()
            .any(|e| e.stage == "image" && e.message.contains("byte cap")),
        "{:?}",
        r.errors
    );
    assert!(!png_output.exists());

    // 2. Native PDF encoded input cap is the ratified 256 MiB ceiling; oversized sparse PDFs
    //    fail cleanly with `byte cap` / `pdf_safety_limit` without creating outputs.
    let large_pdf = directory.join("large.pdf");
    let mut pdf_file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&large_pdf)
        .unwrap();
    pdf_file
        .write_all(&std::fs::read(root.join("fixtures/native.pdf")).unwrap()[..32])
        .unwrap();
    pdf_file.set_len((256 << 20) + 1).unwrap();
    drop(pdf_file);
    let pdf_output = directory.join("large.pdf.preview.png");
    let pdf_report = extract(
        &large_pdf,
        &ExtractOptions {
            thumbnail: Some(ThumbnailOptions {
                path: pdf_output.clone(),
                max_edge: 320,
            }),
            ..ExtractOptions::default()
        },
    );
    assert_eq!(pdf_report.status, OperationStatus::Partial);
    assert_eq!(pdf_report.selection.omitted, OmissionStatus::SafetyLimit);
    assert!(pdf_report.content.units.is_empty());
    assert!(
        pdf_report
            .metadata
            .diagnostics
            .iter()
            .chain(pdf_report.diagnostics.iter())
            .any(|d| d.message.contains("byte cap") || d.code == "pdf_safety_limit"),
        "metadata={:?} extract={:?}",
        pdf_report.metadata.diagnostics,
        pdf_report.diagnostics
    );
    assert!(!pdf_output.exists());

    // 3. Oversized raster dimensions (16,385 px wide) still fail cleanly.
    let path = directory.join("wide.png");
    image::RgbImage::new(16_385, 1).save(&path).unwrap();
    let r = inspect(&path, &Default::default());
    assert!(r.errors.iter().any(|e| e.stage == "image"));
    assert!(r.image.is_none());

    std::fs::remove_dir_all(&directory).ok();
}
