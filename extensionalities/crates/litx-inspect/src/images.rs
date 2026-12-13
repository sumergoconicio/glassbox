//! Module: glassbox-inspect raster header analysis and file-lease session state.
//! File: images.rs.
//! Responsibility: Decode bounded raster inputs for metadata/classification and
//! classify standalone raster extraction as OCR-needed (`unsupported` + `needs_ocr`)
//! without loading Tesseract or any OCR model.
#[cfg(not(target_arch = "wasm32"))]
use crate::binary::Source;
use crate::reports::{Diagnostic, DiagnosticSeverity, DiagnosticStage};
use crate::{InspectOptions, InspectReport, Preflight, xml};
use image::{ImageReader, Limits};
use serde::Serialize;
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

#[derive(Debug, Serialize)]
pub struct ImageAnalysis {
    pub width: u32,
    pub height: u32,
    pub aspect_ratio: f64,
    pub dpi: Option<[f64; 2]>,
    pub basis: &'static str,
    pub sampled_pixels: usize,
    pub white_fraction: f64,
    pub histogram: [usize; 16],
    pub classification: &'static str,
    pub probe: Option<OcrProbe>,
    pub ocr_status: &'static str,
}

#[derive(Debug, Serialize)]
pub struct OcrProbe {
    pub basis: &'static str,
    pub engine: &'static str,
    pub language: String,
    pub word_count: usize,
    pub mean_confidence: f64,
}

/// Worker-owned file lease handle attached to a [`crate::SharedWorkBudget`].
///
/// Pure-Rust `glassbox-inspect` performs zero local OCR; this session tracks
/// file-slot admission and cancellation cleanly across batch workers.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct OcrSession {
    budget: crate::SharedWorkBudget,
    active: Option<crate::WorkPermit>,
}

#[cfg(not(target_arch = "wasm32"))]
impl Default for OcrSession {
    /// Creates a sequential worker session with one shared file slot.
    fn default() -> Self {
        Self::with_budget(
            crate::SharedWorkBudget::new(1).expect("one is a valid shared work budget"),
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl OcrSession {
    /// Attaches worker lease management to the batch's shared work budget.
    pub(crate) fn with_budget(budget: crate::SharedWorkBudget) -> Self {
        Self {
            budget,
            active: None,
        }
    }

    /// Acquires one file lease from the shared budget; returns `false` if cancelled.
    pub(crate) fn begin_file(&mut self) -> bool {
        debug_assert!(self.active.is_none());
        self.active = self.budget.acquire();
        self.active.is_some()
    }

    /// Releases the active file lease after completion.
    pub(crate) fn end_file(&mut self) {
        self.active.take();
    }
}

/// Inspects/extracts a raster image from an already-opened pinned native file handle.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect_from_file(
    file: std::fs::File,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    let result = (|| -> xml::Result<()> {
        let mut source = Source::from_file(file, file_len)?;
        let bytes = source.range(0, source.len as usize)?;
        inner(&bytes, report, options)
    })();
    if let Err(error) = result {
        report.error("image", error);
    }
}

/// Inspects/extracts a raster image from a filesystem path (native fallback).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn inspect(path: &Path, report: &mut InspectReport, options: &InspectOptions) {
    let result = (|| -> xml::Result<()> {
        let mut source = Source::open(path)?;
        let bytes = source.range(0, source.len as usize)?;
        inner(&bytes, report, options)
    })();
    if let Err(error) = result {
        report.error("image", error);
    }
}

/// Inspects/extracts a raster image from borrowed bytes (native and WASM).
///
/// Enforces the exact same physical (256 MiB) and single-range (16 MiB) encoded byte caps as
/// [`inspect_from_file`] and [`inspect`] before decoding headers or pixels.
pub(crate) fn inspect_bytes(bytes: &[u8], report: &mut InspectReport, options: &InspectOptions) {
    let result = (|| -> xml::Result<()> {
        crate::binary::check_admitted_range_len(bytes.len())?;
        inner(bytes, report, options)
    })();
    if let Err(error) = result {
        report.error("image", error);
    }
}

/// Decodes one bounded raster image and classifies canonical extraction as OCR-needed.
///
/// Accepts encoded raster bytes, destination report, and options. Never runs OCR.
/// On canonical extraction (`options.native_selection.is_some()`), marks the report
/// unsupported with a `needs_ocr` warning diagnostic directing callers to native
/// `glassbox parse` (or external OCR).
fn inner(bytes: &[u8], report: &mut InspectReport, options: &InspectOptions) -> xml::Result<()> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(128 << 20);
    reader.limits(limits);
    let decoded = reader.decode()?;
    let (width, height) = (decoded.width(), decoded.height());
    let sample = if width.max(height) > 1024 {
        decoded.thumbnail(1024, 1024).to_rgba8()
    } else {
        decoded.to_rgba8()
    };
    let sampled_pixels = sample.width() as usize * sample.height() as usize;
    let mut histogram = [0; 16];
    let mut white = 0;
    for pixel in sample.pixels() {
        let alpha = pixel[3] as usize;
        let rgb = [pixel[0], pixel[1], pixel[2]]
            .map(|v| (v as usize * alpha + 255 * (255 - alpha)) / 255);
        let luma = (299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2]) / 1000;
        histogram[luma / 16] += 1;
        white += usize::from(rgb.iter().all(|&v| v >= 245));
    }
    let white_fraction = white as f64 / sampled_pixels.max(1) as f64;
    let aspect_ratio = width as f64 / height.max(1) as f64;
    let dark_fraction = histogram[0] as f64 / sampled_pixels.max(1) as f64;
    let classification = if white_fraction > 0.995 {
        "blank_or_near_blank"
    } else if white_fraction > 0.55 && dark_fraction > 0.005 && (0.45..=0.9).contains(&aspect_ratio)
    {
        "document_scan_like"
    } else {
        "photo_or_graphic"
    };
    report.counts.pages = Some(1);
    if options.max_units > 0 {
        report.preflight.push(Preflight {
            page_number: 1,
            unit_kind: "image",
            needs_ocr: true,
            reasons: vec![classification.into()],
            confidence: "heuristic",
            coverage_available: false,
        });
    }
    report.image = Some(ImageAnalysis {
        width,
        height,
        aspect_ratio,
        dpi: png_dpi(bytes).or_else(|| jpeg_dpi(bytes)),
        basis: "heuristic",
        sampled_pixels,
        white_fraction,
        histogram,
        classification,
        probe: None,
        ocr_status: "ocr_needed",
    });

    if options.thumbnail.is_some() {
        crate::thumbnail::write(Cursor::new(bytes), "downscaled", options, report);
    }

    if options.native_selection.is_some() {
        crate::selection::unsupported(report);
        report.extraction_unsupported = true;
        report.structured_diagnostics.push(Diagnostic {
            stage: DiagnosticStage::Ocr,
            severity: DiagnosticSeverity::Warning,
            code: "needs_ocr".into(),
            message: "standalone raster image extraction requires OCR; use `glassbox parse` or external OCR".into(),
            unit_index: None,
        });
    }
    Ok(())
}

/// Maps one OCR language code to its canonical Tesseract model name (retained for CLI validation).
#[allow(dead_code)]
fn canonical_model(code: &str) -> xml::Result<String> {
    let code = match code.to_ascii_lowercase().as_str() {
        "en" => "eng".to_string(),
        "fr" => "fra".to_string(),
        "de" => "deu".to_string(),
        "es" => "spa".to_string(),
        "it" => "ita".to_string(),
        "pt" => "por".to_string(),
        "ru" => "rus".to_string(),
        "zh" | "zh-cn" => "chi_sim".to_string(),
        "zh-tw" => "chi_tra".to_string(),
        "ja" => "jpn".to_string(),
        "ko" => "kor".to_string(),
        "ar" => "ara".to_string(),
        "hi" => "hin".to_string(),
        "th" => "tha".to_string(),
        "vi" => "vie".to_string(),
        other => other.to_string(),
    };
    if code.is_empty()
        || !code
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err("invalid local OCR language model name".into());
    }
    Ok(code)
}

/// Normalizes a '+'-joined OCR language expression to canonical model names.
#[allow(dead_code)]
pub(crate) fn canonical_language(language: &str) -> xml::Result<String> {
    language
        .split('+')
        .map(canonical_model)
        .collect::<xml::Result<Vec<_>>>()
        .map(|codes| codes.join("+"))
}

fn png_dpi(bytes: &[u8]) -> Option<[f64; 2]> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut offset: usize = 8;
    while offset.checked_add(12)? <= bytes.len() {
        let size = crate::binary::be32(bytes, offset).ok()? as usize;
        let end = offset.checked_add(12)?.checked_add(size)?;
        let chunk = bytes.get(offset..end)?;
        if &chunk[4..8] == b"pHYs" && size == 9 && chunk[16] == 1 {
            let x = crate::binary::be32(chunk, 8).ok()?;
            let y = crate::binary::be32(chunk, 12).ok()?;
            if x > 0 && y > 0 {
                return Some([x as f64 * 0.0254, y as f64 * 0.0254]);
            }
        }
        if &chunk[4..8] == b"IDAT" {
            break;
        }
        offset = end;
    }
    None
}

fn jpeg_dpi(bytes: &[u8]) -> Option<[f64; 2]> {
    if !bytes.starts_with(b"\xff\xd8") {
        return None;
    }
    let mut offset = 2;
    while bytes.get(offset) == Some(&0xff) {
        while bytes.get(offset) == Some(&0xff) {
            offset += 1;
        }
        let marker = *bytes.get(offset)?;
        offset += 1;
        if matches!(marker, 0xda | 0xd9) {
            break;
        }
        if marker == 0x01 || (0xd0..=0xd8).contains(&marker) {
            continue;
        }
        let size = crate::binary::be16(bytes, offset).ok()? as usize;
        if size < 2 {
            return None;
        }
        let body = bytes.get(offset + 2..offset + size)?;
        if marker == 0xe0 && body.len() >= 14 && body.starts_with(b"JFIF\0") {
            let scale = match body[7] {
                1 => 1.0,
                2 => 2.54,
                _ => return None,
            };
            let x = crate::binary::be16(body, 8).ok()?;
            let y = crate::binary::be16(body, 10).ok()?;
            return (x > 0 && y > 0).then_some([x as f64 * scale, y as f64 * scale]);
        }
        offset += size;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::canonical_language;

    #[test]
    fn language_aliases_normalize_to_canonical_model_names() {
        assert_eq!(canonical_language("en").unwrap(), "eng");
        assert_eq!(canonical_language("EN").unwrap(), "eng");
        assert_eq!(
            canonical_language("zh-CN+zh-TW").unwrap(),
            "chi_sim+chi_tra"
        );
        assert_eq!(canonical_language("deu+fra+spa").unwrap(), "deu+fra+spa");
    }

    #[test]
    fn invalid_language_expressions_are_rejected() {
        assert!(canonical_language("").is_err());
        assert!(canonical_language("eng+").is_err());
        assert!(canonical_language("eñ").is_err());
        assert!(canonical_language("../etc/passwd").is_err());
    }
}
