//! Module: `pdf-inspector` local workspace patch stub (`crates/pdf-inspector-stub`).
//! File: `src/lib.rs`.
//! Responsibility: Provide the compile-time API surface expected by vendored `anydoc/src/formats/pdf.rs`
//! with zero dependencies, returning an explicit error on every call so PDFs route exclusively
//! through Glassbox's native LiteParse pipeline.

use std::error::Error;
use std::fmt;

const DISABLED_MESSAGE: &str =
    "pdf-inspector is disabled in Glassbox; route PDFs through native LiteParse";

/// Coarse classification returned by upstream `pdf-inspector` results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfType {
    /// Document contains extractable native text streams.
    TextBased,
    /// Document consists of scanned raster pages requiring OCR.
    Scanned,
    /// Document contains image-only pages without text streams.
    ImageBased,
    /// Document mixes native text pages and image-only pages.
    Mixed,
}

/// Result structure matching all fields read by `anydoc/src/formats/pdf.rs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfProcessResult {
    /// Extracted Markdown output when text extraction succeeds.
    pub markdown: Option<String>,
    /// Document classification reported by the PDF inspector.
    pub pdf_type: PdfType,
    /// Total number of pages in the PDF document.
    pub page_count: u32,
    /// One-based page numbers flagged as requiring OCR.
    pub pages_needing_ocr: Vec<u32>,
    /// Indicates whether broken font encodings were observed.
    pub has_encoding_issues: bool,
}

/// Error variants mapped exhaustively by `anydoc/src/formats/pdf.rs`.
#[derive(Debug)]
pub enum PdfError {
    /// The PDF document is encrypted or password-protected.
    Encrypted,
    /// An underlying I/O error occurred while reading the PDF bytes.
    Io(std::io::Error),
    /// The input bytes do not represent a valid PDF header or container.
    NotAPdf(String),
    /// The PDF internal cross-reference or object structure is invalid.
    InvalidStructure,
    /// General PDF parsing or stub-disabled failure with diagnostic text.
    Parse(String),
}

impl fmt::Display for PdfError {
    /// Format a human-readable diagnostic description for each `PdfError` variant.
    ///
    /// Parameters:
    /// - `f`: Output formatter receiving the diagnostic text.
    ///
    /// Returns `fmt::Result` indicating whether writing to `f` succeeded.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encrypted => write!(f, "PDF document is encrypted"),
            Self::Io(err) => write!(f, "PDF I/O error: {err}"),
            Self::NotAPdf(detail) => write!(f, "not a PDF: {detail}"),
            Self::InvalidStructure => write!(f, "invalid PDF structure"),
            Self::Parse(detail) => write!(f, "PDF parse error: {detail}"),
        }
    }
}

impl Error for PdfError {
    /// Return the underlying `std::io::Error` source when the variant is `PdfError::Io`.
    ///
    /// Parameters: None beyond `&self`.
    ///
    /// Returns `Some(err)` for `PdfError::Io(err)` and `None` for all other variants.
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Encrypted | Self::NotAPdf(_) | Self::InvalidStructure | Self::Parse(_) => None,
        }
    }
}

/// Stub for `pdf_inspector::process_pdf_mem` that never parses PDFs and always errors.
///
/// Parameters:
/// - `_bytes`: Raw PDF byte slice supplied by a caller.
///
/// Returns `Result<PdfProcessResult, PdfError>`, always yielding `Err(PdfError::Parse(_))`.
///
/// Error / failure modes:
/// - Always returns `Err(PdfError::Parse(_))` explaining that `pdf-inspector` is disabled
///   in Glassbox; never panics and never invokes a PDF parser.
pub fn process_pdf_mem(_bytes: &[u8]) -> Result<PdfProcessResult, PdfError> {
    Err(PdfError::Parse(DISABLED_MESSAGE.to_string()))
}

/// Stub for `pdf_inspector::extract_pages_markdown_mem` that never parses PDFs and always errors.
///
/// Parameters:
/// - `_bytes`: Raw PDF byte slice supplied by a caller.
/// - `_pages`: Optional slice of zero-based page indices requested by a caller.
///
/// Returns `Result<PdfProcessResult, PdfError>`, always yielding `Err(PdfError::Parse(_))`.
///
/// Error / failure modes:
/// - Always returns `Err(PdfError::Parse(_))` explaining that `pdf-inspector` is disabled
///   in Glassbox; never panics and never invokes a PDF parser.
pub fn extract_pages_markdown_mem(
    _bytes: &[u8],
    _pages: Option<&[u32]>,
) -> Result<PdfProcessResult, PdfError> {
    Err(PdfError::Parse(DISABLED_MESSAGE.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_functions_always_return_explicit_parse_error() {
        let err = process_pdf_mem(b"%PDF-1.7").expect_err("process_pdf_mem must error");
        assert!(matches!(err, PdfError::Parse(ref msg) if msg == DISABLED_MESSAGE));

        let pages = [0_u32, 2_u32];
        let err = extract_pages_markdown_mem(b"%PDF-1.7", Some(&pages))
            .expect_err("extract_pages_markdown_mem must error");
        assert!(matches!(err, PdfError::Parse(ref msg) if msg == DISABLED_MESSAGE));
    }

    #[test]
    fn result_fields_and_error_variants_match_anydoc_contract() {
        let sample = PdfProcessResult {
            markdown: Some(String::from("# Stub\n")),
            pdf_type: PdfType::TextBased,
            page_count: 1,
            pages_needing_ocr: vec![1],
            has_encoding_issues: false,
        };
        assert_eq!(sample.page_count, 1);
        assert_eq!(sample.pages_needing_ocr, vec![1]);
        assert!(!sample.has_encoding_issues);
        assert_eq!(sample.pdf_type, PdfType::TextBased);
        assert_eq!(sample.markdown.as_deref(), Some("# Stub\n"));

        let io_err = PdfError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "broken stream",
        ));
        assert!(io_err.source().is_some());
        assert!(PdfError::Encrypted.source().is_none());
        assert!(PdfError::NotAPdf("bad magic".to_string())
            .to_string()
            .contains("bad magic"));
        assert!(PdfError::InvalidStructure
            .to_string()
            .contains("invalid PDF structure"));
    }
}
