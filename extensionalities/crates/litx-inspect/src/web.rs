//! Module: glassbox-inspect pure-Rust HTML5, XHTML, and MHTML inspection and GFM extraction.
//! File: web.rs.
//! Responsibility: Inspect HTML/XHTML/MHTML `<head>` metadata and structural counts via
//! `html-to-markdown-rs` (`html5ever`) without leaking body prose, and convert HTML/XHTML/MHTML
//! into bounded GFM Markdown `DocumentBlock` units with safe link filtering and comment stripping.
//! Pure Rust and `wasm32`-safe.

use crate::markup::split_markdown_blocks;
use crate::metadata::{add_count, add_diagnostic, add_property, add_provenance, mark_partial};
use crate::opml::{emit_document_blocks, truncate_chars};
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EmbeddedMetadataField,
    FactSource, NativeUnit, SupportStatus,
};
use crate::{InspectOptions, InspectReport};
use html_to_markdown_rs::options::{ConversionOptions, HeadingStyle};
use pulldown_cmark::{Event, LinkType, Options as MdOptions, Parser as MdParser, Tag, TagEnd};
use std::io::{Read, Seek, SeekFrom};

/// Maximum HTML/MHTML byte window admitted for bounded inspection and extraction (16 MiB).
const MAX_WEB_BYTES: usize = 16 << 20;
/// Maximum Unicode scalar values retained per HTML/MHTML metadata property.
const MAX_WEB_METADATA_CHARS: usize = 4_096;

/// Builds consistent `html-to-markdown-rs` options with the explicit 16 MiB input cap on all
/// targets (including `wasm32`, overriding the crate's 2 MiB `wasm32` default).
fn web_conversion_options(extract_metadata: bool) -> ConversionOptions {
    ConversionOptions {
        heading_style: HeadingStyle::Atx,
        extract_metadata,
        max_input_size: Some(MAX_WEB_BYTES as u64),
        ..ConversionOptions::default()
    }
}

/// Inspects an HTML or XHTML file boundedly via `html-to-markdown-rs` (`html5ever`) without
/// leaking body prose.
pub(crate) fn inspect_html_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_WEB_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_WEB_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_WEB_BYTES;
    if capped {
        buf.truncate(MAX_WEB_BYTES);
    }

    let decoded = decode_html_bytes_bounded(&buf, capped);
    let ext = metadata.format.extension.as_str();
    let (canonical_ext, mime, name) = if matches!(ext, "xhtml" | "xht") {
        ("xhtml", "application/xhtml+xml", "XHTML document")
    } else {
        ("html", "text/html", "HTML document")
    };
    let (_, disagreement) =
        crate::detect::format_type(None, Some(canonical_ext), &metadata.format.extension);
    metadata.format.detected_mime = Some(mime.to_owned());
    metadata.format.detected_name = Some(name.to_owned());
    metadata.format.bucket = "Web".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "html5ever-metadata".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    let options = web_conversion_options(true);
    match html_to_markdown_rs::convert(&decoded, Some(options)) {
        Ok(res) => {
            populate_html_metadata(&res.metadata.document, metadata);
            let tables = res.tables.len() as u64;
            let (blocks_vec, blocks_capped) = res
                .content
                .as_deref()
                .map(split_markdown_blocks)
                .unwrap_or_default();
            let blocks = blocks_vec.len() as u64;
            let completeness = if capped || blocks_capped {
                Completeness::Partial
            } else {
                Completeness::Exact
            };
            add_count(
                metadata,
                NativeUnit::DocumentBlock,
                Some(blocks.max(1)),
                FactSource::NativeStructure,
                completeness,
            );
            if tables > 0 {
                add_count(
                    metadata,
                    NativeUnit::Table,
                    Some(tables),
                    FactSource::NativeStructure,
                    completeness,
                );
            }
        }
        Err(err) => {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                "html_conversion_failed",
                format!("HTML metadata conversion failed: {err}"),
                None,
            );
            mark_partial(metadata);
        }
    }

    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "HTML metadata scan capped at 16 MiB window",
            None,
        );
        mark_partial(metadata);
    }
    add_provenance(
        metadata,
        "html5ever-metadata",
        "head-and-dom-counts",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

fn populate_html_metadata(
    doc: &html_to_markdown_rs::metadata::DocumentMetadata,
    metadata: &mut DocumentMetadata,
) {
    if let Some(title) = doc
        .title
        .as_deref()
        .or_else(|| doc.open_graph.get("title").map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        add_property(
            metadata,
            EmbeddedMetadataField::Title,
            truncate_chars(title, MAX_WEB_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(author) = doc
        .author
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        add_property(
            metadata,
            EmbeddedMetadataField::Author,
            truncate_chars(author, MAX_WEB_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(desc) = doc
        .description
        .as_deref()
        .or_else(|| doc.open_graph.get("description").map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        add_property(
            metadata,
            EmbeddedMetadataField::Subject,
            truncate_chars(desc, MAX_WEB_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(canonical) = doc
        .canonical_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        crate::metadata::add_schema(
            metadata,
            crate::reports::SchemaKind::Document,
            format!("canonical_url:{}", truncate_chars(canonical, 512)),
            FactSource::EmbeddedProperty,
        );
    }
    if let Some(lang) = doc
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        add_property(
            metadata,
            EmbeddedMetadataField::Language,
            truncate_chars(lang, MAX_WEB_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if !doc.keywords.is_empty() {
        let kw = doc.keywords.join(", ");
        if !kw.trim().is_empty() {
            add_property(
                metadata,
                EmbeddedMetadataField::Keywords,
                truncate_chars(kw.trim(), MAX_WEB_METADATA_CHARS),
                Completeness::Exact,
            );
        }
    }
}

/// Inspects an MHTML (`.mhtml`) web archive boundedly via `mail-parser` + `html5ever` without
/// leaking body prose.
pub(crate) fn inspect_mhtml_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_WEB_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_WEB_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_WEB_BYTES;
    if capped {
        buf.truncate(MAX_WEB_BYTES);
    }

    let (_, disagreement) =
        crate::detect::format_type(None, Some("mhtml"), &metadata.format.extension);
    metadata.format.detected_mime = Some("multipart/related".to_owned());
    metadata.format.detected_name = Some("MHTML Web Archive".to_owned());
    metadata.format.bucket = "Web".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "mhtml-mime".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    if let Some(parsed) = crate::email::parse_mime_message(&buf) {
        if let Some(subject) = &parsed.subject {
            add_property(
                metadata,
                EmbeddedMetadataField::Title,
                truncate_chars(subject, MAX_WEB_METADATA_CHARS),
                Completeness::Exact,
            );
        }
        if let Some(date) = &parsed.date {
            add_property(
                metadata,
                EmbeddedMetadataField::CreatedAt,
                truncate_chars(date, MAX_WEB_METADATA_CHARS),
                Completeness::Exact,
            );
        }
        if let Some(html) = parsed.first_html_body() {
            let options = web_conversion_options(true);
            match html_to_markdown_rs::convert(html, Some(options)) {
                Ok(res) => {
                    if parsed.subject.is_none() {
                        populate_html_metadata(&res.metadata.document, metadata);
                    }
                    let (blocks_vec, blocks_capped) = res
                        .content
                        .as_deref()
                        .map(split_markdown_blocks)
                        .unwrap_or_default();
                    let blocks = blocks_vec.len() as u64;
                    add_count(
                        metadata,
                        NativeUnit::DocumentBlock,
                        Some(blocks.max(1)),
                        FactSource::NativeStructure,
                        if capped || blocks_capped {
                            Completeness::Partial
                        } else {
                            Completeness::Exact
                        },
                    );
                }
                Err(err) => {
                    add_diagnostic(
                        metadata,
                        DiagnosticStage::Metadata,
                        DiagnosticSeverity::Warning,
                        "html_conversion_failed",
                        format!("MHTML HTML part conversion failed: {err}"),
                        None,
                    );
                    mark_partial(metadata);
                }
            }
        }
        add_count(
            metadata,
            NativeUnit::ArchiveEntry,
            Some(parsed.part_count as u64),
            FactSource::ContainerIndex,
            if capped {
                Completeness::Partial
            } else {
                Completeness::Exact
            },
        );
    } else {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "mhtml_parse_failed",
            "MHTML MIME archive could not be parsed",
            None,
        );
        mark_partial(metadata);
    }
    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "MHTML inspection capped at 16 MiB window",
            None,
        );
        mark_partial(metadata);
    }
    add_provenance(
        metadata,
        "mhtml-mime",
        "mail-parser-and-html5ever",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Extracts HTML or XHTML into bounded GFM Markdown `DocumentBlock` units via `html-to-markdown-rs`.
pub(crate) fn extract_html_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("web", "container physical byte cap exceeded");
        return;
    }
    let capped = bytes.len() > MAX_WEB_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_WEB_BYTES)];
    let html = decode_html_bytes_bounded(slice, capped);
    let markdown = match try_html_to_markdown(&html) {
        Ok(md) => md,
        Err(err) => {
            report.error("web", err);
            return;
        }
    };
    let (blocks, unit_capped) = split_markdown_blocks(&markdown);
    emit_document_blocks(report, options, blocks, capped || unit_capped);
}

/// Extracts an MHTML web archive's primary HTML part into bounded GFM Markdown units.
pub(crate) fn extract_mhtml_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("web", "container physical byte cap exceeded");
        return;
    }
    let capped = bytes.len() > MAX_WEB_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_WEB_BYTES)];
    let Some(parsed) = crate::email::parse_mime_message(slice) else {
        report.error("web", "invalid MHTML MIME archive");
        return;
    };
    let markdown = if let Some(html) = parsed.first_html_body() {
        match try_html_to_markdown(html) {
            Ok(md) => md,
            Err(err) => {
                report.error("web", err);
                return;
            }
        }
    } else if let Some(text) = parsed.first_plain_body() {
        sanitize_markdown_links(text)
    } else {
        report.error("web", "MHTML archive contains no HTML or text part");
        return;
    };
    let (blocks, unit_capped) = split_markdown_blocks(&markdown);
    emit_document_blocks(report, options, blocks, capped || unit_capped);
}

/// Converts HTML/XHTML to bounded GFM Markdown via `html-to-markdown-rs` (`html5ever`),
/// propagating conversion errors and enforcing Glassbox's safe link allowlist.
pub(crate) fn try_html_to_markdown(html: &str) -> Result<String, String> {
    let options = web_conversion_options(false);
    let res = html_to_markdown_rs::convert(html, Some(options))
        .map_err(|err| format!("HTML to Markdown conversion failed: {err}"))?;
    let raw = res.content.unwrap_or_default();
    Ok(sanitize_markdown_links(&raw))
}

/// Converts HTML/XHTML to bounded GFM Markdown via `html-to-markdown-rs` (`html5ever`),
/// enforcing Glassbox's safe link allowlist (`http://`, `https://`, `mailto:`, `#fragment`).
///
/// Returns `(markdown, had_error)` for callers that treat conversion failure as a partial-cap signal.
pub(crate) fn html_to_markdown(html: &str) -> (String, bool) {
    match try_html_to_markdown(html) {
        Ok(md) => (md, false),
        Err(_) => (String::new(), true),
    }
}

/// Strips unsafe link and image targets (`javascript:`, `vbscript:`, `data:`, and any
/// non-allowlisted URI) from Markdown using `pulldown-cmark` AST byte offsets while preserving
/// visible labels, alt text, code spans, and legitimate parenthesized URLs.
///
/// Accepts a Markdown slice. Returns a sanitized Markdown string with unsafe links/images
/// replaced by their visible text (and unsafe autolinks dropped). Performs no I/O and cannot fail.
pub(crate) fn sanitize_markdown_links(md: &str) -> String {
    if !md.contains('[') && !md.contains('<') {
        return md.to_owned();
    }
    let mut opts = MdOptions::empty();
    opts.insert(MdOptions::ENABLE_TABLES);
    opts.insert(MdOptions::ENABLE_STRIKETHROUGH);
    opts.insert(MdOptions::ENABLE_TASKLISTS);

    let mut replacements: Vec<(std::ops::Range<usize>, String)> = Vec::new();
    let mut active_range: Option<std::ops::Range<usize>> = None;
    let mut active_label = String::new();
    let mut active_is_autolink = false;
    let mut nested_depth = 0usize;

    for (event, range) in MdParser::new_ext(md, opts).into_offset_iter() {
        if active_range.is_some() {
            match event {
                Event::Start(Tag::Link { .. } | Tag::Image { .. }) => {
                    nested_depth += 1;
                }
                Event::End(TagEnd::Link | TagEnd::Image) => {
                    if nested_depth > 0 {
                        nested_depth -= 1;
                    } else if let Some(span) = active_range.take() {
                        let replacement = if active_is_autolink {
                            String::new()
                        } else {
                            std::mem::take(&mut active_label)
                        };
                        active_label.clear();
                        active_is_autolink = false;
                        replacements.push((span, replacement));
                    }
                }
                Event::Text(t) | Event::Code(t) => active_label.push_str(&t),
                Event::SoftBreak | Event::HardBreak => active_label.push(' '),
                _ => {}
            }
            continue;
        }

        match event {
            Event::Start(Tag::Link {
                link_type,
                dest_url,
                ..
            }) if crate::pdf_gfm::admit_pdf_link_destination(&dest_url).is_none() => {
                active_range = Some(range);
                active_label.clear();
                active_is_autolink = matches!(link_type, LinkType::Autolink);
                nested_depth = 0;
            }
            Event::Start(Tag::Image { dest_url, .. })
                if crate::pdf_gfm::admit_pdf_link_destination(&dest_url).is_none() =>
            {
                active_range = Some(range);
                active_label.clear();
                active_is_autolink = false;
                nested_depth = 0;
            }
            _ => {}
        }
    }

    if replacements.is_empty() {
        return md.to_owned();
    }
    let mut out = String::with_capacity(md.len());
    let mut last_end = 0usize;
    for (range, replacement) in replacements {
        if range.start >= last_end && range.end <= md.len() {
            out.push_str(&md[last_end..range.start]);
            out.push_str(&replacement);
            last_end = range.end;
        }
    }
    out.push_str(&md[last_end..]);
    out
}

/// Trims an incomplete trailing UTF-8 scalar sequence (up to 3 bytes) caused by a hard byte cap.
fn trim_incomplete_utf8_tail(bytes: &[u8]) -> &[u8] {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes,
        Err(err) if err.error_len().is_none() => &bytes[..err.valid_up_to()],
        Err(_) => bytes,
    }
}

/// Decodes raw HTML bytes with optional UTF-8 tail trimming when truncated at `MAX_WEB_BYTES`.
fn decode_html_bytes_bounded(bytes: &[u8], capped: bool) -> String {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        let body = if capped {
            trim_incomplete_utf8_tail(&bytes[3..])
        } else {
            &bytes[3..]
        };
        return String::from_utf8_lossy(body).into_owned();
    }
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let (cow, _, _) = encoding_rs::UTF_16LE.decode(&bytes[2..]);
        return cow.into_owned();
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let (cow, _, _) = encoding_rs::UTF_16BE.decode(&bytes[2..]);
        return cow.into_owned();
    }
    let utf8_candidate = if capped {
        trim_incomplete_utf8_tail(bytes)
    } else {
        bytes
    };
    if let Ok(utf8) = std::str::from_utf8(utf8_candidate) {
        return utf8.to_owned();
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
    if let Some(charset) = find_meta_charset(&head)
        && let Some(enc) = encoding_rs::Encoding::for_label(charset.as_bytes())
    {
        let (cow, _, _) = enc.decode(bytes);
        return cow.into_owned();
    }
    let (cow, _, _) = encoding_rs::WINDOWS_1252.decode(bytes);
    cow.into_owned()
}

fn find_meta_charset(head: &str) -> Option<String> {
    let lower = head.to_ascii_lowercase();
    let idx = lower.find("charset=")?;
    let rest = &head[idx + 8..];
    let trimmed = rest.trim_start_matches(['"', '\'', ' ']);
    let end = trimmed
        .find(['"', '\'', ';', '>', ' ', '\r', '\n'])
        .unwrap_or(trimmed.len());
    let label = trimmed[..end].trim();
    (!label.is_empty()).then(|| label.to_owned())
}
