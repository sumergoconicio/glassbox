//! Module: glassbox-inspect bounded OPML (.opml) inspection and Markdown extraction.
//! File: opml.rs.
//! Responsibility: Inspect OPML XML headers and outline counts without leaking outline prose,
//! and extract hierarchical OPML outlines into bounded GFM Markdown units with safe links.

use crate::metadata::{
    add_count, add_diagnostic, add_property, add_provenance, add_schema, mark_partial,
};
use crate::reports::{
    Completeness, ContentOrigin, Diagnostic, DiagnosticSeverity, DiagnosticStage, DocumentMetadata,
    EmbeddedMetadataField, FactSource, NativeUnit, SupportStatus,
};
use crate::rich_projection::RichCompanion;
use crate::{InspectOptions, InspectReport};
use quick_xml::Reader;
use quick_xml::events::{BytesRef, BytesStart, Event};
use std::io::{Read, Seek, SeekFrom};

/// Maximum OPML XML byte window admitted for bounded inspection and extraction (16 MiB).
const MAX_OPML_BYTES: usize = 16 << 20;
/// Maximum XML events processed per OPML document.
const MAX_OPML_EVENTS: usize = 200_000;
/// Maximum outline nesting depth preserved in Markdown bullet indentation.
const MAX_OPML_DEPTH: usize = 32;
/// Maximum top-level outline units emitted per extraction.
const MAX_OPML_UNITS: usize = 4_096;
/// Maximum Unicode scalar values retained per emitted unit.
const MAX_OPML_UNIT_CHARS: usize = 65_536;
/// Maximum Unicode scalar values retained per `<head>` metadata property.
const MAX_OPML_METADATA_CHARS: usize = 4_096;

/// Allowlisted safe URI schemes matching Glassbox's safe link policy for raw attribute URLs.
///
/// Accepts a raw URL string. Returns `true` only for non-empty `http://`, `https://`,
/// `mailto:`, or `#fragment` URIs free of control characters, ASCII/Unicode whitespace,
/// parentheses, backslashes, angle brackets, and quotes so Markdown link injection is
/// impossible. Cannot fail.
pub(crate) fn is_safe_link(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.chars().any(|c| {
        c.is_control()
            || c.is_whitespace()
            || matches!(c, '(' | ')' | '\\' | '<' | '>' | '"' | '\'')
    }) {
        return false;
    }
    if let Some(fragment) = trimmed.strip_prefix('#') {
        return !fragment.is_empty();
    }
    let lower = trimmed.to_ascii_lowercase();
    (lower.starts_with("http://") && trimmed.len() > 7)
        || (lower.starts_with("https://") && trimmed.len() > 8)
        || (lower.starts_with("mailto:") && trimmed.len() > 7)
}

/// Decodes an XML general entity or numeric character reference (`Event::GeneralRef`).
///
/// Accepts a `quick_xml` [`BytesRef`]. Returns `Some(String)` for numeric character references
/// (`&#...;`, `&#x...;`) and the five standard XML predefined entities (`amp`, `lt`, `gt`,
/// `quot`, `apos`), or `None` for unknown entity names. Cannot fail.
fn decode_xml_general_ref(e: &BytesRef<'_>) -> Option<String> {
    if let Ok(Some(ch)) = e.resolve_char_ref() {
        return Some(ch.to_string());
    }
    match e.xml_content(quick_xml::XmlVersion::default()).as_ref() {
        "amp" => Some("&".to_owned()),
        "lt" => Some("<".to_owned()),
        "gt" => Some(">".to_owned()),
        "quot" => Some("\"".to_owned()),
        "apos" => Some("'".to_owned()),
        _ => None,
    }
}

/// Appends `fragment` to `buf` up to `max_chars` total Unicode scalar values.
///
/// Accepts a mutable target string, source slice, and maximum char cap. Appends only as many
/// characters as fit within `max_chars`. Performs no I/O and cannot fail.
fn push_bounded_chars(buf: &mut String, fragment: &str, max_chars: usize) {
    let current = buf.chars().count();
    let remaining = max_chars.saturating_sub(current);
    if remaining == 0 {
        return;
    }
    for ch in fragment.chars().take(remaining) {
        buf.push(ch);
    }
}

/// Extracts an attribute value from a `quick_xml` start/empty tag (case-insensitive ASCII match).
fn attr_ci(tag: &BytesStart<'_>, target: &str) -> Option<String> {
    for attr in tag.attributes().flatten() {
        let key: &str = attr.key.as_ref();
        if key.eq_ignore_ascii_case(target)
            && let Ok(decoded) = attr.normalized_value(quick_xml::XmlVersion::default())
        {
            let val = decoded.trim().to_owned();
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

/// Inspects an OPML (`.opml`) file without leaking outline body prose.
///
/// Validates `<opml>` root, extracts allowlisted `<head>` metadata (`title`, `ownerName`,
/// `dateCreated`, `dateModified`), counts `<outline>` elements, and marks extraction supported.
pub(crate) fn inspect_opml_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_OPML_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_OPML_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_OPML_BYTES;
    if capped {
        buf.truncate(MAX_OPML_BYTES);
    }

    let mut xml = Reader::from_reader(buf.as_slice());
    // Keep trim_text(false) so whitespace adjacent to Event::GeneralRef is preserved
    // until all text/CDATA/entity chunks are coalesced and trimmed once on Event::End.
    xml.config_mut().trim_text(false);
    let mut event_buf = Vec::new();
    let mut saw_opml = false;
    let mut in_head = false;
    let mut head_field: Option<EmbeddedMetadataField> = None;
    let mut head_text = String::new();
    let mut outline_count = 0u64;
    let mut top_level_outlines = 0u64;
    let mut outline_depth = 0usize;
    let mut events = 0usize;
    let mut hit_cap = capped;

    loop {
        match xml.read_event_into(&mut event_buf) {
            Ok(Event::Start(e)) => {
                events += 1;
                let local = e.local_name().as_ref().to_ascii_lowercase();
                match local.as_str() {
                    "opml" => {
                        saw_opml = true;
                        if let Some(ver) = attr_ci(&e, "version") {
                            add_schema(
                                metadata,
                                crate::reports::SchemaKind::Document,
                                format!("opml:{}", truncate_chars(&ver, 64)),
                                FactSource::NativeStructure,
                            );
                        }
                    }
                    "head" => in_head = true,
                    "title" if in_head => {
                        head_field = Some(EmbeddedMetadataField::Title);
                        head_text.clear();
                    }
                    "ownername" if in_head => {
                        head_field = Some(EmbeddedMetadataField::Author);
                        head_text.clear();
                    }
                    "datecreated" if in_head => {
                        head_field = Some(EmbeddedMetadataField::CreatedAt);
                        head_text.clear();
                    }
                    "datemodified" if in_head => {
                        head_field = Some(EmbeddedMetadataField::ModifiedAt);
                        head_text.clear();
                    }
                    "outline" => {
                        outline_count += 1;
                        if outline_depth == 0 {
                            top_level_outlines += 1;
                        }
                        outline_depth += 1;
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                events += 1;
                let local = e.local_name().as_ref().to_ascii_lowercase();
                if local == "outline" {
                    outline_count += 1;
                    if outline_depth == 0 {
                        top_level_outlines += 1;
                    }
                }
            }
            Ok(Event::Text(t)) => {
                events += 1;
                if head_field.is_some() {
                    let decoded = t.xml_content(quick_xml::XmlVersion::default());
                    push_bounded_chars(&mut head_text, decoded.as_ref(), MAX_OPML_METADATA_CHARS);
                }
            }
            Ok(Event::CData(c)) => {
                events += 1;
                if head_field.is_some() {
                    let decoded = c.xml_content(quick_xml::XmlVersion::default());
                    push_bounded_chars(&mut head_text, decoded.as_ref(), MAX_OPML_METADATA_CHARS);
                }
            }
            Ok(Event::GeneralRef(r)) => {
                events += 1;
                if head_field.is_some()
                    && let Some(decoded) = decode_xml_general_ref(&r)
                {
                    push_bounded_chars(&mut head_text, &decoded, MAX_OPML_METADATA_CHARS);
                }
            }
            Ok(Event::End(e)) => {
                events += 1;
                let local = e.local_name().as_ref().to_ascii_lowercase();
                match local.as_str() {
                    "head" => {
                        in_head = false;
                        head_field = None;
                        head_text.clear();
                    }
                    "outline" => outline_depth = outline_depth.saturating_sub(1),
                    _ => {
                        if let Some(field) = head_field.take() {
                            let value = head_text.trim();
                            if !value.is_empty() {
                                add_property(metadata, field, value, Completeness::Exact);
                            }
                            head_text.clear();
                        }
                    }
                }
            }
            Ok(Event::Eof) => break,
            Ok(_) => events += 1,
            Err(_) if capped => {
                hit_cap = true;
                break;
            }
            Err(_) => return Err("malformed OPML XML document".into()),
        }
        event_buf.clear();
        if events >= MAX_OPML_EVENTS {
            hit_cap = true;
            break;
        }
    }

    if !saw_opml {
        return Err("missing <opml> root element".into());
    }

    let (_, disagreement) =
        crate::detect::format_type(None, Some("opml"), &metadata.format.extension);
    metadata.format.detected_mime = Some("text/x-opml".to_owned());
    metadata.format.detected_name = Some("Outline Processor Markup Language (OPML)".to_owned());
    metadata.format.bucket = "Structured Data".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "opml-xml".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    let completeness = if hit_cap {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "OPML structural scan reached bounded event or byte cap",
            None,
        );
        mark_partial(metadata);
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::DocumentBlock,
        Some(top_level_outlines.max(u64::from(outline_count > 0))),
        FactSource::NativeStructure,
        completeness,
    );
    add_count(
        metadata,
        NativeUnit::XmlElement,
        Some(outline_count),
        FactSource::NativeStructure,
        completeness,
    );
    add_provenance(
        metadata,
        "opml-xml",
        "bounded-xml-events",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Extracts hierarchical OPML outlines into bounded GFM Markdown `DocumentBlock` units.
pub(crate) fn extract_opml_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("opml", "container physical byte cap exceeded");
        return;
    }
    let capped = bytes.len() > MAX_OPML_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_OPML_BYTES)];

    let mut xml = Reader::from_reader(slice);
    // Keep trim_text(false) so whitespace adjacent to Event::GeneralRef is preserved
    // until all text/CDATA/entity chunks are coalesced and trimmed once on Event::End.
    xml.config_mut().trim_text(false);
    let mut event_buf = Vec::new();
    let mut saw_opml = false;
    let mut in_head = false;
    let mut in_title = false;
    let mut title_buf = String::new();
    let mut doc_title: Option<String> = None;
    let mut blocks: Vec<String> = Vec::new();
    let mut current_block = String::new();
    let mut depth = 0usize;
    let mut events = 0usize;
    let mut truncated = capped;

    let push_outline_line =
        |tag: &BytesStart<'_>, depth: usize, out: &mut String, truncated: &mut bool| {
            let label = attr_ci(tag, "text")
                .or_else(|| attr_ci(tag, "title"))
                .unwrap_or_default();
            let note = attr_ci(tag, "description");
            let link = attr_ci(tag, "htmlUrl")
                .or_else(|| attr_ci(tag, "url"))
                .or_else(|| attr_ci(tag, "xmlUrl"))
                .filter(|u| is_safe_link(u));
            if label.is_empty() && link.is_none() {
                return;
            }
            if out.chars().count() >= MAX_OPML_UNIT_CHARS {
                *truncated = true;
                return;
            }
            let indent = "  ".repeat(depth.min(MAX_OPML_DEPTH));
            let clean_label = escape_md_inline(&label);
            if !out.is_empty() {
                out.push('\n');
            }
            if let Some(url) = link {
                let link_text = if clean_label.is_empty() {
                    url.clone()
                } else {
                    clean_label
                };
                out.push_str(&format!("{indent}- [{link_text}]({url})"));
            } else {
                out.push_str(&format!("{indent}- {clean_label}"));
            }
            if let Some(desc) = note {
                let clean_desc = escape_md_inline(&desc);
                if !clean_desc.is_empty() && clean_desc != label {
                    out.push_str(&format!(" — {clean_desc}"));
                }
            }
        };

    loop {
        match xml.read_event_into(&mut event_buf) {
            Ok(Event::Start(e)) => {
                events += 1;
                let local = e.local_name().as_ref().to_ascii_lowercase();
                match local.as_str() {
                    "opml" => saw_opml = true,
                    "head" => in_head = true,
                    "title" if in_head => {
                        in_title = true;
                        title_buf.clear();
                    }
                    "outline" => {
                        if depth == 0 && !current_block.is_empty() {
                            push_opml_block(&mut blocks, &mut current_block, &mut truncated);
                        }
                        push_outline_line(&e, depth, &mut current_block, &mut truncated);
                        depth += 1;
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                events += 1;
                let local = e.local_name().as_ref().to_ascii_lowercase();
                if local == "outline" {
                    if depth == 0 && !current_block.is_empty() {
                        push_opml_block(&mut blocks, &mut current_block, &mut truncated);
                    }
                    push_outline_line(&e, depth, &mut current_block, &mut truncated);
                    if depth == 0 && !current_block.is_empty() {
                        push_opml_block(&mut blocks, &mut current_block, &mut truncated);
                    }
                }
            }
            Ok(Event::Text(t)) => {
                events += 1;
                if in_title {
                    let decoded = t.xml_content(quick_xml::XmlVersion::default());
                    push_bounded_chars(&mut title_buf, decoded.as_ref(), MAX_OPML_METADATA_CHARS);
                }
            }
            Ok(Event::CData(c)) => {
                events += 1;
                if in_title {
                    let decoded = c.xml_content(quick_xml::XmlVersion::default());
                    push_bounded_chars(&mut title_buf, decoded.as_ref(), MAX_OPML_METADATA_CHARS);
                }
            }
            Ok(Event::GeneralRef(r)) => {
                events += 1;
                if in_title && let Some(decoded) = decode_xml_general_ref(&r) {
                    push_bounded_chars(&mut title_buf, &decoded, MAX_OPML_METADATA_CHARS);
                }
            }
            Ok(Event::End(e)) => {
                events += 1;
                let local = e.local_name().as_ref().to_ascii_lowercase();
                match local.as_str() {
                    "head" => {
                        in_head = false;
                        in_title = false;
                        title_buf.clear();
                    }
                    "title" if in_title => {
                        let title = title_buf.trim();
                        if !title.is_empty() {
                            doc_title = Some(title.to_owned());
                        }
                        title_buf.clear();
                        in_title = false;
                    }
                    "outline" => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 && !current_block.is_empty() {
                            push_opml_block(&mut blocks, &mut current_block, &mut truncated);
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Ok(_) => events += 1,
            Err(_) if capped => {
                truncated = true;
                break;
            }
            Err(err) => {
                report.error("opml", format!("malformed OPML XML: {err}"));
                return;
            }
        }
        event_buf.clear();
        if events >= MAX_OPML_EVENTS {
            truncated = true;
            break;
        }
    }

    if !saw_opml {
        report.error("opml", "missing <opml> root element");
        return;
    }
    if !current_block.is_empty() {
        push_opml_block(&mut blocks, &mut current_block, &mut truncated);
    }
    if let Some(title) = doc_title {
        let heading = format!("# {}", escape_md_inline(&title));
        blocks.insert(0, heading);
        if blocks.len() > MAX_OPML_UNITS {
            blocks.truncate(MAX_OPML_UNITS);
            truncated = true;
        }
    }

    emit_document_blocks(report, options, blocks, truncated);
}

/// Flushes an accumulated OPML outline block into `blocks`, setting `truncated` on unit or char caps.
fn push_opml_block(blocks: &mut Vec<String>, current_block: &mut String, truncated: &mut bool) {
    if current_block.is_empty() {
        return;
    }
    if blocks.len() < MAX_OPML_UNITS {
        let (chunk, was_truncated) = truncate_chars_flagged(current_block, MAX_OPML_UNIT_CHARS);
        if was_truncated {
            *truncated = true;
        }
        blocks.push(chunk);
    } else {
        *truncated = true;
    }
    current_block.clear();
}

/// Emits pre-built GFM Markdown blocks into `InspectReport` honoring native selection, budgets,
/// AST-based link sanitization, and [`RichCompanion`] projection so GFM renders unescaped.
pub(crate) fn emit_document_blocks(
    report: &mut InspectReport,
    options: &InspectOptions,
    blocks: Vec<String>,
    source_truncated: bool,
) {
    let available = blocks.len() as u64;
    if let Some(selection) = &options.native_selection {
        let plan = match crate::selection::begin(
            report,
            selection,
            NativeUnit::DocumentBlock,
            available,
        ) {
            Ok(plan) => plan,
            Err(_) => return,
        };
        let mut any_truncated = source_truncated;
        let mut companion = RichCompanion::new();
        let mut remaining_chars = options.max_chars;

        for (idx, block) in blocks.into_iter().enumerate() {
            let number = idx as u64 + 1;
            if !plan.contains(number) {
                continue;
            }
            if remaining_chars == 0 {
                report.text.truncated = true;
                break;
            }
            let sanitized = crate::web::sanitize_markdown_links(&block);
            let (fragment, outcome) =
                crate::pdf_gfm::parse_pdf_markdown_to_fragment(number as usize, &sanitized);
            if outcome.is_truncated() {
                any_truncated = true;
            }

            let has_rich = !fragment.blocks.is_empty();
            let plain_text = if has_rich {
                crate::rich_projection::render_plain_fragment(&fragment)
            } else {
                sanitized
            };
            let plain_chars = plain_text.chars().count();
            let (unit_text, unit_clipped) = if plain_chars > remaining_chars {
                report.text.truncated = true;
                let clipped = truncate_chars(&plain_text, remaining_chars);
                remaining_chars = 0;
                (clipped, true)
            } else {
                remaining_chars = remaining_chars.saturating_sub(plain_chars);
                (plain_text, false)
            };

            let mut unit = crate::selection::text_unit(
                number,
                NativeUnit::DocumentBlock,
                None,
                unit_text,
                ContentOrigin::Native,
            );
            if outcome.is_truncated() || unit_clipped {
                unit.completeness = Completeness::Partial;
            }
            if has_rich {
                companion.insert_fragment(fragment);
            }
            report.native_units.push(unit);
        }

        if any_truncated {
            report.native_available.completeness = Completeness::Partial;
            report.text.truncated = true;
            report.structured_diagnostics.push(Diagnostic {
                stage: DiagnosticStage::Extraction,
                severity: DiagnosticSeverity::Warning,
                code: "content_limit".into(),
                message: "bounded extraction cap truncated document content".into(),
                unit_index: None,
            });
        }
        if !companion.is_empty() {
            report.rich_companion = Some(companion);
        }
    } else {
        let sanitized: Vec<String> = blocks
            .into_iter()
            .map(|b| crate::web::sanitize_markdown_links(&b))
            .collect();
        let joined = sanitized.join("\n\n");
        report.append_text(&joined, options.max_chars);
        if source_truncated {
            report.text.truncated = true;
        }
    }
}

/// Escapes inline line breaks and control characters in OPML attribute text.
fn escape_md_inline(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\r' | '\n' | '\t' => out.push(' '),
            c if c.is_control() => {}
            '[' => out.push_str("\\["),
            ']' => out.push_str("\\]"),
            c => out.push(c),
        }
    }
    out.trim().to_owned()
}

/// Truncates a string cleanly at a Unicode scalar boundary.
pub(crate) fn truncate_chars(input: &str, max_chars: usize) -> String {
    input.chars().take(max_chars).collect()
}

/// Truncates a string cleanly at a Unicode scalar boundary and reports whether truncation occurred.
///
/// Accepts a string slice and maximum Unicode scalar count. Returns `(truncated_string, was_truncated)`.
/// Performs no I/O and cannot fail.
pub(crate) fn truncate_chars_flagged(input: &str, max_chars: usize) -> (String, bool) {
    let mut out = String::new();
    for (idx, ch) in input.chars().enumerate() {
        if idx >= max_chars {
            return (out, true);
        }
        out.push(ch);
    }
    (out, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reports::EmbeddedMetadataField;
    use std::io::Cursor;

    const ENTITY_OPML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<opml version="2.0">
  <head>
    <title>  Research &amp; Development  </title>
    <ownerName>O&apos;Brian &amp; Partner</ownerName>
  </head>
  <body>
    <outline text="Research &amp; Development">
      <outline title="O&apos;Brian &amp; Partner" />
    </outline>
  </body>
</opml>"#;

    #[test]
    fn opml_inspect_preserves_entity_spacing() {
        let mut cursor = Cursor::new(ENTITY_OPML.as_bytes());
        let mut metadata = DocumentMetadata::default();
        metadata.format.extension = "opml".to_owned();
        inspect_opml_reader(&mut cursor, ENTITY_OPML.len() as u64, &mut metadata)
            .expect("valid OPML should inspect cleanly");

        let title = metadata
            .embedded_metadata
            .iter()
            .find(|p| p.field == EmbeddedMetadataField::Title)
            .map(|p| p.value.as_str());
        let author = metadata
            .embedded_metadata
            .iter()
            .find(|p| p.field == EmbeddedMetadataField::Author)
            .map(|p| p.value.as_str());

        assert_eq!(title, Some("Research & Development"));
        assert_eq!(author, Some("O'Brian & Partner"));
    }

    #[test]
    fn opml_extract_preserves_entity_spacing() {
        let mut report = InspectReport::default();
        let options = InspectOptions::default();
        extract_opml_bytes(ENTITY_OPML.as_bytes(), &mut report, &options);

        assert!(
            report.errors.is_empty(),
            "unexpected OPML extract errors: {:?}",
            report.errors
        );
        let text = &report.text.content;
        assert!(
            text.contains("# Research & Development"),
            "expected spaced title heading, got: {text:?}"
        );
        assert!(
            text.contains("- Research & Development"),
            "expected spaced outline text, got: {text:?}"
        );
        assert!(
            text.contains("  - O'Brian & Partner"),
            "expected spaced nested outline title, got: {text:?}"
        );
    }
}
