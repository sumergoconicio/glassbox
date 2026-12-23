//! Module: glassbox-inspect pure-Rust markup dialect inspection and GFM extraction.
//! File: markup.rs.
//! Responsibility: Inspect metadata headers and extract Org Mode (`org` AST), Djot (`jotdown`
//! AST -> HTML -> GFM), AsciiDoc (tables/admonitions/listings/macros), reStructuredText (grid
//! tables, simple tables, list-tables, admonitions, code blocks, inline roles), MDX, Quarto,
//! R Markdown, CommonMark, and Docling DocTags into bounded GFM Markdown `DocumentBlock` units.
//!
//! Provenance: Org Mode tree traversal, Djot-to-HTML pipeline, and RST/AsciiDoc structural
//! block handling follow `xberg-io/xberg` (MIT License, commit
//! `98d80248dad19d42c9fdcc3394ed67417046ae25`).

use crate::metadata::{add_count, add_diagnostic, add_property, add_provenance, mark_partial};
use crate::opml::{emit_document_blocks, is_safe_link, truncate_chars_flagged};
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EmbeddedMetadataField,
    FactSource, NativeUnit, SupportStatus,
};
use crate::{InspectOptions, InspectReport};
use std::io::{Read, Seek, SeekFrom};

/// Maximum markup byte window admitted for bounded inspection and extraction (16 MiB).
const MAX_MARKUP_BYTES: usize = 16 << 20;
/// Maximum top-level Markdown blocks emitted per markup document.
const MAX_MARKUP_UNITS: usize = 4_096;
/// Maximum characters retained per emitted block unit.
const MAX_MARKUP_UNIT_CHARS: usize = 65_536;
/// Maximum container nesting depth permitted before Djot parsing.
const MAX_DJOT_DEPTH: usize = 32;

/// Recognized structured markup dialects converted to GFM Markdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MarkupDialect {
    Org,
    AsciiDoc,
    Djot,
    RestructuredText,
    Mdx,
    Quarto,
    RMarkdown,
    CommonMark,
    DocTags,
}

impl MarkupDialect {
    /// Resolves a normalized lowercase file extension to a [`MarkupDialect`].
    pub(crate) fn from_extension(ext: &str) -> Option<Self> {
        match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
            "org" => Some(Self::Org),
            "adoc" | "asciidoc" => Some(Self::AsciiDoc),
            "dj" | "djot" => Some(Self::Djot),
            "rst" => Some(Self::RestructuredText),
            "mdx" => Some(Self::Mdx),
            "qmd" => Some(Self::Quarto),
            "rmd" => Some(Self::RMarkdown),
            "commonmark" | "markdown" => Some(Self::CommonMark),
            "doctags" => Some(Self::DocTags),
            _ => None,
        }
    }

    fn mime(self) -> &'static str {
        match self {
            Self::Org => "text/x-org",
            Self::AsciiDoc => "text/asciidoc",
            Self::Djot => "text/x-djot",
            Self::RestructuredText => "text/x-rst",
            Self::Mdx => "text/mdx",
            Self::Quarto => "text/x-quarto",
            Self::RMarkdown => "text/x-rmarkdown",
            Self::CommonMark => "text/markdown",
            Self::DocTags => "text/x-doctags",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Self::Org => "Org Mode",
            Self::AsciiDoc => "AsciiDoc",
            Self::Djot => "Djot",
            Self::RestructuredText => "reStructuredText",
            Self::Mdx => "MDX",
            Self::Quarto => "Quarto Markdown",
            Self::RMarkdown => "R Markdown",
            Self::CommonMark => "CommonMark",
            Self::DocTags => "Docling DocTags",
        }
    }
}

/// Inspects a markup document boundedly: extracts allowlisted header/frontmatter metadata
/// and counts logical lines without leaking document body prose.
pub(crate) fn inspect_markup_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    dialect: MarkupDialect,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_MARKUP_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_MARKUP_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_MARKUP_BYTES;
    if capped {
        buf.truncate(MAX_MARKUP_BYTES);
    }

    let text = decode_bounded_utf8(&buf, capped)?;
    let text = text.trim_start_matches('\u{feff}');
    let lines = text.lines().count() as u64;

    metadata.format.detected_mime = Some(dialect.mime().to_owned());
    metadata.format.detected_name = Some(dialect.display_name().to_owned());
    metadata.format.bucket = "Text".to_owned();
    metadata.format.detector = "markup-header".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    extract_header_properties(text, dialect, metadata);

    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "markup line scan capped at 16 MiB window",
            None,
        );
        mark_partial(metadata);
    }
    add_count(
        metadata,
        NativeUnit::LogicalLine,
        Some(lines),
        FactSource::ByteScan,
        if capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    add_provenance(
        metadata,
        "markup-header",
        "frontmatter-and-line-scan",
        FactSource::ByteScan,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Extracts a markup document into bounded GFM Markdown `DocumentBlock` units.
pub(crate) fn extract_markup_bytes(
    bytes: &[u8],
    dialect: MarkupDialect,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("markup", "container physical byte cap exceeded");
        return;
    }
    let capped = bytes.len() > MAX_MARKUP_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_MARKUP_BYTES)];
    let text = match decode_bounded_utf8(slice, capped) {
        Ok(t) => t.trim_start_matches('\u{feff}'),
        Err(err) => {
            report.error("markup", err);
            return;
        }
    };

    let (raw_markdown, conv_capped) = match dialect {
        MarkupDialect::Org => (convert_org(text), false),
        MarkupDialect::AsciiDoc => (convert_asciidoc(text), false),
        MarkupDialect::Djot => match convert_djot(text) {
            Ok(pair) => pair,
            Err(err) => {
                report.error("markup", err);
                return;
            }
        },
        MarkupDialect::RestructuredText => (convert_rst(text), false),
        MarkupDialect::Mdx => (convert_mdx(text), false),
        MarkupDialect::Quarto | MarkupDialect::RMarkdown => (convert_quarto_or_rmd(text), false),
        MarkupDialect::CommonMark => (strip_yaml_frontmatter(text).1.to_owned(), false),
        MarkupDialect::DocTags => (convert_doctags(text), false),
    };

    let markdown = crate::web::sanitize_markdown_links(&raw_markdown);
    let (blocks, unit_capped) = split_markdown_blocks(&markdown);
    emit_document_blocks(
        report,
        options,
        blocks,
        capped || conv_capped || unit_capped,
    );
}

fn decode_bounded_utf8(bytes: &[u8], capped: bool) -> Result<&str, Box<dyn std::error::Error>> {
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(err) if capped && err.error_len().is_none() => {
            Ok(std::str::from_utf8(&bytes[..err.valid_up_to()])?)
        }
        Err(err) => Err(err.into()),
    }
}

/// Reads allowlisted header/frontmatter properties without exposing body text.
fn extract_header_properties(text: &str, dialect: MarkupDialect, metadata: &mut DocumentMetadata) {
    match dialect {
        MarkupDialect::Org => {
            for line in text.lines().take(100) {
                let trimmed = line.trim();
                if let Some(rest) = strip_prefix_ci(trimmed, "#+TITLE:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Title, rest);
                } else if let Some(rest) = strip_prefix_ci(trimmed, "#+AUTHOR:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Author, rest);
                } else if let Some(rest) = strip_prefix_ci(trimmed, "#+DATE:") {
                    add_nonempty(metadata, EmbeddedMetadataField::CreatedAt, rest);
                } else if let Some(rest) = strip_prefix_ci(trimmed, "#+LANGUAGE:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Language, rest);
                } else if let Some(rest) = strip_prefix_ci(trimmed, "#+KEYWORDS:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Keywords, rest);
                }
            }
        }
        MarkupDialect::AsciiDoc => {
            let mut lines = text.lines().take(64).peekable();
            while let Some(line) = lines.next() {
                let trimmed = line.trim();
                if let Some(title) = trimmed.strip_prefix("= ") {
                    add_nonempty(metadata, EmbeddedMetadataField::Title, title);
                    if let Some(next_line) = lines.peek() {
                        let next = next_line.trim();
                        if !next.is_empty() && !next.starts_with(':') && !next.starts_with('=') {
                            let author = next.split('<').next().unwrap_or(next).trim();
                            if !author.is_empty() && author.len() < 120 {
                                add_nonempty(metadata, EmbeddedMetadataField::Author, author);
                            }
                        }
                    }
                    break;
                } else if let Some(rest) = strip_prefix_ci(trimmed, ":author:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Author, rest);
                } else if let Some(rest) = strip_prefix_ci(trimmed, ":lang:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Language, rest);
                } else if let Some(rest) = strip_prefix_ci(trimmed, ":keywords:") {
                    add_nonempty(metadata, EmbeddedMetadataField::Keywords, rest);
                }
            }
        }
        MarkupDialect::Mdx
        | MarkupDialect::Quarto
        | MarkupDialect::RMarkdown
        | MarkupDialect::CommonMark
        | MarkupDialect::Djot => {
            if let (Some(fm), _) = strip_yaml_frontmatter(text) {
                for line in fm.lines().take(64) {
                    if let Some((k, v)) = line.split_once(':') {
                        let val = v.trim().trim_matches('"').trim_matches('\'');
                        match k.trim().to_ascii_lowercase().as_str() {
                            "title" => add_nonempty(metadata, EmbeddedMetadataField::Title, val),
                            "author" => add_nonempty(metadata, EmbeddedMetadataField::Author, val),
                            "date" => add_nonempty(metadata, EmbeddedMetadataField::CreatedAt, val),
                            "lang" | "language" => {
                                add_nonempty(metadata, EmbeddedMetadataField::Language, val)
                            }
                            "description" | "subject" => {
                                add_nonempty(metadata, EmbeddedMetadataField::Subject, val)
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        MarkupDialect::RestructuredText | MarkupDialect::DocTags => {}
    }
}

fn add_nonempty(metadata: &mut DocumentMetadata, field: EmbeddedMetadataField, value: &str) {
    let trimmed = value.trim();
    if !trimmed.is_empty() {
        add_property(metadata, field, trimmed, Completeness::Exact);
    }
}

/// Strips an ASCII prefix from `s` case-insensitively without slicing inside a multibyte UTF-8 char.
fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.is_char_boundary(prefix.len()) && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn strip_yaml_frontmatter(text: &str) -> (Option<&str>, &str) {
    let rest = if let Some(r) = text.strip_prefix("---\r\n") {
        r
    } else if let Some(r) = text.strip_prefix("---\n") {
        r
    } else {
        return (None, text);
    };
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed == "---" || trimmed == "..." {
            return (Some(&rest[..offset]), &rest[offset + line.len()..]);
        }
        offset += line.len();
        if offset > 65_536 {
            break;
        }
    }
    (None, text)
}

#[derive(Debug, Clone, Copy)]
struct DjotCodeFence {
    ch: u8,
    len: usize,
    quote_depth: usize,
}

#[inline]
fn is_djot_ws(c: char) -> bool {
    c.is_ascii_whitespace() && c != '\n'
}

fn parse_djot_fence_open(after_ws: &str) -> Option<(u8, usize)> {
    let line_t = after_ws.trim_end_matches(|c: char| c.is_ascii_whitespace());
    let ch = line_t.as_bytes().first().copied()?;
    if !matches!(ch, b'`' | b'~') {
        return None;
    }
    let len = line_t.bytes().take_while(|&b| b == ch).count();
    if len < 3 {
        return None;
    }
    let spec = line_t[len..].trim_start_matches(|c: char| c.is_ascii_whitespace());
    if spec.bytes().any(|b| b.is_ascii_whitespace() || b == b'`') {
        return None;
    }
    Some((ch, len))
}

fn is_djot_fence_close(after_ws: &str, ch: u8, min_len: usize) -> bool {
    let len = after_ws.bytes().take_while(|&b| b == ch).count();
    len >= min_len && after_ws[len..].bytes().all(|b| b.is_ascii_whitespace())
}

fn count_blockquotes(mut s: &str) -> (usize, usize) {
    let mut count = 0usize;
    let start_len = s.len();
    while let Some(after) = s.trim_start_matches(is_djot_ws).strip_prefix('>') {
        if !after.chars().next().is_none_or(|c| c.is_ascii_whitespace()) {
            break;
        }
        count += 1;
        s = after;
    }
    (count, start_len - s.len())
}

fn strip_exact_blockquotes(mut s: &str, n: usize) -> Option<&str> {
    for _ in 0..n {
        let after = s.trim_start_matches(is_djot_ws).strip_prefix('>')?;
        if !after.chars().next().is_none_or(|c| c.is_ascii_whitespace()) {
            return None;
        }
        s = after;
    }
    Some(s)
}

/// Guards Djot input before passing to `jotdown` by clamping heading levels to `<= 6` and
/// bounding blockquote/div/list nesting depth to [`MAX_DJOT_DEPTH`] while preserving fenced
/// code blocks and valid list hierarchy verbatim.
///
/// Prevents `jotdown`'s `u16::try_from(level).unwrap()` panic on >65,535 `#` heading markers and
/// prevents deep container recursion overflows. Returns `(sanitized_djot, was_clamped)`.
fn sanitize_djot_input(body: &str) -> (String, bool) {
    let mut out = String::with_capacity(body.len());
    let mut div_depth = 0usize;
    let mut excess_div_depth = 0usize;
    let mut fence: Option<DjotCodeFence> = None;
    let mut clamped = false;

    for raw in body.lines() {
        let line = raw.trim_end_matches('\r');

        // 0. Pass lines inside fenced code blocks through verbatim.
        if let Some(active) = fence {
            if active.quote_depth == 0 {
                out.push_str(line);
                out.push('\n');
                if is_djot_fence_close(line.trim_start_matches(is_djot_ws), active.ch, active.len) {
                    fence = None;
                }
                continue;
            }
            if let Some(after_q) = strip_exact_blockquotes(line, active.quote_depth) {
                out.push_str(line);
                out.push('\n');
                if is_djot_fence_close(
                    after_q.trim_start_matches(is_djot_ws),
                    active.ch,
                    active.len,
                ) {
                    fence = None;
                }
                continue;
            }
            // Blockquote exited; close the inner code fence and process line normally.
            fence = None;
        }

        // 1. Bound blockquote prefix nesting (`> > > ...`).
        let (quotes, quote_end) = count_blockquotes(line);
        let effective_quotes = quotes.min(MAX_DJOT_DEPTH);
        if quotes > MAX_DJOT_DEPTH {
            clamped = true;
            for _ in 0..MAX_DJOT_DEPTH {
                out.push_str("> ");
            }
        } else {
            out.push_str(&line[..quote_end]);
        }
        let mut rest = &line[quote_end..];

        // 2. Detect fenced code block openings (` ``` ` or `~~~`), mirroring `jotdown`
        // (`is_ascii_whitespace() && c != '\n'` leading trim + info-string validation).
        let leading_ws = rest
            .bytes()
            .take_while(|&b| b.is_ascii_whitespace() && b != b'\n')
            .count();
        let after_ws = &rest[leading_ws..];
        if let Some((ch, len)) = parse_djot_fence_open(after_ws) {
            fence = Some(DjotCodeFence {
                ch,
                len,
                quote_depth: effective_quotes,
            });
            out.push_str(rest);
            out.push('\n');
            continue;
        }

        // 3. Bound fenced div nesting (`::: ...`).
        let colons = after_ws.bytes().take_while(|&b| b == b':').count();
        if colons >= 3 {
            let after_colons = after_ws[colons..].trim();
            if after_colons.is_empty() {
                if excess_div_depth > 0 {
                    excess_div_depth -= 1;
                } else if div_depth > 0 {
                    div_depth -= 1;
                    out.push_str(rest);
                } else {
                    clamped = true;
                }
            } else if div_depth < MAX_DJOT_DEPTH {
                div_depth += 1;
                out.push_str(rest);
            } else {
                excess_div_depth += 1;
                clamped = true;
            }
            out.push('\n');
            continue;
        }

        // 4. Bound nested list markers (`- - - ...`) and extreme list indentation while
        // preserving valid list hierarchy and spacing verbatim.
        let mut cursor = after_ws;
        let mut list_depth = 0usize;
        let mut kept_end_in_after = 0usize;
        let mut total_end_in_after = 0usize;
        while let Some(first) = cursor.as_bytes().first().copied() {
            if matches!(first, b'-' | b'+' | b'*') && cursor.as_bytes().get(1) == Some(&b' ') {
                list_depth += 1;
                let next_ws = cursor[2..]
                    .bytes()
                    .take_while(|&b| b.is_ascii_whitespace() && b != b'\n')
                    .count();
                let step = 2 + next_ws;
                total_end_in_after += step;
                if list_depth <= MAX_DJOT_DEPTH {
                    kept_end_in_after = total_end_in_after;
                } else {
                    clamped = true;
                }
                cursor = &cursor[step..];
            } else {
                break;
            }
        }
        if list_depth > 0 {
            let max_list_indent = MAX_DJOT_DEPTH * 2;
            if leading_ws > max_list_indent {
                clamped = true;
                for _ in 0..max_list_indent {
                    out.push(' ');
                }
            } else {
                out.push_str(&rest[..leading_ws]);
            }
            out.push_str(&after_ws[..kept_end_in_after]);
            rest = &after_ws[total_end_in_after..];
        }

        // 5. Clamp heading `#` runs to `<= 6` to prevent `u16::try_from` panic in `jotdown`.
        let ws = rest
            .bytes()
            .take_while(|&b| b.is_ascii_whitespace() && b != b'\n')
            .count();
        let after_ws = &rest[ws..];
        let hashes = after_ws.bytes().take_while(|&b| b == b'#').count();
        if hashes > 6
            && after_ws
                .as_bytes()
                .get(hashes)
                .is_none_or(|b| b.is_ascii_whitespace())
        {
            if hashes > u16::MAX as usize {
                clamped = true;
            }
            out.push_str(&rest[..ws]);
            out.push_str("######");
            out.push_str(&after_ws[hashes..]);
        } else {
            out.push_str(rest);
        }
        out.push('\n');
    }

    (out, clamped)
}

/// Converts Djot to GFM Markdown via `jotdown` AST -> HTML -> `html-to-markdown-rs`,
/// clamping heading depth and nesting before parsing and propagating conversion errors.
fn convert_djot(text: &str) -> Result<(String, bool), String> {
    let (_, body) = strip_yaml_frontmatter(text);
    let (sanitized, clamped) = sanitize_djot_input(body);
    let parser = jotdown::Parser::new(&sanitized);
    let html = jotdown::html::render_to_string(parser);
    let md = crate::web::try_html_to_markdown(&html)?;
    Ok((md, clamped))
}

/// Converts Org Mode to GFM Markdown iteratively (O(1) stack depth on deeply nested `*` headings).
fn convert_org(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    // Emit #+TITLE header first if present in preamble.
    for line in text.lines().take(64) {
        if let Some(title) = strip_prefix_ci(line.trim(), "#+TITLE:") {
            let t = title.trim();
            if !t.is_empty() {
                out.push_str(&format!("# {}\n\n", convert_org_inline(t)));
                break;
            }
        }
    }
    render_org_lines(text.lines(), &mut out);
    out
}

fn render_org_lines<'a>(lines: impl Iterator<Item = &'a str>, out: &mut String) {
    let mut in_src = false;
    let mut in_quote = false;
    let mut in_drawer = false;

    for raw in lines {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();

        if in_src {
            if strip_prefix_ci(trimmed, "#+END_SRC").is_some()
                || strip_prefix_ci(trimmed, "#+END_EXAMPLE").is_some()
            {
                out.push_str("```\n\n");
                in_src = false;
            } else {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        if in_quote {
            if strip_prefix_ci(trimmed, "#+END_QUOTE").is_some() {
                out.push('\n');
                in_quote = false;
            } else {
                out.push_str("> ");
                out.push_str(&convert_org_inline(line));
                out.push('\n');
            }
            continue;
        }
        if in_drawer {
            if trimmed.eq_ignore_ascii_case(":END:") {
                in_drawer = false;
            }
            continue;
        }
        if trimmed.eq_ignore_ascii_case(":PROPERTIES:") || trimmed.eq_ignore_ascii_case(":LOGBOOK:")
        {
            in_drawer = true;
            continue;
        }
        if let Some(rest) = strip_prefix_ci(trimmed, "#+BEGIN_SRC") {
            let lang = rest.split_whitespace().next().unwrap_or("");
            out.push_str(&format!("\n```{lang}\n"));
            in_src = true;
            continue;
        }
        if strip_prefix_ci(trimmed, "#+BEGIN_EXAMPLE").is_some() {
            out.push_str("\n```\n");
            in_src = true;
            continue;
        }
        if strip_prefix_ci(trimmed, "#+BEGIN_QUOTE").is_some() {
            out.push('\n');
            in_quote = true;
            continue;
        }
        if trimmed.starts_with("#+") || trimmed.starts_with("# ") {
            continue;
        }
        // Iterative Org heading scanning (`* Heading`, `** Subheading`, etc.) without recursion.
        let stars = line.bytes().take_while(|&b| b == b'*').count();
        if stars > 0 && line.as_bytes().get(stars) == Some(&b' ') {
            let heading = line[stars + 1..].trim();
            if !heading.is_empty() {
                let hashes = "#".repeat(stars.min(6));
                out.push_str(&format!("\n{hashes} {}\n\n", convert_org_inline(heading)));
                continue;
            }
        }
        // Org pipe table separator `|---+---|` -> GFM `| --- | --- |`
        if trimmed.starts_with('|')
            && trimmed.contains("-+-")
            && trimmed
                .bytes()
                .all(|b| matches!(b, b'|' | b'-' | b'+' | b' '))
        {
            let cols = trimmed.matches('+').count() + 1;
            out.push('|');
            for _ in 0..cols {
                out.push_str(" --- |");
            }
            out.push('\n');
            continue;
        }
        out.push_str(&convert_org_inline(line));
        out.push('\n');
    }
    if in_src {
        out.push_str("```\n");
    }
}

fn convert_org_inline(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find("[[") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        if let Some(end) = after.find("]]") {
            let inner = &after[..end];
            if let Some((url, desc)) = inner.split_once("][") {
                if is_safe_link(url) {
                    out.push_str(&format!("[{desc}]({url})"));
                } else {
                    out.push_str(desc);
                }
            } else if is_safe_link(inner) {
                out.push_str(&format!("[{inner}]({inner})"));
            } else {
                out.push_str(inner);
            }
            rest = &after[end + 2..];
        } else {
            out.push_str("[[");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// Converts AsciiDoc to GFM Markdown (headings, source/literal/quote/example blocks,
/// admonitions, `[cols=...]` / `|===` tables with multi-line cells, and safe links).
fn convert_asciidoc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_listing = false;
    let mut listing_delim = "----";
    let mut in_quote_block = false;
    let mut pending_lang: Option<String> = None;
    let mut pending_cols: Option<usize> = None;
    let mut pending_admonition: Option<&'static str> = None;
    let mut in_table = false;
    let mut table_cells_flat: Vec<String> = Vec::new();
    let mut table_rows: Vec<Vec<String>> = Vec::new();

    'line: for raw in text.lines() {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();

        if in_listing {
            if trimmed == listing_delim {
                out.push_str("```\n\n");
                in_listing = false;
            } else {
                out.push_str(line);
                out.push('\n');
            }
            continue;
        }
        if in_quote_block {
            if trimmed == "____" || trimmed == "====" {
                out.push('\n');
                in_quote_block = false;
            } else {
                out.push_str("> ");
                out.push_str(&convert_asciidoc_inline(line));
                out.push('\n');
            }
            continue;
        }
        if trimmed == "|===" {
            if in_table {
                if let Some(cols) = pending_cols.take().filter(|&c| c > 0)
                    && !table_cells_flat.is_empty()
                {
                    for chunk in table_cells_flat.chunks(cols) {
                        table_rows.push(chunk.to_vec());
                    }
                    table_cells_flat.clear();
                } else if !table_cells_flat.is_empty() {
                    table_rows.push(std::mem::take(&mut table_cells_flat));
                }
                emit_gfm_table_into(&table_rows, &mut out);
                table_rows.clear();
                in_table = false;
            } else {
                in_table = true;
            }
            continue;
        }
        if in_table {
            if trimmed.is_empty() {
                if pending_cols.is_none() && !table_cells_flat.is_empty() {
                    table_rows.push(std::mem::take(&mut table_cells_flat));
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix('|') {
                let cells: Vec<String> = rest
                    .split('|')
                    .map(|c| convert_asciidoc_inline(c.trim()))
                    .collect();
                if pending_cols.is_some() {
                    table_cells_flat.extend(cells);
                } else if cells.len() > 1 {
                    if !table_cells_flat.is_empty() {
                        table_rows.push(std::mem::take(&mut table_cells_flat));
                    }
                    table_rows.push(cells);
                } else if let Some(cell) = cells.into_iter().next() {
                    table_cells_flat.push(cell);
                }
            } else if let Some(last) = table_cells_flat.last_mut() {
                last.push(' ');
                last.push_str(&convert_asciidoc_inline(trimmed));
            }
            continue;
        }

        // Block attribute lists: `[source,rust]`, `[cols="1,1,2"]`, `[NOTE]`
        if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 3 {
            let inner = &trimmed[1..trimmed.len() - 1];
            if inner.starts_with("source") {
                pending_lang = inner
                    .split(',')
                    .nth(1)
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty());
                continue;
            }
            if let Some(cols_pos) = inner.find("cols=") {
                let after = inner[cols_pos + 5..]
                    .trim_start_matches(['"', '\''])
                    .split(['"', '\'', ']'])
                    .next()
                    .unwrap_or("");
                if let Ok(n) = after.parse::<usize>() {
                    pending_cols = Some(n);
                } else if after.contains(',') {
                    pending_cols = Some(after.split(',').count());
                }
                continue;
            }
            match inner.to_ascii_uppercase().as_str() {
                "NOTE" => {
                    pending_admonition = Some("Note");
                    continue;
                }
                "TIP" => {
                    pending_admonition = Some("Tip");
                    continue;
                }
                "IMPORTANT" => {
                    pending_admonition = Some("Important");
                    continue;
                }
                "WARNING" => {
                    pending_admonition = Some("Warning");
                    continue;
                }
                "CAUTION" => {
                    pending_admonition = Some("Caution");
                    continue;
                }
                _ => {}
            }
        }

        if trimmed == "----" || trimmed == "...." {
            let lang = pending_lang.take().unwrap_or_default();
            listing_delim = if trimmed == "----" { "----" } else { "...." };
            out.push_str(&format!("\n```{lang}\n"));
            in_listing = true;
            continue;
        }
        if trimmed == "____" || trimmed == "====" {
            if let Some(label) = pending_admonition.take() {
                out.push_str(&format!("\n> **{label}:**\n"));
            } else {
                out.push('\n');
            }
            in_quote_block = true;
            continue;
        }
        pending_lang = None;

        // Inline admonitions: `NOTE: ...`, `WARNING: ...`
        for label in ["NOTE", "TIP", "IMPORTANT", "WARNING", "CAUTION"] {
            if let Some(rest) = trimmed.strip_prefix(&format!("{label}: ")) {
                out.push_str(&format!(
                    "\n> **{label}:** {}\n\n",
                    convert_asciidoc_inline(rest)
                ));
                continue 'line;
            }
        }

        if trimmed.starts_with("//") || (trimmed.starts_with(':') && trimmed[1..].contains(':')) {
            continue;
        }

        // AsciiDoc headings: `= H1` .. `====== H6`
        let eqs = line.bytes().take_while(|&b| b == b'=').count();
        if eqs > 0 && line.as_bytes().get(eqs) == Some(&b' ') {
            let level = eqs.min(6);
            let hashes = "#".repeat(level);
            out.push_str(&format!(
                "\n{hashes} {}\n\n",
                convert_asciidoc_inline(line[eqs + 1..].trim())
            ));
            continue;
        }
        // Unordered list `* item` / `** item`
        let stars = line.bytes().take_while(|&b| b == b'*').count();
        if stars > 0 && line.as_bytes().get(stars) == Some(&b' ') {
            let indent = "  ".repeat(stars.saturating_sub(1).min(8));
            out.push_str(&format!(
                "{indent}- {}\n",
                convert_asciidoc_inline(line[stars + 1..].trim())
            ));
            continue;
        }
        // Ordered list `. item` / `.. item`
        let dots = line.bytes().take_while(|&b| b == b'.').count();
        if dots > 0 && line.as_bytes().get(dots) == Some(&b' ') {
            let indent = "  ".repeat(dots.saturating_sub(1).min(8));
            out.push_str(&format!(
                "{indent}1. {}\n",
                convert_asciidoc_inline(line[dots + 1..].trim())
            ));
            continue;
        }
        out.push_str(&convert_asciidoc_inline(line));
        out.push('\n');
    }
    if in_listing {
        out.push_str("```\n");
    }
    if !table_rows.is_empty() || !table_cells_flat.is_empty() {
        if !table_cells_flat.is_empty() {
            table_rows.push(table_cells_flat);
        }
        emit_gfm_table_into(&table_rows, &mut out);
    }
    out
}

fn convert_asciidoc_inline(line: &str) -> String {
    let cleaned = line.replace("link:", "");
    let mut out = String::with_capacity(cleaned.len());
    let mut rest = cleaned.as_str();
    while let Some(pos) = rest
        .find("https://")
        .or_else(|| rest.find("http://"))
        .or_else(|| rest.find("mailto:"))
    {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        if let Some(bracket) = after.find('[') {
            let url = &after[..bracket];
            if !url.chars().any(char::is_whitespace)
                && let Some(close) = after[bracket + 1..].find(']')
            {
                let label = &after[bracket + 1..bracket + 1 + close];
                if is_safe_link(url) {
                    let text = if label.is_empty() { url } else { label };
                    out.push_str(&format!("[{text}]({url})"));
                } else {
                    out.push_str(label);
                }
                rest = &after[bracket + 1 + close + 1..];
                continue;
            }
        }
        out.push_str(&after[..1]);
        rest = &after[1..];
    }
    out.push_str(rest);
    out
}

/// Converts reStructuredText to GFM Markdown (headings, grid tables `+---+---+`, simple
/// tables `=== ===`, `.. list-table::`, admonitions, code blocks, and inline roles/links).
fn convert_rst(text: &str) -> String {
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // 1. RST grid table (`+---+---+`)
        if is_rst_grid_border(trimmed) {
            let (rows, next_i) = parse_rst_grid_table(&lines, i);
            if !rows.is_empty() {
                emit_gfm_table_into(&rows, &mut out);
                i = next_i;
                continue;
            }
        }

        // 2. RST simple table (`=== ===`)
        if is_rst_simple_table_border(trimmed) {
            let (rows, next_i) = parse_rst_simple_table(&lines, i);
            if !rows.is_empty() {
                emit_gfm_table_into(&rows, &mut out);
                i = next_i;
                continue;
            }
        }

        // 3. `.. code-block:: lang` / `.. sourcecode:: lang`
        if let Some(rest) = strip_prefix_ci(trimmed, ".. code-block::")
            .or_else(|| strip_prefix_ci(trimmed, ".. sourcecode::"))
        {
            let lang = rest.trim();
            let (body, next_i) = collect_indented_block(&lines, i + 1, true);
            out.push_str(&format!("\n```{lang}\n"));
            for bl in body {
                out.push_str(&bl);
                out.push('\n');
            }
            out.push_str("```\n\n");
            i = next_i;
            continue;
        }

        // 4. `.. list-table::`
        if strip_prefix_ci(trimmed, ".. list-table::").is_some() {
            let (body, next_i) = collect_indented_block(&lines, i + 1, true);
            let rows = parse_rst_list_table(&body);
            if !rows.is_empty() {
                emit_gfm_table_into(&rows, &mut out);
            }
            i = next_i;
            continue;
        }

        // 5. Admonition directives (`.. note::`, `.. warning::`, `.. tip::`, `.. important::`, `.. caution::`)
        let mut matched_admonition = false;
        for (dir, label) in [
            (".. note::", "Note"),
            (".. warning::", "Warning"),
            (".. tip::", "Tip"),
            (".. important::", "Important"),
            (".. caution::", "Caution"),
            (".. attention::", "Attention"),
        ] {
            if let Some(rest) = strip_prefix_ci(trimmed, dir) {
                let (body, next_i) = collect_indented_block(&lines, i + 1, false);
                out.push_str(&format!("\n> **{label}:**"));
                if !rest.trim().is_empty() {
                    out.push(' ');
                    out.push_str(&convert_rst_inline(rest.trim()));
                }
                out.push('\n');
                for bl in body {
                    out.push_str("> ");
                    out.push_str(&convert_rst_inline(&bl));
                    out.push('\n');
                }
                out.push('\n');
                i = next_i;
                matched_admonition = true;
                break;
            }
        }
        if matched_admonition {
            continue;
        }

        // 6. Overline + title + underline heading.
        if is_rst_adornment(trimmed, 3)
            && i + 2 < lines.len()
            && !lines[i + 1].trim().is_empty()
            && is_rst_adornment(lines[i + 2].trim(), 3)
        {
            out.push_str(&format!(
                "\n# {}\n\n",
                convert_rst_inline(lines[i + 1].trim())
            ));
            i += 3;
            continue;
        }

        // 7. Heading with underline on next line.
        if !trimmed.is_empty()
            && i + 1 < lines.len()
            && is_rst_adornment(lines[i + 1].trim(), trimmed.chars().count())
        {
            let ch = lines[i + 1].trim().as_bytes()[0];
            let level = match ch {
                b'=' => 1,
                b'-' => 2,
                b'~' | b'^' => 3,
                _ => 4,
            };
            let hashes = "#".repeat(level);
            out.push_str(&format!("\n{hashes} {}\n\n", convert_rst_inline(trimmed)));
            i += 2;
            continue;
        }

        // Prevent a rejected short RST underline (e.g. `---` or `===` under longer prose)
        // from being reinterpreted as a CommonMark Setext heading by downstream Markdown parsers.
        if i > 0 && !lines[i - 1].trim().is_empty() && is_setext_underline(line) {
            let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
            out.push_str(&line[..leading_spaces]);
            out.push('\\');
            out.push_str(&line[leading_spaces..]);
            out.push('\n');
            i += 1;
            continue;
        }

        out.push_str(&convert_rst_inline(line));
        out.push('\n');
        i += 1;
    }

    out
}

fn collect_indented_block(
    lines: &[&str],
    start: usize,
    skip_options: bool,
) -> (Vec<String>, usize) {
    let mut i = start;
    let mut base_indent: Option<usize> = None;
    let mut out = Vec::new();
    let mut in_options = skip_options;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            in_options = false;
            if !out.is_empty() {
                out.push(String::new());
            }
            i += 1;
            continue;
        }
        let indent = line.bytes().take_while(|&b| b == b' ').count();
        if indent == 0 {
            break;
        }
        if in_options && trimmed.starts_with(':') && trimmed[1..].contains(':') {
            i += 1;
            continue;
        }
        in_options = false;
        let base = *base_indent.get_or_insert(indent);
        let stripped = if indent >= base {
            &line[base..]
        } else {
            trimmed
        };
        out.push(stripped.to_owned());
        i += 1;
    }
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }
    (out, i)
}

fn is_rst_grid_border(trimmed: &str) -> bool {
    trimmed.len() >= 5
        && trimmed.starts_with('+')
        && trimmed.ends_with('+')
        && trimmed.bytes().all(|b| matches!(b, b'+' | b'-' | b'='))
        && (trimmed.contains('-') || trimmed.contains('='))
}

fn parse_rst_grid_table(lines: &[&str], start: usize) -> (Vec<Vec<String>>, usize) {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut i = start + 1;
    let mut saw_end = false;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if is_rst_grid_border(trimmed) {
            if !current_row.is_empty() {
                rows.push(std::mem::take(&mut current_row));
            }
            saw_end = true;
            i += 1;
            continue;
        }
        if let Some(inner) = trimmed.strip_prefix('|').and_then(|s| s.strip_suffix('|')) {
            let cells: Vec<String> = inner
                .split('|')
                .map(|c| convert_rst_inline(c.trim()))
                .collect();
            if current_row.is_empty() {
                current_row = cells;
            } else {
                for (c, val) in cells.into_iter().enumerate() {
                    if !val.is_empty()
                        && let Some(slot) = current_row.get_mut(c)
                    {
                        if !slot.is_empty() {
                            slot.push(' ');
                        }
                        slot.push_str(&val);
                    }
                }
            }
            i += 1;
            continue;
        }
        break;
    }

    if !saw_end {
        return (Vec::new(), start);
    }
    (rows, i)
}

fn is_rst_simple_table_border(trimmed: &str) -> bool {
    trimmed.contains("  ")
        && trimmed.starts_with('=')
        && trimmed.ends_with('=')
        && trimmed.bytes().all(|b| b == b'=' || b == b' ')
}

/// Slices a UTF-8 line by character column indices `[start_col..end_col)` without panicking.
///
/// Accepts a line slice, zero-based `start_col`, and optional exclusive `end_col`. Returns the
/// corresponding UTF-8 slice (or `""` if `start_col` is past the end of `line`). Cannot fail.
fn slice_char_cols(line: &str, start_col: usize, end_col: Option<usize>) -> &str {
    let mut iter = line.char_indices();
    let start_byte = match iter.nth(start_col) {
        Some((idx, _)) => idx,
        None => return "",
    };
    let Some(end) = end_col else {
        return &line[start_byte..];
    };
    if end <= start_col {
        return "";
    }
    let end_byte = match iter.nth(end - start_col - 1) {
        Some((idx, _)) => idx,
        None => line.len(),
    };
    &line[start_byte..end_byte]
}

fn parse_rst_simple_table(lines: &[&str], start: usize) -> (Vec<Vec<String>>, usize) {
    let border = lines[start].trim_end();
    // Column spans derived from character-column runs of `=` in the top border.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut col = 0usize;
    let mut run_start: Option<usize> = None;
    for ch in border.chars() {
        if ch == '=' {
            run_start.get_or_insert(col);
        } else if let Some(s) = run_start.take() {
            spans.push((s, col));
        }
        col += 1;
    }
    if let Some(s) = run_start {
        spans.push((s, col));
    }
    if spans.len() < 2 {
        return (Vec::new(), start);
    }

    let mut rows = Vec::new();
    let mut i = start + 1;
    let mut borders_seen = 1usize;
    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if is_rst_simple_table_border(trimmed) {
            borders_seen += 1;
            i += 1;
            if borders_seen >= 3 {
                break;
            }
            continue;
        }
        if trimmed.bytes().all(|b| b == b'-' || b == b' ') {
            i += 1;
            continue;
        }
        let mut row = Vec::with_capacity(spans.len());
        for (idx, &(s, e)) in spans.iter().enumerate() {
            let slice = if idx + 1 == spans.len() {
                slice_char_cols(raw_line, s, None)
            } else {
                slice_char_cols(raw_line, s, Some(e))
            };
            row.push(convert_rst_inline(slice.trim()));
        }
        rows.push(row);
        i += 1;
    }
    (rows, i)
}

fn parse_rst_list_table(body: &[String]) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    for line in body {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("* - ") {
            if !current.is_empty() {
                rows.push(std::mem::take(&mut current));
            }
            current.push(convert_rst_inline(rest.trim()));
        } else if let Some(rest) = t.strip_prefix("- ") {
            current.push(convert_rst_inline(rest.trim()));
        }
    }
    if !current.is_empty() {
        rows.push(current);
    }
    rows
}

fn is_rst_adornment(line: &str, min_len: usize) -> bool {
    if line.len() < min_len.max(3) {
        return false;
    }
    let first = line.as_bytes()[0];
    matches!(first, b'=' | b'-' | b'~' | b'^' | b'"' | b'+' | b'*' | b'#')
        && line.bytes().all(|b| b == first)
}

/// Returns `true` when `line` matches a CommonMark Setext heading underline (0-3 leading spaces
/// followed by one or more `-` or `=` characters and optional trailing spaces/tabs).
fn is_setext_underline(line: &str) -> bool {
    let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return false;
    }
    let trimmed = line[leading_spaces..].trim_end_matches([' ', '\t']);
    !trimmed.is_empty()
        && matches!(trimmed.as_bytes()[0], b'-' | b'=')
        && trimmed.bytes().all(|b| b == trimmed.as_bytes()[0])
}

fn convert_rst_inline(line: &str) -> String {
    let s = line.replace("``", "`");
    // Strip common Sphinx/RST inline role prefixes (`:code:\`x\``, `:ref:\`x\``, `:doc:\`x\``).
    let mut role_cleaned = String::with_capacity(s.len());
    let mut r = s.as_str();
    while let Some(colon) = r.find(':') {
        role_cleaned.push_str(&r[..colon]);
        let after = &r[colon + 1..];
        if let Some(end_role) = after.find(":`")
            && end_role > 0
            && end_role <= 24
            && after[..end_role]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            r = &after[end_role + 1..];
            continue;
        }
        role_cleaned.push(':');
        r = after;
    }
    role_cleaned.push_str(r);

    let mut out = String::with_capacity(role_cleaned.len());
    let mut rest = role_cleaned.as_str();
    while let Some(start) = rest.find('`') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        if let Some(end) = after.find("`_") {
            let inner = &after[..end];
            if let (Some(lt), Some(gt)) = (inner.rfind('<'), inner.rfind('>'))
                && lt < gt
            {
                let label = inner[..lt].trim();
                let url = inner[lt + 1..gt].trim();
                if is_safe_link(url) {
                    let display = if label.is_empty() { url } else { label };
                    out.push_str(&format!("[{display}]({url})"));
                } else {
                    out.push_str(label);
                }
                rest = &after[end + 2..];
                continue;
            }
        }
        out.push('`');
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Converts MDX by stripping YAML frontmatter and top-level JSX `import`/`export` statements.
fn convert_mdx(text: &str) -> String {
    let (_, body) = strip_yaml_frontmatter(text);
    let mut out = String::with_capacity(body.len());
    let mut in_fence = false;
    for raw in body.lines() {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if !in_fence && (trimmed.starts_with("import ") || trimmed.starts_with("export ")) {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Converts Quarto (`.qmd`) and R Markdown (`.rmd`) by normalizing executable code fences.
fn convert_quarto_or_rmd(text: &str) -> String {
    let (_, body) = strip_yaml_frontmatter(text);
    let mut out = String::with_capacity(body.len());
    for raw in body.lines() {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("```{")
            && let Some(close) = rest.find('}')
        {
            let lang = rest[..close]
                .split(|c: char| c.is_whitespace() || c == ',')
                .next()
                .unwrap_or("")
                .trim();
            out.push_str(&format!("```{lang}\n"));
            continue;
        }
        if trimmed.starts_with(":::") {
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Converts Docling DocTags (`.doctags`) into clean GFM Markdown.
fn convert_doctags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut in_table = false;
    let mut table_rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut current_cell = String::new();
    let mut in_cell = false;

    while let Some(lt) = rest.find('<') {
        let before = &rest[..lt];
        if in_cell {
            current_cell.push_str(before);
        } else if !before.trim().is_empty() {
            out.push_str(before);
        }
        let after = &rest[lt + 1..];
        let Some(gt) = after.find('>') else {
            out.push_str(&rest[lt..]);
            break;
        };
        let tag = after[..gt].trim();
        rest = &after[gt + 1..];

        if tag.starts_with("loc_") {
            continue;
        }
        match tag {
            "doctag" | "/doctag" | "page_break" => {}
            "otsl" => {
                in_table = true;
                table_rows.clear();
                current_row.clear();
            }
            "/otsl" => {
                if in_cell {
                    current_row.push(current_cell.trim().to_owned());
                    current_cell.clear();
                    in_cell = false;
                }
                if !current_row.is_empty() {
                    table_rows.push(std::mem::take(&mut current_row));
                }
                emit_gfm_table_into(&table_rows, &mut out);
                table_rows.clear();
                in_table = false;
            }
            "fcel" | "ched" | "rhed" if in_table => {
                if in_cell {
                    current_row.push(current_cell.trim().to_owned());
                    current_cell.clear();
                }
                in_cell = true;
            }
            "ecel" if in_table => {
                if in_cell {
                    current_row.push(current_cell.trim().to_owned());
                    current_cell.clear();
                }
                current_row.push(String::new());
                in_cell = false;
            }
            "nl" if in_table => {
                if in_cell {
                    current_row.push(current_cell.trim().to_owned());
                    current_cell.clear();
                    in_cell = false;
                }
                if !current_row.is_empty() {
                    table_rows.push(std::mem::take(&mut current_row));
                }
            }
            "section_header_level_1" | "title" => out.push_str("\n\n# "),
            "section_header_level_2" => out.push_str("\n\n## "),
            "section_header_level_3" => out.push_str("\n\n### "),
            "section_header_level_4" => out.push_str("\n\n#### "),
            "list_item" => out.push_str("\n- "),
            "text" | "caption" | "footnote" => out.push_str("\n\n"),
            "code" => out.push_str("\n\n```\n"),
            "/code" => out.push_str("\n```\n\n"),
            _ if tag.starts_with('/') => out.push('\n'),
            _ => {}
        }
    }
    if !rest.trim().is_empty() {
        out.push_str(rest);
    }
    out
}

/// Renders rows into a GFM Markdown table inside `out`.
pub(crate) fn emit_gfm_table_into(rows: &[Vec<String>], out: &mut String) {
    if rows.is_empty() {
        return;
    }
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return;
    }
    out.push('\n');
    for (r_idx, row) in rows.iter().enumerate() {
        out.push('|');
        for c in 0..cols {
            let cell = row.get(c).map(String::as_str).unwrap_or("");
            let escaped = cell.replace('|', "\\|").replace(['\r', '\n'], " ");
            out.push_str(&format!(" {} |", escaped.trim()));
        }
        out.push('\n');
        if r_idx == 0 {
            out.push('|');
            for _ in 0..cols {
                out.push_str(" --- |");
            }
            out.push('\n');
        }
    }
    out.push('\n');
}

/// Pushes one trimmed Markdown block into `blocks`, setting `capped` when either the unit
/// count cap or the 65,536-character per-unit ceiling is exceeded.
fn push_bounded_markdown_block(blocks: &mut Vec<String>, text: &str, capped: &mut bool) {
    if blocks.len() < MAX_MARKUP_UNITS {
        let (chunk, was_truncated) = truncate_chars_flagged(text, MAX_MARKUP_UNIT_CHARS);
        if was_truncated {
            *capped = true;
        }
        blocks.push(chunk);
    } else {
        *capped = true;
    }
}

/// Splits normalized GFM Markdown into top-level blocks (respecting fenced code blocks).
pub(crate) fn split_markdown_blocks(markdown: &str) -> (Vec<String>, bool) {
    let mut blocks = Vec::new();
    let mut current = String::new();
    let mut in_fence = false;
    let mut capped = false;

    for raw in markdown.lines() {
        let line = raw.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        }
        if !in_fence && trimmed.is_empty() {
            if !current.trim().is_empty() {
                push_bounded_markdown_block(&mut blocks, current.trim(), &mut capped);
                current.clear();
            }
            continue;
        }
        if !current.is_empty() {
            current.push('\n');
        }
        current.push_str(line);
    }
    if !current.trim().is_empty() {
        push_bounded_markdown_block(&mut blocks, current.trim(), &mut capped);
    }
    (blocks, capped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reports::NativeSelection;
    use crate::rich_projection::{RichBlock, RichInline};

    #[test]
    fn djot_fenced_code_preserved_verbatim_and_nested_lists_keep_hierarchy() {
        let djot = "\
```
# not a heading
####### seven hashes
-  spaced list
> quoted
```

- outer
  - inner
";
        let (sanitized, clamped) = sanitize_djot_input(djot);
        assert!(!clamped);
        assert!(
            sanitized.contains("# not a heading\n####### seven hashes\n-  spaced list\n> quoted\n"),
            "code fence content must be preserved verbatim, got:\n{sanitized}"
        );
        assert!(
            sanitized.contains("- outer\n  - inner\n"),
            "nested list indentation must be preserved, got:\n{sanitized}"
        );

        let (md, conv_clamped) = convert_djot(djot).expect("djot conversion should succeed");
        assert!(!conv_clamped);
        assert!(md.contains("# not a heading"));
        assert!(md.contains("####### seven hashes"));
        assert!(md.contains("-  spaced list"));
        assert!(md.contains("> quoted"));
    }

    #[test]
    fn djot_tab_indented_fenced_code_preserved_verbatim() {
        let djot =
            "\t```\n\t####### seven hashes\n\t```\n\n\t~~~\n\t####### seven tilde hashes\n\t~~~\n";
        let (sanitized, clamped) = sanitize_djot_input(djot);
        assert!(!clamped);
        assert!(
            sanitized.contains("####### seven hashes"),
            "tab-indented backtick fence must preserve seven hashes verbatim, got:\n{sanitized}"
        );
        assert!(
            sanitized.contains("####### seven tilde hashes"),
            "tab-indented tilde fence must preserve seven hashes verbatim, got:\n{sanitized}"
        );

        let (md, conv_clamped) = convert_djot(djot).expect("tab-indented djot should convert");
        assert!(!conv_clamped);
        assert!(
            md.contains("####### seven hashes"),
            "converted markdown must preserve seven hashes in tab-indented fence, got:\n{md}"
        );
        assert!(
            md.contains("####### seven tilde hashes"),
            "converted markdown must preserve seven hashes in tab-indented tilde fence, got:\n{md}"
        );
    }

    #[test]
    fn djot_extreme_headings_and_deep_nesting_do_not_panic_or_overflow() {
        let huge_hashes = "#".repeat(70_000);
        let deep_quotes = "> ".repeat(1_200);
        let mut deep_divs = String::new();
        for i in 0..1_100 {
            deep_divs.push_str(&format!("::: level{i}\n"));
        }
        deep_divs.push_str(&format!("{huge_hashes} inside div\n"));
        for _ in 0..1_100 {
            deep_divs.push_str(":::\n");
        }

        let djot = format!(
            "{huge_hashes} top heading\n\n> {huge_hashes} quoted heading\n\n{deep_quotes}deep quote leaf\n\n{deep_divs}"
        );

        let (md, clamped) = convert_djot(&djot).expect("extreme djot should convert without panic");
        assert!(clamped);
        assert!(md.contains("top heading"));
        assert!(md.contains("quoted heading"));
        assert!(md.contains("deep quote leaf"));
        assert!(md.contains("inside div"));
    }

    #[test]
    fn djot_whitespace_and_invalid_fence_info_extreme_headings_do_not_panic() {
        let huge = "#".repeat(70_000);

        // 1. Tab-indented 70k-# heading.
        let tab_heading = format!("\t{huge} heading\n");
        let (md1, clamped1) =
            convert_djot(&tab_heading).expect("tab-indented extreme heading should not panic");
        assert!(clamped1);
        assert!(md1.contains("heading"));

        // 2. Form-feed (\x0C) leading/trailing 70k-# headings.
        let ff_heading = format!("\x0C{huge}\x0Cheading\n\n{huge}\x0C\n");
        let (md2, clamped2) =
            convert_djot(&ff_heading).expect("form-feed extreme heading should not panic");
        assert!(clamped2);
        assert!(md2.contains("heading"));

        // 3. Invalid backtick fence info string with whitespace must not desync fence state.
        let bad_bt_fence = format!("```foo bar\n\n{huge} heading\n");
        let (md3, clamped3) = convert_djot(&bad_bt_fence)
            .expect("whitespace fence info + extreme heading should not panic");
        assert!(clamped3);
        assert!(md3.contains("heading"));

        // 4. Invalid tilde fence info string with backtick must not desync fence state.
        let bad_tilde_fence = format!("~~~a`b\n\n{huge} heading\n");
        let (md4, clamped4) = convert_djot(&bad_tilde_fence)
            .expect("tilde fence info with backtick + extreme heading should not panic");
        assert!(clamped4);
        assert!(md4.contains("heading"));
    }

    #[test]
    fn rst_short_underline_does_not_become_setext_heading_in_projection() {
        let rst = "This is a long line of prose\n---\n\nAnother long line of prose\n===\n\nReal Title\n==========\n";
        let md = convert_rst(rst);
        assert!(
            !md.contains("## This is a long line of prose"),
            "short --- must not become h2 in convert_rst: {md:?}"
        );
        assert!(
            !md.contains("# Another long line of prose"),
            "short === must not become h1 in convert_rst: {md:?}"
        );
        assert!(
            md.contains("# Real Title"),
            "valid RST heading must still convert: {md:?}"
        );

        let mut report = InspectReport::default();
        let options = InspectOptions {
            native_selection: Some(NativeSelection::All),
            ..InspectOptions::default()
        };
        extract_markup_bytes(
            rst.as_bytes(),
            MarkupDialect::RestructuredText,
            &mut report,
            &options,
        );
        assert!(
            report.errors.is_empty(),
            "unexpected RST extract errors: {:?}",
            report.errors
        );

        let companion = report
            .rich_companion
            .as_ref()
            .expect("rich companion should be populated for native selection");
        let headings: Vec<String> = companion
            .fragments
            .values()
            .flat_map(|f| f.blocks.iter())
            .filter_map(|b| match b {
                RichBlock::Heading { inlines, .. } => Some(
                    inlines
                        .iter()
                        .filter_map(|inline| match inline {
                            RichInline::Text(t) => Some(t.as_str()),
                            _ => None,
                        })
                        .collect::<String>(),
                ),
                _ => None,
            })
            .collect();
        assert_eq!(
            headings,
            vec!["Real Title".to_owned()],
            "only Real Title should be a heading after rich_projection, got: {headings:?}"
        );

        let joined_units: String = report
            .native_units
            .iter()
            .filter_map(|u| u.text.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !joined_units.contains("## This is a long line of prose"),
            "plain projection must not render Setext heading: {joined_units:?}"
        );
        assert!(
            joined_units.contains("This is a long line of prose") && joined_units.contains("---"),
            "prose and literal --- should be preserved: {joined_units:?}"
        );
    }
}
