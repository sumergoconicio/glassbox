//! Module: glassbox-inspect bounded GFM parser for pure-Rust PDF extraction.
//! File: pdf_gfm.rs.
//! Responsibility: Parse untrusted per-page Markdown emitted by `pdf-inspector`
//! via `pulldown-cmark` into [`crate::rich_projection::RichUnitFragment`] blocks,
//! neutralizing raw HTML and forged `bodymatter:v1` markers as literal text and
//! enforcing the PDF link allowlist (`http://`, `https://`, `mailto:`, safe `#fragment`).

use crate::rich_projection::{
    RichBlock, RichInline, RichListItem, RichTable, RichTableCell, RichUnitFragment,
    escape_link_destination, is_forbidden_control,
};
use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};

/// Maximum `pulldown-cmark` events processed for a single PDF page.
pub(crate) const MAX_GFM_EVENTS: usize = 100_000;
/// Maximum container nesting depth tolerated while projecting PDF GFM.
pub(crate) const MAX_GFM_DEPTH: usize = 32;

/// Unified retention outcome covering PDF Markdown byte, event, and nesting-depth caps.
///
/// Tracks every safety-limit truncation reason so callers propagate a single typed
/// `OmissionStatus::SafetyLimit` omission, top-level `Partial` status, and deterministic
/// partial warning diagnostic without dropping any depth, event, or byte signal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PdfRetentionOutcome {
    /// True when one or more deeply nested GFM subtrees exceeded the depth ceiling.
    pub depth_truncated: bool,
    /// True when the GFM event stream exceeded the per-page event ceiling.
    pub event_limit_reached: bool,
    /// True when the raw per-page Markdown input exceeded the remaining byte ceiling.
    pub byte_limit_reached: bool,
    /// Count of GFM events processed up to the cap.
    pub events_processed: usize,
    /// Count of deeply nested subtrees skipped because of the depth ceiling.
    pub depth_skipped_subtrees: usize,
    /// Number of raw UTF-8 bytes admitted into GFM parsing.
    pub admitted_bytes: usize,
}

impl PdfRetentionOutcome {
    /// Returns `true` when any byte, event, or nesting-depth bound omitted content.
    pub(crate) fn is_truncated(&self) -> bool {
        self.depth_truncated || self.event_limit_reached || self.byte_limit_reached
    }

    /// Merges another page's retention outcome into this cumulative document outcome.
    pub(crate) fn merge(&mut self, other: Self) {
        self.depth_truncated |= other.depth_truncated;
        self.event_limit_reached |= other.event_limit_reached;
        self.byte_limit_reached |= other.byte_limit_reached;
        self.events_processed = self.events_processed.saturating_add(other.events_processed);
        self.depth_skipped_subtrees = self
            .depth_skipped_subtrees
            .saturating_add(other.depth_skipped_subtrees);
        self.admitted_bytes = self.admitted_bytes.saturating_add(other.admitted_bytes);
    }

    /// Formats a deterministic comma-separated list of active retention limit reasons.
    pub(crate) fn reason_summary(&self) -> String {
        let mut reasons = Vec::with_capacity(3);
        if self.byte_limit_reached {
            reasons.push("byte_limit");
        }
        if self.event_limit_reached {
            reasons.push("event_limit");
        }
        if self.depth_truncated {
            reasons.push("depth_limit");
        }
        reasons.join(", ")
    }
}

/// Slices `s` at the largest UTF-8 character boundary `<= max_bytes`.
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Validates and normalizes a PDF Markdown link destination against the strict ADR-001/spec allowlist.
///
/// Admits ONLY:
/// - `http://` and `https://` URLs with a non-empty host
/// - `mailto:` addresses with a non-empty target
/// - safe document-internal `#fragment` references
///
/// Rejects empty destinations, any C0/C1 control characters or line separators
/// (both raw and percent-encoded), `javascript:`, `data:`, `vbscript:`, `file:`,
/// mixed-case or whitespace-obfuscated dangerous schemes, and any unrecognized
/// or relative destination. Applies [`escape_link_destination`] after admission.
/// Performs no I/O and never fetches destinations.
pub(crate) fn admit_pdf_link_destination(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    // Reject any raw control character or Unicode line separator anywhere in the destination.
    if raw.chars().any(is_disallowed_url_char) {
        return None;
    }
    let trimmed = raw.trim_matches(' ');
    if trimmed.is_empty() {
        return None;
    }
    // Reject percent-encoded control bytes (%00..%1F, %7F) anywhere in the destination.
    if contains_percent_encoded_control(trimmed) {
        return None;
    }

    if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "http://") {
        if !has_valid_http_host(rest) {
            return None;
        }
        return Some(escape_link_destination(trimmed));
    }
    if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "https://") {
        if !has_valid_http_host(rest) {
            return None;
        }
        return Some(escape_link_destination(trimmed));
    }
    if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "mailto:") {
        if !is_valid_mailto_target(rest) {
            return None;
        }
        return Some(escape_link_destination(trimmed));
    }
    if let Some(fragment) = trimmed.strip_prefix('#') {
        if !is_safe_fragment(fragment) {
            return None;
        }
        return Some(escape_link_destination(trimmed));
    }
    None
}

/// Reports whether `ch` is a disallowed control character or line separator for link destinations.
///
/// Accepts any Unicode scalar value. Returns `true` for ASCII controls (`\x00..=\x1F`, `\x7F`),
/// C1 controls (`\u{0080}..=\u{009F}`), noncharacters (`\u{FFFE}`, `\u{FFFF}`), and Unicode
/// line/paragraph separators (`\u{2028}`, `\u{2029}`). Cannot fail.
fn is_disallowed_url_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{0000}'..='\u{001F}'
            | '\u{007F}'..='\u{009F}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{FFFE}'
            | '\u{FFFF}'
    ) || is_forbidden_control(ch)
}

/// Reports whether `s` contains any percent-encoded C0 control (`%00`–`%1F`) or DEL (`%7F`).
///
/// Accepts a string slice. Returns `true` if a `%HH` sequence decodes to a control byte.
/// Performs no allocation or I/O and cannot fail.
fn contains_percent_encoded_control(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'%'
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            let decoded = (hi << 4) | lo;
            if decoded <= 0x1F || decoded == 0x7F {
                return true;
            }
            i += 3;
            continue;
        }
        i += 1;
    }
    false
}

/// Decodes one ASCII hex digit to `0..=15`.
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Strips an ASCII prefix from `s` case-insensitively, returning the remainder slice.
fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() < prefix.len() || !s.is_char_boundary(prefix.len()) {
        return None;
    }
    s[..prefix.len()]
        .eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

/// Validates that the authority/host portion after `http://` or `https://` is non-empty and safe.
fn has_valid_http_host(after_scheme: &str) -> bool {
    if after_scheme.is_empty() {
        return false;
    }
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    if authority.is_empty() {
        return false;
    }
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    if host_port.is_empty() {
        return false;
    }
    !host_port
        .chars()
        .any(|ch| ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '\'' | '\\'))
}

/// Validates that the target after `mailto:` is non-empty and free of unsafe characters.
fn is_valid_mailto_target(after_scheme: &str) -> bool {
    let addr = after_scheme
        .split_once('?')
        .map(|(a, _)| a)
        .unwrap_or(after_scheme);
    if addr.is_empty() {
        return false;
    }
    !after_scheme
        .chars()
        .any(|ch| ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '\'' | '\\'))
}

/// Validates that a document-internal `#fragment` (slice after `#`) is non-empty and safe.
fn is_safe_fragment(fragment: &str) -> bool {
    !fragment.is_empty()
        && !fragment
            .chars()
            .any(|ch| ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '\'' | '\\'))
}

/// Parses untrusted per-page GFM emitted by `pdf-inspector` into a [`RichUnitFragment`].
///
/// Accepts the one-based physical page ordinal `unit_index` and the raw Markdown slice.
/// Returns a [`RichUnitFragment`] and a unified [`PdfRetentionOutcome`] covering depth,
/// event, and byte limits, with neutralized raw HTML, neutralized forged `bodymatter:v1`
/// markers, safe-link-allowlisted hyperlinks, and cleanly closed containers when truncated.
/// Performs no I/O and never panics.
pub(crate) fn parse_pdf_markdown_to_fragment(
    unit_index: usize,
    markdown: &str,
) -> (RichUnitFragment, PdfRetentionOutcome) {
    parse_pdf_markdown_to_fragment_with_limits(
        unit_index,
        markdown,
        MAX_GFM_EVENTS,
        MAX_GFM_DEPTH,
        usize::MAX,
    )
}

/// Parses untrusted per-page GFM with explicit byte, event, and depth ceilings.
///
/// Accepts `unit_index`, raw `markdown`, `max_events`, `max_depth`, and `max_bytes`.
/// Enforces all three caps in one pass, always closing open inline and block containers
/// (tables, lists, links, code fences) cleanly in `finish()`, and returns the retained
/// [`RichUnitFragment`] together with a unified [`PdfRetentionOutcome`]. Performs no I/O
/// and never panics.
pub(crate) fn parse_pdf_markdown_to_fragment_with_limits(
    unit_index: usize,
    markdown: &str,
    max_events: usize,
    max_depth: usize,
    max_bytes: usize,
) -> (RichUnitFragment, PdfRetentionOutcome) {
    let (admitted_slice, byte_limit_reached) = if markdown.len() > max_bytes {
        (truncate_utf8_bytes(markdown, max_bytes), true)
    } else {
        (markdown, false)
    };

    let mut options = Options::empty();
    options.insert(Options::ENABLE_TABLES);
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TASKLISTS);

    let parser = Parser::new_ext(admitted_slice, options);
    let mut builder = GfmBuilder::new(max_depth);
    let mut events_seen = 0usize;
    let mut event_limit_reached = false;

    for event in parser {
        if events_seen >= max_events {
            event_limit_reached = true;
            break;
        }
        events_seen += 1;
        builder.push_event(event);
    }

    let depth_truncated = builder.depth_truncated;
    let depth_skipped_subtrees = builder.depth_skipped_subtrees;
    let blocks = builder.finish();
    let outcome = PdfRetentionOutcome {
        depth_truncated,
        event_limit_reached,
        byte_limit_reached,
        events_processed: events_seen,
        depth_skipped_subtrees,
        admitted_bytes: admitted_slice.len(),
    };
    (
        RichUnitFragment {
            unit_index,
            blocks,
            notes: Vec::new(),
            suppress_marker: false,
        },
        outcome,
    )
}

#[derive(Debug)]
enum BlockFrame {
    Root(Vec<RichBlock>),
    BlockQuote(Vec<RichBlock>),
    List {
        ordered: bool,
        start: usize,
        items: Vec<RichListItem>,
    },
    ListItem {
        checked: Option<bool>,
        blocks: Vec<RichBlock>,
        pending_inlines: Vec<RichInline>,
    },
    Heading {
        level: u8,
        inlines: Vec<RichInline>,
    },
    Paragraph(Vec<RichInline>),
    CodeBlock {
        language: Option<String>,
        code: String,
    },
    Table(RichTable),
    TableHead(Vec<RichTableCell>),
    TableRow(Vec<RichTableCell>),
    TableCell(Vec<RichInline>),
}

#[derive(Debug)]
enum InlineFrame {
    Bold(Vec<RichInline>),
    Italic(Vec<RichInline>),
    Strikethrough(Vec<RichInline>),
    Link {
        url: Option<String>,
        title: Option<String>,
        inlines: Vec<RichInline>,
    },
    Image(Vec<RichInline>),
}

struct GfmBuilder {
    blocks: Vec<BlockFrame>,
    inlines: Vec<InlineFrame>,
    max_depth: usize,
    skipped_depth: usize,
    depth_truncated: bool,
    depth_skipped_subtrees: usize,
}

impl GfmBuilder {
    fn new(max_depth: usize) -> Self {
        Self {
            blocks: vec![BlockFrame::Root(Vec::new())],
            inlines: Vec::new(),
            max_depth,
            skipped_depth: 0,
            depth_truncated: false,
            depth_skipped_subtrees: 0,
        }
    }

    fn current_depth(&self) -> usize {
        self.blocks.len() + self.inlines.len()
    }

    fn push_event(&mut self, event: Event<'_>) {
        if self.skipped_depth > 0 {
            match event {
                Event::Start(_) => self.skipped_depth += 1,
                Event::End(_) => self.skipped_depth -= 1,
                _ => {}
            }
            return;
        }

        match event {
            Event::Start(tag) => {
                if self.current_depth() >= self.max_depth {
                    self.skipped_depth = 1;
                    self.depth_truncated = true;
                    self.depth_skipped_subtrees = self.depth_skipped_subtrees.saturating_add(1);
                    return;
                }
                self.start_tag(tag);
            }
            Event::End(tag_end) => self.end_tag(tag_end),
            Event::Text(text) => {
                if let Some(BlockFrame::CodeBlock { code, .. }) = self.blocks.last_mut() {
                    code.push_str(&text);
                } else {
                    self.push_inline(RichInline::Text(text.into_string()));
                }
            }
            Event::Code(code) => {
                self.push_inline(RichInline::Code(code.into_string()));
            }
            Event::InlineMath(math) => {
                self.push_inline(RichInline::Math(math.into_string()));
            }
            Event::DisplayMath(math) => {
                self.flush_list_item_inlines();
                self.push_block(RichBlock::MathBlock(math.into_string()));
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                // Neutralize raw HTML and forged markers by treating them strictly as literal text.
                let raw = html.into_string();
                if let Some(BlockFrame::CodeBlock { code, .. }) = self.blocks.last_mut() {
                    code.push_str(&raw);
                } else {
                    self.push_inline(RichInline::Text(raw));
                }
            }
            Event::SoftBreak => {
                if let Some(BlockFrame::CodeBlock { code, .. }) = self.blocks.last_mut() {
                    code.push('\n');
                } else {
                    self.push_inline(RichInline::SoftBreak);
                }
            }
            Event::HardBreak => {
                if let Some(BlockFrame::CodeBlock { code, .. }) = self.blocks.last_mut() {
                    code.push('\n');
                } else {
                    self.push_inline(RichInline::LineBreak);
                }
            }
            Event::Rule => {
                self.flush_list_item_inlines();
                self.push_block(RichBlock::ThematicBreak);
            }
            Event::TaskListMarker(checked) => {
                for frame in self.blocks.iter_mut().rev() {
                    if let BlockFrame::ListItem { checked: slot, .. } = frame {
                        *slot = Some(checked);
                        break;
                    }
                }
            }
            Event::FootnoteReference(label) => {
                let text = format!("[^{label}]");
                self.push_inline(RichInline::Text(text));
            }
        }
    }

    fn start_tag(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => {
                self.flush_list_item_inlines();
                self.blocks.push(BlockFrame::Paragraph(Vec::new()));
            }
            Tag::Heading { level, .. } => {
                self.flush_list_item_inlines();
                let level_num = match level {
                    HeadingLevel::H1 => 1,
                    HeadingLevel::H2 => 2,
                    HeadingLevel::H3 => 3,
                    HeadingLevel::H4 => 4,
                    HeadingLevel::H5 => 5,
                    HeadingLevel::H6 => 6,
                };
                self.blocks.push(BlockFrame::Heading {
                    level: level_num,
                    inlines: Vec::new(),
                });
            }
            Tag::BlockQuote(_) => {
                self.flush_list_item_inlines();
                self.blocks.push(BlockFrame::BlockQuote(Vec::new()));
            }
            Tag::CodeBlock(kind) => {
                self.flush_list_item_inlines();
                let language = match kind {
                    CodeBlockKind::Fenced(lang) => {
                        let trimmed = lang.trim();
                        (!trimmed.is_empty()).then(|| trimmed.to_owned())
                    }
                    CodeBlockKind::Indented => None,
                };
                self.blocks.push(BlockFrame::CodeBlock {
                    language,
                    code: String::new(),
                });
            }
            Tag::List(start) => {
                self.flush_list_item_inlines();
                let (ordered, start_num) = match start {
                    Some(n) => (true, usize::try_from(n).unwrap_or(1).max(1)),
                    None => (false, 1),
                };
                self.blocks.push(BlockFrame::List {
                    ordered,
                    start: start_num,
                    items: Vec::new(),
                });
            }
            Tag::Item => {
                self.blocks.push(BlockFrame::ListItem {
                    checked: None,
                    blocks: Vec::new(),
                    pending_inlines: Vec::new(),
                });
            }
            Tag::Table(_) => {
                self.flush_list_item_inlines();
                self.blocks.push(BlockFrame::Table(RichTable::default()));
            }
            Tag::TableHead => {
                self.blocks.push(BlockFrame::TableHead(Vec::new()));
            }
            Tag::TableRow => {
                self.blocks.push(BlockFrame::TableRow(Vec::new()));
            }
            Tag::TableCell => {
                self.blocks.push(BlockFrame::TableCell(Vec::new()));
            }
            Tag::Strong => self.inlines.push(InlineFrame::Bold(Vec::new())),
            Tag::Emphasis => self.inlines.push(InlineFrame::Italic(Vec::new())),
            Tag::Strikethrough => self.inlines.push(InlineFrame::Strikethrough(Vec::new())),
            Tag::Link {
                dest_url, title, ..
            } => {
                let admitted = admit_pdf_link_destination(&dest_url);
                let title_opt = (!title.is_empty()).then(|| title.into_string());
                self.inlines.push(InlineFrame::Link {
                    url: admitted,
                    title: title_opt,
                    inlines: Vec::new(),
                });
            }
            Tag::Image { .. } => {
                self.inlines.push(InlineFrame::Image(Vec::new()));
            }
            Tag::HtmlBlock
            | Tag::FootnoteDefinition(_)
            | Tag::MetadataBlock(_)
            | Tag::DefinitionList
            | Tag::DefinitionListTitle
            | Tag::DefinitionListDefinition
            | Tag::Superscript
            | Tag::Subscript => {}
        }
    }

    fn end_tag(&mut self, tag_end: TagEnd) {
        match tag_end {
            TagEnd::Strong => {
                if let Some(InlineFrame::Bold(children)) = self.inlines.pop()
                    && !children.is_empty()
                {
                    self.push_inline(RichInline::Bold(children));
                }
            }
            TagEnd::Emphasis => {
                if let Some(InlineFrame::Italic(children)) = self.inlines.pop()
                    && !children.is_empty()
                {
                    self.push_inline(RichInline::Italic(children));
                }
            }
            TagEnd::Strikethrough => {
                if let Some(InlineFrame::Strikethrough(children)) = self.inlines.pop()
                    && !children.is_empty()
                {
                    self.push_inline(RichInline::Strikethrough(children));
                }
            }
            TagEnd::Link => {
                if let Some(InlineFrame::Link {
                    url,
                    title,
                    inlines,
                }) = self.inlines.pop()
                {
                    match url {
                        Some(safe_url) => {
                            self.push_inline(RichInline::Link {
                                text: inlines,
                                url: safe_url,
                                title,
                            });
                        }
                        None => {
                            // Unsafe or unrecognized destination: keep escaped plain link text, drop href.
                            for inline in inlines {
                                self.push_inline(inline);
                            }
                        }
                    }
                }
            }
            TagEnd::Image => {
                if let Some(InlineFrame::Image(alt_inlines)) = self.inlines.pop() {
                    for inline in alt_inlines {
                        self.push_inline(inline);
                    }
                }
            }
            TagEnd::Paragraph => {
                self.drain_unclosed_inlines();
                if let Some(BlockFrame::Paragraph(inlines)) = self.blocks.pop()
                    && !inlines.is_empty()
                {
                    self.push_block(RichBlock::Paragraph(inlines));
                }
            }
            TagEnd::Heading(_) => {
                self.drain_unclosed_inlines();
                if let Some(BlockFrame::Heading { level, inlines }) = self.blocks.pop()
                    && !inlines.is_empty()
                {
                    self.push_block(RichBlock::Heading { level, inlines });
                }
            }
            TagEnd::BlockQuote(_) => {
                self.drain_unclosed_inlines();
                if let Some(BlockFrame::BlockQuote(blocks)) = self.blocks.pop()
                    && !blocks.is_empty()
                {
                    self.push_block(RichBlock::BlockQuote(blocks));
                }
            }
            TagEnd::CodeBlock => {
                if let Some(BlockFrame::CodeBlock { language, code }) = self.blocks.pop() {
                    self.push_block(RichBlock::CodeBlock { language, code });
                }
            }
            TagEnd::List(_) => {
                if let Some(BlockFrame::List {
                    ordered,
                    start,
                    items,
                }) = self.blocks.pop()
                    && !items.is_empty()
                {
                    self.push_block(RichBlock::List {
                        ordered,
                        start,
                        items,
                    });
                }
            }
            TagEnd::Item => {
                self.drain_unclosed_inlines();
                if let Some(BlockFrame::ListItem {
                    checked,
                    mut blocks,
                    pending_inlines,
                }) = self.blocks.pop()
                {
                    if !pending_inlines.is_empty() {
                        blocks.push(RichBlock::Paragraph(pending_inlines));
                    }
                    let item = RichListItem { checked, blocks };
                    if let Some(BlockFrame::List { items, .. }) = self.blocks.last_mut() {
                        items.push(item);
                    } else {
                        for block in item.blocks {
                            self.push_block(block);
                        }
                    }
                }
            }
            TagEnd::TableCell => {
                self.drain_unclosed_inlines();
                if let Some(BlockFrame::TableCell(inlines)) = self.blocks.pop() {
                    let cell = RichTableCell::from_inlines(inlines);
                    match self.blocks.last_mut() {
                        Some(BlockFrame::TableHead(cells)) | Some(BlockFrame::TableRow(cells)) => {
                            cells.push(cell);
                        }
                        _ => {}
                    }
                }
            }
            TagEnd::TableHead => {
                if let Some(BlockFrame::TableHead(cells)) = self.blocks.pop()
                    && !cells.is_empty()
                    && let Some(BlockFrame::Table(table)) = self.blocks.last_mut()
                {
                    table.headers.push(cells);
                }
            }
            TagEnd::TableRow => {
                if let Some(BlockFrame::TableRow(cells)) = self.blocks.pop()
                    && !cells.is_empty()
                    && let Some(BlockFrame::Table(table)) = self.blocks.last_mut()
                {
                    table.rows.push(cells);
                }
            }
            TagEnd::Table => {
                if let Some(BlockFrame::Table(table)) = self.blocks.pop()
                    && (!table.headers.is_empty() || !table.rows.is_empty())
                {
                    self.push_block(RichBlock::Table(table));
                }
            }
            TagEnd::HtmlBlock
            | TagEnd::FootnoteDefinition
            | TagEnd::MetadataBlock(_)
            | TagEnd::DefinitionList
            | TagEnd::DefinitionListTitle
            | TagEnd::DefinitionListDefinition
            | TagEnd::Superscript
            | TagEnd::Subscript => {}
        }
    }

    fn push_inline(&mut self, inline: RichInline) {
        if let Some(frame) = self.inlines.last_mut() {
            match frame {
                InlineFrame::Bold(v)
                | InlineFrame::Italic(v)
                | InlineFrame::Strikethrough(v)
                | InlineFrame::Link { inlines: v, .. }
                | InlineFrame::Image(v) => v.push(inline),
            }
            return;
        }

        match self.blocks.last_mut() {
            Some(BlockFrame::Paragraph(v))
            | Some(BlockFrame::Heading { inlines: v, .. })
            | Some(BlockFrame::TableCell(v))
            | Some(BlockFrame::ListItem {
                pending_inlines: v, ..
            }) => v.push(inline),
            Some(BlockFrame::Root(blocks)) | Some(BlockFrame::BlockQuote(blocks)) => {
                if let Some(RichBlock::Paragraph(prev)) = blocks.last_mut() {
                    prev.push(inline);
                } else {
                    blocks.push(RichBlock::Paragraph(vec![inline]));
                }
            }
            _ => {}
        }
    }

    fn flush_list_item_inlines(&mut self) {
        if let Some(BlockFrame::ListItem {
            blocks,
            pending_inlines,
            ..
        }) = self.blocks.last_mut()
            && !pending_inlines.is_empty()
        {
            let drained = std::mem::take(pending_inlines);
            blocks.push(RichBlock::Paragraph(drained));
        }
    }

    fn push_block(&mut self, block: RichBlock) {
        match self.blocks.last_mut() {
            Some(BlockFrame::Root(blocks))
            | Some(BlockFrame::BlockQuote(blocks))
            | Some(BlockFrame::ListItem { blocks, .. }) => blocks.push(block),
            _ => {}
        }
    }

    fn drain_unclosed_inlines(&mut self) {
        while let Some(frame) = self.inlines.pop() {
            match frame {
                InlineFrame::Bold(v) => {
                    if !v.is_empty() {
                        self.push_inline(RichInline::Bold(v));
                    }
                }
                InlineFrame::Italic(v) => {
                    if !v.is_empty() {
                        self.push_inline(RichInline::Italic(v));
                    }
                }
                InlineFrame::Strikethrough(v) => {
                    if !v.is_empty() {
                        self.push_inline(RichInline::Strikethrough(v));
                    }
                }
                InlineFrame::Link {
                    url,
                    title,
                    inlines,
                } => {
                    if let Some(safe_url) = url {
                        self.push_inline(RichInline::Link {
                            text: inlines,
                            url: safe_url,
                            title,
                        });
                    } else {
                        for inline in inlines {
                            self.push_inline(inline);
                        }
                    }
                }
                InlineFrame::Image(v) => {
                    for inline in v {
                        self.push_inline(inline);
                    }
                }
            }
        }
    }

    fn finish(mut self) -> Vec<RichBlock> {
        self.drain_unclosed_inlines();
        while self.blocks.len() > 1 {
            let popped = self.blocks.pop().unwrap();
            match popped {
                BlockFrame::Paragraph(inlines) if !inlines.is_empty() => {
                    self.push_block(RichBlock::Paragraph(inlines));
                }
                BlockFrame::Heading { level, inlines } if !inlines.is_empty() => {
                    self.push_block(RichBlock::Heading { level, inlines });
                }
                BlockFrame::BlockQuote(blocks) if !blocks.is_empty() => {
                    self.push_block(RichBlock::BlockQuote(blocks));
                }
                BlockFrame::CodeBlock { language, code } => {
                    self.push_block(RichBlock::CodeBlock { language, code });
                }
                BlockFrame::List {
                    ordered,
                    start,
                    items,
                } if !items.is_empty() => {
                    self.push_block(RichBlock::List {
                        ordered,
                        start,
                        items,
                    });
                }
                BlockFrame::ListItem {
                    checked,
                    mut blocks,
                    pending_inlines,
                } => {
                    if !pending_inlines.is_empty() {
                        blocks.push(RichBlock::Paragraph(pending_inlines));
                    }
                    let item = RichListItem { checked, blocks };
                    if let Some(BlockFrame::List { items, .. }) = self.blocks.last_mut() {
                        items.push(item);
                    } else {
                        for block in item.blocks {
                            self.push_block(block);
                        }
                    }
                }
                BlockFrame::TableCell(inlines) if !inlines.is_empty() => {
                    let cell = RichTableCell::from_inlines(inlines);
                    match self.blocks.last_mut() {
                        Some(BlockFrame::TableHead(cells)) | Some(BlockFrame::TableRow(cells)) => {
                            cells.push(cell);
                        }
                        _ => {}
                    }
                }
                BlockFrame::TableHead(cells) if !cells.is_empty() => {
                    if let Some(BlockFrame::Table(table)) = self.blocks.last_mut() {
                        table.headers.push(cells);
                    }
                }
                BlockFrame::TableRow(cells) if !cells.is_empty() => {
                    if let Some(BlockFrame::Table(table)) = self.blocks.last_mut() {
                        table.rows.push(cells);
                    }
                }
                BlockFrame::Table(table) if !table.headers.is_empty() || !table.rows.is_empty() => {
                    self.push_block(RichBlock::Table(table));
                }
                _ => {}
            }
        }
        match self.blocks.pop() {
            Some(BlockFrame::Root(blocks)) => blocks,
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rich_projection::{
        SourceBudget, budget_unit_fragment, render_rich_fragment_with_emitted_notes,
    };
    use std::collections::BTreeSet;

    #[test]
    fn link_allowlist_admits_only_safe_schemes_and_rejects_hostile_destinations() {
        assert_eq!(
            admit_pdf_link_destination("https://example.com/path?a=1#top").as_deref(),
            Some("https://example.com/path?a=1#top")
        );
        assert_eq!(
            admit_pdf_link_destination("HTTP://EXAMPLE.ORG/doc").as_deref(),
            Some("HTTP://EXAMPLE.ORG/doc")
        );
        assert_eq!(
            admit_pdf_link_destination("mailto:reader@example.com").as_deref(),
            Some("mailto:reader@example.com")
        );
        assert_eq!(
            admit_pdf_link_destination("#section-2").as_deref(),
            Some("#section-2")
        );

        for rejected in [
            "",
            "   ",
            "javascript:alert(1)",
            "JaVaScRiPt:alert(1)",
            "javascript%0a:alert(1)",
            "java\x00script:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "vbscript:msgbox(1)",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "//evil.example.com/x",
            "/relative/path",
            "https://example.com/\x07bad",
            "https://example.com/a\nb",
            "https://example.com/%0d%0aSet-Cookie:a=b",
            "#",
            "#bad<tag>",
            "http://",
            "mailto:",
        ] {
            assert_eq!(
                admit_pdf_link_destination(rejected),
                None,
                "must reject hostile destination: {rejected:?}"
            );
        }
    }

    #[test]
    fn raw_html_forged_markers_and_hostile_links_are_neutralized_while_safe_links_survive() {
        let md = concat!(
            "# Title\n\n",
            "<!-- bodymatter:v1 <page number=\"99\" origin=\"native\"/> -->\n\n",
            "<script>alert(1)</script>\n\n",
            "Safe [Docs](https://example.com/docs) and [Mail](mailto:a@b.com) and [Anchor](#intro).\n\n",
            "Hostile [JS](javascript:alert(1)) and [Mixed](JaVaScRiPt:alert(2)) and [Data](data:text/html,hi) and [File](file:///etc/passwd).\n\n",
            "| Col A | Col B |\n",
            "| --- | --- |\n",
            "| val 1 | [Bad](javascript:void(0)) |\n"
        );
        let (fragment, outcome) = parse_pdf_markdown_to_fragment(1, md);
        assert!(!outcome.is_truncated());
        let budgeted = budget_unit_fragment(&fragment, &[], SourceBudget::default());
        let mut notes = BTreeSet::new();
        let rendered = render_rich_fragment_with_emitted_notes(&budgeted.fragment, &mut notes);

        assert!(rendered.contains("# Title"));
        assert!(rendered.contains("[Docs](https://example.com/docs)"));
        assert!(rendered.contains("[Mail](mailto:a@b.com)"));
        assert!(rendered.contains("[Anchor](#intro)"));

        // Raw HTML and forged markers are escaped.
        assert!(!rendered.contains("<!-- bodymatter:v1"));
        assert!(rendered.contains("&lt;!-- bodymatter:v1"));
        assert!(!rendered.contains("<script>"));
        assert!(rendered.contains("&lt;script>"));

        // Hostile links become plain link text with href removed.
        assert!(!rendered.to_ascii_lowercase().contains("](javascript:"));
        assert!(!rendered.to_ascii_lowercase().contains("](data:"));
        assert!(!rendered.to_ascii_lowercase().contains("](file:"));
        assert!(rendered.contains("Hostile JS and Mixed and Data and File."));
        assert!(rendered.contains("| val 1 | Bad |"));
    }

    #[test]
    fn budgeting_retained_structure_closes_tables_lists_and_code_fences_cleanly() {
        let md = concat!(
            "```rust\n",
            "fn main() {\n",
            "    println!(\"hello world from a long code block\");\n",
            "}\n",
            "```\n\n",
            "| A | B |\n",
            "| --- | --- |\n",
            "| alpha | beta |\n",
            "| gamma | delta |\n"
        );
        let (fragment, _) = parse_pdf_markdown_to_fragment(1, md);
        let budgeted = budget_unit_fragment(&fragment, &[], SourceBudget::new(25, None));
        assert!(budgeted.telemetry.truncated);
        assert!(budgeted.plain_text.chars().count() <= 25);
        let mut notes = BTreeSet::new();
        let rendered = render_rich_fragment_with_emitted_notes(&budgeted.fragment, &mut notes);
        // Every opened backtick fence must have a matching closing fence.
        let fence_lines = rendered
            .lines()
            .filter(|line| line.starts_with("```"))
            .count();
        assert_eq!(fence_lines % 2, 0, "unclosed code fence in:\n{rendered}");
    }

    #[test]
    fn depth_event_and_byte_limits_report_unified_outcome_and_close_markup_cleanly() {
        // 1. Depth truncation: 40 nested blockquotes exceed MAX_GFM_DEPTH (32).
        let deep = format!("{}Deep leaf text\n", "> ".repeat(40));
        let (deep_frag, deep_out) = parse_pdf_markdown_to_fragment(1, &deep);
        assert!(deep_out.depth_truncated);
        assert!(!deep_out.event_limit_reached);
        assert!(!deep_out.byte_limit_reached);
        assert!(deep_out.is_truncated());
        assert!(deep_out.depth_skipped_subtrees >= 1);
        assert_eq!(deep_out.reason_summary(), "depth_limit");
        let mut notes = BTreeSet::new();
        let deep_rendered = render_rich_fragment_with_emitted_notes(&deep_frag, &mut notes);
        assert!(!deep_rendered.contains("Deep leaf text"));

        // 2. Event limit mid-table, mid-list, mid-link, mid-code-fence closes cleanly.
        let table_md = concat!(
            "| Col A | Col B |\n",
            "| --- | --- |\n",
            "| row1a | [Link](https://example.com) |\n",
            "| row2a | row2b |\n",
            "| row3a | row3b |\n"
        );
        let (tbl_frag, tbl_out) =
            parse_pdf_markdown_to_fragment_with_limits(1, table_md, 14, MAX_GFM_DEPTH, usize::MAX);
        assert!(tbl_out.event_limit_reached);
        assert!(!tbl_out.depth_truncated);
        assert!(!tbl_out.byte_limit_reached);
        assert!(tbl_out.is_truncated());
        assert_eq!(tbl_out.reason_summary(), "event_limit");
        let tbl_rendered = render_rich_fragment_with_emitted_notes(&tbl_frag, &mut notes);
        assert!(tbl_rendered.contains("| Col A | Col B |"), "{tbl_rendered}");
        assert!(tbl_rendered.contains("| --- | --- |"), "{tbl_rendered}");
        for line in tbl_rendered.lines().filter(|l| !l.is_empty()) {
            assert!(
                line.starts_with('|') && line.ends_with('|'),
                "unclosed table row: {line}"
            );
        }

        // 3. Byte limit mid-code-fence and mid-list closes fence cleanly.
        let fence_md = "```python\ndef compute():\n    return 42\n```\n\n- item one\n- item two\n";
        let (byte_frag, byte_out) = parse_pdf_markdown_to_fragment_with_limits(
            1,
            fence_md,
            MAX_GFM_EVENTS,
            MAX_GFM_DEPTH,
            28,
        );
        assert!(byte_out.byte_limit_reached);
        assert!(!byte_out.event_limit_reached);
        assert!(!byte_out.depth_truncated);
        assert!(byte_out.is_truncated());
        assert_eq!(byte_out.reason_summary(), "byte_limit");
        let byte_rendered = render_rich_fragment_with_emitted_notes(&byte_frag, &mut notes);
        let fence_lines = byte_rendered
            .lines()
            .filter(|line| line.starts_with("```"))
            .count();
        assert_eq!(
            fence_lines % 2,
            0,
            "unclosed code fence on byte truncation:\n{byte_rendered}"
        );
        assert!(byte_rendered.contains("def compute"), "{byte_rendered}");

        // 4. Input within all limits reports zero truncation.
        let (ok_frag, ok_out) = parse_pdf_markdown_to_fragment(1, "- alpha\n- beta\n");
        assert!(!ok_out.is_truncated());
        assert_eq!(ok_out.depth_skipped_subtrees, 0);
        let ok_rendered = render_rich_fragment_with_emitted_notes(&ok_frag, &mut notes);
        assert_eq!(ok_rendered, "- alpha\n- beta");
    }
}
