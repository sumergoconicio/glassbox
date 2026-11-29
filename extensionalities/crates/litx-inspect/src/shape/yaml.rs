//! Module: glassbox-inspect streaming YAML 1.2 multi-document shape profiler.
//! File: shape/yaml.rs.
//! Responsibility: Stream YAML 1.2 event streams into bounded zero-content Tree or MultiDoc ShapeProfiles with billion-laughs alias protection.

#![allow(dead_code)] // Wired into metadata.rs in Wave 3 (1.3.1).

use crate::shape::ast::{
    AstBudget, CanonicalType, CapHit, NodeAcc, Reservoir64, ShapeNode, ShapeProfile, ShapeResult,
    finalize, merge_node, shape_warning,
};
use crate::shape::io::{
    BoundedReader, STREAM_SCAN_CAP_BYTES, is_scan_cap_error, open_regular_readonly,
};
use saphyr_parser::{Event, Parser, ScalarStyle, Tag};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{self, BufReader, Read};
use std::path::Path;
use std::rc::Rc;

/// Maximum distinct YAML anchor declarations permitted across a YAML stream.
pub(crate) const MAX_YAML_ANCHORS: usize = 1_024;
/// Maximum UTF-8 byte length permitted for a single YAML `&anchor` or `*alias` name.
///
/// Enforced incrementally in [`Utf8CharStream`] before `saphyr_parser::Scanner::scan_anchor`
/// can allocate a multi-megabyte token. Combined with [`MAX_YAML_ANCHORS`], this bounds
/// `saphyr_parser`'s internal anchor table to `<= 4 MiB` worst case without false-triggering
/// on benign prose or URLs.
pub(crate) const MAX_YAML_ANCHOR_NAME_BYTES: usize = 4_096;
/// Maximum cumulative logical alias expansions permitted across a YAML stream.
pub(crate) const MAX_ALIAS_EXPANSIONS: usize = 4_096;
/// Maximum distinct document shapes retained in a [`ShapeProfile::MultiDoc`] profile.
pub(crate) const MAX_MULTI_DOCS: usize = 64;
/// Internal UTF-8 chunk size for streaming reads into `saphyr_parser`.
const STREAM_CHUNK_BYTES: usize = 8_192;
/// Placeholder field name when a YAML mapping uses an alias as a key (never retains payload).
const ALIAS_KEY_PLACEHOLDER: &str = "<alias>";
/// Placeholder field name when a YAML mapping uses a sequence or mapping as a complex key.
const COMPLEX_KEY_PLACEHOLDER: &str = "<complex_key>";

/// Structured output returned by the YAML 1.2 shape profiler.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct YamlShapeOutput {
    pub(crate) shape: ShapeResult,
    pub(crate) document_count: u64,
    pub(crate) total_scalars: u64,
}

/// Profiles a YAML file on disk into a zero-content [`ShapeProfile::Tree`] or [`ShapeProfile::MultiDoc`].
///
/// Accepts a regular file path. Opens the file read-only without following
/// symlinks via [`open_regular_readonly`] and streams up to
/// [`STREAM_SCAN_CAP_BYTES`] (256 MiB) through [`profile_yaml_reader`].
/// Returns [`YamlShapeOutput`] or a content-free error on I/O, UTF-8, or
/// malformed YAML failures.
pub(crate) fn profile_yaml(path: &Path) -> Result<YamlShapeOutput, Box<dyn std::error::Error>> {
    let (file, _len) = open_regular_readonly(path)?;
    profile_yaml_reader(file, STREAM_SCAN_CAP_BYTES)
}

/// Profiles a YAML 1.2 stream from any [`Read`] source under an explicit byte scan cap.
///
/// Accepts an arbitrary reader `R` and `scan_cap` in bytes. Streams UTF-8
/// characters incrementally through `BufReader<BoundedReader<R>>` into
/// `saphyr_parser::Parser` without buffering the whole input or retaining scalar
/// payload values. Enforces `MAX_YAML_ANCHORS`, `MAX_ALIAS_EXPANSIONS`
/// (weighted against exponential billion-laughs bombs), `MAX_MULTI_DOCS`,
/// `MAX_DEPTH`, and [`AstBudget`] node/key-byte caps. Emits [`ShapeProfile::Tree`]
/// for a single document and [`ShapeProfile::MultiDoc`] when `document_count > 1`.
pub(crate) fn profile_yaml_reader<R: Read>(
    reader: R,
    scan_cap: u64,
) -> Result<YamlShapeOutput, Box<dyn std::error::Error>> {
    let stream_error = Rc::new(RefCell::new(None));
    let char_stream = Utf8CharStream::new(reader, scan_cap, Rc::clone(&stream_error));
    let mut parser = Parser::new_from_iter(char_stream);
    let mut state = YamlProfilerState::new();

    while !state.halted {
        match parser.next_event() {
            Some(Ok((event, _span))) => {
                if matches!(
                    *stream_error.borrow(),
                    Some(StreamReadError::AnchorNameCapExceeded)
                ) {
                    stream_error.borrow_mut().take();
                    state.record_anchor_name_cap();
                    break;
                }
                state.handle_event(event);
            }
            Some(Err(scan_err)) => {
                if let Some(io_err) = stream_error.borrow_mut().take() {
                    apply_stream_error(io_err, &mut state)?;
                    break;
                }
                let marker = scan_err.marker();
                return Err(format!(
                    "malformed YAML near line {}, column {}",
                    marker.line(),
                    marker.col()
                )
                .into());
            }
            None => break,
        }
    }

    // Re-check stream error even after normal StreamEnd (for example EOF caused by cap hit).
    if let Some(io_err) = stream_error.borrow_mut().take() {
        apply_stream_error(io_err, &mut state)?;
    }

    Ok(state.finish())
}

/// Applies a deferred [`StreamReadError`] recorded by [`Utf8CharStream`].
///
/// Accepts the recorded stream error and mutable profiler state. Converts cap
/// hits (`ScanCapExceeded`, `AnchorNameCapExceeded`) into graceful truncation
/// and returns content-free errors for UTF-8 or I/O failures.
fn apply_stream_error(
    err: StreamReadError,
    state: &mut YamlProfilerState,
) -> Result<(), Box<dyn std::error::Error>> {
    match err {
        StreamReadError::ScanCapExceeded => {
            state.record_scan_cap();
            Ok(())
        }
        StreamReadError::AnchorNameCapExceeded => {
            state.record_anchor_name_cap();
            Ok(())
        }
        StreamReadError::InvalidUtf8 => Err("invalid UTF-8 in YAML stream".into()),
        StreamReadError::Io(io_err) => Err(format!("YAML read error: {io_err}").into()),
    }
}

/// Internal read-error classification captured by [`Utf8CharStream`].
#[derive(Debug)]
enum StreamReadError {
    ScanCapExceeded,
    AnchorNameCapExceeded,
    InvalidUtf8,
    Io(io::Error),
}

/// Returns `true` when `ch` is a valid YAML 1.2 anchor/alias name character (matching `saphyr_parser`).
///
/// Accepts a decoded Unicode scalar value. Matches every non-space,
/// non-break, non-BOM, non-flow character accepted by `Scanner::scan_anchor`.
/// Cannot fail.
fn is_yaml_anchor_char(ch: char) -> bool {
    !matches!(
        ch,
        '\0' | '\r' | '\n' | '\u{FEFF}' | ' ' | '\t' | ',' | '[' | ']' | '{' | '}'
    )
}

/// Pending single-character YAML indicator awaiting a following whitespace or break check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingIndicator {
    None,
    Colon,
    BlockSeqOrKey,
}

/// Progress tracking for column-0 YAML document markers (`---` and `...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DocMarkerProgress {
    None,
    Dashes(u8),
    Dots(u8),
}

/// Lexical context maintained across `Normal` YAML scanning with zero heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NormalCtx {
    flow_depth: usize,
    at_line_start: bool,
    line_indent: usize,
    node_start: bool,
    prev_ws_or_line_start: bool,
    pending_indicator: PendingIndicator,
    doc_marker: DocMarkerProgress,
    has_indicator_on_line: bool,
    just_closed_json_like: bool,
    pending_block_parent_indent: Option<usize>,
}

impl NormalCtx {
    /// Creates a fresh [`NormalCtx`] positioned at the start of a YAML stream or line.
    ///
    /// Accepts no parameters. Returns a context with `at_line_start = true` and
    /// `node_start = true` at indent `0`. Cannot fail.
    const fn new() -> Self {
        Self {
            flow_depth: 0,
            at_line_start: true,
            line_indent: 0,
            node_start: true,
            prev_ws_or_line_start: true,
            pending_indicator: PendingIndicator::None,
            doc_marker: DocMarkerProgress::None,
            has_indicator_on_line: false,
            just_closed_json_like: false,
            pending_block_parent_indent: None,
        }
    }

    /// Creates a [`NormalCtx`] after exiting a block scalar on a dedented line at `cur_indent`.
    ///
    /// Accepts `cur_indent`, the count of leading spaces already consumed on the current line.
    /// Returns a context positioned before the first non-space character on that line. Cannot fail.
    const fn from_block_scalar_exit(cur_indent: usize) -> Self {
        Self {
            flow_depth: 0,
            at_line_start: true,
            line_indent: cur_indent,
            node_start: true,
            prev_ws_or_line_start: true,
            pending_indicator: PendingIndicator::None,
            doc_marker: DocMarkerProgress::None,
            has_indicator_on_line: false,
            just_closed_json_like: false,
            pending_block_parent_indent: None,
        }
    }

    /// Resets per-line lexical flags upon observing `\n` or `\r`.
    ///
    /// Accepts `&mut self`. Preserves `flow_depth` and remembers any open block
    /// mapping/sequence parent indent when a line ends ready for a block value.
    /// Cannot fail.
    fn on_newline(&mut self) {
        if self.flow_depth == 0 {
            if self.at_line_start {
                // Blank line: keep any pending block parent indent from a prior `key:\n`.
            } else if (self.has_indicator_on_line && self.node_start)
                || self.pending_indicator != PendingIndicator::None
            {
                self.pending_block_parent_indent = Some(self.line_indent);
            } else {
                self.pending_block_parent_indent = None;
            }
        } else {
            self.pending_block_parent_indent = None;
        }
        self.at_line_start = true;
        self.line_indent = 0;
        self.node_start = true;
        self.prev_ws_or_line_start = true;
        self.pending_indicator = PendingIndicator::None;
        self.doc_marker = DocMarkerProgress::None;
        self.has_indicator_on_line = false;
        self.just_closed_json_like = false;
    }

    /// Computes the enclosing block indentation baseline for a `|` or `>` block scalar.
    ///
    /// Accepts `&self`. Returns `line_indent` when a mapping/sequence indicator appeared
    /// on the current line, the remembered prior-line indicator indent when starting on a
    /// new line after `key:`, or `line_indent - 1` (`-1` at column 0 for root-level scalars).
    /// Cannot fail.
    fn block_scalar_parent_indent(&self) -> isize {
        if self.has_indicator_on_line {
            self.line_indent as isize
        } else if let Some(parent) = self.pending_block_parent_indent {
            parent as isize
        } else {
            (self.line_indent as isize).saturating_sub(1)
        }
    }
}

/// State tracked while scanning a YAML 1.2 block scalar header (`|` or `>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockHeaderState {
    parent_indent: isize,
    explicit_indent: Option<usize>,
    saw_chomping: bool,
    prev_was_ws: bool,
    in_comment: bool,
}

impl BlockHeaderState {
    /// Creates a fresh block scalar header state anchored at `parent_indent`.
    ///
    /// Accepts `parent_indent` (`-1` for root-level block scalars or `>= 0` for
    /// indented block entries). Returns a [`BlockHeaderState`]. Cannot fail.
    const fn new(parent_indent: isize) -> Self {
        Self {
            parent_indent,
            explicit_indent: None,
            saw_chomping: false,
            prev_was_ws: false,
            in_comment: false,
        }
    }

    /// Converts a completed block scalar header into its [`BlockBodyState`].
    ///
    /// Accepts `self`. Resolves any explicit indentation digit `1..=9` relative to
    /// `max(parent_indent, 0)`. Returns a [`BlockBodyState`] at column 0. Cannot fail.
    fn into_body(self) -> BlockBodyState {
        let base_indent = self.parent_indent.max(0) as usize;
        let min_indent = self
            .explicit_indent
            .map(|digit| base_indent.saturating_add(digit));
        BlockBodyState {
            parent_indent: self.parent_indent,
            min_indent,
            at_line_start: true,
            cur_indent: 0,
            doc_marker: DocMarkerProgress::None,
        }
    }
}

/// State tracked while skipping literal content lines inside a YAML 1.2 block scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockBodyState {
    parent_indent: isize,
    min_indent: Option<usize>,
    at_line_start: bool,
    cur_indent: usize,
    doc_marker: DocMarkerProgress,
}

/// Zero-allocation, O(1)-per-char YAML 1.2 context-aware lexical guard for `&anchor` / `*alias` lengths.
///
/// Tracks quotes, comments, block scalars, node tags, flow nesting, and YAML 1.2
/// node-start positions so `&` and `*` enter `InAnchorName` only at genuine anchor/alias
/// token positions without false-triggering on quoted strings, block scalars, comments,
/// URLs, or plain-scalar interiors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnchorNameGuard {
    /// Normal YAML token stream outside quotes, comments, block scalars, tags, and anchors.
    Normal(NormalCtx),
    /// Inside a `#` comment (or column-0 `%` directive) until `\n` or `\r`.
    Comment(NormalCtx),
    /// Inside a double-quoted scalar `"..."` with backslash escape tracking.
    DoubleQuoted { ctx: NormalCtx, escaped: bool },
    /// Inside a single-quoted scalar `'...'` with `''` doubled-quote escape tracking.
    SingleQuoted { ctx: NormalCtx, pending_quote: bool },
    /// Inside a block scalar header (`|` / `>` with optional chomping, indent digit, and comment).
    BlockScalarHeader(BlockHeaderState),
    /// Inside literal block scalar content lines until dedent or column-0 document marker.
    BlockScalarBody(BlockBodyState),
    /// Inside a YAML `!tag` or verbatim `!<...>` node property.
    InTag {
        ctx: NormalCtx,
        verbatim: bool,
        saw_first: bool,
    },
    /// Counting UTF-8 bytes of a genuine YAML `&anchor` or `*alias` name.
    InAnchorName {
        ctx: NormalCtx,
        is_alias: bool,
        bytes: usize,
    },
}

impl AnchorNameGuard {
    /// Creates a fresh guard positioned at the start of a YAML 1.2 stream.
    ///
    /// Accepts no parameters. Treats start-of-stream as `node_start = true` so a
    /// leading `&anchor` or `*alias` is guarded immediately. Cannot fail.
    const fn new() -> Self {
        Self::Normal(NormalCtx::new())
    }

    /// Advances the guard by one decoded `char`, returning `false` if `MAX_YAML_ANCHOR_NAME_BYTES` is exceeded.
    ///
    /// Accepts `&mut self` and the next UTF-8 `char`. Performs strictly O(1) work with zero heap allocation.
    fn observe(&mut self, ch: char) -> bool {
        match *self {
            Self::Normal(ctx) => self.observe_normal(ctx, ch),
            Self::Comment(mut ctx) => {
                if matches!(ch, '\n' | '\r') {
                    ctx.on_newline();
                    *self = Self::Normal(ctx);
                }
                true
            }
            Self::DoubleQuoted { mut ctx, escaped } => {
                if escaped {
                    *self = Self::DoubleQuoted {
                        ctx,
                        escaped: false,
                    };
                } else if ch == '\\' {
                    *self = Self::DoubleQuoted { ctx, escaped: true };
                } else if ch == '"' {
                    ctx.at_line_start = false;
                    ctx.node_start = false;
                    ctx.prev_ws_or_line_start = false;
                    ctx.just_closed_json_like = true;
                    ctx.pending_indicator = PendingIndicator::None;
                    ctx.doc_marker = DocMarkerProgress::None;
                    ctx.pending_block_parent_indent = None;
                    *self = Self::Normal(ctx);
                }
                true
            }
            Self::SingleQuoted {
                mut ctx,
                pending_quote,
            } => {
                if ch == '\'' {
                    *self = Self::SingleQuoted {
                        ctx,
                        pending_quote: !pending_quote,
                    };
                    true
                } else if pending_quote {
                    ctx.at_line_start = false;
                    ctx.node_start = false;
                    ctx.prev_ws_or_line_start = false;
                    ctx.just_closed_json_like = true;
                    ctx.pending_indicator = PendingIndicator::None;
                    ctx.doc_marker = DocMarkerProgress::None;
                    ctx.pending_block_parent_indent = None;
                    self.observe_normal(ctx, ch)
                } else {
                    true
                }
            }
            Self::BlockScalarHeader(hdr) => self.observe_block_header(hdr, ch),
            Self::BlockScalarBody(body) => self.observe_block_body(body, ch),
            Self::InTag {
                mut ctx,
                verbatim,
                saw_first,
            } => {
                if verbatim {
                    if ch == '>' {
                        ctx.node_start = true;
                        ctx.prev_ws_or_line_start = false;
                        ctx.just_closed_json_like = false;
                        *self = Self::Normal(ctx);
                        true
                    } else if matches!(ch, '\n' | '\r') {
                        ctx.node_start = true;
                        self.observe_normal(ctx, ch)
                    } else {
                        *self = Self::InTag {
                            ctx,
                            verbatim: true,
                            saw_first: true,
                        };
                        true
                    }
                } else if !saw_first && ch == '<' {
                    *self = Self::InTag {
                        ctx,
                        verbatim: true,
                        saw_first: true,
                    };
                    true
                } else if is_yaml_anchor_char(ch) {
                    *self = Self::InTag {
                        ctx,
                        verbatim: false,
                        saw_first: true,
                    };
                    true
                } else {
                    ctx.node_start = true;
                    ctx.prev_ws_or_line_start = false;
                    ctx.just_closed_json_like = false;
                    self.observe_normal(ctx, ch)
                }
            }
            Self::InAnchorName {
                mut ctx,
                is_alias,
                mut bytes,
            } => {
                if is_yaml_anchor_char(ch) {
                    bytes = bytes.saturating_add(ch.len_utf8());
                    if bytes > MAX_YAML_ANCHOR_NAME_BYTES {
                        return false;
                    }
                    *self = Self::InAnchorName {
                        ctx,
                        is_alias,
                        bytes,
                    };
                    true
                } else {
                    ctx.node_start = !is_alias;
                    ctx.prev_ws_or_line_start = false;
                    ctx.just_closed_json_like = false;
                    ctx.pending_indicator = PendingIndicator::None;
                    ctx.doc_marker = DocMarkerProgress::None;
                    self.observe_normal(ctx, ch)
                }
            }
        }
    }

    /// Processes one `char` in `Normal` YAML context.
    ///
    /// Accepts `&mut self`, current `ctx`, and `ch`. Transitions into quotes, comments,
    /// block scalars, tags, or `InAnchorName` only at YAML 1.2-valid lexical boundaries.
    /// Always returns `true` (anchor length is enforced inside `InAnchorName`).
    fn observe_normal(&mut self, mut ctx: NormalCtx, ch: char) -> bool {
        if matches!(ch, '\n' | '\r') {
            ctx.on_newline();
            *self = Self::Normal(ctx);
            return true;
        }

        if ch == '\u{FEFF}' && ctx.at_line_start && ctx.line_indent == 0 && ctx.flow_depth == 0 {
            *self = Self::Normal(ctx);
            return true;
        }

        if matches!(ch, ' ' | '\t') {
            if ctx.at_line_start {
                if ch == ' ' {
                    ctx.line_indent = ctx.line_indent.saturating_add(1);
                } else {
                    ctx.at_line_start = false;
                }
                ctx.prev_ws_or_line_start = true;
                *self = Self::Normal(ctx);
                return true;
            }
            if matches!(
                ctx.doc_marker,
                DocMarkerProgress::Dashes(3) | DocMarkerProgress::Dots(3)
            ) {
                ctx.doc_marker = DocMarkerProgress::None;
                ctx.pending_indicator = PendingIndicator::None;
                ctx.node_start = true;
                ctx.has_indicator_on_line = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                ctx.prev_ws_or_line_start = true;
                *self = Self::Normal(ctx);
                return true;
            }
            ctx.doc_marker = DocMarkerProgress::None;
            if ctx.pending_indicator != PendingIndicator::None {
                ctx.pending_indicator = PendingIndicator::None;
                ctx.node_start = true;
                ctx.has_indicator_on_line = true;
                ctx.just_closed_json_like = false;
            }
            ctx.prev_ws_or_line_start = true;
            *self = Self::Normal(ctx);
            return true;
        }

        if ch == '#' && ctx.prev_ws_or_line_start {
            *self = Self::Comment(ctx);
            return true;
        }

        if ch == '%' && ctx.at_line_start && ctx.line_indent == 0 && ctx.flow_depth == 0 {
            ctx.pending_block_parent_indent = None;
            *self = Self::Comment(ctx);
            return true;
        }

        // Track column-0 document start/end markers (`---` / `...`) in block context.
        if ctx.at_line_start && ctx.line_indent == 0 && ctx.flow_depth == 0 {
            if ch == '-' {
                ctx.at_line_start = false;
                ctx.prev_ws_or_line_start = false;
                ctx.node_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                ctx.pending_indicator = PendingIndicator::BlockSeqOrKey;
                ctx.doc_marker = DocMarkerProgress::Dashes(1);
                *self = Self::Normal(ctx);
                return true;
            }
            if ch == '.' {
                ctx.at_line_start = false;
                ctx.prev_ws_or_line_start = false;
                ctx.node_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                ctx.pending_indicator = PendingIndicator::None;
                ctx.doc_marker = DocMarkerProgress::Dots(1);
                *self = Self::Normal(ctx);
                return true;
            }
        } else if let DocMarkerProgress::Dashes(n) = ctx.doc_marker
            && n < 3
            && ch == '-'
        {
            ctx.doc_marker = DocMarkerProgress::Dashes(n + 1);
            ctx.pending_indicator = PendingIndicator::None;
            ctx.prev_ws_or_line_start = false;
            ctx.node_start = false;
            *self = Self::Normal(ctx);
            return true;
        } else if let DocMarkerProgress::Dots(n) = ctx.doc_marker
            && n < 3
            && ch == '.'
        {
            ctx.doc_marker = DocMarkerProgress::Dots(n + 1);
            ctx.pending_indicator = PendingIndicator::None;
            ctx.prev_ws_or_line_start = false;
            ctx.node_start = false;
            *self = Self::Normal(ctx);
            return true;
        }

        ctx.doc_marker = DocMarkerProgress::None;
        ctx.at_line_start = false;
        ctx.pending_indicator = PendingIndicator::None;

        match ch {
            '&' | '*' if ctx.node_start => {
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                *self = Self::InAnchorName {
                    ctx,
                    is_alias: ch == '*',
                    bytes: 0,
                };
            }
            '"' if ctx.node_start => {
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::DoubleQuoted {
                    ctx,
                    escaped: false,
                };
            }
            '\'' if ctx.node_start => {
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::SingleQuoted {
                    ctx,
                    pending_quote: false,
                };
            }
            '!' if ctx.node_start => {
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                *self = Self::InTag {
                    ctx,
                    verbatim: false,
                    saw_first: false,
                };
            }
            '|' | '>' if ctx.node_start && ctx.flow_depth == 0 => {
                let parent_indent = ctx.block_scalar_parent_indent();
                *self = Self::BlockScalarHeader(BlockHeaderState::new(parent_indent));
            }
            '[' | '{' if ctx.node_start || ctx.flow_depth > 0 => {
                ctx.flow_depth = ctx.flow_depth.saturating_add(1);
                ctx.node_start = true;
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
            ']' | '}' if ctx.flow_depth > 0 => {
                ctx.flow_depth = ctx.flow_depth.saturating_sub(1);
                ctx.node_start = false;
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = true;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
            ',' if ctx.flow_depth > 0 => {
                ctx.node_start = true;
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
            ':' => {
                if ctx.just_closed_json_like {
                    ctx.node_start = true;
                    ctx.has_indicator_on_line = true;
                    ctx.just_closed_json_like = false;
                } else {
                    ctx.node_start = false;
                    ctx.pending_indicator = PendingIndicator::Colon;
                }
                ctx.prev_ws_or_line_start = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
            '-' if ctx.node_start && ctx.flow_depth == 0 => {
                ctx.node_start = false;
                ctx.pending_indicator = PendingIndicator::BlockSeqOrKey;
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
            '?' if ctx.node_start => {
                ctx.node_start = false;
                ctx.pending_indicator = PendingIndicator::BlockSeqOrKey;
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
            _ => {
                ctx.node_start = false;
                ctx.prev_ws_or_line_start = false;
                ctx.just_closed_json_like = false;
                ctx.pending_block_parent_indent = None;
                *self = Self::Normal(ctx);
            }
        }
        true
    }

    /// Processes one `char` inside a YAML 1.2 block scalar header (`|` / `>`).
    ///
    /// Accepts `&mut self`, `hdr`, and `ch`. Skips chomping (`+`/`-`), optional explicit
    /// indentation digit (`1..=9`), spaces, and optional `# comment` until line break.
    /// Bails back to `Normal` on unexpected non-header characters.
    fn observe_block_header(&mut self, mut hdr: BlockHeaderState, ch: char) -> bool {
        if matches!(ch, '\n' | '\r') {
            *self = Self::BlockScalarBody(hdr.into_body());
            return true;
        }
        if hdr.in_comment {
            *self = Self::BlockScalarHeader(hdr);
            return true;
        }
        match ch {
            ' ' | '\t' => {
                hdr.prev_was_ws = true;
                *self = Self::BlockScalarHeader(hdr);
                true
            }
            '#' if hdr.prev_was_ws => {
                hdr.in_comment = true;
                *self = Self::BlockScalarHeader(hdr);
                true
            }
            '+' | '-' if !hdr.saw_chomping && !hdr.prev_was_ws => {
                hdr.saw_chomping = true;
                *self = Self::BlockScalarHeader(hdr);
                true
            }
            '1'..='9' if hdr.explicit_indent.is_none() && !hdr.prev_was_ws => {
                hdr.explicit_indent = Some((ch as u8 - b'0') as usize);
                *self = Self::BlockScalarHeader(hdr);
                true
            }
            _ => {
                let mut ctx = NormalCtx::new();
                ctx.at_line_start = false;
                ctx.node_start = false;
                ctx.prev_ws_or_line_start = hdr.prev_was_ws;
                self.observe_normal(ctx, ch)
            }
        }
    }

    /// Processes one `char` inside a YAML 1.2 block scalar body.
    ///
    /// Accepts `&mut self`, `body`, and `ch`. Keeps blank lines and sufficiently indented
    /// lines as literal text; exits cleanly back to `Normal` and re-observes the first
    /// character of any dedented non-blank line or column-0 document marker (`---`/`...`).
    fn observe_block_body(&mut self, mut body: BlockBodyState, ch: char) -> bool {
        if matches!(ch, '\n' | '\r') {
            if matches!(
                body.doc_marker,
                DocMarkerProgress::Dashes(3) | DocMarkerProgress::Dots(3)
            ) {
                *self = Self::Normal(NormalCtx::new());
                return true;
            }
            body.at_line_start = true;
            body.cur_indent = 0;
            body.doc_marker = DocMarkerProgress::None;
            *self = Self::BlockScalarBody(body);
            return true;
        }

        if body.at_line_start {
            if ch == ' ' {
                body.cur_indent = body.cur_indent.saturating_add(1);
                *self = Self::BlockScalarBody(body);
                return true;
            }
            let exited = match body.min_indent {
                Some(min) => body.cur_indent < min,
                None => {
                    if (body.cur_indent as isize) <= body.parent_indent {
                        true
                    } else {
                        body.min_indent = Some(body.cur_indent);
                        false
                    }
                }
            };
            if exited {
                let ctx = NormalCtx::from_block_scalar_exit(body.cur_indent);
                return self.observe_normal(ctx, ch);
            }
            body.at_line_start = false;
            if body.cur_indent == 0 {
                body.doc_marker = match ch {
                    '-' => DocMarkerProgress::Dashes(1),
                    '.' => DocMarkerProgress::Dots(1),
                    _ => DocMarkerProgress::None,
                };
            }
            *self = Self::BlockScalarBody(body);
            return true;
        }

        match body.doc_marker {
            DocMarkerProgress::Dashes(n) if n < 3 && ch == '-' => {
                body.doc_marker = DocMarkerProgress::Dashes(n + 1);
            }
            DocMarkerProgress::Dots(n) if n < 3 && ch == '.' => {
                body.doc_marker = DocMarkerProgress::Dots(n + 1);
            }
            DocMarkerProgress::Dashes(3) | DocMarkerProgress::Dots(3)
                if matches!(ch, ' ' | '\t') =>
            {
                let mut ctx = NormalCtx::new();
                ctx.at_line_start = false;
                ctx.node_start = true;
                ctx.prev_ws_or_line_start = true;
                *self = Self::Normal(ctx);
                return true;
            }
            _ => {
                body.doc_marker = DocMarkerProgress::None;
            }
        }
        *self = Self::BlockScalarBody(body);
        true
    }
}

/// Incremental UTF-8 `char` iterator backed by `BufReader<BoundedReader<R>>`.
///
/// Decodes one UTF-8 character at a time in O(1) without buffering the full
/// input. Guards against oversized `&anchor`/`*alias` names before
/// `saphyr_parser::Scanner::scan_anchor` can allocate them, records scan-cap,
/// anchor-name-cap, UTF-8, or I/O errors in a shared slot, and terminates
/// iteration cleanly.
struct Utf8CharStream<R: Read> {
    reader: BufReader<BoundedReader<R>>,
    buf: [u8; STREAM_CHUNK_BYTES],
    start: usize,
    end: usize,
    eof: bool,
    anchor_guard: AnchorNameGuard,
    error: Rc<RefCell<Option<StreamReadError>>>,
}

impl<R: Read> Utf8CharStream<R> {
    /// Creates a bounded streaming UTF-8 character iterator over `reader`.
    ///
    /// Accepts `reader`, byte `scan_cap`, and the shared error slot. Returns a
    /// fresh [`Utf8CharStream`]. Performs no I/O until iterated.
    fn new(reader: R, scan_cap: u64, error: Rc<RefCell<Option<StreamReadError>>>) -> Self {
        Self {
            reader: BufReader::with_capacity(
                STREAM_CHUNK_BYTES,
                BoundedReader::new(reader, scan_cap),
            ),
            buf: [0u8; STREAM_CHUNK_BYTES],
            start: 0,
            end: 0,
            eof: false,
            anchor_guard: AnchorNameGuard::new(),
            error,
        }
    }

    /// Reads more bytes into `self.buf` after compacting any trailing partial UTF-8 bytes.
    ///
    /// Accepts `&mut self`. Returns `true` if at least one byte was read, or
    /// `false` on EOF or error (recording non-EOF errors into `self.error`).
    fn refill(&mut self) -> bool {
        let rem = self.end.saturating_sub(self.start);
        if rem > 0 && self.start > 0 {
            self.buf.copy_within(self.start..self.end, 0);
        }
        self.start = 0;
        self.end = rem;

        match self.reader.read(&mut self.buf[self.end..]) {
            Ok(0) => {
                self.eof = true;
                if self.end > 0 {
                    *self.error.borrow_mut() = Some(StreamReadError::InvalidUtf8);
                }
                false
            }
            Ok(n) => {
                self.end += n;
                true
            }
            Err(io_err) => {
                self.eof = true;
                if is_scan_cap_error(&io_err) {
                    *self.error.borrow_mut() = Some(StreamReadError::ScanCapExceeded);
                } else {
                    *self.error.borrow_mut() = Some(StreamReadError::Io(io_err));
                }
                false
            }
        }
    }

    /// Decodes the next UTF-8 scalar value from the internal byte buffer without guard checks.
    ///
    /// Accepts `&mut self`. Uses an O(1) ASCII fast path and decodes multi-byte
    /// sequences across buffer refill boundaries. Returns `None` on EOF,
    /// scan-cap hit, or UTF-8/I/O error.
    fn next_raw_char(&mut self) -> Option<char> {
        if self.eof {
            return None;
        }
        if self.start == self.end && !self.refill() {
            return None;
        }
        let first = self.buf[self.start];
        if first < 0x80 {
            self.start += 1;
            return Some(first as char);
        }
        let expected_len = match first {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => {
                *self.error.borrow_mut() = Some(StreamReadError::InvalidUtf8);
                self.eof = true;
                return None;
            }
        };
        while self.end - self.start < expected_len {
            if !self.refill() {
                return None;
            }
        }
        let slice = &self.buf[self.start..self.start + expected_len];
        match std::str::from_utf8(slice) {
            Ok(text) => {
                let ch = text.chars().next()?;
                self.start += expected_len;
                Some(ch)
            }
            Err(_) => {
                *self.error.borrow_mut() = Some(StreamReadError::InvalidUtf8);
                self.eof = true;
                None
            }
        }
    }
}

impl<R: Read> Iterator for Utf8CharStream<R> {
    type Item = char;

    /// Yields the next decoded UTF-8 scalar value from the bounded stream.
    ///
    /// Applies [`AnchorNameGuard`] to every decoded character and terminates
    /// cleanly with [`StreamReadError::AnchorNameCapExceeded`] if a single
    /// `&anchor` or `*alias` name exceeds [`MAX_YAML_ANCHOR_NAME_BYTES`].
    fn next(&mut self) -> Option<char> {
        let ch = self.next_raw_char()?;
        if !self.anchor_guard.observe(ch) {
            *self.error.borrow_mut() = Some(StreamReadError::AnchorNameCapExceeded);
            self.eof = true;
            return None;
        }
        Some(ch)
    }
}

/// Zero-content anchor entry storing only the folded AST shape and expansion weight.
#[derive(Debug, Clone)]
struct StoredAnchor {
    shape: NodeAcc,
    expansion_weight: u64,
    subtree_depth: usize,
    scalar_count: u64,
}

/// Pending key slot for an active [`YamlFrame::Mapping`].
///
/// Avoids allocating or retaining heap key strings when the enclosing mapping
/// has already collapsed to a `Map` or reached its key-count, key-byte, or node caps.
enum PendingKey {
    None,
    Owned(String),
    Static(&'static str),
    IgnoredForMap,
    Capped(CapHit),
}

/// Decides whether the active mapping frame can skip retaining a pending key string.
///
/// Accepts the active mapping `node`, its `frame_budget`, and the candidate key slice.
/// Returns `Some(PendingKey::IgnoredForMap)` when collapsed to `Map` (or non-object),
/// `Some(PendingKey::Capped(_))` when a new distinct key cannot fit within key-count,
/// key-byte, or non-collapsible node caps, or `None` when the key should be retained.
/// Performs no allocation and cannot fail.
fn check_skip_pending_key(
    node: &NodeAcc,
    frame_budget: &AstBudget,
    key_str: &str,
) -> Option<PendingKey> {
    match node {
        NodeAcc::Map { .. } => Some(PendingKey::IgnoredForMap),
        NodeAcc::Object { fields, .. } => {
            if fields.contains_key(key_str) {
                return None;
            }
            if fields.len() >= frame_budget.max_object_keys {
                return Some(PendingKey::Capped(CapHit::ObjectKeyCap));
            }
            if frame_budget
                .retained_key_bytes()
                .saturating_add(key_str.len())
                > frame_budget.max_retained_key_bytes
            {
                return Some(PendingKey::Capped(CapHit::RetainedKeyBytes));
            }
            if frame_budget.unique_nodes() >= frame_budget.max_unique_nodes
                && fields.len() < frame_budget.map_collapse_key_threshold
            {
                return Some(PendingKey::Capped(CapHit::UniqueNodes));
            }
            None
        }
        _ => Some(PendingKey::IgnoredForMap),
    }
}

/// Active container frame on the streaming YAML profiler stack.
enum YamlFrame {
    Mapping {
        anchor_id: usize,
        node: NodeAcc,
        frame_budget: AstBudget,
        pending_key: PendingKey,
        expecting_key: bool,
        alias_weight: u64,
        subtree_depth: usize,
        scalar_count: u64,
    },
    Sequence {
        anchor_id: usize,
        element_count: u64,
        element_shape: Option<NodeAcc>,
        frame_budget: AstBudget,
        alias_weight: u64,
        subtree_depth: usize,
        scalar_count: u64,
    },
    /// Discards deeply nested subtrees (past `MAX_DEPTH`) or complex mapping keys in O(1) memory.
    Skip {
        for_complex_key: bool,
        anchor_id: usize,
        nesting: usize,
    },
}

/// Streaming YAML 1.2 AST accumulator enforcing all ADR-001/ADR-002 caps.
struct YamlProfilerState {
    budget: AstBudget,
    anchors: HashMap<usize, StoredAnchor>,
    stream_anchors_seen: usize,
    alias_expansions: u64,
    stack: Vec<YamlFrame>,
    in_document: bool,
    current_doc_root: Option<NodeAcc>,
    documents: Vec<NodeAcc>,
    document_count: u64,
    first_doc_sig: Option<u64>,
    uniform: bool,
    halted: bool,
    anchor_name_cap_hit: bool,
}

impl YamlProfilerState {
    /// Initializes an empty streaming YAML profiler state with production limits.
    ///
    /// Accepts no parameters. Returns a fresh [`YamlProfilerState`]. Cannot fail.
    fn new() -> Self {
        Self {
            budget: AstBudget::new(),
            anchors: HashMap::new(),
            stream_anchors_seen: 0,
            alias_expansions: 0,
            stack: Vec::new(),
            in_document: false,
            current_doc_root: None,
            documents: Vec::new(),
            document_count: 0,
            first_doc_sig: None,
            uniform: true,
            halted: false,
            anchor_name_cap_hit: false,
        }
    }

    /// Creates a child-frame [`AstBudget`] bounded by the remaining global node and key-byte headroom.
    ///
    /// Accepts `&self`. Returns a fresh [`AstBudget`] whose ceilings match the
    /// remaining global budget so child frames trigger map collapse and key caps
    /// before grafting into parents. Cannot fail.
    fn child_budget(&self) -> AstBudget {
        let mut child = AstBudget::new();
        child.max_unique_nodes = self
            .budget
            .max_unique_nodes
            .saturating_sub(self.budget.unique_nodes());
        child.max_retained_key_bytes = self
            .budget
            .max_retained_key_bytes
            .saturating_sub(self.budget.retained_key_bytes());
        child
    }

    /// Propagates any structural cap hits recorded on a child frame into `self.budget`.
    ///
    /// Accepts `&mut self` and a completed child [`AstBudget`]. Cannot fail.
    fn propagate_caps(&mut self, child_budget: &AstBudget) {
        for &cap in child_budget.caps_hit() {
            self.budget.record_cap(cap);
        }
    }

    /// Records a scan-byte cap hit and halts further event ingestion cleanly.
    ///
    /// Accepts `&mut self`. Marks [`CapHit::ScanBytes`] and sets `self.halted`. Cannot fail.
    fn record_scan_cap(&mut self) {
        self.budget.record_cap(CapHit::ScanBytes);
        self.halted = true;
    }

    /// Records an anchor count cap hit and halts further event ingestion cleanly.
    ///
    /// Accepts `&mut self`. Marks [`CapHit::AnchorCount`] and sets `self.halted`. Cannot fail.
    fn record_anchor_cap(&mut self) {
        self.budget.record_cap(CapHit::AnchorCount);
        self.halted = true;
    }

    /// Records an oversized anchor or alias name cap hit and halts further event ingestion cleanly.
    ///
    /// Accepts `&mut self`. Marks `self.anchor_name_cap_hit` and `self.halted` so finalization
    /// sets `truncated = true`, `metadata_cap_hit = true`, and emits a dedicated
    /// `metadata_cap_exceeded` diagnostic for anchor/alias name length. Cannot fail.
    fn record_anchor_name_cap(&mut self) {
        self.anchor_name_cap_hit = true;
        self.halted = true;
    }

    /// Enforces the stream-wide anchor declaration cap across document boundaries.
    ///
    /// Accepts `&mut self` and an event's declared `anchor_id` (`0` means none).
    /// Counts every anchor declaration across the entire stream (including inside
    /// `Skip` frames and across `---` boundaries) and halts immediately once more
    /// than [`MAX_YAML_ANCHORS`] declarations are observed so `saphyr_parser`'s
    /// internal anchor table stays bounded. Returns `true` to continue or `false`
    /// after halting.
    fn record_stream_anchor(&mut self, anchor_id: usize) -> bool {
        if anchor_id == 0 {
            return true;
        }
        if self.stream_anchors_seen >= MAX_YAML_ANCHORS || anchor_id > MAX_YAML_ANCHORS {
            self.record_anchor_cap();
            return false;
        }
        self.stream_anchors_seen += 1;
        true
    }

    /// Returns the current nesting depth for a new value being opened.
    ///
    /// Accepts `&self`. Returns the number of active container frames on `self.stack`.
    fn current_depth(&self) -> usize {
        self.stack.len()
    }

    /// Returns `true` when the top frame is a `Mapping` currently expecting its next key.
    ///
    /// Accepts `&self`. Returns a boolean without mutating state.
    fn expecting_mapping_key(&self) -> bool {
        matches!(
            self.stack.last(),
            Some(YamlFrame::Mapping {
                expecting_key: true,
                ..
            })
        )
    }

    /// Stores an anchor's folded AST shape (never raw text) within `MAX_YAML_ANCHORS`.
    ///
    /// Accepts `&mut self`, `anchor_id`, a reference to the completed [`NodeAcc`],
    /// its cumulative `alias_weight`, `subtree_depth`, and `scalar_count`.
    /// Records [`CapHit::AnchorCount`] and halts if the table is full. Cannot fail.
    fn register_anchor(
        &mut self,
        anchor_id: usize,
        shape: &NodeAcc,
        alias_weight: u64,
        subtree_depth: usize,
        scalar_count: u64,
    ) {
        if anchor_id == 0 {
            return;
        }
        if self.anchors.contains_key(&anchor_id) || self.anchors.len() < MAX_YAML_ANCHORS {
            self.anchors.insert(
                anchor_id,
                StoredAnchor {
                    shape: shape.clone(),
                    expansion_weight: alias_weight.max(1),
                    subtree_depth,
                    scalar_count,
                },
            );
        } else {
            self.record_anchor_cap();
        }
    }

    /// Consumes one streaming [`saphyr_parser::Event`] and updates the bounded AST accumulator.
    ///
    /// Accepts `&mut self` and an owned `Event`. Never retains scalar payload
    /// text and immediately halts if `MAX_YAML_ANCHORS` (stream-wide) or
    /// `MAX_ALIAS_EXPANSIONS` is exceeded. Cannot fail.
    fn handle_event(&mut self, event: Event<'_>) {
        if self.halted {
            return;
        }

        let declared_anchor_id = match &event {
            Event::Scalar(_, _, anchor_id, _)
            | Event::MappingStart(anchor_id, _)
            | Event::SequenceStart(anchor_id, _) => *anchor_id,
            _ => 0,
        };
        if !self.record_stream_anchor(declared_anchor_id) {
            return;
        }

        // If inside a Skip frame (complex key or depth overflow), maintain nesting in O(1) RAM.
        if let Some(YamlFrame::Skip { nesting, .. }) = self.stack.last_mut() {
            match event {
                Event::MappingStart(_, _) | Event::SequenceStart(_, _) => {
                    *nesting = nesting.saturating_add(1);
                }
                Event::MappingEnd | Event::SequenceEnd => {
                    *nesting = nesting.saturating_sub(1);
                    if *nesting == 0 {
                        self.finish_skip_frame();
                    }
                }
                Event::Alias(anchor_id) => {
                    self.charge_alias_expansion(anchor_id);
                }
                Event::DocumentEnd => {
                    self.unwind_open_frames();
                    self.finish_document();
                }
                _ => {}
            }
            return;
        }

        match event {
            Event::Nothing | Event::StreamStart | Event::StreamEnd => {}
            Event::DocumentStart(_) => {
                self.anchors.clear();
                self.stack.clear();
                self.current_doc_root = None;
                self.in_document = true;
            }
            Event::DocumentEnd => {
                self.unwind_open_frames();
                self.finish_document();
            }
            Event::Scalar(value, style, anchor_id, tag) => {
                let value_type = classify_yaml_scalar(value.as_ref(), style, tag.as_deref());
                let byte_len = value.len() as u64;
                if self.expecting_mapping_key() {
                    if anchor_id != 0 {
                        let key_shape = NodeAcc::scalar(value_type, byte_len);
                        self.register_anchor(anchor_id, &key_shape, 0, 0, 1);
                    }
                    if let Some(YamlFrame::Mapping {
                        node,
                        frame_budget,
                        pending_key,
                        expecting_key,
                        ..
                    }) = self.stack.last_mut()
                    {
                        *pending_key =
                            match check_skip_pending_key(node, frame_budget, value.as_ref()) {
                                Some(skipped) => skipped,
                                None => PendingKey::Owned(value.into_owned()),
                            };
                        *expecting_key = false;
                    }
                } else {
                    drop(value);
                    self.budget.record_scalar();
                    let node = NodeAcc::scalar(value_type, byte_len);
                    self.deliver_value(node, anchor_id, 0, 0, 1);
                }
            }
            Event::Alias(anchor_id) => {
                let Some(anchor) = self.charge_alias_expansion(anchor_id) else {
                    return;
                };
                if self.expecting_mapping_key() {
                    if let Some(YamlFrame::Mapping {
                        node,
                        frame_budget,
                        pending_key,
                        expecting_key,
                        alias_weight,
                        ..
                    }) = self.stack.last_mut()
                    {
                        *pending_key =
                            check_skip_pending_key(node, frame_budget, ALIAS_KEY_PLACEHOLDER)
                                .unwrap_or(PendingKey::Static(ALIAS_KEY_PLACEHOLDER));
                        *expecting_key = false;
                        *alias_weight = alias_weight.saturating_add(anchor.expansion_weight);
                    }
                } else {
                    let depth = self.current_depth();
                    let (node, eff_depth) =
                        if depth.saturating_add(anchor.subtree_depth) <= self.budget.max_depth {
                            (anchor.shape, anchor.subtree_depth)
                        } else {
                            self.budget.record_cap(CapHit::MaxDepth);
                            (NodeAcc::null(), 0)
                        };
                    self.budget.add_scalars(anchor.scalar_count);
                    self.deliver_value(
                        node,
                        0,
                        anchor.expansion_weight,
                        eff_depth,
                        anchor.scalar_count,
                    );
                }
            }
            Event::MappingStart(anchor_id, _) => {
                if self.expecting_mapping_key() {
                    self.stack.push(YamlFrame::Skip {
                        for_complex_key: true,
                        anchor_id,
                        nesting: 1,
                    });
                    return;
                }
                let depth = self.current_depth();
                if !self.budget.check_depth(depth) {
                    self.stack.push(YamlFrame::Skip {
                        for_complex_key: false,
                        anchor_id,
                        nesting: 1,
                    });
                    return;
                }
                let mut frame_budget = self.child_budget();
                let node = NodeAcc::empty_object().into_budgeted_root(&mut frame_budget);
                self.stack.push(YamlFrame::Mapping {
                    anchor_id,
                    node,
                    frame_budget,
                    pending_key: PendingKey::None,
                    expecting_key: true,
                    alias_weight: 0,
                    subtree_depth: 0,
                    scalar_count: 0,
                });
            }
            Event::MappingEnd => {
                if let Some(YamlFrame::Mapping {
                    anchor_id,
                    node,
                    frame_budget,
                    alias_weight,
                    subtree_depth,
                    scalar_count,
                    ..
                }) = self.stack.pop()
                {
                    self.propagate_caps(&frame_budget);
                    self.deliver_value(node, anchor_id, alias_weight, subtree_depth, scalar_count);
                }
            }
            Event::SequenceStart(anchor_id, _) => {
                if self.expecting_mapping_key() {
                    self.stack.push(YamlFrame::Skip {
                        for_complex_key: true,
                        anchor_id,
                        nesting: 1,
                    });
                    return;
                }
                let depth = self.current_depth();
                if !self.budget.check_depth(depth) {
                    self.stack.push(YamlFrame::Skip {
                        for_complex_key: false,
                        anchor_id,
                        nesting: 1,
                    });
                    return;
                }
                let frame_budget = self.child_budget();
                self.stack.push(YamlFrame::Sequence {
                    anchor_id,
                    element_count: 0,
                    element_shape: None,
                    frame_budget,
                    alias_weight: 0,
                    subtree_depth: 0,
                    scalar_count: 0,
                });
            }
            Event::SequenceEnd => {
                if let Some(YamlFrame::Sequence {
                    anchor_id,
                    element_count,
                    element_shape,
                    frame_budget,
                    alias_weight,
                    subtree_depth,
                    scalar_count,
                }) = self.stack.pop()
                {
                    self.propagate_caps(&frame_budget);
                    let node = NodeAcc::array_of(element_count, element_shape);
                    self.deliver_value(node, anchor_id, alias_weight, subtree_depth, scalar_count);
                }
            }
        }
    }

    /// Charges one alias reference's cumulative expansion weight against `MAX_ALIAS_EXPANSIONS`.
    ///
    /// Accepts `&mut self` and `anchor_id`. Returns `Some(StoredAnchor)` when
    /// within the expansion ceiling, or `None` after recording
    /// [`CapHit::AliasExpansions`] and setting `self.halted = true`. Cannot fail.
    fn charge_alias_expansion(&mut self, anchor_id: usize) -> Option<StoredAnchor> {
        let resolved = self
            .anchors
            .get(&anchor_id)
            .cloned()
            .unwrap_or_else(|| StoredAnchor {
                shape: NodeAcc::null(),
                expansion_weight: 1,
                subtree_depth: 0,
                scalar_count: 0,
            });
        let weight = resolved.expansion_weight.max(1);
        self.alias_expansions = self.alias_expansions.saturating_add(weight);
        if self.alias_expansions > MAX_ALIAS_EXPANSIONS as u64 {
            self.budget.record_cap(CapHit::AliasExpansions);
            self.halted = true;
            return None;
        }
        Some(resolved)
    }

    /// Pops a completed [`YamlFrame::Skip`] and restores the enclosing mapping or value slot.
    ///
    /// Accepts `&mut self`. Cannot fail.
    fn finish_skip_frame(&mut self) {
        if let Some(YamlFrame::Skip {
            for_complex_key,
            anchor_id,
            ..
        }) = self.stack.pop()
        {
            if for_complex_key {
                if let Some(YamlFrame::Mapping {
                    node,
                    frame_budget,
                    pending_key,
                    expecting_key,
                    ..
                }) = self.stack.last_mut()
                {
                    *pending_key =
                        check_skip_pending_key(node, frame_budget, COMPLEX_KEY_PLACEHOLDER)
                            .unwrap_or(PendingKey::Static(COMPLEX_KEY_PLACEHOLDER));
                    *expecting_key = false;
                }
            } else {
                self.deliver_value(NodeAcc::null(), anchor_id, 0, 0, 0);
            }
        }
    }

    /// Delivers a completed uncharged value [`NodeAcc`] into the enclosing container or document root.
    ///
    /// Accepts `&mut self`, `value`, optional `anchor_id`, cumulative
    /// `alias_weight`, `subtree_depth`, and `scalar_count`. Registers anchors
    /// before folding into the parent frame. Cannot fail.
    fn deliver_value(
        &mut self,
        value: NodeAcc,
        anchor_id: usize,
        alias_weight: u64,
        subtree_depth: usize,
        scalar_count: u64,
    ) {
        if anchor_id != 0 {
            self.register_anchor(anchor_id, &value, alias_weight, subtree_depth, scalar_count);
        }
        match self.stack.last_mut() {
            None => {
                self.current_doc_root = Some(value);
            }
            Some(YamlFrame::Sequence {
                element_count,
                element_shape,
                frame_budget,
                alias_weight: fw,
                subtree_depth: fd,
                scalar_count: fs,
                ..
            }) => {
                *element_count = element_count.saturating_add(1);
                *fw = fw.saturating_add(alias_weight);
                *fd = (*fd).max(subtree_depth.saturating_add(1));
                *fs = fs.saturating_add(scalar_count);
                match element_shape {
                    None => {
                        *element_shape = Some(value.into_budgeted_root(frame_budget));
                    }
                    Some(acc) => {
                        merge_node(acc, value, frame_budget);
                    }
                }
            }
            Some(YamlFrame::Mapping {
                node,
                frame_budget,
                pending_key,
                expecting_key,
                alias_weight: fw,
                subtree_depth: fd,
                scalar_count: fs,
                ..
            }) => {
                let pending = std::mem::replace(pending_key, PendingKey::None);
                *expecting_key = true;
                *fw = fw.saturating_add(alias_weight);
                *fd = (*fd).max(subtree_depth.saturating_add(1));
                *fs = fs.saturating_add(scalar_count);
                match pending {
                    PendingKey::Owned(key) => {
                        node.insert_field(key, value, 1, frame_budget);
                    }
                    PendingKey::Static(key) => {
                        node.insert_field(key.to_owned(), value, 1, frame_budget);
                    }
                    PendingKey::IgnoredForMap => {
                        node.insert_field(String::new(), value, 1, frame_budget);
                    }
                    PendingKey::Capped(cap) => {
                        if let NodeAcc::Object { truncated, .. } = node {
                            *truncated = true;
                        }
                        frame_budget.record_cap(cap);
                    }
                    PendingKey::None => {
                        node.insert_field("<key>".to_owned(), value, 1, frame_budget);
                    }
                }
            }
            Some(YamlFrame::Skip { .. }) => {}
        }
    }

    /// Gracefully closes any open frames after an early halt (scan cap or alias bomb).
    ///
    /// Accepts `&mut self`. Marks partial objects truncated and folds them up
    /// into `self.current_doc_root`. Cannot fail.
    fn unwind_open_frames(&mut self) {
        while let Some(frame) = self.stack.pop() {
            match frame {
                YamlFrame::Skip { .. } => {}
                YamlFrame::Mapping {
                    mut node,
                    frame_budget,
                    ..
                } => {
                    self.propagate_caps(&frame_budget);
                    if self.halted
                        && let NodeAcc::Object { truncated, .. } = &mut node
                    {
                        *truncated = true;
                    }
                    self.deliver_value(node, 0, 0, 0, 0);
                }
                YamlFrame::Sequence {
                    element_count,
                    element_shape,
                    frame_budget,
                    ..
                } => {
                    self.propagate_caps(&frame_budget);
                    let node = NodeAcc::array_of(element_count, element_shape);
                    self.deliver_value(node, 0, 0, 0, 0);
                }
            }
        }
    }

    /// Records the finished document root into `self.documents`, folding past `MAX_MULTI_DOCS`.
    ///
    /// Accepts `&mut self`. Updates `document_count`, `uniform`, and
    /// [`CapHit::MultiDocCap`] when exceeding 64 documents. Cannot fail.
    fn finish_document(&mut self) {
        if !self.in_document && self.current_doc_root.is_none() {
            return;
        }
        self.in_document = false;
        self.anchors.clear();
        let Some(doc) = self.current_doc_root.take() else {
            return;
        };

        let sig = doc.structural_signature();
        self.document_count = self.document_count.saturating_add(1);
        match self.first_doc_sig {
            None => self.first_doc_sig = Some(sig),
            Some(first) if first != sig => self.uniform = false,
            Some(_) => {}
        }

        if self.documents.len() < MAX_MULTI_DOCS {
            let budgeted = doc.into_budgeted_root(&mut self.budget);
            self.documents.push(budgeted);
        } else {
            self.budget.record_cap(CapHit::MultiDocCap);
            if let Some(last) = self.documents.last_mut() {
                merge_node(last, doc, &mut self.budget);
            }
        }
    }

    /// Finalizes all accumulated documents into [`YamlShapeOutput`].
    ///
    /// Consumes `self`. Unwinds any open partial document on early halt and
    /// emits [`ShapeProfile::Tree`] for 0–1 documents or
    /// [`ShapeProfile::MultiDoc`] for `> 1` documents. Cannot fail.
    fn finish(mut self) -> YamlShapeOutput {
        if !self.stack.is_empty() || self.current_doc_root.is_some() {
            self.unwind_open_frames();
            self.finish_document();
        }
        let truncated = self.budget.truncated() || self.anchor_name_cap_hit;
        let profile = match self.document_count {
            0 => ShapeProfile::Tree {
                root: ShapeNode::Scalar {
                    value_type: CanonicalType::Null,
                    telemetry: Reservoir64::new().finalize(),
                },
                truncated,
            },
            1 => {
                let root = self
                    .documents
                    .into_iter()
                    .next()
                    .map(finalize)
                    .unwrap_or_else(|| ShapeNode::Scalar {
                        value_type: CanonicalType::Null,
                        telemetry: Reservoir64::new().finalize(),
                    });
                ShapeProfile::Tree { root, truncated }
            }
            count => {
                let documents = self.documents.into_iter().map(finalize).collect();
                ShapeProfile::MultiDoc {
                    document_count: count,
                    uniform: self.uniform,
                    documents,
                    truncated,
                }
            }
        };
        let total_scalars = self.budget.total_scalars();
        let mut shape = ShapeResult::from_budget(profile, &self.budget);
        if self.anchor_name_cap_hit {
            shape.truncated = true;
            shape.metadata_cap_hit = true;
            shape.diagnostics.push(shape_warning(
                "metadata_cap_exceeded",
                "YAML anchor or alias name exceeded maximum length",
            ));
        }
        YamlShapeOutput {
            shape,
            document_count: self.document_count,
            total_scalars,
        }
    }
}

/// Classifies one YAML 1.2 scalar into a [`CanonicalType`] without retaining its text.
///
/// Accepts the scalar string slice, [`ScalarStyle`], and optional YAML [`Tag`].
/// Honors explicit YAML 1.2 Core Schema tags (`!!null`, `!!bool`, `!!int`,
/// `!!float`, `!!str`), classifies quoted/block styles as `String`, and applies
/// YAML 1.2 Core Schema resolution (`null`/`~`, `true`/`false`, base-10/0o/0x
/// integers, floats/inf/nan) to plain scalars. Performs no allocation and cannot fail.
fn classify_yaml_scalar(value: &str, style: ScalarStyle, tag: Option<&Tag>) -> CanonicalType {
    if let Some(tag) = tag
        && tag.is_yaml_core_schema()
    {
        match tag.suffix.as_str() {
            "null" => return CanonicalType::Null,
            "bool" => return CanonicalType::Boolean,
            "int" => return CanonicalType::Integer,
            "float" => return CanonicalType::Float,
            "str" => return CanonicalType::String,
            _ => {}
        }
    }

    if style != ScalarStyle::Plain {
        return CanonicalType::String;
    }

    if matches!(value, "" | "null" | "Null" | "NULL" | "~") {
        return CanonicalType::Null;
    }
    if matches!(
        value,
        "true" | "True" | "TRUE" | "false" | "False" | "FALSE"
    ) {
        return CanonicalType::Boolean;
    }
    if is_yaml_core_integer(value) {
        return CanonicalType::Integer;
    }
    if is_yaml_core_float(value) {
        return CanonicalType::Float;
    }
    CanonicalType::String
}

/// Returns `true` when `s` matches the YAML 1.2 Core Schema integer grammar.
///
/// Accepts a plain scalar slice. Recognizes base-10 (`[-+]?[0-9]+`), base-8
/// (`0o[0-7]+`), and base-16 (`0x[0-9a-fA-F]+`). Performs no allocation and cannot fail.
fn is_yaml_core_integer(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if let Some(oct) = s.strip_prefix("0o") {
        return !oct.is_empty() && oct.bytes().all(|b| matches!(b, b'0'..=b'7'));
    }
    if let Some(hex) = s.strip_prefix("0x") {
        return !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    let digits = if matches!(bytes[0], b'+' | b'-') {
        &bytes[1..]
    } else {
        bytes
    };
    !digits.is_empty() && digits.iter().all(u8::is_ascii_digit)
}

/// Returns `true` when `s` matches the YAML 1.2 Core Schema floating-point grammar.
///
/// Accepts a plain scalar slice (assumed not already matched as an integer).
/// Recognizes `.inf`/`.nan` variants and decimal floats with `.` or `e`/`E`
/// exponent (`[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?`). Cannot fail.
fn is_yaml_core_float(s: &str) -> bool {
    if matches!(
        s,
        ".inf"
            | ".Inf"
            | ".INF"
            | "+.inf"
            | "+.Inf"
            | "+.INF"
            | "-.inf"
            | "-.Inf"
            | "-.INF"
            | ".nan"
            | ".NaN"
            | ".NAN"
    ) {
        return true;
    }
    let rest = s
        .strip_prefix('+')
        .or_else(|| s.strip_prefix('-'))
        .unwrap_or(s);
    if rest.is_empty() {
        return false;
    }
    let (mantissa, exp) = match rest.find(['e', 'E']) {
        Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
        None => (rest, None),
    };
    let has_dot = mantissa.contains('.');
    if !has_dot && exp.is_none() {
        return false;
    }
    let valid_mantissa = if let Some(dot_idx) = mantissa.find('.') {
        let int_part = &mantissa[..dot_idx];
        let frac_part = &mantissa[dot_idx + 1..];
        if frac_part.contains('.') {
            return false;
        }
        let int_ok = int_part.bytes().all(|b| b.is_ascii_digit());
        let frac_ok = frac_part.bytes().all(|b| b.is_ascii_digit());
        int_ok && frac_ok && (!int_part.is_empty() || !frac_part.is_empty())
    } else {
        !mantissa.is_empty() && mantissa.bytes().all(|b| b.is_ascii_digit())
    };
    if !valid_mantissa {
        return false;
    }
    match exp {
        None => true,
        Some(exp_str) => {
            let exp_digits = exp_str
                .strip_prefix('+')
                .or_else(|| exp_str.strip_prefix('-'))
                .unwrap_or(exp_str);
            !exp_digits.is_empty() && exp_digits.bytes().all(|b| b.is_ascii_digit())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Verifies single-document YAML emits `ShapeProfile::Tree`, classifies YAML 1.2 Core Schema
    /// scalars accurately, and retains zero sentinel payload strings.
    #[test]
    fn profile_yaml_single_doc_emits_tree_and_zero_payload_leakage() {
        let sentinel_str = "TOP_SECRET_YAML_VALUE_4491";
        let yaml = format!(
            r#"
name: {sentinel_str}
quoted_int: "42"
count: 100
hex_val: 0x1A
oct_val: 0o77
ratio: 3.14
sci: 1.5e-3
inf_val: .inf
enabled: true
empty_val: ~
tags:
  - alpha
  - beta
mixed_nums:
  - 10
  - 2.5
"#
        );

        let out = profile_yaml_reader(Cursor::new(yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(out.document_count, 1);
        assert!(!out.shape.truncated);
        assert!(!out.shape.scan_cap_hit);
        assert!(!out.shape.metadata_cap_hit);
        assert!(out.shape.diagnostics.is_empty());

        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains(sentinel_str));
        assert!(!serialized.contains("alpha"));
        assert!(!serialized.contains("beta"));

        let ShapeProfile::Tree { root, truncated } = &out.shape.profile else {
            panic!("expected Tree for single-document YAML");
        };
        assert!(!truncated);

        let ShapeNode::Object { fields, .. } = root else {
            panic!("expected root Object");
        };
        assert!(matches!(
            fields["name"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                ..
            }
        ));
        assert!(matches!(
            fields["quoted_int"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::String,
                ..
            }
        ));
        assert!(matches!(
            fields["count"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Integer,
                ..
            }
        ));
        assert!(matches!(
            fields["hex_val"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Integer,
                ..
            }
        ));
        assert!(matches!(
            fields["oct_val"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Integer,
                ..
            }
        ));
        assert!(matches!(
            fields["ratio"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));
        assert!(matches!(
            fields["sci"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));
        assert!(matches!(
            fields["inf_val"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Float,
                ..
            }
        ));
        assert!(matches!(
            fields["enabled"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Boolean,
                ..
            }
        ));
        assert!(matches!(
            fields["empty_val"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Null,
                ..
            }
        ));
        // Integer + Float inside `mixed_nums` widens to Float.
        assert!(matches!(
            &fields["mixed_nums"].shape,
            ShapeNode::Array {
                element_count: 2,
                element_shape: Some(elem),
                ..
            } if matches!(
                elem.as_ref(),
                ShapeNode::Scalar {
                    value_type: CanonicalType::Float,
                    ..
                }
            )
        ));
    }

    /// Verifies multi-document YAML emits `MultiDoc` with accurate `uniform` detection.
    #[test]
    fn profile_yaml_multi_doc_distinguishes_uniform_and_heterogeneous() {
        let uniform_yaml = "---\nid: 1\nname: alice\n---\nid: 2\nname: bob\n";
        let u_out =
            profile_yaml_reader(Cursor::new(uniform_yaml.as_bytes()), STREAM_SCAN_CAP_BYTES)
                .unwrap();
        assert_eq!(u_out.document_count, 2);
        assert!(!u_out.shape.truncated);
        match &u_out.shape.profile {
            ShapeProfile::MultiDoc {
                document_count,
                uniform,
                documents,
                truncated,
            } => {
                assert_eq!(*document_count, 2);
                assert!(*uniform);
                assert_eq!(documents.len(), 2);
                assert!(!truncated);
            }
            other => panic!("expected MultiDoc, got {other:?}"),
        }

        let varied_yaml = "---\nid: 1\n---\nid: 2\nextra: true\n";
        let v_out = profile_yaml_reader(Cursor::new(varied_yaml.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .unwrap();
        assert_eq!(v_out.document_count, 2);
        match &v_out.shape.profile {
            ShapeProfile::MultiDoc {
                document_count,
                uniform,
                documents,
                ..
            } => {
                assert_eq!(*document_count, 2);
                assert!(!*uniform);
                assert_eq!(documents.len(), 2);
            }
            other => panic!("expected MultiDoc, got {other:?}"),
        }
    }

    /// Verifies multi-document YAML exceeding `MAX_MULTI_DOCS` (64) folds extra docs cleanly with truncation.
    #[test]
    fn profile_yaml_folds_documents_above_max_multi_docs_cap() {
        let mut yaml = String::new();
        for i in 0..75 {
            yaml.push_str(&format!("---\nseq: {i}\n"));
        }
        let out = profile_yaml_reader(Cursor::new(yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(out.document_count, 75);
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
        match &out.shape.profile {
            ShapeProfile::MultiDoc {
                document_count,
                uniform,
                documents,
                truncated,
            } => {
                assert_eq!(*document_count, 75);
                assert!(*uniform);
                assert_eq!(documents.len(), MAX_MULTI_DOCS);
                assert!(*truncated);
            }
            other => panic!("expected MultiDoc, got {other:?}"),
        }
    }

    /// Verifies exponential YAML billion-laughs anchor bomb halts cleanly at `MAX_ALIAS_EXPANSIONS`
    /// in O(1) memory with `metadata_cap_hit = true` and zero payload leakage.
    #[test]
    fn profile_yaml_halts_billion_laughs_anchor_bomb_cleanly() {
        let bomb = r#"
a: &a ["LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD", "LAUGH_SECRET_PAYLOAD"]
b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]
c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b]
d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c]
e: &e [*d, *d, *d, *d, *d, *d, *d, *d, *d]
f: &f [*e, *e, *e, *e, *e, *e, *e, *e, *e]
g: &g [*f, *f, *f, *f, *f, *f, *f, *f, *f]
h: &h [*g, *g, *g, *g, *g, *g, *g, *g, *g]
i: &i [*h, *h, *h, *h, *h, *h, *h, *h, *h]
"#;

        let out = profile_yaml_reader(Cursor::new(bomb.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(!out.shape.scan_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
        let serialized = serde_json::to_string(&out.shape.profile).unwrap();
        assert!(!serialized.contains("LAUGH_SECRET_PAYLOAD"));
    }

    /// Verifies reduced scan cap halts streaming cleanly with `scan_cap_hit = true`, and malformed YAML fails cleanly.
    #[test]
    fn profile_yaml_handles_scan_cap_and_malformed_input() {
        let mut big = String::new();
        for i in 0..200 {
            big.push_str(&format!("key_{i}: value_{i}\n"));
        }
        let out = profile_yaml_reader(Cursor::new(big.as_bytes()), 128).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.scan_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "shape_scan_cap_exceeded")
        );

        // Multi-byte UTF-8 split across chunk boundary succeeds cleanly.
        let utf8_yaml = format!("note: \"{}\"\n", "é".repeat(5_000));
        let utf8_out =
            profile_yaml_reader(Cursor::new(utf8_yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(utf8_out.document_count, 1);
        assert!(!utf8_out.shape.truncated);

        // Malformed YAML returns an error without leaking payload text.
        let bad_yaml = "secret: [unclosed_SENSITIVE_TOKEN_999";
        let err = profile_yaml_reader(Cursor::new(bad_yaml.as_bytes()), STREAM_SCAN_CAP_BYTES)
            .unwrap_err();
        assert!(!err.to_string().contains("SENSITIVE_TOKEN_999"));
    }

    /// Counting [`Read`] wrapper used by unit tests to prove early stream termination.
    struct CountingReader<R> {
        inner: R,
        bytes_read: Rc<std::cell::Cell<usize>>,
    }

    impl<R: Read> Read for CountingReader<R> {
        /// Reads from the wrapped reader and records cumulative bytes pulled.
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.bytes_read.set(self.bytes_read.get().saturating_add(n));
            Ok(n)
        }
    }

    /// Verifies >1,024 distinct anchors across multi-document `---` boundaries halt cleanly,
    /// while `<= 1,024` anchors work identically and cross-document aliases do not resolve doc-1 anchors.
    #[test]
    fn multi_doc_stream_exceeding_1024_total_anchors_halts_cleanly() {
        // 5 documents x 300 distinct anchors = 1,500 > MAX_YAML_ANCHORS (1,024).
        let mut yaml = String::new();
        for doc in 0..5 {
            yaml.push_str("---\n");
            for idx in 0..300 {
                yaml.push_str(&format!("k_{idx}: &d{doc}_a{idx} {idx}\n"));
            }
        }

        let out = profile_yaml_reader(Cursor::new(yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(out.shape.truncated);
        assert!(out.shape.metadata_cap_hit);
        assert!(!out.shape.scan_cap_hit);
        assert!(
            out.shape
                .diagnostics
                .iter()
                .any(|d| d.code == "metadata_cap_exceeded")
        );
        // Anchor 1,025 occurs in document 4 (index 124), so document 5 is never reached.
        assert_eq!(out.document_count, 4);
        assert!(out.total_scalars <= MAX_YAML_ANCHORS as u64);

        // Positive invariant: <= 1,024 total anchors across documents completes without truncation.
        let mut ok_yaml = String::new();
        for doc in 0..4 {
            ok_yaml.push_str("---\n");
            for idx in 0..256 {
                ok_yaml.push_str(&format!("k_{idx}: &ok{doc}_{idx} {idx}\n"));
            }
        }
        let ok_out =
            profile_yaml_reader(Cursor::new(ok_yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(ok_out.document_count, 4);
        assert!(!ok_out.shape.truncated);
        assert!(!ok_out.shape.metadata_cap_hit);

        // Positive invariant: cross-document alias does not resolve doc-1 anchor shape.
        let cross_doc = "---\na: &shared\n  nested: 1\n---\nb: *shared\n";
        let cross_out =
            profile_yaml_reader(Cursor::new(cross_doc.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(cross_out.document_count, 2);
        assert!(!cross_out.shape.truncated);
        let ShapeProfile::MultiDoc { documents, .. } = &cross_out.shape.profile else {
            panic!("expected MultiDoc for 2-document YAML");
        };
        let ShapeNode::Object { fields, .. } = &documents[1] else {
            panic!("expected second doc root Object");
        };
        assert!(matches!(
            fields["b"].shape,
            ShapeNode::Scalar {
                value_type: CanonicalType::Null,
                ..
            }
        ));
    }

    /// Asserts that `out` halted cleanly on the anchor/alias name cap with the dedicated diagnostic.
    fn assert_anchor_name_cap_diagnostic(out: &YamlShapeOutput, label: &str) {
        assert!(out.shape.truncated, "{label}: expected truncated = true");
        assert!(
            out.shape.metadata_cap_hit,
            "{label}: expected metadata_cap_hit = true"
        );
        assert!(
            !out.shape.scan_cap_hit,
            "{label}: expected scan_cap_hit = false"
        );
        let matching: Vec<_> = out
            .shape
            .diagnostics
            .iter()
            .filter(|d| d.code == "metadata_cap_exceeded")
            .collect();
        assert!(
            !matching.is_empty(),
            "{label}: expected metadata_cap_exceeded diagnostic, got {:?}",
            out.shape.diagnostics
        );
        assert!(
            matching
                .iter()
                .any(|d| d.message.contains("anchor or alias name")),
            "{label}: expected diagnostic mentioning 'anchor or alias name', got {matching:?}"
        );
        assert!(
            matching.iter().all(|d| !d.message.contains("anchor count")),
            "{label}: diagnostic must not misreport 'anchor count', got {matching:?}"
        );
    }

    /// Verifies an oversized 100 KiB `&anchor` or `*alias` name halts inside `Utf8CharStream`
    /// at `<= MAX_YAML_ANCHOR_NAME_BYTES + STREAM_CHUNK_BYTES` before parser allocation.
    #[test]
    fn oversized_anchor_name_halts_before_parser_allocation() {
        let huge_anchor = format!("ok: 1\nbad: &{} 2\n", "a".repeat(100_000));
        let anchor_bytes = Rc::new(std::cell::Cell::new(0usize));
        let reader = CountingReader {
            inner: Cursor::new(huge_anchor.as_bytes()),
            bytes_read: Rc::clone(&anchor_bytes),
        };
        let out = profile_yaml_reader(reader, STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(
            anchor_bytes.get() <= MAX_YAML_ANCHOR_NAME_BYTES + STREAM_CHUNK_BYTES,
            "stream read {} bytes before halting",
            anchor_bytes.get()
        );
        assert_anchor_name_cap_diagnostic(&out, "mapping value anchor");

        // Oversized alias name is blocked identically before Scanner::scan_anchor allocates it.
        let huge_alias = format!("ok: 1\nbad: *{}\n", "b".repeat(100_000));
        let alias_bytes = Rc::new(std::cell::Cell::new(0usize));
        let alias_reader = CountingReader {
            inner: Cursor::new(huge_alias.as_bytes()),
            bytes_read: Rc::clone(&alias_bytes),
        };
        let alias_out = profile_yaml_reader(alias_reader, STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(
            alias_bytes.get() <= MAX_YAML_ANCHOR_NAME_BYTES + STREAM_CHUNK_BYTES,
            "alias stream read {} bytes before halting",
            alias_bytes.get()
        );
        assert_anchor_name_cap_diagnostic(&alias_out, "mapping value alias");
    }

    /// Verifies valid YAML documents containing >10 KiB `&`/`*` spans inside double quotes,
    /// single quotes, block scalars, comments, plain scalars, and URLs complete cleanly with
    /// zero truncation and zero diagnostics.
    #[test]
    fn anchor_guard_positive_contexts_do_not_false_trigger() {
        let payload = "x".repeat(10_000);
        let stars = "*".repeat(10_500);
        let amps = "&".repeat(10_500);

        let cases: Vec<(&str, String)> = vec![
            ("double-quoted leading &", format!("val: \"&{payload}\"\n")),
            (
                "double-quoted interior & and escaped quote",
                format!(
                    "a: \"prefix &{payload}\"\n\
                     b: \"escaped \\\" &{payload}\"\n\
                     c: \"multi\n  &{payload}\n  *{payload}\"\n"
                ),
            ),
            (
                "single-quoted leading * and doubled-quote escape",
                format!(
                    "glob: '*{payload}'\n\
                     val: 'it''s &{payload}'\n\
                     multi: 'line 1\n  &{payload}\n  *{payload}'\n"
                ),
            ),
            (
                "literal block scalar with & and * lines",
                format!("text: |\n  &{payload}\n  *{payload}\nafter: ok\n"),
            ),
            (
                "folded, explicit indent, and chomped block scalars",
                format!(
                    "folded: >\n  &{payload}\n  *{payload}\n\
                     explicit: |2\n    &{payload}\n  *{payload}\n\
                     chomped: |- # header comment {stars}\n  &{payload}\n\
                     done: true\n"
                ),
            ),
            (
                "full-line and inline >10 KiB comments",
                format!("# {stars}\nkey: val # {amps}\nnext: 1\n"),
            ),
            (
                "plain-scalar interior & and *",
                format!(
                    "plain: prefix &{payload}\n\
                     plain2: prefix *{payload}\n\
                     apostrophe: it's &{payload}\n\
                     brackets: see [1, &{payload}\n"
                ),
            ),
            (
                "URL with colon, comma, and ampersand",
                format!("url: https://example.com/path?a=1,&b={payload}\n"),
            ),
            (
                "BOM and CRLF line endings with block scalar and quotes",
                format!(
                    "\u{FEFF}val: \"&{payload}\"\r\n\
                     text: |\r\n  &{payload}\r\n  *{payload}\r\n\
                     after: ok\r\n"
                ),
            ),
            (
                "anchor and tag preceding quoted/block values with &",
                format!(
                    "a: &short_ok \"&{payload}\"\n\
                     b: !custom \"&{payload}\"\n\
                     c: &blk_ok |\n  &{payload}\n\
                     ref_a: *short_ok\n"
                ),
            ),
        ];

        for (label, yaml) in cases {
            let out = profile_yaml_reader(Cursor::new(yaml.as_bytes()), STREAM_SCAN_CAP_BYTES)
                .unwrap_or_else(|err| panic!("{label}: unexpected parse error: {err}"));
            assert_eq!(out.document_count, 1, "{label}: expected 1 document");
            assert!(!out.shape.truncated, "{label}: expected truncated = false");
            assert!(
                !out.shape.metadata_cap_hit,
                "{label}: expected metadata_cap_hit = false"
            );
            assert!(
                !out.shape.scan_cap_hit,
                "{label}: expected scan_cap_hit = false"
            );
            assert!(
                out.shape.diagnostics.is_empty(),
                "{label}: expected zero diagnostics, got {:?}",
                out.shape.diagnostics
            );
        }
    }

    /// Verifies genuine oversized YAML `&anchor` and `*alias` tokens across all YAML 1.2
    /// node-start positions halt cleanly in O(1) memory with the dedicated anchor-name diagnostic.
    #[test]
    fn anchor_guard_negative_genuine_oversized_anchors_and_aliases_halt() {
        let huge_100k = "a".repeat(100_000);
        let huge_10k = "z".repeat(10_000);

        // Top-level 100 KiB &anchor and *alias prove O(1) early stream stop.
        for (label, input) in [
            ("top-level &<100k>", format!("&{huge_100k} val\n")),
            ("top-level *<100k>", format!("*{huge_100k}\n")),
            ("BOM top-level &<100k>", format!("\u{FEFF}&{huge_100k} 1\n")),
        ] {
            let bytes_read = Rc::new(std::cell::Cell::new(0usize));
            let reader = CountingReader {
                inner: Cursor::new(input.as_bytes()),
                bytes_read: Rc::clone(&bytes_read),
            };
            let out = profile_yaml_reader(reader, STREAM_SCAN_CAP_BYTES).unwrap();
            assert!(
                bytes_read.get() <= MAX_YAML_ANCHOR_NAME_BYTES + STREAM_CHUNK_BYTES,
                "{label}: read {} bytes before halting",
                bytes_read.get()
            );
            assert_anchor_name_cap_diagnostic(&out, label);
        }

        let cases: Vec<(&str, String)> = vec![
            ("mapping value &<10k>", format!("k: &{huge_10k} v\n")),
            ("sequence item - &<10k>", format!("- &{huge_10k} v\n")),
            (
                "flow sequence [a, &<10k> b]",
                format!("[a, &{huge_10k} b]\n"),
            ),
            (
                "flow mapping {{a: &<10k> b}}",
                format!("{{a: &{huge_10k} b}}\n"),
            ),
            (
                "compact JSON-like flow mapping {{\"a\":&<10k> b}}",
                format!("{{\"a\":&{huge_10k} b}}\n"),
            ),
            (
                "tagged node k: !mytag &<10k> v",
                format!("k: !mytag &{huge_10k} v\n"),
            ),
            (
                "verbatim tag k: !<tag:example.com,2000:t> &<10k> v",
                format!("k: !<tag:example.com,2000:t> &{huge_10k} v\n"),
            ),
            (
                "anchor immediately after block scalar dedent",
                format!("text: |\n  &{huge_10k}\nnext: &{huge_10k} boom\n"),
            ),
            (
                "anchor immediately after indented block scalar dedent",
                format!("root:\n  text: |\n    &{huge_10k}\n  next: &{huge_10k} boom\n"),
            ),
            (
                "anchor immediately after empty block scalar",
                format!("empty: |\nnext: &{huge_10k} boom\n"),
            ),
            (
                "anchor after CRLF block scalar dedent",
                format!("text: |\r\n  &{huge_10k}\r\nnext: &{huge_10k} boom\r\n"),
            ),
            (
                "anchor after root block scalar closed by document marker",
                format!("--- |\n&{huge_10k}\n---\n&{huge_10k} v\n"),
            ),
        ];

        for (label, yaml) in cases {
            let out = profile_yaml_reader(Cursor::new(yaml.as_bytes()), STREAM_SCAN_CAP_BYTES)
                .unwrap_or_else(|err| panic!("{label}: unexpected parse error: {err}"));
            assert_anchor_name_cap_diagnostic(&out, label);
        }
    }

    /// Verifies long URLs, quoted strings with `&`, block-scalar prose, and normal anchors/aliases
    /// parse cleanly without false-triggering the anchor-name length guard.
    #[test]
    fn url_and_quoted_ampersands_do_not_false_trigger_anchor_guard() {
        let long_query = "x".repeat(6_000);
        let yaml = format!(
            "plain_url: https://example.com/search?a=1&b={long_query}&c=3\n\
             quoted_url: \"https://example.com/api?k=1&v={long_query}\"\n\
             double_quoted: \"prefix&{long_query}\"\n\
             single_quoted: 'prefix&{long_query}'\n\
             quoted_amp_words: \"Tom & Jerry & friends\"\n\
             base: &normal_anchor\n  flag: true\n\
             copy: *normal_anchor\n\
             notes: |\n  * bullet item one\n  & leading ampersand prose\n"
        );

        let out = profile_yaml_reader(Cursor::new(yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert_eq!(out.document_count, 1);
        assert!(!out.shape.truncated);
        assert!(!out.shape.metadata_cap_hit);
        assert!(!out.shape.scan_cap_hit);
        assert!(out.shape.diagnostics.is_empty());

        // Collapsed Map and MAX_OBJECT_KEYS-capped mappings also skip pending_key retention cleanly.
        let mut map_yaml = String::new();
        for i in 0..100 {
            map_yaml.push_str(&format!("entry_{i}: {i}\n"));
        }
        let map_out =
            profile_yaml_reader(Cursor::new(map_yaml.as_bytes()), STREAM_SCAN_CAP_BYTES).unwrap();
        assert!(!map_out.shape.truncated);
        assert!(matches!(
            map_out.shape.profile,
            ShapeProfile::Tree {
                root: ShapeNode::Map { key_count: 100, .. },
                truncated: false
            }
        ));
    }
}
