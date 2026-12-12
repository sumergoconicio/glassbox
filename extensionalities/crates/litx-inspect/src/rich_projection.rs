//! Module: glassbox-inspect private rich Markdown projection and shared source budgeting.
//! File: rich_projection.rs.
//! Responsibility: Define the format-agnostic private rich AST, enforce one shared source
//! character/token budget across plain text and rich Markdown with referenced note definitions,
//! and serialize safe authentic GitHub-Flavored Markdown (GFM).

use crate::reports::ContentUnit;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Default per-unit source character ceiling enforced during unified budgeting.
pub const MAX_UNIT_CHARS: usize = 65_536;

/// Typed inline rich-content span kept independent of upstream parser ASTs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RichInline {
    /// Literal source text to be escaped according to Markdown output context.
    Text(String),
    /// Bold / strong emphasis wrapping nested inline spans.
    Bold(Vec<RichInline>),
    /// Italic / emphasis wrapping nested inline spans.
    Italic(Vec<RichInline>),
    /// Strikethrough emphasis wrapping nested inline spans.
    Strikethrough(Vec<RichInline>),
    /// Inline monospace code span with literal source code.
    Code(String),
    /// Inline mathematical expression in TeX/LaTeX notation.
    Math(String),
    /// Hyperlink with typed label spans, destination URL, and optional title.
    Link {
        /// Visible inline link label spans.
        text: Vec<RichInline>,
        /// Link destination URL or URI reference.
        url: String,
        /// Optional advisory title text.
        title: Option<String>,
    },
    /// Reference to a footnote or endnote definition.
    NoteRef {
        /// Stable internal note identifier matched against [`RichNote::id`].
        id: String,
        /// Display label rendered inside `[^label]`.
        label: String,
    },
    /// Hard line break within a paragraph or table cell.
    LineBreak,
    /// Soft line break normalized to whitespace in prose.
    SoftBreak,
}

/// One list item supporting optional GFM task checkboxes and nested blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichListItem {
    /// Optional task-list state (`Some(true)` -> `[x]`, `Some(false)` -> `[ ]`, `None` -> ordinary item).
    pub checked: Option<bool>,
    /// Nested block content inside the list item (paragraphs, nested lists, quotes, code, etc.).
    pub blocks: Vec<RichBlock>,
}

/// One cell inside a [`RichTable`], tracking merge spans and covered placeholders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichTableCell {
    /// Typed inline content for the cell (ignored when `is_covered` is `true`).
    pub inlines: Vec<RichInline>,
    /// Horizontal column span (`1` for ordinary cells).
    pub col_span: usize,
    /// Vertical row span (`1` for ordinary cells).
    pub row_span: usize,
    /// Whether this grid slot is covered by an earlier merged origin cell and must emit empty.
    pub is_covered: bool,
}

impl RichTableCell {
    /// Creates an ordinary unmerged cell containing one literal text span.
    ///
    /// Accepts any string-convertible text value. Returns a `1x1` uncovered
    /// [`RichTableCell`]. Performs no I/O and cannot fail.
    pub fn plain(text: impl Into<String>) -> Self {
        let text = text.into();
        let inlines = if text.is_empty() {
            Vec::new()
        } else {
            vec![RichInline::Text(text)]
        };
        Self {
            inlines,
            col_span: 1,
            row_span: 1,
            is_covered: false,
        }
    }

    /// Creates an ordinary unmerged cell from typed inline spans.
    ///
    /// Accepts a vector of [`RichInline`] spans. Returns a `1x1` uncovered
    /// [`RichTableCell`]. Performs no I/O and cannot fail.
    pub fn from_inlines(inlines: Vec<RichInline>) -> Self {
        Self {
            inlines,
            col_span: 1,
            row_span: 1,
            is_covered: false,
        }
    }

    /// Creates a covered placeholder cell occupied by an earlier merged origin cell.
    ///
    /// Accepts no parameters. Returns an empty [`RichTableCell`] with
    /// `is_covered = true`. Performs no I/O and cannot fail.
    pub fn covered() -> Self {
        Self {
            inlines: Vec::new(),
            col_span: 1,
            row_span: 1,
            is_covered: true,
        }
    }
}

/// Typed table with separate header and body rows supporting merged cells.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RichTable {
    /// Header rows (the first row forms the GFM pipe-table header; extra header rows follow the separator).
    pub headers: Vec<Vec<RichTableCell>>,
    /// Data rows following the header and separator.
    pub rows: Vec<Vec<RichTableCell>>,
}

/// Footnote or endnote definition associated with one or more [`RichInline::NoteRef`] spans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichNote {
    /// Stable identifier matched by [`RichInline::NoteRef::id`].
    pub id: String,
    /// Display label rendered inside `[^label]: ...`.
    pub label: String,
    /// Block content forming the note definition body.
    pub blocks: Vec<RichBlock>,
}

/// Typed block-level rich document node independent of upstream parser crates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RichBlock {
    /// Section heading with level `1..=6` and inline spans.
    Heading {
        /// Heading depth (clamped to `1..=6` during rendering).
        level: u8,
        /// Inline spans forming the heading text.
        inlines: Vec<RichInline>,
    },
    /// Prose paragraph containing inline spans.
    Paragraph(Vec<RichInline>),
    /// Ordered or unordered list containing nested [`RichListItem`] entries.
    List {
        /// `true` for numbered lists, `false` for bulleted lists.
        ordered: bool,
        /// Starting ordinal for ordered lists (defaults to `1` when zero).
        start: usize,
        /// List items in source order.
        items: Vec<RichListItem>,
    },
    /// Block quote wrapping nested blocks.
    BlockQuote(Vec<RichBlock>),
    /// Fenced code block with optional language tag and literal code body.
    CodeBlock {
        /// Optional language identifier placed on the opening fence.
        language: Option<String>,
        /// Raw code body.
        code: String,
    },
    /// Display math block rendered inside `$$ ... $$`.
    MathBlock(String),
    /// Structured table rendered as a complete GFM pipe table.
    Table(RichTable),
    /// Horizontal thematic break (`---`).
    ThematicBreak,
}

/// Retained rich representation for one selected native unit.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RichUnitFragment {
    /// One-based original source unit ordinal matching `ContentUnit.unit_index`.
    pub unit_index: usize,
    /// Typed rich blocks belonging to this unit.
    pub blocks: Vec<RichBlock>,
    /// Retained notes owned/referenced by this unit (deduplicated by `id`).
    pub notes: Vec<RichNote>,
    /// Suppresses outer `bodymatter:v1` marker emission for this unit
    /// (for example `true` on binary PPT/PPS/POT single-document decks).
    pub suppress_marker: bool,
}

/// Structural list-item rendering context preserved independently of 1:1 source-unit identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichListContext {
    /// Zero-based list nesting depth (`ilvl` in DOCX; 0 = top-level, 1 = nested child).
    pub depth: usize,
    /// True when this unit is a continuation segment of a list item split by an explicit
    /// mid-paragraph page break; renders as an indented continuation paragraph, not a new bullet.
    pub is_continuation: bool,
    /// True for ordered list items (`decimal`, `lowerLetter`, etc.), false for bulleted/checkbox items.
    pub ordered: bool,
    /// Pre-selection 1-based item ordinal within `(list_group_id, depth)`.
    pub item_number: usize,
    /// Stable list group identifier (e.g. `docx-num:<numId>`) preserving nesting continuity
    /// across adjacent units and intervening explicit page-break markers.
    pub list_group_id: Option<String>,
}

/// Private rich projection companion attached to an extraction report without altering v3 JSON.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RichCompanion {
    /// Retained rich fragments keyed by one-based original `unit_index`.
    pub fragments: BTreeMap<usize, RichUnitFragment>,
    /// Document-level retained note definitions (deduplicated by `id`).
    pub notes: Vec<RichNote>,
    /// Optional per-unit list rendering context keyed by one-based original `unit_index`.
    pub list_contexts: BTreeMap<usize, RichListContext>,
}

impl RichCompanion {
    /// Creates an empty [`RichCompanion`] with no fragments or notes.
    ///
    /// Accepts no parameters. Returns an empty companion. Performs no I/O and cannot fail.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reports whether this companion carries neither unit fragments nor notes.
    ///
    /// Accepts `&self`. Returns `true` when both `fragments` and `notes` are empty.
    /// Performs no I/O and cannot fail.
    pub fn is_empty(&self) -> bool {
        self.fragments.is_empty() && self.notes.is_empty()
    }

    /// Inserts or replaces one unit fragment keyed by its one-based `unit_index`.
    ///
    /// Accepts an owned [`RichUnitFragment`]. Returns unit after storing the
    /// fragment under `fragment.unit_index`. Performs no I/O and cannot fail.
    pub fn insert_fragment(&mut self, fragment: RichUnitFragment) {
        self.fragments.insert(fragment.unit_index, fragment);
    }

    /// Looks up an immutable fragment for a one-based `unit_index`.
    ///
    /// Accepts a one-based `unit_index`. Returns `Some(&RichUnitFragment)` when
    /// present, else `None`. Performs no I/O and cannot fail.
    pub fn get_fragment(&self, unit_index: usize) -> Option<&RichUnitFragment> {
        self.fragments.get(&unit_index)
    }

    /// Looks up a mutable fragment for a one-based `unit_index`.
    ///
    /// Accepts a one-based `unit_index`. Returns `Some(&mut RichUnitFragment)`
    /// when present, else `None`. Performs no I/O and cannot fail.
    pub fn get_fragment_mut(&mut self, unit_index: usize) -> Option<&mut RichUnitFragment> {
        self.fragments.get_mut(&unit_index)
    }

    /// Inserts or replaces a [`RichListContext`] for one one-based `unit_index`.
    ///
    /// Accepts a one-based `unit_index` and owned [`RichListContext`]. Returns
    /// unit after recording the streaming list metadata. Performs no I/O and
    /// cannot fail.
    pub fn insert_list_context(&mut self, unit_index: usize, context: RichListContext) {
        self.list_contexts.insert(unit_index, context);
    }

    /// Looks up an immutable [`RichListContext`] for one one-based `unit_index`.
    ///
    /// Accepts a one-based `unit_index`. Returns `Some(&RichListContext)` when
    /// present, else `None`. Performs no I/O and cannot fail.
    pub fn get_list_context(&self, unit_index: usize) -> Option<&RichListContext> {
        self.list_contexts.get(&unit_index)
    }

    /// Adds a document-level [`RichNote`] if its `id` is not already present.
    ///
    /// Accepts a [`RichNote`]. Returns unit after deduplicating by `note.id`.
    /// Performs no I/O and cannot fail.
    pub fn add_note(&mut self, note: RichNote) {
        if !self.notes.iter().any(|existing| existing.id == note.id) {
            self.notes.push(note);
        }
    }

    /// Finds a document-level [`RichNote`] by its stable `id`.
    ///
    /// Accepts a note identifier slice. Returns `Some(&RichNote)` when found,
    /// else `None`. Performs no I/O and cannot fail.
    pub fn find_note(&self, id: &str) -> Option<&RichNote> {
        self.notes.iter().find(|note| note.id == id)
    }
}

/// Source character and token budget configuration for unified plain + rich budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceBudget {
    /// Maximum source Unicode scalars retained across the operation.
    pub max_chars: usize,
    /// Optional maximum whitespace-separated source words retained across the operation.
    pub max_tokens: Option<usize>,
    /// Per-unit source Unicode scalar ceiling (defaults to [`MAX_UNIT_CHARS`] = 65,536).
    pub per_unit_char_ceiling: usize,
}

impl SourceBudget {
    /// Creates a [`SourceBudget`] with the standard 65,536-character per-unit ceiling.
    ///
    /// Accepts caller `max_chars` and optional `max_tokens`. Returns a budget
    /// enforcing both caller limits and [`MAX_UNIT_CHARS`]. Performs no I/O and
    /// cannot fail.
    pub fn new(max_chars: usize, max_tokens: Option<usize>) -> Self {
        Self {
            max_chars,
            max_tokens,
            per_unit_char_ceiling: MAX_UNIT_CHARS,
        }
    }
}

impl Default for SourceBudget {
    /// Creates default extraction limits (64 MiB chars, no token cap, 65,536-char per-unit ceiling).
    ///
    /// Accepts no parameters. Returns default [`SourceBudget`]. Performs no I/O and cannot fail.
    fn default() -> Self {
        Self::new(64 << 20, None)
    }
}

/// Exact source-retention metrics produced by the unified budgeting pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BudgetTelemetry {
    /// `true` when any source text, block, table row, or referenced note was truncated or omitted.
    pub truncated: bool,
    /// Total retained source Unicode scalars (unit body plus newly charged note bodies).
    pub retained_chars: usize,
    /// Total retained whitespace-separated source tokens (unit body plus newly charged note bodies).
    pub retained_tokens: usize,
    /// Identifiers of notes newly retained and charged during this pass, in first-reference order.
    pub retained_note_ids: Vec<String>,
}

/// Unified budgeting result pairing plain text and retained rich AST for one unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetedUnit {
    /// Clean plain-text rendering derived from the exact retained source content and notes.
    pub plain_text: String,
    /// Retained typed rich fragment ready for GFM serialization.
    pub fragment: RichUnitFragment,
    /// Exact retention counters and truncation status.
    pub telemetry: BudgetTelemetry,
}

/// Mutable document-wide state shared across sequential unit budgeting passes.
#[derive(Debug, Clone, Default)]
pub struct DocumentBudgetState {
    /// Remaining document-wide source character budget.
    pub remaining_chars: usize,
    /// Remaining document-wide whitespace-word token budget, if constrained.
    pub remaining_tokens: Option<usize>,
    /// Per-unit source character ceiling (defaults to [`MAX_UNIT_CHARS`]).
    pub per_unit_char_ceiling: usize,
    /// Retained note definitions already charged once on their first surviving reference.
    pub charged_notes: BTreeMap<String, RichNote>,
    /// Deterministic first-reference ordering of all charged note IDs.
    pub charged_note_order: Vec<String>,
}

impl DocumentBudgetState {
    /// Initializes shared document budgeting state from a [`SourceBudget`].
    ///
    /// Accepts a [`SourceBudget`]. Returns a fresh [`DocumentBudgetState`] with
    /// zero charged notes. Performs no I/O and cannot fail.
    pub fn new(budget: SourceBudget) -> Self {
        Self {
            remaining_chars: budget.max_chars,
            remaining_tokens: budget.max_tokens,
            per_unit_char_ceiling: budget.per_unit_char_ceiling,
            charged_notes: BTreeMap::new(),
            charged_note_order: Vec::new(),
        }
    }

    /// Returns all charged document notes in deterministic first-reference order.
    ///
    /// Accepts `&self`. Returns a deduplicated vector of retained [`RichNote`]
    /// definitions. Performs no I/O and cannot fail.
    pub fn retained_notes(&self) -> Vec<RichNote> {
        self.charged_note_order
            .iter()
            .filter_map(|id| self.charged_notes.get(id).cloned())
            .collect()
    }
}

/// Internal budget cursor with rollback checkpoints for atomic block, list, table, and note retention.
#[derive(Debug, Clone)]
struct BudgetCursor {
    chars_remaining: usize,
    tokens_remaining: Option<usize>,
    retained_chars: usize,
    retained_tokens: usize,
    truncated: bool,
    in_word: bool,
    charged_notes: BTreeMap<String, RichNote>,
    unit_retained_note_ids: Vec<String>,
    reserved_unit_notes: usize,
    active_notes: BTreeSet<String>,
}

impl BudgetCursor {
    /// Creates a cursor bounded by one unit's effective character and token limits.
    ///
    /// Accepts per-unit remaining chars, optional remaining tokens, and already-charged
    /// note map. Returns a fresh cursor starting outside a word. Cannot fail.
    fn new(
        unit_chars: usize,
        tokens_remaining: Option<usize>,
        already_charged: &BTreeMap<String, RichNote>,
    ) -> Self {
        Self {
            chars_remaining: unit_chars,
            tokens_remaining,
            retained_chars: 0,
            retained_tokens: 0,
            truncated: false,
            in_word: false,
            charged_notes: already_charged.clone(),
            unit_retained_note_ids: Vec::new(),
            reserved_unit_notes: 0,
            active_notes: BTreeSet::new(),
        }
    }

    /// Reports whether either the character or token budget is completely exhausted.
    ///
    /// Accepts `&self`. Returns `true` when zero characters or zero tokens remain.
    /// Cannot fail.
    fn is_exhausted(&self) -> bool {
        self.chars_remaining == 0 || self.tokens_remaining == Some(0)
    }

    /// Ends the current word at a structural boundary (block, cell, or break).
    ///
    /// Accepts `&mut self`. Returns unit. Cannot fail.
    fn end_word(&mut self) {
        self.in_word = false;
    }

    /// Reserves `count` structural separator characters (such as block `\n\n`,
    /// list `\n`, table `\t`/`\n`, or break characters) without consuming a word token.
    ///
    /// Accepts `count`. Ends any active word boundary. Returns `true` and
    /// charges `count` characters when `self.chars_remaining >= count`; returns
    /// `false` without mutating remaining characters when insufficient budget
    /// remains. Cannot fail.
    fn consume_separators(&mut self, count: usize) -> bool {
        self.end_word();
        if self.chars_remaining < count {
            return false;
        }
        self.chars_remaining -= count;
        self.retained_chars += count;
        true
    }

    /// Consumes a normalized source text string against remaining char and token limits.
    ///
    /// Accepts raw source text (normalized to `\n` and `U+FFFD` before charging).
    /// Returns `(retained_text, clipped)` where `clipped` is `true` if any
    /// character or word was dropped. Trailing whitespace before a token-limit
    /// cutoff is never retained or charged, matching `selection.rs` word limits.
    /// Cannot fail.
    fn consume_text(&mut self, raw: &str) -> (String, bool) {
        let normalized = normalize_source_text(raw);
        if normalized.is_empty() {
            return (String::new(), false);
        }

        let mut out = String::with_capacity(normalized.len());
        let mut pending_ws = String::new();
        let mut pending_ws_chars = 0usize;
        let mut clipped = false;

        for ch in normalized.chars() {
            if ch.is_whitespace() {
                // Buffer whitespace until we know whether another word follows
                // within the token budget (so token truncation drops trailing
                // space just like `selection::truncate_tokens`).
                if self.chars_remaining > pending_ws_chars {
                    pending_ws.push(ch);
                    pending_ws_chars += 1;
                    self.in_word = false;
                } else {
                    clipped = true;
                    break;
                }
            } else {
                if !self.in_word && self.tokens_remaining == Some(0) {
                    clipped = true;
                    break;
                }
                let needed_chars = pending_ws_chars + 1;
                if self.chars_remaining < needed_chars {
                    // Commit any leading whitespace that fits if we are truncating
                    // mid-stream on character budget, only when already retaining text.
                    let can_take_ws = self.chars_remaining.min(pending_ws_chars);
                    if can_take_ws > 0 && !out.is_empty() {
                        for ws in pending_ws.chars().take(can_take_ws) {
                            out.push(ws);
                        }
                        self.chars_remaining -= can_take_ws;
                        self.retained_chars += can_take_ws;
                    }
                    pending_ws.clear();
                    pending_ws_chars = 0;
                    clipped = true;
                    break;
                }
                if pending_ws_chars > 0 {
                    out.push_str(&pending_ws);
                    self.chars_remaining -= pending_ws_chars;
                    self.retained_chars += pending_ws_chars;
                    pending_ws.clear();
                    pending_ws_chars = 0;
                }
                if !self.in_word {
                    if let Some(rem) = &mut self.tokens_remaining {
                        *rem -= 1;
                    }
                    self.retained_tokens += 1;
                    self.in_word = true;
                }
                out.push(ch);
                self.chars_remaining -= 1;
                self.retained_chars += 1;
            }
        }

        if !clipped && pending_ws_chars > 0 && self.tokens_remaining != Some(0) {
            out.push_str(&pending_ws);
            self.chars_remaining -= pending_ws_chars;
            self.retained_chars += pending_ws_chars;
        }

        if clipped {
            self.truncated = true;
        }
        (out, clipped)
    }
}

/// Runs the unified source budget over one [`RichUnitFragment`] with standalone limits.
///
/// Accepts a rich unit fragment, optional document-level note definitions, and
/// a [`SourceBudget`]. Returns a [`BudgetedUnit`] containing the matching plain
/// text, cleanly closed retained rich fragment, and exact [`BudgetTelemetry`].
/// Performs no I/O and cannot fail.
pub fn budget_unit_fragment(
    fragment: &RichUnitFragment,
    doc_notes: &[RichNote],
    budget: SourceBudget,
) -> BudgetedUnit {
    let mut state = DocumentBudgetState::new(budget);
    budget_unit_fragment_shared(fragment, doc_notes, &mut state)
}

/// Runs the unified source budget over one [`RichUnitFragment`] against shared document state.
///
/// Accepts a rich unit fragment, document-level note definitions, and mutable
/// [`DocumentBudgetState`] (carrying remaining char/token budgets and already-charged
/// note IDs). Enforces the per-unit character ceiling alongside stricter caller
/// limits, charges each referenced note definition at most once on its first
/// surviving reference, and derives both plain text and retained rich AST from
/// the exact same retained source content. Performs no I/O and cannot fail.
pub fn budget_unit_fragment_shared(
    fragment: &RichUnitFragment,
    doc_notes: &[RichNote],
    state: &mut DocumentBudgetState,
) -> BudgetedUnit {
    let unit_char_limit = state.remaining_chars.min(state.per_unit_char_ceiling);
    let mut cursor = BudgetCursor::new(
        unit_char_limit,
        state.remaining_tokens,
        &state.charged_notes,
    );

    let retained_blocks = budget_blocks(&fragment.blocks, &fragment.notes, doc_notes, &mut cursor);

    let mut unit_notes = Vec::with_capacity(cursor.unit_retained_note_ids.len());
    for note_id in &cursor.unit_retained_note_ids {
        if let Some(note) = cursor.charged_notes.get(note_id) {
            unit_notes.push(note.clone());
            if !state.charged_notes.contains_key(note_id) {
                state.charged_notes.insert(note_id.clone(), note.clone());
                state.charged_note_order.push(note_id.clone());
            }
        }
    }

    state.remaining_chars = state.remaining_chars.saturating_sub(cursor.retained_chars);
    if let Some(rem) = &mut state.remaining_tokens {
        *rem = rem.saturating_sub(cursor.retained_tokens);
    }

    let retained_fragment = RichUnitFragment {
        unit_index: fragment.unit_index,
        blocks: retained_blocks,
        notes: unit_notes,
        suppress_marker: fragment.suppress_marker,
    };
    let plain_text = render_plain_fragment(&retained_fragment);
    let telemetry = BudgetTelemetry {
        truncated: cursor.truncated,
        retained_chars: cursor.retained_chars,
        retained_tokens: cursor.retained_tokens,
        retained_note_ids: cursor.unit_retained_note_ids,
    };

    BudgetedUnit {
        plain_text,
        fragment: retained_fragment,
        telemetry,
    }
}

/// Applies one shared source budget across a slice of [`ContentUnit`] records and their [`RichCompanion`].
///
/// Accepts mutable `units`, mutable `companion`, caller `max_chars`, and optional
/// `max_tokens`. For each rowless unit with an attached fragment, updates both
/// `unit.text` and the retained [`RichUnitFragment`] from one unified pass and
/// marks clipped units [`crate::reports::Completeness::Partial`]. Deduplicates
/// document-level `companion.notes` to retain only referenced definitions.
/// Returns `true` when any unit was truncated. Performs no I/O and cannot fail.
pub fn budget_companion(
    units: &mut [ContentUnit],
    companion: &mut RichCompanion,
    max_chars: usize,
    max_tokens: Option<usize>,
) -> bool {
    let mut state = DocumentBudgetState::new(SourceBudget::new(max_chars, max_tokens));
    let doc_notes = companion.notes.clone();
    let mut any_truncated = false;

    for unit in units.iter_mut() {
        if !unit.rows.is_empty() {
            continue;
        }
        let Ok(unit_index) = usize::try_from(unit.unit_index) else {
            continue;
        };
        let Some(fragment) = companion.fragments.get(&unit_index).cloned() else {
            continue;
        };
        let budgeted = budget_unit_fragment_shared(&fragment, &doc_notes, &mut state);
        unit.text = Some(budgeted.plain_text);
        if budgeted.telemetry.truncated {
            unit.completeness = crate::reports::Completeness::Partial;
            any_truncated = true;
        }
        companion.fragments.insert(unit_index, budgeted.fragment);
    }

    companion.notes = state.retained_notes();
    any_truncated
}

/// Budgets a sequence of [`RichBlock`] nodes in source order under `cursor`.
///
/// Accepts source blocks, unit-local note definitions, document-level note
/// definitions, and the mutable [`BudgetCursor`]. Reserves `"\n\n"` (2 chars)
/// between consecutive retained blocks that render plain text with checkpoint
/// rollback so plain-text rendering never exceeds `max_chars`. Scans remaining
/// sibling blocks whenever the cursor is exhausted so omitted visible content
/// always records `cursor.truncated = true`. Returns the retained, syntactically
/// complete blocks. Cannot fail.
fn budget_blocks(
    blocks: &[RichBlock],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> Vec<RichBlock> {
    let mut out = Vec::new();
    let mut has_prev_plain_block = false;
    for (idx, block) in blocks.iter().enumerate() {
        cursor.end_word();
        if cursor.truncated {
            break;
        }
        if cursor.is_exhausted() {
            if blocks_have_unretained_for_cursor(&blocks[idx..], unit_notes, doc_notes, cursor) {
                cursor.truncated = true;
            }
            break;
        }
        if matches!(block, RichBlock::ThematicBreak) {
            out.push(RichBlock::ThematicBreak);
            continue;
        }
        let checkpoint = cursor.clone();
        let reserved_sep = if has_prev_plain_block {
            if !cursor.consume_separators(2) {
                *cursor = checkpoint;
                if blocks_have_unretained_for_cursor(&blocks[idx..], unit_notes, doc_notes, cursor)
                {
                    cursor.truncated = true;
                }
                break;
            }
            true
        } else {
            false
        };
        if let Some(retained) = budget_block(block, unit_notes, doc_notes, cursor) {
            if block_renders_plain(&retained) {
                has_prev_plain_block = true;
                out.push(retained);
            } else {
                if reserved_sep {
                    let was_truncated = cursor.truncated;
                    *cursor = checkpoint;
                    cursor.truncated = was_truncated;
                }
                out.push(retained);
            }
        } else {
            let was_truncated = cursor.truncated;
            if reserved_sep {
                *cursor = checkpoint;
            }
            cursor.truncated = was_truncated;
            if cursor.truncated {
                break;
            }
        }
    }
    out
}

/// Budgets a sequence of [`RichListItem`] entries under `cursor`, reserving `\n` item separators.
///
/// Accepts list items, unit/document note tables, and the mutable cursor.
/// Charges 1 separator char (`"\n"`) between consecutive non-empty items with
/// checkpoint rollback, and scans all remaining items whenever the budget is
/// exhausted so omitted visible items always record `cursor.truncated = true`.
/// Returns the retained list items. Cannot fail.
fn budget_list_items(
    items: &[RichListItem],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> Vec<RichListItem> {
    let mut retained_items = Vec::new();
    let mut has_prev_plain_item = false;
    for (idx, item) in items.iter().enumerate() {
        cursor.end_word();
        if cursor.truncated {
            break;
        }
        if cursor.is_exhausted() {
            if list_items_have_unretained_for_cursor(&items[idx..], unit_notes, doc_notes, cursor) {
                cursor.truncated = true;
            }
            break;
        }
        let checkpoint = cursor.clone();
        let reserved_sep = if has_prev_plain_item {
            if !cursor.consume_separators(1) {
                *cursor = checkpoint;
                if list_items_have_unretained_for_cursor(
                    &items[idx..],
                    unit_notes,
                    doc_notes,
                    cursor,
                ) {
                    cursor.truncated = true;
                }
                break;
            }
            true
        } else {
            false
        };
        let retained_item_blocks = budget_blocks(&item.blocks, unit_notes, doc_notes, cursor);
        let item_has_plain = retained_item_blocks.iter().any(block_renders_plain);
        if !retained_item_blocks.is_empty() && item_has_plain {
            has_prev_plain_item = true;
            retained_items.push(RichListItem {
                checked: item.checked,
                blocks: retained_item_blocks,
            });
        } else if !retained_item_blocks.is_empty() {
            if reserved_sep {
                let was_truncated = cursor.truncated;
                *cursor = checkpoint;
                cursor.truncated = was_truncated;
            }
            retained_items.push(RichListItem {
                checked: item.checked,
                blocks: retained_item_blocks,
            });
        } else {
            let was_truncated = cursor.truncated;
            if reserved_sep {
                *cursor = checkpoint;
            }
            cursor.truncated = was_truncated;
            if blocks_have_unretained_for_cursor(&item.blocks, unit_notes, doc_notes, cursor) {
                cursor.truncated = true;
                break;
            }
            if cursor.truncated {
                break;
            }
        }
    }
    retained_items
}

/// Budgets one [`RichBlock`] cleanly at construct boundaries.
///
/// Accepts one block, unit/document note tables, and the mutable cursor.
/// Returns `Some(retained_block)` when retained, or `None` when omitted because
/// the budget was exhausted. Cannot fail.
fn budget_block(
    block: &RichBlock,
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> Option<RichBlock> {
    match block {
        RichBlock::Heading { level, inlines } => {
            if cursor.is_exhausted() {
                if inlines_have_unretained_for_cursor(inlines, unit_notes, doc_notes, cursor) {
                    cursor.truncated = true;
                }
                return None;
            }
            let retained = budget_inlines(inlines, unit_notes, doc_notes, cursor);
            if retained.is_empty()
                && inlines_have_unretained_for_cursor(inlines, unit_notes, doc_notes, cursor)
            {
                cursor.truncated = true;
                None
            } else if retained.is_empty() {
                None
            } else {
                Some(RichBlock::Heading {
                    level: (*level).clamp(1, 6),
                    inlines: retained,
                })
            }
        }
        RichBlock::Paragraph(inlines) => {
            if cursor.is_exhausted() {
                if inlines_have_unretained_for_cursor(inlines, unit_notes, doc_notes, cursor) {
                    cursor.truncated = true;
                }
                return None;
            }
            let retained = budget_inlines(inlines, unit_notes, doc_notes, cursor);
            if retained.is_empty()
                && inlines_have_unretained_for_cursor(inlines, unit_notes, doc_notes, cursor)
            {
                cursor.truncated = true;
                None
            } else if retained.is_empty() {
                None
            } else {
                Some(RichBlock::Paragraph(retained))
            }
        }
        RichBlock::List {
            ordered,
            start,
            items,
        } => {
            let retained_items = budget_list_items(items, unit_notes, doc_notes, cursor);
            if retained_items.is_empty() {
                None
            } else {
                Some(RichBlock::List {
                    ordered: *ordered,
                    start: (*start).max(1),
                    items: retained_items,
                })
            }
        }
        RichBlock::BlockQuote(inner) => {
            if cursor.is_exhausted() {
                if blocks_have_unretained_for_cursor(inner, unit_notes, doc_notes, cursor) {
                    cursor.truncated = true;
                }
                return None;
            }
            let retained = budget_blocks(inner, unit_notes, doc_notes, cursor);
            if retained.is_empty() {
                None
            } else {
                Some(RichBlock::BlockQuote(retained))
            }
        }
        RichBlock::CodeBlock { language, code } => {
            let normalized = normalize_source_text(code);
            if cursor.is_exhausted() {
                if (cursor.chars_remaining == 0 && !normalized.is_empty())
                    || !normalized.trim().is_empty()
                {
                    cursor.truncated = true;
                }
                return None;
            }
            let (retained_code, clipped) = cursor.consume_text(&normalized);
            if retained_code.is_empty()
                && ((cursor.chars_remaining == 0 && !normalized.is_empty())
                    || !normalized.trim().is_empty())
            {
                cursor.truncated = true;
                return None;
            }
            if clipped {
                cursor.truncated = true;
            }
            Some(RichBlock::CodeBlock {
                language: language.clone(),
                code: retained_code,
            })
        }
        RichBlock::MathBlock(math) => {
            let normalized = normalize_source_text(math);
            if cursor.is_exhausted() {
                if (cursor.chars_remaining == 0 && !normalized.is_empty())
                    || !normalized.trim().is_empty()
                {
                    cursor.truncated = true;
                }
                return None;
            }
            let (retained_math, clipped) = cursor.consume_text(&normalized);
            if retained_math.is_empty()
                && ((cursor.chars_remaining == 0 && !normalized.is_empty())
                    || !normalized.trim().is_empty())
            {
                cursor.truncated = true;
                return None;
            }
            if clipped {
                cursor.truncated = true;
            }
            Some(RichBlock::MathBlock(retained_math))
        }
        RichBlock::Table(table) => {
            budget_table(table, unit_notes, doc_notes, cursor).map(RichBlock::Table)
        }
        RichBlock::ThematicBreak => {
            if cursor.truncated || cursor.is_exhausted() {
                None
            } else {
                Some(RichBlock::ThematicBreak)
            }
        }
    }
}

/// Budgets a [`RichTable`] while keeping the retained GFM table syntactically complete.
///
/// Accepts a source [`RichTable`], note lookup slices, and mutable [`BudgetCursor`].
/// Expands any unexpanded merge spans into a rectangular grid, charges `\t` column
/// separators and `\n` row separators against `cursor` so plain-text rendering never
/// exceeds `max_chars`, budgets the GFM header row, and commits body rows atomically
/// via cursor checkpoints so a truncation boundary never leaves a half-clipped or
/// dangling row. Returns `Some(retained_table)` or `None` when the budget cannot
/// admit even the header. Cannot fail.
fn budget_table(
    table: &RichTable,
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> Option<RichTable> {
    let (header_row, body_rows, col_count) = normalize_table_grid(table)?;
    let col_separators = col_count.saturating_sub(1);
    let has_any = if cursor.chars_remaining == 0 {
        row_has_content(&header_row, unit_notes, doc_notes)
            || body_rows
                .iter()
                .any(|row| row_has_content(row, unit_notes, doc_notes))
            || col_separators > 0
    } else {
        has_visible_table(table, unit_notes, doc_notes)
    };
    if cursor.is_exhausted() || cursor.chars_remaining < col_separators {
        if has_any || (cursor.chars_remaining < col_separators && col_separators > 0) {
            cursor.truncated = true;
        }
        return None;
    }

    let before_header = cursor.clone();
    if !cursor.consume_separators(col_separators) {
        *cursor = before_header;
        if has_any || col_separators > 0 {
            cursor.truncated = true;
        }
        return None;
    }
    let (retained_header, header_clipped) =
        budget_table_row(&header_row, col_count, unit_notes, doc_notes, cursor);
    let header_had_content = row_has_content(&header_row, unit_notes, doc_notes);
    let header_kept_content = row_has_content(&retained_header, unit_notes, doc_notes);
    if header_had_content && !header_kept_content {
        *cursor = before_header;
        cursor.truncated = true;
        return None;
    }

    let mut retained_rows = Vec::new();
    if header_clipped {
        if !body_rows.is_empty() {
            cursor.truncated = true;
        }
        return Some(RichTable {
            headers: vec![retained_header],
            rows: retained_rows,
        });
    }

    let body_row_separators = 1 + col_separators;
    for (row_idx, row) in body_rows.iter().enumerate() {
        if cursor.is_exhausted() {
            let remaining_has_unretained = body_rows[row_idx..].iter().any(|candidate| {
                if cursor.chars_remaining == 0 {
                    row_has_content(candidate, unit_notes, doc_notes) || col_separators > 0
                } else {
                    candidate.iter().any(|cell| {
                        !cell.is_covered
                            && has_visible_inlines(&cell.inlines, unit_notes, doc_notes)
                    })
                }
            });
            if remaining_has_unretained {
                cursor.truncated = true;
            }
            break;
        }
        let checkpoint = cursor.clone();
        if !cursor.consume_separators(body_row_separators) {
            *cursor = checkpoint;
            cursor.truncated = true;
            break;
        }
        let (candidate_row, row_clipped) =
            budget_table_row(row, col_count, unit_notes, doc_notes, cursor);
        if row_clipped {
            *cursor = checkpoint;
            cursor.truncated = true;
            break;
        }
        retained_rows.push(candidate_row);
    }

    Some(RichTable {
        headers: vec![retained_header],
        rows: retained_rows,
    })
}

/// Budgets one rectangular table row cell-by-cell under `cursor`.
///
/// Accepts a row slice, target column count, note tables, and mutable cursor.
/// Returns `(retained_row, clipped)` where `retained_row` always has length
/// `col_count`, covered slots remain `is_covered = true`, and `clipped` is
/// `true` if any cell in the row hit the budget. Cannot fail.
fn budget_table_row(
    row: &[RichTableCell],
    col_count: usize,
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> (Vec<RichTableCell>, bool) {
    let mut out = Vec::with_capacity(col_count);
    let mut row_clipped = false;

    for col in 0..col_count {
        cursor.end_word();
        let Some(cell) = row.get(col) else {
            out.push(RichTableCell::plain(""));
            continue;
        };
        if cell.is_covered {
            out.push(RichTableCell::covered());
            continue;
        }
        let had_unretained =
            inlines_have_unretained_for_cursor(&cell.inlines, unit_notes, doc_notes, cursor);
        if row_clipped || cursor.is_exhausted() {
            if had_unretained {
                row_clipped = true;
                cursor.truncated = true;
            }
            out.push(RichTableCell {
                inlines: Vec::new(),
                col_span: 1,
                row_span: 1,
                is_covered: false,
            });
            continue;
        }
        let before_trunc = cursor.truncated;
        cursor.truncated = false;
        let retained_inlines = budget_inlines(&cell.inlines, unit_notes, doc_notes, cursor);
        let cell_clipped = cursor.truncated;
        cursor.truncated = before_trunc || cell_clipped;
        if cell_clipped {
            row_clipped = true;
        }
        out.push(RichTableCell {
            inlines: retained_inlines,
            col_span: 1,
            row_span: 1,
            is_covered: false,
        });
    }

    (out, row_clipped)
}

/// Budgets a sequence of [`RichInline`] spans in source order under `cursor`.
///
/// Accepts inline spans, unit/document note tables, and the mutable cursor.
/// Scans remaining sibling inlines whenever character or token limits are
/// exhausted so whitespace-only or break spans never halt scanning before
/// trailing visible words. Charges `LineBreak` and `SoftBreak` separator chars
/// against `cursor`. Returns retained non-empty inline spans with all wrappers
/// cleanly closed and every surviving [`RichInline::NoteRef`] backed by a
/// charged [`RichNote`]. Cannot fail.
fn budget_inlines(
    inlines: &[RichInline],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> Vec<RichInline> {
    let mut out = Vec::new();
    for (idx, inline) in inlines.iter().enumerate() {
        if cursor.truncated {
            break;
        }
        match inline {
            RichInline::Text(text) => {
                let normalized = normalize_source_text(text);
                if normalized.is_empty() {
                    continue;
                }
                if cursor.chars_remaining == 0 {
                    cursor.truncated = true;
                    break;
                }
                if cursor.tokens_remaining == Some(0) {
                    let starts_with_ws = normalized.chars().next().is_some_and(char::is_whitespace);
                    if !cursor.in_word || starts_with_ws {
                        cursor.end_word();
                        if has_visible_inlines(&inlines[idx..], unit_notes, doc_notes) {
                            cursor.truncated = true;
                        }
                        break;
                    }
                }
                let (retained, clipped) = cursor.consume_text(&normalized);
                if !retained.is_empty() {
                    out.push(RichInline::Text(retained));
                }
                if clipped {
                    break;
                }
            }
            RichInline::Bold(children) => {
                let retained = budget_inlines(children, unit_notes, doc_notes, cursor);
                if !retained.is_empty() {
                    out.push(RichInline::Bold(retained));
                }
                if cursor.truncated {
                    break;
                }
            }
            RichInline::Italic(children) => {
                let retained = budget_inlines(children, unit_notes, doc_notes, cursor);
                if !retained.is_empty() {
                    out.push(RichInline::Italic(retained));
                }
                if cursor.truncated {
                    break;
                }
            }
            RichInline::Strikethrough(children) => {
                let retained = budget_inlines(children, unit_notes, doc_notes, cursor);
                if !retained.is_empty() {
                    out.push(RichInline::Strikethrough(retained));
                }
                if cursor.truncated {
                    break;
                }
            }
            RichInline::Code(code) => {
                let normalized = normalize_source_text(code);
                if normalized.is_empty() {
                    continue;
                }
                if cursor.chars_remaining == 0 {
                    cursor.truncated = true;
                    break;
                }
                if cursor.tokens_remaining == Some(0) {
                    let starts_with_ws = normalized.chars().next().is_some_and(char::is_whitespace);
                    if !cursor.in_word || starts_with_ws {
                        cursor.end_word();
                        if has_visible_inlines(&inlines[idx..], unit_notes, doc_notes) {
                            cursor.truncated = true;
                        }
                        break;
                    }
                }
                let (retained, clipped) = cursor.consume_text(&normalized);
                if !retained.is_empty() {
                    out.push(RichInline::Code(retained));
                }
                if clipped {
                    break;
                }
            }
            RichInline::Math(math) => {
                let normalized = normalize_source_text(math);
                if normalized.is_empty() {
                    continue;
                }
                if cursor.chars_remaining == 0 {
                    cursor.truncated = true;
                    break;
                }
                if cursor.tokens_remaining == Some(0) {
                    let starts_with_ws = normalized.chars().next().is_some_and(char::is_whitespace);
                    if !cursor.in_word || starts_with_ws {
                        cursor.end_word();
                        if has_visible_inlines(&inlines[idx..], unit_notes, doc_notes) {
                            cursor.truncated = true;
                        }
                        break;
                    }
                }
                let (retained, clipped) = cursor.consume_text(&normalized);
                if !retained.is_empty() {
                    out.push(RichInline::Math(retained));
                }
                if clipped {
                    break;
                }
            }
            RichInline::Link { text, url, title } => {
                if text.is_empty() {
                    let normalized_url = normalize_source_text(url);
                    if normalized_url.is_empty() {
                        continue;
                    }
                    if cursor.chars_remaining == 0 {
                        cursor.truncated = true;
                        break;
                    }
                    if cursor.tokens_remaining == Some(0) {
                        let starts_with_ws = normalized_url
                            .chars()
                            .next()
                            .is_some_and(char::is_whitespace);
                        if !cursor.in_word || starts_with_ws {
                            cursor.end_word();
                            if has_visible_inlines(&inlines[idx..], unit_notes, doc_notes) {
                                cursor.truncated = true;
                            }
                            break;
                        }
                    }
                    let (retained, clipped) = cursor.consume_text(&normalized_url);
                    if !retained.is_empty() {
                        out.push(RichInline::Link {
                            text: vec![RichInline::Text(retained)],
                            url: url.clone(),
                            title: title.clone(),
                        });
                    }
                    if clipped {
                        break;
                    }
                } else {
                    let retained = budget_inlines(text, unit_notes, doc_notes, cursor);
                    if !retained.is_empty() {
                        out.push(RichInline::Link {
                            text: retained,
                            url: url.clone(),
                            title: title.clone(),
                        });
                    }
                    if cursor.truncated {
                        break;
                    }
                }
            }
            RichInline::NoteRef { id, label } => {
                if let Some(retained_ref) =
                    budget_note_ref(id, label, unit_notes, doc_notes, cursor)
                {
                    out.push(retained_ref);
                }
                if cursor.truncated {
                    break;
                }
            }
            RichInline::LineBreak => {
                if cursor.is_exhausted() {
                    if inlines_have_unretained_for_cursor(
                        &inlines[idx + 1..],
                        unit_notes,
                        doc_notes,
                        cursor,
                    ) {
                        cursor.truncated = true;
                    }
                    break;
                }
                if !cursor.consume_separators(1) {
                    if inlines_have_unretained_for_cursor(
                        &inlines[idx + 1..],
                        unit_notes,
                        doc_notes,
                        cursor,
                    ) {
                        cursor.truncated = true;
                    }
                    break;
                }
                out.push(RichInline::LineBreak);
            }
            RichInline::SoftBreak => {
                if cursor.is_exhausted() {
                    if inlines_have_unretained_for_cursor(
                        &inlines[idx + 1..],
                        unit_notes,
                        doc_notes,
                        cursor,
                    ) {
                        cursor.truncated = true;
                    }
                    break;
                }
                if !cursor.consume_separators(1) {
                    if inlines_have_unretained_for_cursor(
                        &inlines[idx + 1..],
                        unit_notes,
                        doc_notes,
                        cursor,
                    ) {
                        cursor.truncated = true;
                    }
                    break;
                }
                out.push(RichInline::SoftBreak);
            }
        }
    }
    out
}

/// Resolves and budgets one [`RichInline::NoteRef`] against the shared budget cursor.
///
/// Accepts the note `id`, display `label`, note definition tables, and mutable
/// cursor. Reserves the inline `[label]` character cost for every surviving
/// reference; already-charged notes incur zero additional word-token or
/// definition cost. On the first surviving reference to an uncharged note,
/// reserves the definition separator (`"\n\n"` for the unit's first note or
/// `"\n"` for subsequent notes) and `"[label]: "` prefix before budgeting the
/// note body, rolling back cleanly via cursor checkpoint if the reference or
/// non-empty body cannot fit. If no definition exists for `id`, degrades cleanly
/// to literal `[label]` text so no dangling `[^label]` is ever emitted. Cannot fail.
fn budget_note_ref(
    id: &str,
    label: &str,
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &mut BudgetCursor,
) -> Option<RichInline> {
    if let Some(charged) = cursor.charged_notes.get(id) {
        let charged_label = charged.label.clone();
        let clean_label = sanitize_note_label(&charged_label, id);
        let inline_ref_chars = 2 + clean_label.chars().count();
        if cursor.chars_remaining < inline_ref_chars {
            cursor.truncated = true;
            return None;
        }
        cursor.chars_remaining -= inline_ref_chars;
        cursor.retained_chars += inline_ref_chars;
        return Some(RichInline::NoteRef {
            id: id.to_owned(),
            label: charged_label,
        });
    }
    if cursor.active_notes.contains(id) {
        let clean_label = sanitize_note_label(label, id);
        let inline_ref_chars = 2 + clean_label.chars().count();
        if cursor.chars_remaining < inline_ref_chars {
            cursor.truncated = true;
            return None;
        }
        cursor.chars_remaining -= inline_ref_chars;
        cursor.retained_chars += inline_ref_chars;
        return Some(RichInline::NoteRef {
            id: id.to_owned(),
            label: label.to_owned(),
        });
    }

    let Some(definition) = lookup_note(id, unit_notes, doc_notes) else {
        // Never emit a dangling `[^label]` with no matching definition.
        let fallback = format!("[{}]", normalize_source_text(label));
        if cursor.chars_remaining == 0 || (cursor.tokens_remaining == Some(0) && !cursor.in_word) {
            cursor.truncated = true;
            return None;
        }
        let (retained, clipped) = cursor.consume_text(&fallback);
        if clipped {
            cursor.truncated = true;
        }
        return (!retained.is_empty()).then_some(RichInline::Text(retained));
    };

    let resolved_label = if !definition.label.trim().is_empty() {
        definition.label.clone()
    } else if !label.trim().is_empty() {
        label.to_owned()
    } else {
        id.to_owned()
    };
    let clean_label = sanitize_note_label(&resolved_label, &definition.id);
    let def_has_content = blocks_have_content(&definition.blocks, unit_notes, doc_notes);
    let inline_ref_chars = 2 + clean_label.chars().count();
    let note_sep_chars = if cursor.reserved_unit_notes == 0 {
        2
    } else {
        1
    };
    let def_prefix_chars = 3 + clean_label.chars().count() + usize::from(def_has_content);
    let total_overhead = inline_ref_chars + note_sep_chars + def_prefix_chars;

    let checkpoint = cursor.clone();
    if cursor.chars_remaining < total_overhead || (def_has_content && cursor.is_exhausted()) {
        cursor.truncated = true;
        return None;
    }

    cursor.chars_remaining -= total_overhead;
    cursor.retained_chars += total_overhead;
    cursor.reserved_unit_notes += 1;

    let saved_in_word = cursor.in_word;
    cursor.end_word();
    cursor.active_notes.insert(id.to_owned());
    let retained_blocks = budget_blocks(&definition.blocks, unit_notes, doc_notes, cursor);
    cursor.active_notes.remove(id);
    cursor.in_word = saved_in_word;

    if def_has_content && !retained_blocks.iter().any(block_renders_plain) {
        *cursor = checkpoint;
        cursor.truncated = true;
        return None;
    }

    let retained_note = RichNote {
        id: definition.id.clone(),
        label: resolved_label.clone(),
        blocks: retained_blocks,
    };
    cursor.charged_notes.insert(id.to_owned(), retained_note);
    cursor.unit_retained_note_ids.push(id.to_owned());

    Some(RichInline::NoteRef {
        id: id.to_owned(),
        label: resolved_label,
    })
}

/// Finds a [`RichNote`] by `id`, preferring unit-local definitions before document notes.
///
/// Accepts a note ID, unit-local note slice, and document note slice. Returns
/// `Some(&RichNote)` when found, else `None`. Cannot fail.
fn lookup_note<'a>(
    id: &str,
    unit_notes: &'a [RichNote],
    doc_notes: &'a [RichNote],
) -> Option<&'a RichNote> {
    unit_notes
        .iter()
        .find(|note| note.id == id)
        .or_else(|| doc_notes.iter().find(|note| note.id == id))
}

/// Reports whether a retained [`RichBlock`] produces non-empty plain-text output.
///
/// Accepts a retained block reference. Returns `true` when `render_plain_blocks`
/// emits at least one character for this block (so adjacent blocks require a
/// `"\n\n"` separator). Cannot fail.
fn block_renders_plain(block: &RichBlock) -> bool {
    match block {
        RichBlock::Heading { inlines, .. } | RichBlock::Paragraph(inlines) => {
            !render_plain_inlines(inlines).is_empty()
        }
        RichBlock::List { items, .. } => items
            .iter()
            .any(|item| item.blocks.iter().any(block_renders_plain)),
        RichBlock::BlockQuote(inner) => inner.iter().any(block_renders_plain),
        RichBlock::CodeBlock { code, .. } => !normalize_source_text(code).is_empty(),
        RichBlock::MathBlock(math) => !normalize_source_text(math).is_empty(),
        RichBlock::Table(table) => !render_plain_table(table).is_empty(),
        RichBlock::ThematicBreak => false,
    }
}

/// Reports whether a block slice contains any unretained content relevant to `cursor`'s exhaustion mode.
///
/// Accepts blocks, note lookup tables, and `cursor`. Under character exhaustion
/// (`chars_remaining == 0`), any non-empty content counts; under token-only
/// exhaustion, only visible non-whitespace content counts. Cannot fail.
fn blocks_have_unretained_for_cursor(
    blocks: &[RichBlock],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &BudgetCursor,
) -> bool {
    if cursor.chars_remaining == 0 {
        blocks_have_content(blocks, unit_notes, doc_notes)
    } else {
        has_visible_blocks(blocks, unit_notes, doc_notes)
    }
}

/// Reports whether a list-item slice contains any unretained content relevant to `cursor`'s exhaustion mode.
///
/// Accepts list items, note lookup tables, and `cursor`. Returns `true` when
/// dropping the remaining items loses content under the active limit. Cannot fail.
fn list_items_have_unretained_for_cursor(
    items: &[RichListItem],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &BudgetCursor,
) -> bool {
    if cursor.chars_remaining == 0 {
        items
            .iter()
            .any(|item| blocks_have_content(&item.blocks, unit_notes, doc_notes))
    } else {
        has_visible_list_items(items, unit_notes, doc_notes)
    }
}

/// Reports whether an inline slice contains any unretained content relevant to `cursor`'s exhaustion mode.
///
/// Accepts inline spans, note lookup tables, and `cursor`. Under character
/// exhaustion (`chars_remaining == 0`), any non-empty span counts; under
/// token-only exhaustion, only visible non-whitespace spans count. Cannot fail.
fn inlines_have_unretained_for_cursor(
    inlines: &[RichInline],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
    cursor: &BudgetCursor,
) -> bool {
    if cursor.chars_remaining == 0 {
        inlines_have_content(inlines, unit_notes, doc_notes)
    } else {
        has_visible_inlines(inlines, unit_notes, doc_notes)
    }
}

/// Reports whether a block slice contains any visible (non-whitespace) content.
///
/// Accepts blocks and note tables. Returns `true` when at least one block
/// carries visible text, table cells, or note references. Cannot fail.
fn has_visible_blocks(
    blocks: &[RichBlock],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
) -> bool {
    blocks.iter().any(|block| match block {
        RichBlock::Heading { inlines, .. } | RichBlock::Paragraph(inlines) => {
            has_visible_inlines(inlines, unit_notes, doc_notes)
        }
        RichBlock::List { items, .. } => has_visible_list_items(items, unit_notes, doc_notes),
        RichBlock::BlockQuote(inner) => has_visible_blocks(inner, unit_notes, doc_notes),
        RichBlock::CodeBlock { code, .. } => !normalize_source_text(code).trim().is_empty(),
        RichBlock::MathBlock(math) => !normalize_source_text(math).trim().is_empty(),
        RichBlock::Table(table) => has_visible_table(table, unit_notes, doc_notes),
        RichBlock::ThematicBreak => false,
    })
}

/// Reports whether a list-item slice contains any visible (non-whitespace) content.
///
/// Accepts list items and note tables. Returns `true` when any item contains
/// visible block content. Cannot fail.
fn has_visible_list_items(
    items: &[RichListItem],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
) -> bool {
    items
        .iter()
        .any(|item| has_visible_blocks(&item.blocks, unit_notes, doc_notes))
}

/// Reports whether a [`RichTable`] contains any visible (non-whitespace) uncovered cell content.
///
/// Accepts a table reference and note tables. Returns `true` when any uncovered
/// header or body cell contains visible inline content. Cannot fail.
fn has_visible_table(table: &RichTable, unit_notes: &[RichNote], doc_notes: &[RichNote]) -> bool {
    table.headers.iter().chain(table.rows.iter()).any(|row| {
        row.iter().any(|cell| {
            !cell.is_covered && has_visible_inlines(&cell.inlines, unit_notes, doc_notes)
        })
    })
}

/// Reports whether an inline slice contains any visible (non-whitespace) content.
///
/// Accepts inline spans and note tables. Returns `true` when at least one span
/// carries non-whitespace text, code, math, link label/URL, or note reference.
/// Cannot fail.
fn has_visible_inlines(
    inlines: &[RichInline],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
) -> bool {
    inlines.iter().any(|inline| match inline {
        RichInline::Text(text) | RichInline::Code(text) | RichInline::Math(text) => {
            !normalize_source_text(text).trim().is_empty()
        }
        RichInline::Bold(xs) | RichInline::Italic(xs) | RichInline::Strikethrough(xs) => {
            has_visible_inlines(xs, unit_notes, doc_notes)
        }
        RichInline::Link { text, url, .. } => {
            if text.is_empty() {
                !normalize_source_text(url).trim().is_empty()
            } else {
                has_visible_inlines(text, unit_notes, doc_notes)
            }
        }
        RichInline::NoteRef { id, label } => {
            lookup_note(id, unit_notes, doc_notes)
                .is_some_and(|note| has_visible_blocks(&note.blocks, unit_notes, doc_notes))
                || !normalize_source_text(label).trim().is_empty()
        }
        RichInline::LineBreak | RichInline::SoftBreak => false,
    })
}

/// Reports whether a block slice contains any non-empty source content.
///
/// Accepts blocks and note tables. Returns `true` when at least one block
/// carries non-empty source text or a referenced note. Cannot fail.
fn blocks_have_content(
    blocks: &[RichBlock],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
) -> bool {
    blocks.iter().any(|block| match block {
        RichBlock::Heading { inlines, .. } | RichBlock::Paragraph(inlines) => {
            inlines_have_content(inlines, unit_notes, doc_notes)
        }
        RichBlock::List { items, .. } => items
            .iter()
            .any(|item| blocks_have_content(&item.blocks, unit_notes, doc_notes)),
        RichBlock::BlockQuote(inner) => blocks_have_content(inner, unit_notes, doc_notes),
        RichBlock::CodeBlock { code, .. } => !normalize_source_text(code).is_empty(),
        RichBlock::MathBlock(math) => !normalize_source_text(math).is_empty(),
        RichBlock::Table(table) => table
            .headers
            .iter()
            .chain(table.rows.iter())
            .any(|row| row_has_content(row, unit_notes, doc_notes)),
        RichBlock::ThematicBreak => false,
    })
}

/// Reports whether a table row contains any non-empty uncovered cell content.
///
/// Accepts a cell slice and note tables. Returns `true` if any uncovered cell
/// has non-empty content. Cannot fail.
fn row_has_content(row: &[RichTableCell], unit_notes: &[RichNote], doc_notes: &[RichNote]) -> bool {
    row.iter()
        .any(|cell| !cell.is_covered && inlines_have_content(&cell.inlines, unit_notes, doc_notes))
}

/// Reports whether an inline slice contains any non-empty source content.
///
/// Accepts inline spans and note tables. Returns `true` when at least one span
/// carries non-empty source text or a note reference. Cannot fail.
fn inlines_have_content(
    inlines: &[RichInline],
    unit_notes: &[RichNote],
    doc_notes: &[RichNote],
) -> bool {
    inlines.iter().any(|inline| match inline {
        RichInline::Text(text) => !normalize_source_text(text).is_empty(),
        RichInline::Bold(xs) | RichInline::Italic(xs) | RichInline::Strikethrough(xs) => {
            inlines_have_content(xs, unit_notes, doc_notes)
        }
        RichInline::Code(s) | RichInline::Math(s) => !normalize_source_text(s).is_empty(),
        RichInline::Link { text, url, .. } => {
            if text.is_empty() {
                !normalize_source_text(url).is_empty()
            } else {
                inlines_have_content(text, unit_notes, doc_notes)
            }
        }
        RichInline::NoteRef { id, label } => {
            lookup_note(id, unit_notes, doc_notes)
                .is_some_and(|note| blocks_have_content(&note.blocks, unit_notes, doc_notes))
                || !normalize_source_text(label).is_empty()
        }
        RichInline::LineBreak | RichInline::SoftBreak => false,
    })
}

/// Normalizes a [`RichTable`] into `(header_row, body_rows, col_count)` with merged spans resolved.
///
/// Accepts a [`RichTable`]. If no cells are pre-marked `is_covered = true` and
/// any cell carries `col_span > 1` or `row_span > 1`, expands spans onto a
/// rectangular grid with each origin emitted once and every covered slot marked
/// `is_covered = true`. Returns `None` for completely empty tables. Cannot fail.
fn normalize_table_grid(
    table: &RichTable,
) -> Option<(Vec<RichTableCell>, Vec<Vec<RichTableCell>>, usize)> {
    let raw_rows: Vec<&Vec<RichTableCell>> =
        table.headers.iter().chain(table.rows.iter()).collect();
    if raw_rows.is_empty() {
        return None;
    }

    let has_pre_covered = raw_rows
        .iter()
        .any(|row| row.iter().any(|cell| cell.is_covered));
    let has_unexpanded_spans = !has_pre_covered
        && raw_rows.iter().any(|row| {
            row.iter()
                .any(|cell| cell.col_span > 1 || cell.row_span > 1)
        });

    let mut expanded: Vec<Vec<RichTableCell>> = if has_unexpanded_spans {
        let mut grid: Vec<Vec<Option<RichTableCell>>> = Vec::new();
        for (row_idx, row) in raw_rows.iter().enumerate() {
            if grid.len() <= row_idx {
                grid.push(Vec::new());
            }
            let mut col_idx = 0usize;
            for cell in *row {
                while grid[row_idx].get(col_idx).is_some_and(Option::is_some) {
                    col_idx += 1;
                }
                let col_span = cell.col_span.max(1);
                let row_span = cell.row_span.max(1);
                for dr in 0..row_span {
                    let target_row = row_idx + dr;
                    while grid.len() <= target_row {
                        grid.push(Vec::new());
                    }
                    let needed_cols = col_idx + col_span;
                    if grid[target_row].len() < needed_cols {
                        grid[target_row].resize(needed_cols, None);
                    }
                    for dc in 0..col_span {
                        let target_col = col_idx + dc;
                        if dr == 0 && dc == 0 {
                            grid[target_row][target_col] = Some(RichTableCell {
                                inlines: cell.inlines.clone(),
                                col_span: 1,
                                row_span: 1,
                                is_covered: false,
                            });
                        } else if grid[target_row][target_col].is_none() {
                            grid[target_row][target_col] = Some(RichTableCell::covered());
                        }
                    }
                }
                col_idx += col_span;
            }
        }
        grid.into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|slot| slot.unwrap_or_else(|| RichTableCell::plain("")))
                    .collect()
            })
            .collect()
    } else {
        raw_rows
            .into_iter()
            .map(|row| {
                row.iter()
                    .map(|cell| {
                        if cell.is_covered {
                            RichTableCell::covered()
                        } else {
                            RichTableCell {
                                inlines: cell.inlines.clone(),
                                col_span: 1,
                                row_span: 1,
                                is_covered: false,
                            }
                        }
                    })
                    .collect()
            })
            .collect()
    };

    let col_count = expanded.iter().map(Vec::len).max().unwrap_or(0).max(1);
    for row in &mut expanded {
        while row.len() < col_count {
            row.push(RichTableCell::plain(""));
        }
    }

    let mut iter = expanded.into_iter();
    let header_row = iter.next()?;
    let body_rows: Vec<Vec<RichTableCell>> = iter.collect();
    Some((header_row, body_rows, col_count))
}

/// Renders one retained [`RichUnitFragment`] as clean plain text matching the retained source content.
///
/// Accepts a retained [`RichUnitFragment`]. Returns plain text with source line
/// separators normalized, forbidden controls replaced with `U+FFFD`, tables
/// rendered tab-delimited with covered merge slots empty, and retained unit
/// notes appended at the end. Performs no I/O and cannot fail.
pub fn render_plain_fragment(fragment: &RichUnitFragment) -> String {
    let mut parts = Vec::new();
    let body = render_plain_blocks(&fragment.blocks);
    if !body.is_empty() {
        parts.push(body);
    }
    if !fragment.notes.is_empty() {
        let mut notes_out = Vec::new();
        for note in &fragment.notes {
            let note_body = render_plain_blocks(&note.blocks);
            let label = sanitize_note_label(&note.label, &note.id);
            if note_body.is_empty() {
                notes_out.push(format!("[{label}]:"));
            } else {
                notes_out.push(format!("[{label}]: {note_body}"));
            }
        }
        parts.push(notes_out.join("\n"));
    }
    parts.join("\n\n")
}

/// Renders a slice of [`RichBlock`] values as clean plain text without Markdown syntax.
///
/// Accepts a slice of rich blocks. Returns blank-line-separated plain text.
/// Performs no I/O and cannot fail.
fn render_plain_blocks(blocks: &[RichBlock]) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        let rendered = match block {
            RichBlock::Heading { inlines, .. } | RichBlock::Paragraph(inlines) => {
                render_plain_inlines(inlines)
            }
            RichBlock::List { items, .. } => items
                .iter()
                .map(|item| render_plain_blocks(&item.blocks))
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n"),
            RichBlock::BlockQuote(inner) => render_plain_blocks(inner),
            RichBlock::CodeBlock { code, .. } => normalize_source_text(code),
            RichBlock::MathBlock(math) => normalize_source_text(math),
            RichBlock::Table(table) => render_plain_table(table),
            RichBlock::ThematicBreak => String::new(),
        };
        if !rendered.is_empty() {
            parts.push(rendered);
        }
    }
    parts.join("\n\n")
}

/// Renders a [`RichTable`] as tab-delimited plain text with covered merge slots left empty.
///
/// Accepts a [`RichTable`]. Returns newline-delimited rows of tab-separated cell text.
/// Performs no I/O and cannot fail.
fn render_plain_table(table: &RichTable) -> String {
    let Some((header_row, body_rows, _col_count)) = normalize_table_grid(table) else {
        return String::new();
    };
    let mut lines = Vec::with_capacity(1 + body_rows.len());
    for row in std::iter::once(header_row).chain(body_rows) {
        let line = row
            .iter()
            .map(|cell| {
                if cell.is_covered {
                    String::new()
                } else {
                    render_plain_inlines(&cell.inlines).replace(['\t', '\n'], " ")
                }
            })
            .collect::<Vec<_>>()
            .join("\t");
        lines.push(line);
    }
    lines.join("\n")
}

/// Renders a slice of [`RichInline`] spans as clean plain text.
///
/// Accepts inline spans. Returns normalized plain source text. Performs no I/O
/// and cannot fail.
fn render_plain_inlines(inlines: &[RichInline]) -> String {
    let mut out = String::new();
    for inline in inlines {
        match inline {
            RichInline::Text(text) | RichInline::Code(text) | RichInline::Math(text) => {
                out.push_str(&normalize_source_text(text));
            }
            RichInline::Bold(xs) | RichInline::Italic(xs) | RichInline::Strikethrough(xs) => {
                out.push_str(&render_plain_inlines(xs));
            }
            RichInline::Link { text, url, .. } => {
                if text.is_empty() {
                    out.push_str(&normalize_source_text(url));
                } else {
                    out.push_str(&render_plain_inlines(text));
                }
            }
            RichInline::NoteRef { id, label } => {
                let clean = sanitize_note_label(label, id);
                let _ = write!(out, "[{clean}]");
            }
            RichInline::LineBreak => out.push('\n'),
            RichInline::SoftBreak => out.push(' '),
        }
    }
    out
}

/// Renders one retained [`RichUnitFragment`] as safe, authentic GitHub-Flavored Markdown (GFM).
///
/// Accepts a retained [`RichUnitFragment`]. Normalizes source line separators,
/// replaces forbidden C0/C1 controls with `U+FFFD`, escapes literal `<`,
/// inline formatting characters, table pipes, link destinations, and line-leading
/// block triggers while emitting authentic GFM markup from typed nodes,
/// collision-safe code fences, complete merged-cell pipe tables, and retained
/// footnote definitions. Returns rendered Markdown without a trailing newline
/// (or empty string if the fragment has no renderable content). Performs no I/O
/// and cannot fail.
pub fn render_rich_fragment(fragment: &RichUnitFragment) -> String {
    let mut emitted_notes = BTreeSet::new();
    render_rich_fragment_with_emitted_notes(fragment, &mut emitted_notes)
}

/// Renders one retained [`RichUnitFragment`] as GFM while deduplicating emitted notes across units.
///
/// Accepts a retained [`RichUnitFragment`] and a mutable set of already-emitted
/// note IDs so multi-unit document rendering never emits duplicate footnote
/// definitions. Returns rendered Markdown without a trailing newline. Performs
/// no I/O and cannot fail.
pub(crate) fn render_rich_fragment_with_emitted_notes(
    fragment: &RichUnitFragment,
    emitted_notes: &mut BTreeSet<String>,
) -> String {
    let mut sections = Vec::new();
    let body = render_rich_blocks(&fragment.blocks);
    if !body.is_empty() {
        sections.push(body);
    }

    let note_defs = render_fragment_note_defs(fragment, emitted_notes);
    if !note_defs.is_empty() {
        sections.push(note_defs);
    }

    sections.join("\n\n")
}

/// Renders one retained [`RichUnitFragment`] as GFM applying streaming list-nesting and continuation context.
///
/// Accepts a retained [`RichUnitFragment`], relative `effective_depth` (`0` for
/// top-level), `is_continuation` (`true` for a list item's continuation segment
/// following an explicit mid-paragraph page break), and optional
/// `ordered_override = Some((ordered, item_number))` carrying authoritative
/// pre-selection list type and 1-based item ordinal.
///
/// Computes CommonMark-compatible column indentation from `effective_depth` and
/// `ordered_override` (2 spaces per parent bullet level, plus the parent marker
/// width for continuations: `2` for unordered `"- "` or `digits + 2` for
/// ordered `"N. "`) and delegates to [`render_rich_fragment_with_list_indent_parts`].
/// Referenced footnote definitions remain unindented after a blank line.
/// Performs no I/O and cannot fail.
pub fn render_rich_fragment_with_list_context(
    fragment: &RichUnitFragment,
    effective_depth: usize,
    is_continuation: bool,
    ordered_override: Option<(bool, usize)>,
) -> String {
    let indent_columns = if is_continuation {
        let marker_width = match ordered_override {
            Some((true, item_number)) => item_number.max(1).to_string().len() + 2,
            _ => 2,
        };
        2 * effective_depth + marker_width
    } else {
        2 * effective_depth
    };
    let mut emitted_notes = BTreeSet::new();
    let (body, note_defs) = render_rich_fragment_with_list_indent_parts(
        fragment,
        &mut emitted_notes,
        indent_columns,
        is_continuation,
        ordered_override,
    );
    match (body.is_empty(), note_defs.is_empty()) {
        (true, true) => String::new(),
        (false, true) => body,
        (true, false) => note_defs,
        (false, false) => format!("{body}\n\n{note_defs}"),
    }
}

/// Renders one retained [`RichUnitFragment`] with an exact CommonMark column
/// indentation into separate `(body, note_defs)` strings.
///
/// Accepts a retained [`RichUnitFragment`], mutable `emitted_notes` deduplication
/// set, exact leading `indent_columns` count in ASCII spaces, `is_continuation`
/// (`true` for a list item's continuation segment following an explicit
/// mid-paragraph page break), and optional `(ordered, item_number)` override.
///
/// When `is_continuation` is `true`, unwraps any single-item [`RichBlock::List`]
/// wrapper and indents every non-empty body line by `indent_columns` spaces with
/// no synthetic bullet. When `is_continuation` is `false`, applies
/// `ordered_override` (preserving task checkboxes) and indents every non-empty
/// body line by `indent_columns` spaces. Returns `(indented_body, unindented_note_defs)`
/// so streaming Markdown renderers can join adjacent list items with `\n` while
/// keeping footnote definitions blank-line separated and unindented at column 0.
/// Performs no I/O and cannot fail.
pub(crate) fn render_rich_fragment_with_list_indent_parts(
    fragment: &RichUnitFragment,
    emitted_notes: &mut BTreeSet<String>,
    indent_columns: usize,
    is_continuation: bool,
    ordered_override: Option<(bool, usize)>,
) -> (String, String) {
    let body = if fragment.blocks.is_empty() {
        String::new()
    } else if is_continuation {
        let unwrapped: Vec<RichBlock> = fragment
            .blocks
            .iter()
            .flat_map(|block| match block {
                RichBlock::List { items, .. } if items.len() == 1 => items[0].blocks.clone(),
                other => vec![other.clone()],
            })
            .collect();
        let raw = render_rich_blocks(&unwrapped);
        indent_non_empty_lines(&raw, indent_columns)
    } else {
        let raw = if let Some((ordered, item_number)) = ordered_override {
            let start = item_number.max(1);
            let mut applied_override = false;
            let adjusted: Vec<RichBlock> = fragment
                .blocks
                .iter()
                .map(|block| match block {
                    RichBlock::List { items, .. } if !applied_override => {
                        applied_override = true;
                        RichBlock::List {
                            ordered,
                            start,
                            items: items.clone(),
                        }
                    }
                    other => other.clone(),
                })
                .collect();
            if applied_override {
                render_rich_blocks(&adjusted)
            } else {
                let plain_body = render_rich_blocks(&fragment.blocks);
                if plain_body.is_empty() {
                    String::new()
                } else {
                    render_rich_block(&RichBlock::List {
                        ordered,
                        start,
                        items: vec![RichListItem {
                            checked: None,
                            blocks: fragment.blocks.clone(),
                        }],
                    })
                }
            }
        } else {
            render_rich_blocks(&fragment.blocks)
        };
        indent_non_empty_lines(&raw, indent_columns)
    };

    let note_defs = render_fragment_note_defs(fragment, emitted_notes);
    (body, note_defs)
}

/// Renders all retained note definitions transitively referenced by `fragment.blocks`
/// that have not yet been emitted.
///
/// Accepts a [`RichUnitFragment`] and mutable `emitted_notes` set. Returns
/// blank-line-separated GFM footnote definitions, or an empty string when none apply.
/// Performs no I/O and cannot fail.
fn render_fragment_note_defs(
    fragment: &RichUnitFragment,
    emitted_notes: &mut BTreeSet<String>,
) -> String {
    let mut referenced = collect_referenced_note_ids(&fragment.blocks);
    let mut progress = true;
    while progress {
        progress = false;
        for note in &fragment.notes {
            if referenced.contains(&note.id) {
                for nested in collect_referenced_note_ids(&note.blocks) {
                    if referenced.insert(nested) {
                        progress = true;
                    }
                }
            }
        }
    }
    let mut note_defs = Vec::new();
    for note in &fragment.notes {
        if !referenced.contains(&note.id) {
            // Only emit definitions whose references survived retention.
            continue;
        }
        if emitted_notes.insert(note.id.clone()) {
            note_defs.push(render_rich_note(note));
        }
    }
    note_defs.join("\n\n")
}

/// Prepends `spaces` ASCII space characters to every non-empty line of `text`.
///
/// Accepts rendered Markdown text and an indentation width in spaces. Empty lines
/// remain empty without trailing whitespace. Performs no I/O and cannot fail.
fn indent_non_empty_lines(text: &str, spaces: usize) -> String {
    if text.is_empty() || spaces == 0 {
        return text.to_owned();
    }
    let pad = " ".repeat(spaces);
    text.split('\n')
        .map(|line| {
            if line.is_empty() {
                String::new()
            } else {
                format!("{pad}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Renders any remaining document-level retained notes referenced by retained fragments.
///
/// Accepts a [`RichCompanion`] and the set of note IDs already emitted inside
/// unit fragments. Returns blank-line-separated GFM footnote definitions for
/// remaining referenced notes, or an empty string when none remain. Performs no
/// I/O and cannot fail.
pub(crate) fn render_remaining_companion_notes(
    companion: &RichCompanion,
    emitted_notes: &mut BTreeSet<String>,
) -> String {
    let mut referenced = BTreeSet::new();
    for fragment in companion.fragments.values() {
        referenced.extend(collect_referenced_note_ids(&fragment.blocks));
        for note in &fragment.notes {
            referenced.extend(collect_referenced_note_ids(&note.blocks));
        }
    }
    let mut defs = Vec::new();
    for note in &companion.notes {
        if referenced.contains(&note.id) && emitted_notes.insert(note.id.clone()) {
            defs.push(render_rich_note(note));
        }
    }
    defs.join("\n\n")
}

/// Collects every [`RichInline::NoteRef::id`] present in a slice of blocks.
///
/// Accepts a block slice. Returns the set of referenced note IDs. Cannot fail.
fn collect_referenced_note_ids(blocks: &[RichBlock]) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for block in blocks {
        match block {
            RichBlock::Heading { inlines, .. } | RichBlock::Paragraph(inlines) => {
                collect_inline_note_ids(inlines, &mut ids);
            }
            RichBlock::List { items, .. } => {
                for item in items {
                    ids.extend(collect_referenced_note_ids(&item.blocks));
                }
            }
            RichBlock::BlockQuote(inner) => {
                ids.extend(collect_referenced_note_ids(inner));
            }
            RichBlock::Table(table) => {
                for row in table.headers.iter().chain(table.rows.iter()) {
                    for cell in row {
                        if !cell.is_covered {
                            collect_inline_note_ids(&cell.inlines, &mut ids);
                        }
                    }
                }
            }
            RichBlock::CodeBlock { .. } | RichBlock::MathBlock(_) | RichBlock::ThematicBreak => {}
        }
    }
    ids
}

/// Recursively collects every [`RichInline::NoteRef::id`] inside inline spans.
///
/// Accepts an inline slice and destination set. Returns unit. Cannot fail.
fn collect_inline_note_ids(inlines: &[RichInline], out: &mut BTreeSet<String>) {
    for inline in inlines {
        match inline {
            RichInline::NoteRef { id, .. } => {
                out.insert(id.clone());
            }
            RichInline::Bold(xs)
            | RichInline::Italic(xs)
            | RichInline::Strikethrough(xs)
            | RichInline::Link { text: xs, .. } => collect_inline_note_ids(xs, out),
            RichInline::Text(_)
            | RichInline::Code(_)
            | RichInline::Math(_)
            | RichInline::LineBreak
            | RichInline::SoftBreak => {}
        }
    }
}

/// Renders one [`RichNote`] as a valid GFM footnote definition `[^label]: ...`.
///
/// Accepts a [`RichNote`]. Returns the formatted footnote definition with
/// continuation lines indented by four spaces. Performs no I/O and cannot fail.
fn render_rich_note(note: &RichNote) -> String {
    let label = sanitize_note_label(&note.label, &note.id);
    let body = render_rich_blocks(&note.blocks);
    if body.is_empty() {
        return format!("[^{label}]:");
    }
    let mut lines = body.split('\n');
    let first = lines.next().unwrap_or("");
    let mut out = format!("[^{label}]: {first}");
    for line in lines {
        out.push('\n');
        if !line.is_empty() {
            out.push_str("    ");
            out.push_str(line);
        }
    }
    out
}

/// Renders a slice of [`RichBlock`] values as blank-line-separated GFM blocks.
///
/// Accepts a slice of rich blocks. Returns GFM Markdown with no leading or
/// trailing blank lines. Performs no I/O and cannot fail.
fn render_rich_blocks(blocks: &[RichBlock]) -> String {
    let mut parts = Vec::new();
    for block in blocks {
        let rendered = render_rich_block(block);
        if !rendered.is_empty() {
            parts.push(rendered);
        }
    }
    parts.join("\n\n")
}

/// Renders one [`RichBlock`] as safe, authentic GFM Markdown.
///
/// Accepts a rich block. Returns the formatted Markdown block without trailing
/// newline. Performs no I/O and cannot fail.
fn render_rich_block(block: &RichBlock) -> String {
    match block {
        RichBlock::Heading { level, inlines } => {
            let text = render_rich_inlines(inlines, InlineContext::Heading);
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return String::new();
            }
            let hashes = "#".repeat((*level).clamp(1, 6) as usize);
            format!("{hashes} {trimmed}")
        }
        RichBlock::Paragraph(inlines) => render_rich_inlines(inlines, InlineContext::Paragraph),
        RichBlock::List {
            ordered,
            start,
            items,
        } => render_rich_list(*ordered, (*start).max(1), items),
        RichBlock::BlockQuote(inner) => {
            let rendered = render_rich_blocks(inner);
            if rendered.is_empty() {
                return String::new();
            }
            rendered
                .split('\n')
                .map(|line| {
                    if line.is_empty() {
                        ">".to_owned()
                    } else {
                        format!("> {line}")
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        RichBlock::CodeBlock { language, code } => {
            render_rich_code_block(language.as_deref(), code)
        }
        RichBlock::MathBlock(math) => render_rich_math_block(math),
        RichBlock::Table(table) => render_rich_table(table),
        RichBlock::ThematicBreak => "---".to_owned(),
    }
}

/// Renders an ordered or unordered list with optional task checkboxes and nested blocks.
///
/// Accepts `ordered`, starting ordinal `start`, and list `items`. Returns
/// properly indented GFM list Markdown. Performs no I/O and cannot fail.
fn render_rich_list(ordered: bool, start: usize, items: &[RichListItem]) -> String {
    let mut rendered_items = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let marker = if ordered {
            format!("{}. ", start + idx)
        } else {
            "- ".to_owned()
        };
        let indent = " ".repeat(marker.len());
        let checkbox = match item.checked {
            Some(true) => "[x] ",
            Some(false) => "[ ] ",
            None => "",
        };

        let mut rendered_blocks: Vec<(bool, String)> = Vec::new();
        for block in &item.blocks {
            let rendered = render_rich_block(block);
            if !rendered.is_empty() {
                rendered_blocks.push((matches!(block, RichBlock::List { .. }), rendered));
            }
        }
        if rendered_blocks.is_empty() {
            if !checkbox.is_empty() {
                rendered_items.push(format!("{marker}{}", checkbox.trim_end()));
            }
            continue;
        }

        let mut body = String::new();
        for (block_idx, (is_nested_list, block_text)) in rendered_blocks.into_iter().enumerate() {
            if block_idx > 0 {
                if is_nested_list {
                    body.push('\n');
                } else {
                    body.push_str("\n\n");
                }
            }
            body.push_str(&block_text);
        }

        let mut lines = body.split('\n');
        let first = lines.next().unwrap_or("");
        let mut item_out = format!("{marker}{checkbox}{first}");
        for line in lines {
            item_out.push('\n');
            if !line.is_empty() {
                item_out.push_str(&indent);
                item_out.push_str(line);
            }
        }
        rendered_items.push(item_out);
    }
    rendered_items.join("\n")
}

/// Renders a fenced code block using a fence strictly longer than any retained backtick run.
///
/// Accepts optional language info string and raw code body. Normalizes line
/// separators, replaces forbidden C0/C1 controls with `U+FFFD`, neutralizes
/// forged `bodymatter:v1` marker comments, and always emits a matching closing
/// fence. Performs no I/O and cannot fail.
fn render_rich_code_block(language: Option<&str>, code: &str) -> String {
    let normalized = neutralize_forged_markers_in_code(&normalize_source_text(code));
    let trimmed_body = normalized.trim_end_matches('\n');
    let fence = backtick_fence_longer_than(trimmed_body);
    let info = language
        .map(sanitize_code_info_string)
        .filter(|s| !s.is_empty())
        .unwrap_or_default();

    if trimmed_body.is_empty() {
        format!("{fence}{info}\n{fence}")
    } else {
        format!("{fence}{info}\n{trimmed_body}\n{fence}")
    }
}

/// Renders a display math block wrapped in closed `$$` delimiters.
///
/// Accepts raw math expression text. Normalizes line separators, replaces
/// forbidden controls with `U+FFFD`, and neutralizes forged `bodymatter:v1`
/// markers. Returns a closed `$$ ... $$` block. Cannot fail.
fn render_rich_math_block(math: &str) -> String {
    let normalized = neutralize_forged_markers_in_code(&normalize_source_text(math));
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    format!("$$\n{trimmed}\n$$")
}

/// Renders a [`RichTable`] as a complete GFM pipe table with merged origins emitted once.
///
/// Accepts a [`RichTable`]. Normalizes merged spans onto a rectangular grid,
/// escapes cell HTML/pipes before converting line breaks to `<br>`, emits empty
/// strings for covered merge slots, and outputs header, separator, and all
/// body rows. Returns empty string for empty tables. Performs no I/O and cannot fail.
fn render_rich_table(table: &RichTable) -> String {
    let Some((header_row, body_rows, col_count)) = normalize_table_grid(table) else {
        return String::new();
    };
    let mut out = String::new();
    write_rich_table_row(&header_row, col_count, &mut out);
    out.push('\n');
    out.push('|');
    for _ in 0..col_count {
        out.push_str(" --- |");
    }
    for row in &body_rows {
        out.push('\n');
        write_rich_table_row(row, col_count, &mut out);
    }
    out
}

/// Appends one GFM pipe-table row to `out` from [`RichTableCell`] entries.
///
/// Accepts row cells, target column count, and destination buffer. Covered
/// cells emit empty slots; uncovered cells render via `InlineContext::TableCell`.
/// Cannot fail.
fn write_rich_table_row(row: &[RichTableCell], col_count: usize, out: &mut String) {
    out.push('|');
    for col in 0..col_count {
        out.push(' ');
        if let Some(cell) = row.get(col)
            && !cell.is_covered
        {
            let rendered = render_rich_inlines(&cell.inlines, InlineContext::TableCell);
            out.push_str(rendered.trim());
        }
        out.push_str(" |");
    }
}

/// Rendering context controlling inline escaping and newline handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InlineContext {
    /// Multi-line paragraph prose (escapes line-leading Markdown block triggers).
    Paragraph,
    /// Single-line ATX heading (collapses line breaks to spaces).
    Heading,
    /// Single-line GFM table cell (escapes `|`, converts line breaks to `<br>` after escaping `<`).
    TableCell,
}

/// Renders a slice of [`RichInline`] spans according to [`InlineContext`].
///
/// Accepts inline spans and output context. Returns escaped GFM inline Markdown.
/// Performs no I/O and cannot fail.
fn render_rich_inlines(inlines: &[RichInline], ctx: InlineContext) -> String {
    let mut out = String::new();
    let mut at_line_start = ctx == InlineContext::Paragraph;
    render_rich_inlines_into(inlines, ctx, &mut at_line_start, &mut out);
    out
}

/// Appends rendered [`RichInline`] spans into `out`, tracking line-start state for block escaping.
///
/// Accepts inline spans, rendering context, mutable line-start flag, and
/// destination buffer. Returns unit. Cannot fail.
fn render_rich_inlines_into(
    inlines: &[RichInline],
    ctx: InlineContext,
    at_line_start: &mut bool,
    out: &mut String,
) {
    for inline in inlines {
        match inline {
            RichInline::Text(text) => {
                render_literal_text_into(text, ctx, at_line_start, out);
            }
            RichInline::Bold(children) => {
                let mut inner_start = false;
                let mut inner = String::new();
                render_rich_inlines_into(children, ctx, &mut inner_start, &mut inner);
                write_delimited_span(&inner, "**", out);
                if !inner.is_empty() {
                    *at_line_start = false;
                }
            }
            RichInline::Italic(children) => {
                let mut inner_start = false;
                let mut inner = String::new();
                render_rich_inlines_into(children, ctx, &mut inner_start, &mut inner);
                write_delimited_span(&inner, "*", out);
                if !inner.is_empty() {
                    *at_line_start = false;
                }
            }
            RichInline::Strikethrough(children) => {
                let mut inner_start = false;
                let mut inner = String::new();
                render_rich_inlines_into(children, ctx, &mut inner_start, &mut inner);
                write_delimited_span(&inner, "~~", out);
                if !inner.is_empty() {
                    *at_line_start = false;
                }
            }
            RichInline::Code(code) => {
                let rendered = render_inline_code(code, ctx);
                if !rendered.is_empty() {
                    out.push_str(&rendered);
                    *at_line_start = false;
                }
            }
            RichInline::Math(math) => {
                let rendered = render_inline_math(math, ctx);
                if !rendered.is_empty() {
                    out.push_str(&rendered);
                    *at_line_start = false;
                }
            }
            RichInline::Link { text, url, title } => {
                let mut inner_start = false;
                let mut label = String::new();
                if text.is_empty() {
                    render_literal_text_into(url, ctx, &mut inner_start, &mut label);
                } else {
                    render_rich_inlines_into(text, ctx, &mut inner_start, &mut label);
                }
                let dest = escape_link_destination(url);
                out.push('[');
                out.push_str(&label);
                out.push_str("](");
                out.push_str(&dest);
                if let Some(title) = title {
                    let escaped_title = escape_link_title(title, ctx);
                    if !escaped_title.is_empty() {
                        out.push_str(" \"");
                        out.push_str(&escaped_title);
                        out.push('"');
                    }
                }
                out.push(')');
                *at_line_start = false;
            }
            RichInline::NoteRef { id, label } => {
                let clean = sanitize_note_label(label, id);
                let _ = write!(out, "[^{clean}]");
                *at_line_start = false;
            }
            RichInline::LineBreak => match ctx {
                InlineContext::Paragraph => {
                    out.push_str("  \n");
                    *at_line_start = true;
                }
                InlineContext::Heading => {
                    out.push(' ');
                }
                InlineContext::TableCell => {
                    out.push_str("<br>");
                }
            },
            RichInline::SoftBreak => match ctx {
                InlineContext::Paragraph | InlineContext::Heading => {
                    out.push(' ');
                    *at_line_start = false;
                }
                InlineContext::TableCell => {
                    out.push(' ');
                }
            },
        }
    }
}

/// Wraps rendered inline content in `delimiter`, keeping outer spaces outside the emphasis span.
///
/// Accepts rendered inner text, symmetric delimiter (`**`, `*`, or `~~`), and
/// destination buffer. CommonMark rejects flanking emphasis around spaces, so
/// leading/trailing spaces are placed outside the delimiters. Cannot fail.
fn write_delimited_span(inner: &str, delimiter: &str, out: &mut String) {
    if inner.is_empty() {
        return;
    }
    let trimmed_start = inner.trim_start_matches(' ');
    let lead_spaces = inner.len() - trimmed_start.len();
    let core = trimmed_start.trim_end_matches(' ');
    let trail_spaces = trimmed_start.len() - core.len();
    if core.is_empty() {
        out.push_str(inner);
        return;
    }
    out.push_str(&inner[..lead_spaces]);
    out.push_str(delimiter);
    out.push_str(core);
    out.push_str(delimiter);
    out.push_str(&trimmed_start[core.len()..core.len() + trail_spaces]);
}

/// Escapes and appends literal [`RichInline::Text`] according to [`InlineContext`].
///
/// Accepts raw literal text, context, mutable line-start flag, and destination
/// buffer. Escapes `<` to `&lt;`, inline formatting characters (`\`, `` ` ``,
/// `*`, `_`, `[`, `]`, `~`), table pipes (`|`) in table cells, and line-leading
/// Markdown block triggers (`#`, `>`, `-`, `+`, `=`, `|`, ordered lists `1.`)
/// in paragraph context. Converts table-cell line breaks to `<br>` only after
/// escaping source `<` and pipes. Cannot fail.
fn render_literal_text_into(
    raw: &str,
    ctx: InlineContext,
    at_line_start: &mut bool,
    out: &mut String,
) {
    let normalized = normalize_source_text(raw);
    match ctx {
        InlineContext::TableCell => {
            for ch in normalized.chars() {
                match ch {
                    '\n' | '\t' => out.push_str("<br>"),
                    '<' => out.push_str("&lt;"),
                    '\\' | '`' | '*' | '_' | '[' | ']' | '~' | '|' => {
                        out.push('\\');
                        out.push(ch);
                    }
                    _ => out.push(ch),
                }
            }
        }
        InlineContext::Heading => {
            for ch in normalized.chars() {
                match ch {
                    '\n' => out.push(' '),
                    '<' => out.push_str("&lt;"),
                    '\\' | '`' | '*' | '_' | '[' | ']' | '~' => {
                        out.push('\\');
                        out.push(ch);
                    }
                    _ => out.push(ch),
                }
            }
        }
        InlineContext::Paragraph => {
            let mut lines = normalized.split('\n').peekable();
            while let Some(line) = lines.next() {
                let has_next = lines.peek().is_some();
                if *at_line_start && !line.is_empty() {
                    write_escaped_paragraph_line(line, true, out);
                    *at_line_start = false;
                } else if !line.is_empty() {
                    write_escaped_paragraph_line(line, false, out);
                    *at_line_start = false;
                }
                if has_next {
                    out.push('\n');
                    *at_line_start = true;
                }
            }
        }
    }
}

/// Escapes one newline-free literal paragraph line, neutralizing line-leading block triggers.
///
/// Accepts a normalized newline-free slice, `is_line_start`, and destination
/// buffer. Returns unit after writing escaped inline text. Cannot fail.
fn write_escaped_paragraph_line(line: &str, is_line_start: bool, out: &mut String) {
    let mut start_idx = 0usize;
    if is_line_start {
        let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
        if leading_spaces <= 3 {
            let (indent, rest) = line.split_at(leading_spaces);
            if let Some(delim_idx) = ordered_list_delimiter_index(rest) {
                out.push_str(indent);
                out.push_str(&rest[..delim_idx]);
                out.push('\\');
                out.push_str(&rest[delim_idx..delim_idx + 1]);
                start_idx = leading_spaces + delim_idx + 1;
            } else if needs_paragraph_leading_escape(rest) {
                out.push_str(indent);
                let first = rest.chars().next().unwrap();
                out.push('\\');
                out.push(first);
                start_idx = leading_spaces + first.len_utf8();
            }
        }
    }

    for ch in line[start_idx..].chars() {
        match ch {
            '<' => out.push_str("&lt;"),
            '\\' | '`' | '*' | '_' | '[' | ']' | '~' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
}

/// Reports whether `rest` starts with a block-level trigger not already escaped inline.
///
/// Accepts a line slice after 0–3 leading ASCII spaces. Returns `true` for
/// `#`, `>`, `-`, `+`, `=`, and `|` triggers. Cannot fail.
fn needs_paragraph_leading_escape(rest: &str) -> bool {
    let Some(&first) = rest.as_bytes().first() else {
        return false;
    };
    matches!(first, b'#' | b'>' | b'-' | b'+' | b'=' | b'|')
}

/// Returns the byte index of `.` or `)` when `rest` begins with a CommonMark ordered list marker.
///
/// Accepts a line slice after 0–3 leading spaces. Returns `Some(index)` when
/// `rest` begins with 1–9 ASCII digits followed by `.` or `)` and whitespace or
/// end-of-line; otherwise returns `None`. Cannot fail.
fn ordered_list_delimiter_index(rest: &str) -> Option<usize> {
    let bytes = rest.as_bytes();
    let digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=9).contains(&digits) {
        return None;
    }
    let delim = *bytes.get(digits)?;
    if delim != b'.' && delim != b')' {
        return None;
    }
    if matches!(bytes.get(digits + 1), None | Some(b' ') | Some(b'\t')) {
        Some(digits)
    } else {
        None
    }
}

/// Renders one inline code span with a collision-safe backtick delimiter.
///
/// Accepts literal code text and [`InlineContext`]. Normalizes line breaks to
/// spaces, replaces forbidden controls with `U+FFFD`, escapes pipes inside
/// table cells, and wraps with a backtick run strictly longer than any interior
/// backtick run. Cannot fail.
fn render_inline_code(code: &str, ctx: InlineContext) -> String {
    let mut normalized = normalize_source_text(code).replace('\n', " ");
    if ctx == InlineContext::TableCell {
        normalized = escape_pipes_preserving_backslashes(&normalized);
    }
    if normalized.is_empty() {
        return String::new();
    }
    let max_run = max_contiguous_char_run(&normalized, '`');
    let ticks = "`".repeat(max_run + 1);
    let needs_pad = normalized.starts_with('`')
        || normalized.ends_with('`')
        || (normalized.starts_with(' ')
            && normalized.ends_with(' ')
            && !normalized.chars().all(|ch| ch == ' '));
    if needs_pad {
        format!("{ticks} {normalized} {ticks}")
    } else {
        format!("{ticks}{normalized}{ticks}")
    }
}

/// Renders one inline math span wrapped in `$...$`.
///
/// Accepts raw math TeX and [`InlineContext`]. Normalizes line breaks to spaces,
/// replaces forbidden controls with `U+FFFD`, and escapes pipes inside table
/// cells. Returns empty string for empty input. Cannot fail.
fn render_inline_math(math: &str, ctx: InlineContext) -> String {
    let mut normalized = normalize_source_text(math).replace('\n', " ");
    if ctx == InlineContext::TableCell {
        normalized = escape_pipes_preserving_backslashes(&normalized);
    }
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let escaped_dollars = trimmed.replace('$', "\\$");
    format!("${escaped_dollars}$")
}

/// Escapes every `|` (and immediately preceding backslashes) so GFM table cells never split.
///
/// Accepts a string slice. Returns the pipe-escaped string. Cannot fail.
fn escape_pipes_preserving_backslashes(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut pending_backslashes = 0usize;
    for ch in value.chars() {
        if ch == '\\' {
            pending_backslashes += 1;
            continue;
        }
        if ch == '|' {
            for _ in 0..(pending_backslashes * 2 + 1) {
                out.push('\\');
            }
            pending_backslashes = 0;
            out.push('|');
            continue;
        }
        for _ in 0..pending_backslashes {
            out.push('\\');
        }
        pending_backslashes = 0;
        out.push(ch);
    }
    for _ in 0..pending_backslashes {
        out.push('\\');
    }
    out
}

/// Escapes a link destination for safe GFM `[text](url)` framing.
///
/// Accepts a raw URL or URI reference. Strips control/line-break characters
/// (replacing forbidden non-whitespace C0/C1 controls with `%EF%BF%BD`) and
/// percent-encodes spaces, parentheses, angle brackets, quotes, backslashes,
/// and pipes so link syntax can never break, split a table cell, or inject HTML.
/// Performs no I/O and cannot fail.
pub fn escape_link_destination(url: &str) -> String {
    let mut out = String::with_capacity(url.len());
    for ch in url.trim().chars() {
        match ch {
            ' ' => out.push_str("%20"),
            '(' => out.push_str("%28"),
            ')' => out.push_str("%29"),
            '<' => out.push_str("%3C"),
            '>' => out.push_str("%3E"),
            '"' => out.push_str("%22"),
            '\\' => out.push_str("%5C"),
            '|' => out.push_str("%7C"),
            '\r' | '\n' | '\t' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}' => {
            }
            ch if is_forbidden_control(ch) => out.push_str("%EF%BF%BD"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escapes an optional link title for safe double-quoted GFM link titles.
///
/// Accepts raw title text and [`InlineContext`]. Replaces line separators with
/// spaces, forbidden controls with `U+FFFD`, `<` with `&lt;`, `\` with `\\`,
/// `"` with `\"`, and `|` with `\|` in table cells. Cannot fail.
fn escape_link_title(title: &str, ctx: InlineContext) -> String {
    let normalized = normalize_source_text(title).replace('\n', " ");
    let mut out = String::with_capacity(normalized.len());
    for ch in normalized.trim().chars() {
        match ch {
            '<' => out.push_str("&lt;"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '|' if ctx == InlineContext::TableCell => out.push_str("\\|"),
            _ => out.push(ch),
        }
    }
    out
}

/// Sanitizes a footnote/endnote label into a valid GFM footnote identifier.
///
/// Accepts display `label` and fallback `id`. Retains ASCII alphanumeric,
/// `-`, `_`, and `.` characters while replacing disallowed characters with `-`.
/// Falls back to sanitized `id` or `"note"` when empty. Cannot fail.
fn sanitize_note_label(label: &str, id: &str) -> String {
    fn clean_token(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len());
        let mut prev_dash = false;
        for ch in raw.chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.') {
                out.push(ch);
                prev_dash = false;
            } else if !prev_dash && !out.is_empty() {
                out.push('-');
                prev_dash = true;
            }
        }
        out.trim_matches('-').to_owned()
    }

    let cleaned = clean_token(label);
    if !cleaned.is_empty() {
        return cleaned;
    }
    let fallback = clean_token(id);
    if !fallback.is_empty() {
        return fallback;
    }
    "note".to_owned()
}

/// Sanitizes a fenced code block language info string.
///
/// Accepts a raw language identifier. Removes backticks, angle brackets,
/// whitespace, and control characters so the opening fence remains valid
/// CommonMark. Cannot fail.
fn sanitize_code_info_string(raw: &str) -> String {
    raw.chars()
        .filter(|&ch| {
            !ch.is_whitespace()
                && !matches!(ch, '`' | '~' | '<' | '>')
                && !is_forbidden_control(ch)
                && !matches!(
                    ch,
                    '\r' | '\n' | '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
                )
        })
        .collect()
}

/// Computes a backtick fence strictly longer than any contiguous backtick run in `body`.
///
/// Accepts normalized code block text. Returns at least ```` ``` ```` and always
/// strictly more backticks than the longest run inside `body`. Cannot fail.
pub fn backtick_fence_longer_than(body: &str) -> String {
    let max_backticks = max_contiguous_char_run(body, '`');
    "`".repeat(max_backticks.max(2) + 1)
}

/// Returns the longest contiguous run of `needle` inside `text`.
///
/// Accepts a text slice and target character. Returns the maximum run length.
/// Cannot fail.
fn max_contiguous_char_run(text: &str, needle: char) -> usize {
    let mut best = 0usize;
    let mut current = 0usize;
    for ch in text.chars() {
        if ch == needle {
            current += 1;
            best = best.max(current);
        } else {
            current = 0;
        }
    }
    best
}

/// Neutralizes forged `<!-- bodymatter:v1` comment prefixes inside code/math blocks.
///
/// Accepts normalized code or math text. Replaces literal `<!-- bodymatter:v1`
/// prefixes with `&lt;!-- bodymatter:v1` so line-scanning marker consumers can
/// never be spoofed by code block content while leaving ordinary `<` code
/// syntax untouched. Cannot fail.
fn neutralize_forged_markers_in_code(text: &str) -> String {
    if text.contains("<!-- bodymatter:v1") {
        text.replace("<!-- bodymatter:v1", "&lt;!-- bodymatter:v1")
    } else {
        text.to_owned()
    }
}

/// Reports whether `ch` is a forbidden C0/C1 control or Unicode noncharacter scalar.
///
/// Accepts any Unicode scalar value. Returns `true` for forbidden C0 controls
/// (`U+0000..=U+0008`, `U+000E..=U+001F`), DEL and C1 controls
/// (`U+007F..=U+009F` excluding `U+0085` NEL which normalizes to `\n`), and
/// `U+FFFE`/`U+FFFF`. Preserves `\t`, `\n`, `\r`, `\u{000B}`, `\u{000C}`, and
/// ordinary Unicode text. Cannot fail.
pub(crate) fn is_forbidden_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{0000}'..='\u{0008}'
            | '\u{000E}'..='\u{001F}'
            | '\u{007F}'..='\u{0084}'
            | '\u{0086}'..='\u{009F}'
            | '\u{FFFE}'
            | '\u{FFFF}'
    )
}

/// Normalizes source line separators to `\n` and replaces forbidden C0/C1 controls with `U+FFFD`.
///
/// Accepts raw source text. Maps `\r\n`, `\r`, `\u{000B}`, `\u{000C}`,
/// `\u{0085}`, `\u{2028}`, and `\u{2029}` to `\n`, replaces every
/// [`is_forbidden_control`] scalar with `U+FFFD`, and preserves `\t` and all
/// valid Unicode characters. Performs no I/O and cannot fail.
pub fn normalize_source_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                out.push('\n');
            }
            '\u{000B}' | '\u{000C}' | '\u{0085}' | '\u{2028}' | '\u{2029}' => out.push('\n'),
            ch if is_forbidden_control(ch) => out.push('\u{FFFD}'),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verifies `backtick_fence_longer_than` always exceeds interior backtick runs.
    #[test]
    fn fence_length_exceeds_retained_backticks() {
        assert_eq!(backtick_fence_longer_than("plain code"), "```");
        assert_eq!(backtick_fence_longer_than("a `` b"), "```");
        assert_eq!(backtick_fence_longer_than("a ``` b"), "````");
        assert_eq!(backtick_fence_longer_than("a ````` b"), "``````");
    }

    /// Verifies link destination escaping handles spaces, parentheses, angle brackets, and controls.
    #[test]
    fn link_destination_escapes_hostile_characters() {
        assert_eq!(
            escape_link_destination("https://example.com/a b (1) <x> | \x07\n"),
            "https://example.com/a%20b%20%281%29%20%3Cx%3E%20%7C%20%EF%BF%BD"
        );
    }

    /// Verifies `budget_table` charges `\t` column and `\n` row separators so
    /// `plain_text.chars().count() <= max_chars` holds for every cap boundary.
    ///
    /// Accepts no parameters. Exercises a 3-column, 2-row table across caps
    /// `0..=45`. Panics if plain text ever exceeds `max_chars` or diverges from
    /// exact prefix slicing at the 17-character boundary.
    #[test]
    fn budget_table_charges_tab_and_newline_separators_strictly() {
        let fragment = RichUnitFragment {
            unit_index: 1,
            blocks: vec![RichBlock::Table(RichTable {
                headers: vec![vec![
                    RichTableCell::plain("Name"),
                    RichTableCell::plain("Analysis"),
                    RichTableCell::plain("Status"),
                ]],
                rows: vec![vec![
                    RichTableCell::plain("Alpha"),
                    RichTableCell::plain("Verified"),
                    RichTableCell::plain("Done"),
                ]],
            })],
            notes: Vec::new(),
            suppress_marker: false,
        };
        let full = budget_unit_fragment(&fragment, &[], SourceBudget::new(usize::MAX, None));
        assert_eq!(
            full.plain_text,
            "Name\tAnalysis\tStatus\nAlpha\tVerified\tDone"
        );
        assert!(!full.telemetry.truncated);

        for cap in 0..=45 {
            let budgeted = budget_unit_fragment(&fragment, &[], SourceBudget::new(cap, None));
            let char_len = budgeted.plain_text.chars().count();
            assert!(
                char_len <= cap,
                "cap={cap} exceeded by plain_text={:?} (len={char_len})",
                budgeted.plain_text
            );
            assert_eq!(
                budgeted.telemetry.retained_chars, char_len,
                "cap={cap}: telemetry retained_chars must match plain_text len"
            );
        }

        let exact_17 = budget_unit_fragment(&fragment, &[], SourceBudget::new(17, None));
        assert_eq!(exact_17.plain_text, "Name\tAnalysis\tSta");
        assert!(exact_17.telemetry.truncated);
    }

    /// Verifies `render_rich_fragment_with_list_context` applies depth indentation,
    /// ordered/start overrides while preserving checkboxes, and continuation unwrapping
    /// without fabricating extra bullets (`AOE-03` / `AOE-03R`).
    ///
    /// Accepts no parameters. Exercises top-level checkbox item, continuation paragraph
    /// (both raw paragraph and single-item list wrapper), and nested ordered child.
    /// Panics on indentation, bullet, or numbering drift.
    #[test]
    fn render_rich_fragment_with_list_context_handles_nesting_and_continuations() {
        let checked_parent = RichUnitFragment {
            unit_index: 3,
            blocks: vec![RichBlock::List {
                ordered: false,
                start: 1,
                items: vec![RichListItem {
                    checked: Some(true),
                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                        "Checked top-level item".into(),
                    )])],
                }],
            }],
            notes: Vec::new(),
            suppress_marker: false,
        };
        assert_eq!(
            render_rich_fragment_with_list_context(&checked_parent, 0, false, Some((false, 1))),
            "- [x] Checked top-level item"
        );

        let continuation_para = RichUnitFragment {
            unit_index: 5,
            blocks: vec![RichBlock::Paragraph(vec![
                RichInline::Text("Continuation of ".into()),
                RichInline::Bold(vec![RichInline::Text("checked".into())]),
                RichInline::Text(" item".into()),
            ])],
            notes: Vec::new(),
            suppress_marker: false,
        };
        assert_eq!(
            render_rich_fragment_with_list_context(&continuation_para, 0, true, Some((false, 1))),
            "  Continuation of **checked** item"
        );

        let continuation_wrapped = RichUnitFragment {
            unit_index: 5,
            blocks: vec![RichBlock::List {
                ordered: false,
                start: 1,
                items: vec![RichListItem {
                    checked: None,
                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                        "Unwrapped continuation".into(),
                    )])],
                }],
            }],
            notes: Vec::new(),
            suppress_marker: false,
        };
        assert_eq!(
            render_rich_fragment_with_list_context(
                &continuation_wrapped,
                0,
                true,
                Some((false, 1))
            ),
            "  Unwrapped continuation"
        );

        let nested_child = RichUnitFragment {
            unit_index: 6,
            blocks: vec![RichBlock::List {
                ordered: true,
                start: 1,
                items: vec![RichListItem {
                    checked: None,
                    blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                        "Nested ordered child item".into(),
                    )])],
                }],
            }],
            notes: Vec::new(),
            suppress_marker: false,
        };
        assert_eq!(
            render_rich_fragment_with_list_context(&nested_child, 1, false, Some((true, 2))),
            "  2. Nested ordered child item"
        );
    }

    /// Verifies `render_rich_fragment_with_list_indent_parts` applies exact
    /// CommonMark column indentation (0, 2, 3, and 4 spaces) to list items and
    /// unwrapped continuations while keeping footnote definitions unindented at
    /// column 0 (`AOE-16` / `AOE-03R3`).
    ///
    /// Accepts no parameters. Exercises ordered 1-digit (`3` cols) and 2-digit
    /// (`4` cols) child and continuation indents plus an orphan continuation
    /// (`0` cols) and footnote definitions. Panics on indentation drift.
    #[test]
    fn render_rich_fragment_with_list_indent_parts_respects_exact_columns() {
        let child_item = RichUnitFragment {
            unit_index: 2,
            blocks: vec![RichBlock::Paragraph(vec![
                RichInline::Text("Child with ref".into()),
                RichInline::NoteRef {
                    id: "n1".into(),
                    label: "1".into(),
                },
            ])],
            notes: vec![RichNote {
                id: "n1".into(),
                label: "1".into(),
                blocks: vec![RichBlock::Paragraph(vec![RichInline::Text(
                    "Footnote stays at col 0.".into(),
                )])],
            }],
            suppress_marker: false,
        };
        let mut emitted = BTreeSet::new();
        let (body_col3, notes_col3) = render_rich_fragment_with_list_indent_parts(
            &child_item,
            &mut emitted,
            3,
            false,
            Some((true, 1)),
        );
        assert_eq!(body_col3, "   1. Child with ref[^1]");
        assert_eq!(notes_col3, "[^1]: Footnote stays at col 0.");

        let mut emitted_col4 = BTreeSet::new();
        let (body_col4, _) = render_rich_fragment_with_list_indent_parts(
            &child_item,
            &mut emitted_col4,
            4,
            false,
            Some((false, 1)),
        );
        assert_eq!(body_col4, "    - Child with ref[^1]");

        let continuation = RichUnitFragment {
            unit_index: 3,
            blocks: vec![RichBlock::Paragraph(vec![
                RichInline::Text("Line one".into()),
                RichInline::LineBreak,
                RichInline::Text("Line two".into()),
            ])],
            notes: Vec::new(),
            suppress_marker: false,
        };
        let mut emitted_cont = BTreeSet::new();
        let (cont_col3, _) = render_rich_fragment_with_list_indent_parts(
            &continuation,
            &mut emitted_cont,
            3,
            true,
            Some((true, 1)),
        );
        assert_eq!(cont_col3, "   Line one  \n   Line two");

        let (cont_orphan, _) = render_rich_fragment_with_list_indent_parts(
            &continuation,
            &mut emitted_cont,
            0,
            true,
            Some((true, 1)),
        );
        assert_eq!(cont_orphan, "Line one  \nLine two");
    }
}
