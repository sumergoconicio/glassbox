//! Module: glassbox-inspect typed `anydoc::model` to `rich_projection` AST converter.
//! File: anydoc_render.rs.
//! Responsibility: Convert private `anydoc::model` blocks, inlines, tables, lists, and notes
//! into format-agnostic `rich_projection` fragments without exposing `anydoc` types publicly,
//! suppress synthetic anchors, preserve merged-cell origin-once semantics, and project
//! bounded legacy worksheet previews into typed GFM tables.

use crate::legacy_sheet::BoundedSheetPreview;
use crate::rich_projection::{
    RichBlock, RichInline, RichListItem, RichNote, RichTable, RichTableCell, RichUnitFragment,
};
use anydoc::model::{
    Block, CellSlot, ImageSource, Inline, LinkTarget, List, ListItem, MarkerKind, Note, Style,
    Table, TableKind,
};
use std::collections::{HashMap, HashSet};

/// Converts `anydoc` blocks and candidate note definitions bound to one planned source unit
/// into a private [`RichUnitFragment`].
///
/// Accepts the original 1-based `unit_index`, bound `anydoc` `blocks`, candidate `notes`,
/// whether outer `bodymatter:v1` markers should be suppressed (`suppress_marker`), and an
/// optional `note_id_prefix` used when isolating multi-part documents whose part-local note
/// identifiers could otherwise collide across units. Strips all `Inline::Anchor` nodes and
/// heading anchor IDs, drops anchor-only paragraphs, lifts task checkboxes into
/// [`RichListItem::checked`], preserves merged table cell covered slots, and attaches only
/// notes transitively referenced by the retained blocks. Performs no I/O and cannot fail.
pub(crate) fn convert_anydoc_unit_to_fragment(
    unit_index: usize,
    blocks: &[Block],
    notes: &[Note],
    suppress_marker: bool,
    note_id_prefix: Option<&str>,
) -> RichUnitFragment {
    let mut id_map: HashMap<&str, String> = HashMap::with_capacity(notes.len());
    let mut label_map: HashMap<String, String> = HashMap::with_capacity(notes.len());
    for note in notes {
        let scoped_id = match note_id_prefix {
            Some(prefix) if !prefix.is_empty() => format!("{prefix}_{}", note.id),
            _ => note.id.clone(),
        };
        let label = sanitize_note_token(&scoped_id);
        id_map
            .entry(note.id.as_str())
            .or_insert_with(|| scoped_id.clone());
        label_map.entry(scoped_id).or_insert(label);
    }

    let ctx = ConvertCtx {
        id_map: &id_map,
        label_map: &label_map,
        note_id_prefix,
    };

    let rich_blocks = convert_blocks(blocks, &ctx);

    // Collect transitively referenced note IDs from the converted blocks and candidate notes.
    let mut referenced = collect_rich_note_refs(&rich_blocks);
    let mut candidate_notes: HashMap<String, &Note> = HashMap::new();
    for note in notes {
        let scoped = ctx.resolve_note_id(&note.id);
        candidate_notes.entry(scoped).or_insert(note);
    }

    let mut converted_notes_by_id: HashMap<String, RichNote> = HashMap::new();
    let mut queue: Vec<String> = referenced.iter().cloned().collect();
    while let Some(scoped_id) = queue.pop() {
        if converted_notes_by_id.contains_key(&scoped_id) {
            continue;
        }
        let Some(raw_note) = candidate_notes.get(&scoped_id) else {
            continue;
        };
        let note_blocks = convert_blocks(&raw_note.blocks, &ctx);
        if note_blocks.is_empty() {
            continue;
        }
        for nested_id in collect_rich_note_refs(&note_blocks) {
            if referenced.insert(nested_id.clone()) {
                queue.push(nested_id);
            }
        }
        let label = ctx.resolve_note_label(&scoped_id);
        converted_notes_by_id.insert(
            scoped_id.clone(),
            RichNote {
                id: scoped_id,
                label,
                blocks: note_blocks,
            },
        );
    }

    // Preserve deterministic definition order from `notes` and deduplicate by scoped ID.
    let mut seen_notes = HashSet::new();
    let mut retained_notes = Vec::with_capacity(converted_notes_by_id.len());
    for note in notes {
        let scoped = ctx.resolve_note_id(&note.id);
        if seen_notes.insert(scoped.clone())
            && let Some(rich_note) = converted_notes_by_id.remove(&scoped)
        {
            retained_notes.push(rich_note);
        }
    }

    RichUnitFragment {
        unit_index,
        blocks: rich_blocks,
        notes: retained_notes,
        suppress_marker,
    }
}

/// Converts a bounded legacy workbook preview ([`BoundedSheetPreview`]) into a typed
/// [`RichUnitFragment`] containing a single [`RichBlock::Table`].
///
/// Accepts a [`BoundedSheetPreview`]. Row `0` becomes the single header row and rows `1..`
/// become data rows, with every cell encoded as an uncovered [`RichTableCell::plain`] so
/// `rich_projection` escapes pipes, HTML, and controls safely while preserving the exact
/// original `sheet_index` and bounded preview rows. Returns an empty-block fragment when
/// `preview.rows` is empty. Performs no I/O and cannot fail.
pub fn bounded_sheet_preview_to_fragment(preview: &BoundedSheetPreview) -> RichUnitFragment {
    if preview.rows.is_empty() {
        return RichUnitFragment {
            unit_index: preview.sheet_index,
            blocks: Vec::new(),
            notes: Vec::new(),
            suppress_marker: false,
        };
    }

    let width = preview.rows.iter().map(Vec::len).max().unwrap_or(0);
    let to_cells = |row: &Vec<String>| -> Vec<RichTableCell> {
        let mut cells: Vec<RichTableCell> = row
            .iter()
            .map(|value| RichTableCell::plain(value.as_str()))
            .collect();
        while cells.len() < width {
            cells.push(RichTableCell::plain(""));
        }
        cells
    };

    let headers = vec![to_cells(&preview.rows[0])];
    let rows = preview.rows[1..].iter().map(to_cells).collect();

    RichUnitFragment {
        unit_index: preview.sheet_index,
        blocks: vec![RichBlock::Table(RichTable { headers, rows })],
        notes: Vec::new(),
        suppress_marker: false,
    }
}

/// Internal conversion context holding note identifier scoping and label resolution maps.
struct ConvertCtx<'a> {
    id_map: &'a HashMap<&'a str, String>,
    label_map: &'a HashMap<String, String>,
    note_id_prefix: Option<&'a str>,
}

impl ConvertCtx<'_> {
    /// Resolves a raw `anydoc` note ID into its scoped [`RichNote::id`].
    ///
    /// Accepts a raw note identifier slice. Returns the mapped scoped ID when defined in
    /// `id_map`, or applies `note_id_prefix` deterministically otherwise. Cannot fail.
    fn resolve_note_id(&self, raw_id: &str) -> String {
        if let Some(mapped) = self.id_map.get(raw_id) {
            return mapped.clone();
        }
        match self.note_id_prefix {
            Some(prefix) if !prefix.is_empty() => format!("{prefix}_{raw_id}"),
            _ => raw_id.to_owned(),
        }
    }

    /// Resolves a scoped note ID into its GFM-safe footnote display label.
    ///
    /// Accepts a scoped note ID slice. Returns the mapped display label or a sanitized
    /// fallback token. Cannot fail.
    fn resolve_note_label(&self, scoped_id: &str) -> String {
        self.label_map
            .get(scoped_id)
            .cloned()
            .unwrap_or_else(|| sanitize_note_token(scoped_id))
    }
}

/// Sanitizes a raw note identifier into a clean GFM footnote label token.
///
/// Accepts a raw identifier string. Keeps ASCII alphanumeric characters, `_`, `.`, and
/// single internal `-` separators, defaulting to `"note"` if no allowed characters exist.
/// Performs no I/O and cannot fail.
fn sanitize_note_token(raw: &str) -> String {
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
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "note".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Converts a slice of `anydoc::model::Block` values into [`RichBlock`] nodes.
///
/// Accepts `blocks` and [`ConvertCtx`]. Drops anchor-only paragraphs and empty constructs
/// while unwrapping trivial single-cell `TableKind::Layout` wrappers into their inner blocks.
/// Performs no I/O and cannot fail.
fn convert_blocks(blocks: &[Block], ctx: &ConvertCtx<'_>) -> Vec<RichBlock> {
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        convert_block_into(block, ctx, &mut out);
    }
    out
}

/// Converts one `anydoc::model::Block` and appends zero or more [`RichBlock`] values into `out`.
///
/// Accepts a single block, conversion context, and output vector. Handles headings,
/// paragraphs, lists (ordered, unordered, nested, task checkboxes), block quotes, code
/// blocks, display math, tables (including merged-cell grids and trivial layout unwrapping),
/// and thematic breaks. Performs no I/O and cannot fail.
fn convert_block_into(block: &Block, ctx: &ConvertCtx<'_>, out: &mut Vec<RichBlock>) {
    match block {
        Block::Heading {
            level,
            anchor: _,
            content,
        } => {
            let inlines = convert_inlines(content, ctx);
            if has_visible_rich_inlines(&inlines) {
                out.push(RichBlock::Heading {
                    level: (*level).clamp(1, 6),
                    inlines,
                });
            }
        }
        Block::Paragraph(inlines) => {
            let had_anchor = inlines.iter().any(|item| matches!(item, Inline::Anchor(_)));
            let converted = convert_inlines(inlines, ctx);
            if converted.is_empty() || (had_anchor && !has_visible_rich_inlines(&converted)) {
                return;
            }
            if has_visible_rich_inlines(&converted) {
                out.push(RichBlock::Paragraph(converted));
            }
        }
        Block::List(list) => {
            if let Some(rich_list) = convert_list(list, ctx) {
                out.push(rich_list);
            }
        }
        Block::BlockQuote(inner) => {
            let converted = convert_blocks(inner, ctx);
            if !converted.is_empty() {
                out.push(RichBlock::BlockQuote(converted));
            }
        }
        Block::CodeBlock { lang, text } => {
            out.push(RichBlock::CodeBlock {
                language: lang
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned),
                code: text.clone(),
            });
        }
        Block::Math(tex) => {
            let trimmed = tex.trim();
            if !trimmed.is_empty() {
                out.push(RichBlock::MathBlock(trimmed.to_owned()));
            }
        }
        Block::Table(table) => {
            if table.kind == TableKind::Layout && table.is_single_cell() {
                if let Some(CellSlot::Origin(cell)) = table.grid.first().and_then(|r| r.first()) {
                    for child in &cell.blocks {
                        convert_block_into(child, ctx, out);
                    }
                }
            } else if let Some(rich_table) = convert_table(table, ctx) {
                out.push(RichBlock::Table(rich_table));
            }
        }
        Block::Rule => {
            out.push(RichBlock::ThematicBreak);
        }
    }
}

/// Converts an `anydoc::model::List` into [`RichBlock::List`], preserving start ordinals,
/// nested sub-lists, and task-list checkboxes.
///
/// Accepts a list reference and conversion context. Returns `Some(RichBlock::List)` when at
/// least one non-empty item survives, or `None` for empty lists. Performs no I/O and cannot fail.
fn convert_list(list: &List, ctx: &ConvertCtx<'_>) -> Option<RichBlock> {
    if list.items.is_empty() {
        return None;
    }
    let ordered = list.ordered();
    let start = usize::try_from(list.start).unwrap_or(1).max(1);
    let mut items = Vec::with_capacity(list.items.len());

    for item in &list.items {
        if let Some(converted) = convert_list_item(item, ctx) {
            items.push(converted);
        }
    }

    if items.is_empty() {
        None
    } else {
        Some(RichBlock::List {
            ordered,
            start,
            items,
        })
    }
}

/// Converts one `anydoc::model::ListItem` into [`RichListItem`], lifting leading checkbox
/// controls or task prefixes (`[x]`, `[ ]`, `☑`, `☒`, `☐`) into `checked`.
///
/// Accepts a list item reference and conversion context. Returns `Some(RichListItem)` when
/// the item carries either a checkbox state or retained nested blocks, or `None` when empty.
/// Performs no I/O and cannot fail.
fn convert_list_item(item: &ListItem, ctx: &ConvertCtx<'_>) -> Option<RichListItem> {
    let mut checked: Option<bool> = None;
    let mut rich_blocks: Vec<RichBlock> = Vec::with_capacity(item.blocks.len());

    for (idx, block) in item.blocks.iter().enumerate() {
        if idx == 0
            && let Block::Paragraph(inlines) = block
            && let Some((state, rest_inlines)) = extract_leading_task_checkbox(inlines)
        {
            checked = Some(state);
            let converted = convert_inlines(&rest_inlines, ctx);
            if has_visible_rich_inlines(&converted) {
                rich_blocks.push(RichBlock::Paragraph(converted));
            }
            continue;
        }
        convert_block_into(block, ctx, &mut rich_blocks);
    }

    // Preserve explicit composite source marker labels (e.g. "1-a)") when no checkbox was lifted.
    if checked.is_none()
        && let Some(label) = item
            .marker_label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let prefix = RichInline::Text(format!("{label} "));
        match rich_blocks.first_mut() {
            Some(RichBlock::Paragraph(inlines)) => inlines.insert(0, prefix),
            _ => rich_blocks.insert(0, RichBlock::Paragraph(vec![prefix])),
        }
    }

    if rich_blocks.is_empty() && checked.is_none() {
        return None;
    }

    Some(RichListItem {
        checked,
        blocks: rich_blocks,
    })
}

/// Detects and strips a leading task-list checkbox from a list item's opening paragraph inlines.
///
/// Accepts the raw inline slice of a list item's first paragraph. Recognizes:
/// 1. Typed `Inline::Checkbox(bool)` (stripping a single leading space from the next text run).
/// 2. Plain text task prefixes `[x]`, `[X]`, `[ ]`, `☑`, `☒`, `☐` (at start of item).
///
/// Returns `Some((checked, remaining_inlines))` when a task checkbox was found, or `None`
/// for ordinary list items. Performs no I/O and cannot fail.
fn extract_leading_task_checkbox(inlines: &[Inline]) -> Option<(bool, Vec<Inline>)> {
    let first_non_anchor = inlines
        .iter()
        .position(|inline| !matches!(inline, Inline::Anchor(_)))?;

    match &inlines[first_non_anchor] {
        Inline::Checkbox(state) => {
            let mut rest = inlines[first_non_anchor + 1..].to_vec();
            trim_single_leading_space(&mut rest);
            Some((*state, rest))
        }
        Inline::Text { text, style } if !style.code => {
            let trimmed_start = text.trim_start_matches([' ', '\t']);
            let (state, remainder) = if let Some(after) = trimmed_start
                .strip_prefix("[x] ")
                .or_else(|| trimmed_start.strip_prefix("[X] "))
                .or_else(|| trimmed_start.strip_prefix("☑ "))
                .or_else(|| trimmed_start.strip_prefix("☒ "))
            {
                (true, after)
            } else if matches!(trimmed_start, "[x]" | "[X]" | "☑" | "☒") {
                (true, "")
            } else if let Some(after) = trimmed_start
                .strip_prefix("[ ] ")
                .or_else(|| trimmed_start.strip_prefix("☐ "))
            {
                (false, after)
            } else if matches!(trimmed_start, "[ ]" | "☐") {
                (false, "")
            } else {
                return None;
            };

            let mut rest = Vec::with_capacity(inlines.len().saturating_sub(first_non_anchor));
            if !remainder.is_empty() {
                rest.push(Inline::Text {
                    text: remainder.to_owned(),
                    style: *style,
                });
            }
            rest.extend_from_slice(&inlines[first_non_anchor + 1..]);
            if remainder.is_empty() {
                trim_single_leading_space(&mut rest);
            }
            Some((state, rest))
        }
        _ => None,
    }
}

/// Trims a single leading ASCII space or tab from the first `Inline::Text` element if present.
///
/// Accepts a mutable inline vector. Prevents double spaces immediately after a stripped
/// checkbox marker (`- [x]  done` -> `- [x] done`). Performs no I/O and cannot fail.
fn trim_single_leading_space(inlines: &mut Vec<Inline>) {
    if let Some(Inline::Text { text, .. }) = inlines.first_mut() {
        if let Some(stripped) = text.strip_prefix(' ').or_else(|| text.strip_prefix('\t')) {
            *text = stripped.to_owned();
        }
        if text.is_empty() {
            inlines.remove(0);
        }
    }
}

/// Converts an `anydoc::model::Table` into a [`RichTable`], emitting each merged cell origin
/// exactly once and marking covered grid positions with [`RichTableCell::covered()`].
///
/// Accepts an `anydoc` table reference and conversion context. Preserves explicit header
/// rows (`table.header_rows > 0`) in `RichTable::headers` and body rows in `RichTable::rows`,
/// trims trailing all-empty uncovered rows, and returns `None` for empty tables.
/// Performs no I/O and cannot fail.
fn convert_table(table: &Table, ctx: &ConvertCtx<'_>) -> Option<RichTable> {
    if table.grid.is_empty() {
        return None;
    }

    let max_width = table.grid.iter().map(Vec::len).max().unwrap_or(0);
    if max_width == 0 {
        return None;
    }

    let mut converted_rows: Vec<Vec<RichTableCell>> = Vec::with_capacity(table.grid.len());
    for grid_row in &table.grid {
        let mut row_cells = Vec::with_capacity(max_width);
        for slot in grid_row {
            match slot {
                CellSlot::Origin(cell) => {
                    let inlines = convert_cell_blocks(&cell.blocks, ctx);
                    row_cells.push(RichTableCell {
                        inlines,
                        col_span: (cell.col_span as usize).max(1),
                        row_span: (cell.row_span as usize).max(1),
                        is_covered: false,
                    });
                }
                CellSlot::Covered { .. } => {
                    row_cells.push(RichTableCell::covered());
                }
            }
        }
        while row_cells.len() < max_width {
            row_cells.push(RichTableCell::plain(""));
        }
        converted_rows.push(row_cells);
    }

    // Pop trailing rows that have neither visible cell content nor covered merge slots.
    while converted_rows.len() > 1
        && converted_rows.last().is_some_and(|row| {
            row.iter()
                .all(|cell| !cell.is_covered && !has_visible_rich_inlines(&cell.inlines))
        })
    {
        converted_rows.pop();
    }

    // Trim trailing all-empty uncovered columns while keeping covered merge columns intact.
    let active_width = converted_rows
        .iter()
        .map(|row| {
            row.iter()
                .rposition(|cell| cell.is_covered || has_visible_rich_inlines(&cell.inlines))
                .map_or(0, |idx| idx + 1)
        })
        .max()
        .unwrap_or(0);
    if active_width == 0 {
        return None;
    }
    for row in &mut converted_rows {
        row.truncate(active_width);
    }

    let header_count = table.header_rows.min(converted_rows.len());
    let body_rows = converted_rows.split_off(header_count);
    let headers = converted_rows;

    Some(RichTable {
        headers,
        rows: body_rows,
    })
}

/// Flattens block content inside a table cell into typed [`RichInline`] spans separated by
/// [`RichInline::LineBreak`].
///
/// Accepts a cell's block slice and conversion context. Preserves bold/italic/code/math/link/note
/// spans inside cells, joins multiple paragraphs or list items with `RichInline::LineBreak`
/// (rendered as `<br>` after escaping by `rich_projection`), and flattens nested tables
/// cleanly without breaking outer GFM pipe syntax. Performs no I/O and cannot fail.
fn convert_cell_blocks(blocks: &[Block], ctx: &ConvertCtx<'_>) -> Vec<RichInline> {
    let mut parts: Vec<Vec<RichInline>> = Vec::new();
    for block in blocks {
        collect_cell_block_parts(block, ctx, &mut parts);
    }

    let mut out = Vec::new();
    for (idx, part) in parts.into_iter().enumerate() {
        if idx > 0 {
            out.push(RichInline::LineBreak);
        }
        out.extend(part);
    }
    out
}

/// Appends one cell-internal block's inline representation(s) into `parts`.
///
/// Accepts a block reference, conversion context, and mutable part list. Performs no I/O
/// and cannot fail.
fn collect_cell_block_parts(block: &Block, ctx: &ConvertCtx<'_>, parts: &mut Vec<Vec<RichInline>>) {
    match block {
        Block::Paragraph(inlines) => {
            let converted = convert_inlines(inlines, ctx);
            if has_visible_rich_inlines(&converted) {
                parts.push(converted);
            }
        }
        Block::Heading { content, .. } => {
            let converted = convert_inlines(content, ctx);
            if has_visible_rich_inlines(&converted) {
                parts.push(vec![RichInline::Bold(converted)]);
            }
        }
        Block::CodeBlock { text, .. } => {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                parts.push(vec![RichInline::Code(trimmed.to_owned())]);
            }
        }
        Block::Math(tex) => {
            let trimmed = tex.trim();
            if !trimmed.is_empty() {
                parts.push(vec![RichInline::Math(trimmed.to_owned())]);
            }
        }
        Block::BlockQuote(inner) => {
            for child in inner {
                collect_cell_block_parts(child, ctx, parts);
            }
        }
        Block::List(list) => {
            for (idx, item) in list.items.iter().enumerate() {
                let mut item_parts = Vec::new();
                for child in &item.blocks {
                    collect_cell_block_parts(child, ctx, &mut item_parts);
                }
                if item_parts.is_empty() {
                    continue;
                }
                let marker = match (&item.marker_label, list.marker) {
                    (Some(label), _) => format!("{label} "),
                    (None, MarkerKind::Bullet) => "• ".to_owned(),
                    (None, kind) => {
                        format!("{} ", kind.label(list.start.saturating_add(idx as u64)))
                    }
                };
                let mut flat = vec![RichInline::Text(marker)];
                for (part_idx, part) in item_parts.into_iter().enumerate() {
                    if part_idx > 0 {
                        flat.push(RichInline::SoftBreak);
                    }
                    flat.extend(part);
                }
                parts.push(flat);
            }
        }
        Block::Table(nested) => {
            for row in &nested.grid {
                let mut row_inlines = Vec::new();
                let mut had_any = false;
                for (col_idx, slot) in row.iter().enumerate() {
                    if col_idx > 0 {
                        row_inlines.push(RichInline::Text(" / ".to_owned()));
                    }
                    if let CellSlot::Origin(cell) = slot {
                        let cell_inlines = convert_cell_blocks(&cell.blocks, ctx);
                        if has_visible_rich_inlines(&cell_inlines) {
                            had_any = true;
                            row_inlines.extend(cell_inlines);
                        }
                    }
                }
                if had_any {
                    parts.push(row_inlines);
                }
            }
        }
        Block::Rule => {}
    }
}

/// Normalized inline intermediate representation used to coalesce adjacent same-style runs
/// and strip synthetic anchors prior to building [`RichInline`] trees.
enum NormInline<'a> {
    Text {
        text: String,
        style: Style,
    },
    Link {
        content: &'a [Inline],
        target: &'a LinkTarget,
    },
    Image {
        alt: &'a str,
        source: &'a ImageSource,
    },
    NoteRef(&'a str),
    LineBreak,
    Math(&'a str),
    Checkbox(bool),
}

/// Normalizes an `anydoc` inline slice by stripping `Inline::Anchor`, dropping empty text runs,
/// clearing styles on whitespace-only runs, and merging adjacent same-style text runs.
///
/// Accepts raw `anydoc` inlines. Returns normalized [`NormInline`] items. Performs no I/O
/// and cannot fail.
fn normalize_inlines<'a>(inlines: &'a [Inline]) -> Vec<NormInline<'a>> {
    let mut out: Vec<NormInline<'a>> = Vec::with_capacity(inlines.len());
    for inline in inlines {
        match inline {
            Inline::Anchor(_) => {}
            Inline::Text { text, style } => {
                if text.is_empty() {
                    continue;
                }
                let style = if text.trim().is_empty() {
                    Style::PLAIN
                } else {
                    *style
                };
                if let Some(NormInline::Text {
                    text: prev,
                    style: prev_style,
                }) = out.last_mut()
                    && *prev_style == style
                {
                    prev.push_str(text);
                    continue;
                }
                // Bridge [styled S (non-code)][whitespace plain][styled S] into one styled run.
                if style != Style::PLAIN
                    && !style.code
                    && out.len() >= 2
                    && matches!(
                        &out[out.len() - 1],
                        NormInline::Text { text: ws, style: s } if *s == Style::PLAIN && ws.trim().is_empty()
                    )
                    && matches!(
                        &out[out.len() - 2],
                        NormInline::Text { style: s, .. } if *s == style
                    )
                {
                    let Some(NormInline::Text { text: ws, .. }) = out.pop() else {
                        unreachable!()
                    };
                    let Some(NormInline::Text { text: prev, .. }) = out.last_mut() else {
                        unreachable!()
                    };
                    prev.push_str(&ws);
                    prev.push_str(text);
                    continue;
                }
                out.push(NormInline::Text {
                    text: text.clone(),
                    style,
                });
            }
            Inline::Link { content, target } => out.push(NormInline::Link { content, target }),
            Inline::Image { alt, source } => out.push(NormInline::Image { alt, source }),
            Inline::NoteRef(id) => out.push(NormInline::NoteRef(id.as_str())),
            Inline::LineBreak => out.push(NormInline::LineBreak),
            Inline::Math(tex) => {
                let trimmed = tex.trim();
                if !trimmed.is_empty() {
                    out.push(NormInline::Math(trimmed));
                }
            }
            Inline::Checkbox(checked) => out.push(NormInline::Checkbox(*checked)),
        }
    }
    out
}

/// Converts a slice of `anydoc::model::Inline` spans into [`RichInline`] values.
///
/// Accepts raw `anydoc` inlines and [`ConvertCtx`]. Strips `Inline::Anchor`, preserves bold,
/// italic, strikethrough, inline code, inline math, external/relative hyperlinks, footnote
/// references, and line breaks, and degrades internal anchor links to their visible text so
/// suppressed anchors never produce broken `#fragment` links. Performs no I/O and cannot fail.
fn convert_inlines(inlines: &[Inline], ctx: &ConvertCtx<'_>) -> Vec<RichInline> {
    let normalized = normalize_inlines(inlines);
    let mut out = Vec::with_capacity(normalized.len());

    for (idx, item) in normalized.iter().enumerate() {
        match item {
            NormInline::Text { text, style } => {
                push_styled_text(text, *style, &mut out);
            }
            NormInline::Link { content, target } => {
                let label_inlines = convert_inlines(content, ctx);
                match target {
                    LinkTarget::External(url) | LinkTarget::Relative(url) => {
                        let trimmed_url = url.trim();
                        if trimmed_url.is_empty() {
                            out.extend(label_inlines);
                        } else {
                            out.push(RichInline::Link {
                                text: label_inlines,
                                url: trimmed_url.to_owned(),
                                title: None,
                            });
                        }
                    }
                    // Synthetic/internal anchors are suppressed per ADR-002; retain visible label text.
                    LinkTarget::Anchor(_) => {
                        out.extend(label_inlines);
                    }
                }
            }
            NormInline::Image { alt, source } => {
                let trimmed_alt = alt.trim();
                match source {
                    ImageSource::External(url) if !url.trim().is_empty() => {
                        let text = if trimmed_alt.is_empty() {
                            Vec::new()
                        } else {
                            vec![RichInline::Text(trimmed_alt.to_owned())]
                        };
                        out.push(RichInline::Link {
                            text,
                            url: url.trim().to_owned(),
                            title: None,
                        });
                    }
                    _ => {
                        if !trimmed_alt.is_empty() {
                            out.push(RichInline::Text(trimmed_alt.to_owned()));
                        }
                    }
                }
            }
            NormInline::NoteRef(raw_id) => {
                let scoped_id = ctx.resolve_note_id(raw_id);
                let label = ctx.resolve_note_label(&scoped_id);
                out.push(RichInline::NoteRef {
                    id: scoped_id,
                    label,
                });
            }
            NormInline::LineBreak => {
                out.push(RichInline::LineBreak);
            }
            NormInline::Math(tex) => {
                out.push(RichInline::Math((*tex).to_owned()));
            }
            NormInline::Checkbox(checked) => {
                let mut token = if *checked { "[x]" } else { "[ ]" }.to_owned();
                let next_needs_space = matches!(
                    normalized.get(idx + 1),
                    Some(NormInline::Text { text, .. }) if !text.starts_with(char::is_whitespace)
                );
                if next_needs_space {
                    token.push(' ');
                }
                out.push(RichInline::Text(token));
            }
        }
    }

    out
}

/// Converts one styled text string into [`RichInline`] nodes, moving outer whitespace outside
/// emphasis/code delimiters so CommonMark flanking rules always hold.
///
/// Accepts raw text, resolved [`Style`], and mutable output vector. Wraps code spans inside
/// italic/bold/strikethrough when combined styles exist. Performs no I/O and cannot fail.
fn push_styled_text(text: &str, style: Style, out: &mut Vec<RichInline>) {
    if text.is_empty() {
        return;
    }
    if style == Style::PLAIN {
        out.push(RichInline::Text(text.to_owned()));
        return;
    }

    let core_start = text.len() - text.trim_start().len();
    let core_end = text.trim_end().len();
    if core_start >= core_end {
        out.push(RichInline::Text(text.to_owned()));
        return;
    }

    let lead = &text[..core_start];
    let core = &text[core_start..core_end];
    let trail = &text[core_end..];

    if !lead.is_empty() {
        out.push(RichInline::Text(lead.to_owned()));
    }

    let mut node = if style.code {
        RichInline::Code(core.to_owned())
    } else {
        RichInline::Text(core.to_owned())
    };
    if style.italic {
        node = RichInline::Italic(vec![node]);
    }
    if style.bold {
        node = RichInline::Bold(vec![node]);
    }
    if style.strike {
        node = RichInline::Strikethrough(vec![node]);
    }
    out.push(node);

    if !trail.is_empty() {
        out.push(RichInline::Text(trail.to_owned()));
    }
}

/// Reports whether a [`RichInline`] slice contains any non-whitespace visible content.
///
/// Accepts a slice of rich inlines. Returns `true` when any text, code, math, link, or note
/// reference carries visible content. Performs no I/O and cannot fail.
fn has_visible_rich_inlines(inlines: &[RichInline]) -> bool {
    inlines.iter().any(|inline| match inline {
        RichInline::Text(text) | RichInline::Code(text) | RichInline::Math(text) => {
            !text.trim().is_empty()
        }
        RichInline::Bold(xs) | RichInline::Italic(xs) | RichInline::Strikethrough(xs) => {
            has_visible_rich_inlines(xs)
        }
        RichInline::Link { text, url, .. } => {
            !url.trim().is_empty() || has_visible_rich_inlines(text)
        }
        RichInline::NoteRef { .. } => true,
        RichInline::LineBreak | RichInline::SoftBreak => false,
    })
}

/// Collects all [`RichInline::NoteRef::id`] identifiers referenced inside a slice of [`RichBlock`]s.
///
/// Accepts a rich block slice. Returns a deduplicated set of referenced note IDs.
/// Performs no I/O and cannot fail.
fn collect_rich_note_refs(blocks: &[RichBlock]) -> HashSet<String> {
    fn walk_inlines(inlines: &[RichInline], out: &mut HashSet<String>) {
        for inline in inlines {
            match inline {
                RichInline::NoteRef { id, .. } => {
                    out.insert(id.clone());
                }
                RichInline::Bold(xs)
                | RichInline::Italic(xs)
                | RichInline::Strikethrough(xs)
                | RichInline::Link { text: xs, .. } => walk_inlines(xs, out),
                RichInline::Text(_)
                | RichInline::Code(_)
                | RichInline::Math(_)
                | RichInline::LineBreak
                | RichInline::SoftBreak => {}
            }
        }
    }

    let mut out = HashSet::new();
    for block in blocks {
        match block {
            RichBlock::Heading { inlines, .. } | RichBlock::Paragraph(inlines) => {
                walk_inlines(inlines, &mut out);
            }
            RichBlock::List { items, .. } => {
                for item in items {
                    out.extend(collect_rich_note_refs(&item.blocks));
                }
            }
            RichBlock::BlockQuote(inner) => {
                out.extend(collect_rich_note_refs(inner));
            }
            RichBlock::Table(table) => {
                for row in table.headers.iter().chain(table.rows.iter()) {
                    for cell in row {
                        if !cell.is_covered {
                            walk_inlines(&cell.inlines, &mut out);
                        }
                    }
                }
            }
            RichBlock::CodeBlock { .. } | RichBlock::MathBlock(_) | RichBlock::ThematicBreak => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rich_projection::{render_plain_fragment, render_rich_fragment};
    use anydoc::model::{Cell, NoteKind, Table};

    #[test]
    fn converts_all_typed_blocks_inlines_checkboxes_notes_and_suppresses_anchors() {
        let mut table = Table::from_rows(
            vec![
                vec![
                    Cell::from_inlines(vec![Inline::plain("Col A")]),
                    Cell::from_inlines(vec![Inline::plain("Pipe | B")]),
                ],
                vec![
                    Cell::from_inlines(vec![Inline::Text {
                        text: "Origin".into(),
                        style: Style {
                            bold: true,
                            ..Style::PLAIN
                        },
                    }]),
                    Cell::from_inlines(vec![Inline::plain("Val")]),
                ],
            ],
            1,
            TableKind::Data,
        );
        // Simulate merged covered slot in row 1 col 1.
        table.grid[1][1] = CellSlot::Covered {
            origin_row: 1,
            origin_col: 0,
        };

        let blocks = vec![
            Block::Paragraph(vec![Inline::Anchor("synthetic-chapter-start".into())]),
            Block::Heading {
                level: 2,
                anchor: Some("h-anchor".into()),
                content: vec![
                    Inline::Anchor("inline-a".into()),
                    Inline::plain("Section Title"),
                ],
            },
            Block::Paragraph(vec![
                Inline::Text {
                    text: "Bold".into(),
                    style: Style {
                        bold: true,
                        ..Style::PLAIN
                    },
                },
                Inline::plain(" and "),
                Inline::Text {
                    text: "italic".into(),
                    style: Style {
                        italic: true,
                        ..Style::PLAIN
                    },
                },
                Inline::plain(" and "),
                Inline::Text {
                    text: "strike".into(),
                    style: Style {
                        strike: true,
                        ..Style::PLAIN
                    },
                },
                Inline::plain(" and "),
                Inline::Text {
                    text: "code()".into(),
                    style: Style {
                        code: true,
                        ..Style::PLAIN
                    },
                },
                Inline::plain(" "),
                Inline::Link {
                    content: vec![Inline::plain("Spec")],
                    target: LinkTarget::External("https://example.invalid/a (b)".into()),
                },
                Inline::NoteRef("fn1".into()),
                Inline::LineBreak,
                Inline::Math("x^2 + y^2".into()),
            ]),
            Block::List(List {
                marker: MarkerKind::Bullet,
                start: 1,
                items: vec![
                    ListItem {
                        blocks: vec![
                            Block::Paragraph(vec![Inline::Checkbox(true), Inline::plain("Done")]),
                            Block::List(List {
                                marker: MarkerKind::Decimal,
                                start: 3,
                                items: vec![ListItem {
                                    blocks: vec![Block::Paragraph(vec![Inline::plain("Nested 3")])],
                                    marker_label: None,
                                }],
                            }),
                        ],
                        marker_label: None,
                    },
                    ListItem {
                        blocks: vec![Block::Paragraph(vec![Inline::plain("[ ] Todo task")])],
                        marker_label: None,
                    },
                ],
            }),
            Block::BlockQuote(vec![Block::Paragraph(vec![Inline::plain("Quoted line")])]),
            Block::CodeBlock {
                lang: Some("rust".into()),
                text: "let x = \"```\";\n<!-- bodymatter:v1 <page number=\"9\"/> -->".into(),
            },
            Block::Math("E = mc^2".into()),
            Block::Table(table),
            Block::Rule,
        ];

        let notes = vec![
            Note {
                id: "fn1".into(),
                kind: NoteKind::Footnote,
                blocks: vec![Block::Paragraph(vec![Inline::plain(
                    "Referenced note body.",
                )])],
            },
            Note {
                id: "fn2".into(),
                kind: NoteKind::Footnote,
                blocks: vec![Block::Paragraph(vec![Inline::plain("Unreferenced note.")])],
            },
        ];

        let fragment = convert_anydoc_unit_to_fragment(1, &blocks, &notes, false, None);
        assert_eq!(
            fragment.notes.len(),
            1,
            "only referenced note must be attached"
        );
        assert_eq!(fragment.notes[0].id, "fn1");

        let md = render_rich_fragment(&fragment);
        assert!(!md.contains("synthetic-chapter-start"));
        assert!(!md.contains("h-anchor"));
        assert!(!md.contains("<a id="));
        assert!(md.contains("## Section Title"));
        assert!(md.contains("**Bold**"));
        assert!(md.contains("*italic*"));
        assert!(md.contains("~~strike~~"));
        assert!(md.contains("`code()`"));
        assert!(md.contains("[Spec](https://example.invalid/a%20%28b%29)"));
        assert!(md.contains("[^fn1]"));
        assert!(md.contains("[^fn1]: Referenced note body."));
        assert!(!md.contains("Unreferenced note."));
        assert!(md.contains("$x^2 + y^2$"));
        assert!(md.contains("- [x] Done"));
        assert!(md.contains("3. Nested 3"));
        assert!(md.contains("- [ ] Todo task"));
        assert!(md.contains("> Quoted line"));
        assert!(md.contains("````rust"));
        assert!(md.contains("&lt;!-- bodymatter:v1"));
        assert!(md.contains("$$\nE = mc^2\n$$"));
        assert!(md.contains("| Col A | Pipe \\| B |"));
        assert!(md.contains("| **Origin** |  |"));
        assert!(md.contains("---"));

        let plain = render_plain_fragment(&fragment);
        assert!(plain.contains("Section Title"));
        assert!(plain.contains("Referenced note body."));
        assert!(!plain.contains("Unreferenced note."));
    }

    #[test]
    fn converts_bounded_sheet_preview_to_rich_table_fragment() {
        let preview = BoundedSheetPreview {
            sheet_index: 3,
            sheet_name: "Summary".into(),
            source_part: "Workbook#sheet/3".into(),
            rows: vec![
                vec!["Metric".into(), "Pipe | Col".into()],
                vec!["Alpha".into(), "<script>".into()],
            ],
            truncated_rows: true,
            truncated_cols: false,
            total_observed_rows: 10,
            total_observed_cols: 2,
        };
        let fragment = bounded_sheet_preview_to_fragment(&preview);
        assert_eq!(fragment.unit_index, 3);
        let md = render_rich_fragment(&fragment);
        assert!(md.contains("| Metric | Pipe \\| Col |"));
        assert!(md.contains("| --- | --- |"));
        assert!(md.contains("| Alpha | &lt;script> |"));
    }
}
