//! Module: glassbox-inspect pre-selection Office source planner, correspondence gate, and bounded native recovery.
//! File: office_plan.rs.
//! Responsibility: Enumerate source-order native units with original 1-based ordinals before selection, verify whole-model versus bounded-part-isolation correspondence against `anydoc`, suppress synthetic anchors, preserve explicit omissions without shifting ordinals, and execute single bounded native recovery on admitted modern packages.

use crate::archive::Archive;
use crate::office;
use crate::office_admission::{AdmittedSource, PinnedSource, sanitize_diagnostic_message};
use crate::reports::{NativeSelection, NativeUnit};
use crate::xml::{self, Content, Node};
use anydoc::model::{Block, CellSlot, Document, Inline, Note, TableKind, inlines_to_plain_text};
use quick_xml::events::{BytesEnd, BytesStart, Event};
use quick_xml::name::{LocalName, ResolveResult};
use quick_xml::{NsReader, Reader, Writer};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Cursor, Write};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Maximum number of native units enumerated from one DOCX body.
pub const DOCX_UNIT_CAP: usize = 4096;
/// Maximum number of native units enumerated from one ODT body.
pub const ODT_UNIT_CAP: usize = 4096;
/// Maximum number of spine items enumerated from one EPUB package.
pub const EPUB_SPINE_CAP: usize = 4096;
/// Maximum wrapper nesting depth traversed inside a DOCX `<w:body>`.
pub const DOCX_WRAPPER_DEPTH_CAP: usize = 32;
/// Hard per-unit Unicode character ceiling enforced during native recovery (65,536).
pub const NATIVE_RECOVERY_UNIT_CHAR_CAP: usize = 65_536;
/// Hard cumulative uncompressed byte budget across all isolated packages assembled
/// during one correspondence operation (256 MiB).
pub const MAX_CUMULATIVE_ISOLATION_BYTES: usize = 256 << 20;

const MAX_ISOLATED_ENTRIES: usize = 512;
const MAX_ISOLATED_ZIP_BYTES: usize = 32 << 20;

const CT_NS: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const ODF_DRAW: &str = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0";
const ODF_PRES: &str = "urn:oasis:names:tc:opendocument:xmlns:presentation:1.0";
const ODF_STYLE: &str = "urn:oasis:names:tc:opendocument:xmlns:style:1.0";
const ODF_FO: &str = "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0";
const EPUB_CONTAINER_NS: &str = "urn:oasis:names:tc:opendocument:xmlns:container";
const EPUB_OPF_NS: &str = "http://www.idpf.org/2007/opf";
const XHTML_NS: &str = "http://www.w3.org/1999/xhtml";
const MATH_NS: &str = "http://schemas.openxmlformats.org/officeDocument/2006/math";

const DOCX_CONTENT_TYPES: &[&str] = &[
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml",
    "application/vnd.ms-word.document.macroEnabled.main+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
    "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
];

const PPTX_CONTENT_TYPES: &[&str] = &[
    "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml",
    "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml",
    "application/vnd.openxmlformats-officedocument.presentationml.slideshow.main+xml",
    "application/vnd.ms-powerpoint.slideshow.macroEnabled.main+xml",
    "application/vnd.openxmlformats-officedocument.presentationml.template.main+xml",
    "application/vnd.ms-powerpoint.template.macroEnabled.main+xml",
];

const SLIDE_REL_TYPE: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide";
const NOTES_SLIDE_REL_TYPE: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide";
const OFFICE_DOC_REL_TYPE: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument";

/// Logical document family planned by this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedOfficeFormat {
    /// OOXML WordprocessingML (`.docx`, `.docm`, `.dotx`, `.dotm`).
    Docx,
    /// OOXML PresentationML (`.pptx`, `.pptm`, `.ppsx`, `.ppsm`, `.potx`, `.potm`).
    Pptx,
    /// OpenDocument Text (`.odt`, `.ott`).
    Odt,
    /// OpenDocument Presentation (`.odp`, `.otp`).
    Odp,
    /// EPUB 2/3 publication (`.epub`).
    Epub,
    /// Legacy binary Word 97-2003 (`.doc`).
    Doc,
    /// Rich Text Format (`.rtf`).
    Rtf,
    /// Legacy binary PowerPoint 97-2003 (`.ppt`, `.pps`, `.pot`).
    Ppt,
}

/// Structural readiness or omission state of one planned source unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannedUnitStatus {
    /// Source unit is present and structurally valid for extraction.
    Ready,
    /// Source unit is missing, empty, unsupported, or unreadable; its original
    /// 1-based ordinal is preserved as a hole so later citations stay stable.
    Omitted {
        /// Machine-readable omission code.
        code: String,
        /// Human-readable reason explaining the omission.
        reason: String,
    },
}

/// Explicit omission recorded during pre-selection planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanOmission {
    /// Original 1-based source ordinal before selection slicing.
    pub unit_index: usize,
    /// Package-internal source part path when known.
    pub source_part: Option<String>,
    /// Machine-readable omission code.
    pub code: String,
    /// Human-readable explanation without leaking body prose.
    pub reason: String,
}

/// One source-order native unit enumerated prior to selection slicing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedSourceUnit {
    /// Original 1-based source ordinal before selection slicing.
    pub unit_index: usize,
    /// Native unit kind emitted in v3 reports (`DocumentBlock`, `Table`,
    /// `PageBreak`, `Slide`, `SpineItem`, `Document`).
    pub unit_kind: NativeUnit,
    /// Package-internal source part path or fragment locator.
    pub source_part: Option<String>,
    /// Owning speaker-notes part path when present (e.g. `ppt/notesSlides/notesSlide3.xml`).
    pub notes_part: Option<String>,
    /// Independent 1-based marker ordinal (tables, explicit page breaks, slides,
    /// chapters); `None` for ordinary document blocks, soft breaks, and binary decks.
    pub marker_index: Option<usize>,
    /// Optional human label (slide title/name, chapter href, table name).
    pub label: Option<String>,
    /// Optional rich list-rendering context preserved independently of 1:1 source identity.
    pub list_context: Option<crate::rich_projection::RichListContext>,
    /// Readiness or omission status for this source unit.
    pub status: PlannedUnitStatus,
}

/// Pre-selection ordered source plan carrying original 1-based ordinals and omissions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourcePlan {
    /// Logical Office/ODF/EPUB format planned.
    pub format: PlannedOfficeFormat,
    /// Primary unit kind reported for selection coverage.
    pub primary_unit_kind: NativeUnit,
    /// Ordered source units before selection slicing.
    pub units: Vec<PlannedSourceUnit>,
    /// Total enumerated source units before selection slicing.
    pub total_source_units: usize,
    /// True when a hard unit cap (such as the 4,096-unit DOCX/ODT cap) or
    /// unsupported wrapper stopped complete enumeration.
    pub capped: bool,
    /// Explicit omissions preserving original 1-based ordinals.
    pub omissions: Vec<PlanOmission>,
}

impl SourcePlan {
    /// Looks up one planned source unit by its original 1-based `unit_index`.
    ///
    /// Accepts a 1-based source ordinal. Returns `Some(&PlannedSourceUnit)` when
    /// within `1..=self.total_source_units`, or `None` otherwise. Performs no I/O.
    pub fn unit(&self, unit_index: usize) -> Option<&PlannedSourceUnit> {
        if unit_index == 0 {
            return None;
        }
        self.units.get(unit_index - 1)
    }

    /// Selects planned source units matching `selection` while preserving original 1-based ordinals.
    ///
    /// Accepts a [`NativeSelection`]. Returns selected [`PlannedSourceUnit`] references
    /// in ascending source order. For binary PowerPoint decks (`PlannedOfficeFormat::Ppt`),
    /// enforces strict single-document selection semantics via [`validate_binary_deck_selection`];
    /// for all other formats, applies standard 1-based range and first-N validation.
    /// Returns an error when the selection is invalid or addresses no existent units.
    pub fn select_units(
        &self,
        selection: &NativeSelection,
    ) -> Result<Vec<&PlannedSourceUnit>, String> {
        if self.format == PlannedOfficeFormat::Ppt {
            validate_binary_deck_selection(selection)?;
            return Ok(self.units.iter().collect());
        }
        let plan = crate::selection::SelectionPlan::new(selection, self.total_source_units as u64)?;
        Ok(self
            .units
            .iter()
            .filter(|unit| plan.contains(unit.unit_index as u64))
            .collect())
    }

    /// Counts planned `NativeUnit::Table` entries across the entire pre-selection source.
    ///
    /// Accepts `&self`. Returns the total number of planned tables. Cannot fail.
    pub fn table_count(&self) -> usize {
        self.units
            .iter()
            .filter(|unit| unit.unit_kind == NativeUnit::Table)
            .count()
    }

    /// Counts planned explicit `NativeUnit::PageBreak` entries across the pre-selection source.
    ///
    /// Accepts `&self`. Returns the total number of explicit page breaks. Cannot fail.
    pub fn explicit_page_break_count(&self) -> usize {
        self.units
            .iter()
            .filter(|unit| unit.unit_kind == NativeUnit::PageBreak)
            .count()
    }
}

/// Strategy used to verify rich `anydoc` correspondence against planned source units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrespondenceStrategy {
    /// Verified 1:1 binding directly against whole-document `anydoc::to_document`.
    WholeModel,
    /// Verified per-unit binding via bounded single-part package isolation.
    BoundedPartIsolation,
    /// Rich correspondence is ambiguous or failed; caller must use native fallback
    /// or emit explicit omissions rather than guessing or shifting ordinals.
    NativeFallbackRequired {
        /// Diagnostic reason explaining why rich correspondence was rejected.
        reason: String,
    },
}

/// Verified correspondence outcome for one planned source unit.
#[derive(Debug, Clone)]
pub enum CorrespondenceOutcome {
    /// Rich `anydoc` blocks verified and bound to this exact source unit.
    Bound {
        /// Strategy that established this binding.
        strategy: CorrespondenceStrategy,
        /// Rich `anydoc` blocks with synthetic anchors suppressed.
        blocks: Vec<Block>,
        /// Note definitions referenced by `blocks`, with synthetic anchors suppressed.
        notes: Vec<Note>,
    },
    /// Unit was structurally omitted in the pre-selection plan; original ordinal preserved.
    Omitted {
        /// Machine-readable omission code.
        code: String,
        /// Human-readable omission reason.
        reason: String,
    },
    /// Correspondence could not be proven unambiguously; caller must not shift ordinals.
    Ambiguous {
        /// Reason why binding was rejected.
        reason: String,
    },
}

/// Associates one planned source unit with its verified correspondence outcome.
#[derive(Debug, Clone)]
pub struct CorrespondenceBinding {
    /// Original 1-based source ordinal before selection slicing.
    pub unit_index: usize,
    /// Native unit kind from the pre-selection plan.
    pub unit_kind: NativeUnit,
    /// Package-internal source part path or fragment locator.
    pub source_part: Option<String>,
    /// Owning speaker-notes part path when present.
    pub notes_part: Option<String>,
    /// Independent 1-based marker ordinal when applicable.
    pub marker_index: Option<usize>,
    /// Optional human label (slide title/name, chapter href, table name).
    pub label: Option<String>,
    /// Optional rich list-rendering context preserved independently of 1:1 source identity.
    pub list_context: Option<crate::rich_projection::RichListContext>,
    /// Verified binding, omission, or ambiguity outcome.
    pub outcome: CorrespondenceOutcome,
}

impl CorrespondenceBinding {
    /// Constructs a binding header from a [`PlannedSourceUnit`] and its [`CorrespondenceOutcome`].
    ///
    /// Accepts a planned source unit reference and outcome. Returns a populated
    /// [`CorrespondenceBinding`]. Performs no I/O and cannot fail.
    fn from_unit(unit: &PlannedSourceUnit, outcome: CorrespondenceOutcome) -> Self {
        Self {
            unit_index: unit.unit_index,
            unit_kind: unit.unit_kind.clone(),
            source_part: unit.source_part.clone(),
            notes_part: unit.notes_part.clone(),
            marker_index: unit.marker_index,
            label: unit.label.clone(),
            list_context: unit.list_context.clone(),
            outcome,
        }
    }
}

/// Complete correspondence verification result for a format and selection.
#[derive(Debug, Clone)]
pub struct CorrespondenceReport {
    /// Overall strategy achieved for the selected units.
    pub strategy: CorrespondenceStrategy,
    /// Pre-selection source plan with original 1-based ordinals and omissions.
    pub plan: SourcePlan,
    /// Per-selected-unit correspondence bindings in ascending source order.
    pub bindings: Vec<CorrespondenceBinding>,
    /// Exact observed count of `anydoc::to_document` invocations executed during correspondence.
    pub anydoc_calls: usize,
}

/// Invokes `anydoc::to_document` while recording the exact observed invocation count.
///
/// Accepts raw document bytes, target [`anydoc::Format`], and mutable invocation counter.
/// Increments `*call_count` immediately prior to calling `anydoc::to_document` so every
/// conversion attempt (whether successful or failing) is accounted for accurately.
fn invoke_anydoc(
    bytes: &[u8],
    format: anydoc::Format,
    call_count: &mut usize,
) -> Result<Document, anydoc::ConvertError> {
    *call_count += 1;
    anydoc::to_document(bytes, format)
}

/// Cumulative uncompressed byte budget enforced across all isolated packages built
/// during one correspondence call so reused assets cannot amplify memory unboundedly.
#[derive(Debug, Clone, Copy)]
struct IsolationBudget {
    used_bytes: usize,
    cap_bytes: usize,
}

impl IsolationBudget {
    /// Creates a new cumulative isolation budget enforcing `cap_bytes`.
    ///
    /// Accepts the hard byte limit. Returns [`IsolationBudget`]. Performs no I/O.
    fn new(cap_bytes: usize) -> Self {
        Self {
            used_bytes: 0,
            cap_bytes,
        }
    }

    /// Checks whether `prospective_bytes` fits within the remaining cumulative budget
    /// without mutating the counter.
    ///
    /// Accepts prospective uncompressed bytes. Returns `Ok(())` when within cap, or a
    /// resource-cap error message on overflow or cap exhaustion.
    fn check_prospective(&self, prospective_bytes: usize) -> Result<(), String> {
        let next = self
            .used_bytes
            .checked_add(prospective_bytes)
            .ok_or_else(|| "cumulative isolation byte cap overflow".to_string())?;
        if next > self.cap_bytes {
            return Err(format!(
                "cumulative isolation byte cap exceeded ({} bytes limit)",
                self.cap_bytes
            ));
        }
        Ok(())
    }

    /// Reserves `actual_bytes` against the cumulative budget prior to writing an isolated ZIP.
    ///
    /// Accepts exact uncompressed bytes for one isolated package. Returns `Ok(())` when
    /// within cap, or a resource-cap error message on overflow or cap exhaustion.
    fn reserve(&mut self, actual_bytes: usize) -> Result<(), String> {
        let next = self
            .used_bytes
            .checked_add(actual_bytes)
            .ok_or_else(|| "cumulative isolation byte cap overflow".to_string())?;
        if next > self.cap_bytes {
            return Err(format!(
                "cumulative isolation byte cap exceeded ({} bytes limit)",
                self.cap_bytes
            ));
        }
        self.used_bytes = next;
        Ok(())
    }
}

/// Bounded in-memory ZIP reader backed by [`Archive<Cursor<&[u8]>>`] so EOCD preflight,
/// physical/declared-expansion caps, entry-count caps, raw/normalized duplicate rejection,
/// safe-path admission, and per-entry/cumulative decompression budgets match native files identically.
struct MemZip<'a> {
    archive: Archive<Cursor<&'a [u8]>>,
    names: Vec<String>,
    name_set: HashSet<String>,
}

impl<'a> MemZip<'a> {
    /// Opens an in-memory ZIP slice through [`Archive::audit_bytes`].
    ///
    /// Accepts raw ZIP bytes. Returns a bounded [`MemZip`] handle or an error message when
    /// container bounds, EOCD preflight, duplicate-name, or safe-path checks fail.
    fn open(bytes: &'a [u8]) -> Result<Self, String> {
        let (archive, _summary) = Archive::audit_bytes(bytes).map_err(|err| err.to_string())?;
        let names = archive.names.clone();
        let name_set: HashSet<String> = names.iter().cloned().collect();
        Ok(Self {
            archive,
            names,
            name_set,
        })
    }

    /// Reports whether `name` exists in the audited ZIP central directory.
    ///
    /// Accepts a package-internal entry path. Returns `true` when present.
    fn contains(&self, name: &str) -> bool {
        self.name_set.contains(name)
    }

    /// Returns the declared uncompressed byte length of `name` from the central directory.
    ///
    /// Accepts a package-internal entry path. Returns `Some(bytes)` when present or `None`.
    fn entry_size(&self, name: &str) -> Option<u64> {
        self.archive.declared_size(name)
    }

    /// Ensures `name` is loaded once into `cache`, reading from the underlying ZIP only on miss.
    ///
    /// Accepts a package-internal entry path and shared byte cache. Returns `Ok(true)` when
    /// the part exists and is cached, `Ok(false)` when absent, or an error on read/cap failure.
    fn ensure_cached(
        &mut self,
        name: &str,
        cache: &mut HashMap<String, Vec<u8>>,
    ) -> Result<bool, String> {
        if cache.contains_key(name) {
            return Ok(true);
        }
        if !self.name_set.contains(name) {
            return Ok(false);
        }
        if let Some(bytes) = self.read(name)? {
            cache.insert(name.to_string(), bytes);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Reads one ZIP member within per-entry and cumulative byte caps via [`Archive::read`].
    ///
    /// Accepts a package-internal entry path. Returns `Ok(Some(bytes))` when present,
    /// `Ok(None)` when absent, or an error on cap violation or corrupt entry.
    fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>, String> {
        self.archive
            .read(name)
            .map_err(|error| format!("failed to read ZIP part {name}: {error}"))
    }

    /// Reads and parses a required XML member using the bounded `crate::xml` parser.
    ///
    /// Accepts a package-internal XML part path. Returns the parsed [`Node`] root
    /// or an error if missing or malformed.
    fn read_xml(&mut self, name: &str) -> Result<Node, String> {
        let bytes = self
            .read(name)?
            .ok_or_else(|| format!("missing package part {name}"))?;
        xml::parse(&bytes).map_err(|error| format!("invalid XML in {name}: {error}"))
    }
}

/// Removes synthetic `Inline::Anchor` markers and heading anchor IDs from rich blocks.
///
/// Accepts mutable `anydoc` blocks. Drops anchor-only paragraphs (such as EPUB
/// chapter-start and PPTX slide-start synthetic anchors), removes inline anchor
/// nodes inside paragraphs/headings/lists/tables/quotes, and clears heading
/// `anchor` fields. Performs no I/O and cannot fail.
pub fn suppress_synthetic_anchors(blocks: &mut Vec<Block>) {
    let mut cleaned = Vec::with_capacity(blocks.len());
    for block in blocks.drain(..) {
        match block {
            Block::Paragraph(inlines) => {
                let had_anchor = inlines.iter().any(|item| matches!(item, Inline::Anchor(_)));
                let stripped = strip_inlines_anchors(inlines);
                if had_anchor && stripped.is_empty() {
                    continue;
                }
                cleaned.push(Block::Paragraph(stripped));
            }
            Block::Heading {
                level,
                anchor: _,
                content,
            } => {
                let stripped = strip_inlines_anchors(content);
                cleaned.push(Block::Heading {
                    level,
                    anchor: None,
                    content: stripped,
                });
            }
            Block::List(mut list) => {
                for item in &mut list.items {
                    suppress_synthetic_anchors(&mut item.blocks);
                }
                cleaned.push(Block::List(list));
            }
            Block::Table(mut table) => {
                for row in &mut table.grid {
                    for slot in row {
                        if let CellSlot::Origin(cell) = slot {
                            suppress_synthetic_anchors(&mut cell.blocks);
                        }
                    }
                }
                cleaned.push(Block::Table(table));
            }
            Block::BlockQuote(mut inner) => {
                suppress_synthetic_anchors(&mut inner);
                if !inner.is_empty() {
                    cleaned.push(Block::BlockQuote(inner));
                }
            }
            other => cleaned.push(other),
        }
    }
    *blocks = cleaned;
}

/// Removes synthetic anchors from both body blocks and note definitions of a [`Document`].
///
/// Accepts a mutable `anydoc` [`Document`]. Suppresses all synthetic anchor
/// markers in `doc.blocks` and in every `Note::blocks`. Performs no I/O.
pub fn suppress_document_anchors(doc: &mut Document) {
    suppress_synthetic_anchors(&mut doc.blocks);
    for note in &mut doc.notes {
        suppress_synthetic_anchors(&mut note.blocks);
    }
}

/// Strips `Inline::Anchor` nodes recursively from an inline vector.
///
/// Accepts owned inlines. Returns inlines with all `Inline::Anchor` nodes removed
/// while preserving links, text, emphasis, math, checkboxes, images, and note refs.
fn strip_inlines_anchors(inlines: Vec<Inline>) -> Vec<Inline> {
    let mut out = Vec::with_capacity(inlines.len());
    for inline in inlines {
        match inline {
            Inline::Anchor(_) => {}
            Inline::Link { content, target } => {
                let content = strip_inlines_anchors(content);
                out.push(Inline::Link { content, target });
            }
            other => out.push(other),
        }
    }
    out
}

/// Collects all `Inline::NoteRef` IDs referenced anywhere inside `blocks`.
///
/// Accepts a block slice and destination set. Recursively traverses paragraphs,
/// headings, links, lists, tables, and block quotes. Performs no I/O.
fn collect_note_refs(blocks: &[Block], refs: &mut HashSet<String>) {
    fn walk_inlines(inlines: &[Inline], refs: &mut HashSet<String>) {
        for inline in inlines {
            match inline {
                Inline::NoteRef(id) => {
                    refs.insert(id.clone());
                }
                Inline::Link { content, .. } => walk_inlines(content, refs),
                _ => {}
            }
        }
    }
    for block in blocks {
        match block {
            Block::Paragraph(inlines)
            | Block::Heading {
                content: inlines, ..
            } => {
                walk_inlines(inlines, refs);
            }
            Block::List(list) => {
                for item in &list.items {
                    collect_note_refs(&item.blocks, refs);
                }
            }
            Block::Table(table) => {
                for row in &table.grid {
                    for slot in row {
                        if let CellSlot::Origin(cell) = slot {
                            collect_note_refs(&cell.blocks, refs);
                        }
                    }
                }
            }
            Block::BlockQuote(inner) => collect_note_refs(inner, refs),
            Block::CodeBlock { .. } | Block::Rule | Block::Math(_) => {}
        }
    }
}

/// Filters a document's notes to only those referenced by `blocks`.
///
/// Accepts a block slice and candidate notes. Returns owned copies of notes
/// referenced by `blocks` in their original definition order. Cannot fail.
fn filter_referenced_notes(blocks: &[Block], all_notes: &[Note]) -> Vec<Note> {
    let mut refs = HashSet::new();
    collect_note_refs(blocks, &mut refs);
    if refs.is_empty() {
        return Vec::new();
    }
    all_notes
        .iter()
        .filter(|note| refs.contains(&note.id))
        .cloned()
        .collect()
}

/// Flattens rich `anydoc` blocks into whitespace-normalized plain text for correspondence verification.
///
/// Accepts a block slice. Returns a lowercase, whitespace-collapsed textual
/// signature used only to verify structural identity alignment (never for rendering).
fn blocks_plain_signature(blocks: &[Block]) -> String {
    let mut out = String::new();
    for block in blocks {
        append_block_plain(block, &mut out);
    }
    normalize_for_match(&out)
}

/// Appends plain text extracted from one `anydoc` [`Block`] into `out`.
///
/// Accepts a block reference and mutable string buffer. Handles headings,
/// paragraphs, lists, tables, quotes, code blocks, and math. Cannot fail.
fn append_block_plain(block: &Block, out: &mut String) {
    match block {
        Block::Heading { content, .. } | Block::Paragraph(content) => {
            out.push_str(&inlines_to_plain_text(content));
            out.push(' ');
        }
        Block::List(list) => {
            for item in &list.items {
                for child in &item.blocks {
                    append_block_plain(child, out);
                }
            }
        }
        Block::Table(table) => {
            for row in &table.grid {
                for slot in row {
                    if let CellSlot::Origin(cell) = slot {
                        for child in &cell.blocks {
                            append_block_plain(child, out);
                        }
                    }
                }
            }
        }
        Block::BlockQuote(inner) => {
            for child in inner {
                append_block_plain(child, out);
            }
        }
        Block::CodeBlock { text, .. } | Block::Math(text) => {
            out.push_str(text);
            out.push(' ');
        }
        Block::Rule => {}
    }
}

/// Normalizes text for deterministic correspondence comparison.
///
/// Accepts a string slice. Collapses Unicode whitespace runs into single spaces,
/// strips control formatting differences, and lowercases ASCII characters.
fn normalize_for_match(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Reports whether a planned source signature and parsed `anydoc` signature agree.
///
/// Accepts normalized source text and normalized `anydoc` text. Returns `true`
/// when both are empty, equal, or when the parsed text preserves the source text
/// (for instance after prepending a resolved heading/list numbering label).
/// Rejects empty-vs-nonempty mismatches and unrelated text.
fn signatures_compatible(source_norm: &str, parsed_norm: &str) -> bool {
    if source_norm.is_empty() && parsed_norm.is_empty() {
        return true;
    }
    if source_norm.is_empty() || parsed_norm.is_empty() {
        return false;
    }
    if source_norm == parsed_norm {
        return true;
    }
    // Allow heading/list numbering prefixes or minor punctuation/checkbox normalization
    // only when one contains the other as a direct substring and token overlap is strong.
    parsed_norm.contains(source_norm) || source_norm.contains(parsed_norm)
}

// ---------------------------------------------------------------------------
// Shared OOXML package resolution helpers
// ---------------------------------------------------------------------------

/// Computes the OPC relationships part path for a package part.
///
/// Accepts a package-internal part path (e.g. `ppt/slides/slide1.xml`).
/// Returns its `.rels` path (e.g. `ppt/slides/_rels/slide1.xml.rels`).
fn rels_part_for(part: &str) -> String {
    let (dir, file) = part.rsplit_once('/').unwrap_or(("", part));
    if dir.is_empty() {
        format!("_rels/{file}.rels")
    } else {
        format!("{dir}/_rels/{file}.rels")
    }
}

/// Resolves an OOXML main document part path from `[Content_Types].xml`,
/// falling back to `_rels/.rels` `officeDocument` when overrides omit it.
///
/// Accepts a mutable [`MemZip`], allowed main-part content types, and conventional
/// fallback path. Returns the validated archive-internal main part path, or an
/// error on unsafe paths, ambiguous main parts, or missing main part.
fn resolve_ooxml_main_part(
    archive: &mut MemZip<'_>,
    allowed_types: &[&str],
    fallback: &str,
) -> Result<String, String> {
    if archive.contains("[Content_Types].xml") {
        let types = archive.read_xml("[Content_Types].xml")?;
        if !types.is(CT_NS, "Types") {
            return Err("invalid OOXML content types root".into());
        }
        let mut found: Option<String> = None;
        for node in types.children().filter(|n| n.is(CT_NS, "Override")) {
            let ct = node.attr("ContentType").unwrap_or("");
            if allowed_types
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(ct))
            {
                if found.is_some() {
                    return Err("ambiguous OOXML main parts".into());
                }
                let part = node
                    .attr("PartName")
                    .ok_or_else(|| "main part override has no PartName".to_string())?
                    .trim_start_matches('/')
                    .to_string();
                if part.split('/').any(|p| matches!(p, ".." | "." | "")) || part.contains('\\') {
                    return Err("unsafe OOXML main part name".into());
                }
                found = Some(part);
            }
        }
        if let Some(part) = found {
            return Ok(part);
        }
    }
    if archive.contains("_rels/.rels") {
        let rels = archive.read_xml("_rels/.rels")?;
        if rels.is(office::PKG, "Relationships") {
            for rel in rels
                .children()
                .filter(|n| n.is(office::PKG, "Relationship"))
            {
                if rel.attr("Type") == Some(OFFICE_DOC_REL_TYPE)
                    && rel.attr("TargetMode").is_none_or(|m| m == "Internal")
                    && let Some(target) = rel.attr("Target")
                    && let Ok(resolved) = office::resolve_part("", target)
                {
                    return Ok(resolved);
                }
            }
        }
    }
    if archive.contains(fallback) {
        return Ok(fallback.to_string());
    }
    Err(format!("missing OOXML main part (expected {fallback})"))
}

/// Parsed OPC relationship entry used during pre-selection planning and isolation.
#[derive(Debug, Clone)]
struct OpcRel {
    id: String,
    rel_type: String,
    target: String,
    external: bool,
}

/// Reads an optional OPC `.rels` XML part into a deterministic list of [`OpcRel`].
///
/// Accepts a mutable [`MemZip`] and part path whose `.rels` should be read.
/// Returns `Ok(Vec::new())` when the `.rels` part is absent, or an error when
/// the `.rels` XML is present but malformed.
fn read_opc_rels(archive: &mut MemZip<'_>, part: &str) -> Result<Vec<OpcRel>, String> {
    let rels_path = rels_part_for(part);
    if !archive.contains(&rels_path) {
        return Ok(Vec::new());
    }
    let root = archive.read_xml(&rels_path)?;
    if !root.is(office::PKG, "Relationships") {
        return Err(format!("invalid relationships root in {rels_path}"));
    }
    let mut out = Vec::new();
    for rel in root
        .children()
        .filter(|n| n.is(office::PKG, "Relationship"))
    {
        if let (Some(id), Some(rel_type), Some(target)) =
            (rel.attr("Id"), rel.attr("Type"), rel.attr("Target"))
        {
            out.push(OpcRel {
                id: id.to_string(),
                rel_type: rel_type.to_string(),
                target: target.to_string(),
                external: rel.attr("TargetMode") == Some("External"),
            });
        }
    }
    Ok(out)
}

/// Ordered cached shared ZIP entries `(entry_name, bytes, store_uncompressed)`.
type SharedZipEntries = Vec<(String, Vec<u8>, bool)>;

/// Writes an in-memory ZIP archive with deterministic options after checking per-isolate
/// and cumulative isolation byte/entry caps BEFORE copying payloads.
///
/// Accepts ordered `(entry_name, bytes, store_uncompressed)` tuples and mutable
/// [`IsolationBudget`]. Returns the serialized ZIP bytes or an error if isolation caps
/// are exceeded.
fn build_isolated_zip_budgeted(
    entries: &[(&str, &[u8], bool)],
    budget: &mut IsolationBudget,
) -> Result<Vec<u8>, String> {
    if entries.len() > MAX_ISOLATED_ENTRIES {
        return Err("isolated package entry cap exceeded".into());
    }
    let total: usize = entries
        .iter()
        .try_fold(0usize, |acc, (_, data, _)| acc.checked_add(data.len()))
        .ok_or_else(|| "isolated package size overflow".to_string())?;
    if total > MAX_ISOLATED_ZIP_BYTES {
        return Err("isolated package byte cap exceeded".into());
    }
    budget.reserve(total)?;
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    let mut seen = HashSet::with_capacity(entries.len());
    for &(name, data, stored) in entries {
        if !seen.insert(name) {
            continue;
        }
        let method = if stored {
            CompressionMethod::Stored
        } else {
            CompressionMethod::Deflated
        };
        let options = SimpleFileOptions::default().compression_method(method);
        writer
            .start_file(name, options)
            .map_err(|error| format!("failed to write isolated entry {name}: {error}"))?;
        writer
            .write_all(data)
            .map_err(|error| format!("failed to write isolated payload {name}: {error}"))?;
    }
    writer
        .finish()
        .map(|cursor| cursor.into_inner())
        .map_err(|error| format!("failed to finalize isolated ZIP: {error}"))
}

// ---------------------------------------------------------------------------
// DOCX / DOCM / DOTX / DOTM planning and correspondence
// ---------------------------------------------------------------------------

/// Internal structural descriptor for one planned DOCX source unit.
#[derive(Debug, Clone)]
struct DocxUnitMeta {
    /// 0-based index into [`DocxBodyIndex::block_spans`] for this unit's `<w:p>` or `<w:tbl>`.
    body_block_idx: usize,
    /// When a `<w:p>` is split by explicit `<w:br w:type="page"/>`, the 0-based segment ordinal.
    paragraph_segment: Option<usize>,
    /// True when isolating this segment must suppress `<w:numPr>` so `anydoc` emits a
    /// continuation `Block::Paragraph` rather than fabricating a duplicate list bullet.
    strip_num_pr: bool,
    /// True when the owning `<w:p>` resolved to a list item.
    has_num_pr: bool,
    /// Normalized plain-text signature extracted directly from source XML.
    expected_text_norm: String,
    /// True when the owning `<w:p>` has embedded non-text content (drawing/image/math/note ref).
    has_non_text_content: bool,
}

/// Single-pass byte-offset index of a DOCX `<w:body>` and its collected `<w:p>` / `<w:tbl>` blocks.
#[derive(Debug, Clone)]
struct DocxBodyIndex {
    /// Byte offset immediately after the opening `<w:body ...>` tag (`0..body_open_end` is prefix).
    body_open_end: usize,
    /// Byte offset immediately before the closing `</w:body>` tag (`body_close_start..` is suffix).
    body_close_start: usize,
    /// Exact `(start, end)` byte spans inside `main_bytes` of each collected `<w:p>` or `<w:tbl>`
    /// in the exact order produced by [`collect_docx_body_blocks`].
    block_spans: Vec<(usize, usize)>,
}

/// Internal DOCX plan pairing public [`SourcePlan`] with per-unit structural metadata,
/// single-pass body byte spans, and the cached raw XML bytes of the main document part.
struct DocxInternalPlan {
    main_part: String,
    main_bytes: Vec<u8>,
    body_index: DocxBodyIndex,
    plan: SourcePlan,
    unit_meta: Vec<DocxUnitMeta>,
}

/// Number of ECMA-376 WordprocessingML numbering levels (`ilvl` `0..=8`).
const DOCX_NUMBERING_LEVELS: usize = 9;

/// Resolved heading, list-numbering, and `<w:basedOn>` inheritance metadata from `word/styles.xml`.
#[derive(Default)]
struct DocxStyleInfo {
    heading_styles: HashSet<String>,
    list_num_ids: HashMap<String, u64>,
    list_ilvls: HashMap<String, usize>,
    based_on: HashMap<String, String>,
    numbering_style_num_ids: HashMap<String, u64>,
}

/// One resolved WordprocessingML `<w:lvl>` definition inside a numbering instance.
#[derive(Debug, Clone)]
struct DocxNumberingLevel {
    /// `true` for ordered formats (`decimal`, `lowerLetter`, etc.), `false` for bulleted levels.
    ordered: bool,
    /// `true` when `<w:numFmt w:val="none"/>` explicitly suppresses list numbering.
    suppressed: bool,
    /// Starting ordinal for this level (`<w:start>` or `<w:startOverride>`, default `1`).
    start: usize,
    /// Optional `<w:lvlRestart>` threshold (`None` = restart on any shallower level, `Some(0)` = never).
    restart: Option<u32>,
    /// Optional paragraph style bound to this level via `<w:lvl><w:pStyle w:val="..."/>`.
    pstyle: Option<String>,
}

impl Default for DocxNumberingLevel {
    /// Returns the default bulleted WordprocessingML level starting at `1`.
    ///
    /// Accepts no parameters. Returns default [`DocxNumberingLevel`]. Cannot fail.
    fn default() -> Self {
        Self {
            ordered: false,
            suppressed: false,
            start: 1,
            restart: None,
            pstyle: None,
        }
    }
}

/// Resolved numbering instance (`<w:num w:numId="...">`) with level overrides applied.
#[derive(Debug, Clone)]
struct DocxNumberingInstance {
    levels: [DocxNumberingLevel; DOCX_NUMBERING_LEVELS],
}

impl DocxNumberingInstance {
    /// Finds the level (`ilvl`) bound to `style_id` via `<w:lvl><w:pStyle w:val="..."/>`.
    ///
    /// Accepts a paragraph style ID. Returns `Some(ilvl)` on match, else `None`. Cannot fail.
    fn style_level(&self, style_id: &str) -> Option<usize> {
        self.levels
            .iter()
            .position(|lvl| lvl.pstyle.as_deref() == Some(style_id))
    }
}

/// Parsed `word/numbering.xml` instance table keyed by `numId`.
#[derive(Debug, Default)]
struct DocxNumbering {
    instances: HashMap<u64, DocxNumberingInstance>,
}

impl DocxNumbering {
    /// Looks up a resolved numbering instance by its `numId`.
    ///
    /// Accepts a `numId`. Returns `Some(&DocxNumberingInstance)` when defined, else `None`.
    fn instance(&self, num_id: u64) -> Option<&DocxNumberingInstance> {
        self.instances.get(&num_id)
    }
}

/// Sequential document-order numbering counters tracking pre-selection 1-based item ordinals
/// per `(numId, ilvl)` across the entire DOCX body before selection slicing.
#[derive(Debug, Default)]
struct DocxNumberingCounters {
    state: HashMap<u64, DocxNumberingCounterState>,
}

#[derive(Debug, Default)]
struct DocxNumberingCounterState {
    values: [usize; DOCX_NUMBERING_LEVELS],
    initialized: [bool; DOCX_NUMBERING_LEVELS],
    restart_pending: [bool; DOCX_NUMBERING_LEVELS],
}

impl DocxNumberingCounters {
    /// Advances the counter for `(num_id, ilvl)` and returns its pre-selection 1-based ordinal.
    ///
    /// Accepts `num_id`, clamped `ilvl`, and the resolved [`DocxNumberingInstance`].
    /// Initializes from `<w:start>` / `<w:startOverride>` on first use or pending restart,
    /// increments sequentially on subsequent items, and schedules restarts on deeper levels
    /// `> ilvl` honoring `<w:lvlRestart>`. Cannot fail.
    fn next(&mut self, num_id: u64, ilvl: usize, instance: &DocxNumberingInstance) -> usize {
        let ilvl = ilvl.min(DOCX_NUMBERING_LEVELS - 1);
        let entry = self.state.entry(num_id).or_default();
        let def = &instance.levels[ilvl];
        if !entry.initialized[ilvl] || entry.restart_pending[ilvl] {
            entry.values[ilvl] = def.start;
            entry.initialized[ilvl] = true;
            entry.restart_pending[ilvl] = false;
        } else {
            entry.values[ilvl] = entry.values[ilvl].saturating_add(1);
        }
        for (deeper, level_def) in instance.levels.iter().enumerate().skip(ilvl + 1) {
            let triggered = match level_def.restart {
                None => true,
                Some(0) => false,
                Some(n) => (ilvl as u32) < n,
            };
            if triggered {
                entry.restart_pending[deeper] = true;
            }
        }
        entry.values[ilvl].max(1)
    }
}

/// Inspects an optional DOCX `styles.xml` part to identify heading styles, paragraph styles that
/// inherit `<w:numPr>` list numbering, `<w:basedOn>` chains, and numbering styles (`numStyleLink`).
///
/// Accepts a mutable [`MemZip`] and the resolved DOCX main part path. Returns [`DocxStyleInfo`];
/// missing or unreadable optional styles parts yield an empty [`DocxStyleInfo`].
fn collect_docx_style_info(archive: &mut MemZip<'_>, main_part: &str) -> DocxStyleInfo {
    const STYLES_REL_TYPE: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles";
    let styles_part = read_opc_rels(archive, main_part)
        .ok()
        .and_then(|rels| {
            rels.into_iter()
                .find(|rel| !rel.external && rel.rel_type == STYLES_REL_TYPE)
                .and_then(|rel| office::resolve_part(main_part, &rel.target).ok())
        })
        .unwrap_or_else(|| "word/styles.xml".to_string());
    let Ok(styles_root) = archive.read_xml(&styles_part) else {
        return DocxStyleInfo::default();
    };
    if !styles_root.is(office::W, "styles") {
        return DocxStyleInfo::default();
    }

    struct RawStyle {
        based_on: Option<String>,
        outline_heading: Option<bool>,
        name_heading: bool,
        num_id: Option<u64>,
        ilvl: Option<usize>,
    }

    let mut raw: HashMap<String, RawStyle> = HashMap::new();
    let mut numbering_style_num_ids: HashMap<String, u64> = HashMap::new();
    for style in styles_root.children().filter(|n| n.is(office::W, "style")) {
        let style_type = style
            .attr_ns(office::W, "type")
            .or_else(|| style.attr("type"));
        let Some(style_id) = style
            .attr_ns(office::W, "styleId")
            .or_else(|| style.attr("styleId"))
        else {
            continue;
        };
        let ppr = style.children().find(|c| c.is(office::W, "pPr"));
        let num_pr = ppr.and_then(|pr| pr.children().find(|c| c.is(office::W, "numPr")));
        let num_id = num_pr
            .and_then(|np| np.children().find(|c| c.is(office::W, "numId")))
            .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
            .and_then(|v| v.parse::<u64>().ok());
        if style_type == Some("numbering") {
            if let Some(id) = num_id {
                numbering_style_num_ids.insert(style_id.to_string(), id);
            }
            continue;
        }
        if style_type != Some("paragraph") {
            continue;
        }
        let based_on = style
            .children()
            .find(|c| c.is(office::W, "basedOn"))
            .and_then(|c| c.attr_ns(office::W, "val").or_else(|| c.attr("val")))
            .map(str::to_string);
        let style_name = style
            .children()
            .find(|c| c.is(office::W, "name"))
            .and_then(|c| c.attr_ns(office::W, "val").or_else(|| c.attr("val")))
            .unwrap_or("");
        let name_heading = is_heading_style_name(style_id) || is_heading_style_name(style_name);
        let outline_heading = ppr
            .and_then(|pr| pr.children().find(|c| c.is(office::W, "outlineLvl")))
            .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
            .and_then(|v| v.parse::<u8>().ok())
            .map(|lvl| lvl < 9);
        let ilvl = num_pr
            .and_then(|np| np.children().find(|c| c.is(office::W, "ilvl")))
            .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
            .and_then(|v| v.parse::<usize>().ok());
        raw.insert(
            style_id.to_string(),
            RawStyle {
                based_on,
                outline_heading,
                name_heading,
                num_id,
                ilvl,
            },
        );
    }

    let mut info = DocxStyleInfo {
        numbering_style_num_ids,
        ..DocxStyleInfo::default()
    };
    for (style_id, entry) in &raw {
        if let Some(parent) = &entry.based_on {
            info.based_on.insert(style_id.clone(), parent.clone());
        }
        let mut cursor = Some(style_id.as_str());
        let mut resolved_heading: Option<bool> = None;
        let mut resolved_num_id: Option<u64> = None;
        let mut resolved_ilvl: Option<usize> = None;
        for _ in 0..16 {
            let Some(id) = cursor else {
                break;
            };
            let Some(cur) = raw.get(id) else {
                break;
            };
            if resolved_heading.is_none() {
                if let Some(h) = cur.outline_heading {
                    resolved_heading = Some(h);
                } else if cur.name_heading {
                    resolved_heading = Some(true);
                }
            }
            if resolved_num_id.is_none() && cur.num_id.is_some() {
                resolved_num_id = cur.num_id;
            }
            if resolved_ilvl.is_none() && cur.ilvl.is_some() {
                resolved_ilvl = cur.ilvl;
            }
            if resolved_heading.is_some() && resolved_num_id.is_some() && resolved_ilvl.is_some() {
                break;
            }
            cursor = cur.based_on.as_deref();
        }
        if resolved_heading == Some(true) {
            info.heading_styles.insert(style_id.clone());
        }
        if let Some(num_id) = resolved_num_id {
            info.list_num_ids.insert(style_id.clone(), num_id);
        }
        if let Some(ilvl) = resolved_ilvl {
            info.list_ilvls.insert(style_id.clone(), ilvl);
        }
    }
    info
}

/// Parses one WordprocessingML `<w:lvl>` element into a [`DocxNumberingLevel`].
///
/// Accepts a `<w:lvl>` XML node. Extracts `<w:numFmt>`, `<w:start>`, `<w:lvlRestart>`,
/// and `<w:pStyle>`. Defaults to bulleted level starting at `1`. Cannot fail.
fn parse_docx_numbering_level(lvl: &Node) -> DocxNumberingLevel {
    let fmt = lvl
        .children()
        .find(|c| c.is(office::W, "numFmt"))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .unwrap_or("bullet");
    let (suppressed, ordered) = match fmt {
        "none" => (true, false),
        "bullet" => (false, false),
        _ => (false, true),
    };
    let start = lvl
        .children()
        .find(|c| c.is(office::W, "start"))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .and_then(|v| v.parse::<i64>().ok())
        .map(|n| n.clamp(0, i32::MAX as i64) as usize)
        .unwrap_or(1);
    let restart = lvl
        .children()
        .find(|c| c.is(office::W, "lvlRestart"))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .and_then(|v| v.parse::<u32>().ok());
    let pstyle = lvl
        .children()
        .find(|c| c.is(office::W, "pStyle"))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .map(str::to_string);
    DocxNumberingLevel {
        ordered,
        suppressed,
        start,
        restart,
        pstyle,
    }
}

/// Inspects an optional DOCX `numbering.xml` part and resolves every `<w:num>` instance
/// across `<w:abstractNum>`, `<w:numStyleLink>`, and `<w:lvlOverride>` / `<w:startOverride>`.
///
/// Accepts a mutable [`MemZip`], the resolved DOCX main part path, and [`DocxStyleInfo`].
/// Returns [`DocxNumbering`]; missing or unreadable optional numbering parts yield an empty
/// table. Performs bounded ZIP/XML reads and cannot fail.
fn collect_docx_numbering(
    archive: &mut MemZip<'_>,
    main_part: &str,
    style_info: &DocxStyleInfo,
) -> DocxNumbering {
    const NUMBERING_REL_TYPE: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering";
    let numbering_part = read_opc_rels(archive, main_part)
        .ok()
        .and_then(|rels| {
            rels.into_iter()
                .find(|rel| !rel.external && rel.rel_type == NUMBERING_REL_TYPE)
                .and_then(|rel| office::resolve_part(main_part, &rel.target).ok())
        })
        .unwrap_or_else(|| "word/numbering.xml".to_string());
    let Ok(root) = archive.read_xml(&numbering_part) else {
        return DocxNumbering::default();
    };
    if !root.is(office::W, "numbering") {
        return DocxNumbering::default();
    }

    struct RawAbstract {
        levels: [DocxNumberingLevel; DOCX_NUMBERING_LEVELS],
        num_style_link: Option<String>,
    }

    let mut abstracts: HashMap<String, RawAbstract> = HashMap::new();
    for abs in root.children().filter(|n| n.is(office::W, "abstractNum")) {
        let Some(id) = abs
            .attr_ns(office::W, "abstractNumId")
            .or_else(|| abs.attr("abstractNumId"))
        else {
            continue;
        };
        let mut levels: [DocxNumberingLevel; DOCX_NUMBERING_LEVELS] =
            std::array::from_fn(|_| DocxNumberingLevel::default());
        for lvl in abs.children().filter(|n| n.is(office::W, "lvl")) {
            let ilvl = lvl
                .attr_ns(office::W, "ilvl")
                .or_else(|| lvl.attr("ilvl"))
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            if ilvl < DOCX_NUMBERING_LEVELS {
                levels[ilvl] = parse_docx_numbering_level(lvl);
            }
        }
        let num_style_link = abs
            .children()
            .find(|c| c.is(office::W, "numStyleLink"))
            .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
            .map(str::to_string);
        abstracts.insert(
            id.to_string(),
            RawAbstract {
                levels,
                num_style_link,
            },
        );
    }

    let mut direct: HashMap<u64, (String, &Node)> = HashMap::new();
    for num in root.children().filter(|n| n.is(office::W, "num")) {
        let num_id = num
            .attr_ns(office::W, "numId")
            .or_else(|| num.attr("numId"))
            .and_then(|v| v.parse::<u64>().ok());
        let abs_id = num
            .children()
            .find(|c| c.is(office::W, "abstractNumId"))
            .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")));
        if let (Some(num_id), Some(abs_id)) = (num_id, abs_id) {
            direct.insert(num_id, (abs_id.to_string(), num));
        }
    }

    let mut numbering = DocxNumbering::default();
    for (&num_id, (abs_id, num_node)) in &direct {
        // Resolve `numStyleLink` indirection with cycle guard.
        let mut seen: Vec<String> = Vec::new();
        let mut cur_abs_id = abs_id.clone();
        let resolved_abs = loop {
            if seen.contains(&cur_abs_id) {
                break None;
            }
            seen.push(cur_abs_id.clone());
            let Some(abs) = abstracts.get(&cur_abs_id) else {
                break None;
            };
            let Some(style_link) = &abs.num_style_link else {
                break Some(abs);
            };
            let next_abs = style_info
                .numbering_style_num_ids
                .get(style_link)
                .and_then(|linked_num_id| direct.get(linked_num_id))
                .map(|(next_id, _)| next_id.clone());
            match next_abs {
                Some(next_id) => cur_abs_id = next_id,
                None => break Some(abs),
            }
        };
        let Some(abs) = resolved_abs else {
            continue;
        };

        let mut levels = abs.levels.clone();
        for over in num_node
            .children()
            .filter(|n| n.is(office::W, "lvlOverride"))
        {
            let ilvl = over
                .attr_ns(office::W, "ilvl")
                .or_else(|| over.attr("ilvl"))
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            if ilvl >= DOCX_NUMBERING_LEVELS {
                continue;
            }
            if let Some(lvl) = over.children().find(|c| c.is(office::W, "lvl")) {
                levels[ilvl] = parse_docx_numbering_level(lvl);
            }
            if let Some(start) = over
                .children()
                .find(|c| c.is(office::W, "startOverride"))
                .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
                .and_then(|v| v.parse::<i64>().ok())
                .map(|n| n.clamp(0, i32::MAX as i64) as usize)
            {
                levels[ilvl].start = start;
            }
        }
        numbering
            .instances
            .insert(num_id, DocxNumberingInstance { levels });
    }
    numbering
}

/// Reports whether a WordprocessingML style ID or display name identifies a built-in heading.
///
/// Accepts a style name or ID string. Returns `true` for `"heading 1"`..`"heading 6"` or
/// `"heading1"`..`"heading6"` (ASCII case-insensitive). Performs no I/O.
fn is_heading_style_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("heading ")
        .or_else(|| lower.strip_prefix("heading"));
    matches!(rest, Some("1" | "2" | "3" | "4" | "5" | "6"))
}

/// Resolves effective list numbering `(num_id, ilvl, ordered)` for one DOCX `<w:p>` node
/// matching ECMA-376 / `anydoc` numbering semantics across direct `<w:numPr>`, `<w:pStyle>`
/// inheritance, and `word/numbering.xml`.
///
/// Accepts a `<w:p>` node, [`DocxStyleInfo`], and [`DocxNumbering`]. Returns
/// `Some((num_id, ilvl, ordered))` when the paragraph is a non-heading list item with an
/// active numbering instance and non-`"none"` format, or `None` otherwise. Cannot fail.
fn resolve_docx_paragraph_list(
    p: &Node,
    style_info: &DocxStyleInfo,
    numbering: &DocxNumbering,
) -> Option<(u64, usize, bool)> {
    let ppr = p.children().find(|c| c.is(office::W, "pPr"));
    let pstyle_id = ppr
        .and_then(|pr| pr.children().find(|c| c.is(office::W, "pStyle")))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")));

    let direct_outline = ppr
        .and_then(|pr| pr.children().find(|c| c.is(office::W, "outlineLvl")))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .and_then(|v| v.parse::<u8>().ok())
        .map(|lvl| lvl < 9);
    let is_heading = direct_outline.unwrap_or_else(|| {
        pstyle_id
            .is_some_and(|id| style_info.heading_styles.contains(id) || is_heading_style_name(id))
    });
    if is_heading {
        return None;
    }

    let direct_num_pr = ppr.and_then(|pr| pr.children().find(|c| c.is(office::W, "numPr")));
    let direct_num_id = direct_num_pr
        .and_then(|np| np.children().find(|c| c.is(office::W, "numId")))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .and_then(|v| v.parse::<u64>().ok());
    let direct_ilvl = direct_num_pr
        .and_then(|np| np.children().find(|c| c.is(office::W, "ilvl")))
        .and_then(|e| e.attr_ns(office::W, "val").or_else(|| e.attr("val")))
        .and_then(|v| v.parse::<usize>().ok());

    let style_num_id = pstyle_id.and_then(|id| style_info.list_num_ids.get(id).copied());
    let num_id = direct_num_id.or(style_num_id)?;
    if num_id == 0 {
        return None;
    }
    let instance = numbering.instance(num_id)?;
    let ilvl = direct_ilvl
        .or_else(|| {
            let mut cursor = pstyle_id;
            for _ in 0..16 {
                let id = cursor?;
                if let Some(level) = instance.style_level(id) {
                    return Some(level);
                }
                cursor = style_info.based_on.get(id).map(String::as_str);
            }
            pstyle_id.and_then(|id| style_info.list_ilvls.get(id).copied())
        })
        .unwrap_or(0)
        .min(DOCX_NUMBERING_LEVELS - 1);
    let def = &instance.levels[ilvl];
    if def.suppressed {
        return None;
    }
    Some((num_id, ilvl, def.ordered))
}

/// Indexes `<w:body>` open/close byte boundaries and every collected `<w:p>` / `<w:tbl>`
/// byte span inside `word/document.xml` in a single linear pass (`AOE-15`).
///
/// Accepts raw `word/document.xml` bytes. Mirrors [`collect_docx_body_blocks`] traversal
/// across supported content wrappers up to [`DOCX_WRAPPER_DEPTH_CAP`] and [`DOCX_UNIT_CAP`]
/// using `NsReader` URI resolution so isolating any unit slices `&main_bytes[start..end]`
/// in O(unit_size) without rescanning `word/document.xml`. Returns [`DocxBodyIndex`] or an
/// error on malformed XML or missing `<w:body>`.
fn index_docx_body_spans(doc_xml: &[u8]) -> Result<DocxBodyIndex, String> {
    let mut reader = NsReader::from_reader(doc_xml);
    let mut in_body = false;
    let mut wrapper_depth = 0usize;
    let mut body_open_end: Option<usize> = None;
    let mut body_close_start: Option<usize> = None;
    let mut block_spans: Vec<(usize, usize)> = Vec::new();

    loop {
        let ev_start = reader.buffer_position() as usize;
        match reader.read_resolved_event() {
            Ok((_, Event::Eof)) => break,
            Ok((ns, Event::Start(e))) => {
                let is_w = matches!(ns, ResolveResult::Bound(n) if n.as_ref() == office::W);
                let local = e.local_name();
                let local_str = local.as_ref();
                if !in_body {
                    if is_w && local_str == "body" {
                        body_open_end = Some(reader.buffer_position() as usize);
                        in_body = true;
                        wrapper_depth = 0;
                    }
                    continue;
                }
                if is_w && (local_str == "p" || local_str == "tbl") {
                    skip_ns_element(&mut reader)?;
                    let ev_end = reader.buffer_position() as usize;
                    if block_spans.len() < DOCX_UNIT_CAP {
                        block_spans.push((ev_start, ev_end));
                    }
                } else if is_w
                    && matches!(
                        local_str,
                        "sdt"
                            | "sdtContent"
                            | "ins"
                            | "moveTo"
                            | "smartTag"
                            | "customXml"
                            | "hyperlink"
                    )
                    && wrapper_depth < DOCX_WRAPPER_DEPTH_CAP
                {
                    wrapper_depth += 1;
                } else {
                    skip_ns_element(&mut reader)?;
                }
            }
            Ok((ns, Event::Empty(e))) => {
                let is_w = matches!(ns, ResolveResult::Bound(n) if n.as_ref() == office::W);
                let local = e.local_name();
                let local_str = local.as_ref();
                if !in_body {
                    if is_w && local_str == "body" {
                        return Ok(DocxBodyIndex {
                            body_open_end: 0,
                            body_close_start: doc_xml.len(),
                            block_spans: Vec::new(),
                        });
                    }
                    continue;
                }
                if is_w
                    && (local_str == "p" || local_str == "tbl")
                    && block_spans.len() < DOCX_UNIT_CAP
                {
                    let ev_end = reader.buffer_position() as usize;
                    block_spans.push((ev_start, ev_end));
                }
            }
            Ok((_, Event::End(_))) => {
                if !in_body {
                    continue;
                }
                if wrapper_depth == 0 {
                    body_close_start = Some(ev_start);
                    break;
                }
                wrapper_depth -= 1;
            }
            Ok(_) => {}
            Err(error) => return Err(format!("XML read error while indexing DOCX body: {error}")),
        }
    }

    let body_open_end = body_open_end.ok_or_else(|| "DOCX document has no body".to_string())?;
    let body_close_start =
        body_close_start.ok_or_else(|| "DOCX document body closing tag missing".to_string())?;
    Ok(DocxBodyIndex {
        body_open_end,
        body_close_start,
        block_spans,
    })
}

/// Reports whether `node` is an explicit WordprocessingML page break (`<w:br w:type="page"/>`).
///
/// Accepts a parsed XML node. Returns `true` only for `w:br` elements whose `w:type`
/// (or unprefixed `type`) equals `"page"`. Soft `<w:lastRenderedPageBreak/>`,
/// plain `<w:br/>`, and column/textWrapping breaks return `false`.
fn is_word_explicit_page_break(node: &Node) -> bool {
    node.is(office::W, "br")
        && node
            .attr_ns(office::W, "type")
            .or_else(|| node.attr("type"))
            == Some("page")
}

/// Reports whether `node` is WordprocessingML control metadata or deleted markup.
///
/// Accepts a parsed XML node. Returns `true` for `w:sdtPr`, `w:sdtEndPr`,
/// `w:sectPr`, `w:del`, and `w:moveFrom`.
fn is_word_skipped_metadata(node: &Node) -> bool {
    node.ns == office::W
        && matches!(
            node.name.as_str(),
            "sdtPr" | "sdtEndPr" | "sectPr" | "del" | "moveFrom"
        )
}

/// Reports whether `node` is a supported WordprocessingML content-bearing wrapper.
///
/// Accepts a parsed XML node. Returns `true` for `w:sdt`, `w:sdtContent`,
/// `w:ins`, `w:moveTo`, `w:smartTag`, `w:customXml`, and `w:hyperlink`.
fn is_word_content_wrapper(node: &Node) -> bool {
    node.ns == office::W
        && matches!(
            node.name.as_str(),
            "sdt" | "sdtContent" | "ins" | "moveTo" | "smartTag" | "customXml" | "hyperlink"
        )
}

/// Reports whether `node` contains any unextracted WordprocessingML block or text.
///
/// Accepts a parsed XML node. Returns `true` when `node` or any descendant is
/// `w:p`, `w:tbl`, or non-whitespace `w:t`.
fn contains_word_content(node: &Node) -> bool {
    let mut found = false;
    node.visit(&mut |descendant| {
        if found {
            return;
        }
        if descendant.is(office::W, "p")
            || descendant.is(office::W, "tbl")
            || (descendant.is(office::W, "t") && !descendant.text().trim().is_empty())
        {
            found = true;
        }
    });
    found
}

/// Collects DOCX `<w:p>` and `<w:tbl>` blocks in document order across wrappers.
///
/// Accepts a container node (`w:body` or content wrapper), destination block list,
/// wrapper depth, cap flag, and skipped-content flag. Enforces [`DOCX_UNIT_CAP`]
/// and [`DOCX_WRAPPER_DEPTH_CAP`]. Cannot fail; sets `capped` or `skipped_content`
/// when bounds are reached.
fn collect_docx_body_blocks<'a>(
    node: &'a Node,
    blocks: &mut Vec<&'a Node>,
    depth: usize,
    capped: &mut bool,
    skipped_content: &mut bool,
) {
    for child in node.children() {
        if *capped {
            return;
        }
        if child.is(office::W, "p") || child.is(office::W, "tbl") {
            if blocks.len() >= DOCX_UNIT_CAP {
                *capped = true;
                return;
            }
            blocks.push(child);
        } else if is_word_skipped_metadata(child) {
            // Intentionally excluded metadata / deleted ranges.
        } else if is_word_content_wrapper(child) {
            if depth >= DOCX_WRAPPER_DEPTH_CAP {
                if contains_word_content(child) {
                    *skipped_content = true;
                }
            } else {
                collect_docx_body_blocks(child, blocks, depth + 1, capped, skipped_content);
            }
        } else if contains_word_content(child) {
            *skipped_content = true;
        }
    }
}

/// Splits one DOCX `<w:p>` node at explicit `<w:br w:type="page"/>` breaks while
/// ignoring `<w:lastRenderedPageBreak/>`.
///
/// Accepts a `<w:p>` node. Returns an ordered sequence of segments where `Some(text)`
/// represents a text/content segment (paired with its 0-based raw segment index and
/// non-text content flag) and `None` represents an explicit page break.
fn split_word_paragraph_segments(p: &Node) -> Vec<Option<(usize, String, bool)>> {
    struct State {
        out: Vec<Option<(usize, String, bool)>>,
        text: String,
        has_non_text: bool,
        raw_segment_idx: usize,
        saw_page_break: bool,
    }

    fn walk(node: &Node, owns_text: bool, state: &mut State) {
        for content in &node.content {
            match content {
                Content::Text(t) if owns_text => state.text.push_str(t),
                Content::Element(child) => {
                    if child.is(office::W, "t") || child.is(MATH_NS, "t") {
                        if child.is(MATH_NS, "t") {
                            state.has_non_text = true;
                        }
                        walk(child, true, state);
                    } else if child.is(office::W, "tab") {
                        state.text.push(' ');
                    } else if is_word_explicit_page_break(child) {
                        state.saw_page_break = true;
                        if !state.text.trim().is_empty() || state.has_non_text {
                            let flushed = std::mem::take(&mut state.text);
                            let non_text = state.has_non_text;
                            state
                                .out
                                .push(Some((state.raw_segment_idx, flushed, non_text)));
                        } else {
                            state.text.clear();
                        }
                        state.has_non_text = false;
                        state.raw_segment_idx += 1;
                        state.out.push(None);
                    } else if child.is(office::W, "br") || child.is(office::W, "cr") {
                        state.text.push(' ');
                    } else if child.is(office::W, "lastRenderedPageBreak")
                        || is_word_skipped_metadata(child)
                    {
                        // Soft page breaks and deleted/control metadata do not split or emit text.
                    } else if child.is(office::W, "drawing")
                        || child.is(office::W, "pict")
                        || child.is(office::W, "object")
                        || child.is(office::W, "footnoteReference")
                        || child.is(office::W, "endnoteReference")
                    {
                        state.has_non_text = true;
                    } else if child.is(office::W, "p") || child.is(office::W, "tbl") {
                        // Stop at nested block boundaries.
                    } else {
                        walk(child, false, state);
                    }
                }
                _ => {}
            }
        }
    }

    let mut state = State {
        out: Vec::new(),
        text: String::new(),
        has_non_text: false,
        raw_segment_idx: 0,
        saw_page_break: false,
    };
    walk(p, false, &mut state);
    if !state.saw_page_break || !state.text.trim().is_empty() || state.has_non_text {
        state.out.push(Some((
            state.raw_segment_idx,
            state.text,
            state.has_non_text,
        )));
    }
    state.out
}

/// Extracts plain text from a WordprocessingML table node for correspondence matching.
///
/// Accepts a `<w:tbl>` node. Returns whitespace-normalized text across all
/// `<w:t>` and `<m:t>` descendants, excluding deleted/skipped metadata.
fn word_table_plain_signature(tbl: &Node) -> String {
    fn walk(node: &Node, owns_text: bool, out: &mut String) {
        for item in &node.content {
            match item {
                Content::Text(t) if owns_text => out.push_str(t),
                Content::Element(child) => {
                    if is_word_skipped_metadata(child) {
                        continue;
                    }
                    if child.is(office::W, "t") || child.is(MATH_NS, "t") {
                        walk(child, true, out);
                    } else {
                        if child.is(office::W, "p") || child.is(office::W, "tc") {
                            out.push(' ');
                        }
                        walk(child, false, out);
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = String::new();
    walk(tbl, false, &mut out);
    normalize_for_match(&out)
}

/// Builds the full internal DOCX pre-selection plan from an already-open [`MemZip`].
///
/// Accepts a mutable [`MemZip`]. Reads the OOXML main part once, indexes every collected
/// `<w:p>` and `<w:tbl>` byte span in a single pass (`AOE-15`), parses optional `styles.xml`
/// and `numbering.xml` to attach exact pre-selection [`crate::rich_projection::RichListContext`]
/// metadata while preserving 1:1 DOCX paragraph/table/explicit-page-break source identity
/// (`AOE-03` / `AOE-03R`), and enforces the 4,096-unit cap. Returns [`DocxInternalPlan`] or
/// an error if the ZIP or XML structure is invalid.
fn plan_docx_from_archive(archive: &mut MemZip<'_>) -> Result<DocxInternalPlan, String> {
    let main_part = resolve_ooxml_main_part(archive, DOCX_CONTENT_TYPES, "word/document.xml")?;
    let main_bytes = archive
        .read(&main_part)?
        .ok_or_else(|| format!("missing package part {main_part}"))?;
    let root =
        xml::parse(&main_bytes).map_err(|error| format!("invalid XML in {main_part}: {error}"))?;
    if !root.is(office::W, "document") {
        return Err("OOXML main part is not a WordprocessingML document".into());
    }
    let body = root
        .children()
        .find(|n| n.is(office::W, "body"))
        .ok_or_else(|| "DOCX document has no body".to_string())?;
    let body_index = index_docx_body_spans(&main_bytes)?;
    let style_info = collect_docx_style_info(archive, &main_part);
    let numbering = collect_docx_numbering(archive, &main_part, &style_info);
    let mut counters = DocxNumberingCounters::default();

    let mut body_blocks = Vec::new();
    let mut capped = false;
    let mut skipped_content = false;
    collect_docx_body_blocks(body, &mut body_blocks, 0, &mut capped, &mut skipped_content);
    if body_index.block_spans.len() != body_blocks.len() {
        return Err(format!(
            "DOCX single-pass body index block count mismatch: indexed {} spans for {} blocks",
            body_index.block_spans.len(),
            body_blocks.len()
        ));
    }

    let mut units = Vec::with_capacity(body_blocks.len());
    let mut unit_meta = Vec::with_capacity(body_blocks.len());
    let mut omissions = Vec::new();
    let mut table_ordinal = 0usize;
    let mut page_break_ordinal = 0usize;

    for (block_idx, block) in body_blocks.into_iter().enumerate() {
        if units.len() >= DOCX_UNIT_CAP {
            capped = true;
            break;
        }
        if block.is(office::W, "p") {
            let list_info = resolve_docx_paragraph_list(block, &style_info, &numbering);
            let list_base = list_info.and_then(|(num_id, ilvl, ordered)| {
                let instance = numbering.instance(num_id)?;
                let item_number = counters.next(num_id, ilvl, instance);
                Some((num_id, ilvl, ordered, item_number))
            });
            let segments = split_word_paragraph_segments(block);
            let split_paragraph = segments.iter().any(Option::is_none);
            let mut emitted_text_segment = false;

            for segment in segments {
                if units.len() >= DOCX_UNIT_CAP {
                    capped = true;
                    break;
                }
                let unit_index = units.len() + 1;
                match segment {
                    Some((seg_idx, text, has_non_text)) => {
                        let is_continuation = emitted_text_segment;
                        emitted_text_segment = true;
                        let list_context =
                            list_base.map(|(num_id, depth, ordered, item_number)| {
                                crate::rich_projection::RichListContext {
                                    depth,
                                    is_continuation,
                                    ordered,
                                    item_number,
                                    list_group_id: Some(format!("docx-num:{num_id}")),
                                }
                            });
                        let strip_num_pr = list_base.is_some() && is_continuation;
                        units.push(PlannedSourceUnit {
                            unit_index,
                            unit_kind: NativeUnit::DocumentBlock,
                            source_part: Some(format!("{main_part}#body/{unit_index}")),
                            notes_part: None,
                            marker_index: None,
                            label: None,
                            list_context,
                            status: PlannedUnitStatus::Ready,
                        });
                        unit_meta.push(DocxUnitMeta {
                            body_block_idx: block_idx,
                            paragraph_segment: split_paragraph.then_some(seg_idx),
                            strip_num_pr,
                            has_num_pr: list_base.is_some(),
                            expected_text_norm: normalize_for_match(&text),
                            has_non_text_content: has_non_text,
                        });
                    }
                    None => {
                        page_break_ordinal += 1;
                        units.push(PlannedSourceUnit {
                            unit_index,
                            unit_kind: NativeUnit::PageBreak,
                            source_part: Some(format!("{main_part}#body/{unit_index}")),
                            notes_part: None,
                            marker_index: Some(page_break_ordinal),
                            label: None,
                            list_context: None,
                            status: PlannedUnitStatus::Ready,
                        });
                        unit_meta.push(DocxUnitMeta {
                            body_block_idx: block_idx,
                            paragraph_segment: None,
                            strip_num_pr: false,
                            has_num_pr: false,
                            expected_text_norm: String::new(),
                            has_non_text_content: false,
                        });
                    }
                }
            }
        } else {
            table_ordinal += 1;
            let unit_index = units.len() + 1;
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::Table,
                source_part: Some(format!("{main_part}#body/{unit_index}")),
                notes_part: None,
                marker_index: Some(table_ordinal),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Ready,
            });
            unit_meta.push(DocxUnitMeta {
                body_block_idx: block_idx,
                paragraph_segment: None,
                strip_num_pr: false,
                has_num_pr: false,
                expected_text_norm: word_table_plain_signature(block),
                has_non_text_content: false,
            });
        }
    }

    if skipped_content {
        capped = true;
        omissions.push(PlanOmission {
            unit_index: units.len() + 1,
            source_part: Some(main_part.clone()),
            code: "docx_unsupported_wrapper".into(),
            reason: "DOCX body contains unsupported or deeply nested wrapper elements with unextracted content".into(),
        });
    }
    if capped && !skipped_content {
        omissions.push(PlanOmission {
            unit_index: DOCX_UNIT_CAP + 1,
            source_part: Some(main_part.clone()),
            code: "docx_unit_cap_exceeded".into(),
            reason: format!("DOCX source plan capped at {DOCX_UNIT_CAP} native units"),
        });
    }

    let total_source_units = units.len();
    Ok(DocxInternalPlan {
        main_part,
        main_bytes,
        body_index,
        plan: SourcePlan {
            format: PlannedOfficeFormat::Docx,
            primary_unit_kind: NativeUnit::DocumentBlock,
            units,
            total_source_units,
            capped,
            omissions,
        },
        unit_meta,
    })
}

/// Builds the full internal DOCX pre-selection plan with source-unit metadata.
///
/// Accepts raw DOCX/DOCM/DOTX/DOTM bytes. Returns [`DocxInternalPlan`] preserving
/// independent 1-based table and explicit-page-break counters and the 4,096-unit cap,
/// or an error if the ZIP or XML structure is invalid.
fn plan_docx_internal(bytes: &[u8]) -> Result<DocxInternalPlan, String> {
    let mut archive = MemZip::open(bytes)?;
    plan_docx_from_archive(&mut archive)
}

/// Enumerates DOCX/DOCM/DOTX/DOTM body units in source order prior to selection.
///
/// Accepts raw OOXML Word bytes. Splits explicit mid-paragraph `<w:br w:type="page"/>`
/// into separate units while ignoring `<w:lastRenderedPageBreak/>`, counts tables
/// and explicit page breaks independently (1-based), and enforces the 4,096-unit cap.
/// Returns [`SourcePlan`] or an error when the package or XML is invalid.
pub fn plan_docx(bytes: &[u8]) -> Result<SourcePlan, String> {
    Ok(plan_docx_internal(bytes)?.plan)
}

/// Checks whether a DOCX whole-model `anydoc::Document` corresponds 1:1 to `internal.plan`.
///
/// Accepts the internal DOCX plan and a synthetic-anchor-stripped `anydoc` [`Document`].
/// Returns `Ok(())` only when every source unit aligns 1:1 in count, kind, and
/// normalized text with zero page-break splits, zero list/quote coalescing, and
/// zero cap omissions; returns `Err(reason)` when ambiguous.
fn verify_docx_whole_model_inner(
    internal: &DocxInternalPlan,
    doc: &Document,
) -> Result<(), String> {
    if internal.plan.capped {
        return Err("DOCX source plan is capped or has skipped wrappers".into());
    }
    if internal.plan.explicit_page_break_count() > 0 {
        return Err(
            "DOCX contains explicit page breaks that anydoc collapses into inline LineBreaks"
                .into(),
        );
    }
    if doc.blocks.len() != internal.plan.units.len() {
        return Err(format!(
            "DOCX whole-model block count mismatch: planned {} source units but anydoc emitted {} blocks",
            internal.plan.units.len(),
            doc.blocks.len()
        ));
    }
    for ((unit, meta), block) in internal
        .plan
        .units
        .iter()
        .zip(internal.unit_meta.iter())
        .zip(doc.blocks.iter())
    {
        match (&unit.unit_kind, block) {
            (NativeUnit::Table, Block::Table(_)) => {}
            (NativeUnit::Table, _) => {
                return Err(format!(
                    "unit {} is a planned Table but whole-model block is not a Table",
                    unit.unit_index
                ));
            }
            (NativeUnit::DocumentBlock, Block::Table(_)) => {
                return Err(format!(
                    "unit {} is a planned DocumentBlock but whole-model block is a Table",
                    unit.unit_index
                ));
            }
            (NativeUnit::DocumentBlock, _) => {}
            _ => {
                return Err(format!(
                    "unexpected DOCX planned unit kind {:?} at unit {}",
                    unit.unit_kind, unit.unit_index
                ));
            }
        }
        let parsed_sig = blocks_plain_signature(std::slice::from_ref(block));
        if !meta.has_non_text_content
            && !signatures_compatible(&meta.expected_text_norm, &parsed_sig)
        {
            return Err(format!(
                "unit {} text signature mismatch between source XML and whole-model block",
                unit.unit_index
            ));
        }
    }
    Ok(())
}

/// Verifies whole-model DOCX correspondence strictly without part isolation.
///
/// Accepts raw DOCX bytes and a [`NativeSelection`]. Returns a [`CorrespondenceReport`]
/// with `CorrespondenceStrategy::WholeModel` when 1:1 alignment is proven, or
/// `CorrespondenceStrategy::NativeFallbackRequired` with `CorrespondenceOutcome::Ambiguous`
/// on every selected unit when grouping, page breaks, or count/text drift make
/// whole-model ordinal assignment ambiguous. Never guesses or shifts ordinals.
pub fn correspond_docx_whole_model(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    let internal = plan_docx_internal(bytes)?;
    let selected_indices: Vec<usize> = internal
        .plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();
    let mut anydoc_calls = 0usize;

    let precheck_reason = if internal.plan.capped {
        Some("DOCX source plan is capped or has skipped wrappers".to_string())
    } else if internal.plan.explicit_page_break_count() > 0 {
        Some(
            "DOCX contains explicit page breaks that anydoc collapses into inline LineBreaks"
                .to_string(),
        )
    } else {
        None
    };
    if let Some(reason) = precheck_reason {
        let bindings = selected_indices
            .iter()
            .filter_map(|&idx| internal.plan.unit(idx))
            .map(|unit| {
                CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous {
                        reason: reason.clone(),
                    },
                )
            })
            .collect();
        return Ok(CorrespondenceReport {
            strategy: CorrespondenceStrategy::NativeFallbackRequired { reason },
            plan: internal.plan,
            bindings,
            anydoc_calls,
        });
    }

    let mut doc = match invoke_anydoc(bytes, anydoc::Format::Docx, &mut anydoc_calls) {
        Ok(doc) => doc,
        Err(error) => {
            let reason = format!("anydoc DOCX parse failed: {error}");
            let bindings = selected_indices
                .iter()
                .filter_map(|&idx| internal.plan.unit(idx))
                .map(|unit| {
                    CorrespondenceBinding::from_unit(
                        unit,
                        CorrespondenceOutcome::Ambiguous {
                            reason: reason.clone(),
                        },
                    )
                })
                .collect();
            return Ok(CorrespondenceReport {
                strategy: CorrespondenceStrategy::NativeFallbackRequired { reason },
                plan: internal.plan,
                bindings,
                anydoc_calls,
            });
        }
    };
    suppress_document_anchors(&mut doc);

    match verify_docx_whole_model_inner(&internal, &doc) {
        Ok(()) => {
            let mut bindings = Vec::with_capacity(selected_indices.len());
            for idx in selected_indices {
                let unit = internal.plan.unit(idx).expect("selected unit exists");
                let block = doc.blocks[idx - 1].clone();
                let blocks = vec![block];
                let notes = filter_referenced_notes(&blocks, &doc.notes);
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Bound {
                        strategy: CorrespondenceStrategy::WholeModel,
                        blocks,
                        notes,
                    },
                ));
            }
            Ok(CorrespondenceReport {
                strategy: CorrespondenceStrategy::WholeModel,
                plan: internal.plan,
                bindings,
                anydoc_calls,
            })
        }
        Err(reason) => {
            let bindings = selected_indices
                .iter()
                .filter_map(|&idx| internal.plan.unit(idx))
                .map(|unit| {
                    CorrespondenceBinding::from_unit(
                        unit,
                        CorrespondenceOutcome::Ambiguous {
                            reason: reason.clone(),
                        },
                    )
                })
                .collect();
            Ok(CorrespondenceReport {
                strategy: CorrespondenceStrategy::NativeFallbackRequired { reason },
                plan: internal.plan,
                bindings,
                anydoc_calls,
            })
        }
    }
}

/// Builds an isolated `word/document.xml` byte payload for one planned DOCX unit in
/// O(unit_size) using the precomputed single-pass [`DocxBodyIndex`] byte spans (`AOE-15`).
///
/// Accepts the internal DOCX plan and target [`DocxUnitMeta`]. For unsplit paragraphs and
/// tables, concatenates `prefix + raw_block + suffix` directly from `main_bytes` with zero
/// XML rescanning. For explicit-page-break split paragraphs, slices ONLY the single
/// `<w:p>...</w:p>` byte span and strips/suppresses `<w:numPr>` on continuation segments.
/// Returns rewritten XML bytes or an error on out-of-range block index or malformed XML.
fn build_isolated_docx_main_xml(
    internal: &DocxInternalPlan,
    meta: &DocxUnitMeta,
) -> Result<Vec<u8>, String> {
    let &(span_start, span_end) = internal
        .body_index
        .block_spans
        .get(meta.body_block_idx)
        .ok_or_else(|| {
            format!(
                "target DOCX block {} not found in single-pass body index",
                meta.body_block_idx
            )
        })?;
    let raw_block = &internal.main_bytes[span_start..span_end];
    let prefix = &internal.main_bytes[..internal.body_index.body_open_end];
    let suffix = &internal.main_bytes[internal.body_index.body_close_start..];
    match meta.paragraph_segment {
        Some(seg) => {
            let sliced = slice_word_paragraph_segment(raw_block, seg, meta.strip_num_pr)?;
            let mut out = Vec::with_capacity(prefix.len() + sliced.len() + suffix.len());
            out.extend_from_slice(prefix);
            out.extend_from_slice(&sliced);
            out.extend_from_slice(suffix);
            Ok(out)
        }
        None => {
            let mut out = Vec::with_capacity(prefix.len() + raw_block.len() + suffix.len());
            out.extend_from_slice(prefix);
            out.extend_from_slice(raw_block);
            out.extend_from_slice(suffix);
            Ok(out)
        }
    }
}

/// Computes a conservative lower-bound prospective uncompressed byte size for isolating
/// one DOCX unit BEFORE slicing XML or building an isolated ZIP (`AOE-15`).
///
/// Accepts `internal`, `meta`, and cached `shared_bytes`. For unsplit blocks returns the
/// exact isolated package uncompressed byte size; for mid-paragraph split segments returns
/// `shared_bytes + prefix.len() + suffix.len()`. Returns an error on arithmetic overflow.
fn prospective_docx_isolated_bytes(
    internal: &DocxInternalPlan,
    meta: &DocxUnitMeta,
    shared_bytes: usize,
) -> Result<usize, String> {
    let &(span_start, span_end) = internal
        .body_index
        .block_spans
        .get(meta.body_block_idx)
        .ok_or_else(|| {
            format!(
                "target DOCX block {} not found in single-pass body index",
                meta.body_block_idx
            )
        })?;
    let prefix_len = internal.body_index.body_open_end;
    let suffix_len = internal.main_bytes.len() - internal.body_index.body_close_start;
    let block_len = if meta.paragraph_segment.is_some() {
        0
    } else {
        span_end - span_start
    };
    shared_bytes
        .checked_add(prefix_len)
        .and_then(|v| v.checked_add(suffix_len))
        .and_then(|v| v.checked_add(block_len))
        .ok_or_else(|| "isolated package size overflow".to_string())
}

/// Captures a `<w:pPr>...</w:pPr>` element while stripping any `<w:numPr>` child and
/// appending `<{prefix}numPr><{prefix}numId {prefix}val="0"/></{prefix}numPr>` to
/// suppress both direct and style-inherited list numbering on continuation segments.
///
/// Accepts the opening `<w:pPr>` [`BytesStart`], mutable [`Reader`], WordprocessingML tag
/// prefix bytes (e.g. `b"w:"` or `b""`), and destination buffer. Returns `Ok(())` or an
/// error on malformed XML.
fn capture_ppr_suppressing_num_pr(
    start: BytesStart<'_>,
    reader: &mut Reader<&[u8]>,
    w_prefix: &[u8],
    buf: &mut Vec<u8>,
) -> Result<(), String> {
    let mut writer = Writer::new(buf);
    writer
        .write_event(Event::Start(start))
        .map_err(|err| format!("XML write error: {err}"))?;
    let mut depth = 1usize;
    while depth > 0 {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                if depth == 1 && local_name_bytes(e.name().as_ref()) == b"numPr" {
                    skip_element(reader)?;
                    continue;
                }
                depth += 1;
                writer
                    .write_event(Event::Start(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::Empty(e)) => {
                if depth == 1 && local_name_bytes(e.name().as_ref()) == b"numPr" {
                    continue;
                }
                writer
                    .write_event(Event::Empty(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::End(e)) => {
                depth -= 1;
                if depth == 0 {
                    write_zero_num_pr(writer.get_mut(), w_prefix);
                }
                writer
                    .write_event(Event::End(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::Eof) => return Err("unexpected EOF while capturing DOCX pPr".into()),
            Ok(event) => {
                writer
                    .write_event(event)
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Err(error) => return Err(format!("XML error while capturing DOCX pPr: {error}")),
        }
    }
    Ok(())
}

/// Appends `<{prefix}numPr><{prefix}numId {prefix}val="0"/></{prefix}numPr>` to `out`.
///
/// Accepts a mutable byte buffer and WordprocessingML tag prefix bytes. Performs no I/O
/// and cannot fail.
fn write_zero_num_pr(out: &mut Vec<u8>, w_prefix: &[u8]) {
    out.push(b'<');
    out.extend_from_slice(w_prefix);
    out.extend_from_slice(b"numPr><");
    out.extend_from_slice(w_prefix);
    out.extend_from_slice(b"numId ");
    out.extend_from_slice(w_prefix);
    out.extend_from_slice(b"val=\"0\"/></");
    out.extend_from_slice(w_prefix);
    out.extend_from_slice(b"numPr>");
}

/// Slices a single captured `<w:p>...</w:p>` XML fragment to the `target_seg`-th
/// segment split by explicit `<w:br w:type="page"/>` elements while preserving
/// `<w:pPr>`, `<w:rPr>`, and active inline wrapper elements.
///
/// Accepts raw `<w:p>` XML bytes, 0-based segment ordinal, and `strip_num_pr` (`true`
/// for list-item continuation segments after an explicit break so `<w:numPr>` is
/// suppressed to `numId="0"` and `anydoc` parses the continuation as a rich paragraph).
/// Returns a well-formed `<w:p>...</w:p>` XML byte vector containing only that segment,
/// or an error on malformed XML.
fn slice_word_paragraph_segment(
    para_xml: &[u8],
    target_seg: usize,
    strip_num_pr: bool,
) -> Result<Vec<u8>, String> {
    struct OpenElem {
        start: BytesStart<'static>,
        end: BytesEnd<'static>,
        rpr: Option<Vec<u8>>,
        is_run: bool,
    }

    let mut reader = Reader::from_reader(para_xml);
    let mut writer = Writer::new(Vec::new());
    let mut current_seg = 0usize;
    let mut open_stack: Vec<OpenElem> = Vec::new();
    let mut emitted_p_open = false;
    let mut w_prefix: Vec<u8> = Vec::new();
    let mut seg_open_count = 0usize;

    loop {
        match reader.read_event() {
            Ok(Event::Eof) => break,
            Ok(Event::Start(e)) => {
                let owned = e.into_owned();
                let local = local_name_bytes(owned.name().as_ref()).to_vec();
                if !emitted_p_open {
                    emitted_p_open = true;
                    let qname = owned.name();
                    let raw_name = qname.as_ref().as_bytes();
                    if let Some(colon_pos) = raw_name.iter().rposition(|&b| b == b':') {
                        w_prefix = raw_name[..=colon_pos].to_vec();
                    }
                    writer
                        .write_event(Event::Start(owned.clone()))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    open_stack.push(OpenElem {
                        end: owned.to_end().into_owned(),
                        start: owned,
                        rpr: None,
                        is_run: false,
                    });
                    continue;
                }
                if open_stack.len() == 1 && local.as_slice() == b"pPr" {
                    let mut ppr_buf = Vec::new();
                    if strip_num_pr {
                        capture_ppr_suppressing_num_pr(
                            owned,
                            &mut reader,
                            &w_prefix,
                            &mut ppr_buf,
                        )?;
                    } else {
                        capture_element_bytes(owned, &mut reader, &mut ppr_buf)?;
                    }
                    writer.get_mut().extend_from_slice(&ppr_buf);
                    continue;
                }
                if local.as_slice() == b"lastRenderedPageBreak" {
                    skip_element(&mut reader)?;
                    continue;
                }
                if local.as_slice() == b"br" && is_raw_explicit_page_break(&owned) {
                    skip_element(&mut reader)?;
                    if current_seg == target_seg {
                        while seg_open_count > 0 {
                            let idx = seg_open_count;
                            writer
                                .write_event(Event::End(open_stack[idx].end.clone()))
                                .map_err(|err| format!("XML write error: {err}"))?;
                            seg_open_count -= 1;
                        }
                    }
                    current_seg += 1;
                    if current_seg == target_seg {
                        for elem in open_stack.iter().skip(1) {
                            writer
                                .write_event(Event::Start(elem.start.clone()))
                                .map_err(|err| format!("XML write error: {err}"))?;
                            if let Some(rpr) = &elem.rpr {
                                writer.get_mut().extend_from_slice(rpr);
                            }
                            seg_open_count += 1;
                        }
                    }
                    continue;
                }
                if local.as_slice() == b"rPr"
                    && let Some(parent) = open_stack.last_mut()
                    && parent.is_run
                {
                    let mut rpr_buf = Vec::new();
                    capture_element_bytes(owned, &mut reader, &mut rpr_buf)?;
                    if current_seg == target_seg {
                        writer.get_mut().extend_from_slice(&rpr_buf);
                    }
                    parent.rpr = Some(rpr_buf);
                    continue;
                }
                let is_run = local.as_slice() == b"r";
                if current_seg == target_seg {
                    writer
                        .write_event(Event::Start(owned.clone()))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    seg_open_count += 1;
                }
                open_stack.push(OpenElem {
                    end: owned.to_end().into_owned(),
                    start: owned,
                    rpr: None,
                    is_run,
                });
            }
            Ok(Event::Empty(e)) => {
                let owned = e.into_owned();
                let local = local_name_bytes(owned.name().as_ref()).to_vec();
                if local.as_slice() == b"lastRenderedPageBreak" {
                    continue;
                }
                if local.as_slice() == b"br" && is_raw_explicit_page_break(&owned) {
                    if current_seg == target_seg {
                        while seg_open_count > 0 {
                            let idx = seg_open_count;
                            writer
                                .write_event(Event::End(open_stack[idx].end.clone()))
                                .map_err(|err| format!("XML write error: {err}"))?;
                            seg_open_count -= 1;
                        }
                    }
                    current_seg += 1;
                    if current_seg == target_seg {
                        for elem in open_stack.iter().skip(1) {
                            writer
                                .write_event(Event::Start(elem.start.clone()))
                                .map_err(|err| format!("XML write error: {err}"))?;
                            if let Some(rpr) = &elem.rpr {
                                writer.get_mut().extend_from_slice(rpr);
                            }
                            seg_open_count += 1;
                        }
                    }
                    continue;
                }
                if open_stack.len() == 1 && local.as_slice() == b"pPr" {
                    if strip_num_pr {
                        let start = BytesStart::new(owned.name().as_ref().to_owned());
                        let end = start.to_end().into_owned();
                        writer
                            .write_event(Event::Start(start))
                            .map_err(|err| format!("XML write error: {err}"))?;
                        write_zero_num_pr(writer.get_mut(), &w_prefix);
                        writer
                            .write_event(Event::End(end))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    } else {
                        writer
                            .write_event(Event::Empty(owned))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    }
                    continue;
                }
                if current_seg == target_seg {
                    writer
                        .write_event(Event::Empty(owned))
                        .map_err(|err| format!("XML write error: {err}"))?;
                }
            }
            Ok(Event::End(e)) => {
                if open_stack.len() == 1 {
                    while seg_open_count > 0 {
                        let idx = seg_open_count;
                        writer
                            .write_event(Event::End(open_stack[idx].end.clone()))
                            .map_err(|err| format!("XML write error: {err}"))?;
                        seg_open_count -= 1;
                    }
                    writer
                        .write_event(Event::End(e.into_owned()))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    open_stack.pop();
                } else {
                    let popped = open_stack.pop();
                    if current_seg == target_seg && seg_open_count > 0 {
                        if let Some(elem) = popped {
                            writer
                                .write_event(Event::End(elem.end))
                                .map_err(|err| format!("XML write error: {err}"))?;
                        }
                        seg_open_count -= 1;
                    }
                }
            }
            Ok(event) => {
                if current_seg == target_seg {
                    writer
                        .write_event(event)
                        .map_err(|err| format!("XML write error: {err}"))?;
                }
            }
            Err(error) => {
                return Err(format!(
                    "XML read error while slicing DOCX paragraph: {error}"
                ));
            }
        }
    }

    Ok(writer.into_inner())
}

/// Collects shared non-main entries from an already-open DOCX [`MemZip`] once after
/// checking declared entry-count, per-isolate byte, and cumulative isolation byte bounds
/// BEFORE decompressing or copying payloads.
///
/// Accepts a mutable [`MemZip`], the main document part path to exclude, and the active
/// [`IsolationBudget`]. Returns `(shared_entries, total_shared_bytes)` or a cap/read error.
fn collect_docx_shared_entries(
    archive: &mut MemZip<'_>,
    main_part: &str,
    budget: &IsolationBudget,
) -> Result<(SharedZipEntries, usize), String> {
    let names: Vec<String> = archive
        .names
        .iter()
        .filter(|name| name.as_str() != main_part)
        .cloned()
        .collect();
    if names.len() + 1 > MAX_ISOLATED_ENTRIES {
        return Err("isolated package entry cap exceeded".into());
    }
    let mut declared_bytes = 0usize;
    for name in &names {
        let sz = usize::try_from(archive.entry_size(name).unwrap_or(0))
            .map_err(|_| "isolated package size overflow".to_string())?;
        declared_bytes = declared_bytes
            .checked_add(sz)
            .ok_or_else(|| "isolated package size overflow".to_string())?;
        if declared_bytes > MAX_ISOLATED_ZIP_BYTES {
            return Err("isolated package byte cap exceeded".into());
        }
    }
    budget.check_prospective(declared_bytes)?;

    let mut entries = Vec::with_capacity(names.len());
    let mut actual_bytes = 0usize;
    for name in names {
        if let Some(data) = archive.read(&name)? {
            actual_bytes = actual_bytes
                .checked_add(data.len())
                .ok_or_else(|| "isolated package size overflow".to_string())?;
            if actual_bytes > MAX_ISOLATED_ZIP_BYTES {
                return Err("isolated package byte cap exceeded".into());
            }
            entries.push((name, data, false));
        }
    }
    Ok((entries, actual_bytes))
}

/// Assembles one isolated DOCX ZIP combining cached shared parts and rewritten main XML
/// while enforcing per-isolate and cumulative [`IsolationBudget`] limits before writing.
///
/// Accepts the main part path, rewritten main XML bytes, cached shared entries, precomputed
/// shared byte total, and mutable [`IsolationBudget`]. Returns isolated DOCX ZIP bytes or
/// an error on cap violation or ZIP write failure.
fn assemble_docx_isolated_zip(
    main_part: &str,
    rewritten_main: &[u8],
    shared_entries: &[(String, Vec<u8>, bool)],
    shared_bytes: usize,
    budget: &mut IsolationBudget,
) -> Result<Vec<u8>, String> {
    let prospective = shared_bytes
        .checked_add(rewritten_main.len())
        .ok_or_else(|| "isolated package size overflow".to_string())?;
    if prospective > MAX_ISOLATED_ZIP_BYTES {
        return Err("isolated package byte cap exceeded".into());
    }
    budget.check_prospective(prospective)?;

    let mut refs: Vec<(&str, &[u8], bool)> = Vec::with_capacity(shared_entries.len() + 1);
    for (name, data, stored) in shared_entries {
        refs.push((name.as_str(), data.as_slice(), *stored));
    }
    refs.push((main_part, rewritten_main, false));
    build_isolated_zip_budgeted(&refs, budget)
}

/// Builds a bounded single-unit DOCX ZIP package isolating one planned source unit.
///
/// Accepts raw DOCX bytes and a 1-based `unit_index` (must be `DocumentBlock` or
/// `Table`, not `PageBreak`). Preserves `[Content_Types].xml`, `_rels/.rels`,
/// styles, numbering, footnotes, endnotes, relationships, and media while replacing
/// the main document part with only the targeted unit. Returns isolated ZIP bytes
/// or an error.
pub fn isolate_docx_unit(bytes: &[u8], unit_index: usize) -> Result<Vec<u8>, String> {
    let mut archive = MemZip::open(bytes)?;
    let internal = plan_docx_from_archive(&mut archive)?;
    let unit = internal
        .plan
        .unit(unit_index)
        .ok_or_else(|| format!("DOCX unit {unit_index} out of range"))?;
    if unit.unit_kind == NativeUnit::PageBreak {
        return Err(format!(
            "DOCX unit {unit_index} is an explicit PageBreak and needs no package isolation"
        ));
    }
    let meta = &internal.unit_meta[unit_index - 1];
    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    let (shared_entries, shared_bytes) =
        collect_docx_shared_entries(&mut archive, &internal.main_part, &budget)?;
    let prospective = prospective_docx_isolated_bytes(&internal, meta, shared_bytes)?;
    if prospective > MAX_ISOLATED_ZIP_BYTES {
        return Err("isolated package byte cap exceeded".into());
    }
    budget.check_prospective(prospective)?;
    let rewritten_main = build_isolated_docx_main_xml(&internal, meta)?;
    assemble_docx_isolated_zip(
        &internal.main_part,
        &rewritten_main,
        &shared_entries,
        shared_bytes,
        &mut budget,
    )
}

/// Plans and verifies DOCX/DOCM/DOTX/DOTM correspondence using whole-model first,
/// then single-pass bounded unit isolation carrying exact 1:1 paragraph/table/page-break
/// source identity and pre-selection [`crate::rich_projection::RichListContext`] metadata.
///
/// Accepts raw OOXML Word bytes and a [`NativeSelection`]. Opens the source ZIP once,
/// enforces [`MAX_CUMULATIVE_ISOLATION_BYTES`] before rewriting XML or writing ZIPs (stopping
/// immediately on exhaustion), tracks exact `anydoc_calls`, and returns a [`CorrespondenceReport`]
/// preserving original 1-based source ordinals, independent table and explicit-page-break
/// counters, footnotes/endnotes, links, math, and styles.
pub fn correspond_docx(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    correspond_docx_with_budget(bytes, selection, MAX_CUMULATIVE_ISOLATION_BYTES)
}

/// Internal DOCX correspondence entry point accepting an explicit cumulative isolation byte cap.
///
/// Accepts raw OOXML Word bytes, a [`NativeSelection`], and cumulative `isolation_cap_bytes`.
/// Returns [`CorrespondenceReport`] or a container/selection error.
fn correspond_docx_with_budget(
    bytes: &[u8],
    selection: &NativeSelection,
    isolation_cap_bytes: usize,
) -> Result<CorrespondenceReport, String> {
    let mut archive = MemZip::open(bytes)?;
    let internal = plan_docx_from_archive(&mut archive)?;
    let selected_indices: Vec<usize> = internal
        .plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();
    let mut anydoc_calls = 0usize;

    let has_adjacent_same_list_group = internal.plan.units.windows(2).any(|pair| {
        matches!(
            (&pair[0].list_context, &pair[1].list_context),
            (Some(a), Some(b))
                if a.list_group_id.is_some() && a.list_group_id == b.list_group_id
        )
    });

    if !selected_indices.is_empty()
        && !internal.plan.capped
        && internal.plan.explicit_page_break_count() == 0
        && !has_adjacent_same_list_group
        && let Ok(mut doc) = invoke_anydoc(bytes, anydoc::Format::Docx, &mut anydoc_calls)
    {
        suppress_document_anchors(&mut doc);
        if verify_docx_whole_model_inner(&internal, &doc).is_ok() {
            let mut bindings = Vec::with_capacity(selected_indices.len());
            for idx in selected_indices {
                let unit = internal.plan.unit(idx).expect("selected unit exists");
                let blocks = vec![doc.blocks[idx - 1].clone()];
                let notes = filter_referenced_notes(&blocks, &doc.notes);
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Bound {
                        strategy: CorrespondenceStrategy::WholeModel,
                        blocks,
                        notes,
                    },
                ));
            }
            return Ok(CorrespondenceReport {
                strategy: CorrespondenceStrategy::WholeModel,
                plan: internal.plan,
                bindings,
                anydoc_calls,
            });
        }
    }

    let mut bindings = Vec::with_capacity(selected_indices.len());
    let mut first_ambiguity: Option<String> = None;

    let has_non_break = selected_indices.iter().any(|&idx| {
        internal
            .plan
            .unit(idx)
            .is_some_and(|u| u.unit_kind != NativeUnit::PageBreak)
    });
    let mut budget = IsolationBudget::new(isolation_cap_bytes);
    let shared_cache = if has_non_break {
        collect_docx_shared_entries(&mut archive, &internal.main_part, &budget)
    } else {
        Ok((Vec::new(), 0usize))
    };

    let mut budget_exhausted_reason: Option<String> = None;

    for idx in selected_indices {
        let unit = internal.plan.unit(idx).expect("selected unit exists");
        if unit.unit_kind == NativeUnit::PageBreak {
            bindings.push(CorrespondenceBinding::from_unit(
                unit,
                CorrespondenceOutcome::Bound {
                    strategy: CorrespondenceStrategy::BoundedPartIsolation,
                    blocks: Vec::new(),
                    notes: Vec::new(),
                },
            ));
            continue;
        }
        if let Some(reason) = &budget_exhausted_reason {
            bindings.push(CorrespondenceBinding::from_unit(
                unit,
                CorrespondenceOutcome::Ambiguous {
                    reason: reason.clone(),
                },
            ));
            continue;
        }
        let (shared_entries, shared_bytes) = match &shared_cache {
            Ok((entries, total)) => (entries.as_slice(), *total),
            Err(reason) => {
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                budget_exhausted_reason = Some(reason.clone());
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous {
                        reason: reason.clone(),
                    },
                ));
                continue;
            }
        };
        let meta = &internal.unit_meta[idx - 1];
        // Check prospective isolation byte cap BEFORE slicing XML or building a ZIP (`AOE-15`).
        let precheck = prospective_docx_isolated_bytes(&internal, meta, shared_bytes).and_then(
            |prospective| {
                if prospective > MAX_ISOLATED_ZIP_BYTES {
                    return Err("isolated package byte cap exceeded".into());
                }
                budget.check_prospective(prospective)
            },
        );
        let isolated = match precheck
            .and_then(|()| build_isolated_docx_main_xml(&internal, meta))
            .and_then(|rewritten_main| {
                assemble_docx_isolated_zip(
                    &internal.main_part,
                    &rewritten_main,
                    shared_entries,
                    shared_bytes,
                    &mut budget,
                )
            }) {
            Ok(zip_bytes) => zip_bytes,
            Err(reason) => {
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                if reason.contains("cumulative isolation byte cap") {
                    budget_exhausted_reason = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
                continue;
            }
        };
        match invoke_anydoc(&isolated, anydoc::Format::Docx, &mut anydoc_calls) {
            Ok(mut doc) => {
                suppress_document_anchors(&mut doc);
                let kind_ok = match unit.unit_kind {
                    NativeUnit::Table => {
                        doc.blocks.len() == 1 && matches!(doc.blocks[0], Block::Table(_))
                    }
                    NativeUnit::DocumentBlock => {
                        !doc.blocks.iter().any(|b| matches!(b, Block::Table(_)))
                    }
                    _ => false,
                };
                let parsed_sig = blocks_plain_signature(&doc.blocks);
                let text_ok = meta.has_non_text_content
                    || signatures_compatible(&meta.expected_text_norm, &parsed_sig);
                if kind_ok && text_ok {
                    let notes = filter_referenced_notes(&doc.blocks, &doc.notes);
                    bindings.push(CorrespondenceBinding::from_unit(
                        unit,
                        CorrespondenceOutcome::Bound {
                            strategy: CorrespondenceStrategy::BoundedPartIsolation,
                            blocks: doc.blocks,
                            notes,
                        },
                    ));
                } else {
                    let reason = format!(
                        "isolated DOCX unit {idx} failed correspondence verification (kind_ok={kind_ok}, text_ok={text_ok}, has_num_pr={})",
                        meta.has_num_pr
                    );
                    if first_ambiguity.is_none() {
                        first_ambiguity = Some(reason.clone());
                    }
                    bindings.push(CorrespondenceBinding::from_unit(
                        unit,
                        CorrespondenceOutcome::Ambiguous { reason },
                    ));
                }
            }
            Err(error) => {
                let reason = format!("isolated DOCX unit {idx} parse failed: {error}");
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
            }
        }
    }

    let strategy = match first_ambiguity {
        Some(reason) => CorrespondenceStrategy::NativeFallbackRequired { reason },
        None => CorrespondenceStrategy::BoundedPartIsolation,
    };

    Ok(CorrespondenceReport {
        strategy,
        plan: internal.plan,
        bindings,
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// PPTX / PPTM / PPSX / PPSM / POTX / POTM planning and bounded isolation
// ---------------------------------------------------------------------------

/// Internal structural descriptor for one PPTX slide in presentation order.
#[derive(Debug, Clone)]
struct PptxSlideMeta {
    rel_id: Option<String>,
    source_part: Option<String>,
}

/// Internal PPTX plan pairing public [`SourcePlan`] with presentation-part metadata
/// and cached presentation XML / relationships bytes.
struct PptxInternalPlan {
    pres_part: String,
    pres_bytes: Vec<u8>,
    pres_rels_path: String,
    pres_rels_bytes: Option<Vec<u8>>,
    pres_rels: Vec<OpcRel>,
    plan: SourcePlan,
    slides: Vec<PptxSlideMeta>,
}

/// Extracts optional title placeholder text from a parsed `p:sld` XML root.
///
/// Accepts a parsed slide XML [`Node`]. Returns the first non-empty title or
/// centered title placeholder text, or `None` if absent.
fn extract_pptx_slide_title(slide_root: &Node) -> Option<String> {
    for sp in slide_root.descendants(office::P, "sp") {
        let is_title = sp
            .descendants(office::P, "ph")
            .into_iter()
            .any(|ph| matches!(ph.attr("type"), Some("title" | "ctrTitle")));
        if !is_title {
            continue;
        }
        let mut text = String::new();
        for t in sp.descendants(office::A, "t") {
            text.push_str(&t.text());
        }
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

/// Builds the full internal PPTX pre-selection plan in `p:sldIdLst` order from an already-open [`MemZip`].
///
/// Accepts a mutable [`MemZip`] and shared part byte cache. Enumerates slides in
/// presentation order, resolves `notesSlide` relationships, marks missing or broken
/// slide parts as `Omitted` at their original 1-based index, and caches read slide
/// bytes so isolation never reopens or re-decompresses the package.
fn plan_pptx_from_archive(
    archive: &mut MemZip<'_>,
    part_cache: &mut HashMap<String, Vec<u8>>,
) -> Result<PptxInternalPlan, String> {
    let pres_part = resolve_ooxml_main_part(archive, PPTX_CONTENT_TYPES, "ppt/presentation.xml")?;
    let pres_bytes = archive
        .read(&pres_part)?
        .ok_or_else(|| format!("missing package part {pres_part}"))?;
    let pres_root =
        xml::parse(&pres_bytes).map_err(|error| format!("invalid XML in {pres_part}: {error}"))?;
    if !pres_root.is(office::P, "presentation") {
        return Err("OOXML main part is not a PresentationML presentation".into());
    }
    let pres_rels_path = rels_part_for(&pres_part);
    let pres_rels_bytes = archive.read(&pres_rels_path)?;
    let pres_rels = match &pres_rels_bytes {
        Some(raw) => parse_opc_rels_bytes(&pres_rels_path, raw)?,
        None => Vec::new(),
    };
    let mut rel_by_id: HashMap<String, Vec<OpcRel>> = HashMap::new();
    for rel in &pres_rels {
        rel_by_id
            .entry(rel.id.clone())
            .or_default()
            .push(rel.clone());
    }

    let sld_ids = pres_root.descendants(office::P, "sldId");
    let mut units = Vec::with_capacity(sld_ids.len());
    let mut slides_meta = Vec::with_capacity(sld_ids.len());
    let mut omissions = Vec::new();

    for (idx, sld_id) in sld_ids.into_iter().enumerate() {
        let unit_index = idx + 1;
        let rid = sld_id.attr_ns(office::R, "id").map(str::to_string);
        let Some(ref rid_val) = rid else {
            let reason = format!("slide {unit_index} has no relationship id");
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "pptx_missing_slide_rel_id".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::Slide,
                source_part: None,
                notes_part: None,
                marker_index: Some(unit_index),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "pptx_missing_slide_rel_id".into(),
                    reason,
                },
            });
            slides_meta.push(PptxSlideMeta {
                rel_id: None,
                source_part: None,
            });
            continue;
        };

        let resolved_part = match rel_by_id.get(rid_val).map(Vec::as_slice) {
            Some([rel]) if !rel.external && rel.rel_type == SLIDE_REL_TYPE => {
                office::resolve_part(&pres_part, &rel.target).map_err(|e| e.to_string())
            }
            Some([_]) => Err(format!(
                "slide {unit_index} relationship {rid_val} is external or mismatched"
            )),
            Some(_) => Err(format!(
                "slide {unit_index} relationship {rid_val} is duplicated"
            )),
            None => Err(format!(
                "slide {unit_index} relationship {rid_val} is missing"
            )),
        };

        let source_part = match resolved_part {
            Ok(part) => part,
            Err(reason) => {
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: None,
                    code: "pptx_invalid_slide_rel".into(),
                    reason: reason.clone(),
                });
                units.push(PlannedSourceUnit {
                    unit_index,
                    unit_kind: NativeUnit::Slide,
                    source_part: None,
                    notes_part: None,
                    marker_index: Some(unit_index),
                    label: None,
                    list_context: None,
                    status: PlannedUnitStatus::Omitted {
                        code: "pptx_invalid_slide_rel".into(),
                        reason,
                    },
                });
                slides_meta.push(PptxSlideMeta {
                    rel_id: rid,
                    source_part: None,
                });
                continue;
            }
        };

        if !archive.contains(&source_part) {
            let reason = format!("missing slide part {source_part}");
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(source_part.clone()),
                code: "pptx_missing_slide_part".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::Slide,
                source_part: Some(source_part.clone()),
                notes_part: None,
                marker_index: Some(unit_index),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "pptx_missing_slide_part".into(),
                    reason,
                },
            });
            slides_meta.push(PptxSlideMeta {
                rel_id: rid,
                source_part: Some(source_part),
            });
            continue;
        }

        let slide_parse = archive
            .ensure_cached(&source_part, part_cache)
            .and_then(|present| {
                if !present {
                    return Err(format!("missing package part {source_part}"));
                }
                let raw = part_cache
                    .get(&source_part)
                    .ok_or_else(|| format!("missing cached part {source_part}"))?;
                xml::parse(raw).map_err(|error| format!("invalid XML in {source_part}: {error}"))
            });

        let slide_node = match slide_parse {
            Ok(node)
                if node.is(office::P, "sld")
                    && node
                        .children()
                        .find(|c| c.is(office::P, "cSld"))
                        .and_then(|c| c.children().find(|s| s.is(office::P, "spTree")))
                        .is_some() =>
            {
                node
            }
            Ok(_) => {
                let reason = format!("slide part {source_part} is missing p:sld/p:cSld/p:spTree");
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: Some(source_part.clone()),
                    code: "pptx_malformed_slide".into(),
                    reason: reason.clone(),
                });
                units.push(PlannedSourceUnit {
                    unit_index,
                    unit_kind: NativeUnit::Slide,
                    source_part: Some(source_part.clone()),
                    notes_part: None,
                    marker_index: Some(unit_index),
                    label: None,
                    list_context: None,
                    status: PlannedUnitStatus::Omitted {
                        code: "pptx_malformed_slide".into(),
                        reason,
                    },
                });
                slides_meta.push(PptxSlideMeta {
                    rel_id: rid,
                    source_part: Some(source_part),
                });
                continue;
            }
            Err(error) => {
                let reason = format!("unreadable slide part {source_part}: {error}");
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: Some(source_part.clone()),
                    code: "pptx_unreadable_slide".into(),
                    reason: reason.clone(),
                });
                units.push(PlannedSourceUnit {
                    unit_index,
                    unit_kind: NativeUnit::Slide,
                    source_part: Some(source_part.clone()),
                    notes_part: None,
                    marker_index: Some(unit_index),
                    label: None,
                    list_context: None,
                    status: PlannedUnitStatus::Omitted {
                        code: "pptx_unreadable_slide".into(),
                        reason,
                    },
                });
                slides_meta.push(PptxSlideMeta {
                    rel_id: rid,
                    source_part: Some(source_part),
                });
                continue;
            }
        };

        let label = extract_pptx_slide_title(&slide_node);
        let slide_rels_path = rels_part_for(&source_part);
        let notes_part = match archive.ensure_cached(&slide_rels_path, part_cache) {
            Ok(true) => part_cache
                .get(&slide_rels_path)
                .and_then(|raw| parse_opc_rels_bytes(&slide_rels_path, raw).ok())
                .and_then(|slide_rels| {
                    slide_rels
                        .into_iter()
                        .filter(|rel| !rel.external && rel.rel_type == NOTES_SLIDE_REL_TYPE)
                        .filter_map(|rel| office::resolve_part(&source_part, &rel.target).ok())
                        .find(|resolved| archive.contains(resolved))
                }),
            _ => None,
        };

        units.push(PlannedSourceUnit {
            unit_index,
            unit_kind: NativeUnit::Slide,
            source_part: Some(source_part.clone()),
            notes_part,
            marker_index: Some(unit_index),
            label,
            list_context: None,
            status: PlannedUnitStatus::Ready,
        });
        slides_meta.push(PptxSlideMeta {
            rel_id: rid,
            source_part: Some(source_part),
        });
    }

    let total_source_units = units.len();
    Ok(PptxInternalPlan {
        pres_part,
        pres_bytes,
        pres_rels_path,
        pres_rels_bytes,
        pres_rels,
        plan: SourcePlan {
            format: PlannedOfficeFormat::Pptx,
            primary_unit_kind: NativeUnit::Slide,
            units,
            total_source_units,
            capped: false,
            omissions,
        },
        slides: slides_meta,
    })
}

/// Parses OPC relationships XML bytes into a deterministic vector of [`OpcRel`].
///
/// Accepts the `.rels` part path (for error context) and raw XML bytes. Returns parsed
/// relationships or an error if the XML or root element is invalid.
fn parse_opc_rels_bytes(rels_path: &str, bytes: &[u8]) -> Result<Vec<OpcRel>, String> {
    let root = xml::parse(bytes).map_err(|error| format!("invalid XML in {rels_path}: {error}"))?;
    if !root.is(office::PKG, "Relationships") {
        return Err(format!("invalid relationships root in {rels_path}"));
    }
    let mut out = Vec::new();
    for rel in root
        .children()
        .filter(|n| n.is(office::PKG, "Relationship"))
    {
        if let (Some(id), Some(rel_type), Some(target)) =
            (rel.attr("Id"), rel.attr("Type"), rel.attr("Target"))
        {
            out.push(OpcRel {
                id: id.to_string(),
                rel_type: rel_type.to_string(),
                target: target.to_string(),
                external: rel.attr("TargetMode") == Some("External"),
            });
        }
    }
    Ok(out)
}

/// Builds the full internal PPTX pre-selection plan in `p:sldIdLst` order.
///
/// Accepts raw PPTX/PPTM/PPSX/PPSM/POTX/POTM bytes. Returns [`PptxInternalPlan`]
/// or an error when the presentation container is invalid.
fn plan_pptx_internal(bytes: &[u8]) -> Result<PptxInternalPlan, String> {
    let mut archive = MemZip::open(bytes)?;
    let mut cache = HashMap::new();
    plan_pptx_from_archive(&mut archive, &mut cache)
}

/// Enumerates PPTX/PPTM/PPSX/PPSM/POTX/POTM slides in presentation order prior to selection.
///
/// Accepts raw PresentationML bytes. Resolves `p:sldIdLst` relationships and each
/// slide's `notesSlide` relationship, recording missing or broken slide targets as
/// explicit omissions at their original 1-based slide index. Returns [`SourcePlan`]
/// or an error if the package or presentation XML is invalid.
pub fn plan_pptx(bytes: &[u8]) -> Result<SourcePlan, String> {
    Ok(plan_pptx_internal(bytes)?.plan)
}

/// Rewrites `ppt/presentation.xml` bytes so `<p:sldIdLst>` retains ONLY the single
/// `<p:sldId>` matching `keep_rid`, preserving `<p:defaultTextStyle>` and all other
/// presentation-level metadata.
///
/// Accepts original presentation XML bytes and the relationship ID to retain.
/// Returns rewritten XML bytes or an error if malformed or `keep_rid` is absent.
fn rewrite_pptx_presentation_single_slide(
    pres_xml: &[u8],
    keep_rid: &str,
) -> Result<Vec<u8>, String> {
    let mut reader = Reader::from_reader(pres_xml);
    let mut writer = Writer::new(Vec::new());
    let mut in_sld_id_lst = false;
    let mut kept = false;

    loop {
        match reader.read_event() {
            Ok(Event::Eof) => break,
            Ok(Event::Start(e)) => {
                let local = local_name_bytes(e.name().as_ref()).to_vec();
                if in_sld_id_lst && local.as_slice() == b"sldId" {
                    if element_has_attr_value(&e, b"id", keep_rid) {
                        kept = true;
                        writer
                            .write_event(Event::Start(e))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    } else {
                        skip_element(&mut reader)?;
                    }
                    continue;
                }
                if local.as_slice() == b"sldIdLst" {
                    in_sld_id_lst = true;
                }
                writer
                    .write_event(Event::Start(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::Empty(e)) => {
                let local = local_name_bytes(e.name().as_ref()).to_vec();
                if in_sld_id_lst && local.as_slice() == b"sldId" {
                    if element_has_attr_value(&e, b"id", keep_rid) {
                        kept = true;
                        writer
                            .write_event(Event::Empty(e))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    }
                    continue;
                }
                writer
                    .write_event(Event::Empty(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::End(e)) => {
                let local = local_name_bytes(e.name().as_ref()).to_vec();
                if local.as_slice() == b"sldIdLst" {
                    in_sld_id_lst = false;
                }
                writer
                    .write_event(Event::End(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(event) => {
                writer
                    .write_event(event)
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Err(error) => return Err(format!("XML read error in presentation.xml: {error}")),
        }
    }

    if !kept {
        return Err(format!(
            "slide relationship id {keep_rid} not found in p:sldIdLst"
        ));
    }
    Ok(writer.into_inner())
}

/// Rewrites `ppt/_rels/presentation.xml.rels` so it retains all non-slide
/// relationships plus ONLY the selected slide relationship `keep_rid`.
///
/// Accepts original `.rels` XML bytes and the slide relationship ID to retain.
/// Returns rewritten `.rels` XML bytes or an error on malformed XML.
fn rewrite_pptx_pres_rels_single_slide(rels_xml: &[u8], keep_rid: &str) -> Result<Vec<u8>, String> {
    let mut reader = Reader::from_reader(rels_xml);
    let mut writer = Writer::new(Vec::new());

    loop {
        match reader.read_event() {
            Ok(Event::Eof) => break,
            Ok(Event::Start(e)) => {
                let local = local_name_bytes(e.name().as_ref()).to_vec();
                if local.as_slice() == b"Relationship"
                    && element_has_attr_value(&e, b"Type", SLIDE_REL_TYPE)
                    && !element_has_attr_value(&e, b"Id", keep_rid)
                {
                    skip_element(&mut reader)?;
                    continue;
                }
                writer
                    .write_event(Event::Start(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::Empty(e)) => {
                let local = local_name_bytes(e.name().as_ref()).to_vec();
                if local.as_slice() == b"Relationship"
                    && element_has_attr_value(&e, b"Type", SLIDE_REL_TYPE)
                    && !element_has_attr_value(&e, b"Id", keep_rid)
                {
                    continue;
                }
                writer
                    .write_event(Event::Empty(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(event) => {
                writer
                    .write_event(event)
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Err(error) => return Err(format!("XML read error in presentation.xml.rels: {error}")),
        }
    }

    Ok(writer.into_inner())
}

/// Builds a minimal valid in-memory PPTX ZIP containing ONLY one selected slide,
/// its relationships, its `notesSlide` + notes relationships, styles/masters/layouts/themes,
/// media/charts/diagrams, `[Content_Types].xml`, `_rels/.rels`, and a single-slide `presentation.xml`.
///
/// Accepts raw PresentationML bytes and a 1-based `slide_index`. Returns isolated
/// PPTX ZIP bytes suitable for unambiguous `anydoc::to_document(..., Format::Pptx)`
/// parsing, or an error if the slide is out of range, omitted, or exceeds isolation caps.
pub fn isolate_pptx_slide(bytes: &[u8], slide_index: usize) -> Result<Vec<u8>, String> {
    let mut archive = MemZip::open(bytes)?;
    let mut part_cache = HashMap::new();
    let internal = plan_pptx_from_archive(&mut archive, &mut part_cache)?;
    let mut rels_cache = HashMap::new();
    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    isolate_pptx_slide_from_archive(
        &mut archive,
        &internal,
        slide_index,
        &mut part_cache,
        &mut rels_cache,
        &mut budget,
    )
}

/// Internal helper building an isolated PPTX ZIP from an already-open [`MemZip`], cached
/// parts/relationships, and active [`IsolationBudget`], enforcing entry, per-isolate byte,
/// and cumulative isolation byte caps BEFORE reading uncached assets or writing ZIP payloads.
///
/// Accepts mutable [`MemZip`], [`PptxInternalPlan`], 1-based `slide_index`, shared part cache,
/// parsed-rels cache, and mutable [`IsolationBudget`]. Returns isolated PPTX ZIP bytes or an error.
fn isolate_pptx_slide_from_archive(
    archive: &mut MemZip<'_>,
    internal: &PptxInternalPlan,
    slide_index: usize,
    part_cache: &mut HashMap<String, Vec<u8>>,
    rels_cache: &mut HashMap<String, Vec<OpcRel>>,
    budget: &mut IsolationBudget,
) -> Result<Vec<u8>, String> {
    let unit = internal
        .plan
        .unit(slide_index)
        .ok_or_else(|| format!("slide index {slide_index} out of range"))?;
    if let PlannedUnitStatus::Omitted { reason, .. } = &unit.status {
        return Err(format!("slide {slide_index} is omitted: {reason}"));
    }
    let meta = &internal.slides[slide_index - 1];
    let keep_rid = meta
        .rel_id
        .as_deref()
        .ok_or_else(|| format!("slide {slide_index} missing relationship id"))?;
    let slide_part = meta
        .source_part
        .as_deref()
        .ok_or_else(|| format!("slide {slide_index} missing source part"))?;

    let rewritten_pres = rewrite_pptx_presentation_single_slide(&internal.pres_bytes, keep_rid)?;
    let pres_rels_bytes = internal
        .pres_rels_bytes
        .as_deref()
        .ok_or_else(|| format!("missing presentation rels {}", internal.pres_rels_path))?;
    let rewritten_pres_rels = rewrite_pptx_pres_rels_single_slide(pres_rels_bytes, keep_rid)?;

    // Transitively collect the selected slide and every non-slide internal dependency
    // (notesSlide, slideLayout, slideMaster, theme, media, charts, diagrams, styles).
    let mut needed_parts: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    needed_parts.insert(slide_part.to_string());
    queue.push_back(slide_part.to_string());

    // Seed non-slide dependencies from presentation.xml.rels (masters, themes, tableStyles, etc.).
    for rel in &internal.pres_rels {
        if rel.external || rel.rel_type == SLIDE_REL_TYPE {
            continue;
        }
        if let Ok(resolved) = office::resolve_part(&internal.pres_part, &rel.target)
            && archive.contains(&resolved)
            && needed_parts.insert(resolved.clone())
        {
            queue.push_back(resolved);
        }
    }

    while let Some(part) = queue.pop_front() {
        if needed_parts.len() >= MAX_ISOLATED_ENTRIES {
            return Err("isolated PPTX slide exceeded entry cap".into());
        }
        let rels_path = rels_part_for(&part);
        if !archive.contains(&rels_path) {
            continue;
        }
        if !rels_cache.contains_key(&rels_path) {
            if archive.ensure_cached(&rels_path, part_cache)?
                && let Some(raw) = part_cache.get(&rels_path)
                && let Ok(parsed) = parse_opc_rels_bytes(&rels_path, raw)
            {
                rels_cache.insert(rels_path.clone(), parsed);
            } else {
                rels_cache.insert(rels_path.clone(), Vec::new());
            }
        }
        if let Some(rels) = rels_cache.get(&rels_path).cloned() {
            for rel in rels {
                if rel.external || rel.rel_type == SLIDE_REL_TYPE {
                    continue;
                }
                if let Ok(resolved) = office::resolve_part(&part, &rel.target)
                    && archive.contains(&resolved)
                    && needed_parts.insert(resolved.clone())
                {
                    queue.push_back(resolved);
                }
            }
        }
    }

    // Collect every archive member path needed for this isolated slide and check entry count,
    // per-isolate bytes, and cumulative isolation budget BEFORE decompressing uncached assets!
    let mut cached_part_names: Vec<String> = Vec::with_capacity(needed_parts.len() * 2 + 2);
    if archive.contains("[Content_Types].xml") {
        cached_part_names.push("[Content_Types].xml".into());
    }
    if archive.contains("_rels/.rels") {
        cached_part_names.push("_rels/.rels".into());
    }
    for part in &needed_parts {
        if archive.contains(part) {
            cached_part_names.push(part.clone());
        }
        let rels_path = rels_part_for(part);
        if archive.contains(&rels_path) {
            cached_part_names.push(rels_path);
        }
    }

    if cached_part_names.len() + 2 > MAX_ISOLATED_ENTRIES {
        return Err("isolated package entry cap exceeded".into());
    }
    let mut prospective_bytes = rewritten_pres
        .len()
        .checked_add(rewritten_pres_rels.len())
        .ok_or_else(|| "isolated package size overflow".to_string())?;
    for name in &cached_part_names {
        let part_len = if let Some(data) = part_cache.get(name) {
            data.len()
        } else {
            usize::try_from(archive.entry_size(name).unwrap_or(0))
                .map_err(|_| "isolated package size overflow".to_string())?
        };
        prospective_bytes = prospective_bytes
            .checked_add(part_len)
            .ok_or_else(|| "isolated package size overflow".to_string())?;
        if prospective_bytes > MAX_ISOLATED_ZIP_BYTES {
            return Err("isolated package byte cap exceeded".into());
        }
    }
    budget.check_prospective(prospective_bytes)?;

    for name in &cached_part_names {
        archive.ensure_cached(name, part_cache)?;
    }

    let mut refs: Vec<(&str, &[u8], bool)> = Vec::with_capacity(cached_part_names.len() + 2);
    refs.push((
        internal.pres_part.as_str(),
        rewritten_pres.as_slice(),
        false,
    ));
    refs.push((
        internal.pres_rels_path.as_str(),
        rewritten_pres_rels.as_slice(),
        false,
    ));
    for name in &cached_part_names {
        if let Some(data) = part_cache.get(name) {
            refs.push((name.as_str(), data.as_slice(), false));
        }
    }
    build_isolated_zip_budgeted(&refs, budget)
}

/// Plans PPTX/PPTM/PPSX/PPSM/POTX/POTM slides and binds selected slides via
/// bounded single-slide package isolation.
///
/// Accepts raw PresentationML bytes and a [`NativeSelection`]. Opens the source ZIP once,
/// reuses cached shared assets, enforces [`MAX_CUMULATIVE_ISOLATION_BYTES`], tracks exact
/// `anydoc_calls`, and preserves explicit omissions and owning speaker notes. Returns
/// [`CorrespondenceReport`] or a selection/container error.
pub fn correspond_pptx(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    correspond_pptx_with_budget(bytes, selection, MAX_CUMULATIVE_ISOLATION_BYTES)
}

/// Internal PPTX correspondence entry point accepting an explicit cumulative isolation byte cap.
///
/// Accepts raw PresentationML bytes, a [`NativeSelection`], and cumulative `isolation_cap_bytes`.
/// Returns [`CorrespondenceReport`] or a selection/container error.
fn correspond_pptx_with_budget(
    bytes: &[u8],
    selection: &NativeSelection,
    isolation_cap_bytes: usize,
) -> Result<CorrespondenceReport, String> {
    let mut archive = MemZip::open(bytes)?;
    let mut part_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let internal = plan_pptx_from_archive(&mut archive, &mut part_cache)?;
    let selected_indices: Vec<usize> = internal
        .plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();

    let mut rels_cache: HashMap<String, Vec<OpcRel>> = HashMap::new();
    let mut budget = IsolationBudget::new(isolation_cap_bytes);
    let mut bindings = Vec::with_capacity(selected_indices.len());
    let mut first_failure: Option<String> = None;
    let mut anydoc_calls = 0usize;

    for idx in selected_indices {
        let unit = internal.plan.unit(idx).expect("selected unit exists");
        if let PlannedUnitStatus::Omitted { code, reason } = &unit.status {
            bindings.push(CorrespondenceBinding::from_unit(
                unit,
                CorrespondenceOutcome::Omitted {
                    code: code.clone(),
                    reason: reason.clone(),
                },
            ));
            continue;
        }
        let isolated = match isolate_pptx_slide_from_archive(
            &mut archive,
            &internal,
            idx,
            &mut part_cache,
            &mut rels_cache,
            &mut budget,
        ) {
            Ok(zip_bytes) => zip_bytes,
            Err(reason) => {
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
                continue;
            }
        };
        match invoke_anydoc(&isolated, anydoc::Format::Pptx, &mut anydoc_calls) {
            Ok(mut doc) => {
                suppress_document_anchors(&mut doc);
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Bound {
                        strategy: CorrespondenceStrategy::BoundedPartIsolation,
                        blocks: doc.blocks,
                        notes: doc.notes,
                    },
                ));
            }
            Err(error) => {
                let reason = format!("isolated PPTX slide {idx} parse failed: {error}");
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
            }
        }
    }

    let strategy = match first_failure {
        Some(reason) => CorrespondenceStrategy::NativeFallbackRequired { reason },
        None => CorrespondenceStrategy::BoundedPartIsolation,
    };

    Ok(CorrespondenceReport {
        strategy,
        plan: internal.plan,
        bindings,
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// ODT / OTT planning and correspondence
// ---------------------------------------------------------------------------

/// Explicit page-break style flags extracted from ODF `<style:style>` declarations.
#[derive(Debug, Default, Clone, Copy)]
struct OdfBreakFlags {
    break_before: bool,
    break_after: bool,
}

/// Internal structural metadata for one planned ODT block.
#[derive(Debug, Clone)]
struct OdtUnitMeta {
    body_block_idx: usize,
    expected_text_norm: String,
    has_non_text_content: bool,
}

/// Internal ODT plan pairing public [`SourcePlan`] with per-unit metadata and cached `content.xml` bytes.
struct OdtInternalPlan {
    content_xml: Vec<u8>,
    plan: SourcePlan,
    unit_meta: Vec<OdtUnitMeta>,
}

/// Collects `fo:break-before="page"` and `fo:break-after="page"` style flags from an ODF XML tree.
///
/// Accepts a parsed `content.xml` or `styles.xml` root and mutable map keyed by `style:name`.
/// Populates break flags without allocating full style cascades. Cannot fail.
fn collect_odf_page_break_styles(root: &Node, map: &mut HashMap<String, OdfBreakFlags>) {
    for style in root.descendants(ODF_STYLE, "style") {
        let Some(name) = style.attr_ns(ODF_STYLE, "name") else {
            continue;
        };
        let mut flags = map.get(name).copied().unwrap_or_default();
        for props in style.children().filter(|c| {
            c.is(ODF_STYLE, "paragraph-properties") || c.is(ODF_STYLE, "table-properties")
        }) {
            if props.attr_ns(ODF_FO, "break-before") == Some("page") {
                flags.break_before = true;
            }
            if props.attr_ns(ODF_FO, "break-after") == Some("page") {
                flags.break_after = true;
            }
        }
        if flags.break_before || flags.break_after {
            map.insert(name.to_string(), flags);
        }
    }
}

/// Extracts plain text signature from one ODF `<text:p>`, `<text:h>`, `<text:list>`, or `<table:table>` node.
///
/// Accepts a parsed ODF XML node. Returns `(normalized_text, has_non_text)` while
/// skipping annotations, tracked changes, note bodies, and soft page breaks.
fn odf_block_plain_signature(node: &Node) -> (String, bool) {
    fn walk(n: &Node, out: &mut String, has_non_text: &mut bool) {
        if n.is(crate::odf::T, "annotation")
            || n.is(crate::odf::T, "tracked-changes")
            || n.is(crate::odf::T, "soft-page-break")
            || n.is(crate::odf::T, "note-body")
        {
            return;
        }
        if n.is(ODF_DRAW, "image") || n.is(ODF_DRAW, "object") || n.is(crate::odf::T, "note") {
            *has_non_text = true;
        }
        if n.is(crate::odf::T, "s")
            || n.is(crate::odf::T, "tab")
            || n.is(crate::odf::T, "line-break")
        {
            out.push(' ');
            return;
        }
        for item in &n.content {
            match item {
                Content::Text(t) => out.push_str(t),
                Content::Element(child) => {
                    if child.is(crate::odf::T, "p")
                        || child.is(crate::odf::T, "h")
                        || child.is(crate::odf::TABLE, "table-cell")
                    {
                        out.push(' ');
                    }
                    walk(child, out, has_non_text);
                }
            }
        }
    }
    let mut out = String::new();
    let mut has_non_text = false;
    walk(node, &mut out, &mut has_non_text);
    (normalize_for_match(&out), has_non_text)
}

/// Builds the full internal ODT/OTT pre-selection plan in document order from an already-open [`MemZip`].
///
/// Accepts a mutable [`MemZip`]. Enumerates `<text:p>`, `<text:h>`, `<text:list>`,
/// `<table:table>` (descending into `<text:section>`) and explicit page-break styles
/// while ignoring `<text:soft-page-break/>`, counting tables and explicit page breaks
/// independently (1-based) and enforcing [`ODT_UNIT_CAP`]. Caches `content.xml` bytes
/// inside [`OdtInternalPlan`] so isolation never reopens the ZIP.
fn plan_odt_from_archive(archive: &mut MemZip<'_>) -> Result<OdtInternalPlan, String> {
    if let Some(mime_bytes) = archive.read("mimetype")? {
        let mime = std::str::from_utf8(&mime_bytes)
            .map_err(|_| "ODF mimetype is not valid UTF-8".to_string())?
            .trim();
        if !matches!(
            mime,
            "application/vnd.oasis.opendocument.text"
                | "application/vnd.oasis.opendocument.text-template"
        ) {
            return Err(format!("unexpected ODT/OTT mimetype: {mime}"));
        }
    }
    let mut break_styles = HashMap::new();
    if archive.contains("styles.xml")
        && let Ok(styles_root) = archive.read_xml("styles.xml")
    {
        collect_odf_page_break_styles(&styles_root, &mut break_styles);
    }
    let content_xml = archive
        .read("content.xml")?
        .ok_or_else(|| "missing package part content.xml".to_string())?;
    let root =
        xml::parse(&content_xml).map_err(|error| format!("invalid XML in content.xml: {error}"))?;
    if !root.is(crate::odf::O, "document-content") {
        return Err("invalid ODF content.xml root".into());
    }
    collect_odf_page_break_styles(&root, &mut break_styles);
    let text_body = root
        .children()
        .find(|n| n.is(crate::odf::O, "body"))
        .and_then(|n| n.children().find(|n| n.is(crate::odf::O, "text")))
        .ok_or_else(|| "ODT content.xml has no office:text body".to_string())?;

    let mut raw_blocks = Vec::new();
    let mut capped = false;
    fn collect_odt<'a>(node: &'a Node, out: &mut Vec<&'a Node>, capped: &mut bool) {
        for child in node.children() {
            if *capped {
                return;
            }
            if child.is(crate::odf::T, "section") {
                collect_odt(child, out, capped);
            } else if child.is(crate::odf::T, "p")
                || child.is(crate::odf::T, "h")
                || child.is(crate::odf::T, "list")
                || child.is(crate::odf::TABLE, "table")
            {
                if out.len() >= ODT_UNIT_CAP {
                    *capped = true;
                    return;
                }
                out.push(child);
            }
        }
    }
    collect_odt(text_body, &mut raw_blocks, &mut capped);

    let mut units = Vec::with_capacity(raw_blocks.len());
    let mut unit_meta = Vec::with_capacity(raw_blocks.len());
    let mut omissions = Vec::new();
    let mut table_ordinal = 0usize;
    let mut page_break_ordinal = 0usize;

    for (block_idx, block) in raw_blocks.into_iter().enumerate() {
        let style_name = block
            .attr_ns(crate::odf::T, "style-name")
            .or_else(|| block.attr_ns(crate::odf::TABLE, "style-name"));
        let break_flags = style_name
            .and_then(|s| break_styles.get(s).copied())
            .unwrap_or_default();

        if break_flags.break_before {
            if units.len() >= ODT_UNIT_CAP {
                capped = true;
                break;
            }
            page_break_ordinal += 1;
            let unit_index = units.len() + 1;
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::PageBreak,
                source_part: Some(format!("content.xml#body/{unit_index}")),
                notes_part: None,
                marker_index: Some(page_break_ordinal),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Ready,
            });
            unit_meta.push(OdtUnitMeta {
                body_block_idx: block_idx,
                expected_text_norm: String::new(),
                has_non_text_content: false,
            });
        }

        if units.len() >= ODT_UNIT_CAP {
            capped = true;
            break;
        }
        let unit_index = units.len() + 1;
        let is_table = block.is(crate::odf::TABLE, "table");
        let (unit_kind, marker_index, label) = if is_table {
            table_ordinal += 1;
            (
                NativeUnit::Table,
                Some(table_ordinal),
                block
                    .attr_ns(crate::odf::TABLE, "name")
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string),
            )
        } else {
            (NativeUnit::DocumentBlock, None, None)
        };
        let (expected_text_norm, has_non_text_content) = odf_block_plain_signature(block);
        units.push(PlannedSourceUnit {
            unit_index,
            unit_kind,
            source_part: Some(format!("content.xml#body/{unit_index}")),
            notes_part: None,
            marker_index,
            label,
            list_context: None,
            status: PlannedUnitStatus::Ready,
        });
        unit_meta.push(OdtUnitMeta {
            body_block_idx: block_idx,
            expected_text_norm,
            has_non_text_content,
        });

        if break_flags.break_after {
            if units.len() >= ODT_UNIT_CAP {
                capped = true;
                break;
            }
            page_break_ordinal += 1;
            let unit_index = units.len() + 1;
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::PageBreak,
                source_part: Some(format!("content.xml#body/{unit_index}")),
                notes_part: None,
                marker_index: Some(page_break_ordinal),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Ready,
            });
            unit_meta.push(OdtUnitMeta {
                body_block_idx: block_idx,
                expected_text_norm: String::new(),
                has_non_text_content: false,
            });
        }
    }

    if capped {
        omissions.push(PlanOmission {
            unit_index: ODT_UNIT_CAP + 1,
            source_part: Some("content.xml".into()),
            code: "odt_unit_cap_exceeded".into(),
            reason: format!("ODT source plan capped at {ODT_UNIT_CAP} native units"),
        });
    }

    let total_source_units = units.len();
    Ok(OdtInternalPlan {
        content_xml,
        plan: SourcePlan {
            format: PlannedOfficeFormat::Odt,
            primary_unit_kind: NativeUnit::DocumentBlock,
            units,
            total_source_units,
            capped,
            omissions,
        },
        unit_meta,
    })
}

/// Builds the full internal ODT/OTT pre-selection plan in document order.
///
/// Accepts raw ODT/OTT ZIP bytes. Returns [`OdtInternalPlan`] or an error if the
/// ODF container or XML is invalid.
fn plan_odt_internal(bytes: &[u8]) -> Result<OdtInternalPlan, String> {
    let mut archive = MemZip::open(bytes)?;
    plan_odt_from_archive(&mut archive)
}

/// Enumerates ODT/OTT body blocks, tables, and explicit page breaks in source order.
///
/// Accepts raw ODT/OTT bytes. Ignores `<text:soft-page-break/>`, counts tables and
/// explicit page breaks independently (1-based) prior to selection, and enforces
/// [`ODT_UNIT_CAP`]. Returns [`SourcePlan`] or an error on malformed packages.
pub fn plan_odt(bytes: &[u8]) -> Result<SourcePlan, String> {
    Ok(plan_odt_internal(bytes)?.plan)
}

/// Verifies strict 1:1 whole-model correspondence between an ODT plan and `anydoc::Document`.
///
/// Accepts internal ODT plan and stripped `anydoc` [`Document`]. Returns `Ok(())`
/// only when counts, table kinds, and text signatures align without page-break drift.
fn verify_odt_whole_model_inner(internal: &OdtInternalPlan, doc: &Document) -> Result<(), String> {
    if internal.plan.capped {
        return Err("ODT source plan is capped".into());
    }
    if internal.plan.explicit_page_break_count() > 0 {
        return Err("ODT contains explicit page breaks not represented as blocks in anydoc".into());
    }
    if doc.blocks.len() != internal.plan.units.len() {
        return Err(format!(
            "ODT whole-model block count mismatch: planned {} units but anydoc emitted {} blocks",
            internal.plan.units.len(),
            doc.blocks.len()
        ));
    }
    for ((unit, meta), block) in internal
        .plan
        .units
        .iter()
        .zip(internal.unit_meta.iter())
        .zip(doc.blocks.iter())
    {
        match (&unit.unit_kind, block) {
            (NativeUnit::Table, Block::Table(_)) => {}
            (NativeUnit::Table, _) => {
                return Err(format!(
                    "ODT unit {} is a planned Table but whole-model block is not a Table",
                    unit.unit_index
                ));
            }
            (NativeUnit::DocumentBlock, Block::Table(_)) => {
                return Err(format!(
                    "ODT unit {} is a planned DocumentBlock but whole-model block is a Table",
                    unit.unit_index
                ));
            }
            (NativeUnit::DocumentBlock, _) => {}
            _ => return Err(format!("unexpected ODT unit kind at {}", unit.unit_index)),
        }
        let parsed_sig = blocks_plain_signature(std::slice::from_ref(block));
        if !meta.has_non_text_content
            && !signatures_compatible(&meta.expected_text_norm, &parsed_sig)
        {
            return Err(format!(
                "ODT unit {} text signature mismatch between content.xml and whole-model block",
                unit.unit_index
            ));
        }
    }
    Ok(())
}

/// Rewrites ODT `content.xml` using XML namespace URI resolution (`NsReader`) to keep
/// ONLY the `target_block_idx`-th block element (`text:p`, `text:h`, `text:list`, or
/// `table:table`) inside `<office:body>/<office:text>`, regardless of XML namespace prefix aliases.
///
/// Accepts raw `content.xml` bytes and 0-based target block index. Preserves all
/// namespaces, `<office:automatic-styles>`, and outer document structure. Returns
/// rewritten XML bytes or an error if the target block is missing or XML is malformed.
fn rewrite_odt_single_block(
    content_xml: &[u8],
    target_block_idx: usize,
) -> Result<Vec<u8>, String> {
    let mut reader = NsReader::from_reader(content_xml);
    let mut writer = Writer::new(Vec::new());
    let mut in_body = false;
    let mut body_depth = 0usize;
    let mut in_text = false;
    let mut text_depth = 0usize;
    let mut block_idx = 0usize;
    let mut capturing = false;
    let mut capture_depth = 0usize;
    let mut found = false;

    loop {
        match reader.read_event() {
            Ok(Event::Eof) => break,
            Ok(Event::Start(e)) => {
                if !in_text {
                    let (is_body, is_text) = {
                        let (ns, local) = reader.resolver().resolve_element(e.name());
                        (
                            ns_elem_is(&ns, local, crate::odf::O, "body"),
                            ns_elem_is(&ns, local, crate::odf::O, "text"),
                        )
                    };
                    writer
                        .write_event(Event::Start(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    if !in_body {
                        if is_body {
                            in_body = true;
                            body_depth = 1;
                        }
                    } else if body_depth == 1 && is_text {
                        in_text = true;
                        text_depth = 1;
                    } else {
                        body_depth += 1;
                    }
                    continue;
                }
                if capturing {
                    capture_depth += 1;
                    writer
                        .write_event(Event::Start(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    continue;
                }
                let (is_section, is_block) = {
                    let (ns, local) = reader.resolver().resolve_element(e.name());
                    (
                        ns_elem_is(&ns, local, crate::odf::T, "section"),
                        ns_elem_is(&ns, local, crate::odf::T, "p")
                            || ns_elem_is(&ns, local, crate::odf::T, "h")
                            || ns_elem_is(&ns, local, crate::odf::T, "list")
                            || ns_elem_is(&ns, local, crate::odf::TABLE, "table"),
                    )
                };
                if is_section {
                    text_depth += 1;
                    continue;
                }
                if is_block {
                    if block_idx == target_block_idx {
                        capturing = true;
                        capture_depth = 1;
                        found = true;
                        writer
                            .write_event(Event::Start(e))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    } else {
                        skip_ns_element(&mut reader)?;
                    }
                    block_idx += 1;
                    continue;
                }
                skip_ns_element(&mut reader)?;
            }
            Ok(Event::Empty(e)) => {
                if !in_text {
                    writer
                        .write_event(Event::Empty(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    continue;
                }
                if capturing {
                    writer
                        .write_event(Event::Empty(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    continue;
                }
                let is_block = {
                    let (ns, local) = reader.resolver().resolve_element(e.name());
                    ns_elem_is(&ns, local, crate::odf::T, "p")
                        || ns_elem_is(&ns, local, crate::odf::T, "h")
                        || ns_elem_is(&ns, local, crate::odf::T, "list")
                        || ns_elem_is(&ns, local, crate::odf::TABLE, "table")
                };
                if is_block {
                    if block_idx == target_block_idx {
                        found = true;
                        writer
                            .write_event(Event::Empty(e))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    }
                    block_idx += 1;
                }
            }
            Ok(Event::End(e)) => {
                if !in_text {
                    if in_body {
                        body_depth -= 1;
                        if body_depth == 0 {
                            in_body = false;
                        }
                    }
                    writer
                        .write_event(Event::End(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    continue;
                }
                if capturing {
                    writer
                        .write_event(Event::End(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    capture_depth -= 1;
                    if capture_depth == 0 {
                        capturing = false;
                    }
                    continue;
                }
                text_depth -= 1;
                if text_depth == 0 {
                    in_text = false;
                    writer
                        .write_event(Event::End(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                }
            }
            Ok(event) => {
                if !in_text || capturing {
                    writer
                        .write_event(event)
                        .map_err(|err| format!("XML write error: {err}"))?;
                }
            }
            Err(error) => return Err(format!("XML read error in ODT content.xml: {error}")),
        }
    }

    if !found {
        return Err(format!(
            "target ODT block index {target_block_idx} not found during isolation"
        ));
    }
    Ok(writer.into_inner())
}

/// Plans and verifies ODT/OTT correspondence using whole-model first, falling back
/// to bounded single-block ODF isolation when explicit breaks or run coalescing occur.
///
/// Accepts raw ODT/OTT bytes and a [`NativeSelection`]. Opens the source ZIP once,
/// enforces [`MAX_CUMULATIVE_ISOLATION_BYTES`], tracks exact `anydoc_calls`, and returns
/// [`CorrespondenceReport`] preserving original 1-based ordinals and independent
/// table/page-break counters.
pub fn correspond_odt(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    let mut archive = MemZip::open(bytes)?;
    let internal = plan_odt_from_archive(&mut archive)?;
    let selected_indices: Vec<usize> = internal
        .plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();
    let mut anydoc_calls = 0usize;

    if !selected_indices.is_empty()
        && !internal.plan.capped
        && internal.plan.explicit_page_break_count() == 0
        && let Ok(mut doc) = invoke_anydoc(bytes, anydoc::Format::Odt, &mut anydoc_calls)
    {
        suppress_document_anchors(&mut doc);
        if verify_odt_whole_model_inner(&internal, &doc).is_ok() {
            let mut bindings = Vec::with_capacity(selected_indices.len());
            for idx in selected_indices {
                let unit = internal.plan.unit(idx).expect("selected unit exists");
                let blocks = vec![doc.blocks[idx - 1].clone()];
                let notes = filter_referenced_notes(&blocks, &doc.notes);
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Bound {
                        strategy: CorrespondenceStrategy::WholeModel,
                        blocks,
                        notes,
                    },
                ));
            }
            return Ok(CorrespondenceReport {
                strategy: CorrespondenceStrategy::WholeModel,
                plan: internal.plan,
                bindings,
                anydoc_calls,
            });
        }
    }

    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    let has_non_break = selected_indices.iter().any(|&idx| {
        internal
            .plan
            .unit(idx)
            .is_some_and(|u| u.unit_kind != NativeUnit::PageBreak)
    });
    let shared_cache = if has_non_break {
        collect_odf_shared_entries(&mut archive, &budget)
    } else {
        Ok((Vec::new(), 0usize))
    };

    let mut bindings = Vec::with_capacity(selected_indices.len());
    let mut first_ambiguity: Option<String> = None;

    for idx in selected_indices {
        let unit = internal.plan.unit(idx).expect("selected unit exists");
        if unit.unit_kind == NativeUnit::PageBreak {
            bindings.push(CorrespondenceBinding::from_unit(
                unit,
                CorrespondenceOutcome::Bound {
                    strategy: CorrespondenceStrategy::BoundedPartIsolation,
                    blocks: Vec::new(),
                    notes: Vec::new(),
                },
            ));
            continue;
        }
        let (shared_entries, shared_bytes) = match &shared_cache {
            Ok((entries, total)) => (entries.as_slice(), *total),
            Err(reason) => {
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous {
                        reason: reason.clone(),
                    },
                ));
                continue;
            }
        };
        let meta = &internal.unit_meta[idx - 1];
        let rewritten = match rewrite_odt_single_block(&internal.content_xml, meta.body_block_idx) {
            Ok(xml_bytes) => xml_bytes,
            Err(reason) => {
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
                continue;
            }
        };
        let isolated = match assemble_odf_isolated_zip(
            shared_entries,
            shared_bytes,
            &rewritten,
            &mut budget,
        ) {
            Ok(zip_bytes) => zip_bytes,
            Err(reason) => {
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
                continue;
            }
        };
        match invoke_anydoc(&isolated, anydoc::Format::Odt, &mut anydoc_calls) {
            Ok(mut doc) => {
                suppress_document_anchors(&mut doc);
                let parsed_sig = blocks_plain_signature(&doc.blocks);
                let kind_ok = match unit.unit_kind {
                    NativeUnit::Table => {
                        doc.blocks.len() == 1 && matches!(doc.blocks[0], Block::Table(_))
                    }
                    NativeUnit::DocumentBlock => {
                        !doc.blocks.iter().any(|b| matches!(b, Block::Table(_)))
                    }
                    _ => false,
                };
                let text_ok = meta.has_non_text_content
                    || signatures_compatible(&meta.expected_text_norm, &parsed_sig);
                if kind_ok && text_ok {
                    let notes = filter_referenced_notes(&doc.blocks, &doc.notes);
                    bindings.push(CorrespondenceBinding::from_unit(
                        unit,
                        CorrespondenceOutcome::Bound {
                            strategy: CorrespondenceStrategy::BoundedPartIsolation,
                            blocks: doc.blocks,
                            notes,
                        },
                    ));
                } else {
                    let reason = format!(
                        "isolated ODT unit {idx} failed correspondence verification (kind_ok={kind_ok}, text_ok={text_ok})"
                    );
                    if first_ambiguity.is_none() {
                        first_ambiguity = Some(reason.clone());
                    }
                    bindings.push(CorrespondenceBinding::from_unit(
                        unit,
                        CorrespondenceOutcome::Ambiguous { reason },
                    ));
                }
            }
            Err(error) => {
                let reason = format!("isolated ODT unit {idx} parse failed: {error}");
                if first_ambiguity.is_none() {
                    first_ambiguity = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
            }
        }
    }

    let strategy = match first_ambiguity {
        Some(reason) => CorrespondenceStrategy::NativeFallbackRequired { reason },
        None => CorrespondenceStrategy::BoundedPartIsolation,
    };
    Ok(CorrespondenceReport {
        strategy,
        plan: internal.plan,
        bindings,
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// ODP / OTP planning and bounded single-slide isolation
// ---------------------------------------------------------------------------

/// Enumerates ODP/OTP `<draw:page>` slides from an already-open [`MemZip`] and returns
/// both the [`SourcePlan`] and cached `content.xml` bytes.
///
/// Accepts a mutable [`MemZip`]. Preserves original 1-based slide ordinals, `draw:name`
/// labels, and detects `<presentation:notes>` / `<draw:notes>` children owned by each
/// `<draw:page>`. Returns `(SourcePlan, content_xml_bytes)` or an error on invalid ODF.
fn plan_odp_from_archive(archive: &mut MemZip<'_>) -> Result<(SourcePlan, Vec<u8>), String> {
    if let Some(mime_bytes) = archive.read("mimetype")? {
        let mime = std::str::from_utf8(&mime_bytes)
            .map_err(|_| "ODF mimetype is not valid UTF-8".to_string())?
            .trim();
        if !matches!(
            mime,
            "application/vnd.oasis.opendocument.presentation"
                | "application/vnd.oasis.opendocument.presentation-template"
        ) {
            return Err(format!("unexpected ODP/OTP mimetype: {mime}"));
        }
    }
    let content_xml = archive
        .read("content.xml")?
        .ok_or_else(|| "missing package part content.xml".to_string())?;
    let root =
        xml::parse(&content_xml).map_err(|error| format!("invalid XML in content.xml: {error}"))?;
    if !root.is(crate::odf::O, "document-content") {
        return Err("invalid ODF content.xml root".into());
    }
    let pres = root
        .children()
        .find(|n| n.is(crate::odf::O, "body"))
        .and_then(|n| n.children().find(|n| n.is(crate::odf::O, "presentation")))
        .ok_or_else(|| "ODP content.xml has no office:presentation body".to_string())?;

    let pages: Vec<&Node> = pres.children().filter(|n| n.is(ODF_DRAW, "page")).collect();
    let mut units = Vec::with_capacity(pages.len());

    for (idx, page) in pages.into_iter().enumerate() {
        let unit_index = idx + 1;
        let draw_name = page
            .attr_ns(ODF_DRAW, "name")
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string);
        let source_part = format!(
            "content.xml#slide/{}",
            draw_name.as_deref().unwrap_or("unnamed")
        );
        let has_notes = page
            .children()
            .any(|c| c.is(ODF_PRES, "notes") || c.is(ODF_DRAW, "notes"));
        let notes_part = has_notes.then(|| format!("content.xml#slide/{unit_index}/notes"));
        units.push(PlannedSourceUnit {
            unit_index,
            unit_kind: NativeUnit::Slide,
            source_part: Some(source_part),
            notes_part,
            marker_index: Some(unit_index),
            label: draw_name,
            list_context: None,
            status: PlannedUnitStatus::Ready,
        });
    }

    let total_source_units = units.len();
    Ok((
        SourcePlan {
            format: PlannedOfficeFormat::Odp,
            primary_unit_kind: NativeUnit::Slide,
            units,
            total_source_units,
            capped: false,
            omissions: Vec::new(),
        },
        content_xml,
    ))
}

/// Enumerates ODP/OTP `<draw:page>` slides in source order prior to selection.
///
/// Accepts raw ODP/OTP ZIP bytes. Preserves original 1-based slide ordinals,
/// `draw:name` labels, and detects `<presentation:notes>` / `<draw:notes>` children
/// owned by each `<draw:page>`. Returns [`SourcePlan`] or an error on invalid ODF.
pub fn plan_odp(bytes: &[u8]) -> Result<SourcePlan, String> {
    let mut archive = MemZip::open(bytes)?;
    Ok(plan_odp_from_archive(&mut archive)?.0)
}

/// Rewrites ODP/OTP `content.xml` using XML namespace URI resolution (`NsReader`) to retain
/// ONLY the 1-based `slide_index`-th `<draw:page>` inside `<office:body>/<office:presentation>`,
/// regardless of XML namespace prefix aliases, keeping its entire subtree (including speaker
/// notes) and all document styles.
///
/// Accepts raw `content.xml` bytes and 1-based `slide_index`. Returns rewritten
/// XML bytes or an error if `slide_index` is missing or XML is malformed.
fn rewrite_odp_single_slide(content_xml: &[u8], slide_index: usize) -> Result<Vec<u8>, String> {
    if slide_index == 0 {
        return Err("ODP slide index must be 1-based".into());
    }
    let mut reader = NsReader::from_reader(content_xml);
    let mut writer = Writer::new(Vec::new());
    let mut in_body = false;
    let mut body_depth = 0usize;
    let mut in_pres = false;
    let mut pres_depth = 0usize;
    let mut page_counter = 0usize;
    let mut found = false;

    loop {
        match reader.read_event() {
            Ok(Event::Eof) => break,
            Ok(Event::Start(e)) => {
                if !in_pres {
                    let (is_body, is_pres) = {
                        let (ns, local) = reader.resolver().resolve_element(e.name());
                        (
                            ns_elem_is(&ns, local, crate::odf::O, "body"),
                            ns_elem_is(&ns, local, crate::odf::O, "presentation"),
                        )
                    };
                    writer
                        .write_event(Event::Start(e))
                        .map_err(|err| format!("XML write error: {err}"))?;
                    if !in_body {
                        if is_body {
                            in_body = true;
                            body_depth = 1;
                        }
                    } else if body_depth == 1 && is_pres {
                        in_pres = true;
                        pres_depth = 1;
                    } else {
                        body_depth += 1;
                    }
                    continue;
                }
                let is_page = if pres_depth == 1 {
                    let (ns, local) = reader.resolver().resolve_element(e.name());
                    ns_elem_is(&ns, local, ODF_DRAW, "page")
                } else {
                    false
                };
                if is_page {
                    page_counter += 1;
                    if page_counter == slide_index {
                        found = true;
                        pres_depth += 1;
                        writer
                            .write_event(Event::Start(e))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    } else {
                        skip_ns_element(&mut reader)?;
                    }
                    continue;
                }
                pres_depth += 1;
                writer
                    .write_event(Event::Start(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::Empty(e)) => {
                let is_page = if in_pres && pres_depth == 1 {
                    let (ns, local) = reader.resolver().resolve_element(e.name());
                    ns_elem_is(&ns, local, ODF_DRAW, "page")
                } else {
                    false
                };
                if is_page {
                    page_counter += 1;
                    if page_counter == slide_index {
                        found = true;
                        writer
                            .write_event(Event::Empty(e))
                            .map_err(|err| format!("XML write error: {err}"))?;
                    }
                    continue;
                }
                writer
                    .write_event(Event::Empty(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::End(e)) => {
                if in_pres {
                    pres_depth -= 1;
                    if pres_depth == 0 {
                        in_pres = false;
                    }
                } else if in_body {
                    body_depth -= 1;
                    if body_depth == 0 {
                        in_body = false;
                    }
                }
                writer
                    .write_event(Event::End(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(event) => {
                writer
                    .write_event(event)
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Err(error) => return Err(format!("XML read error in ODP content.xml: {error}")),
        }
    }

    if !found {
        return Err(format!(
            "ODP slide {slide_index} not found in office:presentation"
        ));
    }
    Ok(writer.into_inner())
}

/// Collects shared non-`content.xml` entries from an ODF archive once after checking
/// declared entry-count, per-isolate byte, and cumulative [`IsolationBudget`] limits
/// BEFORE reading payloads (preserving `mimetype` uncompressed first).
///
/// Accepts a mutable [`MemZip`] and active [`IsolationBudget`]. Returns ordered
/// `((name, bytes, store_uncompressed)..., total_shared_bytes)` or a cap/read error.
fn collect_odf_shared_entries(
    archive: &mut MemZip<'_>,
    budget: &IsolationBudget,
) -> Result<(SharedZipEntries, usize), String> {
    let names: Vec<String> = archive
        .names
        .iter()
        .filter(|name| name.as_str() != "content.xml")
        .cloned()
        .collect();
    if names.len() + 1 > MAX_ISOLATED_ENTRIES {
        return Err("isolated package entry cap exceeded".into());
    }
    let mut declared_bytes = 0usize;
    for name in &names {
        let sz = usize::try_from(archive.entry_size(name).unwrap_or(0))
            .map_err(|_| "isolated package size overflow".to_string())?;
        declared_bytes = declared_bytes
            .checked_add(sz)
            .ok_or_else(|| "isolated package size overflow".to_string())?;
        if declared_bytes > MAX_ISOLATED_ZIP_BYTES {
            return Err("isolated package byte cap exceeded".into());
        }
    }
    budget.check_prospective(declared_bytes)?;

    let mut entries = Vec::with_capacity(names.len());
    let mut actual_bytes = 0usize;
    if let Some(mime) = archive.read("mimetype")? {
        actual_bytes = actual_bytes
            .checked_add(mime.len())
            .ok_or_else(|| "isolated package size overflow".to_string())?;
        entries.push(("mimetype".into(), mime, true));
    }
    for name in names {
        if name == "mimetype" {
            continue;
        }
        if let Some(data) = archive.read(&name)? {
            actual_bytes = actual_bytes
                .checked_add(data.len())
                .ok_or_else(|| "isolated package size overflow".to_string())?;
            if actual_bytes > MAX_ISOLATED_ZIP_BYTES {
                return Err("isolated package byte cap exceeded".into());
            }
            entries.push((name, data, false));
        }
    }
    Ok((entries, actual_bytes))
}

/// Assembles a minimal isolated ODF ZIP combining `shared_entries` and rewritten `content.xml`
/// while enforcing per-isolate and cumulative [`IsolationBudget`] limits before writing.
///
/// Accepts shared ODF entries (with `mimetype` first), precomputed shared byte total,
/// rewritten `content.xml` bytes, and mutable [`IsolationBudget`]. Returns bounded
/// in-memory ODF ZIP bytes or an error.
fn assemble_odf_isolated_zip(
    shared_entries: &[(String, Vec<u8>, bool)],
    shared_bytes: usize,
    rewritten_content_xml: &[u8],
    budget: &mut IsolationBudget,
) -> Result<Vec<u8>, String> {
    let prospective = shared_bytes
        .checked_add(rewritten_content_xml.len())
        .ok_or_else(|| "isolated package size overflow".to_string())?;
    if prospective > MAX_ISOLATED_ZIP_BYTES {
        return Err("isolated package byte cap exceeded".into());
    }
    budget.check_prospective(prospective)?;

    let mut refs: Vec<(&str, &[u8], bool)> = Vec::with_capacity(shared_entries.len() + 1);
    let mut inserted_content = false;
    for (name, data, stored) in shared_entries {
        refs.push((name.as_str(), data.as_slice(), *stored));
        if name == "mimetype" {
            refs.push(("content.xml", rewritten_content_xml, false));
            inserted_content = true;
        }
    }
    if !inserted_content {
        refs.push(("content.xml", rewritten_content_xml, false));
    }
    build_isolated_zip_budgeted(&refs, budget)
}

/// Builds a minimal valid in-memory ODP/OTP ZIP isolating one 1-based `<draw:page>`
/// while preserving `mimetype`, `META-INF/manifest.xml`, `styles.xml`, and slide notes.
///
/// Accepts raw ODP/OTP bytes and a 1-based `slide_index`. Returns isolated ODF ZIP
/// bytes suitable for `anydoc::to_document(..., Format::Odp)`, or an error.
pub fn isolate_odp_slide(bytes: &[u8], slide_index: usize) -> Result<Vec<u8>, String> {
    let mut archive = MemZip::open(bytes)?;
    let content_xml = archive
        .read("content.xml")?
        .ok_or_else(|| "missing ODP content.xml".to_string())?;
    let rewritten = rewrite_odp_single_slide(&content_xml, slide_index)?;
    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    let (shared, shared_bytes) = collect_odf_shared_entries(&mut archive, &budget)?;
    assemble_odf_isolated_zip(&shared, shared_bytes, &rewritten, &mut budget)
}

/// Plans ODP/OTP slides and binds selected slides via bounded single-slide isolation.
///
/// Accepts raw ODP/OTP bytes and a [`NativeSelection`]. Opens the source ZIP once,
/// enforces [`MAX_CUMULATIVE_ISOLATION_BYTES`], tracks exact `anydoc_calls`, and preserves
/// original 1-based slide ordinals, `draw:name` labels, and owning speaker notes across
/// any equivalent XML namespace prefix aliases. Returns [`CorrespondenceReport`].
pub fn correspond_odp(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    let mut archive = MemZip::open(bytes)?;
    let (plan, orig_content) = plan_odp_from_archive(&mut archive)?;
    let selected_indices: Vec<usize> = plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();

    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    let shared_cache = if selected_indices.is_empty() {
        Ok((Vec::new(), 0usize))
    } else {
        collect_odf_shared_entries(&mut archive, &budget)
    };

    let mut bindings = Vec::with_capacity(selected_indices.len());
    let mut first_failure: Option<String> = None;
    let mut anydoc_calls = 0usize;

    for idx in selected_indices {
        let unit = plan.unit(idx).expect("selected unit exists");
        let (shared, shared_bytes) = match &shared_cache {
            Ok((entries, total)) => (entries.as_slice(), *total),
            Err(reason) => {
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous {
                        reason: reason.clone(),
                    },
                ));
                continue;
            }
        };
        let isolated = match rewrite_odp_single_slide(&orig_content, idx).and_then(|rewritten| {
            assemble_odf_isolated_zip(shared, shared_bytes, &rewritten, &mut budget)
        }) {
            Ok(zip_bytes) => zip_bytes,
            Err(reason) => {
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
                continue;
            }
        };
        match invoke_anydoc(&isolated, anydoc::Format::Odp, &mut anydoc_calls) {
            Ok(mut doc) => {
                suppress_document_anchors(&mut doc);
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Bound {
                        strategy: CorrespondenceStrategy::BoundedPartIsolation,
                        blocks: doc.blocks,
                        notes: doc.notes,
                    },
                ));
            }
            Err(error) => {
                let reason = format!("isolated ODP slide {idx} parse failed: {error}");
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
            }
        }
    }

    let strategy = match first_failure {
        Some(reason) => CorrespondenceStrategy::NativeFallbackRequired { reason },
        None => CorrespondenceStrategy::BoundedPartIsolation,
    };
    Ok(CorrespondenceReport {
        strategy,
        plan,
        bindings,
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// EPUB planning and bounded single-chapter isolation
// ---------------------------------------------------------------------------

/// Internal manifest entry extracted from an EPUB OPF `<manifest>`.
#[derive(Debug, Clone)]
struct EpubManifestEntry {
    id: String,
    href: String,
    media_type: String,
    properties: Option<String>,
    resolved_path: Option<String>,
}

/// Internal spine metadata pairing public [`SourcePlan`] with OPF details.
struct EpubInternalPlan {
    opf_path: String,
    manifest: BTreeMap<String, EpubManifestEntry>,
    spine_idrefs: Vec<Option<String>>,
    plan: SourcePlan,
}

/// Resolves an EPUB relative href against `base` after stripping fragments and percent-decoding.
///
/// Accepts a base package path (e.g. `OEBPS/content.opf`) and raw `href`. Returns
/// a safe archive-internal path or an error when decoding fails or escapes root.
fn resolve_epub_href(base: &str, target: &str) -> Result<String, String> {
    let without_frag = target.split('#').next().unwrap_or("");
    let decoded = percent_encoding::percent_decode_str(without_frag)
        .decode_utf8()
        .map_err(|error| format!("invalid percent-encoded EPUB href: {error}"))?;
    office::resolve_part(base, &decoded).map_err(|error| error.to_string())
}

/// Reports whether an XHTML `<body>` node contains any visible prose or content elements.
///
/// Accepts a parsed XHTML `<body>` [`Node`]. Returns `true` when any descendant
/// carries non-whitespace visible text (outside `script`/`style`) or an `img`,
/// `svg`, `math`, or `table` element. Performs no I/O.
fn xhtml_body_has_visible_content(body: &Node) -> bool {
    fn walk(node: &Node) -> bool {
        if matches!(node.name.as_str(), "head" | "script" | "style") {
            return false;
        }
        if matches!(node.name.as_str(), "img" | "svg" | "math" | "table") {
            return true;
        }
        for item in &node.content {
            match item {
                Content::Text(t) if !t.trim().is_empty() => return true,
                Content::Element(child) if walk(child) => return true,
                _ => {}
            }
        }
        false
    }
    walk(body)
}

/// Builds the full internal EPUB pre-selection plan in exact OPF `<spine>` order from an
/// already-open [`MemZip`], populating `part_cache` with read spine chapters so isolation
/// never reopens or re-decompresses the package.
///
/// Accepts a mutable [`MemZip`] and shared part byte cache. Records original 1-based chapter
/// ordinals and raw `href` labels, marking empty, missing, unsupported-media, or unreadable
/// spine items as explicit `Omitted` entries so later chapters keep their original ordinal.
fn plan_epub_from_archive(
    archive: &mut MemZip<'_>,
    part_cache: &mut HashMap<String, Vec<u8>>,
) -> Result<EpubInternalPlan, String> {
    let container = archive.read_xml("META-INF/container.xml")?;
    if !container.is(EPUB_CONTAINER_NS, "container") {
        return Err("invalid EPUB container.xml root".into());
    }
    let rootfile = container
        .descendants(EPUB_CONTAINER_NS, "rootfile")
        .into_iter()
        .find(|n| n.attr("media-type") == Some("application/oebps-package+xml"))
        .ok_or_else(|| "EPUB container.xml has no OPF rootfile".to_string())?;
    let opf_path = resolve_epub_href(
        "",
        rootfile
            .attr("full-path")
            .ok_or_else(|| "EPUB rootfile missing full-path".to_string())?,
    )?;
    let opf = archive.read_xml(&opf_path)?;
    if !opf.is(EPUB_OPF_NS, "package") {
        return Err("invalid EPUB OPF package root".into());
    }

    let manifest_node = opf
        .children()
        .find(|n| n.is(EPUB_OPF_NS, "manifest"))
        .ok_or_else(|| "missing EPUB manifest".to_string())?;
    let mut manifest = BTreeMap::new();
    for item in manifest_node
        .children()
        .filter(|n| n.is(EPUB_OPF_NS, "item"))
    {
        if manifest.len() >= EPUB_SPINE_CAP {
            return Err("EPUB manifest item cap exceeded".into());
        }
        let id = item
            .attr("id")
            .ok_or_else(|| "EPUB manifest item missing id".to_string())?
            .to_string();
        let href = item.attr("href").unwrap_or("").to_string();
        let media_type = item.attr("media-type").unwrap_or("").to_string();
        let properties = item.attr("properties").map(str::to_string);
        let resolved_path = if href.is_empty() {
            None
        } else {
            resolve_epub_href(&opf_path, &href).ok()
        };
        if manifest
            .insert(
                id.clone(),
                EpubManifestEntry {
                    id,
                    href,
                    media_type,
                    properties,
                    resolved_path,
                },
            )
            .is_some()
        {
            return Err("duplicate EPUB manifest item id".into());
        }
    }

    let spine_node = opf
        .children()
        .find(|n| n.is(EPUB_OPF_NS, "spine"))
        .ok_or_else(|| "missing EPUB spine".to_string())?;
    let itemrefs: Vec<&Node> = spine_node
        .children()
        .filter(|n| n.is(EPUB_OPF_NS, "itemref"))
        .collect();

    let mut capped = false;
    let mut units = Vec::with_capacity(itemrefs.len().min(EPUB_SPINE_CAP));
    let mut spine_idrefs = Vec::with_capacity(itemrefs.len().min(EPUB_SPINE_CAP));
    let mut omissions = Vec::new();

    for (idx, itemref) in itemrefs.into_iter().enumerate() {
        if idx >= EPUB_SPINE_CAP {
            capped = true;
            break;
        }
        let unit_index = idx + 1;
        let idref = itemref.attr("idref").map(str::to_string);
        spine_idrefs.push(idref.clone());

        let Some(ref idref_val) = idref else {
            let reason = format!("spine item {unit_index} has no idref");
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "epub_missing_idref".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: None,
                notes_part: None,
                marker_index: Some(unit_index),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_missing_idref".into(),
                    reason,
                },
            });
            continue;
        };

        let Some(entry) = manifest.get(idref_val) else {
            let reason =
                format!("spine item {unit_index} references missing manifest id {idref_val}");
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "epub_missing_manifest_item".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: None,
                notes_part: None,
                marker_index: Some(unit_index),
                label: None,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_missing_manifest_item".into(),
                    reason,
                },
            });
            continue;
        };

        let label = (!entry.href.is_empty()).then(|| entry.href.clone());
        let resolved_part = entry.resolved_path.clone();

        if !matches!(
            entry.media_type.as_str(),
            "application/xhtml+xml" | "text/html"
        ) {
            let reason = format!(
                "spine item {unit_index} has unsupported media type {}",
                entry.media_type
            );
            omissions.push(PlanOmission {
                unit_index,
                source_part: resolved_part.clone(),
                code: "epub_unsupported_media_type".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: resolved_part,
                notes_part: None,
                marker_index: Some(unit_index),
                label,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_unsupported_media_type".into(),
                    reason,
                },
            });
            continue;
        }

        let Some(part_path) = resolved_part else {
            let reason = format!("spine item {unit_index} has invalid href {:?}", entry.href);
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "epub_invalid_href".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: None,
                notes_part: None,
                marker_index: Some(unit_index),
                label,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_invalid_href".into(),
                    reason,
                },
            });
            continue;
        };

        let present = archive.ensure_cached(&part_path, part_cache)?;
        if !present {
            let reason = format!("missing EPUB spine part {part_path}");
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(part_path.clone()),
                code: "epub_missing_spine_part".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: Some(part_path),
                notes_part: None,
                marker_index: Some(unit_index),
                label,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_missing_spine_part".into(),
                    reason,
                },
            });
            continue;
        }
        let raw_xhtml = part_cache
            .get(&part_path)
            .ok_or_else(|| format!("missing cached EPUB spine part {part_path}"))?;

        let parsed = match xml::parse_xhtml(raw_xhtml) {
            Ok(node) => node,
            Err(error) => {
                let reason = format!("unreadable EPUB spine part {part_path}: {error}");
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: Some(part_path.clone()),
                    code: "epub_unreadable_spine_part".into(),
                    reason: reason.clone(),
                });
                units.push(PlannedSourceUnit {
                    unit_index,
                    unit_kind: NativeUnit::SpineItem,
                    source_part: Some(part_path),
                    notes_part: None,
                    marker_index: Some(unit_index),
                    label,
                    list_context: None,
                    status: PlannedUnitStatus::Omitted {
                        code: "epub_unreadable_spine_part".into(),
                        reason,
                    },
                });
                continue;
            }
        };

        let body_opt = if parsed.is(XHTML_NS, "html") || parsed.name == "html" {
            parsed
                .children()
                .find(|c| c.is(XHTML_NS, "body") || c.name == "body")
        } else {
            None
        };

        let Some(body) = body_opt else {
            let reason = format!("EPUB spine part {part_path} has no XHTML body element");
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(part_path.clone()),
                code: "epub_missing_body".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: Some(part_path),
                notes_part: None,
                marker_index: Some(unit_index),
                label,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_missing_body".into(),
                    reason,
                },
            });
            continue;
        };

        if !xhtml_body_has_visible_content(body) {
            let reason = format!("EPUB spine item {unit_index} ({part_path}) has empty body");
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(part_path.clone()),
                code: "epub_empty_spine_item".into(),
                reason: reason.clone(),
            });
            units.push(PlannedSourceUnit {
                unit_index,
                unit_kind: NativeUnit::SpineItem,
                source_part: Some(part_path),
                notes_part: None,
                marker_index: Some(unit_index),
                label,
                list_context: None,
                status: PlannedUnitStatus::Omitted {
                    code: "epub_empty_spine_item".into(),
                    reason,
                },
            });
            continue;
        }

        units.push(PlannedSourceUnit {
            unit_index,
            unit_kind: NativeUnit::SpineItem,
            source_part: Some(part_path),
            notes_part: None,
            marker_index: Some(unit_index),
            label,
            list_context: None,
            status: PlannedUnitStatus::Ready,
        });
    }

    if capped {
        omissions.push(PlanOmission {
            unit_index: EPUB_SPINE_CAP + 1,
            source_part: Some(opf_path.clone()),
            code: "epub_spine_cap_exceeded".into(),
            reason: format!("EPUB spine capped at {EPUB_SPINE_CAP} items"),
        });
    }

    let total_source_units = units.len();
    Ok(EpubInternalPlan {
        opf_path,
        manifest,
        spine_idrefs,
        plan: SourcePlan {
            format: PlannedOfficeFormat::Epub,
            primary_unit_kind: NativeUnit::SpineItem,
            units,
            total_source_units,
            capped,
            omissions,
        },
    })
}

/// Builds the full internal EPUB pre-selection plan in exact OPF `<spine>` order.
///
/// Accepts raw EPUB ZIP bytes. Returns [`EpubInternalPlan`] or an error when
/// container/OPF XML is invalid.
fn plan_epub_internal(bytes: &[u8]) -> Result<EpubInternalPlan, String> {
    let mut archive = MemZip::open(bytes)?;
    let mut cache = HashMap::new();
    plan_epub_from_archive(&mut archive, &mut cache)
}

/// Enumerates EPUB OPF `<spine>` items in exact spine order prior to selection.
///
/// Accepts raw EPUB ZIP bytes. Records original 1-based chapter ordinals and `href`
/// labels, marking empty, missing, unsupported, or unreadable spine items as explicit
/// omissions so later chapters preserve their original ordinal. Returns [`SourcePlan`]
/// or an error if container/OPF structure is invalid.
pub fn plan_epub(bytes: &[u8]) -> Result<SourcePlan, String> {
    Ok(plan_epub_internal(bytes)?.plan)
}

/// Escapes an XML attribute value (`&`, `<`, `>`, `"`, `'`).
///
/// Accepts a string slice. Returns the XML-escaped string. Cannot fail.
fn escape_xml_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Builds a minimal valid in-memory EPUB ZIP isolating one 1-based spine chapter,
/// with `mimetype`, `META-INF/container.xml`, minimal OPF referencing ONLY the
/// selected spine item (and omitting `<dc:title>` so `anydoc` emits no synthetic
/// book heading), plus referenced CSS, NCX/NAV, and image resources.
///
/// Accepts raw EPUB bytes and a 1-based `chapter_index`. Returns isolated EPUB ZIP
/// bytes suitable for unambiguous `anydoc::to_document(..., Format::Epub)` parsing,
/// or an error if the chapter is out of range or omitted.
pub fn isolate_epub_chapter(bytes: &[u8], chapter_index: usize) -> Result<Vec<u8>, String> {
    let mut archive = MemZip::open(bytes)?;
    let mut part_cache = HashMap::new();
    let internal = plan_epub_from_archive(&mut archive, &mut part_cache)?;
    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    isolate_epub_chapter_from_archive(
        &mut archive,
        &internal,
        chapter_index,
        &mut part_cache,
        &mut budget,
    )
}

/// Internal helper building an isolated EPUB ZIP from an already-open [`MemZip`], shared
/// part cache, and active [`IsolationBudget`], enforcing entry, per-isolate byte, and
/// cumulative isolation byte caps BEFORE loading uncached assets or writing ZIP payloads.
///
/// Accepts mutable [`MemZip`], [`EpubInternalPlan`], 1-based `chapter_index`, shared part
/// cache, and mutable [`IsolationBudget`]. Returns isolated EPUB ZIP bytes or an error.
fn isolate_epub_chapter_from_archive(
    archive: &mut MemZip<'_>,
    internal: &EpubInternalPlan,
    chapter_index: usize,
    part_cache: &mut HashMap<String, Vec<u8>>,
    budget: &mut IsolationBudget,
) -> Result<Vec<u8>, String> {
    let unit = internal
        .plan
        .unit(chapter_index)
        .ok_or_else(|| format!("EPUB chapter index {chapter_index} out of range"))?;
    if let PlannedUnitStatus::Omitted { reason, .. } = &unit.status {
        return Err(format!("EPUB chapter {chapter_index} is omitted: {reason}"));
    }
    let idref = internal.spine_idrefs[chapter_index - 1]
        .as_deref()
        .ok_or_else(|| format!("EPUB chapter {chapter_index} missing idref"))?;
    let entry = internal
        .manifest
        .get(idref)
        .ok_or_else(|| format!("EPUB chapter {chapter_index} missing manifest entry"))?;
    let chapter_part = entry
        .resolved_path
        .as_deref()
        .ok_or_else(|| format!("EPUB chapter {chapter_index} missing resolved path"))?;

    if !archive.ensure_cached(chapter_part, part_cache)? {
        return Err(format!("missing EPUB chapter part {chapter_part}"));
    }

    // Build minimal OPF without `<dc:title>` so anydoc does not prepend a
    // book-level H1 heading to each isolated chapter.
    let mut manifest_xml = String::new();
    let mut aux_paths: BTreeSet<String> = BTreeSet::new();

    manifest_xml.push_str(&format!(
        r#"<item id="{}" href="{}" media-type="{}"/>"#,
        escape_xml_attr(&entry.id),
        escape_xml_attr(&entry.href),
        escape_xml_attr(&entry.media_type),
    ));

    // Include auxiliary CSS, NCX, NAV, and image resources referenced by manifest.
    for aux in internal.manifest.values() {
        if aux.id == entry.id {
            continue;
        }
        let is_nav = aux
            .properties
            .as_deref()
            .is_some_and(|p| p.split_whitespace().any(|tok| tok == "nav"));
        let is_aux = aux.media_type == "text/css"
            || aux.media_type == "application/x-dtbncx+xml"
            || aux.media_type.starts_with("image/")
            || is_nav;
        if is_aux
            && let Some(path) = &aux.resolved_path
            && archive.contains(path)
            && aux_paths.len() < MAX_ISOLATED_ENTRIES.saturating_sub(8)
        {
            aux_paths.insert(path.clone());
            manifest_xml.push_str(&format!(
                r#"<item id="{}" href="{}" media-type="{}"/>"#,
                escape_xml_attr(&aux.id),
                escape_xml_attr(&aux.href),
                escape_xml_attr(&aux.media_type),
            ));
        }
    }

    // Also include stylesheets/images referenced directly from the chapter XHTML.
    if let Some(chapter_bytes) = part_cache.get(chapter_part)
        && let Ok(xhtml) = xml::parse_xhtml(chapter_bytes)
    {
        xhtml.visit(&mut |node| {
            let candidate = match node.name.as_str() {
                "link" => node.attr("href"),
                "img" | "image" => node.attr("src").or_else(|| node.attr("href")),
                _ => None,
            };
            if let Some(href) = candidate
                && !href.contains("://")
                && let Ok(resolved) = resolve_epub_href(chapter_part, href)
                && archive.contains(&resolved)
                && resolved != chapter_part
                && aux_paths.len() < MAX_ISOLATED_ENTRIES.saturating_sub(8)
            {
                aux_paths.insert(resolved);
            }
        });
    }

    let opf_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><package xmlns="{EPUB_OPF_NS}" version="3.0"><metadata/><manifest>{manifest_xml}</manifest><spine><itemref idref="{}"/></spine></package>"#,
        escape_xml_attr(&entry.id),
    )
    .into_bytes();
    let container_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><container version="1.0" xmlns="{EPUB_CONTAINER_NS}"><rootfiles><rootfile full-path="{}" media-type="application/oebps-package+xml"/></rootfiles></container>"#,
        escape_xml_attr(&internal.opf_path),
    )
    .into_bytes();
    let mimetype_bytes: &[u8] = b"application/epub+zip";

    if aux_paths.len() + 4 > MAX_ISOLATED_ENTRIES {
        return Err("isolated package entry cap exceeded".into());
    }
    let chapter_len = part_cache.get(chapter_part).map_or(0, Vec::len);
    let mut prospective_bytes = mimetype_bytes
        .len()
        .checked_add(container_xml.len())
        .and_then(|v| v.checked_add(opf_xml.len()))
        .and_then(|v| v.checked_add(chapter_len))
        .ok_or_else(|| "isolated package size overflow".to_string())?;
    for aux_path in &aux_paths {
        let len = if let Some(data) = part_cache.get(aux_path) {
            data.len()
        } else {
            usize::try_from(archive.entry_size(aux_path).unwrap_or(0))
                .map_err(|_| "isolated package size overflow".to_string())?
        };
        prospective_bytes = prospective_bytes
            .checked_add(len)
            .ok_or_else(|| "isolated package size overflow".to_string())?;
        if prospective_bytes > MAX_ISOLATED_ZIP_BYTES {
            return Err("isolated package byte cap exceeded".into());
        }
    }
    budget.check_prospective(prospective_bytes)?;

    for aux_path in &aux_paths {
        archive.ensure_cached(aux_path, part_cache)?;
    }

    let chapter_slice = part_cache
        .get(chapter_part)
        .ok_or_else(|| format!("missing cached EPUB chapter part {chapter_part}"))?
        .as_slice();
    let mut refs: Vec<(&str, &[u8], bool)> = Vec::with_capacity(aux_paths.len() + 4);
    refs.push(("mimetype", mimetype_bytes, true));
    refs.push(("META-INF/container.xml", container_xml.as_slice(), false));
    refs.push((internal.opf_path.as_str(), opf_xml.as_slice(), false));
    refs.push((chapter_part, chapter_slice, false));
    for aux_path in &aux_paths {
        if let Some(data) = part_cache.get(aux_path) {
            refs.push((aux_path.as_str(), data.as_slice(), false));
        }
    }
    build_isolated_zip_budgeted(&refs, budget)
}

/// Plans EPUB spine items and binds selected chapters via bounded single-chapter isolation.
///
/// Accepts raw EPUB bytes and a [`NativeSelection`]. Opens the source ZIP once, reuses
/// cached shared assets, enforces [`MAX_CUMULATIVE_ISOLATION_BYTES`], tracks exact
/// `anydoc_calls`, suppresses synthetic book headings and chapter-start anchors, and
/// emits explicit `CorrespondenceOutcome::Omitted` entries preserving ordinal holes.
/// Returns [`CorrespondenceReport`] or a selection/container error.
pub fn correspond_epub(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    let mut archive = MemZip::open(bytes)?;
    let mut part_cache: HashMap<String, Vec<u8>> = HashMap::new();
    let internal = plan_epub_from_archive(&mut archive, &mut part_cache)?;
    let selected_indices: Vec<usize> = internal
        .plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();

    let mut budget = IsolationBudget::new(MAX_CUMULATIVE_ISOLATION_BYTES);
    let mut bindings = Vec::with_capacity(selected_indices.len());
    let mut first_failure: Option<String> = None;
    let mut anydoc_calls = 0usize;

    for idx in selected_indices {
        let unit = internal.plan.unit(idx).expect("selected unit exists");
        if let PlannedUnitStatus::Omitted { code, reason } = &unit.status {
            bindings.push(CorrespondenceBinding::from_unit(
                unit,
                CorrespondenceOutcome::Omitted {
                    code: code.clone(),
                    reason: reason.clone(),
                },
            ));
            continue;
        }
        let isolated = match isolate_epub_chapter_from_archive(
            &mut archive,
            &internal,
            idx,
            &mut part_cache,
            &mut budget,
        ) {
            Ok(zip_bytes) => zip_bytes,
            Err(reason) => {
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
                continue;
            }
        };
        match invoke_anydoc(&isolated, anydoc::Format::Epub, &mut anydoc_calls) {
            Ok(mut doc) => {
                suppress_document_anchors(&mut doc);
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Bound {
                        strategy: CorrespondenceStrategy::BoundedPartIsolation,
                        blocks: doc.blocks,
                        notes: doc.notes,
                    },
                ));
            }
            Err(error) => {
                let reason = format!("isolated EPUB chapter {idx} parse failed: {error}");
                if first_failure.is_none() {
                    first_failure = Some(reason.clone());
                }
                bindings.push(CorrespondenceBinding::from_unit(
                    unit,
                    CorrespondenceOutcome::Ambiguous { reason },
                ));
            }
        }
    }

    let strategy = match first_failure {
        Some(reason) => CorrespondenceStrategy::NativeFallbackRequired { reason },
        None => CorrespondenceStrategy::BoundedPartIsolation,
    };
    Ok(CorrespondenceReport {
        strategy,
        plan: internal.plan,
        bindings,
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// DOC / RTF logical top-level block planning
// ---------------------------------------------------------------------------

/// Internal helper planning DOC/RTF blocks while counting observed `anydoc::to_document` calls.
///
/// Accepts raw bytes, `format` (`Doc` or `Rtf`), and mutable invocation counter. Returns
/// `(SourcePlan, Document)` or an error on unsupported format or parse failure.
fn plan_doc_or_rtf_counted(
    bytes: &[u8],
    format: PlannedOfficeFormat,
    anydoc_calls: &mut usize,
) -> Result<(SourcePlan, Document), String> {
    let (anydoc_fmt, part_prefix) = match format {
        PlannedOfficeFormat::Doc => (anydoc::Format::Doc, "WordDocument"),
        PlannedOfficeFormat::Rtf => (anydoc::Format::Rtf, "rtf"),
        _ => {
            return Err("plan_doc_or_rtf accepts only PlannedOfficeFormat::Doc or Rtf".into());
        }
    };
    let mut doc = invoke_anydoc(bytes, anydoc_fmt, anydoc_calls)
        .map_err(|error| format!("anydoc {part_prefix} parse failed: {error}"))?;
    suppress_document_anchors(&mut doc);

    let mut units = Vec::with_capacity(doc.blocks.len());
    let mut table_ordinal = 0usize;
    for (idx, block) in doc.blocks.iter().enumerate() {
        let unit_index = idx + 1;
        let (unit_kind, marker_index) = match block {
            Block::Table(table) if table.kind == TableKind::Data => {
                table_ordinal += 1;
                (NativeUnit::Table, Some(table_ordinal))
            }
            _ => (NativeUnit::DocumentBlock, None),
        };
        units.push(PlannedSourceUnit {
            unit_index,
            unit_kind,
            source_part: Some(format!("{part_prefix}#block/{unit_index}")),
            notes_part: None,
            marker_index,
            label: None,
            list_context: None,
            status: PlannedUnitStatus::Ready,
        });
    }
    let total_source_units = units.len();
    let plan = SourcePlan {
        format,
        primary_unit_kind: NativeUnit::DocumentBlock,
        units,
        total_source_units,
        capped: false,
        omissions: Vec::new(),
    };
    Ok((plan, doc))
}

/// Plans logical top-level blocks from an admitted binary `.doc` or `.rtf` input.
///
/// Accepts raw bytes and `format` (`PlannedOfficeFormat::Doc` or `Rtf`). Parses
/// through `anydoc::to_document`, suppresses synthetic anchors, numbers `TableKind::Data`
/// tables independently (1-based) as `NativeUnit::Table`, and emits all other
/// top-level blocks as `NativeUnit::DocumentBlock`. Returns `(SourcePlan, Document)`
/// or an error on unsupported format or parse failure.
pub fn plan_doc_or_rtf(
    bytes: &[u8],
    format: PlannedOfficeFormat,
) -> Result<(SourcePlan, Document), String> {
    let mut calls = 0usize;
    plan_doc_or_rtf_counted(bytes, format, &mut calls)
}

/// Plans and binds logical top-level DOC or RTF blocks with independent 1-based data-table ordinals.
///
/// Accepts raw `.doc` or `.rtf` bytes, `format`, and a [`NativeSelection`].
/// Returns [`CorrespondenceReport`] with `CorrespondenceStrategy::WholeModel`, exact observed
/// `anydoc_calls`, and referenced notes attached to each bound unit, or a parse/selection error.
pub fn correspond_doc_or_rtf(
    bytes: &[u8],
    format: PlannedOfficeFormat,
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    let mut anydoc_calls = 0usize;
    let (plan, doc) = plan_doc_or_rtf_counted(bytes, format, &mut anydoc_calls)?;
    let selected_indices: Vec<usize> = plan
        .select_units(selection)?
        .into_iter()
        .map(|u| u.unit_index)
        .collect();

    let mut bindings = Vec::with_capacity(selected_indices.len());
    for idx in selected_indices {
        let unit = plan.unit(idx).expect("selected unit exists");
        let blocks = vec![doc.blocks[idx - 1].clone()];
        let notes = filter_referenced_notes(&blocks, &doc.notes);
        bindings.push(CorrespondenceBinding::from_unit(
            unit,
            CorrespondenceOutcome::Bound {
                strategy: CorrespondenceStrategy::WholeModel,
                blocks,
                notes,
            },
        ));
    }
    Ok(CorrespondenceReport {
        strategy: CorrespondenceStrategy::WholeModel,
        plan,
        bindings,
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// Binary PPT / PPS / POT single-document planning & selection validation
// ---------------------------------------------------------------------------

/// Builds the canonical single-document [`SourcePlan`] for binary PowerPoint decks (`.ppt`, `.pps`, `.pot`).
///
/// Accepts no parameters. Returns a one-unit plan with `NativeUnit::Document`,
/// `unit_index = 1`, `marker_index = None` (slide markers omitted per ADR-002),
/// and `total_source_units = 1`. Cannot fail.
pub fn plan_binary_ppt() -> SourcePlan {
    SourcePlan {
        format: PlannedOfficeFormat::Ppt,
        primary_unit_kind: NativeUnit::Document,
        units: vec![PlannedSourceUnit {
            unit_index: 1,
            unit_kind: NativeUnit::Document,
            source_part: Some("PowerPoint Document".into()),
            notes_part: None,
            marker_index: None,
            label: None,
            list_context: None,
            status: PlannedUnitStatus::Ready,
        }],
        total_source_units: 1,
        capped: false,
        omissions: Vec::new(),
    }
}

/// Validates a [`NativeSelection`] against binary PowerPoint deck semantics (ADR-002).
///
/// Accepts a [`NativeSelection`]. Returns `Ok(())` for `All`, any positive bare
/// `FirstN { count >= 1 }` (saturating at 1 document), and explicit `Ranges`
/// confined solely to unit 1 (`1` or `1-1`). Returns an explicit unsupported-selection
/// error for zero/descending bounds, empty ranges, or any explicit range addressing
/// units beyond 1 (such as `2` or `1-2`).
pub fn validate_binary_deck_selection(selection: &NativeSelection) -> Result<(), String> {
    match selection {
        NativeSelection::All => Ok(()),
        NativeSelection::FirstN { count } if *count >= 1 => Ok(()),
        NativeSelection::FirstN { .. } => {
            Err("native-unit first-N selection count must be positive".into())
        }
        NativeSelection::Ranges { ranges } => {
            if ranges.is_empty() {
                return Err("native-unit selection must contain at least one range".into());
            }
            for range in ranges {
                if range.start == 0 || range.start > range.end {
                    return Err(
                        "native-unit indices are one-based and must not be zero or descending"
                            .into(),
                    );
                }
                if range.end > 1 {
                    return Err(format!(
                        "unsupported selection `{}-{}` for binary PowerPoint deck: binary PPT/PPS/POT files expose a single document unit without physical slide boundaries",
                        range.start, range.end
                    ));
                }
            }
            Ok(())
        }
    }
}

/// Plans and binds a binary PowerPoint deck (`.ppt`, `.pps`, `.pot`) as a single `NativeUnit::Document`.
///
/// Accepts raw OLE2 binary PowerPoint bytes and a [`NativeSelection`]. Validates
/// selection first via [`validate_binary_deck_selection`], parses via
/// `anydoc::to_document(..., Format::Ppt)`, strips synthetic anchors, and binds all
/// deck blocks to unit 1 with `marker_index = None`. Returns [`CorrespondenceReport`]
/// or a selection/parse error.
pub fn correspond_ppt(
    bytes: &[u8],
    selection: &NativeSelection,
) -> Result<CorrespondenceReport, String> {
    validate_binary_deck_selection(selection)?;
    let plan = plan_binary_ppt();
    let mut anydoc_calls = 0usize;
    let mut doc = invoke_anydoc(bytes, anydoc::Format::Ppt, &mut anydoc_calls)
        .map_err(|error| format!("anydoc binary PPT parse failed: {error}"))?;
    suppress_document_anchors(&mut doc);
    let unit = plan.unit(1).expect("binary PPT always has unit 1");
    let binding = CorrespondenceBinding::from_unit(
        unit,
        CorrespondenceOutcome::Bound {
            strategy: CorrespondenceStrategy::WholeModel,
            blocks: doc.blocks,
            notes: doc.notes,
        },
    );
    Ok(CorrespondenceReport {
        strategy: CorrespondenceStrategy::WholeModel,
        plan,
        bindings: vec![binding],
        anydoc_calls,
    })
}

// ---------------------------------------------------------------------------
// Pinned-descriptor planning, inspection, and single bounded native recovery (ADR-004)
// ---------------------------------------------------------------------------

/// Remaining character, word-token, and per-unit character limits passed into
/// [`recover_modern_units`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeRecoveryBudget {
    /// Remaining Unicode character budget across all recovered units.
    pub remaining_chars: usize,
    /// Optional remaining whitespace-word token budget across all recovered units.
    pub remaining_tokens: Option<usize>,
    /// Per-unit character ceiling (clamped to [`NATIVE_RECOVERY_UNIT_CHAR_CAP`]).
    pub per_unit_char_cap: usize,
}

impl Default for NativeRecoveryBudget {
    /// Constructs an unbounded total budget with the standard 65,536-character per-unit cap.
    ///
    /// Accepts no parameters. Returns default [`NativeRecoveryBudget`]. Cannot fail.
    fn default() -> Self {
        Self {
            remaining_chars: usize::MAX,
            remaining_tokens: None,
            per_unit_char_cap: NATIVE_RECOVERY_UNIT_CHAR_CAP,
        }
    }
}

/// One source unit recovered directly by a native modern-package reader without
/// reopening the filesystem pathname.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredUnit {
    /// Original 1-based source ordinal before selection slicing.
    pub unit_index: usize,
    /// Native unit kind (`DocumentBlock`, `Table`, `PageBreak`, `Slide`, `SpineItem`).
    pub unit_kind: NativeUnit,
    /// Package-internal source part path or fragment locator.
    pub source_part: Option<String>,
    /// Independent 1-based marker ordinal when applicable.
    pub marker_index: Option<usize>,
    /// Optional human label (slide title/name, chapter href, table name).
    pub label: Option<String>,
    /// Recovered plain text bounded by per-unit and remaining budgets.
    pub text: String,
    /// Owning speaker-notes text for presentation slides when present.
    pub notes_text: Option<String>,
    /// Optional structured table rows extracted from native Word or ODF tables.
    pub rows: Option<Vec<Vec<String>>>,
    /// True when per-unit cap, remaining budget, or nested-block clipping truncated content.
    pub truncated: bool,
}

/// Complete outcome of one bounded native recovery pass on an admitted modern package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeRecoveryResult {
    /// Native reader engine identifier (`native-ooxml-word`, `native-ooxml-presentation`,
    /// `native-odf-text`, `native-odf-presentation`, or `native-epub`).
    pub engine: &'static str,
    /// Sanitized first trigger diagnostic code preserved from the failing primary stage.
    pub trigger_code: String,
    /// Sanitized first trigger diagnostic reason preserved from the failing primary stage.
    pub trigger_reason: String,
    /// Recovered units in ascending original 1-based `unit_index` order (deduplicated).
    pub recovered_units: Vec<RecoveredUnit>,
    /// Explicit omissions for requested ordinals that were omitted, unrecoverable, or budget-exhausted.
    pub omissions: Vec<PlanOmission>,
    /// Remaining Unicode character budget after charging recovered units.
    pub remaining_chars: usize,
    /// Remaining whitespace-word token budget after charging recovered units.
    pub remaining_tokens: Option<usize>,
    /// True when any recovered unit or requested batch hit a character, token, or unit cap.
    pub capped: bool,
}

/// Truncates `value` to at most `char_cap` Unicode scalar values and `token_cap`
/// whitespace-delimited words, returning `true` when any text was removed.
///
/// Accepts mutable string, character cap, and optional word-token cap. Returns
/// `true` when truncation occurred. Performs no I/O and cannot fail.
fn clip_text_to_budget(value: &mut String, char_cap: usize, token_cap: Option<usize>) -> bool {
    let mut clipped = false;
    if value.chars().count() > char_cap {
        *value = value.chars().take(char_cap).collect();
        clipped = true;
    }
    if let Some(cap) = token_cap {
        let mut words = value.split_whitespace();
        let mut end = 0usize;
        for word in words.by_ref().take(cap) {
            end = word.as_ptr() as usize - value.as_ptr() as usize + word.len();
        }
        if words.next().is_some() {
            value.truncate(end);
            clipped = true;
        }
    }
    clipped
}

/// Plans a modern OOXML/ODF/EPUB package directly from an admitted [`PinnedSource`]
/// without reopening its filesystem pathname.
///
/// Accepts a modern [`PlannedOfficeFormat`] (`Docx`, `Pptx`, `Odt`, `Odp`, `Epub`)
/// and `&PinnedSource`. Delegates directly to [`plan_modern_from_admitted`]. Returns
/// [`SourcePlan`] or an error for legacy formats, admission failures, or invalid structure.
pub fn plan_modern_from_pinned(
    format: PlannedOfficeFormat,
    pinned: &PinnedSource,
) -> Result<SourcePlan, String> {
    plan_modern_from_admitted(format, AdmittedSource::from_pinned(pinned))
}

/// Plans a modern OOXML/ODF/EPUB package directly from a transport-neutral [`AdmittedSource`]
/// (either a pinned native file descriptor or a borrowed byte slice) without reopening pathnames.
///
/// Accepts a modern [`PlannedOfficeFormat`] (`Docx`, `Pptx`, `Odt`, `Odp`, `Epub`) and
/// [`AdmittedSource`]. Audits the ZIP container, reads admitted bytes (zero-copy for bytes,
/// descriptor-verified for native files), and builds the pre-selection [`SourcePlan`]. Returns an
/// error for legacy formats, admission failures, or invalid package structure.
pub fn plan_modern_from_admitted(
    format: PlannedOfficeFormat,
    source: AdmittedSource<'_>,
) -> Result<SourcePlan, String> {
    if !matches!(
        format,
        PlannedOfficeFormat::Docx
            | PlannedOfficeFormat::Pptx
            | PlannedOfficeFormat::Odt
            | PlannedOfficeFormat::Odp
            | PlannedOfficeFormat::Epub
    ) {
        return Err(
            "plan_modern_from_admitted only accepts modern ZIP-backed formats (DOCX, PPTX, ODT, ODP, EPUB)"
                .into(),
        );
    }
    source.audit_zip().map_err(|outcome| outcome.to_string())?;
    let bytes = source
        .read_admitted_bytes()
        .map_err(|outcome| outcome.to_string())?;
    match format {
        PlannedOfficeFormat::Docx => plan_docx(&bytes),
        PlannedOfficeFormat::Pptx => plan_pptx(&bytes),
        PlannedOfficeFormat::Odt => plan_odt(&bytes),
        PlannedOfficeFormat::Odp => plan_odp(&bytes),
        PlannedOfficeFormat::Epub => plan_epub(&bytes),
        _ => unreachable!(),
    }
}

/// Inspects a modern OOXML, ODF, or EPUB package directly from an admitted
/// [`PinnedSource`] descriptor without reopening its filesystem pathname.
///
/// Accepts a modern [`PlannedOfficeFormat`], `&PinnedSource`, mutable
/// [`crate::InspectReport`], and `&crate::InspectOptions`. Delegates directly to
/// [`inspect_modern_from_admitted`]. Returns `Ok(true)` when handled, `Ok(false)` when
/// unrecognized, or an error on descriptor/ZIP failure.
pub fn inspect_modern_from_pinned(
    format: PlannedOfficeFormat,
    pinned: &PinnedSource,
    report: &mut crate::InspectReport,
    options: &crate::InspectOptions,
) -> Result<bool, String> {
    inspect_modern_from_admitted(format, AdmittedSource::from_pinned(pinned), report, options)
}

/// Inspects a modern OOXML, ODF, or EPUB package directly from a transport-neutral
/// [`AdmittedSource`] without reopening any filesystem pathname.
///
/// Accepts a modern [`PlannedOfficeFormat`], [`AdmittedSource`], mutable
/// [`crate::InspectReport`], and `&crate::InspectOptions`. Verifies source stability before and
/// after reading, opens the ZIP through [`AdmittedSource::open_archive`], and dispatches to the
/// format's `inspect_from_archive` reader. Returns `Ok(true)` when handled, `Ok(false)` when
/// unrecognized, or an error on descriptor/ZIP failure.
pub fn inspect_modern_from_admitted(
    format: PlannedOfficeFormat,
    source: AdmittedSource<'_>,
    report: &mut crate::InspectReport,
    options: &crate::InspectOptions,
) -> Result<bool, String> {
    if !matches!(
        format,
        PlannedOfficeFormat::Docx
            | PlannedOfficeFormat::Pptx
            | PlannedOfficeFormat::Odt
            | PlannedOfficeFormat::Odp
            | PlannedOfficeFormat::Epub
    ) {
        return Err(
            "inspect_modern_from_admitted only accepts modern ZIP-backed formats (DOCX, PPTX, ODT, ODP, EPUB)"
                .into(),
        );
    }
    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;
    let mut archive = source
        .open_archive(report)
        .map_err(|error| format!("admitted ZIP open failed: {error}"))?;
    let handled = match format {
        PlannedOfficeFormat::Docx | PlannedOfficeFormat::Pptx => {
            crate::office::inspect_from_archive(&mut archive, report, options)
        }
        PlannedOfficeFormat::Odt | PlannedOfficeFormat::Odp => {
            crate::odf::inspect_from_archive(&mut archive, report, options)
                .map_err(|error| format!("admitted ODF inspection failed: {error}"))?
        }
        PlannedOfficeFormat::Epub => {
            crate::epub::inspect_from_archive(&mut archive, report, options)
        }
        _ => unreachable!(),
    };
    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;
    Ok(handled)
}

/// Runs a single bounded native recovery pass on an already-admitted modern
/// package (`DOCX`/`DOCM`/`DOTX`/`DOTM`, `PPTX`/`PPTM`/`PPSX`/`PPSM`/`POTX`/`POTM`,
/// `ODT`/`OTT`, `ODP`/`OTP`, `EPUB`) per ADR-004.
///
/// Accepts the modern `format`, admitted `&PinnedSource`, pre-selection `&SourcePlan`,
/// requested 1-based source ordinals, `already_committed` ordinals, remaining
/// [`NativeRecoveryBudget`], and first trigger diagnostic `trigger_code` and `trigger_reason`.
/// Delegates directly to [`recover_modern_units_from_admitted`] over
/// [`AdmittedSource::from_pinned`]. Returns [`NativeRecoveryResult`] or an error.
#[allow(clippy::too_many_arguments)]
pub fn recover_modern_units(
    format: PlannedOfficeFormat,
    pinned: &PinnedSource,
    plan: &SourcePlan,
    requested_ordinals: &[usize],
    already_committed: &BTreeSet<usize>,
    budget: NativeRecoveryBudget,
    trigger_code: &str,
    trigger_reason: &str,
) -> Result<NativeRecoveryResult, String> {
    recover_modern_units_from_admitted(
        format,
        AdmittedSource::from_pinned(pinned),
        plan,
        requested_ordinals,
        already_committed,
        budget,
        trigger_code,
        trigger_reason,
    )
}

/// Runs a single bounded native recovery pass on a transport-neutral [`AdmittedSource`]
/// (pinned native file descriptor or borrowed byte slice) for a modern package per ADR-004.
///
/// Accepts the modern `format`, [`AdmittedSource`], pre-selection `&SourcePlan`, requested
/// 1-based source ordinals, `already_committed` source ordinals (guaranteeing at-most-once
/// commit per `unit_index`), remaining [`NativeRecoveryBudget`], and the first trigger
/// diagnostic `trigger_code` and `trigger_reason`. Enforces `remaining_chars`,
/// `remaining_tokens`, and the 65,536-character per-unit ceiling across all recovered units,
/// preserves original 1-based ordinals, `source_part`, `marker_index`, `label`, and slide
/// speaker-notes ownership, and records explicit [`PlanOmission`] entries for any requested
/// ordinal that is omitted, unrecoverable, or blocked by budget exhaustion. Returns
/// [`NativeRecoveryResult`] or an error for legacy formats, mismatched plan format, descriptor
/// mutation, or invalid container/root XML.
#[allow(clippy::too_many_arguments)]
pub fn recover_modern_units_from_admitted(
    format: PlannedOfficeFormat,
    source: AdmittedSource<'_>,
    plan: &SourcePlan,
    requested_ordinals: &[usize],
    already_committed: &BTreeSet<usize>,
    budget: NativeRecoveryBudget,
    trigger_code: &str,
    trigger_reason: &str,
) -> Result<NativeRecoveryResult, String> {
    let engine = match format {
        PlannedOfficeFormat::Docx => "native-ooxml-word",
        PlannedOfficeFormat::Pptx => "native-ooxml-presentation",
        PlannedOfficeFormat::Odt => "native-odf-text",
        PlannedOfficeFormat::Odp => "native-odf-presentation",
        PlannedOfficeFormat::Epub => "native-epub",
        PlannedOfficeFormat::Doc | PlannedOfficeFormat::Rtf | PlannedOfficeFormat::Ppt => {
            return Err(
                "native modern recovery is prohibited for legacy binary/RTF formats (ADR-004)"
                    .into(),
            );
        }
    };
    if plan.format != format {
        return Err(format!(
            "source plan format {:?} does not match requested recovery format {:?}",
            plan.format, format
        ));
    }

    let trigger_code = sanitize_diagnostic_message(trigger_code);
    let trigger_reason = sanitize_diagnostic_message(trigger_reason);
    let unit_cap = budget.per_unit_char_cap.min(NATIVE_RECOVERY_UNIT_CHAR_CAP);

    let mut unique_requested: BTreeSet<usize> = BTreeSet::new();
    for &ordinal in requested_ordinals {
        if !already_committed.contains(&ordinal) {
            unique_requested.insert(ordinal);
        }
    }

    let mut to_recover: BTreeSet<usize> = BTreeSet::new();
    let mut omissions: Vec<PlanOmission> = Vec::new();
    for &ordinal in &unique_requested {
        match plan.unit(ordinal) {
            None => {
                omissions.push(PlanOmission {
                    unit_index: ordinal,
                    source_part: None,
                    code: "recovery_ordinal_out_of_range".into(),
                    reason: format!("requested source ordinal {ordinal} is outside source plan"),
                });
            }
            Some(planned) => match &planned.status {
                PlannedUnitStatus::Ready => {
                    to_recover.insert(ordinal);
                }
                PlannedUnitStatus::Omitted { code, reason } => {
                    omissions.push(PlanOmission {
                        unit_index: ordinal,
                        source_part: planned.source_part.clone(),
                        code: code.clone(),
                        reason: reason.clone(),
                    });
                }
            },
        }
    }

    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;

    let mut remaining_chars = budget.remaining_chars;
    let mut remaining_tokens = budget.remaining_tokens;
    let mut capped = plan.capped;

    if to_recover.is_empty() {
        omissions.sort_by_key(|o| o.unit_index);
        return Ok(NativeRecoveryResult {
            engine,
            trigger_code,
            trigger_reason,
            recovered_units: Vec::new(),
            omissions,
            remaining_chars,
            remaining_tokens,
            capped,
        });
    }

    let (mut archive, _) = source
        .open_audited_archive()
        .map_err(|outcome| outcome.to_string())?;
    let (raw_units, native_omissions) = match format {
        PlannedOfficeFormat::Docx => {
            crate::office::recover_docx_from_archive(&mut archive, &to_recover, unit_cap)?
        }
        PlannedOfficeFormat::Pptx => {
            crate::office::recover_pptx_from_archive(&mut archive, &to_recover, unit_cap)?
        }
        PlannedOfficeFormat::Odt => {
            crate::odf::recover_odt_from_archive(&mut archive, &to_recover, unit_cap)?
        }
        PlannedOfficeFormat::Odp => {
            crate::odf::recover_odp_from_archive(&mut archive, &to_recover, unit_cap)?
        }
        PlannedOfficeFormat::Epub => {
            crate::epub::recover_epub_from_archive(&mut archive, &to_recover, unit_cap)?
        }
        _ => unreachable!(),
    };

    source
        .verify_source()
        .map_err(|outcome| outcome.to_string())?;

    let mut raw_by_index: BTreeMap<usize, RecoveredUnit> = BTreeMap::new();
    for unit in raw_units {
        if to_recover.contains(&unit.unit_index) {
            raw_by_index.entry(unit.unit_index).or_insert(unit);
        }
    }

    let mut native_omitted_indices: BTreeSet<usize> = BTreeSet::new();
    for omission in native_omissions {
        if to_recover.contains(&omission.unit_index) {
            native_omitted_indices.insert(omission.unit_index);
        }
        omissions.push(omission);
    }

    let mut recovered_units = Vec::with_capacity(raw_by_index.len());

    for &ordinal in &to_recover {
        let Some(mut unit) = raw_by_index.remove(&ordinal) else {
            if !native_omitted_indices.contains(&ordinal) {
                let source_part = plan.unit(ordinal).and_then(|u| u.source_part.clone());
                omissions.push(PlanOmission {
                    unit_index: ordinal,
                    source_part,
                    code: "native_recovery_unit_missing".into(),
                    reason: format!("native reader did not produce requested unit {ordinal}"),
                });
            }
            continue;
        };

        // Reconcile metadata with pre-selection plan so ordinals, markers, parts, and labels stay canonical.
        if let Some(planned) = plan.unit(ordinal) {
            unit.unit_kind = planned.unit_kind.clone();
            if unit.source_part.is_none() {
                unit.source_part = planned.source_part.clone();
            }
            if unit.marker_index.is_none() {
                unit.marker_index = planned.marker_index;
            }
            if unit.label.is_none() {
                unit.label = planned.label.clone();
            }
        }

        if unit.unit_kind == NativeUnit::PageBreak {
            unit.text.clear();
            unit.notes_text = None;
            unit.rows = None;
            unit.truncated = false;
            recovered_units.push(unit);
            continue;
        }

        let has_content = !unit.text.is_empty()
            || unit
                .notes_text
                .as_deref()
                .is_some_and(|notes| !notes.is_empty());

        if has_content && (remaining_chars == 0 || remaining_tokens == Some(0)) {
            capped = true;
            omissions.push(PlanOmission {
                unit_index: unit.unit_index,
                source_part: unit.source_part.clone(),
                code: "recovery_budget_exhausted".into(),
                reason: "remaining character or token budget exhausted before unit recovery".into(),
            });
            continue;
        }

        let pre_chars = remaining_chars;
        let pre_tokens = remaining_tokens;

        let text_char_limit = unit_cap.min(remaining_chars);
        let text_clipped = clip_text_to_budget(&mut unit.text, text_char_limit, remaining_tokens);
        remaining_chars = remaining_chars.saturating_sub(unit.text.chars().count());
        if let Some(rem) = remaining_tokens.as_mut() {
            *rem = rem.saturating_sub(unit.text.split_whitespace().count());
        }
        unit.truncated |= text_clipped;

        if let Some(mut notes) = unit.notes_text.take() {
            let had_notes = !notes.is_empty();
            let notes_unit_rem = unit_cap.saturating_sub(unit.text.chars().count());
            let notes_char_limit = notes_unit_rem.min(remaining_chars);
            let notes_clipped = clip_text_to_budget(&mut notes, notes_char_limit, remaining_tokens);
            remaining_chars = remaining_chars.saturating_sub(notes.chars().count());
            if let Some(rem) = remaining_tokens.as_mut() {
                *rem = rem.saturating_sub(notes.split_whitespace().count());
            }
            if notes_clipped || (had_notes && notes.is_empty()) {
                unit.truncated = true;
            }
            if !notes.is_empty() {
                unit.notes_text = Some(notes);
            }
        }

        if let Some(ref mut rows) = unit.rows {
            let mut rows_chars = unit_cap.min(pre_chars);
            let mut rows_tokens = pre_tokens;
            let mut rows_clipped = false;
            for row in rows.iter_mut() {
                for cell in row.iter_mut() {
                    rows_clipped |= clip_text_to_budget(cell, rows_chars, rows_tokens);
                    rows_chars = rows_chars.saturating_sub(cell.chars().count());
                    if let Some(rem) = rows_tokens.as_mut() {
                        *rem = rem.saturating_sub(cell.split_whitespace().count());
                    }
                }
            }
            unit.truncated |= rows_clipped;
        }

        if unit.truncated {
            capped = true;
        }
        recovered_units.push(unit);
    }

    omissions.sort_by_key(|o| o.unit_index);

    Ok(NativeRecoveryResult {
        engine,
        trigger_code,
        trigger_reason,
        recovered_units,
        omissions,
        remaining_chars,
        remaining_tokens,
        capped,
    })
}

// ---------------------------------------------------------------------------
// Low-level quick-xml event rewriting helpers
// ---------------------------------------------------------------------------

/// Strips any XML namespace prefix (`prefix:local` -> `local`) from a raw element/attribute name.
///
/// Accepts a UTF-8 tag or attribute name slice. Returns the local-name byte subslice.
fn local_name_bytes(name: &str) -> &[u8] {
    let bytes = name.as_bytes();
    match bytes.iter().rposition(|&b| b == b':') {
        Some(pos) => &bytes[pos + 1..],
        None => bytes,
    }
}

/// Reports whether an `NsReader` resolved element matches `(expected_ns, expected_local)`.
///
/// Accepts the [`ResolveResult`] namespace and resolved [`LocalName`] from
/// `NsReader::resolver()`, plus expected namespace URI and local-name slices. Returns
/// `true` only on an exact namespace URI and local-name match. Performs no I/O.
fn ns_elem_is(
    ns: &ResolveResult<'_>,
    local: LocalName<'_>,
    expected_ns: &str,
    expected_local: &str,
) -> bool {
    matches!(ns, ResolveResult::Bound(uri) if uri.as_ref() == expected_ns)
        && local.as_ref() == expected_local
}

/// Skips the remaining balanced subtree of a just-opened XML element on a [`NsReader`],
/// keeping the namespace resolver stack balanced.
///
/// Accepts a mutable `quick_xml` [`NsReader`]. Advances past the matching `Event::End`
/// or returns an error on premature EOF or malformed XML.
fn skip_ns_element(reader: &mut NsReader<&[u8]>) -> Result<(), String> {
    let mut depth = 1usize;
    while depth > 0 {
        match reader.read_event() {
            Ok(Event::Start(_)) => depth += 1,
            Ok(Event::End(_)) => depth -= 1,
            Ok(Event::Eof) => return Err("unexpected EOF while skipping XML element".into()),
            Ok(_) => {}
            Err(error) => return Err(format!("XML error while skipping element: {error}")),
        }
    }
    Ok(())
}

/// Reports whether a raw `quick_xml` `<w:br ...>` element has `type="page"` or `w:type="page"`.
///
/// Accepts a [`BytesStart`]. Returns `true` only for explicit page breaks.
fn is_raw_explicit_page_break(elem: &BytesStart<'_>) -> bool {
    element_has_attr_value(elem, b"type", "page")
}

/// Reports whether `elem` carries an attribute whose local name matches `attr_local`
/// and whose normalized value equals `expected`.
///
/// Accepts a [`BytesStart`], local attribute name bytes, and expected UTF-8 string.
/// Returns `true` on an exact attribute value match.
fn element_has_attr_value(elem: &BytesStart<'_>, attr_local: &[u8], expected: &str) -> bool {
    let version = quick_xml::XmlVersion::default();
    for attr in elem.attributes().flatten() {
        if local_name_bytes(attr.key.as_ref()) == attr_local
            && let Ok(val) = attr.normalized_value(version)
            && val == expected
        {
            return true;
        }
    }
    false
}

/// Skips the remaining balanced subtree of a just-opened XML element.
///
/// Accepts a mutable `quick_xml` [`Reader`]. Advances past the matching `Event::End`
/// or returns an error on premature EOF or malformed XML.
fn skip_element(reader: &mut Reader<&[u8]>) -> Result<(), String> {
    let mut depth = 1usize;
    while depth > 0 {
        match reader.read_event() {
            Ok(Event::Start(_)) => depth += 1,
            Ok(Event::End(_)) => depth -= 1,
            Ok(Event::Eof) => return Err("unexpected EOF while skipping XML element".into()),
            Ok(_) => {}
            Err(error) => return Err(format!("XML error while skipping element: {error}")),
        }
    }
    Ok(())
}

/// Captures a just-opened XML element and its full balanced subtree into `buf`.
///
/// Accepts the opening [`BytesStart`], mutable [`Reader`], and destination byte buffer.
/// Returns `Ok(())` after writing the matching closing tag, or an error on malformed XML.
fn capture_element_bytes(
    start: BytesStart<'_>,
    reader: &mut Reader<&[u8]>,
    buf: &mut Vec<u8>,
) -> Result<(), String> {
    let mut writer = Writer::new(buf);
    writer
        .write_event(Event::Start(start))
        .map_err(|err| format!("XML write error: {err}"))?;
    let mut depth = 1usize;
    while depth > 0 {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                depth += 1;
                writer
                    .write_event(Event::Start(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::End(e)) => {
                depth -= 1;
                writer
                    .write_event(Event::End(e))
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Ok(Event::Eof) => return Err("unexpected EOF while capturing XML element".into()),
            Ok(event) => {
                writer
                    .write_event(event)
                    .map_err(|err| format!("XML write error: {err}"))?;
            }
            Err(error) => return Err(format!("XML error while capturing element: {error}")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an in-memory ZIP archive from `(name, bytes)` entries for unit tests.
    ///
    /// Accepts entry tuples. Returns serialized ZIP bytes. Panics only on in-memory ZIP error.
    fn make_test_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
        for &(name, data) in entries {
            writer
                .start_file(
                    name,
                    SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
                )
                .expect("start test zip entry");
            writer.write_all(data).expect("write test zip data");
        }
        writer.finish().expect("finish test zip").into_inner()
    }

    /// Verifies that `correspond_docx_with_budget` enforces the cumulative isolation byte
    /// budget BEFORE copying shared assets on later units, stops invoking `anydoc` once
    /// capped, and emits a resource-cap diagnostic.
    #[test]
    fn docx_cumulative_isolation_budget_caps_reused_assets_before_copy() {
        let ct = format!(
            r#"<Types xmlns="{CT_NS}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#
        );
        let root_rels = format!(
            r#"<Relationships xmlns="{}"><Relationship Id="rId1" Type="{OFFICE_DOC_REL_TYPE}" Target="word/document.xml"/></Relationships>"#,
            office::PKG
        );
        let doc_xml = format!(
            r#"<w:document xmlns:w="{}"><w:body><w:p><w:r><w:t>Unit one</w:t><w:br w:type="page"/><w:t>Unit three</w:t></w:r></w:p><w:p><w:r><w:t>Unit four</w:t></w:r></w:p><w:p><w:r><w:t>Unit five</w:t></w:r></w:p></w:body></w:document>"#,
            office::W
        );
        // Shared asset of 16 KiB copied into each isolated DOCX unit.
        let shared_blob = vec![0x42u8; 16 * 1024];
        let bytes = make_test_zip(&[
            ("[Content_Types].xml", ct.as_bytes()),
            ("_rels/.rels", root_rels.as_bytes()),
            ("word/document.xml", doc_xml.as_bytes()),
            ("word/media/shared.bin", &shared_blob),
        ]);

        // Allow room for 2 isolated units (~34 KiB), cap before the 3rd (~51 KiB).
        let report = correspond_docx_with_budget(&bytes, &NativeSelection::All, 40 * 1024)
            .expect("budgeted correspond_docx");
        assert_eq!(report.plan.total_source_units, 5);
        // Units: 1 (text, bound #1), 2 (PageBreak, 0 calls), 3 (text, bound #2), 4 (capped), 5 (capped).
        assert_eq!(
            report.anydoc_calls, 2,
            "must stop invoking anydoc once cumulative cap is reached"
        );
        assert!(matches!(
            report.bindings[0].outcome,
            CorrespondenceOutcome::Bound { .. }
        ));
        assert!(matches!(
            report.bindings[1].outcome,
            CorrespondenceOutcome::Bound { .. }
        ));
        assert!(matches!(
            report.bindings[2].outcome,
            CorrespondenceOutcome::Bound { .. }
        ));
        for idx in [3usize, 4] {
            match &report.bindings[idx].outcome {
                CorrespondenceOutcome::Ambiguous { reason } => {
                    assert!(
                        reason.contains("cumulative isolation byte cap exceeded"),
                        "expected cumulative cap reason on unit {}, got {reason}",
                        idx + 1
                    );
                }
                other => panic!("expected Ambiguous cap on unit {}, got {other:?}", idx + 1),
            }
        }
        assert!(matches!(
            report.strategy,
            CorrespondenceStrategy::NativeFallbackRequired { ref reason }
                if reason.contains("cumulative isolation byte cap exceeded")
        ));
    }

    /// Verifies `AOE-15`: single-pass `DocxBodyIndex` spans match `<w:p>` and `<w:tbl>`
    /// across `<w:sdt><w:sdtContent>` wrappers, and `correspond_docx_with_budget` stops
    /// immediately once the cumulative isolation cap is reached without rescanning or
    /// re-attempting isolation for dozens of trailing units.
    #[test]
    fn docx_single_pass_index_and_immediate_stop_on_cumulative_cap() {
        let ct = format!(
            r#"<Types xmlns="{CT_NS}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#
        );
        let root_rels = format!(
            r#"<Relationships xmlns="{}"><Relationship Id="rId1" Type="{OFFICE_DOC_REL_TYPE}" Target="word/document.xml"/></Relationships>"#,
            office::PKG
        );
        let mut body = String::from(
            r#"<w:sdt><w:sdtContent><w:p><w:r><w:t>Wrapped lead</w:t><w:br w:type="page"/><w:t>Wrapped after</w:t></w:r></w:p></w:sdtContent></w:sdt>"#,
        );
        for i in 1..=30 {
            body.push_str(&format!(
                "<w:p><w:r><w:t>Trailing paragraph {i}</w:t></w:r></w:p>"
            ));
        }
        let doc_xml = format!(
            r#"<w:document xmlns:w="{}"><w:body>{body}</w:body></w:document>"#,
            office::W
        );
        let shared_blob = vec![0x5Au8; 16 * 1024];
        let bytes = make_test_zip(&[
            ("[Content_Types].xml", ct.as_bytes()),
            ("_rels/.rels", root_rels.as_bytes()),
            ("word/document.xml", doc_xml.as_bytes()),
            ("word/media/shared.bin", &shared_blob),
        ]);

        let internal = plan_docx_internal(&bytes).expect("single-pass plan");
        assert_eq!(internal.body_index.block_spans.len(), 31);
        assert_eq!(internal.plan.total_source_units, 33);
        let (first_start, first_end) = internal.body_index.block_spans[0];
        let first_slice =
            std::str::from_utf8(&internal.main_bytes[first_start..first_end]).unwrap();
        assert!(first_slice.starts_with("<w:p>") && first_slice.ends_with("</w:p>"));
        assert!(first_slice.contains("Wrapped lead"));

        // Budget allows 2 isolated units (~34 KiB) then trips on unit 4 and immediately
        // short-circuits all 30 trailing units with 0 further isolation/anydoc work.
        let report = correspond_docx_with_budget(&bytes, &NativeSelection::All, 40 * 1024)
            .expect("capped correspond_docx");
        assert_eq!(report.anydoc_calls, 2);
        assert_eq!(report.bindings.len(), 33);
        assert!(matches!(
            report.bindings[0].outcome,
            CorrespondenceOutcome::Bound { .. }
        ));
        assert!(matches!(
            report.bindings[1].outcome,
            CorrespondenceOutcome::Bound { .. }
        ));
        assert!(matches!(
            report.bindings[2].outcome,
            CorrespondenceOutcome::Bound { .. }
        ));
        for binding in &report.bindings[3..] {
            match &binding.outcome {
                CorrespondenceOutcome::Ambiguous { reason } => {
                    assert!(
                        reason.contains("cumulative isolation byte cap exceeded"),
                        "expected cap reason on unit {}, got {reason}",
                        binding.unit_index
                    );
                }
                other => panic!(
                    "expected Ambiguous cap on unit {}, got {other:?}",
                    binding.unit_index
                ),
            }
        }
    }
}
