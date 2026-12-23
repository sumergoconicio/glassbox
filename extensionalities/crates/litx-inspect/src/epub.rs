//! Module: glassbox-inspect EPUB package reader.
//! File: epub.rs.
//! Responsibility: Parse EPUB container/OPF metadata, resolve spine XHTML parts, and extract readable text with block/table whitespace boundaries.
use crate::{
    Claim, InspectOptions, InspectReport,
    archive::{Archive, ArchiveError},
    office,
    office_plan::{PlanOmission, RecoveredUnit},
    xml::{self, Content, Node},
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek};

const CONTAINER: &str = "urn:oasis:names:tc:opendocument:xmlns:container";
const OPF: &str = "http://www.idpf.org/2007/opf";
const DC: &str = "http://purl.org/dc/elements/1.1/";
const XHTML: &str = "http://www.w3.org/1999/xhtml";
const EPUB_SPINE_CAP: usize = 4096;
const EPUB_RECOVERY_UNIT_CHAR_CAP: usize = 65_536;

/// Inspects an EPUB archive if `META-INF/container.xml` is present.
///
/// Accepts an open ZIP archive over any seekable reader, destination report, and extraction
/// options. Delegates to [`inspect_from_archive`]. Returns `true` when `META-INF/container.xml`
/// is present (including when container or OPF failures are recorded under stage `"epub"` so
/// downstream archive readers do not run), and `false` when `META-INF/container.xml` is absent.
pub(crate) fn inspect<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> bool {
    inspect_from_archive(archive, report, options)
}

/// Inspects an EPUB package directly from an already-opened [`Archive<R>`].
///
/// Accepts an open ZIP archive over any seekable reader, mutable destination report, and
/// extraction options. Returns `true` when `META-INF/container.xml` is present (recording
/// package failures under `"epub"`), or `false` when absent.
pub(crate) fn inspect_from_archive<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> bool {
    if !archive.names.iter().any(|n| n == "META-INF/container.xml") {
        return false;
    }
    if let Err(error) = inner(archive, report, options) {
        report.error("epub", error);
    }
    true
}

/// Inspects an EPUB package directly from a pinned regular [`File`] descriptor
/// without reopening any pathname.
///
/// Accepts an owned regular [`File`], verified byte length `file_len`, mutable
/// report, and extraction options. Opens the archive via [`Archive::open_file`]
/// and delegates to [`inspect_from_archive`]. Returns `Ok(true)` when EPUB
/// matched, `Ok(false)` when absent, or [`ArchiveError`] on ZIP admission failure.
#[allow(dead_code)]
pub(crate) fn inspect_from_file(
    file: File,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> Result<bool, ArchiveError> {
    let mut archive = Archive::open_file(file, file_len, report)?;
    Ok(inspect_from_archive(&mut archive, report, options))
}

/// Inspects an EPUB package directly from a borrowed byte slice.
///
/// Accepts raw ZIP `bytes`, mutable destination report, and extraction options. Opens the
/// archive via [`Archive::open_bytes`] and delegates to [`inspect_from_archive`]. Returns
/// `Ok(true)` when EPUB matched, `Ok(false)` when absent, or [`ArchiveError`] on ZIP failure.
#[allow(dead_code)]
pub(crate) fn inspect_from_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) -> Result<bool, ArchiveError> {
    let mut archive = Archive::open_bytes(bytes, report)?;
    Ok(inspect_from_archive(&mut archive, report, options))
}

/// Parses EPUB package structure and extracts selected native spine items.
///
/// Accepts an open archive over any seekable reader, destination report, and extraction controls.
/// Returns unit after metadata and selected XHTML text. Invalid packages, missing parts,
/// unsupported spine media, and unsatisfiable selections return reader errors; individual
/// selected-item failures remain partial-output diagnostics.
fn inner<R: Read + Seek>(
    archive: &mut Archive<R>,
    report: &mut InspectReport,
    options: &InspectOptions,
) -> xml::Result<()> {
    let container = office::read_xml(archive, "META-INF/container.xml")?;
    if !container.is(CONTAINER, "container") {
        return Err("invalid EPUB container namespace/root".into());
    }
    let package = container
        .descendants(CONTAINER, "rootfile")
        .into_iter()
        .find(|n| n.attr("media-type") == Some("application/oebps-package+xml"))
        .ok_or("EPUB has no OPF rootfile")?;
    let path = resolve(
        "",
        package
            .attr("full-path")
            .ok_or("missing EPUB rootfile path")?,
    )?;
    let root = office::read_xml(archive, &path)?;
    if !root.is(OPF, "package") {
        return Err("invalid OPF namespace/root".into());
    }
    office::identify(report, "epub", "application/epub+zip", "EPUB ebook");
    let mut cover_id = None;
    if let Some(metadata) = root.children().find(|n| n.is(OPF, "metadata")) {
        for node in metadata.children() {
            if node.ns == DC {
                let value = node.text();
                if !value.trim().is_empty() {
                    report.claims.push(Claim {
                        key: if node.name == "creator" {
                            "author".into()
                        } else {
                            node.name.clone()
                        },
                        value,
                        source: "container_metadata",
                    });
                }
            }
            if node.is(OPF, "meta") && node.attr("name") == Some("cover") {
                cover_id = node.attr("content");
            }
        }
    }
    let manifest = root
        .children()
        .find(|n| n.is(OPF, "manifest"))
        .ok_or("missing EPUB manifest")?;
    let mut items = BTreeMap::new();
    for item in manifest.children().filter(|n| n.is(OPF, "item")) {
        if items.len() >= 4096 {
            return Err("EPUB manifest item cap exceeded".into());
        }
        let id = item.attr("id").ok_or("manifest item has no id")?;
        if items.insert(id, item).is_some() {
            return Err("duplicate EPUB manifest id".into());
        }
    }
    let spine = root
        .children()
        .find(|n| n.is(OPF, "spine"))
        .ok_or("missing EPUB spine")?;
    let references: Vec<_> = spine.children().filter(|n| n.is(OPF, "itemref")).collect();
    if references.len() > 4096 {
        return Err("EPUB spine cap exceeded".into());
    }
    report.counts.spine_items = Some(references.len());
    if let Some(selection) = &options.native_selection {
        let plan = crate::selection::begin(
            report,
            selection,
            crate::reports::NativeUnit::SpineItem,
            references.len() as u64,
        )?;
        for (index, reference) in references.into_iter().enumerate() {
            let number = index as u64 + 1;
            if !plan.contains(number) {
                continue;
            }
            let mut href_for_diag: Option<String> = None;
            let result = (|| -> xml::Result<()> {
                let item = items
                    .get(reference.attr("idref").ok_or("spine item has no idref")?)
                    .ok_or("spine references missing manifest item")?;
                href_for_diag = item.attr("href").map(str::to_string);
                let (href, part, content) = load_spine_item_xhtml(archive, &path, item)?;
                let mut text = String::new();
                visible(&content, &mut text);
                if text.trim().is_empty() {
                    return Err("empty EPUB spine item".into());
                }
                let mut unit = crate::selection::text_unit(
                    number,
                    crate::reports::NativeUnit::SpineItem,
                    Some(part),
                    text,
                    crate::reports::ContentOrigin::Native,
                );
                unit.marker_index = Some(number);
                unit.label = (!href.is_empty()).then_some(href);
                report.native_units.push(unit);
                Ok(())
            })();
            if let Err(error) = result {
                let detail = match href_for_diag {
                    Some(href) => format!("spine item {number} ({href}): {error}"),
                    None => format!("spine item {number}: {error}"),
                };
                report.error("epub_text", detail);
            }
        }
    } else {
        let partial = references.len() > options.text_unit_limit();
        for reference in references.into_iter().take(options.text_unit_limit()) {
            let result = (|| -> xml::Result<()> {
                let item = items
                    .get(reference.attr("idref").ok_or("spine item has no idref")?)
                    .ok_or("spine references missing manifest item")?;
                let (_, _, content) = load_spine_item_xhtml(archive, &path, item)?;
                let mut text = String::new();
                visible(&content, &mut text);
                crate::markdown::xhtml(&content, report, options);
                report.append_text(&text, options.max_chars);
                Ok(())
            })();
            if let Err(error) = result {
                report.error("epub_text", error);
            }
        }
        report.text.truncated |= partial;
    }
    if options.thumbnail.is_some() {
        let cover = cover_id.and_then(|id| items.get(id).copied()).or_else(|| {
            items.values().copied().find(|n| {
                n.attr("properties")
                    .unwrap_or("")
                    .split_whitespace()
                    .any(|p| p == "cover-image")
            })
        });
        if let Some(cover) = cover {
            let result = (|| -> xml::Result<()> {
                let part = resolve(&path, cover.attr("href").ok_or("missing cover href")?)?;
                let bytes = archive.read(&part)?.ok_or("missing EPUB cover part")?;
                crate::thumbnail::write(std::io::Cursor::new(bytes), "embedded", options, report);
                Ok(())
            })();
            if let Err(error) = result {
                report.error("thumbnail", error);
            }
        }
    }
    Ok(())
}

/// Reports whether an EPUB manifest `media-type` attribute is a supported XHTML/HTML spine type.
///
/// Accepts an optional `media-type` attribute slice. Returns `true` for
/// `"application/xhtml+xml"` and `"text/html"`, and `false` otherwise. Cannot fail.
fn is_supported_spine_media_type(media_type: Option<&str>) -> bool {
    matches!(media_type, Some("application/xhtml+xml" | "text/html"))
}

/// Reports whether a parsed EPUB spine root element is a valid XHTML or un-namespaced HTML root.
///
/// Accepts the parsed root [`Node`] and its manifest `media-type`. Accepts the XHTML namespace
/// `<html>` root for any supported spine media type, and accepts an un-namespaced `<html>` root
/// (matching ASCII case-insensitively) for supported `application/xhtml+xml` and `text/html`
/// spine items. Cannot fail.
fn is_valid_spine_root(content: &Node, media_type: Option<&str>) -> bool {
    if content.is(XHTML, "html") {
        return true;
    }
    content.ns.is_empty()
        && content.name.eq_ignore_ascii_case("html")
        && is_supported_spine_media_type(media_type)
}

/// Loads, parses, and validates one EPUB spine item using the shared media-type and root checks.
///
/// Accepts a mutable [`Archive<R>`], resolved OPF package path, and manifest `<item>` [`Node`].
/// Returns `(raw_href, resolved_part, parsed_root_node)` or an error if the href is missing,
/// the media type is unsupported, the archive part is absent/unreadable, or the root element
/// is not a valid XHTML/HTML `<html>` node.
fn load_spine_item_xhtml<R: Read + Seek>(
    archive: &mut Archive<R>,
    opf_path: &str,
    item: &Node,
) -> xml::Result<(String, String, Node)> {
    let href = item.attr("href").ok_or("missing spine href")?;
    let media_type = item.attr("media-type");
    if !is_supported_spine_media_type(media_type) {
        return Err("unsupported EPUB spine media type; only XHTML text is extracted".into());
    }
    let part = resolve(opf_path, href)?;
    let bytes = archive
        .read(&part)?
        .ok_or_else(|| format!("missing EPUB spine part {part}"))?;
    let content = xml::parse_xhtml(&bytes)?;
    if !is_valid_spine_root(&content, media_type) {
        return Err("invalid EPUB XHTML root".into());
    }
    Ok((href.to_string(), part, content))
}

/// Resolves an EPUB relative href against `base` after stripping fragments and percent-decoding.
///
/// Accepts the base package part path and raw href string. Returns the safe
/// archive-internal path or an error when decoding fails or the path escapes
/// the package root.
fn resolve(base: &str, target: &str) -> xml::Result<String> {
    let target = target.split('#').next().unwrap_or("");
    let decoded = percent_encoding::percent_decode_str(target).decode_utf8()?;
    office::resolve_part(base, &decoded)
}

/// Appends visible XHTML text from `node` to `out`, preserving readable
/// boundary whitespace across block elements and table cells.
///
/// Accepts a parsed XHTML element node and mutable destination string. Returns
/// unit after appending visible descendant text while skipping `head`,
/// `script`, and `style` subtrees. Emits a trailing `\n` after block elements
/// (when `out` is non-empty and does not already end with `\n`) and `\t` after
/// `td`/`th` cells (when `out` is non-empty and does not already end with
/// `\n`, `\t`, or `' '`). Performs no I/O and cannot fail.
fn visible(node: &Node, out: &mut String) {
    if matches!(node.name.as_str(), "head" | "script" | "style") {
        return;
    }
    for child in &node.content {
        match child {
            Content::Text(t) => out.push_str(t),
            Content::Element(n) => visible(n, out),
        }
    }
    if matches!(
        node.name.as_str(),
        "p" | "div"
            | "br"
            | "li"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "section"
            | "article"
            | "header"
            | "footer"
            | "nav"
            | "aside"
            | "blockquote"
            | "pre"
            | "tr"
            | "dt"
            | "dd"
            | "figure"
            | "figcaption"
            | "hr"
    ) && !out.is_empty()
        && !out.ends_with('\n')
    {
        if node.name == "tr" && out.ends_with('\t') {
            out.pop();
        }
        out.push('\n');
    } else if matches!(node.name.as_str(), "td" | "th")
        && !out.is_empty()
        && !out.ends_with(['\n', '\t', ' '])
    {
        out.push('\t');
    }
}

/// Recovers selected EPUB spine chapters directly from an already-admitted
/// [`Archive<R>`] without reopening any pathname.
///
/// Accepts a mutable [`Archive<R>`], sorted unique 1-based `requested` spine
/// ordinals, and `per_unit_char_cap` (clamped to [`EPUB_RECOVERY_UNIT_CHAR_CAP`]).
/// Enumerates OPF `<manifest>` and `<spine>` in exact spine order, preserves
/// original 1-based chapter ordinals, resolved `source_part`, and raw `href`
/// labels across empty/missing/unreadable earlier spine items, and records
/// explicit omissions with original ordinal and href for any unrecoverable item.
/// Returns `(recovered_units, omissions)` or an error if container/OPF XML is invalid.
pub(crate) fn recover_epub_from_archive<R: Read + Seek>(
    archive: &mut Archive<R>,
    requested: &BTreeSet<usize>,
    per_unit_char_cap: usize,
) -> Result<(Vec<RecoveredUnit>, Vec<PlanOmission>), String> {
    let container = office::read_xml(archive, "META-INF/container.xml")
        .map_err(|error| format!("invalid EPUB container.xml: {error}"))?;
    if !container.is(CONTAINER, "container") {
        return Err("invalid EPUB container namespace/root".into());
    }
    let package = container
        .descendants(CONTAINER, "rootfile")
        .into_iter()
        .find(|n| n.attr("media-type") == Some("application/oebps-package+xml"))
        .ok_or_else(|| "EPUB has no OPF rootfile".to_string())?;
    let opf_path = resolve(
        "",
        package
            .attr("full-path")
            .ok_or_else(|| "missing EPUB rootfile path".to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let root = office::read_xml(archive, &opf_path)
        .map_err(|error| format!("invalid EPUB OPF package: {error}"))?;
    if !root.is(OPF, "package") {
        return Err("invalid OPF namespace/root".into());
    }
    let manifest = root
        .children()
        .find(|n| n.is(OPF, "manifest"))
        .ok_or_else(|| "missing EPUB manifest".to_string())?;
    let mut items = BTreeMap::new();
    for item in manifest.children().filter(|n| n.is(OPF, "item")) {
        if items.len() >= EPUB_SPINE_CAP {
            return Err("EPUB manifest item cap exceeded".into());
        }
        let id = item
            .attr("id")
            .ok_or_else(|| "manifest item has no id".to_string())?;
        if items.insert(id, item).is_some() {
            return Err("duplicate EPUB manifest id".into());
        }
    }
    let spine = root
        .children()
        .find(|n| n.is(OPF, "spine"))
        .ok_or_else(|| "missing EPUB spine".to_string())?;
    let references: Vec<_> = spine.children().filter(|n| n.is(OPF, "itemref")).collect();
    let total_spine = references.len().min(EPUB_SPINE_CAP);
    let capped_spine = references.len() > EPUB_SPINE_CAP;
    let clamped_cap = per_unit_char_cap.min(EPUB_RECOVERY_UNIT_CHAR_CAP);

    let mut recovered = Vec::new();
    let mut omissions = Vec::new();

    for &unit_index in requested {
        if unit_index == 0 || unit_index > total_spine {
            let (code, reason) = if capped_spine && unit_index > EPUB_SPINE_CAP {
                (
                    "epub_spine_cap_exceeded",
                    format!("EPUB spine recovery capped at {EPUB_SPINE_CAP} items"),
                )
            } else {
                (
                    "epub_spine_ordinal_out_of_range",
                    format!("EPUB spine item {unit_index} is outside spine length"),
                )
            };
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(opf_path.clone()),
                code: code.into(),
                reason,
            });
            continue;
        }
        let reference = references[unit_index - 1];
        let Some(idref) = reference.attr("idref") else {
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "epub_missing_idref".into(),
                reason: format!("spine item {unit_index} has no idref"),
            });
            continue;
        };
        let Some(item) = items.get(idref) else {
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "epub_missing_manifest_item".into(),
                reason: format!("spine item {unit_index} references missing manifest id {idref}"),
            });
            continue;
        };
        let raw_href = item.attr("href").unwrap_or("");
        let label = (!raw_href.is_empty()).then(|| raw_href.to_string());
        let resolved_part = if raw_href.is_empty() {
            None
        } else {
            resolve(&opf_path, raw_href).ok()
        };
        let media_type = item.attr("media-type").unwrap_or("");
        if !is_supported_spine_media_type(Some(media_type)) {
            omissions.push(PlanOmission {
                unit_index,
                source_part: resolved_part,
                code: "epub_unsupported_media_type".into(),
                reason: format!(
                    "spine item {unit_index} ({raw_href}) has unsupported media type {media_type}"
                ),
            });
            continue;
        }
        let Some(part) = resolved_part else {
            omissions.push(PlanOmission {
                unit_index,
                source_part: None,
                code: "epub_invalid_href".into(),
                reason: format!("spine item {unit_index} has invalid href {raw_href:?}"),
            });
            continue;
        };
        let bytes = match archive.read(&part) {
            Ok(Some(data)) => data,
            Ok(None) => {
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: Some(part.clone()),
                    code: "epub_missing_spine_part".into(),
                    reason: format!("missing EPUB spine part {part} ({raw_href})"),
                });
                continue;
            }
            Err(error) => {
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: Some(part.clone()),
                    code: "epub_unreadable_spine_part".into(),
                    reason: format!("failed to read EPUB spine part {part} ({raw_href}): {error}"),
                });
                continue;
            }
        };
        let content = match xml::parse_xhtml(&bytes) {
            Ok(node) => node,
            Err(error) => {
                omissions.push(PlanOmission {
                    unit_index,
                    source_part: Some(part.clone()),
                    code: "epub_unreadable_spine_part".into(),
                    reason: format!("unreadable EPUB spine part {part} ({raw_href}): {error}"),
                });
                continue;
            }
        };
        if !is_valid_spine_root(&content, Some(media_type)) {
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(part.clone()),
                code: "epub_invalid_xhtml_root".into(),
                reason: format!("EPUB spine part {part} ({raw_href}) has invalid XHTML root"),
            });
            continue;
        }
        let mut raw_text = String::new();
        visible(&content, &mut raw_text);
        if raw_text.trim().is_empty() {
            omissions.push(PlanOmission {
                unit_index,
                source_part: Some(part.clone()),
                code: "epub_empty_spine_item".into(),
                reason: format!("EPUB spine item {unit_index} ({raw_href}) has empty body"),
            });
            continue;
        }
        let total_chars = raw_text.chars().count();
        let truncated = total_chars > clamped_cap;
        let text = if truncated {
            raw_text.chars().take(clamped_cap).collect()
        } else {
            raw_text
        };
        recovered.push(RecoveredUnit {
            unit_index,
            unit_kind: crate::reports::NativeUnit::SpineItem,
            source_part: Some(part),
            marker_index: Some(unit_index),
            label,
            text,
            notes_text: None,
            rows: None,
            truncated,
        });
    }

    Ok((recovered, omissions))
}

/// Recovers selected EPUB spine chapters directly from a pinned [`File`]
/// descriptor via [`Archive::audit_file`] without reopening any pathname.
///
/// Accepts an owned regular [`File`], verified `file_len`, sorted unique 1-based
/// `requested` spine ordinals, and `per_unit_char_cap`. Returns
/// `(recovered_units, omissions)` or an error if ZIP admission or container/OPF
/// parsing fails.
#[allow(dead_code)]
pub(crate) fn recover_epub_from_file(
    file: File,
    file_len: u64,
    requested: &BTreeSet<usize>,
    per_unit_char_cap: usize,
) -> Result<(Vec<RecoveredUnit>, Vec<PlanOmission>), String> {
    let (mut archive, _) = Archive::audit_file(file, file_len)
        .map_err(|error| format!("pinned ZIP admission failed: {error}"))?;
    recover_epub_from_archive(&mut archive, requested, per_unit_char_cap)
}

/// Recovers selected EPUB spine chapters directly from a borrowed byte slice via
/// [`Archive::audit_bytes`].
///
/// Accepts raw package `bytes`, sorted unique 1-based `requested` spine ordinals,
/// and `per_unit_char_cap`. Returns `(recovered_units, omissions)` or an error if
/// ZIP admission or container/OPF parsing fails.
#[allow(dead_code)]
pub(crate) fn recover_epub_from_bytes(
    bytes: &[u8],
    requested: &BTreeSet<usize>,
    per_unit_char_cap: usize,
) -> Result<(Vec<RecoveredUnit>, Vec<PlanOmission>), String> {
    let (mut archive, _) = Archive::audit_bytes(bytes)
        .map_err(|error| format!("byte ZIP admission failed: {error}"))?;
    recover_epub_from_archive(&mut archive, requested, per_unit_char_cap)
}
