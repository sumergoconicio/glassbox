//! Module: glassbox-inspect bounded CAD metadata readers.
//! File: cad.rs.
//! Responsibility: Inspect IFC (.ifc), STEP (.stp/.step), IGES (.igs/.iges), and
//! DXF (.dxf) files via bounded header and section scans without extracting geometry
//! coordinates or emitting model prose.

use crate::metadata::{
    add_count, add_diagnostic, add_property, add_provenance, add_schema, mark_partial,
};
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EmbeddedMetadataField,
    FactSource, NativeUnit, SchemaKind, SupportStatus,
};
use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};

/// Maximum bytes read for bounded ASCII/binary CAD structural scanning (16 MiB).
const MAX_CAD_SCAN_BYTES: usize = 16 << 20;
/// Maximum header slice inspected for ISO-10303-21 `HEADER;` metadata (64 KiB).
const MAX_STEP_HEADER_BYTES: usize = 64 << 10;
/// Maximum unique DXF `SECTION` names retained in `structure.names`.
const MAX_DXF_SECTIONS: usize = 128;
/// Maximum character length retained for DXF `$ACADVER` and `SECTION` identifiers.
const MAX_DXF_NAME_CHARS: usize = 64;
/// Standard 22-byte AutoCAD Binary DXF sentinel header.
const BINARY_DXF_MAGIC: &[u8] = b"AutoCAD Binary DXF\r\n\x1a\0";

/// Returns a prefix of `text` bounded to at most `max_bytes`, floored to a valid UTF-8 char boundary.
fn bounded_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    let mut end = text.len().min(max_bytes);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Sets confirmed 3D CAD format identity while preserving the literal filename suffix.
fn identify_cad(
    metadata: &mut DocumentMetadata,
    canonical_ext: &str,
    mime: &str,
    name: &str,
    detector: &str,
) {
    let (_, disagreement) =
        crate::detect::format_type(None, Some(canonical_ext), &metadata.format.extension);
    metadata.format.detected_mime = Some(mime.to_owned());
    metadata.format.detected_name = Some(name.to_owned());
    metadata.format.bucket = "3D CAD".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = detector.to_owned();
}

/// Inspects an ISO-10303-21 STEP (`.stp`/`.step`) or IFC (`.ifc`) file boundedly.
///
/// Validates the `ISO-10303-21;` magic token, extracts `FILE_SCHEMA` and allowlisted
/// `FILE_NAME` metadata from the bounded `HEADER;` section, and counts `DATA;` entity
/// instances (`#123=...`) within the 16 MiB scan window without reading geometry points.
pub(crate) fn inspect_step_or_ifc_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_CAD_SCAN_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_CAD_SCAN_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_CAD_SCAN_BYTES;
    if capped {
        buf.truncate(MAX_CAD_SCAN_BYTES);
    }

    let text = String::from_utf8_lossy(&buf);
    let trimmed = text.trim_start_matches('\u{feff}').trim_start();
    if !trimmed.starts_with("ISO-10303-21;") {
        return Err("missing ISO-10303-21; header magic".into());
    }

    let header_slice = bounded_utf8_prefix(trimmed, MAX_STEP_HEADER_BYTES);
    let schema_name = extract_step_file_schema(header_slice);
    let is_ifc = schema_name
        .as_deref()
        .is_some_and(|s| s.to_ascii_uppercase().starts_with("IFC"))
        || metadata.format.extension == "ifc";

    if is_ifc {
        identify_cad(
            metadata,
            "ifc",
            "application/x-step",
            "Industry Foundation Classes (IFC)",
            "iso-10303-21",
        );
    } else {
        identify_cad(
            metadata,
            "step",
            "model/step",
            "STEP 3D CAD (ISO 10303-21)",
            "iso-10303-21",
        );
    }
    metadata.extraction_support = SupportStatus::IdentificationOnly;

    if let Some(schema) = schema_name {
        add_schema(
            metadata,
            SchemaKind::Document,
            format!("schema:{schema}"),
            FactSource::NativeStructure,
        );
    }

    if let Some((title, created, author, originating_system)) = extract_step_file_name(header_slice)
    {
        if let Some(t) = title.filter(|s| !s.is_empty()) {
            add_property(
                metadata,
                EmbeddedMetadataField::Title,
                t,
                Completeness::Exact,
            );
        }
        if let Some(c) = created.filter(|s| !s.is_empty()) {
            add_property(
                metadata,
                EmbeddedMetadataField::CreatedAt,
                c,
                Completeness::Exact,
            );
        }
        if let Some(a) = author.filter(|s| !s.is_empty()) {
            add_property(
                metadata,
                EmbeddedMetadataField::Author,
                a,
                Completeness::Exact,
            );
        }
        if let Some(app) = originating_system.filter(|s| !s.is_empty()) {
            add_property(
                metadata,
                EmbeddedMetadataField::Application,
                app,
                Completeness::Exact,
            );
        }
    }

    let mut entity_count = 0u64;
    let mut in_data = false;
    for line in trimmed.lines() {
        let l = line.trim_start();
        if l.starts_with("DATA;") {
            in_data = true;
            continue;
        }
        if l.starts_with("ENDSEC;") && in_data {
            in_data = false;
            continue;
        }
        if in_data && l.starts_with('#') && l.contains('=') {
            entity_count += 1;
        }
    }

    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "ISO-10303-21 entity count capped at 16 MiB scan window",
            None,
        );
        mark_partial(metadata);
    }
    add_count(
        metadata,
        NativeUnit::Record,
        Some(entity_count),
        FactSource::NativeStructure,
        if capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    add_provenance(
        metadata,
        "iso-10303-21",
        "header-and-entity-scan",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Extracts the first quoted schema identifier from a STEP/IFC `FILE_SCHEMA(('...'));` entry.
fn extract_step_file_schema(header: &str) -> Option<String> {
    let idx = header.find("FILE_SCHEMA")?;
    let rest = &header[idx..];
    let semi = rest.find(';')?;
    let stmt = &rest[..semi];
    let first_quote = stmt.find('\'')?;
    let after = &stmt[first_quote + 1..];
    let end_quote = after.find('\'')?;
    let schema = after[..end_quote].trim();
    (!schema.is_empty()).then(|| schema.to_owned())
}

/// Extracts bounded `(name, timestamp, author, originating_system)` from `FILE_NAME(...)`.
#[allow(clippy::type_complexity)]
fn extract_step_file_name(
    header: &str,
) -> Option<(
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
)> {
    let idx = header.find("FILE_NAME")?;
    let rest = &header[idx..];
    let semi = rest.find(';')?;
    let stmt = &rest[..semi];
    let mut quoted = Vec::new();
    let mut chars = stmt.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\'' {
            let mut val = String::new();
            while let Some(inner) = chars.next() {
                if inner == '\'' {
                    if chars.peek() == Some(&'\'') {
                        chars.next();
                        val.push('\'');
                    } else {
                        break;
                    }
                } else if val.len() < 256 {
                    val.push(inner);
                }
            }
            quoted.push(val.trim().to_owned());
            if quoted.len() >= 8 {
                break;
            }
        }
    }
    if quoted.is_empty() {
        return None;
    }
    let title = quoted.first().cloned();
    let timestamp = quoted.get(1).cloned();
    let author = quoted.get(2).cloned();
    // FILE_NAME(name, time_stamp, (author), (org), preprocessor_version, originating_system, authorization)
    let originating = quoted.get(5).cloned().or_else(|| quoted.get(4).cloned());
    Some((title, timestamp, author, originating))
}

/// Inspects an IGES (`.igs`/`.iges`) 80-column fixed-width CAD file boundedly.
///
/// Verifies 80-column section codes (`S`, `G`, `D`, `P`, `T` at column 73) and counts
/// directory entries (2 lines per IGES entity) without decoding geometric parameter data.
pub(crate) fn inspect_iges_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_CAD_SCAN_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_CAD_SCAN_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_CAD_SCAN_BYTES;
    if capped {
        buf.truncate(MAX_CAD_SCAN_BYTES);
    }

    let text = String::from_utf8_lossy(&buf);
    let mut s_lines = 0u64;
    let mut g_lines = 0u64;
    let mut d_lines = 0u64;
    let mut p_lines = 0u64;
    let mut t_lines = 0u64;
    let mut valid_lines = 0u64;
    let mut total_lines = 0u64;

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        total_lines += 1;
        let bytes = line.as_bytes();
        if bytes.len() >= 73 && bytes.len() <= 81 {
            let section = bytes[72] as char;
            let seq = std::str::from_utf8(&bytes[73..]).unwrap_or("").trim();
            if !seq.is_empty() && seq.bytes().all(|b| b.is_ascii_digit()) {
                match section {
                    'S' => {
                        s_lines += 1;
                        valid_lines += 1;
                    }
                    'G' => {
                        g_lines += 1;
                        valid_lines += 1;
                    }
                    'D' => {
                        d_lines += 1;
                        valid_lines += 1;
                    }
                    'P' => {
                        p_lines += 1;
                        valid_lines += 1;
                    }
                    'T' => {
                        t_lines += 1;
                        valid_lines += 1;
                    }
                    _ => {}
                }
            }
        }
    }

    if valid_lines == 0 || (g_lines == 0 && s_lines == 0) || valid_lines * 2 < total_lines {
        return Err("invalid IGES 80-column section structure".into());
    }

    let ext = if metadata.format.extension == "igs" {
        "igs"
    } else {
        "iges"
    };
    identify_cad(
        metadata,
        ext,
        "model/iges",
        "Initial Graphics Exchange Specification (IGES)",
        "iges-sections",
    );
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    for (label, count) in [
        ("section:S", s_lines),
        ("section:G", g_lines),
        ("section:D", d_lines),
        ("section:P", p_lines),
        ("section:T", t_lines),
    ] {
        if count > 0 {
            add_schema(
                metadata,
                SchemaKind::Document,
                label,
                FactSource::NativeStructure,
            );
        }
    }
    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "IGES entity scan capped at 16 MiB window",
            None,
        );
        mark_partial(metadata);
    }
    // Every IGES entity occupies exactly two Directory Entry (`D`) lines.
    add_count(
        metadata,
        NativeUnit::Record,
        Some(d_lines / 2),
        FactSource::NativeStructure,
        if capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    add_provenance(
        metadata,
        "iges-sections",
        "80-column-section-scan",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Inspects an AutoCAD DXF (`.dxf`, ASCII or Binary) file boundedly.
///
/// Validates the binary sentinel or ASCII `0 / SECTION` structure, records `$ACADVER`
/// and observed top-level section names (`HEADER`, `TABLES`, `BLOCKS`, `ENTITIES`),
/// and stays strictly content-free (`IdentificationOnly`).
pub(crate) fn inspect_dxf_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 22];
    if file_len >= 22 && reader.read_exact(&mut magic).is_ok() && magic == BINARY_DXF_MAGIC {
        identify_cad(
            metadata,
            "dxf",
            "image/vnd.dxf",
            "AutoCAD Binary DXF",
            "dxf-binary-header",
        );
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        add_schema(
            metadata,
            SchemaKind::Document,
            "dxf:binary",
            FactSource::NativeStructure,
        );
        add_provenance(
            metadata,
            "dxf-binary-header",
            "magic-probe",
            FactSource::NativeStructure,
        );
        let _ = reader.seek(SeekFrom::Start(0));
        return Ok(());
    }

    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_CAD_SCAN_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_CAD_SCAN_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_CAD_SCAN_BYTES;
    if capped {
        buf.truncate(MAX_CAD_SCAN_BYTES);
    }

    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.lines().map(|l| l.trim());
    let mut sections = BTreeSet::new();
    let mut acadver: Option<String> = None;
    let mut entities = 0u64;
    let mut in_entities = false;
    let mut saw_section = false;

    while let Some(code) = lines.next() {
        let Some(val) = lines.next() else {
            break;
        };
        if code == "0" && val == "SECTION" {
            saw_section = true;
            if let (Some(c2), Some(sec_name)) = (lines.next(), lines.next())
                && c2 == "2"
                && !sec_name.is_empty()
            {
                let upper =
                    crate::opml::truncate_chars(&sec_name.to_ascii_uppercase(), MAX_DXF_NAME_CHARS);
                in_entities = upper == "ENTITIES";
                if sections.len() < MAX_DXF_SECTIONS {
                    sections.insert(upper);
                }
            }
        } else if code == "0" && val == "ENDSEC" {
            in_entities = false;
        } else if code == "9" && val == "$ACADVER" {
            if let (Some(c2), Some(ver)) = (lines.next(), lines.next())
                && c2 == "1"
                && !ver.is_empty()
            {
                acadver = Some(crate::opml::truncate_chars(ver, MAX_DXF_NAME_CHARS));
            }
        } else if in_entities && code == "0" && val != "EOF" && !val.is_empty() {
            entities += 1;
        }
    }

    if !saw_section {
        return Err("missing ASCII DXF SECTION group pair".into());
    }

    identify_cad(
        metadata,
        "dxf",
        "image/vnd.dxf",
        "AutoCAD ASCII DXF",
        "dxf-ascii-sections",
    );
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    if let Some(ver) = acadver {
        add_schema(
            metadata,
            SchemaKind::Document,
            format!("acadver:{ver}"),
            FactSource::NativeStructure,
        );
    }
    for sec in sections {
        add_schema(
            metadata,
            SchemaKind::Document,
            format!("section:{sec}"),
            FactSource::NativeStructure,
        );
    }
    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "ASCII DXF entity scan capped at 16 MiB window",
            None,
        );
        mark_partial(metadata);
    }
    add_count(
        metadata,
        NativeUnit::Record,
        Some(entities),
        FactSource::NativeStructure,
        if capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    add_provenance(
        metadata,
        "dxf-ascii-sections",
        "group-pair-scan",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}
