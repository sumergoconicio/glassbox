//! Module: glassbox-inspect bounded dBASE (.dbf) header and field-schema reader.
//! File: dbf.rs.
//! Responsibility: Inspect dBASE III/IV/V/FoxPro `.dbf` binary headers and field
//! descriptors without reading any data rows.

use crate::metadata::{
    add_count, add_diagnostic, add_property, add_provenance, add_schema, mark_partial,
};
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EmbeddedMetadataField,
    FactSource, NativeUnit, SchemaKind, SupportStatus,
};
use std::io::{Read, Seek, SeekFrom};

/// Fixed dBASE file header size in bytes.
const DBF_HEADER_BYTES: usize = 32;
/// Fixed dBASE III/IV/V field descriptor size in bytes.
const DBF_FIELD_DESC_BYTES: usize = 32;
/// Maximum dBASE field descriptors retained during bounded header inspection.
const MAX_DBF_FIELDS: usize = 4_096;
/// Maximum dBASE header byte length admitted for bounded schema reads (1 MiB).
const MAX_DBF_HEADER_BYTES: usize = 1 << 20;

/// Reports whether a leading version byte corresponds to a known dBASE / xBase dialect.
fn is_known_dbf_version(version: u8) -> bool {
    matches!(
        version,
        0x02 | 0x03
            | 0x04
            | 0x05
            | 0x30
            | 0x31
            | 0x32
            | 0x43
            | 0x63
            | 0x83
            | 0x8B
            | 0xCB
            | 0xE5
            | 0xF5
            | 0xFB
    )
}

/// Parses the 3-byte dBASE last-update date (`[year_offset, month, day]`).
///
/// Accepts `[0, 0, 0]` zero-filled headers emitted by GDAL/QGIS as `Ok(None)` while
/// validating non-zero month (`1..=12`) and day (`1..=31`) bounds.
fn parse_dbf_update_date(
    year_offset: u8,
    month: u8,
    day: u8,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if year_offset == 0 && month == 0 && day == 0 {
        return Ok(None);
    }
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err("invalid dBASE header update date".into());
    }
    // dBASE stores years since 1900 (some writers wrap 2000+ as 0..99).
    let year = if year_offset >= 70 {
        1900u16 + u16::from(year_offset)
    } else {
        2000u16 + u16::from(year_offset)
    };
    Ok(Some(format!("{year:04}-{month:02}-{day:02}")))
}

/// Parses bounded dBASE field descriptors and enforces the mandatory `0x0D` terminator byte.
///
/// Accepts the raw field-descriptor region (`header_len - 32` bytes). Returns `(columns, capped)`
/// on success, or an error when no `0x0D` field-descriptor terminator is present.
fn parse_dbf_fields(field_bytes: &[u8]) -> Result<(Vec<String>, bool), Box<dyn std::error::Error>> {
    let mut columns = Vec::new();
    let mut offset = 0usize;
    let mut capped = false;
    let mut found_terminator = false;

    while offset < field_bytes.len() {
        if field_bytes[offset] == 0x0D {
            found_terminator = true;
            break;
        }
        if offset + DBF_FIELD_DESC_BYTES > field_bytes.len() {
            break;
        }
        if columns.len() >= MAX_DBF_FIELDS {
            capped = true;
            offset += DBF_FIELD_DESC_BYTES;
            continue;
        }
        let raw_name = &field_bytes[offset..offset + 11];
        let end = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        let name = String::from_utf8_lossy(&raw_name[..end]).trim().to_owned();
        if !name.is_empty() {
            columns.push(name);
        }
        offset += DBF_FIELD_DESC_BYTES;
    }

    if !found_terminator {
        return Err("missing dBASE 0x0D field-descriptor terminator".into());
    }
    Ok((columns, capped))
}

/// Inspects a dBASE (`.dbf`) file header and field descriptors without reading row data.
///
/// Validates the version byte, update date (accepting `[0, 0, 0]` as absent), header/record
/// lengths, mandatory `0x0D` field-array terminator, and physical file capacity against
/// `record_count`. Emits `Record` and `Column` counts plus column names in `structure.names`.
pub(crate) fn inspect_dbf_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    if file_len < (DBF_HEADER_BYTES + 1) as u64 {
        return Err("dBASE file shorter than 33-byte minimum header".into());
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; DBF_HEADER_BYTES];
    reader.read_exact(&mut header)?;

    let version = header[0];
    if !is_known_dbf_version(version) {
        return Err("unrecognized dBASE version byte".into());
    }
    let modified_at = parse_dbf_update_date(header[1], header[2], header[3])?;
    let record_count = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let header_len = u16::from_le_bytes([header[8], header[9]]) as usize;
    let record_len = u16::from_le_bytes([header[10], header[11]]) as usize;

    if header_len < DBF_HEADER_BYTES + 1
        || header_len as u64 > file_len
        || (record_len == 0 && record_count > 0)
    {
        return Err("invalid dBASE header or record byte length".into());
    }
    if header_len > MAX_DBF_HEADER_BYTES {
        return Err("dBASE header length cap exceeded".into());
    }

    let field_region_len = header_len - DBF_HEADER_BYTES;
    let mut field_bytes = vec![0u8; field_region_len];
    reader.read_exact(&mut field_bytes)?;
    let (columns, capped) = parse_dbf_fields(&field_bytes)?;

    let (_, disagreement) =
        crate::detect::format_type(None, Some("dbf"), &metadata.format.extension);
    metadata.format.detected_mime = Some("application/x-dbf".to_owned());
    metadata.format.detected_name = Some("dBASE database table".to_owned());
    metadata.format.bucket = "Spreadsheets".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "dbf-header".to_owned();
    metadata.extraction_support = SupportStatus::IdentificationOnly;

    if let Some(date) = modified_at {
        add_property(
            metadata,
            EmbeddedMetadataField::ModifiedAt,
            date,
            Completeness::Claimed,
        );
    }

    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            format!("dBASE field descriptor scan capped at {MAX_DBF_FIELDS} columns"),
            None,
        );
        mark_partial(metadata);
    }

    let record_count_exceeds_file = if record_count > 0 {
        let data_bytes = file_len.saturating_sub(header_len as u64);
        let max_possible = data_bytes / (record_len as u64);
        u64::from(record_count) > max_possible
    } else {
        false
    };
    if record_count_exceeds_file {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "dbf_record_count_exceeds_file_length",
            "dBASE header record_count exceeds physical file byte capacity",
            None,
        );
        mark_partial(metadata);
    }

    add_count(
        metadata,
        NativeUnit::Record,
        Some(u64::from(record_count)),
        FactSource::NativeStructure,
        if record_count_exceeds_file {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    add_count(
        metadata,
        NativeUnit::Column,
        Some(columns.len() as u64),
        FactSource::NativeStructure,
        if capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    for col in columns {
        add_schema(
            metadata,
            SchemaKind::Column,
            col,
            FactSource::NativeStructure,
        );
    }
    add_provenance(
        metadata,
        "dbf-header",
        "header-and-field-descriptors",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}
