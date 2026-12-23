//! Module: glassbox-inspect bounded WordPerfect (.wpd, .wp, .wp5, .wp6) metadata reader.
//! File: wordperfect.rs.
//! Responsibility: Inspect WordPerfect 5.x/6.x+ binary headers (raw `\xFFWPC` or OLE2
//! `PerfectOffice_MAIN`) and encryption flags without extracting body prose
//! (`readiness.extractable = identification_only`). Pure Rust and `wasm32`-safe.

use crate::metadata::{add_count, add_diagnostic, add_provenance, add_schema};
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EncryptionStatus,
    FactSource, NativeUnit, SupportStatus,
};
use std::io::{Read, Seek, SeekFrom};

/// Standard 4-byte WordPerfect binary prefix magic (`\xFFWPC`).
pub(crate) const WPC_MAGIC: [u8; 4] = [0xFF, 0x57, 0x50, 0x43];
/// Minimum 16-byte WordPerfect prefix header size.
const WPC_HEADER_BYTES: usize = 16;

/// Parsed 16-byte WordPerfect prefix header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WpdHeader {
    pub(crate) major_version: u8,
    pub(crate) minor_version: u8,
    pub(crate) encryption_key: u16,
}

impl WpdHeader {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < WPC_HEADER_BYTES {
            return Err("WordPerfect header shorter than 16 bytes");
        }
        if bytes[0..4] != WPC_MAGIC {
            return Err("missing WordPerfect \\xFFWPC magic signature");
        }
        let file_type = bytes[9];
        if file_type != 0x0A {
            return Err("WordPerfect file is not a document (file_type != 0x0A)");
        }
        Ok(Self {
            major_version: bytes[10],
            minor_version: bytes[11],
            encryption_key: u16::from_le_bytes([bytes[12], bytes[13]]),
        })
    }

    pub(crate) fn is_encrypted(self) -> bool {
        self.encryption_key != 0
    }

    pub(crate) fn version_label(self) -> String {
        match self.major_version {
            0 => format!("wp:5.{}", self.minor_version),
            2 => format!("wp:6.{}", self.minor_version),
            other => format!("wp:unknown-{other}.{}", self.minor_version),
        }
    }
}

/// Checks whether a seekable reader starts with the 4-byte `\xFFWPC` header.
pub(crate) fn is_wpc_header_from_reader<R: Read + Seek>(reader: &mut R, file_len: u64) -> bool {
    if file_len < WPC_HEADER_BYTES as u64 {
        return false;
    }
    if reader.seek(SeekFrom::Start(0)).is_err() {
        return false;
    }
    let mut magic = [0u8; 4];
    let matched = reader.read_exact(&mut magic).is_ok() && magic == WPC_MAGIC;
    let _ = reader.seek(SeekFrom::Start(0));
    matched
}

/// Checks whether OLE2 root stream names include a WordPerfect `PerfectOffice_MAIN` stream.
pub(crate) fn is_ole_wordperfect_streams(stream_names: &[String]) -> bool {
    stream_names
        .iter()
        .any(|name| name.eq_ignore_ascii_case("PerfectOffice_MAIN"))
}

/// Reads only the leading prefix bytes of a raw or OLE2-wrapped WordPerfect document.
fn read_wpd_prefix<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<Vec<u8>, String> {
    if file_len > crate::binary::MAX_PHYSICAL_BYTES {
        return Err("WordPerfect physical byte cap exceeded".into());
    }
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("failed to seek WordPerfect input: {e}"))?;
    let mut prefix = [0u8; 8];
    let n = reader
        .read(&mut prefix)
        .map_err(|e| format!("failed to read WordPerfect header: {e}"))?;
    reader
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("failed to rewind WordPerfect input: {e}"))?;

    if n >= 8 && prefix == crate::legacy_office::OLE_MAGIC {
        let mut ole = cfb::CompoundFile::open(&mut *reader)
            .map_err(|e| format!("invalid OLE2 WordPerfect container: {e}"))?;
        let stream = ole
            .open_stream("/PerfectOffice_MAIN")
            .map_err(|_| "OLE2 container missing PerfectOffice_MAIN stream".to_owned())?;
        let mut buf = Vec::with_capacity(64);
        stream
            .take(64)
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read PerfectOffice_MAIN prefix: {e}"))?;
        return Ok(buf);
    }

    let mut buf = Vec::with_capacity(64);
    reader
        .take(64)
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read WordPerfect header: {e}"))?;
    Ok(buf)
}

/// Inspects a WordPerfect (`.wpd`, `.wp`, `.wp5`, `.wp6`) file boundedly (`identification_only`).
pub(crate) fn inspect_wordperfect_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    let prefix_bytes = read_wpd_prefix(reader, file_len)?;
    let header = WpdHeader::parse(&prefix_bytes)?;

    let canonical_ext = match metadata.format.extension.as_str() {
        "wp" => "wp",
        "wp5" => "wp5",
        "wp6" => "wp6",
        _ => "wpd",
    };
    let (_, disagreement) =
        crate::detect::format_type(None, Some(canonical_ext), &metadata.format.extension);
    metadata.format.detected_mime = Some("application/vnd.wordperfect".to_owned());
    metadata.format.detected_name = Some("WordPerfect Document".to_owned());
    metadata.format.bucket = "Office Docs".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "wpc-header".to_owned();
    metadata.extraction_support = SupportStatus::IdentificationOnly;

    add_schema(
        metadata,
        crate::reports::SchemaKind::Document,
        header.version_label(),
        FactSource::NativeStructure,
    );

    if header.is_encrypted() {
        metadata.encryption = EncryptionStatus::EncryptedInaccessible;
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Info,
            "encrypted_document",
            "WordPerfect document header declares password encryption",
            None,
        );
    } else {
        metadata.encryption = EncryptionStatus::NotEncrypted;
    }

    add_diagnostic(
        metadata,
        DiagnosticStage::Metadata,
        DiagnosticSeverity::Info,
        "wordperfect_identification_only",
        "WordPerfect extraction is unsupported; identification only",
        None,
    );
    add_count(
        metadata,
        NativeUnit::Document,
        Some(1),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    add_provenance(
        metadata,
        "wpc-header",
        "prefix-header",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}
