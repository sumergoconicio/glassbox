//! Module: glassbox-inspect bounded ZIP archive preflight and reader.
//! File: archive.rs.
//! Responsibility: Validate pinned ZIP central directories against physical, declared-expansion, entry-count, duplicate-name, and safe-path bounds.

use crate::{ArchiveEntry, InspectOptions, InspectReport};
use std::{
    collections::HashSet,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use thiserror::Error;
use zip::ZipArchive;

/// Maximum central-directory entry count permitted in one admitted ZIP archive.
pub(crate) const MAX_ENTRIES: usize = 4_096;
/// Maximum uncompressed size permitted for one decompressed ZIP member read (16 MiB).
pub(crate) const MAX_ENTRY_BYTES: u64 = 16 << 20;
/// Maximum physical ZIP container length admitted before reading the central directory (256 MiB).
pub(crate) const MAX_PHYSICAL_BYTES: u64 = 256 << 20;
/// Maximum cumulative declared uncompressed byte total across all central-directory entries (256 MiB).
pub(crate) const MAX_DECLARED_EXPANSION_BYTES: u64 = 256 << 20;
const MAX_TOTAL_BYTES: u64 = MAX_DECLARED_EXPANSION_BYTES;

const ERR_NOT_REGULAR_FILE: &str = "ZIP input is not a regular file";
const ERR_PHYSICAL_CAP: &str = "ZIP physical byte cap exceeded";
const ERR_ENTRY_COUNT_CAP: &str = "ZIP entry-count cap exceeded";
const ERR_ENTRY_COUNT_PREFLIGHT_CAP: &str =
    "ZIP entry-count cap exceeded before directory allocation";
const ERR_DECLARED_EXPANSION_CAP: &str = "ZIP total-uncompressed-bytes cap exceeded";
const ERR_SIZE_OVERFLOW: &str = "ZIP size overflow";
const ERR_DIRECTORY_BYTE_CAP: &str = "ZIP directory byte cap exceeded";
const ERR_ENTRY_NAME_BYTE_CAP: &str = "ZIP entry-name byte cap exceeded";
const ERR_PER_ENTRY_READ_CAP: &str = "ZIP per-entry read cap exceeded";
const ERR_CUMULATIVE_READ_CAP: &str = "ZIP cumulative read cap exceeded";
const ERR_EXPANDED_ENTRY_READ_CAP: &str = "ZIP expanded entry exceeds read cap";
const ERR_DUPLICATE_NAMES: &str = "duplicate ZIP entry names are ambiguous";
const ERR_UNSAFE_ENTRY_PATH: &str = "ZIP entry path traversal rejected";

/// Structured classification of [`ArchiveError`] separating resource-cap stops from admission rejections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArchiveErrorClass {
    /// A configured resource cap was exceeded (physical length, declared expansion, or entry count).
    ResourceCap(&'static str),
    /// The container failed structural or security admission (duplicate names, traversal, malformed ZIP, or I/O).
    AdmissionRejected(&'static str),
}

#[derive(Debug, Error)]
pub(crate) enum ArchiveError {
    #[error("{0}")]
    Limit(&'static str),
    #[error(transparent)]
    Zip(#[from] zip::result::ZipError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

impl ArchiveError {
    /// Classifies this archive error into a resource-cap stop or an admission rejection with a stable code.
    ///
    /// Accepts `&self`. Returns [`ArchiveErrorClass`]. Performs no I/O and never leaks entry payload data.
    pub(crate) fn classify(&self) -> ArchiveErrorClass {
        match self {
            Self::Limit(ERR_PHYSICAL_CAP) => {
                ArchiveErrorClass::ResourceCap("zip_physical_cap_exceeded")
            }
            Self::Limit(ERR_ENTRY_COUNT_CAP | ERR_ENTRY_COUNT_PREFLIGHT_CAP) => {
                ArchiveErrorClass::ResourceCap("zip_entry_count_cap_exceeded")
            }
            Self::Limit(ERR_DECLARED_EXPANSION_CAP | ERR_SIZE_OVERFLOW) => {
                ArchiveErrorClass::ResourceCap("zip_declared_expansion_cap_exceeded")
            }
            Self::Limit(ERR_DIRECTORY_BYTE_CAP) => {
                ArchiveErrorClass::ResourceCap("zip_directory_cap_exceeded")
            }
            Self::Limit(ERR_ENTRY_NAME_BYTE_CAP) => {
                ArchiveErrorClass::ResourceCap("zip_entry_name_cap_exceeded")
            }
            Self::Limit(
                ERR_PER_ENTRY_READ_CAP | ERR_CUMULATIVE_READ_CAP | ERR_EXPANDED_ENTRY_READ_CAP,
            ) => ArchiveErrorClass::ResourceCap("zip_read_cap_exceeded"),
            Self::Limit(ERR_DUPLICATE_NAMES) => {
                ArchiveErrorClass::AdmissionRejected("zip_duplicate_entry_names")
            }
            Self::Limit(ERR_UNSAFE_ENTRY_PATH) => {
                ArchiveErrorClass::AdmissionRejected("zip_unsafe_entry_path")
            }
            Self::Limit(ERR_NOT_REGULAR_FILE) => {
                ArchiveErrorClass::AdmissionRejected("zip_not_regular_file")
            }
            Self::Limit(_) => ArchiveErrorClass::AdmissionRejected("zip_container_rejected"),
            Self::Zip(_) => ArchiveErrorClass::AdmissionRejected("zip_malformed"),
            Self::Io(_) => ArchiveErrorClass::AdmissionRejected("zip_io_failed"),
        }
    }
}

/// Summary of one audited ZIP central directory returned by [`Archive::audit_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipAuditSummary {
    /// Verified physical byte length of the pinned ZIP file.
    pub physical_bytes: u64,
    /// Sum of central-directory declared uncompressed sizes across all entries.
    pub declared_expansion_bytes: u64,
    /// Total number of central-directory entries.
    pub entry_count: usize,
    /// Ordered entry names recorded in the central directory.
    pub entry_names: Vec<String>,
}

/// Normalizes a ZIP entry name for duplicate-alias detection without folding `..` traversal segments.
///
/// Accepts a raw central-directory entry name. Replaces `\` with `/`, drops empty and `.`
/// path segments, and preserves trailing directory indicators so aliasing forms such as
/// `word/document.xml`, `./word/document.xml`, `/word/document.xml`, `word//document.xml`,
/// and `word\document.xml` collide fail-closed. Performs no I/O and cannot fail.
fn normalize_entry_name(name: &str) -> String {
    let is_dir = name.ends_with('/') || name.ends_with('\\');
    let mut normalized = String::with_capacity(name.len());
    for segment in name.split(['/', '\\']) {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if !normalized.is_empty() {
            normalized.push('/');
        }
        normalized.push_str(segment);
    }
    if is_dir && !normalized.is_empty() {
        normalized.push('/');
    }
    normalized
}

pub(crate) struct Archive {
    inner: ZipArchive<File>,
    pub names: Vec<String>,
    read_bytes: u64,
}

/// Appends a bounded Markdown archive listing when no content has been emitted yet.
///
/// Accepts mutable `report` and transitional `options`. Returns unit after appending bounded
/// entry names when `report.markdown.content` is empty. Performs no I/O and cannot fail.
pub(crate) fn summarize(report: &mut InspectReport, options: &InspectOptions) {
    if !report.markdown.content.is_empty() {
        return;
    }
    let mut text = format!(
        "# Archive listing\n\n- Entries: {}\n\n",
        report.entries.len()
    );
    for entry in &report.entries {
        text.push_str(&format!(
            "- {} ({} bytes)\n",
            crate::markdown::escape(&entry.name).replace(['\r', '\n'], " "),
            entry.size
        ));
        if text.len() > options.max_chars.saturating_mul(4) {
            break;
        }
    }
    crate::markdown::append(report, &text, options, "native_structure");
}

impl Archive {
    /// Opens a regular, non-symlinked ZIP file and validates its central directory bounds.
    ///
    /// Accepts a source file path and mutable inspection report. Returns an
    /// [`Archive`] handle after verifying regular-file type, physical byte cap,
    /// central directory integrity, entry-count/size caps, and duplicate-name
    /// checks. Entry enumeration reads central-directory records only
    /// (`by_index_data`) without seeking to per-entry local file headers;
    /// per-member local-header and CRC verification occurs when a member is
    /// opened via [`Archive::read`]. Non-regular inputs, symlink targets, I/O
    /// errors, ZIP parsing failures, or safety-cap violations return
    /// [`ArchiveError`].
    pub fn open(path: &Path, report: &mut InspectReport) -> Result<Self, ArchiveError> {
        let file = crate::hashing::open_no_follow(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(ArchiveError::Limit(ERR_NOT_REGULAR_FILE));
        }
        Self::open_file(file, metadata.len(), report)
    }

    /// Validates and opens a ZIP central directory from an already-opened regular [`File`] handle.
    ///
    /// Accepts an owned regular [`File`], its verified byte length `file_len`, and a mutable
    /// inspection report. Rewinds `file` to byte `0`, enforces separate physical and declared
    /// expansion 256 MiB caps, audits the central directory (`check_directory`, `MAX_ENTRIES`,
    /// raw and normalized duplicate names, and entry-name caps) without reopening any pathname.
    /// Generic archive listings retain unsafe entry names as reported data warnings. Returns
    /// [`Archive`] or [`ArchiveError`].
    pub fn open_file(
        file: File,
        file_len: u64,
        report: &mut InspectReport,
    ) -> Result<Self, ArchiveError> {
        Self::open_file_inner(file, file_len, false, Some(report)).map(|(archive, _)| archive)
    }

    /// Strictly audits and opens a pinned ZIP [`File`] for Office/ODF/EPUB admission without
    /// reopening any pathname.
    ///
    /// Accepts an owned regular [`File`] and its verified physical length `file_len`. Enforces
    /// physical length `<= 256 MiB`, separate declared expansion `<= 256 MiB`, entry count
    /// `<= 4,096`, raw and normalized duplicate-name rejection, and fail-closed safe-path
    /// validation (rejecting path traversal, backslashes, and absolute entry names). Returns
    /// `(Archive, ZipAuditSummary)` or a classified [`ArchiveError`].
    pub fn audit_file(file: File, file_len: u64) -> Result<(Self, ZipAuditSummary), ArchiveError> {
        Self::open_file_inner(file, file_len, true, None)
    }

    /// Shared pinned-descriptor ZIP preflight and central-directory audit implementation.
    ///
    /// Accepts the pinned [`File`], verified physical `file_len`, whether unsafe paths fail
    /// closed (`strict_paths`), and an optional mutable [`InspectReport`]. Never reopens any
    /// pathname. Returns `(Archive, ZipAuditSummary)` or [`ArchiveError`].
    fn open_file_inner(
        mut file: File,
        file_len: u64,
        strict_paths: bool,
        mut report: Option<&mut InspectReport>,
    ) -> Result<(Self, ZipAuditSummary), ArchiveError> {
        if file_len > MAX_PHYSICAL_BYTES {
            return Err(ArchiveError::Limit(ERR_PHYSICAL_CAP));
        }
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(ArchiveError::Limit(ERR_NOT_REGULAR_FILE));
        }
        if metadata.len() > MAX_PHYSICAL_BYTES {
            return Err(ArchiveError::Limit(ERR_PHYSICAL_CAP));
        }
        file.seek(SeekFrom::Start(0))?;
        check_directory(&mut file)?;
        let inner = ZipArchive::new(file)?;
        if inner.len() > MAX_ENTRIES {
            return Err(ArchiveError::Limit(ERR_ENTRY_COUNT_CAP));
        }
        // The decoder deduplicates exact raw names before the entry loop below
        // can observe them; a dropped duplicate would never be audited.
        if inner.has_duplicate_names() {
            return Err(ArchiveError::Limit(ERR_DUPLICATE_NAMES));
        }
        let mut declared_expansion = 0u64;
        let mut name_bytes = 0usize;
        let mut names = Vec::with_capacity(inner.len());
        let mut seen_raw = HashSet::with_capacity(inner.len());
        let mut seen_normalized = HashSet::with_capacity(inner.len());
        for i in 0..inner.len() {
            let entry = inner.by_index_data(i)?;
            let name = entry.name()?.into_owned();
            declared_expansion = declared_expansion
                .checked_add(entry.size())
                .ok_or(ArchiveError::Limit(ERR_SIZE_OVERFLOW))?;
            if declared_expansion > MAX_DECLARED_EXPANSION_BYTES {
                return Err(ArchiveError::Limit(ERR_DECLARED_EXPANSION_CAP));
            }
            name_bytes += name.len();
            if name.len() > 4096 || name_bytes > 1 << 20 {
                return Err(ArchiveError::Limit(ERR_ENTRY_NAME_BYTE_CAP));
            }
            let normalized = normalize_entry_name(&name);
            if !seen_raw.insert(name.clone()) || !seen_normalized.insert(normalized) {
                return Err(ArchiveError::Limit(ERR_DUPLICATE_NAMES));
            }
            let unsafe_path =
                entry.enclosed_name().is_none() || name.contains('\\') || name.starts_with('/');
            if unsafe_path {
                if strict_paths {
                    return Err(ArchiveError::Limit(ERR_UNSAFE_ENTRY_PATH));
                }
                if let Some(report) = report.as_deref_mut() {
                    report.error(
                        "archive",
                        format!("unsafe entry name retained as data: {name:?}"),
                    );
                }
            }
            names.push(name.clone());
            if let Some(report) = report.as_deref_mut() {
                let timestamp = entry.last_modified().map(|d| {
                    format!(
                        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
                        d.year(),
                        d.month(),
                        d.day(),
                        d.hour(),
                        d.minute(),
                        d.second()
                    )
                });
                report.entries.push(ArchiveEntry {
                    name,
                    size: entry.size(),
                    compressed_size: entry.compressed_size(),
                    timestamp,
                });
            }
        }
        if let Some(report) = report {
            report.counts.entries = Some(names.len());
        }
        let summary = ZipAuditSummary {
            physical_bytes: file_len,
            declared_expansion_bytes: declared_expansion,
            entry_count: names.len(),
            entry_names: names.clone(),
        };
        Ok((
            Self {
                inner,
                names,
                read_bytes: 0,
            },
            summary,
        ))
    }

    /// Reads and decompresses a single listed ZIP member within per-entry and cumulative byte caps.
    ///
    /// Returns `Ok(None)` when `name` is absent from the audited central
    /// directory. Opening the member through `by_name` verifies its local file
    /// header and CRC during decompression. Returns [`ArchiveError`] on
    /// missing or corrupt local headers, I/O failures, or byte-cap violations.
    pub fn read(&mut self, name: &str) -> Result<Option<Vec<u8>>, ArchiveError> {
        if !self.names.iter().any(|n| n == name) {
            return Ok(None);
        }
        let entry = self.inner.by_name(name)?;
        if entry.size() > MAX_ENTRY_BYTES {
            return Err(ArchiveError::Limit(ERR_PER_ENTRY_READ_CAP));
        }
        // Charge the prospective worst case before any decompression so the
        // cumulative budget gates the work instead of being checked after it.
        let prospective = entry.size().min(MAX_ENTRY_BYTES) + 1;
        if self.read_bytes + prospective > MAX_TOTAL_BYTES {
            return Err(ArchiveError::Limit(ERR_CUMULATIVE_READ_CAP));
        }
        let mut bytes = Vec::new();
        if let Err(error) = entry.take(MAX_ENTRY_BYTES + 1).read_to_end(&mut bytes) {
            // A failed read may already have decompressed up to the take cap;
            // charge that work so repeated failures cannot bypass the budget.
            self.read_bytes = (self.read_bytes + MAX_ENTRY_BYTES + 1).min(MAX_TOTAL_BYTES);
            return Err(error.into());
        }
        self.read_bytes = (self.read_bytes + bytes.len() as u64).min(MAX_TOTAL_BYTES);
        if bytes.len() as u64 > MAX_ENTRY_BYTES {
            return Err(ArchiveError::Limit(ERR_EXPANDED_ENTRY_READ_CAP));
        }
        Ok(Some(bytes))
    }
}

/// Maximum EOCD + ZIP64 locator tail window read from the end of a ZIP file.
/// Covers the 22-byte EOCD record, maximum 65,535-byte comment, one tolerated
/// trailing byte, and 20-byte ZIP64 locator probe.
const MAX_EOCD_TAIL_BYTES: u64 = 65_578;

/// Validates the bounded EOCD/ZIP64 structure before constructing `ZipArchive`.
/// Accepts a seekable ZIP file positioned anywhere and restores it to offset
/// zero on success. Returns `Ok(())` for a supported bounded directory, or an
/// I/O/decoder/limit error when its structure is invalid, ambiguous, ZIP64,
/// multi-disk, grew past the bounded tail cap during read, or outside the
/// configured entry and directory caps.
fn check_directory(file: &mut File) -> Result<(), ArchiveError> {
    // zip-9.6.1 accepts an EOCD record starting up to 65,558 bytes before EOF
    // (22-byte record + maximum 65,535-byte comment + one tolerated trailing
    // byte) and looks a further 20 bytes earlier for a ZIP64 locator.
    let tail_len = file.metadata()?.len().min(MAX_EOCD_TAIL_BYTES) as usize;
    let tail_start = file.seek(SeekFrom::End(-(tail_len as i64)))?;
    let mut tail = Vec::with_capacity(tail_len);
    (&mut *file)
        .take(MAX_EOCD_TAIL_BYTES + 1)
        .read_to_end(&mut tail)?;
    if tail.len() as u64 > MAX_EOCD_TAIL_BYTES {
        return Err(ArchiveError::Limit("ZIP directory tail grew during read"));
    }
    let u16_at = |i: usize| u16::from_le_bytes([tail[i], tail[i + 1]]);
    // Collect every EOCD candidate whose comment terminates at or before end of
    // file, mirroring the `zip` crate's acceptance rule. More than one candidate
    // is ambiguous: a shadow record could bypass the caps below while the
    // decoder falls back to the real directory.
    let mut candidates = Vec::new();
    if tail.len() >= 22 {
        for i in 0..=tail.len() - 22 {
            if &tail[i..i + 4] == b"PK\x05\x06" && i + 22 + u16_at(i + 20) as usize <= tail.len() {
                candidates.push(i);
            }
        }
    }
    // zip-9.6.1's ZIP64 probe position is the 20 bytes immediately before an
    // EOCD. Match that structure for every plausible EOCD before ambiguity
    // handling so a shadow decoy cannot hide a locator, including the retained
    // zero-field fixture whose classic EOCD does not carry ZIP64 sentinels.
    // Signatures elsewhere in comments and entry data remain ordinary bytes.
    let has_zip64_locator = candidates
        .iter()
        .copied()
        .any(|i| i >= 20 && &tail[i - 20..i - 16] == b"PK\x06\x07");
    if has_zip64_locator {
        return Err(ArchiveError::Limit(
            "ZIP64 directories require a bounded ZIP64 adapter",
        ));
    }
    let i = match candidates.as_slice() {
        [] => {
            return Err(ArchiveError::Limit(
                "ZIP missing or truncated end-of-directory",
            ));
        }
        &[i] => i,
        _ => {
            return Err(ArchiveError::Limit(
                "ambiguous ZIP end-of-directory candidates",
            ));
        }
    };
    if u16_at(i + 10) as usize > MAX_ENTRIES {
        return Err(ArchiveError::Limit(ERR_ENTRY_COUNT_PREFLIGHT_CAP));
    }
    let directory_bytes =
        u32::from_le_bytes(tail[i + 12..i + 16].try_into().expect("fixed EOCD slice")) as u64;
    if directory_bytes > 2 << 20 {
        return Err(ArchiveError::Limit(ERR_DIRECTORY_BYTE_CAP));
    }
    if u16_at(i + 4) != 0 || u16_at(i + 6) != 0 || u16_at(i + 8) != u16_at(i + 10) {
        return Err(ArchiveError::Limit("multi-disk ZIP is unsupported"));
    }
    // The declared central directory must end at or before the EOCD record, so
    // the decoder cannot fall back to a different directory than the one the
    // entry-count and directory-size caps above were checked against.
    let eocd_offset = tail_start
        .checked_add(i as u64)
        .ok_or(ArchiveError::Limit("ZIP end-of-directory offset overflow"))?;
    let directory_offset =
        u32::from_le_bytes(tail[i + 16..i + 20].try_into().expect("fixed EOCD slice")) as u64;
    if directory_offset + directory_bytes > eocd_offset {
        return Err(ArchiveError::Limit(
            "ZIP central directory range exceeds end-of-directory",
        ));
    }
    // Validate the exact central-directory resolution the locked decoder
    // performs for this candidate: the range abutting the EOCD must begin
    // with a CDFH signature, or a bounded forward scan from the declared
    // offset must find one. Otherwise the decoder rejects this archive.
    if u16_at(i + 10) > 0 {
        let abutting = eocd_offset
            .checked_sub(directory_bytes)
            .filter(|&start| start >= directory_offset);
        let resolved = match abutting {
            Some(start) => read_signature(file, start)? == Some(*b"PK\x01\x02"),
            None => false,
        };
        if !resolved && !scan_central_directory_signature(file, directory_offset, eocd_offset)? {
            return Err(ArchiveError::Limit(
                "ZIP central directory signature not found before end-of-directory",
            ));
        }
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(())
}

/// Reads the four bytes at `offset`, returning `None` when the file is shorter.
fn read_signature(file: &mut File, offset: u64) -> Result<Option<[u8; 4]>, ArchiveError> {
    if offset.saturating_add(4) > file.metadata()?.len() {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut signature = [0; 4];
    file.read_exact(&mut signature)?;
    Ok(Some(signature))
}

/// Scans `[start, end)` for a CDFH signature in bounded chunks. The range is
/// capped by the archive physical limit enforced before this preflight runs.
fn scan_central_directory_signature(
    file: &mut File,
    start: u64,
    end: u64,
) -> Result<bool, ArchiveError> {
    if start >= end {
        return Ok(false);
    }
    file.seek(SeekFrom::Start(start))?;
    let mut window = [0u8; 4];
    let mut filled = 0usize;
    let mut buffer = [0u8; 8192];
    let mut remaining = end - start;
    while remaining > 0 {
        let take = remaining.min(buffer.len() as u64) as usize;
        let mut read_total = 0usize;
        while read_total < take {
            let read = file.read(&mut buffer[read_total..take])?;
            if read == 0 {
                break;
            }
            read_total += read;
        }
        if read_total == 0 {
            break;
        }
        for &byte in &buffer[..read_total] {
            window.rotate_left(1);
            window[3] = byte;
            filled = (filled + 1).min(4);
            if filled == 4 && &window == b"PK\x01\x02" {
                return Ok(true);
            }
        }
        remaining -= read_total as u64;
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// LSB-first bit writer for hand-built raw deflate streams.
    struct BitWriter {
        bytes: Vec<u8>,
        current: u8,
        bits: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                current: 0,
                bits: 0,
            }
        }

        fn write(&mut self, value: u32, count: u32) {
            for i in 0..count {
                self.current |= (((value >> i) & 1) as u8) << self.bits;
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.current);
                    self.current = 0;
                    self.bits = 0;
                }
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.bytes.push(self.current);
            }
            self.bytes
        }
    }

    /// Raw deflate stream (fixed Huffman) inflating to `1 + 258 * pairs` zero
    /// bytes: one literal zero followed by `pairs` length-258 distance-1 copies.
    fn deflate_zeros(pairs: usize) -> Vec<u8> {
        let mut writer = BitWriter::new();
        writer.write(1, 1); // BFINAL
        writer.write(1, 2); // BTYPE = fixed Huffman
        writer.write(0x0c, 8); // literal 0 (fixed code 0x30, bit-reversed)
        for _ in 0..pairs {
            writer.write(0xa3, 8); // length 258 (code 285 = 0xC5, bit-reversed)
            writer.write(0, 5); // distance 1 (code 0)
        }
        writer.write(0, 7); // end of block
        writer.finish()
    }

    /// ZIP container whose entries all share one deflate payload but declare
    /// `declared` uncompressed bytes in both headers.
    fn bomb_zip(entries: usize, payload: &[u8], crc: u32, declared: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut central = Vec::new();
        for i in 0..entries {
            let name = format!("b{i}.bin");
            let offset = bytes.len() as u32;
            bytes.extend_from_slice(b"PK\x03\x04");
            bytes.extend_from_slice(&20u16.to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&8u16.to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&crc.to_le_bytes());
            bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&declared.to_le_bytes());
            bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(payload);
            central.extend_from_slice(b"PK\x01\x02");
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&8u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            central.extend_from_slice(&declared.to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd_offset = bytes.len() as u32;
        let cd_size = central.len() as u32;
        bytes.extend_from_slice(&central);
        bytes.extend_from_slice(b"PK\x05\x06");
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&(entries as u16).to_le_bytes());
        bytes.extend_from_slice(&(entries as u16).to_le_bytes());
        bytes.extend_from_slice(&cd_size.to_le_bytes());
        bytes.extend_from_slice(&cd_offset.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes
    }

    fn fixtures_dir() -> PathBuf {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/verification/audit-remediation-20261118/containers/fixtures");
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn scratch_report() -> crate::InspectReport {
        let path = fixtures_dir().join("archive-unit-scratch.txt");
        std::fs::write(&path, b"scratch").unwrap();
        crate::extract_transitional(&path, &crate::InspectOptions::default())
    }

    /// LITX-AUD-011: reads that fail after decompression work must still charge the
    /// cumulative budget, and the budget must gate the next read before any
    /// decompression starts. Here each entry declares 4 KiB but inflates past the
    /// per-entry cap; after enough failures the next read must be refused by the
    /// cumulative cap instead of attempting decompression again.
    #[test]
    fn failed_reads_charge_budget_and_gate_later_reads() {
        let pairs = 65_031; // 1 + 258 * pairs = 16,777,999 > MAX_ENTRY_BYTES
        let payload = deflate_zeros(pairs);
        let zeros = 1 + 258 * pairs;
        let crc = crc32fast::hash(&vec![0u8; zeros]);
        let zip = bomb_zip(17, &payload, crc, 4096);
        let path = fixtures_dir().join("zip-failed-read-budget.zip");
        std::fs::write(&path, &zip).unwrap();
        let mut report = scratch_report();
        let mut archive = Archive::open(&path, &mut report).unwrap();
        for i in 0..16 {
            // The entry over-expands past its declared size, so the read fails; the
            // exact error variant is decoder-owned, the charging invariant is ours.
            let error = archive.read(&format!("b{i}.bin")).unwrap_err();
            assert!(
                !matches!(error, ArchiveError::Limit(message) if message.contains("cumulative read cap")),
                "b{i}.bin must not hit the cumulative cap yet: {error}"
            );
        }
        let error = archive.read("b16.bin").unwrap_err();
        assert!(
            matches!(error, ArchiveError::Limit(message) if message.contains("cumulative read cap")),
            "b16.bin: {error}"
        );
    }

    /// LITX-AUD-011 preservation: honest small entries keep reading and the
    /// cumulative charge tracks their real sizes.
    #[test]
    fn honest_entries_read_and_charge_their_real_size() {
        let payload = deflate_zeros(1); // 259 zeros, declares honestly below
        let zeros = 259usize;
        let crc = crc32fast::hash(&vec![0u8; zeros]);
        let zip = bomb_zip(2, &payload, crc, zeros as u32);
        let path = fixtures_dir().join("zip-honest-read-budget.zip");
        std::fs::write(&path, &zip).unwrap();
        let mut report = scratch_report();
        let mut archive = Archive::open(&path, &mut report).unwrap();
        let first = archive.read("b0.bin").unwrap().unwrap();
        assert_eq!(first.len(), zeros);
        assert!(first.iter().all(|&b| b == 0));
        let second = archive.read("b1.bin").unwrap().unwrap();
        assert_eq!(second.len(), zeros);
        assert_eq!(archive.read_bytes, 2 * zeros as u64);
        assert!(archive.read("missing.bin").unwrap().is_none());
    }

    /// `Read + Seek` instrumentation wrapper counting bytes read and seek calls.
    struct CountingSeek<R> {
        inner: R,
        bytes_read: std::rc::Rc<std::cell::Cell<u64>>,
        seek_calls: std::rc::Rc<std::cell::Cell<u64>>,
    }

    impl<R> CountingSeek<R> {
        fn new(
            inner: R,
            bytes_read: std::rc::Rc<std::cell::Cell<u64>>,
            seek_calls: std::rc::Rc<std::cell::Cell<u64>>,
        ) -> Self {
            Self {
                inner,
                bytes_read,
                seek_calls,
            }
        }
    }

    impl<R: Read> Read for CountingSeek<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(buf)?;
            self.bytes_read
                .set(self.bytes_read.get().saturating_add(count as u64));
            Ok(count)
        }
    }

    impl<R: Seek> Seek for CountingSeek<R> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.seek_calls.set(self.seek_calls.get().saturating_add(1));
            self.inner.seek(pos)
        }
    }

    fn scratch_report_named(file_name: &str) -> crate::InspectReport {
        let path = fixtures_dir().join(file_name);
        std::fs::write(&path, b"scratch").unwrap();
        crate::extract_transitional(&path, &crate::InspectOptions::default())
    }

    /// Overwrites every local file header signature (`PK\x03\x04`) preceding
    /// the central directory with `XXXX` and returns how many were overwritten.
    fn corrupt_all_local_headers(zip: &mut [u8]) -> usize {
        let cd_start = zip
            .windows(4)
            .position(|window| window == b"PK\x01\x02")
            .expect("central directory header present");
        let mut count = 0usize;
        let mut i = 0usize;
        while i + 4 <= cd_start {
            if &zip[i..i + 4] == b"PK\x03\x04" {
                zip[i..i + 4].copy_from_slice(b"XXXX");
                count += 1;
                i += 4;
            } else {
                i += 1;
            }
        }
        count
    }

    /// ADR-003 / V-QLS-01: `Archive::open` reads central-directory records via
    /// `by_index_data` so a corrupted local file header does not block listing,
    /// while `Archive::read` still rejects the damaged member through `by_name`
    /// local-header verification.
    #[test]
    fn open_lists_damaged_local_header_and_read_rejects_it() {
        let payload = deflate_zeros(1);
        let zeros = 259usize;
        let crc = crc32fast::hash(&vec![0u8; zeros]);
        let mut zip = bomb_zip(2, &payload, crc, zeros as u32);
        assert_eq!(&zip[0..4], b"PK\x03\x04");
        zip[0..4].copy_from_slice(b"XXXX");

        let path = fixtures_dir().join("zip-damaged-local-header.zip");
        std::fs::write(&path, &zip).unwrap();
        let mut report = scratch_report_named("archive-damaged-local-scratch.txt");
        let mut archive = Archive::open(&path, &mut report).unwrap();

        assert_eq!(archive.names, vec!["b0.bin", "b1.bin"]);
        assert_eq!(report.counts.entries, Some(2));
        assert_eq!(report.entries.len(), 2);
        assert_eq!(report.entries[0].name, "b0.bin");
        assert_eq!(report.entries[0].size, zeros as u64);
        assert_eq!(report.entries[0].compressed_size, payload.len() as u64);

        let err = archive.read("b0.bin").unwrap_err();
        assert!(
            matches!(err, ArchiveError::Zip(_)),
            "expected local-header ZipError on damaged entry, got: {err}"
        );

        let sibling = archive.read("b1.bin").unwrap().unwrap();
        assert_eq!(sibling.len(), zeros);
        assert!(sibling.iter().all(|&b| b == 0));
    }

    /// ADR-003 / V-QLS-01: enumerating a 2,050-entry ZIP through central
    /// directory records performs zero extra seeks or local-header reads, and
    /// `Archive::open` lists all entries even when every local header is damaged.
    #[test]
    fn open_lists_2050_entries_from_central_directory_with_zero_local_seeks() {
        let payload = deflate_zeros(1);
        let zeros = 259usize;
        let crc = crc32fast::hash(&vec![0u8; zeros]);
        let mut zip = bomb_zip(2050, &payload, crc, zeros as u32);

        let bytes_read = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let seek_calls = std::rc::Rc::new(std::cell::Cell::new(0u64));
        let reader = CountingSeek::new(
            std::io::Cursor::new(zip.clone()),
            std::rc::Rc::clone(&bytes_read),
            std::rc::Rc::clone(&seek_calls),
        );
        let inner = ZipArchive::new(reader).unwrap();
        let open_bytes = bytes_read.get();
        let open_seeks = seek_calls.get();
        for i in 0..inner.len() {
            let entry = inner.by_index_data(i).unwrap();
            let _ = entry.name().unwrap();
            let _ = entry.size();
            let _ = entry.compressed_size();
            let _ = entry.enclosed_name();
            let _ = entry.last_modified();
        }
        assert_eq!(bytes_read.get() - open_bytes, 0);
        assert_eq!(seek_calls.get() - open_seeks, 0);

        let corrupted = corrupt_all_local_headers(&mut zip);
        assert_eq!(corrupted, 2050);

        let path = fixtures_dir().join("zip-2050-cd-only.zip");
        std::fs::write(&path, &zip).unwrap();
        let mut report = scratch_report_named("archive-2050-cd-only-scratch.txt");
        let mut archive = Archive::open(&path, &mut report).unwrap();

        assert_eq!(archive.names.len(), 2050);
        assert_eq!(report.counts.entries, Some(2050));
        assert_eq!(report.entries[0].name, "b0.bin");
        assert_eq!(report.entries[2049].name, "b2049.bin");
        assert_eq!(report.entries[2049].size, zeros as u64);
        assert!(archive.read("b0.bin").is_err());
        assert!(archive.read("b2049.bin").is_err());
    }
}
