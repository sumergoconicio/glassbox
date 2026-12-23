//! Module: glassbox-inspect pure-Rust EML (`mail-parser`) and Outlook MSG (OLE2 MAPI) reader.
//! File: email.rs.
//! Responsibility: Inspect EML and MSG metadata, recipients, dates, and attachment inventories
//! without leaking message bodies, and extract full headers, plain/HTML/LZFu-RTF bodies, and
//! nested embedded MSG messages into bounded GFM Markdown `DocumentBlock` units.
//!
//! Provenance: Outlook MSG CFB FAT-padding, MS-OXRTFCP LZFu compressed-RTF decompression,
//! RTF stripping, FILETIME conversion, and MAPI recipient/attachment/nested-message traversal
//! are ported and adapted from `xberg-io/xberg` (MIT License, commit
//! `98d80248dad19d42c9fdcc3394ed67417046ae25`, `crates/xberg/src/extraction/email/{msg,msg_props,rtf}.rs`).

use crate::markup::split_markdown_blocks;
use crate::metadata::{
    add_count, add_diagnostic, add_property, add_provenance, add_schema, mark_partial,
};
use crate::opml::emit_document_blocks;
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EmbeddedMetadataField,
    FactSource, NativeUnit, SchemaKind, SupportStatus,
};
use crate::{InspectOptions, InspectReport};
use mail_parser::{Addr, MessageParser, MimeHeaders};
use std::borrow::Cow;
use std::io::{Cursor, Read, Seek, SeekFrom};

/// Maximum EML/MSG byte window admitted for bounded inspection and extraction (16 MiB).
const MAX_EMAIL_BYTES: usize = 16 << 20;
/// Maximum single MAPI property stream bytes read from an Outlook `.msg` OLE2 file (8 MiB).
const MAX_MSG_STREAM_BYTES: usize = 8 << 20;
/// Maximum Outlook `.msg` attachment storages inventoried per message.
const MAX_MSG_ATTACHMENTS: usize = 256;
/// Maximum recursion depth for embedded `.msg`-in-`.msg` attachments.
const MAX_MSG_NESTING_DEPTH: usize = 8;
/// Maximum pre-allocated capacity for MS-OXRTFCP decompressed RTF output (16 MiB).
const MAX_RTF_DECOMPRESSED_CAPACITY: usize = 16 << 20;
/// Maximum delta allowed when zero-padding truncated OLE2/CFB FAT tails (4 MiB).
const MAX_CFB_FAT_PAD_DELTA: u64 = 4 << 20;
/// Defense-in-depth cap on email header and attachment metadata strings.
const MAX_EMAIL_METADATA_CHARS: usize = 4_096;
/// Maximum cumulative nested messages traversed in `.msg`-in-`.msg` extraction.
const MAX_MSG_TOTAL_MESSAGES: usize = 32;
/// Maximum cumulative MAPI stream bytes read across recursive `.msg` extraction (32 MiB).
const MAX_MSG_TOTAL_STREAM_BYTES: usize = 32 << 20;
/// Maximum cumulative Markdown output characters across recursive `.msg` extraction.
const MAX_MSG_TOTAL_OUTPUT_CHARS: usize = 256_000;

// MAPI property tags (MS-OXPROPS / MS-OXMSG).
const PID_TAG_MESSAGE_CODEPAGE: u16 = 0x3FFD;
const PID_TAG_INTERNET_CODEPAGE: u16 = 0x3FDE;
const PID_TAG_HTML: u16 = 0x1013;
const PID_TAG_ATTACH_METHOD: u16 = 0x3705;
const PID_TAG_ATTACH_DATA_OBJECT: u16 = 0x3701;
const ATTACH_METHOD_EMBEDDED_MSG: u32 = 5;

/// Pre-filled dictionary used by the MS-OXRTFCP compressed RTF format ([MS-OXRTFCP] §2.1.3.1).
const COMPRESSED_RTF_PREBUF: &[u8] = b"{\\rtf1\\ansi\\mac\\deff0\\deftab720{\\fonttbl;}\
{\\f0\\fnil \\froman \\fswiss \\fmodern \\fscript \\fdecor MS Sans SerifSymbolArialTimes New Roman\
Courier{\\colortbl\\red0\\green0\\blue0\r\n\\par \\pard\\plain\\f0\\fs20\\b\\i\\ul\\ob\\strike\
\\scaps\\outline\\shadow\\imprint\\emboss\\lang1024\\sbasedon1033\\fcharset0 {\\*\\cs10 \\additive \
Default Paragraph Font}";

/// Parsed RFC 5322 / MIME message backed by `mail_parser` (shared by EML and MHTML readers).
pub(crate) struct ParsedMime {
    pub(crate) subject: Option<String>,
    pub(crate) from: Option<String>,
    pub(crate) to: Vec<String>,
    pub(crate) cc: Vec<String>,
    pub(crate) date: Option<String>,
    pub(crate) plain_bodies: Vec<String>,
    pub(crate) html_bodies: Vec<String>,
    pub(crate) attachments: Vec<(String, String)>,
    pub(crate) part_count: usize,
}

impl ParsedMime {
    pub(crate) fn first_html_body(&self) -> Option<&str> {
        self.html_bodies.first().map(String::as_str)
    }

    pub(crate) fn first_plain_body(&self) -> Option<&str> {
        self.plain_bodies.first().map(String::as_str)
    }
}

fn format_addr(addr: &Addr<'_>) -> Option<String> {
    match (addr.name(), addr.address()) {
        (Some(name), Some(email)) if !name.trim().is_empty() && name.trim() != email.trim() => {
            Some(format!("{} <{}>", name.trim(), email.trim()))
        }
        (_, Some(email)) if !email.trim().is_empty() => Some(email.trim().to_owned()),
        (Some(name), _) if !name.trim().is_empty() => Some(name.trim().to_owned()),
        _ => None,
    }
}

fn collect_addrs(header: Option<&mail_parser::Address<'_>>) -> Vec<String> {
    let Some(address) = header else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for addr in address.iter() {
        if let Some(formatted) = format_addr(addr) {
            out.push(formatted);
        }
    }
    out
}

/// Parses an RFC 5322 / MIME byte stream via `mail_parser` with full charset & RFC 2047/2231 decoding.
pub(crate) fn parse_mime_message(bytes: &[u8]) -> Option<ParsedMime> {
    let msg = MessageParser::default().parse(bytes)?;
    let subject = msg
        .subject()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let from = collect_addrs(msg.from()).into_iter().next();
    let to = collect_addrs(msg.to());
    let cc = collect_addrs(msg.cc());
    let date = msg.date().map(|d| d.to_rfc3339());

    let mut plain_bodies = Vec::new();
    for part in msg.text_bodies() {
        if let Some(text) = part.text_contents()
            && !text.trim().is_empty()
        {
            plain_bodies.push(text.to_owned());
        }
    }
    let mut html_bodies = Vec::new();
    for part in msg.html_bodies() {
        if let Some(html) = part.text_contents()
            && !html.trim().is_empty()
        {
            html_bodies.push(html.to_owned());
        }
    }

    let mut attachments = Vec::new();
    for att in msg.attachments() {
        let name = att
            .attachment_name()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("unnamed")
            .to_owned();
        let mime = att
            .content_type()
            .map(|ct| match ct.subtype() {
                Some(sub) => format!("{}/{sub}", ct.ctype()),
                None => ct.ctype().to_owned(),
            })
            .unwrap_or_else(|| "application/octet-stream".to_owned());
        attachments.push((name, mime));
    }

    let has_any_header = !msg.headers().is_empty();
    if !has_any_header && plain_bodies.is_empty() && html_bodies.is_empty() {
        return None;
    }

    Some(ParsedMime {
        subject,
        from,
        to,
        cc,
        date,
        plain_bodies,
        html_bodies,
        attachments,
        part_count: msg.parts.len(),
    })
}

/// Inspects an RFC 5322 `.eml` email message without leaking body prose.
pub(crate) fn inspect_eml_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_EMAIL_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_EMAIL_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_EMAIL_BYTES;
    if capped {
        buf.truncate(MAX_EMAIL_BYTES);
    }

    let parsed = parse_mime_message(&buf).ok_or("missing or malformed RFC 5322 email message")?;

    let (_, disagreement) =
        crate::detect::format_type(None, Some("eml"), &metadata.format.extension);
    metadata.format.detected_mime = Some("message/rfc822".to_owned());
    metadata.format.detected_name = Some("RFC 5322 Email Message (EML)".to_owned());
    metadata.format.bucket = "Personal Info".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "eml-mail-parser".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    if let Some(subj) = &parsed.subject {
        add_property(
            metadata,
            EmbeddedMetadataField::Title,
            crate::opml::truncate_chars(subj, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(from) = &parsed.from {
        add_property(
            metadata,
            EmbeddedMetadataField::Author,
            crate::opml::truncate_chars(from, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(date) = &parsed.date {
        add_property(
            metadata,
            EmbeddedMetadataField::CreatedAt,
            crate::opml::truncate_chars(date, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    for (filename, _) in &parsed.attachments {
        add_schema(
            metadata,
            SchemaKind::Embedded,
            crate::opml::truncate_chars(filename, MAX_EMAIL_METADATA_CHARS),
            FactSource::ContainerIndex,
        );
    }
    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "EML MIME scan capped at 16 MiB window",
            None,
        );
        mark_partial(metadata);
    }
    add_count(
        metadata,
        NativeUnit::Document,
        Some(1),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    add_provenance(
        metadata,
        "eml-mail-parser",
        "rfc5322-headers-and-parts",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Extracts an RFC 5322 `.eml` email message into bounded GFM Markdown `DocumentBlock` units.
pub(crate) fn extract_eml_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("email", "container physical byte cap exceeded");
        return;
    }
    let capped = bytes.len() > MAX_EMAIL_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_EMAIL_BYTES)];
    let Some(parsed) = parse_mime_message(slice) else {
        report.error("email", "missing or malformed RFC 5322 email message");
        return;
    };

    let mut md = String::new();
    if let Some(subject) = &parsed.subject {
        md.push_str(&format!("# {subject}\n\n"));
    }
    let mut meta_lines = Vec::new();
    if let Some(from) = &parsed.from {
        meta_lines.push(format!("- **From:** {from}"));
    }
    if !parsed.to.is_empty() {
        meta_lines.push(format!("- **To:** {}", parsed.to.join(", ")));
    }
    if !parsed.cc.is_empty() {
        meta_lines.push(format!("- **Cc:** {}", parsed.cc.join(", ")));
    }
    if let Some(date) = &parsed.date {
        meta_lines.push(format!("- **Date:** {date}"));
    }
    if !meta_lines.is_empty() {
        md.push_str(&meta_lines.join("\n"));
        md.push_str("\n\n");
    }

    let mut html_capped = false;
    if let Some(plain) = parsed.first_plain_body() {
        md.push_str(plain.trim());
        md.push('\n');
    } else if let Some(html) = parsed.first_html_body() {
        let (converted, t_cap) = crate::web::html_to_markdown(html);
        html_capped = t_cap;
        md.push_str(converted.trim());
        md.push('\n');
    }

    if !parsed.attachments.is_empty() {
        md.push_str("\n## Attachments\n\n");
        for (name, mime) in &parsed.attachments {
            md.push_str(&format!("- `{name}` ({mime})\n"));
        }
    }

    let (blocks, unit_capped) = split_markdown_blocks(&md);
    emit_document_blocks(
        report,
        options,
        blocks,
        capped || html_capped || unit_capped,
    );
}

/// Checks whether an OLE2 `cfb::CompoundFile` contains Outlook MSG MAPI property streams.
pub(crate) fn is_outlook_msg_streams(stream_names: &[String]) -> bool {
    stream_names.iter().any(|name| {
        let lower = name.to_ascii_lowercase();
        lower.starts_with("__properties_version1.0")
            || lower.starts_with("__substg1.0_")
            || lower.starts_with("__nameid_version1.0")
    })
}

/// Pads an OLE/CFB buffer when its FAT header declares sectors slightly past physical EOF.
///
/// Ported from `xberg-io/xberg` (`extraction/email/msg.rs`, MIT): real Outlook `.msg`
/// writers frequently emit truncated trailing sectors that strict `cfb` rejects as
/// "Malformed FAT". Zero-padding is strictly bounded so a tiny forged header cannot trigger
/// multi-megabyte allocations: `needed` must exceed `data.len()`, stay within `max_padded_size`,
/// add at most 4 MiB, and never exceed `2 * data.len()`. Returns `Cow::Borrowed` when no
/// bounded padding applies.
fn pad_cfb_to_fat_size(data: &[u8], max_padded_size: u64) -> Cow<'_, [u8]> {
    if data.len() < 76 || data[..4] != [0xD0, 0xCF, 0x11, 0xE0] {
        return Cow::Borrowed(data);
    }
    let sector_power = u16::from_le_bytes([data[30], data[31]]) as u32;
    if !(9..=16).contains(&sector_power) {
        return Cow::Borrowed(data);
    }
    let sector_size = 1u64 << sector_power;
    let fat_sectors = u32::from_le_bytes([data[44], data[45], data[46], data[47]]) as u64;
    let fat_entries = fat_sectors.saturating_mul(sector_size / 4);
    let needed = (1u64.saturating_add(fat_entries)).saturating_mul(sector_size);
    let current = data.len() as u64;

    if needed <= current
        || needed > max_padded_size
        || needed - current > MAX_CFB_FAT_PAD_DELTA
        || needed > current.saturating_mul(2)
    {
        return Cow::Borrowed(data);
    }
    let Ok(needed_usize) = usize::try_from(needed) else {
        return Cow::Borrowed(data);
    };
    let mut padded = Vec::with_capacity(needed_usize);
    padded.extend_from_slice(data);
    padded.resize(needed_usize, 0);
    Cow::Owned(padded)
}

/// Maps Windows MAPI codepage numbers to `encoding_rs::Encoding`.
fn encoding_for_windows_codepage(codepage: u32) -> &'static encoding_rs::Encoding {
    match codepage {
        65001 => encoding_rs::UTF_8,
        1250 => encoding_rs::WINDOWS_1250,
        1251 => encoding_rs::WINDOWS_1251,
        1252 => encoding_rs::WINDOWS_1252,
        1253 => encoding_rs::WINDOWS_1253,
        1254 => encoding_rs::WINDOWS_1254,
        1255 => encoding_rs::WINDOWS_1255,
        1256 => encoding_rs::WINDOWS_1256,
        1257 => encoding_rs::WINDOWS_1257,
        1258 => encoding_rs::WINDOWS_1258,
        874 => encoding_rs::WINDOWS_874,
        932 => encoding_rs::SHIFT_JIS,
        936 => encoding_rs::GBK,
        949 => encoding_rs::EUC_KR,
        950 => encoding_rs::BIG5,
        28591 => encoding_rs::WINDOWS_1252,
        28592 => encoding_rs::ISO_8859_2,
        28595 => encoding_rs::ISO_8859_5,
        28597 => encoding_rs::ISO_8859_7,
        28605 => encoding_rs::ISO_8859_15,
        20866 => encoding_rs::KOI8_R,
        _ => encoding_rs::WINDOWS_1252,
    }
}

fn read_msg_stream<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    path: &str,
    budget: &mut MsgBudget,
) -> Option<(Vec<u8>, bool)> {
    if budget.stream_bytes_read >= budget.max_stream_bytes {
        budget.truncated = true;
        return None;
    }
    let remaining = budget.max_stream_bytes - budget.stream_bytes_read;
    let limit = MAX_MSG_STREAM_BYTES.min(remaining);
    let stream = comp.open_stream(path).ok()?;
    let mut buf = Vec::new();
    stream.take((limit + 1) as u64).read_to_end(&mut buf).ok()?;
    let truncated = buf.len() > limit;
    if truncated {
        buf.truncate(limit);
        budget.truncated = true;
    }
    budget.stream_bytes_read = budget.stream_bytes_read.saturating_add(buf.len());
    if buf.is_empty() {
        None
    } else {
        Some((buf, truncated))
    }
}

fn decode_utf16le_bytes(data: &[u8]) -> String {
    let u16s: Vec<u16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    String::from_utf16_lossy(&u16s)
        .trim_end_matches('\0')
        .to_owned()
}

fn read_msg_int_prop<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    message_root: &str,
    prop_id: u16,
    budget: &mut MsgBudget,
) -> Option<u32> {
    let props_path = format!("{message_root}/__properties_version1.0");
    let (buf, _) = read_msg_stream(comp, &props_path, budget)?;
    let header_size = if message_root.is_empty() { 32 } else { 24 };
    let mut offset = header_size;
    while offset + 16 <= buf.len() {
        let ptype = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
        let pid = u16::from_le_bytes([buf[offset + 2], buf[offset + 3]]);
        if pid == prop_id && ptype == 0x0003 {
            return Some(u32::from_le_bytes(
                buf[offset + 8..offset + 12].try_into().ok()?,
            ));
        }
        offset += 16;
    }
    None
}

fn read_msg_attach_or_recip_int_prop<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    base: &str,
    prop_id: u16,
    budget: &mut MsgBudget,
) -> Option<u32> {
    let props_path = format!("{base}/__properties_version1.0");
    let (buf, _) = read_msg_stream(comp, &props_path, budget)?;
    let mut offset = 8usize;
    while offset + 16 <= buf.len() {
        let ptype = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
        let pid = u16::from_le_bytes([buf[offset + 2], buf[offset + 3]]);
        if pid == prop_id && ptype == 0x0003 {
            return Some(u32::from_le_bytes(
                buf[offset + 8..offset + 12].try_into().ok()?,
            ));
        }
        offset += 16;
    }
    None
}

fn read_msg_string_prop<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    base: &str,
    prop_id: u16,
    codepage: Option<u32>,
    budget: &mut MsgBudget,
) -> Option<String> {
    let unicode_path = format!("{base}/__substg1.0_{prop_id:04X}001F");
    if let Some((buf, _)) = read_msg_stream(comp, &unicode_path, budget) {
        let s = decode_utf16le_bytes(&buf);
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    let ansi_path = format!("{base}/__substg1.0_{prop_id:04X}001E");
    read_msg_stream(comp, &ansi_path, budget).and_then(|(buf, _)| {
        let encoding = codepage
            .map(encoding_for_windows_codepage)
            .unwrap_or(encoding_rs::WINDOWS_1252);
        let (decoded, _, _) = encoding.decode(&buf);
        let cleaned = decoded.trim_end_matches('\0').trim();
        (!cleaned.is_empty()).then(|| cleaned.to_owned())
    })
}

fn read_msg_html_prop<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    base: &str,
    codepage: Option<u32>,
    budget: &mut MsgBudget,
) -> Option<String> {
    read_msg_string_prop(comp, base, PID_TAG_HTML, codepage, budget).or_else(|| {
        let path = format!("{base}/__substg1.0_{PID_TAG_HTML:04X}0102");
        let (buf, _) = read_msg_stream(comp, &path, budget)?;
        let decoded = if let Some(cp) = codepage {
            let (text, _, _) = encoding_for_windows_codepage(cp).decode(&buf);
            text.trim_end_matches('\0').to_owned()
        } else {
            match std::str::from_utf8(&buf) {
                Ok(text) => text
                    .trim_start_matches('\u{FEFF}')
                    .trim_end_matches('\0')
                    .to_owned(),
                Err(_) => {
                    let (text, _, _) = encoding_rs::WINDOWS_1252.decode(&buf);
                    text.trim_end_matches('\0').to_owned()
                }
            }
        };
        (!decoded.trim().is_empty()).then_some(decoded)
    })
}

fn read_msg_filetime_prop<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    base: &str,
    prop_id: u16,
    budget: &mut MsgBudget,
) -> Option<String> {
    let props_path = format!("{base}/__properties_version1.0");
    let (buf, _) = read_msg_stream(comp, &props_path, budget)?;
    let header_size = if base.is_empty() { 32 } else { 24 };
    let mut offset = header_size;
    while offset + 16 <= buf.len() {
        let ptype = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
        let pid = u16::from_le_bytes([buf[offset + 2], buf[offset + 3]]);
        if pid == prop_id && ptype == 0x0040 {
            let filetime = u64::from_le_bytes(buf[offset + 8..offset + 16].try_into().ok()?);
            return filetime_to_iso8601(filetime);
        }
        offset += 16;
    }
    None
}

fn filetime_to_iso8601(filetime: u64) -> Option<String> {
    const EPOCH_DIFF: u64 = 116_444_736_000_000_000;
    if filetime < EPOCH_DIFF {
        return None;
    }
    let hundred_ns = filetime - EPOCH_DIFF;
    let secs = (hundred_ns / 10_000_000) as i64;
    let days_since_epoch = secs / 86400;
    let time_of_day = secs % 86400;
    let (hour, min, sec) = (
        time_of_day / 3600,
        (time_of_day % 3600) / 60,
        time_of_day % 60,
    );
    let z = days_since_epoch + 719_468;
    let era = (if z >= 0 { z } else { z - 146_096 }) / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    Some(format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z"))
}

fn direct_child_storage_paths<F: Read + Seek>(
    comp: &cfb::CompoundFile<F>,
    message_root: &str,
    name_prefix: &str,
    budget: &mut MsgBudget,
) -> Vec<String> {
    let iter = if message_root.is_empty() {
        comp.read_root_storage()
    } else {
        match comp.read_storage(message_root) {
            Ok(iter) => iter,
            Err(_) => return Vec::new(),
        }
    };
    let mut paths = Vec::new();
    for entry in iter {
        if !entry.is_storage() || !entry.name().starts_with(name_prefix) {
            continue;
        }
        if paths.len() >= MAX_MSG_ATTACHMENTS {
            budget.truncated = true;
            break;
        }
        paths.push(entry.path().to_string_lossy().into_owned());
    }
    paths
}

fn read_msg_recipients<F: Read + Seek>(
    comp: &mut cfb::CompoundFile<F>,
    message_root: &str,
    codepage: Option<u32>,
    budget: &mut MsgBudget,
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let recip_paths = direct_child_storage_paths(comp, message_root, "__recip_version1.0_", budget);
    let mut to = Vec::new();
    let mut cc = Vec::new();
    let mut bcc = Vec::new();
    for path in &recip_paths {
        if budget.stream_bytes_read >= budget.max_stream_bytes {
            budget.truncated = true;
            break;
        }
        let display = read_msg_string_prop(comp, path, 0x3001, codepage, budget);
        let addr = read_msg_string_prop(comp, path, 0x39FE, codepage, budget)
            .or_else(|| read_msg_string_prop(comp, path, 0x3003, codepage, budget));
        let formatted = match (&display, &addr) {
            (Some(name), Some(email)) if name != email => format!("\"{name}\" <{email}>"),
            (_, Some(email)) => email.clone(),
            (Some(name), None) => name.clone(),
            _ => continue,
        };
        match read_msg_attach_or_recip_int_prop(comp, path, 0x0C15, budget).unwrap_or(1) {
            2 => cc.push(formatted),
            3 => bcc.push(formatted),
            _ => to.push(formatted),
        }
    }
    (to, cc, bcc)
}

/// Decompresses a `PR_RTF_COMPRESSED` (`0x10090102`) stream per MS-OXRTFCP (LZFu or raw MELA).
///
/// Accepts raw compressed RTF stream bytes. Returns `Some((decompressed_bytes, truncated))` on
/// valid MELA or LZFu headers, or `None` on short or unrecognized streams. Uses checked arithmetic
/// for `wasm32` safety, grows output incrementally from a bounded initial capacity (at most 64 KiB)
/// up to [`MAX_RTF_DECOMPRESSED_CAPACITY`], and retains partial decompressed bytes with
/// `truncated = true` when the output cap is reached or a MELA stream is shorter than `comp_size`.
pub(crate) fn decompress_rtf_compressed(data: &[u8]) -> Option<(Vec<u8>, bool)> {
    if data.len() < 16 {
        return None;
    }
    let comp_size = u32::from_le_bytes(data[0..4].try_into().ok()?);
    let raw_size = u32::from_le_bytes(data[4..8].try_into().ok()?);
    let magic = u32::from_le_bytes(data[8..12].try_into().ok()?);

    // Uncompressed MELA magic (`0x414C454D`).
    if magic == 0x414C_454D {
        let payload_len = usize::try_from(comp_size.saturating_sub(12)).ok()?;
        let capped_len = payload_len.min(MAX_RTF_DECOMPRESSED_CAPACITY);
        let end = 16usize.checked_add(capped_len)?;
        let available_end = end.min(data.len());
        let truncated = payload_len > MAX_RTF_DECOMPRESSED_CAPACITY || end > data.len();
        return Some((data[16..available_end].to_vec(), truncated));
    }
    // Compressed LZFu magic (`0x75465A4C`).
    if magic != 0x7546_5A4C {
        return None;
    }

    let mut dict = [0u8; 4096];
    let prebuf_len = COMPRESSED_RTF_PREBUF.len();
    dict[..prebuf_len].copy_from_slice(COMPRESSED_RTF_PREBUF);
    let mut dict_write = prebuf_len;

    let input = data.get(16..)?;
    let comp_payload = usize::try_from(comp_size.saturating_sub(12)).ok()?;
    let end = comp_payload.min(input.len());
    let initial_cap = usize::try_from(raw_size)
        .unwrap_or(64 * 1024)
        .min(64 * 1024);
    let mut output = Vec::with_capacity(initial_cap);
    let mut pos = 0usize;

    while pos < end {
        if output.len() >= MAX_RTF_DECOMPRESSED_CAPACITY {
            return Some((output, true));
        }
        let Some(&control) = input.get(pos) else {
            return Some((output, true));
        };
        pos = pos.checked_add(1)?;
        for bit in 0..8 {
            if pos >= end {
                return Some((output, false));
            }
            if output.len() >= MAX_RTF_DECOMPRESSED_CAPACITY {
                return Some((output, true));
            }
            if control & (1 << bit) != 0 {
                let next_pos = pos.checked_add(1)?;
                let (Some(&hi_b), Some(&lo_b)) = (input.get(pos), input.get(next_pos)) else {
                    return (!output.is_empty()).then_some((output, true));
                };
                pos = pos.checked_add(2)?;
                let hi = u16::from(hi_b);
                let lo = u16::from(lo_b);
                let offset = ((hi << 4) | (lo >> 4)) as usize;
                let length = (lo & 0x0F) as usize + 2;
                // MS-OXRTFCP end-of-stream marker: dictionary reference pointing to write cursor.
                if offset == (dict_write & 0xFFF) {
                    return Some((output, false));
                }
                for i in 0..length {
                    if output.len() >= MAX_RTF_DECOMPRESSED_CAPACITY {
                        return Some((output, true));
                    }
                    let byte = dict[(offset + i) & 0xFFF];
                    output.push(byte);
                    dict[dict_write & 0xFFF] = byte;
                    dict_write = dict_write.wrapping_add(1);
                }
            } else {
                let Some(&byte) = input.get(pos) else {
                    return (!output.is_empty()).then_some((output, true));
                };
                pos = pos.checked_add(1)?;
                output.push(byte);
                dict[dict_write & 0xFFF] = byte;
                dict_write = dict_write.wrapping_add(1);
            }
        }
    }
    Some((output, false))
}

/// Flushes accumulated RTF `\'xx` hex-escape bytes through the active Windows codepage.
fn flush_rtf_hex(
    hex_buf: &mut Vec<u8>,
    encoding: &'static encoding_rs::Encoding,
    output: &mut String,
) {
    if !hex_buf.is_empty() {
        let (decoded, _, _) = encoding.decode(hex_buf);
        output.push_str(&decoded);
        hex_buf.clear();
    }
}

/// Skips `count` ANSI fallback tokens following an RTF `\uN` Unicode scalar escape.
///
/// Each `\'xx` hex escape or escaped literal (`\\`, `\{`, `\}`) counts as one fallback token;
/// skips intervening CR/LF bytes and stops early at group boundaries `{` or `}`.
fn skip_rtf_fallback_tokens(bytes: &[u8], i: &mut usize, count: usize) {
    let len = bytes.len();
    for _ in 0..count {
        while *i < len && matches!(bytes[*i], b'\r' | b'\n') {
            *i += 1;
        }
        if *i >= len || matches!(bytes[*i], b'{' | b'}') {
            break;
        }
        if bytes[*i] == b'\\' {
            if *i + 3 < len && bytes[*i + 1] == b'\'' {
                *i += 4;
            } else if *i + 1 < len && matches!(bytes[*i + 1], b'\\' | b'{' | b'}') {
                *i += 2;
            } else {
                break;
            }
        } else {
            *i += 1;
        }
    }
}

/// Strips RTF control sequences from decompressed Outlook RTF into clean plain text.
///
/// Tracks `\ucN` fallback skip counts across `{`/`}` groups, combines UTF-16 surrogate pairs
/// across consecutive `\uN` controls, resolves `\ansicpgN` codepages for accumulated `\'xx`
/// hex-escape runs (defaulting to Windows-1252), and decodes literal 8-bit spans directly
/// through an explicitly declared `\ansicpgN` codepage (or as UTF-8 with ANSI fallback when
/// no explicit codepage was declared).
fn strip_rtf_to_plain_text(rtf: &[u8]) -> String {
    let bytes = rtf;
    let len = bytes.len();
    let mut output = String::with_capacity(len / 2);
    let mut hex_buf = Vec::new();
    let mut encoding = encoding_rs::WINDOWS_1252;
    let mut explicit_codepage = false;
    let mut uc: usize = 1;
    let mut uc_stack: Vec<usize> = Vec::new();
    let mut pending_high_surrogate: Option<u32> = None;
    let mut i = 0usize;
    let mut skip_depth: Option<usize> = None;
    let mut depth = 0usize;

    while i < len {
        match bytes[i] {
            b'{' => {
                pending_high_surrogate = None;
                flush_rtf_hex(&mut hex_buf, encoding, &mut output);
                uc_stack.push(uc);
                depth += 1;
                i += 1;
                if i + 1 < len && bytes[i] == b'\\' && bytes[i + 1] == b'*' && skip_depth.is_none()
                {
                    skip_depth = Some(depth);
                }
                if skip_depth.is_none() {
                    let rest = &bytes[i..];
                    if rest.starts_with(b"\\fonttbl")
                        || rest.starts_with(b"\\colortbl")
                        || rest.starts_with(b"\\stylesheet")
                        || rest.starts_with(b"\\info")
                    {
                        skip_depth = Some(depth);
                    }
                }
            }
            b'}' => {
                pending_high_surrogate = None;
                flush_rtf_hex(&mut hex_buf, encoding, &mut output);
                if let Some(sd) = skip_depth
                    && depth <= sd
                {
                    skip_depth = None;
                }
                depth = depth.saturating_sub(1);
                if let Some(prev_uc) = uc_stack.pop() {
                    uc = prev_uc;
                }
                i += 1;
            }
            b'\\' if skip_depth.is_none() => {
                i += 1;
                if i >= len {
                    break;
                }
                match bytes[i] {
                    b'\\' | b'{' | b'}' => {
                        pending_high_surrogate = None;
                        flush_rtf_hex(&mut hex_buf, encoding, &mut output);
                        output.push(bytes[i] as char);
                        i += 1;
                    }
                    b'\'' => {
                        pending_high_surrogate = None;
                        i += 1;
                        if i + 2 <= len {
                            if let Ok(hex_str) = std::str::from_utf8(&bytes[i..i + 2])
                                && let Ok(byte_val) = u8::from_str_radix(hex_str, 16)
                            {
                                hex_buf.push(byte_val);
                            }
                            i += 2;
                        }
                    }
                    b'u' if i + 1 < len
                        && (bytes[i + 1].is_ascii_digit() || bytes[i + 1] == b'-') =>
                    {
                        if !hex_buf.is_empty() {
                            pending_high_surrogate = None;
                            flush_rtf_hex(&mut hex_buf, encoding, &mut output);
                        }
                        i += 1;
                        let start = i;
                        if i < len && bytes[i] == b'-' {
                            i += 1;
                        }
                        while i < len && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        if let Ok(num_str) = std::str::from_utf8(&bytes[start..i])
                            && let Ok(code) = num_str.parse::<i32>()
                        {
                            let cp = if code < 0 {
                                u32::try_from(code.saturating_add(65536)).ok()
                            } else {
                                Some(code as u32)
                            };
                            if let Some(cp) = cp {
                                if (0xD800..=0xDBFF).contains(&cp) {
                                    pending_high_surrogate = Some(cp);
                                } else if (0xDC00..=0xDFFF).contains(&cp) {
                                    if let Some(hi) = pending_high_surrogate.take() {
                                        let combined =
                                            0x10000 + (((hi - 0xD800) << 10) | (cp - 0xDC00));
                                        if let Some(ch) = char::from_u32(combined) {
                                            output.push(ch);
                                        }
                                    }
                                } else {
                                    pending_high_surrogate = None;
                                    if let Some(ch) = char::from_u32(cp) {
                                        output.push(ch);
                                    }
                                }
                            } else {
                                pending_high_surrogate = None;
                            }
                        } else {
                            pending_high_surrogate = None;
                        }
                        if i < len && bytes[i] == b' ' {
                            i += 1;
                        }
                        skip_rtf_fallback_tokens(bytes, &mut i, uc);
                    }
                    _ => {
                        pending_high_surrogate = None;
                        flush_rtf_hex(&mut hex_buf, encoding, &mut output);
                        let wstart = i;
                        while i < len && bytes[i].is_ascii_alphabetic() {
                            i += 1;
                        }
                        let word = &bytes[wstart..i];
                        let pstart = i;
                        if i < len && (bytes[i] == b'-' || bytes[i].is_ascii_digit()) {
                            if bytes[i] == b'-' {
                                i += 1;
                            }
                            while i < len && bytes[i].is_ascii_digit() {
                                i += 1;
                            }
                        }
                        let param = (i > pstart)
                            .then(|| {
                                std::str::from_utf8(&bytes[pstart..i])
                                    .ok()?
                                    .parse::<i32>()
                                    .ok()
                            })
                            .flatten();
                        if i < len && bytes[i] == b' ' {
                            i += 1;
                        }
                        match word {
                            b"par" | b"line" => output.push('\n'),
                            b"tab" => output.push('\t'),
                            b"uc" => {
                                if let Some(n) = param
                                    && n >= 0
                                {
                                    uc = (n as usize).min(16);
                                }
                            }
                            b"ansicpg" => {
                                if let Some(cp) = param
                                    && cp > 0
                                {
                                    encoding = encoding_for_windows_codepage(cp as u32);
                                    explicit_codepage = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            b'\r' | b'\n' if skip_depth.is_none() => i += 1,
            _ if skip_depth.is_some() => i += 1,
            _ => {
                pending_high_surrogate = None;
                flush_rtf_hex(&mut hex_buf, encoding, &mut output);
                let start = i;
                while i < len && !matches!(bytes[i], b'{' | b'}' | b'\\' | b'\r' | b'\n') {
                    i += 1;
                }
                if explicit_codepage {
                    let (decoded, _, _) = encoding.decode(&bytes[start..i]);
                    output.push_str(&decoded);
                } else {
                    match std::str::from_utf8(&bytes[start..i]) {
                        Ok(s) => output.push_str(s),
                        Err(_) => {
                            let (decoded, _, _) = encoding.decode(&bytes[start..i]);
                            output.push_str(&decoded);
                        }
                    }
                }
            }
        }
    }
    flush_rtf_hex(&mut hex_buf, encoding, &mut output);

    let mut collapsed = String::with_capacity(output.len());
    let mut nl_run = 0u32;
    for ch in output.chars() {
        if ch == '\n' {
            nl_run += 1;
            if nl_run <= 2 {
                collapsed.push('\n');
            }
        } else {
            nl_run = 0;
            collapsed.push(ch);
        }
    }
    collapsed.trim().to_owned()
}

fn open_msg_cfb_from_bytes<'a>(
    bytes: &'a [u8],
) -> Result<cfb::CompoundFile<Cursor<Cow<'a, [u8]>>>, String> {
    match cfb::CompoundFile::open(Cursor::new(Cow::Borrowed(bytes))) {
        Ok(comp) => Ok(comp),
        Err(first_err) => {
            let padded = pad_cfb_to_fat_size(bytes, crate::binary::MAX_PHYSICAL_BYTES);
            if matches!(padded, Cow::Borrowed(_)) {
                return Err(format!("invalid Outlook MSG OLE2 container: {first_err}"));
            }
            cfb::CompoundFile::open(Cursor::new(padded))
                .map_err(|e| format!("invalid Outlook MSG OLE2 container: {e}"))
        }
    }
}

/// Inspects an Outlook `.msg` OLE2 MAPI container without leaking body prose.
pub(crate) fn inspect_msg_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    if file_len > crate::binary::MAX_PHYSICAL_BYTES {
        return Err("Outlook MSG physical byte cap exceeded".into());
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut ole = match cfb::CompoundFile::open(&mut *reader) {
        Ok(ole) => ole,
        Err(_) => {
            // Retry with FAT-padding on bounded prefix up to 16 MiB.
            reader.seek(SeekFrom::Start(0))?;
            let mut raw = Vec::new();
            reader
                .take((MAX_EMAIL_BYTES + 1) as u64)
                .read_to_end(&mut raw)?;
            if raw.len() > MAX_EMAIL_BYTES {
                return Err("Outlook MSG exceeds 16 MiB FAT-padding recovery cap".into());
            }
            let mut comp = open_msg_cfb_from_bytes(&raw)?;
            return populate_msg_metadata(&mut comp, metadata);
        }
    };
    let res = populate_msg_metadata(&mut ole, metadata);
    let _ = reader.seek(SeekFrom::Start(0));
    res
}

fn populate_msg_metadata<F: Read + Seek>(
    ole: &mut cfb::CompoundFile<F>,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    let (_, disagreement) =
        crate::detect::format_type(None, Some("msg"), &metadata.format.extension);
    metadata.format.detected_mime = Some("application/vnd.ms-outlook".to_owned());
    metadata.format.detected_name = Some("Microsoft Outlook Message (MSG)".to_owned());
    metadata.format.bucket = "Personal Info".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = "ole-msg-mapi".to_owned();
    metadata.extraction_support = SupportStatus::Supported;

    let mut budget = MsgBudget::new();
    let msg_cp = read_msg_int_prop(ole, "", PID_TAG_MESSAGE_CODEPAGE, &mut budget);
    let inet_cp = read_msg_int_prop(ole, "", PID_TAG_INTERNET_CODEPAGE, &mut budget);
    let codepage = msg_cp.or(inet_cp);

    if let Some(subject) = read_msg_string_prop(ole, "", 0x0037, codepage, &mut budget) {
        add_property(
            metadata,
            EmbeddedMetadataField::Title,
            crate::opml::truncate_chars(&subject, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    let sender = read_msg_string_prop(ole, "", 0x0C1A, codepage, &mut budget)
        .or_else(|| read_msg_string_prop(ole, "", 0x0C1F, codepage, &mut budget))
        .or_else(|| read_msg_string_prop(ole, "", 0x0065, codepage, &mut budget))
        .or_else(|| read_msg_string_prop(ole, "", 0x0042, codepage, &mut budget));
    if let Some(author) = sender {
        add_property(
            metadata,
            EmbeddedMetadataField::Author,
            crate::opml::truncate_chars(&author, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(topic) = read_msg_string_prop(ole, "", 0x0070, codepage, &mut budget) {
        add_property(
            metadata,
            EmbeddedMetadataField::Subject,
            crate::opml::truncate_chars(&topic, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }
    if let Some(date) = read_msg_filetime_prop(ole, "", 0x0039, &mut budget)
        .or_else(|| read_msg_filetime_prop(ole, "", 0x0E06, &mut budget))
    {
        add_property(
            metadata,
            EmbeddedMetadataField::CreatedAt,
            crate::opml::truncate_chars(&date, MAX_EMAIL_METADATA_CHARS),
            Completeness::Exact,
        );
    }

    let attach_paths = direct_child_storage_paths(ole, "", "__attach_", &mut budget);
    for path in &attach_paths {
        let name = read_msg_string_prop(ole, path, 0x3707, codepage, &mut budget)
            .or_else(|| read_msg_string_prop(ole, path, 0x3704, codepage, &mut budget))
            .or_else(|| read_msg_string_prop(ole, path, 0x3001, codepage, &mut budget))
            .unwrap_or_else(|| "attachment".to_owned());
        add_schema(
            metadata,
            SchemaKind::Embedded,
            crate::opml::truncate_chars(&name, MAX_EMAIL_METADATA_CHARS),
            FactSource::ContainerIndex,
        );
    }

    if budget.truncated {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "Outlook MSG metadata scan exceeded bounded stream or attachment cap",
            None,
        );
        mark_partial(metadata);
    }

    add_count(
        metadata,
        NativeUnit::Document,
        Some(1),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    add_provenance(
        metadata,
        "ole-msg-mapi",
        "mapi-properties",
        FactSource::NativeStructure,
    );
    Ok(())
}

/// Cumulative traversal and output budget enforced across recursive `.msg`-in-`.msg` extraction.
struct MsgBudget {
    messages_seen: usize,
    max_messages: usize,
    stream_bytes_read: usize,
    max_stream_bytes: usize,
    output_chars: usize,
    max_output_chars: usize,
    truncated: bool,
}

impl MsgBudget {
    fn new() -> Self {
        Self {
            messages_seen: 0,
            max_messages: MAX_MSG_TOTAL_MESSAGES,
            stream_bytes_read: 0,
            max_stream_bytes: MAX_MSG_TOTAL_STREAM_BYTES,
            output_chars: 0,
            max_output_chars: MAX_MSG_TOTAL_OUTPUT_CHARS,
            truncated: false,
        }
    }

    fn push_text(&mut self, out: &mut String, text: &str) {
        if self.output_chars >= self.max_output_chars {
            self.truncated = true;
            return;
        }
        let remaining = self.max_output_chars - self.output_chars;
        let char_count = text.chars().count();
        if char_count <= remaining {
            out.push_str(text);
            self.output_chars += char_count;
        } else {
            out.extend(text.chars().take(remaining));
            self.output_chars = self.max_output_chars;
            self.truncated = true;
        }
    }
}

/// Extracts an Outlook `.msg` OLE2 MAPI container from any seekable reader (up to 256 MiB)
/// into bounded GFM Markdown `DocumentBlock` units without buffering large files into memory.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn extract_msg_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if file_len > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("email", "container physical byte cap exceeded");
        return;
    }
    if let Err(err) = reader.seek(SeekFrom::Start(0)) {
        report.error(
            "email",
            format!("failed to rewind Outlook MSG reader: {err}"),
        );
        return;
    }
    let mut md = String::new();
    let mut budget = MsgBudget::new();
    match cfb::CompoundFile::open(&mut *reader) {
        Ok(mut ole) => render_msg_at(&mut ole, "", 0, &mut md, &mut budget),
        Err(_) => {
            if let Err(err) = reader.seek(SeekFrom::Start(0)) {
                report.error(
                    "email",
                    format!("failed to rewind Outlook MSG reader: {err}"),
                );
                return;
            }
            let mut raw = Vec::new();
            if let Err(err) = reader
                .take((MAX_EMAIL_BYTES + 1) as u64)
                .read_to_end(&mut raw)
            {
                report.error(
                    "email",
                    format!("failed to read Outlook MSG fallback: {err}"),
                );
                return;
            }
            if raw.len() > MAX_EMAIL_BYTES {
                report.error(
                    "email",
                    "Outlook MSG exceeds 16 MiB FAT-padding recovery cap",
                );
                return;
            }
            match open_msg_cfb_from_bytes(&raw) {
                Ok(mut ole) => render_msg_at(&mut ole, "", 0, &mut md, &mut budget),
                Err(err) => {
                    report.error("email", err);
                    return;
                }
            }
        }
    }

    let (blocks, unit_capped) = split_markdown_blocks(&md);
    emit_document_blocks(report, options, blocks, budget.truncated || unit_capped);
}

/// Extracts an Outlook `.msg` OLE2 MAPI container (including LZFu RTF & nested `.msg`) into GFM Markdown.
pub(crate) fn extract_msg_bytes(
    bytes: &[u8],
    report: &mut InspectReport,
    options: &InspectOptions,
) {
    if bytes.len() as u64 > crate::binary::MAX_PHYSICAL_BYTES {
        report.error("email", "container physical byte cap exceeded");
        return;
    }
    let mut ole = match open_msg_cfb_from_bytes(bytes) {
        Ok(ole) => ole,
        Err(err) => {
            report.error("email", err);
            return;
        }
    };

    let mut md = String::new();
    let mut budget = MsgBudget::new();
    render_msg_at(&mut ole, "", 0, &mut md, &mut budget);

    let (blocks, unit_capped) = split_markdown_blocks(&md);
    emit_document_blocks(report, options, blocks, budget.truncated || unit_capped);
}

fn render_msg_at<F: Read + Seek>(
    ole: &mut cfb::CompoundFile<F>,
    root: &str,
    depth: usize,
    out: &mut String,
    budget: &mut MsgBudget,
) {
    if depth > MAX_MSG_NESTING_DEPTH
        || budget.messages_seen >= budget.max_messages
        || budget.stream_bytes_read >= budget.max_stream_bytes
        || budget.output_chars >= budget.max_output_chars
    {
        budget.truncated = true;
        return;
    }
    budget.messages_seen += 1;

    let msg_cp = read_msg_int_prop(ole, root, PID_TAG_MESSAGE_CODEPAGE, budget);
    let inet_cp = read_msg_int_prop(ole, root, PID_TAG_INTERNET_CODEPAGE, budget);
    let codepage = msg_cp.or(inet_cp);
    let html_cp = inet_cp.or(msg_cp);

    let heading_prefix = if depth == 0 { "#" } else { "##" };
    if let Some(subject) = read_msg_string_prop(ole, root, 0x0037, codepage, budget) {
        budget.push_text(out, &format!("{heading_prefix} {subject}\n\n"));
    }

    let mut meta_lines = Vec::new();
    let sender_name = read_msg_string_prop(ole, root, 0x0C1A, codepage, budget);
    let sender_email = read_msg_string_prop(ole, root, 0x0C1F, codepage, budget)
        .or_else(|| read_msg_string_prop(ole, root, 0x0065, codepage, budget));
    match (sender_name, sender_email) {
        (Some(n), Some(e)) if n != e => meta_lines.push(format!("- **From:** {n} <{e}>")),
        (Some(n), _) => meta_lines.push(format!("- **From:** {n}")),
        (None, Some(e)) => meta_lines.push(format!("- **From:** {e}")),
        (None, None) => {}
    }

    let (to_list, cc_list, bcc_list) = read_msg_recipients(ole, root, codepage, budget);
    if !to_list.is_empty() {
        meta_lines.push(format!("- **To:** {}", to_list.join(", ")));
    } else if let Some(to) = read_msg_string_prop(ole, root, 0x0E04, codepage, budget) {
        meta_lines.push(format!("- **To:** {to}"));
    }
    if !cc_list.is_empty() {
        meta_lines.push(format!("- **Cc:** {}", cc_list.join(", ")));
    } else if let Some(cc) = read_msg_string_prop(ole, root, 0x0E03, codepage, budget) {
        meta_lines.push(format!("- **Cc:** {cc}"));
    }
    if !bcc_list.is_empty() {
        meta_lines.push(format!("- **Bcc:** {}", bcc_list.join(", ")));
    }
    if let Some(date) = read_msg_filetime_prop(ole, root, 0x0039, budget)
        .or_else(|| read_msg_filetime_prop(ole, root, 0x0E06, budget))
    {
        meta_lines.push(format!("- **Date:** {date}"));
    }
    if !meta_lines.is_empty() {
        let joined = meta_lines.join("\n");
        budget.push_text(out, &joined);
        budget.push_text(out, "\n\n");
    }

    if let Some(body) = read_msg_string_prop(ole, root, 0x1000, codepage, budget) {
        budget.push_text(out, &body);
        budget.push_text(out, "\n");
    } else if let Some(html) = read_msg_html_prop(ole, root, html_cp, budget) {
        let (converted, t_cap) = crate::web::html_to_markdown(&html);
        budget.truncated |= t_cap;
        budget.push_text(out, converted.trim());
        budget.push_text(out, "\n");
    } else if let Some((rtf_raw, stream_trunc)) =
        read_msg_stream(ole, &format!("{root}/__substg1.0_10090102"), budget)
        && let Some((decompressed, rtf_trunc)) = decompress_rtf_compressed(&rtf_raw)
    {
        budget.truncated |= stream_trunc || rtf_trunc;
        let plain = strip_rtf_to_plain_text(&decompressed);
        if !plain.is_empty() {
            budget.push_text(out, &plain);
            budget.push_text(out, "\n");
        }
    }

    let attach_paths = direct_child_storage_paths(ole, root, "__attach_", budget);
    let mut regular_attachments = Vec::new();
    let mut embedded_paths = Vec::new();
    for path in &attach_paths {
        if budget.stream_bytes_read >= budget.max_stream_bytes {
            budget.truncated = true;
            break;
        }
        let name = read_msg_string_prop(ole, path, 0x3707, codepage, budget)
            .or_else(|| read_msg_string_prop(ole, path, 0x3704, codepage, budget))
            .or_else(|| read_msg_string_prop(ole, path, 0x3001, codepage, budget))
            .unwrap_or_else(|| "attachment".to_owned());
        let method = read_msg_attach_or_recip_int_prop(ole, path, PID_TAG_ATTACH_METHOD, budget);
        let embedded = format!("{path}/__substg1.0_{PID_TAG_ATTACH_DATA_OBJECT:04X}000D");
        if ole.is_storage(&embedded) && matches!(method, None | Some(ATTACH_METHOD_EMBEDDED_MSG)) {
            regular_attachments.push((name, "message/rfc822".to_owned()));
            embedded_paths.push(embedded);
        } else {
            let mime = read_msg_string_prop(ole, path, 0x370E, codepage, budget)
                .unwrap_or_else(|| "application/octet-stream".to_owned());
            regular_attachments.push((name, mime));
        }
    }

    if !regular_attachments.is_empty() {
        budget.push_text(out, "\n## Attachments\n\n");
        for (name, mime) in regular_attachments {
            budget.push_text(out, &format!("- `{name}` ({mime})\n"));
        }
    }

    for embedded_root in embedded_paths {
        if budget.messages_seen >= budget.max_messages
            || budget.stream_bytes_read >= budget.max_stream_bytes
            || budget.output_chars >= budget.max_output_chars
        {
            budget.truncated = true;
            break;
        }
        budget.push_text(out, "\n---\n\n");
        render_msg_at(ole, &embedded_root, depth + 1, out, budget);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn build_mela_stream(rtf_payload: &[u8]) -> Vec<u8> {
        let comp_size = (rtf_payload.len() as u32).saturating_add(12);
        let raw_size = rtf_payload.len() as u32;
        let mut out = Vec::with_capacity(16 + rtf_payload.len());
        out.extend_from_slice(&comp_size.to_le_bytes());
        out.extend_from_slice(&raw_size.to_le_bytes());
        out.extend_from_slice(&0x414C_454Du32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(rtf_payload);
        out
    }

    fn build_msg_with_rtf(rtf_stream: &[u8]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut comp = cfb::CompoundFile::create(cursor).expect("create cfb");
        comp.create_stream("/__substg1.0_10090102")
            .expect("create rtf stream")
            .write_all(rtf_stream)
            .expect("write rtf stream");
        comp.into_inner().into_inner()
    }

    #[test]
    fn rtf_literal_windows1252_byte_decodes_without_replacement_char() {
        // Literal Windows-1252 0xE9 ('é') inside a MELA .msg RTF body must decode to 'é', never U+FFFD.
        let rtf = b"{\\rtf1\\ansi\\ansicpg1252 Caf\xe9 cr\xe8me}";
        let plain = strip_rtf_to_plain_text(rtf);
        assert_eq!(plain, "Café crème");
        assert!(!plain.contains('\u{FFFD}'));

        let msg_bytes = build_msg_with_rtf(&build_mela_stream(rtf));
        let mut report = InspectReport::default();
        extract_msg_bytes(&msg_bytes, &mut report, &InspectOptions::default());
        assert!(
            report.errors.is_empty(),
            "unexpected errors: {:?}",
            report.errors
        );
        assert!(!report.text.truncated);
        assert!(
            report.text.content.contains("Café crème"),
            "expected decoded Windows-1252 text, got: {:?}",
            report.text.content
        );
        assert!(!report.text.content.contains('\u{FFFD}'));
    }

    #[test]
    fn rtf_surrogate_pairs_combine_to_astral_scalars_and_drop_lone_surrogates() {
        // Signed 16-bit UTF-16 surrogate pairs:
        // U+1F600 ('😀'): hi = 0xD83D (-10179), lo = 0xDE00 (-8704)
        // U+1F400 ('🐀'): hi = 0xD83D (-10179), lo = 0xDC00 (-9216)
        let rtf_signed = b"{\\rtf1\\ansi\\uc1 Hi \\u-10179?\\u-8704? and \\u-10179?\\u-9216?}";
        assert_eq!(strip_rtf_to_plain_text(rtf_signed), "Hi 😀 and 🐀");

        // Unsigned surrogate pair form (\u55357?\u56832? -> 😀 U+1F600).
        let rtf_unsigned = b"{\\rtf1\\ansi\\uc1 Smile \\u55357?\\u56832?!}";
        assert_eq!(strip_rtf_to_plain_text(rtf_unsigned), "Smile 😀!");

        // Unpaired high and low surrogates are dropped cleanly without panicking or U+FFFD.
        let rtf_lone = b"{\\rtf1\\ansi\\uc1 A\\u-10179?B\\u-8704?C}";
        let lone_out = strip_rtf_to_plain_text(rtf_lone);
        assert_eq!(lone_out, "ABC");
        assert!(!lone_out.contains('\u{FFFD}'));
    }

    #[test]
    fn rtf_explicit_ansicpg_decodes_ambiguous_utf8_bytes_through_declared_codepage() {
        // Under explicit \ansicpg1252, literal bytes 0xC2 0xA9 are Windows-1252 "Â©", NOT UTF-8 "©".
        let rtf_cp1252 = b"{\\rtf1\\ansi\\ansicpg1252 \xc2\xa9 Caf\xe9}";
        assert_eq!(strip_rtf_to_plain_text(rtf_cp1252), "Â© Café");

        // End-to-end MELA .msg extraction preserves declared CP1252 literal bytes.
        let msg_bytes = build_msg_with_rtf(&build_mela_stream(rtf_cp1252));
        let mut report = InspectReport::default();
        extract_msg_bytes(&msg_bytes, &mut report, &InspectOptions::default());
        assert!(
            report.errors.is_empty(),
            "unexpected errors: {:?}",
            report.errors
        );
        assert!(
            report.text.content.contains("Â© Café"),
            "expected CP1252 'Â© Café', got: {:?}",
            report.text.content
        );

        // Under explicit \ansicpg65001 (UTF-8), the exact same bytes decode as "©".
        let rtf_utf8 = b"{\\rtf1\\ansi\\ansicpg65001 \xc2\xa9 Smile \\u55357?\\u56832?}";
        assert_eq!(strip_rtf_to_plain_text(rtf_utf8), "© Smile 😀");

        // Without an explicit \ansicpg declaration, valid UTF-8 literal bytes remain UTF-8.
        let rtf_undeclared = b"{\\rtf1\\ansi \xc2\xa9}";
        assert_eq!(strip_rtf_to_plain_text(rtf_undeclared), "©");
    }

    #[test]
    fn oversized_mela_msg_retains_body_prefix_and_marks_partial() {
        // Build a MELA RTF body exceeding MAX_MSG_STREAM_BYTES (8 MiB).
        let prefix = b"{\\rtf1\\ansi\\ansicpg1252 MELA_PREFIX_MARKER Caf\xe9 ";
        let total_rtf_len = MAX_MSG_STREAM_BYTES + 4096;
        let mut rtf = Vec::with_capacity(total_rtf_len);
        rtf.extend_from_slice(prefix);
        rtf.resize(total_rtf_len - 1, b'A');
        rtf.push(b'}');

        let msg_bytes = build_msg_with_rtf(&build_mela_stream(&rtf));

        // 1. Default text extraction retains the prefix and flags truncation.
        let mut report = InspectReport::default();
        extract_msg_bytes(&msg_bytes, &mut report, &InspectOptions::default());
        assert!(
            report.errors.is_empty(),
            "unexpected errors: {:?}",
            report.errors
        );
        assert!(
            report.text.content.contains("MELA_PREFIX_MARKER Café"),
            "retained body prefix must survive >8 MiB MELA clipping"
        );
        assert!(
            report.text.truncated,
            "oversized MELA body must flag text.truncated"
        );

        // 2. Native-selection extraction marks Completeness::Partial and emits content_limit warning.
        let mut sel_report = InspectReport::default();
        let sel_opts = InspectOptions {
            native_selection: Some(crate::reports::NativeSelection::All),
            ..InspectOptions::default()
        };
        extract_msg_bytes(&msg_bytes, &mut sel_report, &sel_opts);
        assert!(sel_report.errors.is_empty());
        assert!(
            sel_report.native_units.iter().any(|u| u
                .text
                .as_deref()
                .is_some_and(|t| t.contains("MELA_PREFIX_MARKER Café"))),
            "retained prefix must be present in native units"
        );
        assert!(sel_report.text.truncated);
        assert_eq!(
            sel_report.native_available.completeness,
            Completeness::Partial,
            "oversized MELA body must mark Completeness::Partial"
        );
        assert!(
            sel_report
                .structured_diagnostics
                .iter()
                .any(|d| d.code == "content_limit" && d.severity == DiagnosticSeverity::Warning),
            "oversized MELA body must emit truncation warning, got: {:?}",
            sel_report.structured_diagnostics
        );
    }

    #[test]
    fn tiny_malformed_ole2_headers_do_not_allocate_and_fail_cleanly() {
        let cases = [(9u16, 4095u32), (12u16, 63u32)];
        for (sector_power, fat_sectors) in cases {
            let mut header = vec![0u8; 76];
            header[..8].copy_from_slice(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);
            header[30..32].copy_from_slice(&sector_power.to_le_bytes());
            header[44..48].copy_from_slice(&fat_sectors.to_le_bytes());

            let padded = pad_cfb_to_fat_size(&header, crate::binary::MAX_PHYSICAL_BYTES);
            assert!(
                matches!(padded, Cow::Borrowed(_)),
                "76-byte forged header (sector_power={sector_power}, fat_sectors={fat_sectors}) must not allocate"
            );

            let mut cursor = Cursor::new(header.as_slice());
            let mut metadata = DocumentMetadata::default();
            assert!(
                inspect_msg_reader(&mut cursor, header.len() as u64, &mut metadata).is_err(),
                "inspect_msg_reader must reject tiny malformed OLE2 header"
            );

            let mut report = InspectReport::default();
            extract_msg_bytes(&header, &mut report, &InspectOptions::default());
            assert!(
                !report.errors.is_empty(),
                "extract_msg_bytes must record an error on tiny malformed OLE2 header"
            );
        }
    }
}
