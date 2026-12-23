//! Module: glassbox-inspect pure-Rust EXIF/XMP, audio tag, and non-ZIP archive inspection.
//! File: media_and_archives.rs.
//! Responsibility: Provide bounded, zero-FFmpeg, WASM-safe inspection for:
//! - Raster image EXIF/XMP tags (`nom-exif`) and OGC GeoTIFF 1.1 IFD georeferencing
//! - Audio file header properties and tags (`lofty`: MP3, M4A, FLAC, WAV, OGG, Opus, AIFF)
//! - TAR, GZIP / TAR.GZ, and 7z archive entry listing with unsafe-path detection.

use crate::metadata::{
    add_count, add_diagnostic, add_property, add_provenance, add_schema, mark_partial,
};
use crate::opml::truncate_chars;
use crate::reports::{
    ArchiveMetadataSignals, AudioMetadataSignals, Completeness, DiagnosticSeverity,
    DiagnosticStage, DocumentMetadata, EmbeddedMetadataField, EncryptionStatus, FactSource,
    NativeUnit, SchemaKind, SupportStatus,
};
use std::collections::HashSet;
use std::io::{Cursor, Read, Seek, SeekFrom};

const MAX_EXIF_TAGS: usize = 64;
const MAX_EXIF_ITER_ENTRIES: usize = 256;
const MAX_EXIF_VALUE_CHARS: usize = 256;
const MAX_PREFLIGHT_IFDS: usize = 64;
const MAX_PREFLIGHT_IFD_ENTRIES: u64 = 4_096;
const MAX_ARCHIVE_ENTRIES: usize = 4_096;
const MAX_ARCHIVE_TOTAL_BYTES: u64 = 256 << 20;
const MAX_GZIP_SCAN_BYTES: usize = 64 << 20;
const MAX_SEVENZ_MEM_KIB: usize = 256 * 1024;
const MAX_SEVENZ_SYMLINK_BYTES: u64 = 4_096;
const MAX_SEVENZ_SYMLINK_BUDGET_BYTES: u64 = 64 * 1024;
const UNIX_S_IFMT: u32 = 0o170000;
const UNIX_S_IFLNK: u32 = 0o120000;
const SEVENZ_SIGNATURE: [u8; 6] = [b'7', b'z', 0xBC, 0xAF, 0x27, 0x1C];
const SEVENZ_START_HEADER_LEN: u64 = 32;
const SEVENZ_K_ENCODED_HEADER: u8 = 0x17;
const SEVENZ_AES256_CODER_ID: [u8; 4] = [0x06, 0xF1, 0x07, 0x01];
const MAX_SEVENZ_NEXT_HEADER_PROBE: usize = 64 * 1024;
const MAX_AUDIO_SCAN_BYTES: u64 = 64 << 20;

const JPEG_APP1_MARKER: [u8; 2] = [0xFF, 0xE1];
const EXIF_APP1_SIGNATURE: &[u8] = b"Exif\0\0";
const XMP_SIGNATURE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// Returns true when an archive entry or link target path contains path-traversal,
/// raw backslashes, Windows drive prefixes, NUL bytes, or absolute-path indicators.
pub(crate) fn is_unsafe_archive_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\0') || path.starts_with('/') || path.contains('\\') {
        return true;
    }
    if path.len() >= 2 && path.as_bytes()[0].is_ascii_alphabetic() && path.as_bytes()[1] == b':' {
        return true;
    }
    path.split('/').any(|seg| seg == "..")
}

/// Reads an unsigned integer of `len` bytes (`<= 8`) from `bytes` at `at` in TIFF byte order.
fn read_tiff_u64(bytes: &[u8], at: usize, len: usize, big_endian: bool) -> Option<u64> {
    let raw = bytes.get(at..at.checked_add(len)?)?;
    Some(raw.iter().enumerate().fold(0u64, |acc, (idx, &b)| {
        let shift = if big_endian { len - 1 - idx } else { idx } * 8;
        acc | (u64::from(b) << shift)
    }))
}

/// Finds the embedded TIFF payload inside a JPEG `APP1 Exif\0\0` segment, if present.
fn find_jpeg_exif_tiff_payload(bytes: &[u8]) -> Option<&[u8]> {
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        let rel = bytes[pos..]
            .windows(2)
            .position(|w| w == JPEG_APP1_MARKER)?;
        let len_off = pos + rel + 2;
        if len_off + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([bytes[len_off], bytes[len_off + 1]]) as usize;
        let payload_start = len_off + 2;
        let payload_end = len_off.saturating_add(seg_len).min(bytes.len());
        if payload_end <= payload_start {
            pos = payload_start.min(bytes.len());
            continue;
        }
        if let Some(tiff) = bytes[payload_start..payload_end].strip_prefix(EXIF_APP1_SIGNATURE) {
            return Some(tiff);
        }
        pos = payload_end;
    }
    None
}

/// Validates a Classic TIFF (`42`) or BigTIFF (`43`) IFD chain and sub-IFD pointers for
/// zero, cyclic, or out-of-bounds offsets before invoking `nom-exif`.
///
/// Accepts raw TIFF bytes. Returns `Ok(())` when every reachable IFD and sub-IFD pointer
/// (`0x8769` ExifIFD, `0x8825` GPSIFD, `0xA005` InteropIFD, `0x014A` SubIFDs) is non-zero,
/// strictly in-bounds with checked arithmetic, and acyclic; returns `Err(reason)` otherwise.
fn preflight_tiff_ifd_chain(tiff: &[u8]) -> Result<(), &'static str> {
    let big_endian = match tiff.get(..2) {
        Some(b"II") => false,
        Some(b"MM") => true,
        _ => return Err("invalid TIFF byte-order header"),
    };
    let version = read_tiff_u64(tiff, 2, 2, big_endian).ok_or("truncated TIFF version")?;
    let (bigtiff, header_len, ptr_width, count_width, entry_size) = match version {
        42 => (false, 8usize, 4usize, 2usize, 12usize),
        43 => {
            let off_sz = read_tiff_u64(tiff, 4, 2, big_endian).ok_or("truncated BigTIFF header")?;
            let rsv = read_tiff_u64(tiff, 6, 2, big_endian).ok_or("truncated BigTIFF header")?;
            if off_sz != 8 || rsv != 0 {
                return Err("invalid BigTIFF offset size or reserved field");
            }
            (true, 16usize, 8usize, 8usize, 20usize)
        }
        _ => return Err("unsupported TIFF magic version"),
    };
    let tiff_len = tiff.len() as u64;
    let first_off = read_tiff_u64(tiff, if bigtiff { 8 } else { 4 }, ptr_width, big_endian)
        .ok_or("truncated TIFF first IFD offset")?;
    if first_off < header_len as u64 || first_off >= tiff_len {
        return Err("TIFF first IFD offset out of bounds");
    }

    let mut visited = HashSet::new();
    let mut pending = vec![first_off];
    while let Some(ifd_off) = pending.pop() {
        if !visited.insert(ifd_off) {
            return Err("cyclic TIFF IFD offset detected");
        }
        if visited.len() > MAX_PREFLIGHT_IFDS {
            return Err("TIFF IFD chain limit exceeded");
        }
        let ifd_pos = usize::try_from(ifd_off).map_err(|_| "TIFF IFD offset overflow")?;
        let count_end = ifd_pos
            .checked_add(count_width)
            .filter(|&e| e <= tiff.len())
            .ok_or("TIFF IFD entry count out of bounds")?;
        let entries = read_tiff_u64(tiff, ifd_pos, count_width, big_endian)
            .ok_or("unreadable TIFF IFD entry count")?;
        if entries > MAX_PREFLIGHT_IFD_ENTRIES {
            return Err("TIFF IFD entry count cap exceeded");
        }
        let entries_usize = usize::try_from(entries).map_err(|_| "TIFF IFD count overflow")?;
        let table_bytes = entries_usize
            .checked_mul(entry_size)
            .ok_or("TIFF IFD table size overflow")?;
        let next_pos = count_end
            .checked_add(table_bytes)
            .ok_or("TIFF IFD table end overflow")?;
        let next_end = next_pos
            .checked_add(ptr_width)
            .filter(|&e| e <= tiff.len())
            .ok_or("TIFF IFD table exceeds payload bounds")?;
        let _ = next_end;

        for idx in 0..entries_usize {
            let at = count_end + idx * entry_size;
            let tag = read_tiff_u64(tiff, at, 2, big_endian).ok_or("unreadable TIFF tag")? as u16;
            if !matches!(tag, 0x8769 | 0x8825 | 0xA005 | 0x014A) {
                continue;
            }
            let count_len = if bigtiff { 8 } else { 4 };
            let count = read_tiff_u64(tiff, at + 4, count_len, big_endian)
                .ok_or("unreadable sub-IFD count")?;
            let val_off = at + 4 + count_len;
            if count == 0 || count > MAX_PREFLIGHT_IFDS as u64 {
                return Err("invalid sub-IFD pointer count");
            }
            let raw_val = read_tiff_u64(tiff, val_off, ptr_width, big_endian)
                .ok_or("unreadable sub-IFD pointer")?;
            if count == 1 {
                if raw_val < header_len as u64 || raw_val >= tiff_len {
                    return Err("sub-IFD offset zero or out of bounds");
                }
                if visited.contains(&raw_val) {
                    return Err("cyclic sub-IFD offset detected");
                }
                pending.push(raw_val);
            } else {
                let field_type = read_tiff_u64(tiff, at + 2, 2, big_endian).unwrap_or(0) as u16;
                let elem_sz = match field_type {
                    4 | 13 => 4usize,
                    16 | 18 => 8usize,
                    _ => return Err("unsupported sub-IFD pointer type"),
                };
                let arr_pos = usize::try_from(raw_val).map_err(|_| "sub-IFD array overflow")?;
                let arr_bytes = usize::try_from(count)
                    .ok()
                    .and_then(|c| c.checked_mul(elem_sz))
                    .ok_or("sub-IFD array size overflow")?;
                if arr_pos
                    .checked_add(arr_bytes)
                    .is_none_or(|e| e > tiff.len())
                {
                    return Err("sub-IFD pointer array out of bounds");
                }
                for s_idx in 0..(count as usize) {
                    let sub_off =
                        read_tiff_u64(tiff, arr_pos + s_idx * elem_sz, elem_sz, big_endian)
                            .ok_or("unreadable sub-IFD array entry")?;
                    if sub_off < header_len as u64 || sub_off >= tiff_len {
                        return Err("sub-IFD array offset zero or out of bounds");
                    }
                    if visited.contains(&sub_off) {
                        return Err("cyclic sub-IFD array offset detected");
                    }
                    pending.push(sub_off);
                }
            }
        }

        let next_ifd =
            read_tiff_u64(tiff, next_pos, ptr_width, big_endian).ok_or("unreadable next IFD")?;
        if next_ifd != 0 {
            if next_ifd < header_len as u64 || next_ifd >= tiff_len {
                return Err("next TIFF IFD offset out of bounds");
            }
            if visited.contains(&next_ifd) {
                return Err("cyclic next TIFF IFD offset detected");
            }
            pending.push(next_ifd);
        }
    }
    Ok(())
}

/// Preflights TIFF and JPEG `APP1 Exif\0\0` payloads to reject cyclic, zero, or out-of-bounds
/// IFD pointers before calling `nom-exif`.
fn preflight_exif_tiff_safety(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.starts_with(b"II") || bytes.starts_with(b"MM") {
        return preflight_tiff_ifd_chain(bytes);
    }
    if bytes.starts_with(&[0xFF, 0xD8])
        && let Some(tiff) = find_jpeg_exif_tiff_payload(bytes)
    {
        return preflight_tiff_ifd_chain(tiff);
    }
    Ok(())
}

/// Converts a 3-element EXIF GPS DMS rational slice (`[deg, min, sec]`) into signed decimal degrees.
fn gps_dms_to_decimal(val: &nom_exif::EntryValue, negative: bool) -> Option<f64> {
    let dms = if let Some(u) = val.as_urational_slice()
        && u.len() == 3
    {
        let mut out = [0.0f64; 3];
        for (i, r) in u.iter().enumerate() {
            if r.denominator() == 0 {
                return None;
            }
            out[i] = f64::from(r.numerator()) / f64::from(r.denominator());
        }
        out
    } else if let Some(s) = val.as_irational_slice()
        && s.len() == 3
    {
        let mut out = [0.0f64; 3];
        for (i, r) in s.iter().enumerate() {
            if r.denominator() == 0 {
                return None;
            }
            out[i] = f64::from(r.numerator()) / f64::from(r.denominator());
        }
        out
    } else {
        return None;
    };
    let dec = dms[0] + dms[1] / 60.0 + dms[2] / 3600.0;
    if !dec.is_finite() {
        return None;
    }
    Some(if negative { -dec.abs() } else { dec })
}

/// Maps an allowlisted `nom-exif` tag to its canonical report key label.
fn exif_tag_label(tag: nom_exif::ExifTag) -> Option<&'static str> {
    use nom_exif::ExifTag;
    match tag {
        ExifTag::Make => Some("Make"),
        ExifTag::Model => Some("Model"),
        ExifTag::Software => Some("Software"),
        ExifTag::ImageDescription => Some("ImageDescription"),
        ExifTag::Copyright => Some("Copyright"),
        ExifTag::ModifyDate => Some("DateTime"),
        ExifTag::DateTimeOriginal => Some("DateTimeOriginal"),
        ExifTag::CreateDate => Some("DateTimeDigitized"),
        ExifTag::Orientation => Some("Orientation"),
        ExifTag::XResolution => Some("XResolution"),
        ExifTag::YResolution => Some("YResolution"),
        ExifTag::ResolutionUnit => Some("ResolutionUnit"),
        ExifTag::ColorSpace => Some("ColorSpace"),
        ExifTag::ExposureTime => Some("ExposureTime"),
        ExifTag::FNumber => Some("FNumber"),
        ExifTag::ISOSpeedRatings => Some("ISO"),
        ExifTag::FocalLength => Some("FocalLength"),
        ExifTag::FocalLengthIn35mmFilm => Some("FocalLengthIn35mmFilm"),
        ExifTag::LensMake => Some("LensMake"),
        ExifTag::LensModel => Some("LensModel"),
        _ => None,
    }
}

/// Enriches a raster image's [`DocumentMetadata`] with bounded EXIF/XMP tags (`nom-exif`)
/// and OGC GeoTIFF 1.1 georeferencing (zero pixel decoding).
pub(crate) fn inspect_image_exif_and_geotiff(bytes: &[u8], metadata: &mut DocumentMetadata) {
    // 1. GeoTIFF 1.1 IFD georeferencing (pure Rust, zero pixel decode).
    if let Some(geo) = crate::geospatial::inspect_geotiff_bytes(bytes) {
        metadata.geospatial = Some(geo);
        add_provenance(
            metadata,
            "geotiff-ifd",
            "geotiff-headers",
            FactSource::NativeStructure,
        );
    }

    // 2. EXIF tags via pure-Rust `nom-exif` with mandatory TIFF IFD preflight and bounded iteration.
    if let Err(reason) = preflight_exif_tiff_safety(bytes) {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "exif_preflight_rejected",
            format!("skipped EXIF parsing after TIFF IFD safety preflight: {reason}"),
            None,
        );
    } else {
        use nom_exif::{ExifTag, IfdIndex, MediaParser, MediaSource};
        if let Ok(ms) = MediaSource::seekable(Cursor::new(bytes)) {
            let mut parser = MediaParser::new();
            if let Ok(iter) = parser.parse_exif(ms) {
                let mut gps_lat_ref: Option<char> = None;
                let mut gps_lon_ref: Option<char> = None;
                let mut gps_lat_val: Option<nom_exif::EntryValue> = None;
                let mut gps_lon_val: Option<nom_exif::EntryValue> = None;

                for entry in iter.take(MAX_EXIF_ITER_ENTRIES) {
                    let Some(val) = entry.value() else {
                        continue;
                    };
                    if let Some(tag) = entry.tag().tag() {
                        match tag {
                            ExifTag::GPSLatitudeRef => {
                                gps_lat_ref = val.as_str().and_then(|s| s.trim().chars().next());
                            }
                            ExifTag::GPSLongitudeRef => {
                                gps_lon_ref = val.as_str().and_then(|s| s.trim().chars().next());
                            }
                            ExifTag::GPSLatitude => gps_lat_val = Some(val.clone()),
                            ExifTag::GPSLongitude => gps_lon_val = Some(val.clone()),
                            other => {
                                if metadata.exif.len() < MAX_EXIF_TAGS
                                    && let Some(label) = exif_tag_label(other)
                                    && !metadata.exif.contains_key(label)
                                {
                                    let s = val.to_string();
                                    let trimmed = s.trim();
                                    if !trimmed.is_empty() {
                                        metadata.exif.insert(
                                            label.to_owned(),
                                            truncate_chars(trimmed, MAX_EXIF_VALUE_CHARS),
                                        );
                                    }
                                }
                            }
                        }
                    } else if entry.ifd() == IfdIndex::MAIN
                        && entry.tag().code() == 0x013B
                        && metadata.exif.len() < MAX_EXIF_TAGS
                        && !metadata.exif.contains_key("Artist")
                    {
                        let s = val.to_string();
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            metadata.exif.insert(
                                "Artist".to_owned(),
                                truncate_chars(trimmed, MAX_EXIF_VALUE_CHARS),
                            );
                        }
                    }
                }

                if metadata.exif.len() + 2 <= MAX_EXIF_TAGS {
                    if let Some(lat_v) = &gps_lat_val {
                        let neg = matches!(gps_lat_ref, Some('S' | 's'));
                        if let Some(lat) = gps_dms_to_decimal(lat_v, neg) {
                            metadata
                                .exif
                                .insert("GPSLatitude".to_owned(), format!("{lat:.6}"));
                        }
                    }
                    if let Some(lon_v) = &gps_lon_val {
                        let neg = matches!(gps_lon_ref, Some('W' | 'w'));
                        if let Some(lon) = gps_dms_to_decimal(lon_v, neg) {
                            metadata
                                .exif
                                .insert("GPSLongitude".to_owned(), format!("{lon:.6}"));
                        }
                    }
                }
            }
        }
    }

    // 3. Embedded JPEG APP1 XMP packet (Dublin Core title/description/subject).
    if let Some(xmp) = find_jpeg_xmp_packet(bytes) {
        for &(tag, label) in &[
            ("dc:title", "XMPTitle"),
            ("dc:description", "XMPDescription"),
            ("dc:subject", "XMPSubject"),
        ] {
            if metadata.exif.len() >= MAX_EXIF_TAGS {
                break;
            }
            if let Some(val) = crate::pdf::extract_xmp_xml_value(xmp, tag) {
                metadata
                    .exif
                    .insert(label.to_owned(), truncate_chars(&val, MAX_EXIF_VALUE_CHARS));
            }
        }
    }

    // Mirror allowlisted EXIF/XMP fields into `description` when not already populated.
    if let Some(title) = metadata.exif.get("XMPTitle").cloned() {
        add_property(
            metadata,
            EmbeddedMetadataField::Title,
            title,
            Completeness::Exact,
        );
    }
    if let Some(artist) = metadata.exif.get("Artist").cloned() {
        add_property(
            metadata,
            EmbeddedMetadataField::Author,
            artist,
            Completeness::Exact,
        );
    }
    if let Some(software) = metadata.exif.get("Software").cloned() {
        add_property(
            metadata,
            EmbeddedMetadataField::Creator,
            software,
            Completeness::Exact,
        );
    }
    if let Some(created) = metadata
        .exif
        .get("DateTimeOriginal")
        .or_else(|| metadata.exif.get("DateTimeDigitized"))
        .cloned()
    {
        add_property(
            metadata,
            EmbeddedMetadataField::CreatedAt,
            created,
            Completeness::Exact,
        );
    }
    if !metadata.exif.is_empty() {
        add_provenance(
            metadata,
            "nom-exif",
            "exif-and-xmp",
            FactSource::EmbeddedProperty,
        );
    }
}

fn find_jpeg_xmp_packet(bytes: &[u8]) -> Option<&str> {
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let rel = bytes[pos..]
            .windows(2)
            .position(|w| w == JPEG_APP1_MARKER)?;
        let marker = pos + rel;
        let len_off = marker + 2;
        if len_off + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([bytes[len_off], bytes[len_off + 1]]) as usize;
        let payload_start = len_off + 2;
        let payload_end = (len_off + seg_len).min(bytes.len());
        if payload_end <= payload_start {
            pos = payload_start.min(bytes.len());
            continue;
        }
        if let Some(xml_bytes) = bytes[payload_start..payload_end].strip_prefix(XMP_SIGNATURE) {
            return std::str::from_utf8(xml_bytes).ok();
        }
        pos = payload_end;
    }
    None
}

/// Inspects native audio file tags and stream properties (duration, sample rate, channels,
/// bitrate) via pure-Rust `lofty` without spawning FFmpeg.
pub(crate) fn inspect_audio_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    use lofty::config::ParseOptions;
    use lofty::prelude::{Accessor, AudioFile, TaggedFileExt};
    use lofty::probe::Probe;
    use lofty::tag::ItemKey;

    if file_len > MAX_AUDIO_SCAN_BYTES {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "audio tag inspection skipped: file exceeds 64 MiB scan cap",
            None,
        );
        mark_partial(metadata);
        return Ok(());
    }
    reader.seek(SeekFrom::Start(0))?;
    let probe = Probe::new(&mut *reader)
        .options(ParseOptions::new().read_cover_art(false))
        .guess_file_type()?;
    let tagged = probe.read()?;

    let props = tagged.properties();
    let duration_ms = u64::try_from(props.duration().as_millis()).ok();
    let audio = AudioMetadataSignals {
        container: Some(format!("{:?}", tagged.file_type()).to_lowercase()),
        duration_ms: duration_ms.filter(|&d| d > 0),
        sample_rate_hz: props.sample_rate(),
        channels: props.channels().map(u16::from),
        bitrate_kbps: props.overall_bitrate(),
    };
    if !audio.is_empty() {
        metadata.audio = Some(audio);
    }

    if let Some(primary) = tagged.primary_tag().or_else(|| tagged.first_tag()) {
        if let Some(title) = primary.title() {
            let s = title.trim();
            if !s.is_empty() {
                add_property(
                    metadata,
                    EmbeddedMetadataField::Title,
                    truncate_chars(s, 256),
                    Completeness::Exact,
                );
            }
        }
        if let Some(artist) = primary.artist() {
            let s = artist.trim();
            if !s.is_empty() {
                add_property(
                    metadata,
                    EmbeddedMetadataField::Author,
                    truncate_chars(s, 256),
                    Completeness::Exact,
                );
            }
        }
        if let Some(year) = primary.get_string(ItemKey::Year) {
            let s = year.trim();
            if !s.is_empty() {
                add_property(
                    metadata,
                    EmbeddedMetadataField::CreatedAt,
                    truncate_chars(s, 32),
                    Completeness::Exact,
                );
            }
        }
        if let Some(lang) = primary.get_string(ItemKey::Language) {
            let s = lang.trim();
            if !s.is_empty() {
                add_property(
                    metadata,
                    EmbeddedMetadataField::Language,
                    truncate_chars(s, 32),
                    Completeness::Exact,
                );
            }
        }
    }

    add_provenance(
        metadata,
        "lofty-audio",
        "audio-tags-and-properties",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Inspects a plain `.tar` archive's entry headers boundedly via `entries_with_seek` so large
/// payloads are hopped instead of linearly read.
///
/// Enforces the 256 MiB physical scan cap, 4,096 entry cap, and checks both entry paths and
/// symlink/hardlink targets via [`is_unsafe_archive_path`].
pub(crate) fn inspect_tar_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let mut archive = tar::Archive::new(&mut *reader);
    let mut count = 0u64;
    let mut total_size = 0u64;
    let mut unsafe_paths = 0u64;
    let mut capped = file_len > MAX_ARCHIVE_TOTAL_BYTES;

    for entry_res in archive.entries_with_seek()? {
        if count as usize >= MAX_ARCHIVE_ENTRIES {
            capped = true;
            break;
        }
        let entry = entry_res?;
        if entry.raw_header_position() >= MAX_ARCHIVE_TOTAL_BYTES {
            capped = true;
            break;
        }
        let path = String::from_utf8_lossy(&entry.path_bytes()).into_owned();
        let size = entry.size();
        if !entry.header().entry_type().is_dir() {
            total_size = total_size.saturating_add(size);
        }
        let mut is_unsafe = is_unsafe_archive_path(&path);
        if !is_unsafe && let Some(link_bytes) = entry.link_name_bytes() {
            let link_target = String::from_utf8_lossy(&link_bytes);
            if is_unsafe_archive_path(&link_target) {
                is_unsafe = true;
            }
        }
        if is_unsafe {
            unsafe_paths += 1;
        }
        add_schema(
            metadata,
            SchemaKind::ArchiveEntry,
            truncate_chars(&path, 512),
            FactSource::ContainerIndex,
        );
        count += 1;
        if total_size > MAX_ARCHIVE_TOTAL_BYTES {
            capped = true;
            break;
        }
    }

    finalize_archive_metadata(metadata, "TAR", count, total_size, unsafe_paths, capped);
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Inspects TAR entries from a sequential stream (such as a bounded gzip-decompressed buffer).
///
/// When `stream_capped` is `true`, an `io::Error` (e.g., `UnexpectedEof` at the 64 MiB cap)
/// stops scanning cleanly with `Partial` + `metadata_cap_exceeded` rather than failing.
fn inspect_tar_stream<R: Read>(
    stream: R,
    label: &str,
    stream_capped: bool,
    extra_unsafe_paths: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut archive = tar::Archive::new(stream);
    let mut count = 0u64;
    let mut total_size = 0u64;
    let mut unsafe_paths = extra_unsafe_paths;
    let mut capped = stream_capped;

    let entries = match archive.entries() {
        Ok(iter) => iter,
        Err(_) if stream_capped => {
            finalize_archive_metadata(metadata, label, 0, 0, unsafe_paths, true);
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    };

    for entry_res in entries {
        if count as usize >= MAX_ARCHIVE_ENTRIES {
            capped = true;
            break;
        }
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(_) if stream_capped => {
                capped = true;
                break;
            }
            Err(err) => return Err(err.into()),
        };
        let path = String::from_utf8_lossy(&entry.path_bytes()).into_owned();
        let size = entry.size();
        if !entry.header().entry_type().is_dir() {
            total_size = total_size.saturating_add(size);
        }
        let mut is_unsafe = is_unsafe_archive_path(&path);
        if !is_unsafe && let Some(link_bytes) = entry.link_name_bytes() {
            let link_target = String::from_utf8_lossy(&link_bytes);
            if is_unsafe_archive_path(&link_target) {
                is_unsafe = true;
            }
        }
        if is_unsafe {
            unsafe_paths += 1;
        }
        add_schema(
            metadata,
            SchemaKind::ArchiveEntry,
            truncate_chars(&path, 512),
            FactSource::ContainerIndex,
        );
        count += 1;
        if total_size > MAX_ARCHIVE_TOTAL_BYTES {
            capped = true;
            break;
        }
    }

    finalize_archive_metadata(metadata, label, count, total_size, unsafe_paths, capped);
    Ok(())
}

/// Inspects a `.gz` or `.tar.gz` / `.tgz` stream boundedly (ISO-8859-1 RFC 1952 `FNAME` header
/// + TAR entry listing when tar-backed, capping decompression at 64 MiB with `Partial` status).
pub(crate) fn inspect_gzip_reader<R: Read + Seek>(
    reader: &mut R,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    use flate2::read::GzDecoder;

    reader.seek(SeekFrom::Start(0))?;
    let mut decoder = GzDecoder::new(&mut *reader);
    // RFC 1952 §2.3.1: FNAME is an ISO-8859-1 (Latin-1) zero-terminated byte string.
    let header_filename = decoder
        .header()
        .and_then(|h| h.filename())
        .map(|b| b.iter().map(|&c| c as char).collect::<String>());

    let mut decompressed = Vec::new();
    let mut limited = (&mut decoder).take((MAX_GZIP_SCAN_BYTES + 1) as u64);
    limited.read_to_end(&mut decompressed)?;
    let capped = decompressed.len() > MAX_GZIP_SCAN_BYTES;
    if capped {
        decompressed.truncate(MAX_GZIP_SCAN_BYTES);
    }

    let is_tar = decompressed.len() > 262 && &decompressed[257..262] == b"ustar";
    if is_tar {
        let header_unsafe = u64::from(
            header_filename
                .as_deref()
                .is_some_and(is_unsafe_archive_path),
        );
        let mut cursor = Cursor::new(&decompressed);
        inspect_tar_stream(&mut cursor, "GZIP+TAR", capped, header_unsafe, metadata)?;
    } else {
        let name = header_filename.unwrap_or_else(|| "compressed_payload".to_owned());
        let unsafe_paths = u64::from(is_unsafe_archive_path(&name));
        add_schema(
            metadata,
            SchemaKind::ArchiveEntry,
            truncate_chars(&name, 512),
            FactSource::ContainerIndex,
        );
        finalize_archive_metadata(
            metadata,
            "GZIP",
            1,
            decompressed.len() as u64,
            unsafe_paths,
            capped,
        );
    }

    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Returns `true` when a `.7z` entry carries Unix `S_IFLNK` mode bits in the upper 16 bits
/// of its Windows attributes field.
fn is_sevenz_unix_symlink(entry: &sevenz_rust2::ArchiveEntry) -> bool {
    entry.has_windows_attributes
        && (((entry.windows_attributes >> 16) & UNIX_S_IFMT) == UNIX_S_IFLNK)
}

/// Returns `true` when a `sevenz_rust2::Error` indicates header or stream encryption.
fn is_sevenz_encryption_error(err: &sevenz_rust2::Error) -> bool {
    use sevenz_rust2::Error as SevenZError;
    match err {
        SevenZError::PasswordRequired | SevenZError::MaybeBadPassword(_) => true,
        SevenZError::UnsupportedCompressionMethod(name) => {
            let upper = name.to_ascii_uppercase();
            upper.contains("AES256") || upper.contains("06F10701")
        }
        other => {
            let msg = format!("{other:?}");
            msg.contains("AES256")
                || msg.contains("PasswordRequired")
                || msg.contains("MaybeBadPassword")
        }
    }
}

/// Probes a 7z start header and its next header to detect `kEncodedHeader` (`0x17`)
/// referencing the 7z AES-256-SHA-256 coder ID `[0x06, 0xF1, 0x07, 0x01]`.
fn sevenz_has_encrypted_header<R: Read + Seek>(reader: &mut R, file_len: u64) -> bool {
    if file_len < SEVENZ_START_HEADER_LEN || reader.seek(SeekFrom::Start(0)).is_err() {
        return false;
    }
    let mut start_header = [0u8; 32];
    if reader.read_exact(&mut start_header).is_err() || start_header[..6] != SEVENZ_SIGNATURE {
        return false;
    }
    let next_offset = u64::from_le_bytes(start_header[12..20].try_into().unwrap_or([0; 8]));
    let next_size = u64::from_le_bytes(start_header[20..28].try_into().unwrap_or([0; 8]));
    let Some(abs_offset) = SEVENZ_START_HEADER_LEN.checked_add(next_offset) else {
        return false;
    };
    if next_size == 0 || abs_offset >= file_len {
        return false;
    }
    let avail = (file_len - abs_offset)
        .min(next_size)
        .min(MAX_SEVENZ_NEXT_HEADER_PROBE as u64) as usize;
    if avail < 5 || reader.seek(SeekFrom::Start(abs_offset)).is_err() {
        return false;
    }
    let mut header_buf = vec![0u8; avail];
    if reader.read_exact(&mut header_buf).is_err() {
        return false;
    }
    header_buf[0] == SEVENZ_K_ENCODED_HEADER
        && header_buf[1..]
            .windows(SEVENZ_AES256_CODER_ID.len())
            .any(|w| w == SEVENZ_AES256_CODER_ID)
}

/// Inspects a `.7z` archive directory boundedly without decompressing non-symlink entry payloads.
///
/// Detects both header-encrypted (`PasswordRequired` / `MaybeBadPassword` / `AES256_SHA256` /
/// `kEncodedHeader` with AES coder ID `[0x06, 0xF1, 0x07, 0x01]`) and payload-encrypted `.7z`
/// archives and reports [`EncryptionStatus::EncryptedInaccessible`]. Also validates Unix symlink
/// targets within a bounded 64 KiB cumulative read budget via [`is_unsafe_archive_path`].
pub(crate) fn inspect_7z_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    use sevenz_rust2::{ArchiveReader, EncoderMethod, Password};

    if file_len > MAX_ARCHIVE_TOTAL_BYTES {
        return Err("7z archive exceeds 256 MiB physical inspection cap".into());
    }
    reader.seek(SeekFrom::Start(0))?;
    let archive_res =
        ArchiveReader::new_with_memory_limit(&mut *reader, Password::empty(), MAX_SEVENZ_MEM_KIB);
    let mut archive = match archive_res {
        Ok(archive) => archive,
        Err(err) => {
            if is_sevenz_encryption_error(&err) || sevenz_has_encrypted_header(reader, file_len) {
                metadata.encryption = EncryptionStatus::EncryptedInaccessible;
                metadata.extraction_support = SupportStatus::IdentificationOnly;
                metadata.archive = Some(ArchiveMetadataSignals {
                    format: Some("7Z".to_owned()),
                    uncompressed_bytes: None,
                    unsafe_paths: None,
                });
                add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Info,
                    "encrypted_document",
                    "7z archive header is encrypted and requires a password",
                    None,
                );
                add_provenance(
                    metadata,
                    "archive-directory",
                    "7Z",
                    FactSource::ContainerIndex,
                );
                let _ = reader.seek(SeekFrom::Start(0));
                return Ok(());
            }
            return Err(err.into());
        }
    };

    let (count, total_size, mut unsafe_paths, capped, symlink_reads) = {
        let inner = archive.archive();
        let has_aes_coder = (0..inner.files.len()).any(|idx| inner.is_file_encrypted(idx))
            || inner.blocks.iter().any(|block| {
                block
                    .coders
                    .iter()
                    .any(|coder| coder.encoder_method_id() == EncoderMethod::ID_AES256_SHA256)
            });
        metadata.encryption = if has_aes_coder {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Info,
                "encrypted_document",
                "7z archive contains AES-256-SHA256 encrypted entries",
                None,
            );
            EncryptionStatus::EncryptedInaccessible
        } else {
            EncryptionStatus::NotEncrypted
        };

        let mut count = 0u64;
        let mut total_size = 0u64;
        let mut unsafe_paths = 0u64;
        let mut capped = false;
        let mut symlink_reads: Vec<(String, u64)> = Vec::new();

        for (idx, entry) in inner.files.iter().enumerate() {
            if count as usize >= MAX_ARCHIVE_ENTRIES {
                capped = true;
                break;
            }
            let path = entry.name().to_owned();
            if !entry.is_directory() {
                total_size = total_size.saturating_add(entry.size());
            }
            if is_unsafe_archive_path(&path) {
                unsafe_paths += 1;
            } else if is_sevenz_unix_symlink(entry) {
                let block_unpack_ok = if inner.is_solid {
                    inner
                        .stream_map
                        .file_block_index
                        .get(idx)
                        .and_then(|b| *b)
                        .and_then(|b_idx| inner.blocks.get(b_idx))
                        .is_some_and(|block| {
                            block.get_unpack_size() <= MAX_SEVENZ_SYMLINK_BUDGET_BYTES
                        })
                } else {
                    true
                };
                if inner.is_file_encrypted(idx)
                    || !entry.has_stream
                    || entry.size() == 0
                    || entry.size() > MAX_SEVENZ_SYMLINK_BYTES
                    || !block_unpack_ok
                {
                    unsafe_paths += 1;
                } else {
                    symlink_reads.push((path.clone(), entry.size()));
                }
            }
            add_schema(
                metadata,
                SchemaKind::ArchiveEntry,
                truncate_chars(&path, 512),
                FactSource::ContainerIndex,
            );
            count += 1;
        }
        (count, total_size, unsafe_paths, capped, symlink_reads)
    };

    let mut symlink_budget_used = 0u64;
    for (name, size) in symlink_reads {
        let next_budget = symlink_budget_used.saturating_add(size);
        if next_budget > MAX_SEVENZ_SYMLINK_BUDGET_BYTES {
            unsafe_paths += 1;
            continue;
        }
        symlink_budget_used = next_budget;
        match archive.read_file(&name) {
            Ok(bytes) => {
                let target = String::from_utf8_lossy(&bytes);
                if is_unsafe_archive_path(&target) {
                    unsafe_paths += 1;
                }
            }
            Err(_) => {
                unsafe_paths += 1;
            }
        }
    }

    finalize_archive_metadata(metadata, "7Z", count, total_size, unsafe_paths, capped);
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

fn finalize_archive_metadata(
    metadata: &mut DocumentMetadata,
    format_label: &str,
    count: u64,
    uncompressed_bytes: u64,
    unsafe_paths: u64,
    capped: bool,
) {
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_count(
        metadata,
        NativeUnit::ArchiveEntry,
        Some(count),
        FactSource::ContainerIndex,
        if capped {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    metadata.archive = Some(ArchiveMetadataSignals {
        format: Some(format_label.to_owned()),
        uncompressed_bytes: Some(uncompressed_bytes),
        unsafe_paths: (unsafe_paths > 0).then_some(unsafe_paths),
    });
    if unsafe_paths > 0 {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "archive_unsafe_entry_paths",
            format!(
                "archive contains {unsafe_paths} entry path(s) with path traversal or absolute roots"
            ),
            None,
        );
    }
    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "archive entry inspection reached fixed entry or size cap",
            None,
        );
        mark_partial(metadata);
    }
    add_provenance(
        metadata,
        "archive-directory",
        format_label,
        FactSource::ContainerIndex,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reports::OperationStatus;
    use crate::{ByteInspectOptions, inspect_bytes};

    fn encode_7z_u64(mut value: u64, out: &mut Vec<u8>) {
        if value < 0x80 {
            out.push(value as u8);
            return;
        }
        let mut extra = Vec::new();
        while value >= 0x80 {
            extra.push((value & 0xFF) as u8);
            value >>= 8;
        }
        let n = extra.len();
        let mask = 0xFFu8 << (8 - n);
        if value < (1u64 << (7 - n)) {
            out.push(mask | (value as u8));
            for b in extra {
                out.push(b);
            }
        } else {
            out.push(0xFFu8 << (7 - n));
            for b in extra {
                out.push(b);
            }
            out.push(value as u8);
        }
    }

    fn build_7z_single_copy_entry(name: &str, payload: &[u8], windows_attributes: u32) -> Vec<u8> {
        let mut header = Vec::new();
        header.push(0x01); // kHeader
        header.push(0x04); // kMainStreamsInfo

        // kPackInfo
        header.push(0x06);
        encode_7z_u64(0, &mut header); // pack_pos
        encode_7z_u64(1, &mut header); // num_pack_streams
        header.push(0x09); // kSize
        encode_7z_u64(payload.len() as u64, &mut header);
        header.push(0x00); // kEnd PackInfo

        // kUnpackInfo
        header.push(0x07);
        header.push(0x0B); // kFolder
        encode_7z_u64(1, &mut header); // num_folders
        header.push(0x00); // external = 0
        encode_7z_u64(1, &mut header); // num_coders
        header.push(0x01); // coder flags: id_size = 1, simple, no attributes
        header.push(0x00); // COPY method ID
        header.push(0x0C); // kCodersUnpackSize
        encode_7z_u64(payload.len() as u64, &mut header);
        header.push(0x00); // kEnd UnpackInfo

        // kSubStreamsInfo (default 1 substream per folder)
        header.push(0x08);
        header.push(0x00); // kEnd SubStreamsInfo

        header.push(0x00); // kEnd MainStreamsInfo

        // kFilesInfo
        header.push(0x05);
        encode_7z_u64(1, &mut header); // num_files

        // kName
        let mut name_utf16 = Vec::new();
        for unit in name.encode_utf16() {
            name_utf16.extend_from_slice(&unit.to_le_bytes());
        }
        name_utf16.extend_from_slice(&0u16.to_le_bytes());
        header.push(0x11);
        encode_7z_u64((1 + name_utf16.len()) as u64, &mut header);
        header.push(0x00); // external = 0
        header.extend_from_slice(&name_utf16);

        // kWinAttributes
        header.push(0x15);
        encode_7z_u64(6, &mut header); // 1 (all_defined) + 1 (external) + 4 (u32)
        header.push(0x01); // all_are_defined = true
        header.push(0x00); // external = 0
        header.extend_from_slice(&windows_attributes.to_le_bytes());

        header.push(0x00); // kEnd FilesInfo
        header.push(0x00); // kEnd Header

        let mut start_header = [0u8; 32];
        start_header[0..6].copy_from_slice(&SEVENZ_SIGNATURE);
        start_header[6] = 0x00;
        start_header[7] = 0x04;
        start_header[12..20].copy_from_slice(&(payload.len() as u64).to_le_bytes());
        start_header[20..28].copy_from_slice(&(header.len() as u64).to_le_bytes());
        start_header[28..32].copy_from_slice(&crc32fast::hash(&header).to_le_bytes());
        let start_crc = crc32fast::hash(&start_header[12..32]);
        start_header[8..12].copy_from_slice(&start_crc.to_le_bytes());

        let mut out = Vec::with_capacity(32 + payload.len() + header.len());
        out.extend_from_slice(&start_header);
        out.extend_from_slice(payload);
        out.extend_from_slice(&header);
        out
    }

    fn build_7z_header_encrypted_aes256() -> Vec<u8> {
        let encrypted_header_payload = [0xAAu8; 16];
        let mut next_header = Vec::new();
        next_header.push(SEVENZ_K_ENCODED_HEADER); // 0x17 kEncodedHeader

        // kPackInfo
        next_header.push(0x06);
        encode_7z_u64(0, &mut next_header); // pack_pos
        encode_7z_u64(1, &mut next_header); // num_pack_streams
        next_header.push(0x09); // kSize
        encode_7z_u64(encrypted_header_payload.len() as u64, &mut next_header);
        next_header.push(0x00); // kEnd PackInfo

        // kUnpackInfo
        next_header.push(0x07);
        next_header.push(0x0B); // kFolder
        encode_7z_u64(1, &mut next_header); // num_folders
        next_header.push(0x00); // external = 0
        encode_7z_u64(1, &mut next_header); // num_coders
        next_header.push(0x24); // flags: id_size = 4, has_attributes = 0x20
        next_header.extend_from_slice(&SEVENZ_AES256_CODER_ID); // [0x06, 0xF1, 0x07, 0x01]
        encode_7z_u64(2, &mut next_header); // props_size
        next_header.extend_from_slice(&[0x13, 0x00]); // AES props (num_cycles_power=19)
        next_header.push(0x0C); // kCodersUnpackSize
        encode_7z_u64(encrypted_header_payload.len() as u64, &mut next_header);
        next_header.push(0x00); // kEnd UnpackInfo

        next_header.push(0x00); // kEnd EncodedHeader

        let mut start_header = [0u8; 32];
        start_header[0..6].copy_from_slice(&SEVENZ_SIGNATURE);
        start_header[6] = 0x00;
        start_header[7] = 0x04;
        start_header[12..20]
            .copy_from_slice(&(encrypted_header_payload.len() as u64).to_le_bytes());
        start_header[20..28].copy_from_slice(&(next_header.len() as u64).to_le_bytes());
        start_header[28..32].copy_from_slice(&crc32fast::hash(&next_header).to_le_bytes());
        let start_crc = crc32fast::hash(&start_header[12..32]);
        start_header[8..12].copy_from_slice(&start_crc.to_le_bytes());

        let mut out = Vec::with_capacity(32 + encrypted_header_payload.len() + next_header.len());
        out.extend_from_slice(&start_header);
        out.extend_from_slice(&encrypted_header_payload);
        out.extend_from_slice(&next_header);
        out
    }

    #[test]
    fn sevenz_unix_symlink_traversal_target_emits_unsafe_entry_paths() {
        let symlink_attr = (0o120777u32 << 16) | 0x8000;
        let bytes = build_7z_single_copy_entry("docs/link", b"../../../etc/passwd", symlink_attr);
        let mut cursor = Cursor::new(bytes.as_slice());
        let mut metadata = DocumentMetadata::default();

        inspect_7z_reader(&mut cursor, bytes.len() as u64, &mut metadata)
            .expect("inspect_7z_reader should succeed");

        assert!(
            metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "archive_unsafe_entry_paths"),
            "expected archive_unsafe_entry_paths diagnostic for symlink traversal target"
        );
        assert_eq!(
            metadata.archive.as_ref().and_then(|a| a.unsafe_paths),
            Some(1)
        );
    }

    #[test]
    fn sevenz_unix_symlink_safe_relative_target_is_clean() {
        let symlink_attr = (0o120777u32 << 16) | 0x8000;
        let bytes = build_7z_single_copy_entry("docs/link", b"subdir/readme.txt", symlink_attr);
        let mut cursor = Cursor::new(bytes.as_slice());
        let mut metadata = DocumentMetadata::default();

        inspect_7z_reader(&mut cursor, bytes.len() as u64, &mut metadata)
            .expect("inspect_7z_reader should succeed");

        assert!(
            !metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "archive_unsafe_entry_paths"),
            "safe relative symlink target must not trigger archive_unsafe_entry_paths"
        );
        assert_eq!(metadata.archive.as_ref().and_then(|a| a.unsafe_paths), None);
    }

    #[test]
    fn sevenz_header_encrypted_reports_locked_readiness_and_diagnostic() {
        let bytes = build_7z_header_encrypted_aes256();
        let report = inspect_bytes(&bytes, "secret.7z", &ByteInspectOptions::default());

        assert_eq!(report.metadata.status, OperationStatus::Complete);
        assert_eq!(
            report.metadata.encryption,
            EncryptionStatus::EncryptedInaccessible
        );
        assert!(
            report
                .metadata
                .diagnostics
                .iter()
                .any(|d| d.code == "encrypted_document"),
            "expected encrypted_document diagnostic for header-encrypted 7z"
        );
        assert_eq!(
            report
                .metadata
                .archive
                .as_ref()
                .and_then(|a| a.format.as_deref()),
            Some("7Z")
        );

        let v3 = report.to_v3(false);
        assert_eq!(v3.status, OperationStatus::Complete);
        assert_eq!(v3.readiness.encrypted, "locked");
    }
}
