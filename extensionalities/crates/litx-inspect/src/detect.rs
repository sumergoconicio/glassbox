//! Module: glassbox-inspect bounded format detection.
//! File: detect.rs.
//! Responsibility: Identify file families from bounded byte prefixes and normalized suffixes, mapping every format into the 25 canonical v3 `format.type` identifiers.

#[cfg(not(target_arch = "wasm32"))]
use crate::{Format, InspectReport};
use file_format::{FileFormat, Kind};
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// All 25 canonical lowercase `format.type` identifiers in schema v3.
pub const ALL_FORMAT_TYPES: [&str; 25] = [
    "pdf",
    "office_docs",
    "presentations",
    "spreadsheets",
    "text",
    "tabular_data",
    "structured_data",
    "images",
    "vector_graphics",
    "ebooks",
    "comics",
    "audio",
    "video",
    "archives",
    "source_code",
    "web",
    "databases",
    "personal_info",
    "subtitles",
    "fonts",
    "3d_cad",
    "applications",
    "ai_models",
    "geospatial",
    "other",
];

/// Compound archive suffixes matched before single-component extensions.
const COMPOUND_SUFFIXES: [&str; 4] = ["tar.gz", "tar.bz2", "tar.xz", "tar.zst"];

/// Extracts the normalized lowercase filename suffix without a leading dot from a
/// validated logical basename using host-independent string splitting.
///
/// Accepts a basename string containing no directory separators. Returns the longest
/// known compound archive suffix (`tar.gz`, `tar.bz2`, `tar.xz`, `tar.zst`) before
/// splitting on the final ASCII `.`, or `None` when the basename has no suffix
/// (including `.`, `..`, single-dot dotfiles such as `.bashrc`, and trailing dots).
/// Produces identical results on Linux, macOS, Windows, and WASM without consulting
/// OS-specific [`std::path::Path`] rules. Performs no I/O and cannot fail.
pub fn normalize_extension_from_basename(name: &str) -> Option<String> {
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    let lower = name.to_lowercase();
    for suffix in COMPOUND_SUFFIXES {
        if lower.len() > suffix.len() + 1
            && lower.ends_with(suffix)
            && lower.as_bytes()[lower.len() - suffix.len() - 1] == b'.'
        {
            return Some(suffix.to_owned());
        }
    }
    let dot = lower.rfind('.')?;
    if dot == 0 || dot + 1 >= lower.len() {
        return None;
    }
    Some(lower[dot + 1..].to_owned())
}

/// Extracts the normalized lowercase filename suffix without a leading dot.
///
/// Accepts any file path. Returns the longest known compound archive suffix
/// (`tar.gz`, `tar.bz2`, `tar.xz`, `tar.zst`) before falling back to the final
/// extension component, or `None` when the filename has no suffix (including
/// single-dot dotfiles such as `.bashrc` and trailing dots).
/// Performs no filesystem I/O and cannot fail.
pub fn normalize_extension(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_string_lossy();
    normalize_extension_from_basename(&name)
}

/// Maps one normalized filename suffix to its canonical v3 `format.type` identifier.
///
/// Accepts a suffix with or without a leading dot in any ASCII letter case.
/// Returns one of the 25 lowercase identifiers in [`ALL_FORMAT_TYPES`], defaulting
/// to `"other"` for empty or unmapped suffixes. Performs no I/O and cannot fail.
pub fn format_type_for_extension(ext: &str) -> &'static str {
    let normalized = ext.trim_start_matches('.').to_ascii_lowercase();
    match normalized.as_str() {
        "pdf" => "pdf",
        "doc" | "dot" | "docx" | "docm" | "dotx" | "dotm" | "odt" | "ott" | "rtf" | "pages"
        | "wpd" | "wp" | "wp5" | "wp6" => "office_docs",
        "ppt" | "pptx" | "pptm" | "ppsx" | "ppsm" | "pps" | "pot" | "potx" | "potm" | "odp"
        | "otp" | "key" => "presentations",
        "xls" | "xlt" | "xla" | "xlsx" | "xlsm" | "xlsb" | "xltx" | "xltm" | "xlam" | "ods"
        | "ots" | "numbers" | "dbf" => "spreadsheets",
        "txt" | "md" | "markdown" | "commonmark" | "rst" | "tex" | "org" | "adoc" | "asciidoc"
        | "dj" | "djot" | "mdx" | "qmd" | "rmd" | "doctags" => "text",
        "csv" | "tsv" | "parquet" | "arrow" | "feather" | "arrows" | "ipc" => "tabular_data",
        "json" | "jsonl" | "ndjson" | "xml" | "opml" | "yaml" | "yml" | "toml" => "structured_data",
        "jpg" | "jpeg" | "png" | "gif" | "webp" | "heic" | "avif" | "tif" | "tiff" | "bmp" => {
            "images"
        }
        "svg" | "eps" => "vector_graphics",
        "epub" | "mobi" | "azw" | "azw3" | "prc" | "djvu" | "djv" => "ebooks",
        "cbz" | "cbr" => "comics",
        "mp3" | "m4a" | "aac" | "flac" | "wav" | "ogg" | "opus" | "aiff" => "audio",
        "mp4" | "mkv" | "mov" | "avi" | "webm" | "m4v" | "mpeg" => "video",
        "tar.gz" | "tar.bz2" | "tar.xz" | "tar.zst" | "zip" | "rar" | "7z" | "tar" | "gz"
        | "bz2" | "xz" | "zst" => "archives",
        "py" | "go" | "js" | "ts" | "jsx" | "tsx" | "java" | "c" | "cpp" | "rs" | "sh" | "sql" => {
            "source_code"
        }
        "html" | "htm" | "xhtml" | "xht" | "css" | "mhtml" => "web",
        "sqlite" | "sqlite3" | "db" | "mdb" | "accdb" => "databases",
        "eml" | "msg" | "mbox" | "ics" | "vcf" => "personal_info",
        "srt" | "vtt" | "ass" => "subtitles",
        "ttf" | "otf" | "woff" | "woff2" => "fonts",
        "stl" | "obj" | "gltf" | "glb" | "step" | "stp" | "dwg" | "dxf" | "ifc" | "igs"
        | "iges" => "3d_cad",
        "exe" | "msi" | "apk" | "deb" | "rpm" | "appimage" => "applications",
        "safetensors" | "gguf" | "onnx" => "ai_models",
        "shp" | "shz" | "geojson" | "kml" | "kmz" | "gpx" | "gml" | "gpkg" | "gpkx" => "geospatial",
        _ => "other",
    }
}

/// Maps any byte-detected [`FileFormat`] variant to one of the 25 canonical v3 `format.type` identifiers.
///
/// Accepts a `file_format::FileFormat` detected from source bytes. Returns an
/// identifier from [`ALL_FORMAT_TYPES`], explicitly disambiguating colliding
/// extensions (such as MPEG-2 transport streams `.ts`, Mega Drive ROMs `.md`,
/// and PEM private keys `.key`) before falling back to [`Kind`] and suffix lookup.
/// Performs no I/O and cannot fail.
pub fn format_type_for_file_format(format: FileFormat) -> &'static str {
    match format {
        FileFormat::ArbitraryBinaryData | FileFormat::Empty => "other",
        FileFormat::PlainText => "text",
        FileFormat::PortableDocumentFormat => "pdf",
        FileFormat::RichTextFormat => "office_docs",
        FileFormat::Djvu => "ebooks",
        FileFormat::ScalableVectorGraphics | FileFormat::EncapsulatedPostscript => {
            "vector_graphics"
        }
        FileFormat::MegaDriveRom | FileFormat::PemPrivateKey => "other",
        FileFormat::Mpeg2TransportStream => "video",
        _ => match format.kind() {
            Kind::Audio => "audio",
            Kind::Video => "video",
            Kind::Archive => match format_type_for_extension(format.extension()) {
                "comics" => "comics",
                _ => "archives",
            },
            Kind::Compressed => "archives",
            Kind::Database => "databases",
            Kind::Ebook => "ebooks",
            Kind::Executable | Kind::Package => "applications",
            Kind::Font => "fonts",
            Kind::Geospatial => "geospatial",
            Kind::Image => "images",
            Kind::Model => "3d_cad",
            Kind::Presentation => "presentations",
            Kind::Spreadsheet => "spreadsheets",
            Kind::Subtitle => "subtitles",
            Kind::Document => match format_type_for_extension(format.extension()) {
                "other" => "office_docs",
                mapped => mapped,
            },
            _ => format_type_for_extension(format.extension()),
        },
    }
}

/// Converts an internal display bucket label into its canonical lowercase v3 `format.type` identifier.
///
/// Accepts one of the legacy display bucket names stored on [`crate::reports::FormatIdentity`].
/// Returns the matching identifier from [`ALL_FORMAT_TYPES`], defaulting to `"other"`
/// for unrecognized or empty strings. Performs no I/O and cannot fail.
pub(crate) fn bucket_to_format_type(bucket: &str) -> &'static str {
    match bucket {
        "PDF" | "pdf" => "pdf",
        "Office Docs" | "office_docs" => "office_docs",
        "Presentations" | "presentations" => "presentations",
        "Spreadsheets" | "spreadsheets" => "spreadsheets",
        "Text" | "text" => "text",
        "Tabular Data" | "tabular_data" => "tabular_data",
        "Structured Data" | "structured_data" => "structured_data",
        "Images" | "images" => "images",
        "Vector Graphics" | "vector_graphics" => "vector_graphics",
        "Ebooks" | "ebooks" => "ebooks",
        "Comics" | "comics" => "comics",
        "Audio" | "audio" => "audio",
        "Video" | "video" => "video",
        "Archives" | "archives" => "archives",
        "Source Code" | "source_code" => "source_code",
        "Web" | "web" => "web",
        "Databases" | "databases" => "databases",
        "Personal Info" | "personal_info" => "personal_info",
        "Subtitles" | "subtitles" => "subtitles",
        "Fonts" | "fonts" => "fonts",
        "3D CAD" | "3d_cad" => "3d_cad",
        "Applications" | "applications" => "applications",
        "AI Models" | "ai_models" => "ai_models",
        "Geospatial" | "geospatial" => "geospatial",
        _ => "other",
    }
}

/// Converts a canonical lowercase v3 `format.type` identifier back to the legacy display bucket name.
///
/// Accepts one of the 25 identifiers in [`ALL_FORMAT_TYPES`]. Returns the display
/// label consumed by internal reader dispatch branches, defaulting to `"Other"`.
/// Performs no I/O and cannot fail.
pub(crate) fn format_type_to_bucket(format_type: &str) -> &'static str {
    match format_type {
        "pdf" => "PDF",
        "office_docs" => "Office Docs",
        "presentations" => "Presentations",
        "spreadsheets" => "Spreadsheets",
        "text" => "Text",
        "tabular_data" => "Tabular Data",
        "structured_data" => "Structured Data",
        "images" => "Images",
        "vector_graphics" => "Vector Graphics",
        "ebooks" => "Ebooks",
        "comics" => "Comics",
        "audio" => "Audio",
        "video" => "Video",
        "archives" => "Archives",
        "source_code" => "Source Code",
        "web" => "Web",
        "databases" => "Databases",
        "personal_info" => "Personal Info",
        "subtitles" => "Subtitles",
        "fonts" => "Fonts",
        "3d_cad" => "3D CAD",
        "applications" => "Applications",
        "ai_models" => "AI Models",
        "geospatial" => "Geospatial",
        _ => "Other",
    }
}

/// Checks whether a normalized extension identifies a ZIP-backed container family.
///
/// Accepts a lowercase suffix without leading dot. Returns `true` for container
/// extensions whose 64 KiB prefix can legitimately fall back to generic `FileFormat::Zip`.
/// Performs no I/O and cannot fail.
fn is_zip_container_extension(ext: &str) -> bool {
    matches!(
        ext,
        "docx"
            | "docm"
            | "dotx"
            | "dotm"
            | "xlsx"
            | "xlsm"
            | "xlsb"
            | "xltx"
            | "xltm"
            | "xlam"
            | "pptx"
            | "pptm"
            | "ppsx"
            | "ppsm"
            | "potx"
            | "potm"
            | "odt"
            | "ott"
            | "ods"
            | "ots"
            | "odp"
            | "otp"
            | "epub"
            | "cbz"
            | "pages"
            | "numbers"
            | "key"
            | "kmz"
            | "shz"
            | "apk"
    )
}

/// Checks whether a normalized extension identifies a CFB-backed container family.
///
/// Accepts a lowercase suffix without leading dot. Returns `true` for legacy OLE2
/// Office/Windows suffixes and modern OOXML suffixes (which use OLE2 `EncryptedPackage`
/// containers when password-protected). Performs no I/O and cannot fail.
fn is_cfb_container_extension(ext: &str) -> bool {
    matches!(
        ext,
        "doc"
            | "dot"
            | "xls"
            | "xlt"
            | "xla"
            | "ppt"
            | "pps"
            | "pot"
            | "msg"
            | "msi"
            | "wpd"
            | "docx"
            | "docm"
            | "dotx"
            | "dotm"
            | "xlsx"
            | "xlsm"
            | "xlsb"
            | "xltx"
            | "xltm"
            | "xlam"
            | "pptx"
            | "pptm"
            | "ppsx"
            | "ppsm"
            | "potx"
            | "potm"
    )
}

/// Reports whether a byte-detected [`FileFormat`] is conclusive against `literal_ext`.
///
/// Accepts a `FileFormat` and the literal lowercase filename suffix (empty when absent).
/// Returns `false` for generic text/binary fallbacks (`PlainText`, `ArbitraryBinaryData`,
/// `Empty`) and generic containers paired with their known container suffixes (`Zip` with
/// OOXML/ODF/EPUB/CBZ/iWork/APK, `CompoundFileBinary` with DOC/XLS/PPT/MSG/MSI, RAR
/// with CBR). Conclusive signatures remain conclusive even when their canonical
/// `format.type` is `"other"` (for example PEM keys or ROM images), so a misleading
/// suffix cannot override verified byte identity. Performs no I/O and cannot fail.
pub(crate) fn is_conclusive_file_format(format: FileFormat, literal_ext: &str) -> bool {
    let ext = literal_ext.trim_start_matches('.').to_ascii_lowercase();
    match format {
        FileFormat::PlainText | FileFormat::ArbitraryBinaryData | FileFormat::Empty => false,
        // Tier A-3 validates the exact 8-byte `ARROW1\0\0` Arrow IPC File header;
        // do not let `file_format`'s 6-byte `ARROW1` check override invalid padding ([B8]).
        FileFormat::ApacheArrowColumnar => false,
        FileFormat::Zip if is_zip_container_extension(&ext) => false,
        FileFormat::CompoundFileBinary if is_cfb_container_extension(&ext) => false,
        FileFormat::Sqlite3 if matches!(ext.as_str(), "gpkg" | "gpkx") => false,
        FileFormat::ExtensibleMarkupLanguage
            if matches!(
                ext.as_str(),
                "xhtml" | "xht" | "kml" | "gpx" | "gml" | "svg"
            ) =>
        {
            false
        }
        fmt if fmt.extension() == "rar" && ext == "cbr" => false,
        _ => true,
    }
}

/// Resolves canonical v3 `format.type` and `extension_mismatch` using bytes-first precedence.
///
/// Accepts an optional byte-detected [`FileFormat`], an optional reader-confirmed
/// canonical extension (used after package/header confirmation), and the literal
/// normalized filename suffix (`""` when extensionless). Returns `(format_type, mismatch)`:
/// conclusive byte detection wins over suffix fallback, and `mismatch` is `true` only
/// when byte detection is conclusive AND the filename has a known mapped suffix whose
/// family disagrees with the detected family. Performs no I/O and cannot fail.
pub(crate) fn format_type(
    detected: Option<FileFormat>,
    detected_ext: Option<&str>,
    literal_ext: &str,
) -> (&'static str, bool) {
    let literal_norm = literal_ext.trim_start_matches('.').to_ascii_lowercase();
    let literal_type = format_type_for_extension(&literal_norm);
    let conclusive_type = if let Some(fmt) = detected {
        is_conclusive_file_format(fmt, &literal_norm).then(|| format_type_for_file_format(fmt))
    } else if let Some(ext) = detected_ext {
        let mapped = format_type_for_extension(ext);
        (mapped != "other").then_some(mapped)
    } else {
        None
    };

    if let Some(detected_type) = conclusive_type {
        let mismatch =
            !literal_norm.is_empty() && literal_type != "other" && literal_type != detected_type;
        (detected_type, mismatch)
    } else {
        (literal_type, false)
    }
}

/// Maps one normalized filename suffix to its legacy display bucket name.
///
/// Accepts a lowercase suffix without leading dot. Returns one of the 24 display
/// labels preserved for internal reader dispatch. Performs no I/O and cannot fail.
pub(crate) fn bucket(ext: &str) -> &'static str {
    format_type_to_bucket(format_type_for_extension(ext))
}

/// Extracts the normalized lowercase filename suffix or an empty string when absent.
///
/// Accepts a source file path. Returns the longest known compound archive suffix
/// or final extension component, or `""` for extensionless names. Performs no I/O.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) fn extension(path: &Path) -> String {
    normalize_extension(path).unwrap_or_default()
}

/// Extracts the normalized lowercase filename suffix from a logical basename without
/// consulting OS-specific [`Path`] rules, returning `""` when absent.
pub(crate) fn extension_from_basename(name: &str) -> String {
    normalize_extension_from_basename(name).unwrap_or_default()
}

/// Byte-conclusive Tier A magic match shared by both `identify_from_reader` and transitional `detect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TierAMatch {
    format_type: &'static str,
    mime: &'static str,
    name: &'static str,
    canonical_ext: &'static str,
}

/// Parses an 8-byte GGUF header prefix (`b"GGUF"` + version word) and returns `(version, is_big_endian)`.
///
/// Accepts a byte slice of at least 8 bytes. Recognizes little-endian GGUF v2 and v3
/// (`is_big_endian == false`) as well as big-endian GGUF v3 (`u32::from_be_bytes == 3`,
/// `is_big_endian == true`, per the llama.cpp GGUF v3 big-endian specification). Returns
/// `None` for shorter slices, non-`GGUF` magic, or unsupported versions. Performs no I/O
/// and cannot fail.
pub(crate) fn detect_gguf_version_and_endianness(header8: &[u8]) -> Option<(u32, bool)> {
    if header8.len() < 8 || &header8[0..4] != b"GGUF" {
        return None;
    }
    let ver_bytes = [header8[4], header8[5], header8[6], header8[7]];
    let le_version = u32::from_le_bytes(ver_bytes);
    if matches!(le_version, 2 | 3) {
        return Some((le_version, false));
    }
    if u32::from_be_bytes(ver_bytes) == 3 {
        return Some((3, true));
    }
    None
}

/// Probes `reader` starting from offset `0` for Tier A byte-conclusive formats using a staged
/// 4-byte initial read (`FEA1`, `GGUF` v2/v3 LE & v3 BE, exact 8-byte `ARROW1\0\0`, or modern
/// Arrow IPC Stream `0xFFFFFFFF` continuation + validated `Schema` message regardless of
/// file extension).
///
/// Accepts a mutable seekable reader, its known `file_len`, and a mutable `probe` byte
/// buffer populated with the leading bytes already read (at most 8 bytes on non-match).
/// For `0xFFFFFFFF` continuation candidates, validates `meta_len` bounds and the 4-byte
/// FlatBuffers root uoffset at bytes `8..12` BEFORE reading the remaining Schema bytes so
/// malformed non-Arrow binaries fail at byte 12 without reading payload data.
/// Returns `Ok(Some(TierAMatch))` with `reader` rewound to offset `0` on a conclusive
/// match, or `Ok(None)` with `reader` positioned right after `probe` on non-match.
/// Propagates underlying I/O errors.
fn probe_tier_a_from_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    probe: &mut Vec<u8>,
) -> std::io::Result<Option<TierAMatch>> {
    const INITIAL_PROBE_BYTES: usize = 4;

    reader.seek(SeekFrom::Start(0))?;
    probe.clear();
    let initial_cap = usize::try_from(file_len)
        .unwrap_or(INITIAL_PROBE_BYTES)
        .min(INITIAL_PROBE_BYTES);
    read_up_to(reader, probe, initial_cap)?;

    // Tier A-1: Apache Feather v1 (`b"FEA1"`, 4 bytes).
    if probe.len() == 4 && &probe[0..4] == b"FEA1" {
        reader.seek(SeekFrom::Start(0))?;
        return Ok(Some(TierAMatch {
            format_type: "tabular_data",
            mime: "application/vnd.apache.arrow.feather",
            name: "Apache Feather v1",
            canonical_ext: "feather",
        }));
    }

    // Tier A-2: GGUF v2/v3 LE or GGUF v3 BE (`b"GGUF"` + version word, 8 bytes).
    if probe.len() == 4 && &probe[0..4] == b"GGUF" && file_len >= 8 {
        read_up_to(reader, probe, 4)?;
        if detect_gguf_version_and_endianness(probe).is_some() {
            reader.seek(SeekFrom::Start(0))?;
            return Ok(Some(TierAMatch {
                format_type: "ai_models",
                mime: "application/x-gguf",
                name: "GGUF Model",
                canonical_ext: "gguf",
            }));
        }
    }

    // Tier A-3: Arrow IPC File (exact complete 8-byte header `b"ARROW1\0\0"`, [B8]).
    if probe.len() == 4 && &probe[0..4] == b"ARRO" && file_len >= 8 {
        read_up_to(reader, probe, 4)?;
        if probe.len() == 8 && &probe[0..8] == b"ARROW1\0\0" {
            reader.seek(SeekFrom::Start(0))?;
            return Ok(Some(TierAMatch {
                format_type: "tabular_data",
                mime: "application/vnd.apache.arrow.file",
                name: "Apache Arrow IPC File",
                canonical_ext: "arrow",
            }));
        }
    }

    // Tier A-4: Arrow IPC Stream (`0xFFFFFFFF` continuation + exact `meta_len` Schema Message),
    // probed byte-first regardless of extension (including `.onnx`). Validates the 4-byte
    // FlatBuffers root uoffset at bytes `8..12` before reading the remaining metadata bytes so
    // non-Arrow binaries starting with `0xFFFFFFFF` abort at byte 12 without touching payloads.
    if probe.len() == 4 && probe[0..4] == [0xFF, 0xFF, 0xFF, 0xFF] && file_len >= 8 {
        read_up_to(reader, probe, 4)?;
        if probe.len() == 8 {
            let meta_len = u32::from_le_bytes([probe[4], probe[5], probe[6], probe[7]]) as usize;
            if (16..=crate::shape::arrow::ARROW_MAX_MESSAGE_BYTES).contains(&meta_len)
                && 8_u64.saturating_add(meta_len as u64) <= file_len
            {
                let mut root_uoff_bytes = [0u8; 4];
                if reader.read_exact(&mut root_uoff_bytes).is_ok() {
                    let root_uoff = u32::from_le_bytes(root_uoff_bytes) as usize;
                    if root_uoff >= 4 && root_uoff.checked_add(4).is_some_and(|end| end <= meta_len)
                    {
                        let mut meta_bytes = vec![0u8; meta_len];
                        meta_bytes[0..4].copy_from_slice(&root_uoff_bytes);
                        if reader.read_exact(&mut meta_bytes[4..]).is_ok()
                            && crate::shape::arrow::is_valid_ipc_stream_schema_message(&meta_bytes)
                        {
                            reader.seek(SeekFrom::Start(0))?;
                            return Ok(Some(TierAMatch {
                                format_type: "tabular_data",
                                mime: "application/vnd.apache.arrow.stream",
                                name: "Apache Arrow IPC Stream",
                                canonical_ext: "arrows",
                            }));
                        }
                    }
                }
                reader.seek(SeekFrom::Start(probe.len() as u64))?;
            }
        }
    }

    Ok(None)
}

/// Probes an `.arrows` or `.ipc` stream for a legacy length-prefixed Apache Arrow IPC Stream
/// `Schema` message (`[u32_le meta_len][FlatBuffers Schema]` without `0xFFFFFFFF` continuation)
/// BEFORE any 64 KiB bulk read occurs (Blocker 8).
///
/// Accepts a mutable seekable reader positioned right after `probe`, its known `file_len`,
/// the leading `probe` bytes already read (`>= 4`), and the normalized lowercase extension.
/// When `norm_ext` is `"arrows"` or `"ipc"`, the first 4 bytes are not `0xFFFFFFFF`, and
/// `legacy_len` is a 4-byte-aligned length in `16..=ARROW_MAX_MESSAGE_BYTES` fitting within
/// `file_len` (covering both Arrow reference `WriteMessage` padding where `(4 + legacy_len) % 8 == 0`,
/// i.e. `legacy_len % 8 == 4`, and writers emitting `legacy_len % 8 == 0`), reads ONLY `legacy_len`
/// exact bytes and validates them with [`crate::shape::arrow::is_valid_ipc_stream_schema_message`].
/// Returns `Ok(Some(TierAMatch))` rewound to offset `0` on valid Schema (zero batch body bytes
/// read), or `Ok(None)` rewound to `probe.len()` so general detection proceeds cleanly.
fn probe_legacy_arrow_stream_from_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    probe: &[u8],
    norm_ext: &str,
) -> std::io::Result<Option<TierAMatch>> {
    if !matches!(norm_ext, "arrows" | "ipc")
        || probe.len() < 4
        || probe[0..4] == [0xFF, 0xFF, 0xFF, 0xFF]
    {
        return Ok(None);
    }
    let legacy_len = u32::from_le_bytes([probe[0], probe[1], probe[2], probe[3]]) as usize;
    if (16..=crate::shape::arrow::ARROW_MAX_MESSAGE_BYTES).contains(&legacy_len)
        && legacy_len.is_multiple_of(4)
        && 4_u64.saturating_add(legacy_len as u64) <= file_len
    {
        if probe.len() != 4 {
            reader.seek(SeekFrom::Start(4))?;
        }
        let mut meta_bytes = vec![0u8; legacy_len];
        if reader.read_exact(&mut meta_bytes).is_ok()
            && crate::shape::arrow::is_valid_ipc_stream_schema_message(&meta_bytes)
        {
            reader.seek(SeekFrom::Start(0))?;
            return Ok(Some(TierAMatch {
                format_type: "tabular_data",
                mime: "application/vnd.apache.arrow.stream",
                name: "Apache Arrow IPC Stream",
                canonical_ext: "arrows",
            }));
        }
        reader.seek(SeekFrom::Start(probe.len() as u64))?;
    }
    Ok(None)
}

/// Identifies one seekable source reader for the transitional extraction path,
/// sharing [`identify_from_reader`]'s payload-free bounded logic for all AI model
/// and Apache Arrow suffixes while preserving legacy bytes-first detection and
/// optional Magika fallback for all other formats.
///
/// Accepts a mutable `R: Read + Seek`, its known `file_len`, and a mutable
/// [`InspectReport`] whose `format.extension` holds the normalized literal filename
/// suffix. Routes `.onnx`, `.safetensors`, `.gguf`, `.arrow`, `.feather`, `.arrows`,
/// and `.ipc` directly through [`identify_from_reader`] so zero tensor or batch
/// payload bytes are ever read on the transitional path. Populates `report.format`
/// and returns `Ok(())` or an `std::io::Error`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn detect_from_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    report: &mut InspectReport,
) -> std::io::Result<()> {
    let ext = report.format.extension.clone();
    let norm_ext = ext.trim_start_matches('.').to_ascii_lowercase();
    if matches!(
        norm_ext.as_str(),
        "onnx" | "safetensors" | "gguf" | "arrow" | "feather" | "arrows" | "ipc"
    ) {
        let identity = identify_from_reader(reader, file_len, &ext)?;
        report.format = Format {
            extension: identity.extension,
            detected_mime: identity.detected_mime,
            detected_name: identity.detected_name,
            bucket: identity.bucket,
            basis: identity.basis,
            disagreement: identity.disagreement,
            detector: identity.detector,
        };
        return Ok(());
    }
    let mut prefix = Vec::new();
    if let Some(tier_a) = probe_tier_a_from_reader(reader, file_len, &mut prefix)? {
        let family_disagreement = tier_a_disagreement(tier_a.format_type, &ext);
        let disagreement = family_disagreement
            || (!ext.is_empty()
                && format_type_for_extension(&ext) == "other"
                && ext != tier_a.canonical_ext);
        report.format = Format {
            extension: ext,
            detected_mime: Some(tier_a.mime.into()),
            detected_name: Some(tier_a.name.into()),
            bucket: format_type_to_bucket(tier_a.format_type).into(),
            basis: "bytes".into(),
            disagreement,
            detector: "glassbox-magic".into(),
        };
        return Ok(());
    }
    // Failed `0xFFFFFFFF` modern Arrow IPC Stream continuation candidates must NEVER fall
    // through to a 64 KiB bulk read that could cross into trailing Arrow `RecordBatch` bodies.
    let is_arrow_continuation_candidate =
        prefix.len() >= 4 && prefix[0..4] == [0xFF, 0xFF, 0xFF, 0xFF];
    if !is_arrow_continuation_candidate {
        let general_cap = usize::try_from(file_len).unwrap_or(65_536).min(65_536);
        if prefix.len() < general_cap {
            let extra = general_cap - prefix.len();
            read_up_to(reader, &mut prefix, extra)?;
        }
    }
    let format = match FileFormat::from_bytes(&prefix) {
        // Tier A-3 already validated exact 8-byte `ARROW1\0\0`; any 6-byte `ARROW1`
        // prefix that fell through has invalid padding and must not inherit Arrow MIME/name.
        FileFormat::ApacheArrowColumnar => FileFormat::ArbitraryBinaryData,
        FileFormat::PlainText | FileFormat::ArbitraryBinaryData
            if prefix.starts_with(b"{\\rtf") =>
        {
            FileFormat::RichTextFormat
        }
        other => other,
    };
    let conclusive = is_conclusive_file_format(format, &ext);
    let (chosen_type, family_disagreement) = format_type(Some(format), None, &ext);
    let chosen_bucket = format_type_to_bucket(chosen_type);
    let detected_ext = format.extension();
    let disagreement = family_disagreement
        || (conclusive
            && !ext.is_empty()
            && format_type_for_extension(&ext) == "other"
            && ext != detected_ext
            && !ext.starts_with(&format!("tar.{detected_ext}")));
    report.format = Format {
        extension: ext,
        detected_mime: Some(format.media_type().into()),
        detected_name: Some(format.name().into()),
        bucket: chosen_bucket.into(),
        basis: if conclusive { "bytes" } else { "extension" }.into(),
        disagreement,
        detector: "file-format".into(),
    };
    #[cfg(feature = "magika")]
    if !conclusive && let Err(error) = magika_fallback(&prefix, report) {
        report.error("magika", error);
    }
    Ok(())
}

/// Identifies a source file from disk for the transitional extraction path using
/// bytes-first precedence and payload-free bounded model/Arrow detection.
///
/// Accepts the source path and mutable [`InspectReport`] whose
/// `format.extension` already holds the normalized literal filename suffix.
/// Opens the source with [`crate::hashing::open_no_follow`], delegates to
/// [`detect_from_reader`], and returns `Ok(())` or an `std::io::Error`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn detect(path: &Path, report: &mut InspectReport) -> std::io::Result<()> {
    // Do not let detector readers recursively inspect unbounded container payloads.
    let mut file = crate::hashing::open_no_follow(path)?;
    let file_len = file.metadata()?.len();
    detect_from_reader(&mut file, file_len, report)
}

/// Computes whether a conclusive Tier A magic detection disagrees with `extension`.
///
/// Accepts the canonical byte-detected `format.type` (`"ai_models"` or
/// `"tabular_data"`) and the literal filename suffix (`""` when extensionless).
/// Returns `true` only when `extension` is non-empty, maps to a known canonical
/// family (`!= "other"`), and differs from `detected_type`. Performs no I/O and
/// cannot fail.
fn tier_a_disagreement(detected_type: &str, extension: &str) -> bool {
    let literal_norm = extension.trim_start_matches('.').to_ascii_lowercase();
    let literal_type = format_type_for_extension(&literal_norm);
    !literal_norm.is_empty() && literal_type != "other" && literal_type != detected_type
}

/// Reads up to `limit` additional bytes from `reader` into `out`, stopping cleanly at EOF.
///
/// Accepts a mutable reader, destination buffer `out`, and maximum additional
/// bytes `limit`. Returns `Ok(())` after appending `0..=limit` bytes, or any
/// underlying `std::io::Error`.
fn read_up_to<R: Read>(reader: &mut R, out: &mut Vec<u8>, limit: usize) -> std::io::Result<()> {
    let start_len = out.len();
    out.resize(start_len + limit, 0);
    let mut read_total = 0usize;
    while read_total < limit {
        match reader.read(&mut out[start_len + read_total..start_len + limit]) {
            Ok(0) => break,
            Ok(n) => read_total += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => {
                out.truncate(start_len + read_total);
                return Err(err);
            }
        }
    }
    out.truncate(start_len + read_total);
    Ok(())
}

/// Result of the bounded exact-read wire-level ONNX `ModelProto` probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OnnxProbeOutcome {
    /// Confirmed valid `ModelProto` header structure with zero invalid tags or bounds errors.
    Valid,
    /// Exhausted the bounded byte or seek probe budget after observing only valid ONNX wire syntax.
    BudgetExhausted,
    /// Encountered invalid wire tags, out-of-bounds lengths, truncation, or foreign container bytes.
    Invalid,
}

/// Maximum nesting depth permitted when skipping unknown Protobuf `StartGroup`/`EndGroup` fields.
const MAX_PROTOBUF_GROUP_DEPTH: usize = 16;

/// Skips one unknown Protobuf field value according to standard wire types (`0`, `1`, `2`,
/// balanced `3`/`4` groups up to [`MAX_PROTOBUF_GROUP_DEPTH`], and `5`).
///
/// Accepts a mutable [`crate::shape::io::BoundedSeekCursor`], the enclosing `field_num`,
/// `wire_type`, and current group nesting `depth`. Returns `Ok(OnnxProbeOutcome::Valid)`
/// when the unknown field is skipped cleanly (seeking over length-delimited payloads without
/// reading them), `Ok(OnnxProbeOutcome::BudgetExhausted)` when nested group depth reaches
/// [`MAX_PROTOBUF_GROUP_DEPTH`], `Ok(OnnxProbeOutcome::Invalid)` on stray `EndGroup` (`4`),
/// unclosed/mismatched groups, or invalid wire types (`6`, `7`), or any
/// [`crate::shape::io::ShapeIoError`].
fn skip_unknown_protobuf_field<R: Read + Seek>(
    cursor: &mut crate::shape::io::BoundedSeekCursor<R>,
    field_num: u64,
    wire_type: u8,
    depth: usize,
) -> Result<OnnxProbeOutcome, crate::shape::io::ShapeIoError> {
    match wire_type {
        0 => {
            let _ = cursor.read_varint_u64()?;
            Ok(OnnxProbeOutcome::Valid)
        }
        1 => {
            cursor.skip_payload(8)?;
            Ok(OnnxProbeOutcome::Valid)
        }
        2 => {
            let len = cursor.read_varint_u64()?;
            cursor.skip_payload(len)?;
            Ok(OnnxProbeOutcome::Valid)
        }
        3 => {
            if depth >= MAX_PROTOBUF_GROUP_DEPTH {
                return Ok(OnnxProbeOutcome::BudgetExhausted);
            }
            while cursor.remaining_in_limit() > 0 {
                let inner_tag = cursor.read_varint_u64()?;
                let inner_field = inner_tag >> 3;
                let inner_wire = (inner_tag & 0x07) as u8;
                if inner_field == 0 {
                    return Ok(OnnxProbeOutcome::Invalid);
                }
                if inner_wire == 4 {
                    return Ok(if inner_field == field_num {
                        OnnxProbeOutcome::Valid
                    } else {
                        OnnxProbeOutcome::Invalid
                    });
                }
                match skip_unknown_protobuf_field(cursor, inner_field, inner_wire, depth + 1)? {
                    OnnxProbeOutcome::Valid => {}
                    other => return Ok(other),
                }
            }
            Ok(OnnxProbeOutcome::Invalid)
        }
        5 => {
            cursor.skip_payload(4)?;
            Ok(OnnxProbeOutcome::Valid)
        }
        _ => Ok(OnnxProbeOutcome::Invalid),
    }
}

/// Result of validating one `OperatorSetIdProto` (`opset_import`, field 8) submessage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpsetCheck {
    /// Submessage parsed cleanly and contained at least one known field (`domain` or `version`).
    Populated,
    /// Submessage parsed cleanly as valid Protobuf (empty or unknown fields only).
    EmptyOrUnknownOnly,
    /// Nested unknown group depth limit fired before any invalid wire syntax occurred.
    BudgetExhausted,
    /// Invalid wire syntax, field number `0`, or mismatched known-field wire type.
    Invalid,
}

/// Validates one `OperatorSetIdProto` submessage (`opset_import`, field 8) within the active cursor limit.
///
/// Accepts a mutable [`crate::shape::io::BoundedSeekCursor`] already bounded by the
/// submessage length. Enforces strict wire types on known fields (`1: domain` wire 2,
/// `2: version` wire 0), skips unknown forward-compatible field numbers (`!= 0`) via
/// [`skip_unknown_protobuf_field`], and distinguishes populated submessages from valid
/// empty/unknown-only submessages so `probe_onnx_model_proto` continues walking subsequent
/// fields while still rejecting malformed inner wire syntax (such as Windows BMP `"BM..."`).
/// Returns an [`OpsetCheck`] or any [`crate::shape::io::ShapeIoError`].
fn validate_opset_import_submessage<R: Read + Seek>(
    cursor: &mut crate::shape::io::BoundedSeekCursor<R>,
) -> Result<OpsetCheck, crate::shape::io::ShapeIoError> {
    const MAX_INLINE_META_DISCARD: u64 = 4_096;
    let mut saw_domain = false;
    let mut saw_version = false;
    while cursor.remaining_in_limit() > 0 {
        let inner_tag = cursor.read_varint_u64()?;
        let of = inner_tag >> 3;
        let owt = (inner_tag & 0x07) as u8;
        if of == 0 {
            return Ok(OpsetCheck::Invalid);
        }
        match (of, owt) {
            (1, 2) => {
                let dlen = cursor.read_varint_u64()?;
                if dlen <= MAX_INLINE_META_DISCARD && dlen <= cursor.remaining_in_limit() {
                    cursor.discard_metadata_exact(dlen)?;
                } else {
                    cursor.skip_payload(dlen)?;
                }
                saw_domain = true;
            }
            (2, 0) => {
                let _ = cursor.read_varint_u64()?;
                saw_version = true;
            }
            (1 | 2, _) => return Ok(OpsetCheck::Invalid),
            (_, wt) => match skip_unknown_protobuf_field(cursor, of, wt, 0)? {
                OnnxProbeOutcome::Valid => {}
                OnnxProbeOutcome::BudgetExhausted => return Ok(OpsetCheck::BudgetExhausted),
                OnnxProbeOutcome::Invalid => return Ok(OpsetCheck::Invalid),
            },
        }
    }
    Ok(if saw_domain || saw_version {
        OpsetCheck::Populated
    } else {
        OpsetCheck::EmptyOrUnknownOnly
    })
}

/// Performs a bounded, zero-weight-read wire-level ONNX `ModelProto` structural probe over
/// `BoundedSeekCursor` without reading a single tensor payload byte ([B3], Blocker 3).
///
/// Accepts a mutable seekable reader and its known `file_len`. Uses provable metadata-only
/// `extend_safe_buffer_end` coalescing (2-byte tag+len lookahead and bounded `<= 4,096 B`
/// weight-free metadata fields/opsets) to avoid per-byte `read()` syscalls while keeping
/// `0` bytes read from any `TensorProto` weight payload or opaque field. Walks top-level
/// `ModelProto` fields (`1: ir_version (1..=32)`, `2..4/6: strings`, `5: model_version`,
/// `7: graph`, `8: opset_import`, `14: metadata_props`, `20: training_info`,
/// `25: functions`, `26: configuration`) and skips unknown Protobuf field numbers by
/// standard wire type (`0`, `1`, `2`, balanced `3`/`4` groups, `5`) while rejecting field `0`
/// and wire types `6`/`7`. Once `ir_version` or `opset_import` is already confirmed, validates
/// the first varint tag of a non-empty `graph` (`field_number != 0`, valid wire type) before
/// seek-skipping the remaining bytes (marking `saw_skipped_graph`, NOT `saw_validated_graph`);
/// for graph-first files, validates `GraphProto` inner field wire types while seek-skipping
/// `initializer` (5) / `sparse_initializer` (15). Per ADR-003, returns
/// [`OnnxProbeOutcome::Valid`] ONLY when valid `ir_version` (`1..=32`) AND a structurally
/// checked `opset_import` OR fully validated `graph` were observed (never certifying an
/// IR-only file or an unvalidated malformed graph). Always rewinds `reader` to offset `0`.
fn probe_onnx_model_proto<R: Read + Seek>(reader: &mut R, file_len: u64) -> OnnxProbeOutcome {
    use crate::shape::io::{BoundedSeekCursor, ShapeIoError};

    const PROBE_MAX_READ_BYTES: u64 = 64 * 1024;
    const PROBE_MAX_SEEKS: usize = 1_024;
    const MAX_INLINE_META_DISCARD: u64 = 4_096;

    if file_len < 2 || reader.seek(SeekFrom::Start(0)).is_err() {
        let _ = reader.seek(SeekFrom::Start(0));
        return OnnxProbeOutcome::Invalid;
    }

    let outcome = {
        let mut cursor = BoundedSeekCursor::new(
            &mut *reader,
            file_len,
            PROBE_MAX_READ_BYTES,
            PROBE_MAX_SEEKS,
        );
        let mut saw_ir_version = false;
        let mut saw_opset_import = false;
        let mut saw_validated_graph = false;
        let mut saw_skipped_graph = false;
        let mut skipped_initializer_payload = false;

        let walk: Result<OnnxProbeOutcome, ShapeIoError> = (|| {
            while cursor.remaining_in_limit() > 0 {
                // Every top-level ModelProto field starts with at least `tag(1B) + val/len(1B)`.
                cursor.extend_safe_buffer_end(cursor.position().saturating_add(2));
                let tag = cursor.read_varint_u64()?;
                let field_number = tag >> 3;
                let wire_type = (tag & 0x07) as u8;
                if field_number == 0 {
                    return Ok(OnnxProbeOutcome::Invalid);
                }
                match (field_number, wire_type) {
                    // ir_version (varint 1..=32).
                    (1, 0) => {
                        let version = cursor.read_varint_u64()?;
                        if !(1..=32).contains(&version) {
                            return Ok(OnnxProbeOutcome::Invalid);
                        }
                        saw_ir_version = true;
                    }
                    // model_version (varint).
                    (5, 0) => {
                        let _ = cursor.read_varint_u64()?;
                    }
                    // Pure weight-free ModelProto metadata strings / KV props:
                    // producer_name (2), producer_version (3), domain (4), doc_string (6), metadata_props (14).
                    (2 | 3 | 4 | 6 | 14, 2) => {
                        let len = cursor.read_varint_u64()?;
                        if len > cursor.remaining_in_limit() {
                            return Ok(OnnxProbeOutcome::BudgetExhausted);
                        }
                        if len <= MAX_INLINE_META_DISCARD {
                            // Safe window covers this metadata string/KV plus the next field's 2-byte tag+len.
                            cursor.extend_safe_buffer_end(
                                cursor.position().saturating_add(len).saturating_add(2),
                            );
                            cursor.discard_metadata_exact(len)?;
                        } else {
                            cursor.skip_payload(len)?;
                        }
                    }
                    // Opaque / potentially large top-level fields:
                    // training_info (20), functions (25), configuration (26).
                    (20 | 25 | 26, 2) => {
                        let len = cursor.read_varint_u64()?;
                        if len > cursor.remaining_in_limit() {
                            return Ok(OnnxProbeOutcome::BudgetExhausted);
                        }
                        cursor.skip_payload(len)?;
                    }
                    // graph: GraphProto (len-delimited); if declared length extends past EOF,
                    // keep `.onnx` routing (`BudgetExhausted`) without reading weights so Wave 2
                    // reports `model_header_malformed`. When `ir_version` or `opset_import` is
                    // already confirmed, validate the first varint tag of a non-empty `graph`
                    // (`field_number != 0 && wire_type <= 5`) before seek-skipping the remainder
                    // (recording `saw_skipped_graph`, never `saw_validated_graph`, Blocker 3).
                    // Otherwise (graph-first ONNX), validate known inner field wire types while
                    // seek-skipping `initializer` (5) / `sparse_initializer` (15) payloads.
                    (7, 2) => {
                        let len = cursor.read_varint_u64()?;
                        if len > cursor.remaining_in_limit() {
                            return Ok(OnnxProbeOutcome::BudgetExhausted);
                        }
                        if saw_ir_version || saw_opset_import {
                            if len == 0 {
                                saw_validated_graph = true;
                            } else {
                                let prev = cursor.push_limit(len)?;
                                let first_tag = match cursor.read_varint_u64() {
                                    Ok(tag) => tag,
                                    Err(_) => {
                                        cursor.pop_limit(prev);
                                        return Ok(OnnxProbeOutcome::Invalid);
                                    }
                                };
                                let gf = first_tag >> 3;
                                let gwt = (first_tag & 0x07) as u8;
                                let valid_known =
                                    !matches!(gf, 1 | 2 | 5 | 10 | 11 | 12 | 13 | 14 | 15 | 16)
                                        || gwt == 2;
                                if gf == 0 || gwt > 5 || gwt == 4 || !valid_known {
                                    cursor.pop_limit(prev);
                                    return Ok(OnnxProbeOutcome::Invalid);
                                }
                                let rest = cursor.remaining_in_limit();
                                cursor.skip_payload(rest)?;
                                cursor.pop_limit(prev);
                                saw_skipped_graph = true;
                            }
                        } else {
                            let prev = cursor.push_limit(len)?;
                            while cursor.remaining_in_limit() > 0 {
                                // Every GraphProto field begins with at least `tag(1B) + len(1B)`
                                // strictly before any initializer payload bytes.
                                cursor.extend_safe_buffer_end(cursor.position().saturating_add(2));
                                let inner_tag = cursor.read_varint_u64()?;
                                let gf = inner_tag >> 3;
                                let gwt = (inner_tag & 0x07) as u8;
                                if gf == 0 {
                                    cursor.pop_limit(prev);
                                    return Ok(OnnxProbeOutcome::Invalid);
                                }
                                if matches!(gf, 1 | 2 | 5 | 10 | 11 | 12 | 13 | 14 | 15 | 16) {
                                    if gwt != 2 {
                                        cursor.pop_limit(prev);
                                        return Ok(OnnxProbeOutcome::Invalid);
                                    }
                                    let flen = cursor.read_varint_u64()?;
                                    if flen > cursor.remaining_in_limit() {
                                        cursor.pop_limit(prev);
                                        return Ok(OnnxProbeOutcome::BudgetExhausted);
                                    }
                                    cursor.skip_payload(flen)?;
                                    if matches!(gf, 5 | 15) {
                                        skipped_initializer_payload = true;
                                    }
                                } else {
                                    match skip_unknown_protobuf_field(&mut cursor, gf, gwt, 0)? {
                                        OnnxProbeOutcome::Valid => {}
                                        other => {
                                            cursor.pop_limit(prev);
                                            return Ok(other);
                                        }
                                    }
                                }
                            }
                            cursor.pop_limit(prev);
                            saw_validated_graph = true;
                        }
                    }
                    // opset_import: OperatorSetIdProto (len-delimited); pure metadata, so buffer
                    // up to `<= 4,096 B` in one read while enforcing strict known-field wire types.
                    (8, 2) => {
                        let len = cursor.read_varint_u64()?;
                        let prev = cursor.push_limit(len)?;
                        if len <= MAX_INLINE_META_DISCARD {
                            cursor.extend_safe_buffer_end(cursor.position().saturating_add(len));
                        }
                        let sub = validate_opset_import_submessage(&mut cursor)?;
                        cursor.pop_limit(prev);
                        match sub {
                            OpsetCheck::Populated => saw_opset_import = true,
                            OpsetCheck::EmptyOrUnknownOnly => {}
                            OpsetCheck::BudgetExhausted => {
                                return Ok(OnnxProbeOutcome::BudgetExhausted);
                            }
                            OpsetCheck::Invalid => return Ok(OnnxProbeOutcome::Invalid),
                        }
                    }
                    // Known `ModelProto` field numbers with an invalid wire type.
                    (1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 14 | 20 | 25 | 26, _) => {
                        return Ok(OnnxProbeOutcome::Invalid);
                    }
                    // Forward-compatible unknown top-level `ModelProto` field numbers.
                    (_, wt) => match skip_unknown_protobuf_field(&mut cursor, field_number, wt, 0)?
                    {
                        OnnxProbeOutcome::Valid => {}
                        other => return Ok(other),
                    },
                }
            }
            Ok(
                if saw_ir_version && (saw_opset_import || saw_validated_graph) {
                    OnnxProbeOutcome::Valid
                } else if saw_ir_version && saw_skipped_graph {
                    // Valid `ir_version` plus a valid-first-tag skipped `graph` without `opset_import`:
                    // inconclusive (retains `.onnx` suffix routing so `models/onnx.rs` validates fully).
                    OnnxProbeOutcome::BudgetExhausted
                } else if saw_ir_version {
                    // IR-only file with neither `opset_import` nor `graph` must NOT certify `Valid`.
                    OnnxProbeOutcome::Invalid
                } else {
                    // Clean Protobuf EOF without `ir_version`: inconclusive (never bulk-reads weights).
                    OnnxProbeOutcome::BudgetExhausted
                },
            )
        })();

        let has_onnx_evidence = saw_ir_version
            || saw_opset_import
            || saw_validated_graph
            || saw_skipped_graph
            || skipped_initializer_payload;
        match walk {
            Ok(OnnxProbeOutcome::Valid) => OnnxProbeOutcome::Valid,
            Ok(OnnxProbeOutcome::BudgetExhausted)
            | Err(
                ShapeIoError::SeekByteBudgetExceeded { .. }
                | ShapeIoError::SeekCountBudgetExceeded { .. },
            ) => OnnxProbeOutcome::BudgetExhausted,
            Ok(OnnxProbeOutcome::Invalid) => OnnxProbeOutcome::Invalid,
            Err(_) if has_onnx_evidence => OnnxProbeOutcome::BudgetExhausted,
            Err(_) => OnnxProbeOutcome::Invalid,
        }
    };

    let _ = reader.seek(SeekFrom::Start(0));
    outcome
}

/// Returns the exact minimum foreign-signature byte length to read when an AI model suffix
/// probe fails (`Invalid`), matching ONLY unambiguous 4-byte prefixes (never colliding
/// 2-byte `\x00\x00`, 3-byte `ID3`, `MZ`, or generic text/XML prefixes) so zero additional
/// bytes are ever read into malformed model `TensorProto` payloads (Wave 4 Turn-3).
///
/// Accepts the leading byte slice already read during Tier A probing. Returns `Some(exact_len)`
/// (`4` for already-conclusive ZIP/ELF/Parquet/ZSTD/JPEG/GZIP; `5..=16` for exact short magic
/// of PDF/GIF/7z/XZ/RAR/PNG/RIFF/SQLite), or `None` for any ambiguous prefix. Performs no I/O
/// and cannot fail.
fn exact_foreign_magic_probe_len(probe: &[u8]) -> Option<usize> {
    if probe.len() < 4 {
        return None;
    }
    let p4 = &probe[0..4];
    // Already conclusive at 4 bytes (0 extra bytes read).
    if matches!(
        p4,
        b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08" | b"\x7fELF" | b"PAR1" | b"\x28\xb5\x2f\xfd"
    ) {
        return Some(4);
    }
    if p4[0..3] == [0xFF, 0xD8, 0xFF] && matches!(p4[3], 0xE0..=0xEF | 0xDB | 0xC0 | 0xC4 | 0xFE) {
        return Some(4);
    }
    if p4[0..3] == [0x1F, 0x8B, 0x08] && (p4[3] & 0xE0) == 0 {
        return Some(4);
    }
    // Exact minimum short-magic reads ONLY (never blanket 64 B).
    match p4 {
        b"%PDF" => Some(5),       // `%PDF-`
        b"GIF8" => Some(6),       // `GIF87a` / `GIF89a`
        b"7z\xbc\xaf" => Some(6), // `7z\xbc\xaf\x27\x1c`
        b"\xfd7zX" => Some(6),    // `\xfd7zXZ\x00`
        b"Rar!" => Some(7),       // `Rar!\x1a\x07\x00` or `Rar!\x1a\x07\x01`
        b"\x89PNG" => Some(8),    // `\x89PNG\r\n\x1a\n`
        b"RIFF" => Some(12),      // `RIFF....WEBP` / `WAVE` / `AVI `
        b"SQLi" => Some(16),      // `SQLite format 3\0`
        _ => None,
    }
}

/// Checks for conclusive foreign binary magic using exact minimum-length signature reads
/// for AI model suffixes (`.onnx`, `.safetensors`, `.gguf`) ONLY after the format's primary
/// wire/header probe has failed (`Invalid`) (Wave 4 Turn-3):
/// - Unambiguous 4-byte prefixes read only the exact signature length (`4..=16` bytes) via
///   [`exact_foreign_magic_probe_len`].
/// - `b"BM"` (`file_len >= 54`) reads only bytes `2..10` to verify `bfSize == file_len as u32`
///   AND `reserved == 0` BEFORE reading the 54-byte Windows BMP header.
/// - Any other prefix (`\x00\x00...`, `ID3...`, `MZ...`, etc.) reads **zero** extra bytes
///   past the initial 4-byte probe and preserves AI model suffix routing.
///
/// Accepts a mutable seekable reader, `file_len`, the already-read `probe` prefix, and the
/// literal filename `extension`. Rewinds `reader` to byte offset `0`. Returns
/// `Ok(Some(FormatIdentity))` when a conclusive foreign format is confirmed, `Ok(None)`
/// otherwise, or any I/O error.
fn probe_model_foreign_magic_bounded<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    probe: &mut Vec<u8>,
    extension: &str,
) -> std::io::Result<Option<crate::reports::FormatIdentity>> {
    const BMP_HEADER_CAP: usize = 54;

    let expand_cap = if let Some(exact_len) = exact_foreign_magic_probe_len(probe) {
        if file_len >= exact_len as u64 {
            Some(exact_len)
        } else {
            None
        }
    } else if probe.len() >= 2 && &probe[0..2] == b"BM" && file_len >= BMP_HEADER_CAP as u64 {
        // Verify exact `bfSize == file_len as u32` (`2..6`) AND `reserved == 0` (`6..10`)
        // before reading the 54-byte Windows BMP header (Wave 4 Turn-3).
        if probe.len() < 10 {
            reader.seek(SeekFrom::Start(probe.len() as u64))?;
            let need = 10 - probe.len();
            read_up_to(reader, probe, need)?;
        }
        if probe.len() >= 10
            && u64::from(u32::from_le_bytes([probe[2], probe[3], probe[4], probe[5]])) == file_len
            && probe[6..10] == [0, 0, 0, 0]
        {
            Some(BMP_HEADER_CAP)
        } else {
            None
        }
    } else {
        None
    };

    let Some(cap) = expand_cap else {
        reader.seek(SeekFrom::Start(0))?;
        return Ok(None);
    };
    if probe.len() < cap {
        reader.seek(SeekFrom::Start(probe.len() as u64))?;
        let extra = cap - probe.len();
        read_up_to(reader, probe, extra)?;
    }
    let slice = &probe[..cap.min(probe.len())];
    let format = match FileFormat::from_bytes(slice) {
        FileFormat::ApacheArrowColumnar => FileFormat::ArbitraryBinaryData,
        other => other,
    };
    reader.seek(SeekFrom::Start(0))?;
    if is_conclusive_file_format(format, extension) {
        let (chosen_type, mismatch) = format_type(Some(format), None, extension);
        return Ok(Some(crate::reports::FormatIdentity {
            extension: extension.to_owned(),
            detected_mime: Some(format.media_type().into()),
            detected_name: Some(format.name().into()),
            bucket: format_type_to_bucket(chosen_type).into(),
            basis: "bytes".into(),
            disagreement: mismatch,
            detector: "file-format".into(),
        }));
    }
    Ok(None)
}

/// Checks an `.onnx` or Arrow/Feather candidate AFTER its primary wire/magic probe failed
/// for strictly bounded (`<= 8` byte) unambiguous foreign binary signatures, reading 1 byte
/// at a time from offset `4` and aborting immediately on the first mismatch (Wave 4 Turn-4/6).
///
/// Accepts a mutable seekable reader, `file_len`, the already-read `<= 4`-byte `probe`
/// prefix, and the literal filename `extension`. Admits ONLY:
/// - Already-read 4-byte conclusive signatures (0 extra bytes read): ZIP (`PK\x03\x04`,
///   `PK\x05\x06`, `PK\x07\x08`), ELF (`\x7fELF`), Parquet (`PAR1`), ZSTD (`\x28\xb5\x2f\xfd`),
///   JPEG (`\xff\xd8\xff` + marker byte 3), and GZIP (`\x1f\x8b\x08` + valid flags byte 3).
/// - Fixed-constant short signatures `<= 8 B` verified byte-by-byte from byte 4: `%PDF-` (5 B),
///   `GIF87a`/`GIF89a` (6 B), `7z\xbc\xaf\x27\x1c` (6 B), `\xfd7zXZ\x00` (6 B),
///   `Rar!\x1a\x07\x00`/`\x01` (7 B), and `\x89PNG\r\n\x1a\n` (8 B).
///
/// NEVER reads past byte 4 for `RIFF`, `SQLi`, `BM`, `\x00\x00`, `ID3`, `MZ`, or any other
/// prefix so malformed `.onnx` `TensorProto` or Arrow `RecordBatch` payloads are never touched.
/// Rewinds `reader` to byte offset `0`. Returns `Ok(Some(FormatIdentity))` on confirmed
/// foreign format or `Ok(None)`.
fn probe_short_foreign_magic_byte_by_byte<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    probe: &[u8],
    extension: &str,
) -> std::io::Result<Option<crate::reports::FormatIdentity>> {
    if probe.len() < 4 {
        reader.seek(SeekFrom::Start(0))?;
        return Ok(None);
    }
    let p4 = &probe[0..4];
    let already_conclusive_4b = matches!(
        p4,
        b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08" | b"\x7fELF" | b"PAR1" | b"\x28\xb5\x2f\xfd"
    ) || (p4[0..3] == [0xFF, 0xD8, 0xFF]
        && matches!(p4[3], 0xE0..=0xEF | 0xDB | 0xC0 | 0xC4 | 0xFE))
        || (p4[0..3] == [0x1F, 0x8B, 0x08] && (p4[3] & 0xE0) == 0);

    let mut sig = p4.to_vec();
    if !already_conclusive_4b {
        let tail_spec: Option<&[&[u8]]> = match p4 {
            b"%PDF" => Some(&[b"-"]),
            b"GIF8" => Some(&[b"79", b"a"]),
            b"7z\xbc\xaf" => Some(&[&[0x27], &[0x1C]]),
            b"\xfd7zX" => Some(&[b"Z", &[0x00]]),
            b"Rar!" => Some(&[&[0x1A], &[0x07], &[0x00, 0x01]]),
            b"\x89PNG" => Some(&[&[0x0D], &[0x0A], &[0x1A], &[0x0A]]),
            _ => None,
        };
        let Some(expected_tail) = tail_spec else {
            reader.seek(SeekFrom::Start(0))?;
            return Ok(None);
        };
        let total_needed = 4_u64.saturating_add(expected_tail.len() as u64);
        if file_len < total_needed {
            reader.seek(SeekFrom::Start(0))?;
            return Ok(None);
        }
        reader.seek(SeekFrom::Start(4))?;
        for allowed in expected_tail {
            let mut b = [0u8; 1];
            if reader.read_exact(&mut b).is_err() || !allowed.contains(&b[0]) {
                reader.seek(SeekFrom::Start(0))?;
                return Ok(None);
            }
            sig.push(b[0]);
        }
    }

    let format = match FileFormat::from_bytes(&sig) {
        FileFormat::ApacheArrowColumnar => FileFormat::ArbitraryBinaryData,
        other => other,
    };
    reader.seek(SeekFrom::Start(0))?;
    if is_conclusive_file_format(format, extension) {
        let (chosen_type, mismatch) = format_type(Some(format), None, extension);
        return Ok(Some(crate::reports::FormatIdentity {
            extension: extension.to_owned(),
            detected_mime: Some(format.media_type().into()),
            detected_name: Some(format.name().into()),
            bucket: format_type_to_bucket(chosen_type).into(),
            basis: "bytes".into(),
            disagreement: mismatch,
            detector: "file-format".into(),
        }));
    }
    Ok(None)
}

/// Builds the bounded extension-routed [`crate::reports::FormatIdentity`] for Apache Arrow
/// and Feather suffixes (`.arrow`, `.feather`, `.arrows`, `.ipc`) without issuing a 64 KiB
/// prefix read over `RecordBatch` bodies (Wave 4 Turn-6).
///
/// Accepts the literal filename `extension` and normalized lowercase `norm_ext`. Returns a
/// `FormatIdentity` in bucket `"Tabular Data"` with `basis = "extension"` so `shape::arrow`
/// runs and emits typed structural diagnostics (`arrow_ipc_malformed` / `arrow_footer_malformed`).
/// Performs no I/O and cannot fail.
fn arrow_suffix_identity(extension: &str, norm_ext: &str) -> crate::reports::FormatIdentity {
    let (mime, name) = match norm_ext {
        "arrows" | "ipc" => (
            "application/vnd.apache.arrow.stream",
            "Apache Arrow IPC Stream",
        ),
        _ => ("application/vnd.apache.arrow.file", "Apache Arrow IPC File"),
    };
    crate::reports::FormatIdentity {
        extension: extension.to_owned(),
        detected_mime: Some(mime.into()),
        detected_name: Some(name.into()),
        bucket: "Tabular Data".into(),
        basis: "extension".into(),
        disagreement: false,
        detector: "file-format".into(),
    }
}

/// Builds the bounded extension-routed [`crate::reports::FormatIdentity`] for AI model
/// suffixes (`.onnx`, `.safetensors`, `.gguf`) without issuing a 64 KiB prefix read (Blocker 4).
///
/// Accepts the literal filename `extension` and normalized lowercase `norm_ext`. Returns a
/// `FormatIdentity` in bucket `"AI Models"` with `basis = "extension"` so the dedicated
/// bounded binary model reader runs and emits typed structural diagnostics. Performs no I/O.
fn model_suffix_identity(extension: &str, norm_ext: &str) -> crate::reports::FormatIdentity {
    let (mime, name) = match norm_ext {
        "onnx" => ("application/x-onnx", "ONNX Model"),
        "safetensors" => ("application/x-safetensors", "Safetensors Model"),
        "gguf" => ("application/x-gguf", "GGUF Model"),
        _ => ("application/octet-stream", "Arbitrary Binary Data"),
    };
    crate::reports::FormatIdentity {
        extension: extension.to_owned(),
        detected_mime: Some(mime.into()),
        detected_name: Some(name.into()),
        bucket: "AI Models".into(),
        basis: "extension".into(),
        disagreement: false,
        detector: "file-format".into(),
    }
}

/// Identifies one seekable reader for the content-free metadata path using a staged
/// 4-byte initial probe before falling back to `file_format` or Tier B suffixes.
///
/// Accepts a mutable `R: Read + Seek`, its known `file_len`, and the literal
/// normalized lowercase filename suffix (`""` when extensionless). Reads **at most
/// 4 bytes** first via [`probe_tier_a_from_reader`]:
/// - `FEA1` -> Feather v1 (`tabular_data`, 4 bytes read).
/// - `GGUF` -> reads 4 more bytes (8 total); version `2 | 3` -> GGUF (`ai_models`).
/// - `ARRO` -> reads 4 more bytes (8 total); exact `b"ARROW1\0\0"` -> Arrow IPC File (`tabular_data`).
/// - `0xFFFFFFFF` -> reads 4 more bytes (`meta_len`) + exact `meta_len` Schema bytes -> Arrow IPC Stream.
/// - Tier B `.onnx`: runs bounded exact-read wire probe [`probe_onnx_model_proto`]
///   (supporting `configuration` field 26, skipping `initializer` weights via seek, and
///   rejecting foreign headers like BMP `"BM..."` and AVIF); on probe failure falls
///   through to the full 65,536-byte `FileFormat::from_bytes` probe.
/// - Tier B `.safetensors`: reads 8-byte `header_len` + byte 8 (`b'{'`) -> stops at 9 bytes
///   total (zero weight bytes); otherwise falls through to the full 65,536-byte
///   `FileFormat::from_bytes` probe.
///
/// Rewinds `reader` to byte offset `0` before returning [`crate::reports::FormatIdentity`]
/// or any I/O error.
pub(crate) fn identify_from_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    extension: &str,
) -> std::io::Result<crate::reports::FormatIdentity> {
    const GENERAL_PREFIX_BYTES: usize = 65_536;

    let norm_ext = extension.trim_start_matches('.').to_ascii_lowercase();
    let mut probe = Vec::new();
    if let Some(tier_a) = probe_tier_a_from_reader(reader, file_len, &mut probe)? {
        return Ok(crate::reports::FormatIdentity {
            extension: extension.to_owned(),
            detected_mime: Some(tier_a.mime.into()),
            detected_name: Some(tier_a.name.into()),
            bucket: format_type_to_bucket(tier_a.format_type).into(),
            basis: "bytes".into(),
            disagreement: tier_a_disagreement(tier_a.format_type, extension),
            detector: "glassbox-magic".into(),
        });
    }

    // Tier A-4b: legacy length-prefixed Arrow IPC Stream (`.arrows` / `.ipc` without `0xFFFFFFFF`),
    // validated with an exact `legacy_len` read BEFORE any 64 KiB bulk read can touch batch bodies.
    if let Some(legacy_stream) =
        probe_legacy_arrow_stream_from_reader(reader, file_len, &probe, &norm_ext)?
    {
        return Ok(crate::reports::FormatIdentity {
            extension: extension.to_owned(),
            detected_mime: Some(legacy_stream.mime.into()),
            detected_name: Some(legacy_stream.name.into()),
            bucket: format_type_to_bucket(legacy_stream.format_type).into(),
            basis: "bytes".into(),
            disagreement: tier_a_disagreement(legacy_stream.format_type, extension),
            detector: "glassbox-magic".into(),
        });
    }

    // Tier B-1: `.onnx` — run `probe_onnx_model_proto` FIRST so colliding 2-byte prefixes
    // such as `b"MZ"` never expand into early `TensorProto` payloads. Only when the wire probe
    // returns `Invalid` do we run byte-by-byte short foreign signature verification (`<= 8 B`
    // only — never reading past byte 4 for `RIFF`, `SQLi`, `BM`, `\x00\x00`, `ID3`, or `MZ`).
    if norm_ext == "onnx" {
        if matches!(
            probe_onnx_model_proto(reader, file_len),
            OnnxProbeOutcome::Valid | OnnxProbeOutcome::BudgetExhausted
        ) {
            return Ok(model_suffix_identity(extension, "onnx"));
        }
        if let Some(foreign) =
            probe_short_foreign_magic_byte_by_byte(reader, file_len, &probe, extension)?
        {
            return Ok(foreign);
        }
        return Ok(model_suffix_identity(extension, "onnx"));
    }

    // Tier B-2: `.safetensors` — validate 8-byte header_len + single byte 8 (`{`) without
    // reading a single byte of tensor payload (9 bytes total). On malformed headers, check
    // ONLY bounded `<= 64 B` foreign binary magic (when leading prefix matches) and never
    // run a 64 KiB generic bulk read over tensor weights (Blocker 4).
    if norm_ext == "safetensors" {
        if file_len >= 10 {
            if probe.len() < 8 {
                let need = 8 - probe.len();
                read_up_to(reader, &mut probe, need)?;
            }
            if probe.len() == 8 {
                let header_len = u64::from_le_bytes([
                    probe[0], probe[1], probe[2], probe[3], probe[4], probe[5], probe[6], probe[7],
                ]);
                let valid_len = (2..=crate::models::safetensors::SAFETENSORS_MAX_HEADER_BYTES)
                    .contains(&header_len)
                    && 8_u64
                        .checked_add(header_len)
                        .is_some_and(|end| end <= file_len);
                if valid_len {
                    let mut byte8 = [0u8; 1];
                    reader.read_exact(&mut byte8)?;
                    if byte8[0] == b'{' {
                        reader.seek(SeekFrom::Start(0))?;
                        return Ok(model_suffix_identity(extension, "safetensors"));
                    }
                    probe.push(byte8[0]);
                }
            }
        }
        if let Some(foreign) =
            probe_model_foreign_magic_bounded(reader, file_len, &mut probe, extension)?
        {
            return Ok(foreign);
        }
        return Ok(model_suffix_identity(extension, "safetensors"));
    }

    // Tier B-3: `.gguf` that failed Tier A-2 (malformed version or renamed foreign binary) —
    // check ONLY bounded `<= 64 B` foreign magic and never bulk-read 64 KiB over weights (Blocker 4).
    if norm_ext == "gguf" {
        if let Some(foreign) =
            probe_model_foreign_magic_bounded(reader, file_len, &mut probe, extension)?
        {
            return Ok(foreign);
        }
        return Ok(model_suffix_identity(extension, "gguf"));
    }

    // Tier B-4: `.arrow` / `.feather` / `.arrows` / `.ipc` that failed Tier A and legacy
    // Arrow Stream schema validation — check ONLY bounded `<= 8 B` byte-by-byte foreign magic
    // (`PAR1`, `PK`, `%PDF-`, `\x89PNG`, `\x7fELF`, etc.) and NEVER bulk-read 64 KiB over
    // `RecordBatch` bodies (Wave 4 Turn-6).
    if matches!(norm_ext.as_str(), "arrow" | "feather" | "arrows" | "ipc") {
        if let Some(foreign) =
            probe_short_foreign_magic_byte_by_byte(reader, file_len, &probe, extension)?
        {
            return Ok(foreign);
        }
        reader.seek(SeekFrom::Start(0))?;
        return Ok(arrow_suffix_identity(extension, &norm_ext));
    }

    // General formats: extend prefix up to 65,536 bytes EXCEPT for failed `0xFFFFFFFF` modern
    // Arrow IPC Stream continuation candidates (extensionless or unrelated suffixes), which stay
    // strictly bounded to their already-read `<= 8`-byte prefix so zero batch body bytes are read.
    let is_arrow_continuation_candidate =
        probe.len() >= 4 && probe[0..4] == [0xFF, 0xFF, 0xFF, 0xFF];
    if !is_arrow_continuation_candidate {
        let general_cap = usize::try_from(file_len)
            .unwrap_or(GENERAL_PREFIX_BYTES)
            .min(GENERAL_PREFIX_BYTES);
        if probe.len() < general_cap {
            let extra = general_cap - probe.len();
            read_up_to(reader, &mut probe, extra)?;
        }
    }
    let format = match FileFormat::from_bytes(&probe) {
        // Tier A-3 already validated exact 8-byte `ARROW1\0\0`; any 6-byte `ARROW1`
        // prefix that fell through has invalid padding and must not inherit Arrow MIME/name.
        FileFormat::ApacheArrowColumnar => FileFormat::ArbitraryBinaryData,
        FileFormat::PlainText | FileFormat::ArbitraryBinaryData if probe.starts_with(b"{\\rtf") => {
            FileFormat::RichTextFormat
        }
        other => other,
    };
    let conclusive = is_conclusive_file_format(format, extension);
    let (chosen_type, mismatch) = format_type(Some(format), None, extension);
    reader.seek(SeekFrom::Start(0))?;
    Ok(crate::reports::FormatIdentity {
        extension: extension.to_owned(),
        detected_mime: Some(format.media_type().into()),
        detected_name: Some(format.name().into()),
        bucket: format_type_to_bucket(chosen_type).into(),
        basis: if conclusive { "bytes" } else { "extension" }.into(),
        disagreement: mismatch,
        detector: "file-format".into(),
    })
}

/// Identifies one already-opened [`std::fs::File`] handle for the content-free metadata path.
///
/// Accepts a mutable read-only file handle, its known `file_len`, and the literal
/// normalized lowercase extension (`""` when absent). Delegates directly to
/// [`identify_from_reader`] and rewinds `file` to byte offset `0`. Returns
/// [`crate::reports::FormatIdentity`] or any I/O error.
pub(crate) fn identify_from_file(
    file: &mut std::fs::File,
    file_len: u64,
    extension: &str,
) -> std::io::Result<crate::reports::FormatIdentity> {
    identify_from_reader(file, file_len, extension)
}

/// Identifies one file for the content-free metadata path.
///
/// Accepts a path and literal normalized lowercase extension (`""` when absent).
/// Opens the source via [`crate::hashing::open_inspect_source`] and delegates to
/// [`identify_from_file`]. File open/read failures are returned; no body parser,
/// OCR engine, or statistical fallback runs.
#[allow(dead_code)]
pub(crate) fn identify(
    path: &Path,
    extension: &str,
) -> std::io::Result<crate::reports::FormatIdentity> {
    let mut resolved = crate::hashing::open_inspect_source(path)?;
    identify_from_file(&mut resolved.file, resolved.file_len, extension)
}
#[cfg(feature = "magika")]
fn magika_fallback(prefix: &[u8], report: &mut InspectReport) -> crate::xml::Result<()> {
    // Share prepared CPU plans while each request owns its mutable session.
    // Magika 2 uses tract and leaves ONNX Runtime exclusively to upstream OCRia.
    static RUNTIME: std::sync::OnceLock<Result<magika::Runtime, String>> =
        std::sync::OnceLock::new();
    let runtime = RUNTIME
        .get_or_init(|| {
            magika::Runtime::builder()
                .with_backend(magika::Backend::Cpu)
                .with_max_batch(1)
                .build()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| format!("optional Magika initialization failed: {error}"))?;
    let mut session = runtime.session()?;
    let found = session.identify_content(prefix)?;
    let info = found.info();
    report.claims.push(crate::Claim {
        key: "magika_detection".into(),
        value: format!(
            "{}; sampled_bytes={}; engine=magika-2.0.0-rc.0; backend={}",
            info.label,
            prefix.len(),
            runtime.backend_info().implementation()
        ),
        source: "bytes",
    });
    // A statistical alternative remains a claim, not a byte-verified identity.
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// Range-tracking `Read + Seek` wrapper used to prove exact zero-payload-read detection bounds.
    struct TrackedReader {
        inner: Cursor<Vec<u8>>,
        max_read_end: u64,
        read_ranges: Vec<(u64, u64)>,
    }

    impl TrackedReader {
        /// Wraps `bytes` in a range-tracking reader starting at byte offset `0`.
        ///
        /// Accepts owned byte vector. Returns [`TrackedReader`] with `max_read_end == 0`.
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                inner: Cursor::new(bytes),
                max_read_end: 0,
                read_ranges: Vec::new(),
            }
        }

        /// Returns `true` if any recorded read overlapped `[start .. end)`.
        fn overlapped(&self, start: u64, end: u64) -> bool {
            self.read_ranges
                .iter()
                .any(|&(r_start, r_end)| r_start < end && start < r_end)
        }
    }

    impl Read for TrackedReader {
        /// Reads into `buf` and updates `max_read_end` and `read_ranges`.
        ///
        /// Accepts `&mut self` and destination slice `buf`. Returns bytes read or I/O error.
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            if n > 0 {
                let end = start + n as u64;
                if end > self.max_read_end {
                    self.max_read_end = end;
                }
                self.read_ranges.push((start, end));
            }
            Ok(n)
        }
    }

    impl Seek for TrackedReader {
        /// Seeks the wrapped cursor without touching any payload bytes.
        ///
        /// Accepts `&mut self` and `pos`. Returns new offset or I/O error.
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    /// Builds a minimal valid Arrow IPC Stream `Schema` message (`0xFFFFFFFF` + `meta_len` + FlatBuffers)
    /// followed by trailing record-batch body bytes.
    ///
    /// Accepts trailing body bytes to append after the schema message. Returns `(stream_bytes, schema_end)`.
    fn arrow_stream_with_trailing_body(body: &[u8]) -> (Vec<u8>, u64) {
        let mut fb = vec![0u8; 44];
        fb[0..4].copy_from_slice(&4u32.to_le_bytes());
        fb[4..8].copy_from_slice(&(-16i32).to_le_bytes());
        fb[8..10].copy_from_slice(&4i16.to_le_bytes());
        fb[10] = 1u8;
        fb[12..16].copy_from_slice(&24u32.to_le_bytes());
        fb[20..22].copy_from_slice(&10u16.to_le_bytes());
        fb[22..24].copy_from_slice(&16u16.to_le_bytes());
        fb[24..26].copy_from_slice(&4u16.to_le_bytes());
        fb[26..28].copy_from_slice(&6u16.to_le_bytes());
        fb[28..30].copy_from_slice(&8u16.to_le_bytes());
        fb[36..40].copy_from_slice(&(-4i32).to_le_bytes());
        fb[40..42].copy_from_slice(&4u16.to_le_bytes());
        fb[42..44].copy_from_slice(&4u16.to_le_bytes());

        let schema_end = 8 + fb.len() as u64;
        let mut bytes = Vec::with_capacity(8 + fb.len() + body.len());
        bytes.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        bytes.extend_from_slice(&(fb.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&fb);
        bytes.extend_from_slice(body);
        (bytes, schema_end)
    }

    /// Proves staged 8-byte detection never reads payload bytes on tiny `.safetensors`, `.onnx`,
    /// or short Arrow IPC Stream files ([B3]).
    ///
    /// Accepts no parameters. Panics if `max_read_end` crosses into payload bytes or if
    /// format classification regresses.
    #[test]
    fn staged_detection_never_reads_tiny_safetensors_onnx_or_arrow_stream_payloads() {
        // 1. Tiny valid `.safetensors`: 8-byte header_len (16) + 16-byte JSON header + 16-byte payload.
        let header = br#"{"t":{"a":[0,1]}}"#;
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(header);
        let payload_start = st_bytes.len() as u64;
        st_bytes.extend_from_slice(b"WEIGHT_PAYLOAD!!");
        let mut st_reader = TrackedReader::new(st_bytes.clone());
        let st_id = identify_from_reader(&mut st_reader, st_bytes.len() as u64, "safetensors")
            .expect("safetensors detection should succeed");
        assert_eq!(st_id.bucket, "AI Models");
        assert_eq!(st_id.basis, "extension");
        assert!(!st_id.disagreement);
        assert_eq!(
            st_reader.max_read_end, 9,
            "valid .safetensors detection must read at most 9 bytes (8B len + byte 8 `{{`)"
        );
        assert!(st_reader.max_read_end < payload_start);

        // 2. Valid ONNX starting with `configuration` (field 26, tag `0xD2 0x01`) + `ir_version` +
        //    `graph.initializer` weights: wire probe validates and skips weights via seek (ZERO weight bytes read, [B3]).
        let mut onnx_bytes = Vec::new();
        // configuration (field 26, wire 2 = 0xD2 0x01), 24-byte payload
        onnx_bytes.extend_from_slice(&[0xD2, 0x01, 24]);
        onnx_bytes.extend_from_slice(&[b'C'; 24]);
        // ir_version = 10 (field 1, wire 0)
        onnx_bytes.extend_from_slice(&[0x08, 10]);
        // opset_import (field 8, wire 2, len 2): version = 17 (field 2, wire 0)
        onnx_bytes.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        // graph (field 7, wire 2): contains 1 initializer (field 5, wire 2) with 32-byte weights
        let weights = b"EMBEDDED_ONNX_WEIGHTS_32_BYTES!!";
        assert_eq!(weights.len(), 32);
        let init_len = weights.len() as u8;
        let graph_len = 2 + init_len; // tag 0x2A + len + weights
        onnx_bytes.extend_from_slice(&[0x3A, graph_len, 0x2A, init_len]);
        let weight_start = onnx_bytes.len() as u64;
        onnx_bytes.extend_from_slice(weights);
        let weight_end = onnx_bytes.len() as u64;
        assert_eq!(weight_start, 37);

        let mut onnx_reader = TrackedReader::new(onnx_bytes.clone());
        let onnx_id = identify_from_reader(&mut onnx_reader, onnx_bytes.len() as u64, "onnx")
            .expect("onnx detection should succeed");
        assert_eq!(onnx_id.bucket, "AI Models");
        assert_eq!(onnx_id.basis, "extension");
        assert!(!onnx_id.disagreement);
        assert!(
            !onnx_reader.overlapped(weight_start, weight_end),
            "wire-aware .onnx probe must never read weight bytes [{weight_start}..{weight_end}): {:?}",
            onnx_reader.read_ranges
        );

        // 2a. Windows Bitmap (`b"BM..."` — exact `bfSize` + `reserved == 0` detects as Images
        //     on `.safetensors`, while `.onnx` fails `probe_onnx_model_proto` without reading
        //     past byte 4 into a 54-byte BMP header so malformed `.onnx` payloads are never read).
        let mut bmp_bytes = vec![0u8; 58];
        bmp_bytes[0..2].copy_from_slice(b"BM");
        bmp_bytes[2..6].copy_from_slice(&(58u32).to_le_bytes()); // file size
        bmp_bytes[10..14].copy_from_slice(&(54u32).to_le_bytes()); // pixel offset
        bmp_bytes[14..18].copy_from_slice(&(40u32).to_le_bytes()); // DIB header size
        bmp_bytes[18..22].copy_from_slice(&(1i32).to_le_bytes()); // width = 1
        bmp_bytes[22..26].copy_from_slice(&(1i32).to_le_bytes()); // height = 1
        bmp_bytes[26..28].copy_from_slice(&(1u16).to_le_bytes()); // planes = 1
        bmp_bytes[28..30].copy_from_slice(&(24u16).to_le_bytes()); // bpp = 24
        let mut bmp_st_reader = TrackedReader::new(bmp_bytes.clone());
        let bmp_st_id =
            identify_from_reader(&mut bmp_st_reader, bmp_bytes.len() as u64, "safetensors")
                .expect("spoofed bmp on safetensors should succeed");
        assert_eq!(bmp_st_id.bucket, "Images");
        assert_eq!(bmp_st_id.basis, "bytes");
        assert!(bmp_st_id.disagreement);
        let mut bmp_onnx_reader = TrackedReader::new(bmp_bytes.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut bmp_onnx_reader, bmp_bytes.len() as u64),
            OnnxProbeOutcome::Invalid
        );
        let mut bmp_onnx_id_reader = TrackedReader::new(bmp_bytes.clone());
        let bmp_onnx_id =
            identify_from_reader(&mut bmp_onnx_id_reader, bmp_bytes.len() as u64, "onnx")
                .expect("bm-prefixed onnx should preserve suffix routing without 54B read");
        assert_eq!(bmp_onnx_id.bucket, "AI Models");
        assert_eq!(bmp_onnx_id.basis, "extension");
        assert!(bmp_onnx_id_reader.max_read_end <= 4);

        // 2b. Spoofed PNG (`\x89PNG\r\n\x1a\n`, exact 8-byte signature) renamed to `.onnx` or
        //     `.safetensors` detects as `Images` + mismatch using only exact 8 bytes (Wave 4 Turn-3).
        let png_spoof = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDRextra_trailing_bytes".to_vec();
        for ext in ["onnx", "safetensors"] {
            let mut png_reader = TrackedReader::new(png_spoof.clone());
            let png_id = identify_from_reader(&mut png_reader, png_spoof.len() as u64, ext)
                .expect("spoofed png detection should succeed");
            assert_eq!(
                png_id.bucket, "Images",
                "spoofed PNG named .{ext} must classify as Images"
            );
            assert_eq!(png_id.basis, "bytes");
            assert!(
                png_id.disagreement,
                "spoofed PNG named .{ext} must flag extension_mismatch"
            );
            assert!(
                png_reader.max_read_end <= 12,
                "PNG signature check on .{ext} must read <= 12 bytes, read {}",
                png_reader.max_read_end
            );
        }

        // 2c. `b"ARROW1XX"` (invalid trailing padding) must NOT match byte-conclusive Arrow IPC File ([B8]).
        let bad_arrow = b"ARROW1XXrest_of_file".to_vec();
        let mut bad_arrow_reader = TrackedReader::new(bad_arrow.clone());
        let bad_arrow_id =
            identify_from_reader(&mut bad_arrow_reader, bad_arrow.len() as u64, "bin")
                .expect("non-arrow detection should succeed");
        assert_ne!(
            bad_arrow_id.detected_name.as_deref(),
            Some("Apache Arrow IPC File"),
            "ARROW1XX without NUL padding must not match Arrow IPC File"
        );
        assert_ne!(bad_arrow_id.bucket, "Tabular Data");

        // 3. Short Arrow IPC Stream: must read at most `8 + meta_len` bytes, 0 bytes of trailing body.
        let (stream_bytes, schema_end) =
            arrow_stream_with_trailing_body(b"RECORD_BATCH_BODY_BYTES_MUST_NOT_BE_READ");
        let mut stream_reader = TrackedReader::new(stream_bytes.clone());
        let stream_id = identify_from_reader(&mut stream_reader, stream_bytes.len() as u64, "")
            .expect("arrow stream detection should succeed");
        assert_eq!(stream_id.bucket, "Tabular Data");
        assert_eq!(
            stream_id.detected_name.as_deref(),
            Some("Apache Arrow IPC Stream")
        );
        assert_eq!(stream_id.basis, "bytes");
        assert_eq!(
            stream_reader.max_read_end, schema_end,
            "Arrow IPC Stream detection must never read past 8 + meta_len"
        );
    }

    /// Verifies transitional `detect::detect` applies exact 8-byte `ARROW1\0\0` Tier A magic
    /// consistently while rejecting invalid `ARROW1XX` padding ([B8]).
    ///
    /// Accepts no parameters. Panics if `ARROW1\0\0` named `.txt` fails to detect as
    /// `Tabular Data` with `disagreement == true`, or if `ARROW1XX` named `.txt` false-matches Arrow.
    #[test]
    fn transitional_detect_matches_exact_arrow1_and_rejects_bad_padding() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/tests")
            .join(format!(
                "detect-b8-{}",
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();

        let valid_arrow = dir.join("misnamed.txt");
        std::fs::write(&valid_arrow, b"ARROW1\0\0payload").unwrap();
        let mut valid_report = InspectReport::default();
        valid_report.format.extension = "txt".into();
        detect(&valid_arrow, &mut valid_report).unwrap();
        assert_eq!(valid_report.format.bucket, "Tabular Data");
        assert_eq!(valid_report.format.basis, "bytes");
        assert!(valid_report.format.disagreement);
        assert_eq!(
            valid_report.format.detected_name.as_deref(),
            Some("Apache Arrow IPC File")
        );

        let bad_arrow = dir.join("bad.txt");
        std::fs::write(&bad_arrow, b"ARROW1XXpayload").unwrap();
        let mut bad_report = InspectReport::default();
        bad_report.format.extension = "txt".into();
        detect(&bad_arrow, &mut bad_report).unwrap();
        assert_eq!(bad_report.format.bucket, "Text");
        assert_eq!(bad_report.format.basis, "extension");
        assert!(!bad_report.format.disagreement);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Encodes a `u64` into base-128 Protobuf varint bytes for test fixture construction.
    ///
    /// Accepts `value`. Appends encoded bytes to `out`. Cannot fail.
    fn push_varint(mut value: u64, out: &mut Vec<u8>) {
        loop {
            let mut byte = (value & 0x7F) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    /// Verifies a graph-first ONNX file with 1,025 initializers triggers
    /// `OnnxProbeOutcome::BudgetExhausted`, keeps `AI Models` suffix routing without
    /// falling back to a 64 KiB bulk read, and reads ZERO bytes from any weight payload ([B3]).
    #[test]
    fn graph_first_onnx_with_1025_initializers_exhausts_probe_budget_without_reading_weights() {
        let mut graph_body = Vec::new();
        let mut rel_weight_ranges = Vec::with_capacity(1_025);
        for _ in 0..1_025 {
            // GraphProto.initializer (field 5, wire 2 = 0x2A), 16-byte weight payload.
            graph_body.push(0x2A);
            graph_body.push(16);
            let start = graph_body.len() as u64;
            graph_body.extend_from_slice(b"WEIGHT_16_BYTES!");
            rel_weight_ranges.push((start, start + 16));
        }

        let mut onnx = Vec::new();
        // ModelProto.graph FIRST (field 7, wire 2 = 0x3A) before trailing ir_version.
        onnx.push(0x3A);
        push_varint(graph_body.len() as u64, &mut onnx);
        let graph_start = onnx.len() as u64;
        onnx.extend_from_slice(&graph_body);
        // Trailing ir_version = 10 after the graph.
        onnx.extend_from_slice(&[0x08, 10]);

        let mut probe_reader = TrackedReader::new(onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut probe_reader, onnx.len() as u64),
            OnnxProbeOutcome::BudgetExhausted
        );

        let mut id_reader = TrackedReader::new(onnx.clone());
        let id = identify_from_reader(&mut id_reader, onnx.len() as u64, "onnx")
            .expect("graph-first onnx detection should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        for &(rel_start, rel_end) in &rel_weight_ranges {
            let abs_start = graph_start + rel_start;
            let abs_end = graph_start + rel_end;
            assert!(
                !id_reader.overlapped(abs_start, abs_end),
                "detector touched initializer weights at [{abs_start}..{abs_end})"
            );
        }
    }

    /// Verifies a valid ONNX model with tensor weights starting near byte 23 plus a trailing
    /// unknown Protobuf field (field 99, wire type 2) returns `OnnxProbeOutcome::Valid`,
    /// routes to `AI Models`, and reads ZERO weight bytes; and a trailing truncation error
    /// after skipping weights never falls back to a 64 KiB bulk read ([B3]).
    #[test]
    fn onnx_with_trailing_unknown_field_returns_valid_without_reading_weights() {
        let mut onnx = Vec::new();
        // ir_version = 10 (field 1, wire 0) -> 2 bytes (0..2)
        onnx.extend_from_slice(&[0x08, 10]);
        // producer_name = "glassbox-nn" (field 2, wire 2, len 11) -> 13 bytes (2..15)
        onnx.extend_from_slice(&[0x12, 11]);
        onnx.extend_from_slice(b"glassbox-nn");
        // opset_import (field 8, wire 2, len 2): version = 17 -> 4 bytes (15..19)
        onnx.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        // graph (field 7, wire 2) containing 1 initializer (field 5, wire 2) -> header 4 bytes (19..23)
        let weights = b"ONNX_TENSOR_WEIGHTS_NEVER_READ!!";
        let graph_len = 2 + weights.len() as u8;
        onnx.extend_from_slice(&[0x3A, graph_len, 0x2A, weights.len() as u8]);
        let weight_start = onnx.len() as u64;
        onnx.extend_from_slice(weights);
        let weight_end = onnx.len() as u64;
        assert_eq!(weight_start, 23);

        // Trailing unknown top-level field 99, wire type 2: tag = (99 << 3) | 2 = 794.
        push_varint((99 << 3) | 2, &mut onnx);
        push_varint(8, &mut onnx);
        onnx.extend_from_slice(b"FUTURE99");

        let mut probe_reader = TrackedReader::new(onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut probe_reader, onnx.len() as u64),
            OnnxProbeOutcome::Valid
        );
        assert!(
            !probe_reader.overlapped(weight_start, weight_end),
            "probe must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            probe_reader.read_ranges
        );

        let mut id_reader = TrackedReader::new(onnx.clone());
        let id = identify_from_reader(&mut id_reader, onnx.len() as u64, "onnx")
            .expect("onnx with unknown field should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        assert!(
            !id_reader.overlapped(weight_start, weight_end),
            "identify_from_reader must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            id_reader.read_ranges
        );

        // Trailing truncated/corrupt field after skipping weights must NOT fall back to 64 KiB read.
        let mut truncated = onnx;
        truncated.truncate(truncated.len() - 3);
        let mut trunc_probe = TrackedReader::new(truncated.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut trunc_probe, truncated.len() as u64),
            OnnxProbeOutcome::BudgetExhausted
        );
        let mut trunc_id_reader = TrackedReader::new(truncated.clone());
        let trunc_id = identify_from_reader(&mut trunc_id_reader, truncated.len() as u64, "onnx")
            .expect("truncated trailing onnx should keep AI Models routing");
        assert_eq!(trunc_id.bucket, "AI Models");
        assert!(!trunc_id.disagreement);
        assert!(
            !trunc_id_reader.overlapped(weight_start, weight_end),
            "trailing error after weight skip must never trigger 64 KiB fallback over weights: {:?}",
            trunc_id_reader.read_ranges
        );
    }

    /// Verifies a valid ONNX model whose first `opset_import` contains an unknown field
    /// (field 99, wire type 2) plus `version: 17`, followed by a `graph` with weights
    /// starting near byte 30, returns `Valid`, routes to `AI Models`, and reads ZERO weight bytes ([B3]).
    #[test]
    fn onnx_opset_import_with_unknown_field_returns_valid_without_reading_weights() {
        let mut opset_body = Vec::new();
        // Unknown OperatorSetIdProto field 99, wire type 2 (len 4, "EXT1").
        push_varint((99 << 3) | 2, &mut opset_body);
        push_varint(4, &mut opset_body);
        opset_body.extend_from_slice(b"EXT1");
        // Known field 2: version = 17.
        opset_body.extend_from_slice(&[0x10, 17]);

        let mut onnx = Vec::new();
        // opset_import FIRST (field 8, wire 2).
        onnx.push(0x42);
        push_varint(opset_body.len() as u64, &mut onnx);
        onnx.extend_from_slice(&opset_body);
        // ir_version = 10 (field 1, wire 0).
        onnx.extend_from_slice(&[0x08, 10]);
        // producer_name = "onnx-ext-test" (field 2, wire 2, len 13) -> brings weight_start to byte 30.
        onnx.extend_from_slice(&[0x12, 13]);
        onnx.extend_from_slice(b"onnx-ext-test");
        // graph (field 7, wire 2) containing 1 initializer (field 5, wire 2).
        let weights = b"OPSET_EXT_ONNX_WEIGHT_PAYLOAD!!!";
        let graph_len = 2 + weights.len() as u8;
        onnx.extend_from_slice(&[0x3A, graph_len, 0x2A, weights.len() as u8]);
        let weight_start = onnx.len() as u64;
        onnx.extend_from_slice(weights);
        let weight_end = onnx.len() as u64;
        assert_eq!(weight_start, 32);

        let mut probe_reader = TrackedReader::new(onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut probe_reader, onnx.len() as u64),
            OnnxProbeOutcome::Valid
        );
        assert!(
            !probe_reader.overlapped(weight_start, weight_end),
            "opset_import probe must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            probe_reader.read_ranges
        );

        let mut id_reader = TrackedReader::new(onnx.clone());
        let id = identify_from_reader(&mut id_reader, onnx.len() as u64, "onnx")
            .expect("onnx with unknown opset_import field should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        assert!(
            !id_reader.overlapped(weight_start, weight_end),
            "identify_from_reader must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            id_reader.read_ranges
        );
    }

    /// Verifies an opset-first ONNX model containing a balanced unknown Protobuf group
    /// (`wire_type == 3` ... `wire_type == 4`) followed by a `graph` with weights returns
    /// `OnnxProbeOutcome::Valid`, routes to `AI Models`, and reads ZERO weight bytes ([B3]).
    #[test]
    fn onnx_opset_first_with_balanced_unknown_group_returns_valid_without_reading_weights() {
        let mut onnx = Vec::new();
        // opset_import FIRST (field 8, wire 2, len 2): version = 17.
        onnx.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        // Balanced unknown group field 98: StartGroup (wire 3), inner varint + len-delim, EndGroup (wire 4).
        push_varint((98 << 3) | 3, &mut onnx);
        onnx.extend_from_slice(&[0x08, 42]); // inner field 1, wire 0
        onnx.extend_from_slice(&[0x12, 3, b'G', b'R', b'P']); // inner field 2, wire 2
        push_varint((98 << 3) | 4, &mut onnx);
        // ir_version = 10 (field 1, wire 0).
        onnx.extend_from_slice(&[0x08, 10]);
        // graph (field 7, wire 2) containing 1 initializer (field 5, wire 2).
        let weights = b"GROUP_EXT_ONNX_WEIGHT_PAYLOAD!!!";
        let graph_len = 2 + weights.len() as u8;
        onnx.extend_from_slice(&[0x3A, graph_len, 0x2A, weights.len() as u8]);
        let weight_start = onnx.len() as u64;
        onnx.extend_from_slice(weights);
        let weight_end = onnx.len() as u64;

        let mut probe_reader = TrackedReader::new(onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut probe_reader, onnx.len() as u64),
            OnnxProbeOutcome::Valid
        );
        assert!(
            !probe_reader.overlapped(weight_start, weight_end),
            "balanced-group probe must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            probe_reader.read_ranges
        );

        let mut id_reader = TrackedReader::new(onnx.clone());
        let id = identify_from_reader(&mut id_reader, onnx.len() as u64, "onnx")
            .expect("opset-first onnx with balanced unknown group should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        assert!(
            !id_reader.overlapped(weight_start, weight_end),
            "identify_from_reader must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            id_reader.read_ranges
        );

        // Stray EndGroup before any ONNX evidence must fail closed as Invalid.
        let mut stray_end_group = Vec::new();
        push_varint((98 << 3) | 4, &mut stray_end_group);
        stray_end_group.extend_from_slice(&[0x08, 10]);
        let mut stray_reader = TrackedReader::new(stray_end_group.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut stray_reader, stray_end_group.len() as u64),
            OnnxProbeOutcome::Invalid
        );

        // 17 nested unknown StartGroup/EndGroup tags inside an opset-first ONNX model hits
        // `MAX_PROTOBUF_GROUP_DEPTH` -> `BudgetExhausted`, keeps `AI Models` routing, and
        // reads ZERO weight bytes starting near byte 61 ([B3]).
        let mut deep_opset = Vec::new();
        for lvl in 0..17u64 {
            push_varint(((50 + lvl) << 3) | 3, &mut deep_opset);
        }
        for lvl in (0..17u64).rev() {
            push_varint(((50 + lvl) << 3) | 4, &mut deep_opset);
        }
        deep_opset.extend_from_slice(&[0x10, 17]); // version = 17
        let mut deep_onnx = Vec::new();
        deep_onnx.push(0x42);
        push_varint(deep_opset.len() as u64, &mut deep_onnx);
        deep_onnx.extend_from_slice(&deep_opset);
        deep_onnx.extend_from_slice(&[0x08, 10]); // ir_version = 10
        deep_onnx.extend_from_slice(&[0x3A, graph_len, 0x2A, weights.len() as u8]);
        let deep_w_start = deep_onnx.len() as u64;
        deep_onnx.extend_from_slice(weights);
        let deep_w_end = deep_onnx.len() as u64;
        let mut deep_probe = TrackedReader::new(deep_onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut deep_probe, deep_onnx.len() as u64),
            OnnxProbeOutcome::BudgetExhausted
        );
        let mut deep_id_reader = TrackedReader::new(deep_onnx.clone());
        let deep_id = identify_from_reader(&mut deep_id_reader, deep_onnx.len() as u64, "onnx")
            .expect("deeply nested group onnx should keep AI Models routing");
        assert_eq!(deep_id.bucket, "AI Models");
        assert!(!deep_id.disagreement);
        assert!(
            !deep_id_reader.overlapped(deep_w_start, deep_w_end),
            "group depth cap must never fall back to 64 KiB bulk read over weights [{deep_w_start}..{deep_w_end}): {:?}",
            deep_id_reader.read_ranges
        );
    }

    /// Verifies an ONNX model with an empty first `opset_import` (`0x42 0x00`) followed by a
    /// populated `opset_import` and `graph` weights at byte 25 returns `OnnxProbeOutcome::Valid`,
    /// routes to `AI Models`, and reads ZERO weight bytes ([B3]).
    #[test]
    fn onnx_empty_first_opset_import_returns_valid_without_reading_weights() {
        let mut onnx = Vec::new();
        // Empty first opset_import (field 8, wire 2, len 0) -> 2 bytes (0..2)
        onnx.extend_from_slice(&[0x42, 0x00]);
        // Populated second opset_import (field 8, wire 2, len 2): version = 17 -> 4 bytes (2..6)
        onnx.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        // ir_version = 10 (field 1, wire 0) -> 2 bytes (6..8)
        onnx.extend_from_slice(&[0x08, 10]);
        // producer_name = "empty-opset" (field 2, wire 2, len 11) -> 13 bytes (8..21)
        onnx.extend_from_slice(&[0x12, 11]);
        onnx.extend_from_slice(b"empty-opset");
        // graph (field 7, wire 2) containing 1 initializer (field 5, wire 2) -> header 4 bytes (21..25)
        let weights = b"EMPTY_OPSET_WEIGHT_BYTES_NO_READ";
        let graph_len = 2 + weights.len() as u8;
        onnx.extend_from_slice(&[0x3A, graph_len, 0x2A, weights.len() as u8]);
        let weight_start = onnx.len() as u64;
        onnx.extend_from_slice(weights);
        let weight_end = onnx.len() as u64;
        assert_eq!(weight_start, 25);

        let mut probe_reader = TrackedReader::new(onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut probe_reader, onnx.len() as u64),
            OnnxProbeOutcome::Valid
        );
        assert!(
            !probe_reader.overlapped(weight_start, weight_end),
            "empty-opset probe must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            probe_reader.read_ranges
        );

        let mut id_reader = TrackedReader::new(onnx.clone());
        let id = identify_from_reader(&mut id_reader, onnx.len() as u64, "onnx")
            .expect("onnx with empty first opset_import should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        assert!(
            !id_reader.overlapped(weight_start, weight_end),
            "identify_from_reader must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            id_reader.read_ranges
        );
    }

    /// Verifies a truncated graph-first ONNX model (`graph` tag `0x3A` with declared length
    /// extending past EOF, containing intact `initializer` weights inside) returns
    /// `OnnxProbeOutcome::BudgetExhausted`, keeps `AI Models` suffix routing without a 64 KiB
    /// bulk read, and reads ZERO weight bytes, while larger BMP files (>= 128 bytes) still
    /// fail with `Invalid` and classify as `Images` with `disagreement == true` ([B3]).
    #[test]
    fn truncated_graph_first_onnx_keeps_ai_models_routing_without_reading_weights() {
        let mut trunc_onnx = Vec::new();
        // ModelProto.graph FIRST (field 7, wire 2 = 0x3A) claiming 1_000_000 bytes (past EOF!).
        trunc_onnx.push(0x3A);
        push_varint(1_000_000, &mut trunc_onnx);
        // Intact GraphProto.initializer (field 5, wire 2 = 0x2A) with 32-byte weights inside.
        let weights = b"TRUNCATED_GRAPH_ONNX_WEIGHTS_32!";
        trunc_onnx.extend_from_slice(&[0x2A, weights.len() as u8]);
        let weight_start = trunc_onnx.len() as u64;
        trunc_onnx.extend_from_slice(weights);
        let weight_end = trunc_onnx.len() as u64;

        let mut probe_reader = TrackedReader::new(trunc_onnx.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut probe_reader, trunc_onnx.len() as u64),
            OnnxProbeOutcome::BudgetExhausted
        );
        assert!(
            !probe_reader.overlapped(weight_start, weight_end),
            "truncated graph probe must read zero weight bytes [{weight_start}..{weight_end}): {:?}",
            probe_reader.read_ranges
        );

        let mut id_reader = TrackedReader::new(trunc_onnx.clone());
        let id = identify_from_reader(&mut id_reader, trunc_onnx.len() as u64, "onnx")
            .expect("truncated graph-first onnx should keep AI Models routing");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        assert!(
            !id_reader.overlapped(weight_start, weight_end),
            "truncated graph-first onnx must never trigger 64 KiB fallback over weights [{weight_start}..{weight_end}): {:?}",
            id_reader.read_ranges
        );

        // Larger BMP (>= 128 bytes) and adversarial `1 x 4,791` 24-bit BMP still fail
        // `probe_onnx_model_proto` (`Invalid`) and classify as `Images` on `.safetensors`
        // (while `.onnx` preserves bounded `<= 4 B` suffix routing without reading 54 B).
        let mut big_bmp = vec![0u8; 128];
        big_bmp[0..2].copy_from_slice(b"BM");
        big_bmp[2..6].copy_from_slice(&(128u32).to_le_bytes());
        big_bmp[10..14].copy_from_slice(&(54u32).to_le_bytes());
        big_bmp[14..18].copy_from_slice(&(40u32).to_le_bytes());
        big_bmp[18..22].copy_from_slice(&(4i32).to_le_bytes());
        big_bmp[22..26].copy_from_slice(&(4i32).to_le_bytes());
        big_bmp[26..28].copy_from_slice(&(1u16).to_le_bytes());
        big_bmp[28..30].copy_from_slice(&(24u16).to_le_bytes());
        let mut big_probe = TrackedReader::new(big_bmp.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut big_probe, big_bmp.len() as u64),
            OnnxProbeOutcome::Invalid
        );
        let mut bmp_reader = TrackedReader::new(big_bmp.clone());
        let bmp_id = identify_from_reader(&mut bmp_reader, big_bmp.len() as u64, "safetensors")
            .expect("128-byte bmp detection should succeed");
        assert_eq!(bmp_id.bucket, "Images");
        assert_eq!(bmp_id.basis, "bytes");
        assert!(bmp_id.disagreement);

        let pixel_bytes = 4 * 4_791usize;
        let bmp_file_size = 54 + pixel_bytes;
        let mut crafted_bmp = vec![0u8; bmp_file_size];
        crafted_bmp[0..2].copy_from_slice(b"BM");
        crafted_bmp[2..6].copy_from_slice(&(bmp_file_size as u32).to_le_bytes());
        crafted_bmp[10..14].copy_from_slice(&(54u32).to_le_bytes());
        crafted_bmp[14..18].copy_from_slice(&(40u32).to_le_bytes());
        crafted_bmp[18..22].copy_from_slice(&(1i32).to_le_bytes());
        crafted_bmp[22..26].copy_from_slice(&(4_791i32).to_le_bytes());
        crafted_bmp[26..28].copy_from_slice(&(1u16).to_le_bytes());
        crafted_bmp[28..30].copy_from_slice(&(24u16).to_le_bytes());
        let mut crafted_probe = TrackedReader::new(crafted_bmp.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut crafted_probe, crafted_bmp.len() as u64),
            OnnxProbeOutcome::Invalid
        );
        let mut crafted_reader = TrackedReader::new(crafted_bmp.clone());
        let crafted_id =
            identify_from_reader(&mut crafted_reader, crafted_bmp.len() as u64, "safetensors")
                .expect("1x4791 bmp detection should succeed");
        assert_eq!(crafted_id.bucket, "Images");
        assert_eq!(crafted_id.detected_name.as_deref(), Some("Windows Bitmap"));
        assert_eq!(crafted_id.basis, "bytes");
        assert!(crafted_id.disagreement);
    }

    /// Verifies `detect_gguf_version_and_endianness` and Tier A detection recognize
    /// big-endian GGUF v3 (`b"GGUF\x00\x00\x00\x03"`) alongside little-endian v2/v3 ([W2-B1]).
    #[test]
    fn gguf_big_endian_v3_header_detects_as_ai_models() {
        assert_eq!(
            detect_gguf_version_and_endianness(b"GGUF\x02\x00\x00\x00"),
            Some((2, false))
        );
        assert_eq!(
            detect_gguf_version_and_endianness(b"GGUF\x03\x00\x00\x00"),
            Some((3, false))
        );
        assert_eq!(
            detect_gguf_version_and_endianness(b"GGUF\x00\x00\x00\x03"),
            Some((3, true))
        );
        assert_eq!(
            detect_gguf_version_and_endianness(b"GGUF\x00\x00\x00\x02"),
            None
        );
        assert_eq!(
            detect_gguf_version_and_endianness(b"GGUF\x01\x00\x00\x00"),
            None
        );

        let be_v3 = b"GGUF\x00\x00\x00\x03extra_payload".to_vec();
        let mut reader = TrackedReader::new(be_v3.clone());
        let id = identify_from_reader(&mut reader, be_v3.len() as u64, "")
            .expect("big-endian GGUF v3 detection should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "bytes");
        assert_eq!(id.detected_name.as_deref(), Some("GGUF Model"));
        assert!(!id.disagreement);
        assert_eq!(reader.max_read_end, 8);
    }

    /// Verifies legacy length-prefixed Arrow IPC Streams (`.arrows` and `.ipc` without the
    /// `0xFFFFFFFF` continuation marker) validate via an exact bounded read of `4 + schema_len`
    /// bytes and read ZERO batch body bytes for BOTH Arrow reference `WriteMessage` alignment
    /// (`(4 + legacy_len) % 8 == 0`, i.e. `legacy_len % 8 == 4`) and `legacy_len % 8 == 0`
    /// writers (Blocker 7 / Blocker 8).
    #[test]
    fn legacy_length_prefixed_arrow_stream_reads_only_schema_bytes() {
        let batch_body = b"LEGACY_ARROW_RECORD_BATCH_BODY_MUST_NOT_BE_READ_AT_ALL!!";

        // Test both reference-writer `legacy_len = 44` (`44 % 8 == 4`, `4 + 44 = 48` 8-byte aligned!)
        // and `legacy_len = 48` (`48 % 8 == 0`).
        for fb_len in [44usize, 48usize] {
            let mut fb = vec![0u8; fb_len];
            fb[0..4].copy_from_slice(&4u32.to_le_bytes());
            fb[4..8].copy_from_slice(&(-16i32).to_le_bytes());
            fb[8..10].copy_from_slice(&4i16.to_le_bytes());
            fb[10] = 1u8; // header_type = Schema
            fb[12..16].copy_from_slice(&24u32.to_le_bytes());
            fb[20..22].copy_from_slice(&10u16.to_le_bytes());
            fb[22..24].copy_from_slice(&16u16.to_le_bytes());
            fb[24..26].copy_from_slice(&4u16.to_le_bytes());
            fb[26..28].copy_from_slice(&6u16.to_le_bytes());
            fb[28..30].copy_from_slice(&8u16.to_le_bytes());
            fb[36..40].copy_from_slice(&(-4i32).to_le_bytes());
            fb[40..42].copy_from_slice(&4u16.to_le_bytes());
            fb[42..44].copy_from_slice(&4u16.to_le_bytes());

            let schema_end = 4 + fb.len() as u64;
            let mut stream_bytes = Vec::with_capacity(4 + fb.len() + batch_body.len());
            stream_bytes.extend_from_slice(&(fb.len() as u32).to_le_bytes());
            stream_bytes.extend_from_slice(&fb);
            stream_bytes.extend_from_slice(batch_body);
            let body_end = stream_bytes.len() as u64;

            for ext in ["arrows", "ipc"] {
                let mut reader = TrackedReader::new(stream_bytes.clone());
                let id = identify_from_reader(&mut reader, stream_bytes.len() as u64, ext)
                    .expect("legacy arrow stream detection should succeed");
                assert_eq!(id.bucket, "Tabular Data");
                assert_eq!(id.detected_name.as_deref(), Some("Apache Arrow IPC Stream"));
                assert_eq!(
                    id.detected_mime.as_deref(),
                    Some("application/vnd.apache.arrow.stream")
                );
                assert_eq!(id.basis, "bytes");
                assert!(!id.disagreement);
                assert_eq!(
                    reader.max_read_end, schema_end,
                    "legacy .{ext} (fb_len={fb_len}) must read exactly 4 + schema_meta_len bytes"
                );
                assert!(
                    !reader.overlapped(schema_end, body_end),
                    "legacy .{ext} (fb_len={fb_len}) must never read batch body bytes: {:?}",
                    reader.read_ranges
                );
            }
        }
    }

    /// Verifies `probe_onnx_model_proto` buffers weight-free `ModelProto` metadata and skips a
    /// large `graph` (1,500 initializers) in O(1) reads/seeks once `ir_version` is confirmed,
    /// while reading ZERO bytes from the graph or any weight payload.
    #[test]
    fn onnx_probe_coalesces_metadata_and_skips_large_graph_in_few_reads() {
        let mut graph_body = Vec::new();
        for _ in 0..1_500 {
            graph_body.push(0x2A); // GraphProto.initializer (field 5, wire 2)
            graph_body.push(16);
            graph_body.extend_from_slice(b"WEIGHT_16_BYTES!");
        }

        let mut onnx = Vec::new();
        // ir_version = 10
        onnx.extend_from_slice(&[0x08, 10]);
        // producer_name = "pytorch"
        onnx.extend_from_slice(&[0x12, 7]);
        onnx.extend_from_slice(b"pytorch");
        // producer_version = "2.5.0"
        onnx.extend_from_slice(&[0x1A, 5]);
        onnx.extend_from_slice(b"2.5.0");
        // graph (field 7, wire 2) with 1,500 initializers
        onnx.push(0x3A);
        push_varint(graph_body.len() as u64, &mut onnx);
        let graph_start = onnx.len() as u64;
        onnx.extend_from_slice(&graph_body);
        let graph_end = onnx.len() as u64;
        // trailing opset_import (field 8, wire 2, len 7: domain "ai.onnx"?, or version 17)
        onnx.extend_from_slice(&[0x42, 0x02, 0x10, 17]);

        let mut reader = TrackedReader::new(onnx.clone());
        let id = identify_from_reader(&mut reader, onnx.len() as u64, "onnx")
            .expect("realistic large-graph onnx detection should succeed");
        assert_eq!(id.bucket, "AI Models");
        assert_eq!(id.basis, "extension");
        assert!(!id.disagreement);
        // Fast path validates only the 1-byte leading GraphProto tag (`0x2A`) at `graph_start`,
        // then seek-skips the entire remainder `[graph_start + 1 .. graph_end)` with zero weight reads.
        assert!(
            !reader.overlapped(graph_start + 1, graph_end),
            "probe must read zero bytes past the leading graph tag [{graph_start} + 1..{graph_end}): {:?}",
            reader.read_ranges
        );
        assert!(
            reader.read_ranges.len() <= 16,
            "expected <= 16 read calls on 1,500-initializer ONNX, got {}: {:?}",
            reader.read_ranges.len(),
            reader.read_ranges
        );
    }

    /// Verifies ADR-003 ONNX probe certification rules (Blocker 3):
    /// - malformed `graph` (zero first tag) BEFORE `ir_version`/`opset_import` -> `Invalid`,
    /// - malformed `graph` (zero first tag) AFTER `ir_version` -> `Invalid`,
    /// - IR-only file (neither `opset_import` nor `graph`) -> `Invalid`,
    /// - IR + skipped valid-first-tag `graph` with NO `opset_import` -> `BudgetExhausted` (inconclusive),
    /// - IR + skipped valid-first-tag `graph` + valid `opset_import` -> `Valid` in O(1) reads/seeks.
    #[test]
    fn onnx_probe_rejects_malformed_graph_and_ir_only_and_marks_unvalidated_skipped_graph_inconclusive()
     {
        // (a) Malformed graph (zero first tag) BEFORE ir_version & opset_import -> Invalid.
        let mut bad_before = Vec::new();
        bad_before.extend_from_slice(&[0x3A, 4, 0x00, 0x11, 0x22, 0x33]); // graph starting with tag 0
        bad_before.extend_from_slice(&[0x08, 10]);
        bad_before.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        let mut r_a = TrackedReader::new(bad_before.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut r_a, bad_before.len() as u64),
            OnnxProbeOutcome::Invalid
        );

        // (b) Malformed graph (zero first tag) AFTER ir_version -> Invalid.
        let mut bad_after = Vec::new();
        bad_after.extend_from_slice(&[0x08, 10]); // valid ir_version
        bad_after.extend_from_slice(&[0x3A, 4, 0x00, 0x11, 0x22, 0x33]); // malformed graph tag 0
        bad_after.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        let mut r_b = TrackedReader::new(bad_after.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut r_b, bad_after.len() as u64),
            OnnxProbeOutcome::Invalid
        );

        // (c) IR-only file (valid ir_version, neither opset_import nor graph) -> Invalid.
        let ir_only = vec![0x08, 10];
        let mut r_c = TrackedReader::new(ir_only.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut r_c, ir_only.len() as u64),
            OnnxProbeOutcome::Invalid
        );

        // (d) IR + skipped valid-first-tag graph with NO opset_import -> BudgetExhausted (inconclusive).
        let mut ir_and_skipped_graph = Vec::new();
        ir_and_skipped_graph.extend_from_slice(&[0x08, 10]); // ir_version = 10
        let weights = b"SKIPPED_GRAPH_WEIGHTS_32_BYTES!!";
        ir_and_skipped_graph.extend_from_slice(&[
            0x3A,
            (2 + weights.len()) as u8,
            0x2A,
            weights.len() as u8,
        ]);
        let w_start = ir_and_skipped_graph.len() as u64;
        ir_and_skipped_graph.extend_from_slice(weights);
        let w_end = ir_and_skipped_graph.len() as u64;
        let mut r_d = TrackedReader::new(ir_and_skipped_graph.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut r_d, ir_and_skipped_graph.len() as u64),
            OnnxProbeOutcome::BudgetExhausted
        );
        assert!(!r_d.overlapped(w_start, w_end));
        let mut r_d_id = TrackedReader::new(ir_and_skipped_graph.clone());
        let id_d = identify_from_reader(&mut r_d_id, ir_and_skipped_graph.len() as u64, "onnx")
            .expect("inconclusive skipped-graph onnx should route to AI Models");
        assert_eq!(id_d.bucket, "AI Models");
        assert_eq!(id_d.basis, "extension");
        assert!(!r_d_id.overlapped(w_start, w_end));

        // (e) IR + skipped valid-first-tag graph + valid opset_import -> Valid in O(1) reads/seeks.
        let mut ir_graph_opset = ir_and_skipped_graph;
        ir_graph_opset.extend_from_slice(&[0x42, 0x02, 0x10, 17]);
        let mut r_e = TrackedReader::new(ir_graph_opset.clone());
        assert_eq!(
            probe_onnx_model_proto(&mut r_e, ir_graph_opset.len() as u64),
            OnnxProbeOutcome::Valid
        );
        assert!(!r_e.overlapped(w_start, w_end));
        assert!(r_e.read_ranges.len() <= 8);
    }

    /// Verifies malformed `.onnx` files never fall through to a 64 KiB bulk read over
    /// `TensorProto` payloads (`raw_data` or unpacked `int32_data` varints), truncated `.onnx`
    /// stays on `AI Models`, and real PNG/PDF files renamed `.onnx` still classify as PNG/PDF
    /// using strictly `<= 64` bytes (Blocker 4).
    #[test]
    fn malformed_onnx_never_reads_tensor_payload_while_foreign_magic_detects_within_64b() {
        // (a1) Invalid `ir_version = 999` followed by a small `TensorProto` initializer using `raw_data`.
        let mut tensor_raw = Vec::new();
        tensor_raw.extend_from_slice(&[0x08, 4]); // dims = 4
        tensor_raw.extend_from_slice(&[0x10, 1]); // data_type = FLOAT
        let raw_payload = b"SECRET_RAW_WEIGHT_DATA_16";
        tensor_raw.push(0x4A); // field 9 (raw_data), wire 2
        push_varint(raw_payload.len() as u64, &mut tensor_raw);
        let raw_rel_start = tensor_raw.len() as u64;
        tensor_raw.extend_from_slice(raw_payload);
        let raw_rel_end = tensor_raw.len() as u64;

        let mut graph_raw = Vec::new();
        graph_raw.push(0x2A); // initializer (field 5, wire 2)
        push_varint(tensor_raw.len() as u64, &mut graph_raw);
        let tensor_raw_offset_in_graph = graph_raw.len() as u64;
        graph_raw.extend_from_slice(&tensor_raw);

        let mut bad_ir_raw = Vec::new();
        bad_ir_raw.push(0x08); // ir_version tag
        push_varint(999, &mut bad_ir_raw); // invalid ir_version = 999 (offsets 0..3)
        bad_ir_raw.push(0x3A); // graph tag
        push_varint(graph_raw.len() as u64, &mut bad_ir_raw);
        let graph_raw_start = bad_ir_raw.len() as u64;
        bad_ir_raw.extend_from_slice(&graph_raw);
        let raw_abs_start = graph_raw_start + tensor_raw_offset_in_graph + raw_rel_start;
        let raw_abs_end = graph_raw_start + tensor_raw_offset_in_graph + raw_rel_end;

        let mut r_raw = TrackedReader::new(bad_ir_raw.clone());
        let id_raw = identify_from_reader(&mut r_raw, bad_ir_raw.len() as u64, "onnx")
            .expect("malformed ir_version onnx should route to AI Models");
        assert_eq!(id_raw.bucket, "AI Models");
        assert_eq!(id_raw.detected_mime.as_deref(), Some("application/x-onnx"));
        assert_eq!(id_raw.basis, "extension");
        assert!(!id_raw.disagreement);
        assert!(
            !r_raw.overlapped(raw_abs_start, raw_abs_end),
            "malformed ir_version=999 .onnx must read ZERO raw_data payload bytes [{raw_abs_start}..{raw_abs_end}): {:?}",
            r_raw.read_ranges
        );

        // (a2) Invalid `ir_version = 999` followed by a small `TensorProto` using unpacked `int32_data` varints.
        let mut tensor_i32 = Vec::new();
        tensor_i32.extend_from_slice(&[0x08, 4]); // dims = 4
        tensor_i32.extend_from_slice(&[0x10, 6]); // data_type = INT32
        let i32_rel_start = tensor_i32.len() as u64;
        for val in [11u64, 22, 33, 44] {
            tensor_i32.push(0x20); // field 4 (int32_data), wire 0 (unpacked varint)
            push_varint(val, &mut tensor_i32);
        }
        let i32_rel_end = tensor_i32.len() as u64;

        let mut graph_i32 = Vec::new();
        graph_i32.push(0x2A);
        push_varint(tensor_i32.len() as u64, &mut graph_i32);
        let tensor_i32_offset_in_graph = graph_i32.len() as u64;
        graph_i32.extend_from_slice(&tensor_i32);

        let mut bad_ir_i32 = Vec::new();
        bad_ir_i32.push(0x08);
        push_varint(999, &mut bad_ir_i32);
        bad_ir_i32.push(0x3A);
        push_varint(graph_i32.len() as u64, &mut bad_ir_i32);
        let graph_i32_start = bad_ir_i32.len() as u64;
        bad_ir_i32.extend_from_slice(&graph_i32);
        let i32_abs_start = graph_i32_start + tensor_i32_offset_in_graph + i32_rel_start;
        let i32_abs_end = graph_i32_start + tensor_i32_offset_in_graph + i32_rel_end;

        let mut r_i32 = TrackedReader::new(bad_ir_i32.clone());
        let id_i32 = identify_from_reader(&mut r_i32, bad_ir_i32.len() as u64, "onnx")
            .expect("malformed unpacked-varint onnx should route to AI Models");
        assert_eq!(id_i32.bucket, "AI Models");
        assert_eq!(id_i32.detected_mime.as_deref(), Some("application/x-onnx"));
        assert_eq!(id_i32.basis, "extension");
        assert!(
            !r_i32.overlapped(i32_abs_start, i32_abs_end),
            "malformed ir_version=999 .onnx must read ZERO unpacked int32_data payload bytes [{i32_abs_start}..{i32_abs_end}): {:?}",
            r_i32.read_ranges
        );

        // (b) Truncated `.onnx` prefixes stay on bounded AI Models suffix routing.
        for trunc in [vec![0x08], vec![0x08, 0x80], vec![0x3A, 0x80]] {
            let mut r_t = TrackedReader::new(trunc.clone());
            let id_t = identify_from_reader(&mut r_t, trunc.len() as u64, "onnx")
                .expect("truncated onnx should succeed");
            assert_eq!(id_t.bucket, "AI Models");
            assert_eq!(id_t.detected_mime.as_deref(), Some("application/x-onnx"));
            assert_eq!(id_t.basis, "extension");
            assert!(!id_t.disagreement);
        }

        // (c) Real PNG and real PDF renamed to `.onnx` classify as PNG/PDF using strictly <= 64 B.
        let mut png_bytes = vec![
            0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H',
            b'D', b'R',
        ];
        png_bytes.resize(256, 0);
        let mut r_png = TrackedReader::new(png_bytes.clone());
        let id_png = identify_from_reader(&mut r_png, png_bytes.len() as u64, "onnx")
            .expect("png renamed onnx should detect");
        assert_eq!(id_png.bucket, "Images");
        assert_eq!(id_png.basis, "bytes");
        assert!(id_png.disagreement);
        assert!(
            r_png.max_read_end <= 12,
            "PNG detection on .onnx must read <= 12 bytes, read {}",
            r_png.max_read_end
        );

        let mut pdf_bytes = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n".to_vec();
        pdf_bytes.resize(256, b' ');
        let mut r_pdf = TrackedReader::new(pdf_bytes.clone());
        let id_pdf = identify_from_reader(&mut r_pdf, pdf_bytes.len() as u64, "onnx")
            .expect("pdf renamed onnx should detect");
        assert_eq!(id_pdf.bucket, "PDF");
        assert_eq!(id_pdf.basis, "bytes");
        assert!(id_pdf.disagreement);
        assert_eq!(
            r_pdf.max_read_end, 5,
            "PDF detection on .onnx must read exact 5 bytes, read {}",
            r_pdf.max_read_end
        );

        // (d) Well-framed `.onnx` starting with an unknown fixed32 protobuf field whose
        //     tag + first value byte spell `b"MZ"` (`0x4D` = field 9 wire 5, `0x5A` = 'Z')
        //     followed immediately by a small `GraphProto` + `TensorProto` initializer within
        //     bytes `0..64` -> `Valid` / `AI Models` (`application/x-onnx`) with EXACTLY 0
        //     bytes read inside the `TensorProto` payload (Wave 4 Turn-2 Blocker 1).
        let mut mz_valid = Vec::new();
        mz_valid.extend_from_slice(&[0x4D, 0x5A, 0x00, 0x00, 0x00]); // field 9, wire 5 (fixed32)
        mz_valid.extend_from_slice(&[0x08, 10]); // ir_version = 10
        mz_valid.extend_from_slice(&[0x42, 0x02, 0x10, 17]); // opset_import version = 17
        mz_valid.push(0x3A); // graph tag
        push_varint(graph_raw.len() as u64, &mut mz_valid);
        let mz_valid_graph_start = mz_valid.len() as u64;
        mz_valid.extend_from_slice(&graph_raw);
        let mz_valid_payload_start =
            mz_valid_graph_start + tensor_raw_offset_in_graph + raw_rel_start;
        let mz_valid_payload_end = mz_valid_graph_start + tensor_raw_offset_in_graph + raw_rel_end;
        assert!(
            mz_valid_payload_end <= 64,
            "fixture TensorProto payload must lie within bytes 0..64"
        );
        let mut r_mz_valid = TrackedReader::new(mz_valid.clone());
        let id_mz_valid = identify_from_reader(&mut r_mz_valid, mz_valid.len() as u64, "onnx")
            .expect("MZ-prefixed valid onnx should succeed");
        assert_eq!(id_mz_valid.bucket, "AI Models");
        assert_eq!(
            id_mz_valid.detected_mime.as_deref(),
            Some("application/x-onnx")
        );
        assert_eq!(id_mz_valid.basis, "extension");
        assert!(!id_mz_valid.disagreement);
        assert!(
            !r_mz_valid.overlapped(mz_valid_payload_start, mz_valid_payload_end),
            "MZ-prefixed valid .onnx must read ZERO TensorProto payload bytes [{mz_valid_payload_start}..{mz_valid_payload_end}): {:?}",
            r_mz_valid.read_ranges
        );

        // (e) Invalid `.onnx` starting with `b"MZ"` (unknown fixed32 + invalid `ir_version = 999`)
        //     plus early `TensorProto` payload within bytes `0..64` -> preserves suffix routing
        //     (`AI Models`, `application/x-onnx`) with ZERO bytes read inside the payload.
        let mut mz_invalid = Vec::new();
        mz_invalid.extend_from_slice(&[0x4D, 0x5A, 0x00, 0x00, 0x00]); // field 9, wire 5 (fixed32)
        mz_invalid.push(0x08);
        push_varint(999, &mut mz_invalid); // invalid ir_version = 999
        mz_invalid.push(0x3A);
        push_varint(graph_raw.len() as u64, &mut mz_invalid);
        let mz_invalid_graph_start = mz_invalid.len() as u64;
        mz_invalid.extend_from_slice(&graph_raw);
        let mz_invalid_payload_start =
            mz_invalid_graph_start + tensor_raw_offset_in_graph + raw_rel_start;
        let mz_invalid_payload_end =
            mz_invalid_graph_start + tensor_raw_offset_in_graph + raw_rel_end;
        assert!(mz_invalid_payload_end <= 64);
        let mut r_mz_invalid = TrackedReader::new(mz_invalid.clone());
        let id_mz_invalid =
            identify_from_reader(&mut r_mz_invalid, mz_invalid.len() as u64, "onnx")
                .expect("MZ-prefixed invalid onnx should preserve suffix routing");
        assert_eq!(id_mz_invalid.bucket, "AI Models");
        assert_eq!(
            id_mz_invalid.detected_mime.as_deref(),
            Some("application/x-onnx")
        );
        assert_eq!(id_mz_invalid.basis, "extension");
        assert!(!id_mz_invalid.disagreement);
        assert!(
            !r_mz_invalid.overlapped(mz_invalid_payload_start, mz_invalid_payload_end),
            "MZ-prefixed invalid .onnx must read ZERO TensorProto payload bytes [{mz_invalid_payload_start}..{mz_invalid_payload_end}): {:?}",
            r_mz_invalid.read_ranges
        );

        // (f) Malformed `.onnx` starting with `b"\x00\x00"` followed immediately by a `GraphProto`
        //     + small `TensorProto` initializer -> preserves `AI Models` (`application/x-onnx`)
        //     suffix routing and reads ZERO bytes past byte 4 / ZERO TensorProto payload bytes
        //     (Wave 4 Turn-3).
        let mut nul_bad = Vec::new();
        nul_bad.extend_from_slice(&[0x00, 0x00]); // invalid zero tag prefix
        nul_bad.push(0x3A);
        push_varint(graph_raw.len() as u64, &mut nul_bad);
        let nul_graph_start = nul_bad.len() as u64;
        nul_bad.extend_from_slice(&graph_raw);
        let nul_payload_start = nul_graph_start + tensor_raw_offset_in_graph + raw_rel_start;
        let nul_payload_end = nul_graph_start + tensor_raw_offset_in_graph + raw_rel_end;
        let mut r_nul = TrackedReader::new(nul_bad.clone());
        let id_nul = identify_from_reader(&mut r_nul, nul_bad.len() as u64, "onnx")
            .expect("NUL-prefixed malformed onnx should preserve suffix routing");
        assert_eq!(id_nul.bucket, "AI Models");
        assert_eq!(id_nul.detected_mime.as_deref(), Some("application/x-onnx"));
        assert_eq!(id_nul.basis, "extension");
        assert!(!id_nul.disagreement);
        assert!(
            r_nul.max_read_end <= 4,
            "NUL-prefixed malformed .onnx must not read past byte 4, read {}",
            r_nul.max_read_end
        );
        assert!(
            !r_nul.overlapped(nul_payload_start, nul_payload_end),
            "NUL-prefixed malformed .onnx must read ZERO TensorProto payload bytes [{nul_payload_start}..{nul_payload_end}): {:?}",
            r_nul.read_ranges
        );

        // (g) Malformed `.onnx` starting with `b"ID3\x03"` followed immediately by a `GraphProto`
        //     + small `TensorProto` initializer -> preserves `AI Models` (`application/x-onnx`)
        //     suffix routing and reads ZERO bytes past byte 4 / ZERO TensorProto payload bytes
        //     (Wave 4 Turn-3).
        let mut id3_bad = Vec::new();
        id3_bad.extend_from_slice(b"ID3\x03");
        id3_bad.push(0x3A);
        push_varint(graph_raw.len() as u64, &mut id3_bad);
        let id3_graph_start = id3_bad.len() as u64;
        id3_bad.extend_from_slice(&graph_raw);
        let id3_payload_start = id3_graph_start + tensor_raw_offset_in_graph + raw_rel_start;
        let id3_payload_end = id3_graph_start + tensor_raw_offset_in_graph + raw_rel_end;
        let mut r_id3 = TrackedReader::new(id3_bad.clone());
        let id_id3 = identify_from_reader(&mut r_id3, id3_bad.len() as u64, "onnx")
            .expect("ID3-prefixed malformed onnx should preserve suffix routing");
        assert_eq!(id_id3.bucket, "AI Models");
        assert_eq!(id_id3.detected_mime.as_deref(), Some("application/x-onnx"));
        assert_eq!(id_id3.basis, "extension");
        assert!(!id_id3.disagreement);
        assert!(
            !r_id3.overlapped(id3_payload_start, id3_payload_end),
            "ID3-prefixed malformed .onnx must read ZERO TensorProto payload bytes [{id3_payload_start}..{id3_payload_end}): {:?}",
            r_id3.read_ranges
        );

        // (h) Malformed `.onnx` starting with `b"RIFF"` followed immediately at byte 4 by a
        //     `GraphProto` + small unpacked `TensorProto` at offset 9 -> preserves `AI Models`
        //     (`application/x-onnx`) suffix routing and reads ZERO bytes inside `[4..]` / `[9..]`
        //     (Wave 4 Turn-4).
        let mut riff_bad = Vec::new();
        riff_bad.extend_from_slice(b"RIFF"); // 0..4
        riff_bad.push(0x3A); // 4: GraphProto tag
        push_varint(graph_i32.len() as u64, &mut riff_bad); // 5: graph len
        let riff_graph_start = riff_bad.len() as u64;
        riff_bad.extend_from_slice(&graph_i32);
        let riff_payload_start = riff_graph_start + tensor_i32_offset_in_graph + i32_rel_start;
        let riff_payload_end = riff_graph_start + tensor_i32_offset_in_graph + i32_rel_end;
        assert!(
            riff_payload_start <= 12,
            "fixture unpacked TensorProto must start at or before byte 12 (starts at {riff_payload_start})"
        );
        let mut r_riff = TrackedReader::new(riff_bad.clone());
        let id_riff = identify_from_reader(&mut r_riff, riff_bad.len() as u64, "onnx")
            .expect("RIFF-prefixed malformed onnx should preserve suffix routing");
        assert_eq!(id_riff.bucket, "AI Models");
        assert_eq!(id_riff.detected_mime.as_deref(), Some("application/x-onnx"));
        assert_eq!(id_riff.basis, "extension");
        assert!(!id_riff.disagreement);
        assert!(
            !r_riff.overlapped(4, riff_bad.len() as u64),
            "RIFF-prefixed malformed .onnx must read ZERO bytes inside [4..) (including payload [{riff_payload_start}..{riff_payload_end})): {:?}",
            r_riff.read_ranges
        );

        // (i) Malformed `.onnx` starting with `b"\xFF\xFF\xFF\xFF"` + plausible `meta_len` +
        //     small `TensorProto` payload -> skips Tier A-4 Arrow continuation read, preserves
        //     `AI Models` (`application/x-onnx`) suffix routing, and reads ZERO bytes inside
        //     the `TensorProto` payload (Wave 4 Turn-4).
        let mut ffff_bad = Vec::new();
        ffff_bad.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]); // 0..4: Arrow continuation marker
        ffff_bad.extend_from_slice(&(graph_raw.len() as u32).to_le_bytes()); // 4..8: plausible meta_len
        let ffff_graph_start = ffff_bad.len() as u64;
        ffff_bad.extend_from_slice(&graph_raw);
        let ffff_payload_start = ffff_graph_start + tensor_raw_offset_in_graph + raw_rel_start;
        let ffff_payload_end = ffff_graph_start + tensor_raw_offset_in_graph + raw_rel_end;
        let mut r_ffff = TrackedReader::new(ffff_bad.clone());
        let id_ffff = identify_from_reader(&mut r_ffff, ffff_bad.len() as u64, "onnx")
            .expect("0xFFFFFFFF-prefixed malformed onnx should skip Tier A-4");
        assert_eq!(id_ffff.bucket, "AI Models");
        assert_eq!(id_ffff.detected_mime.as_deref(), Some("application/x-onnx"));
        assert_eq!(id_ffff.basis, "extension");
        assert!(!id_ffff.disagreement);
        assert!(
            !r_ffff.overlapped(ffff_payload_start, ffff_payload_end),
            "0xFFFFFFFF-prefixed malformed .onnx must read ZERO TensorProto payload bytes [{ffff_payload_start}..{ffff_payload_end}): {:?}",
            r_ffff.read_ranges
        );
    }

    #[test]
    fn transitional_detect_from_reader_never_reads_model_or_arrow_payloads() {
        let make_report = |ext: &str| {
            let mut report = InspectReport::default();
            report.format.extension = ext.to_owned();
            report
        };

        // Shared small TensorProto initializer (`raw_data` 16 B) wrapped in a `GraphProto`.
        let mut tensor_raw = Vec::new();
        tensor_raw.extend_from_slice(&[0x10, 0x01]); // data_type = FLOAT
        tensor_raw.extend_from_slice(&[0x4A, 0x10]); // raw_data (field 9, wire 2), len = 16
        let raw_rel_start = tensor_raw.len() as u64;
        tensor_raw.extend_from_slice(&[0xABu8; 16]);
        let raw_rel_end = tensor_raw.len() as u64;

        let mut graph_raw = Vec::new();
        graph_raw.push(0x2A); // GraphProto.initializer (field 5, wire 2)
        push_varint(tensor_raw.len() as u64, &mut graph_raw);
        let tensor_off_in_graph = graph_raw.len() as u64;
        graph_raw.extend_from_slice(&tensor_raw);

        // 1. Well-formed `.onnx` with small `TensorProto` near byte 20 -> `AI Models`, 0 weight bytes.
        let mut valid_onnx = Vec::new();
        valid_onnx.extend_from_slice(&[0x08, 0x09]); // ir_version = 9
        valid_onnx.extend_from_slice(&[0x42, 0x02, 0x10, 0x11]); // opset_import { version: 17 }
        valid_onnx.push(0x3A); // graph
        push_varint(graph_raw.len() as u64, &mut valid_onnx);
        let valid_graph_start = valid_onnx.len() as u64;
        valid_onnx.extend_from_slice(&graph_raw);
        let valid_p_start = valid_graph_start + tensor_off_in_graph + raw_rel_start;
        let valid_p_end = valid_graph_start + tensor_off_in_graph + raw_rel_end;
        assert!(
            valid_p_start <= 20,
            "fixture payload should sit near byte 20 (got {valid_p_start})"
        );
        let mut r_valid = TrackedReader::new(valid_onnx.clone());
        let mut rep_valid = make_report("onnx");
        detect_from_reader(&mut r_valid, valid_onnx.len() as u64, &mut rep_valid)
            .expect("valid onnx transitional detect");
        assert_eq!(rep_valid.format.bucket, "AI Models");
        assert_eq!(
            rep_valid.format.detected_mime.as_deref(),
            Some("application/x-onnx")
        );
        assert_eq!(rep_valid.format.basis, "extension");
        assert!(!rep_valid.format.disagreement);
        assert!(
            !r_valid.overlapped(valid_p_start, valid_p_end),
            "transitional valid .onnx must read ZERO payload bytes [{valid_p_start}..{valid_p_end}): {:?}",
            r_valid.read_ranges
        );

        // 2. Malformed `.onnx` cases (`ir_version = 999`, `RIFF` + graph, `\x00\x00` + graph,
        //    `0xFFFFFFFF` + plausible `meta_len` + graph) -> all keep `AI Models` with 0 payload bytes.
        let malformed_prefixes: &[(&str, Vec<u8>)] = &[
            ("ir_version=999", {
                let mut v = vec![0x08];
                push_varint(999, &mut v);
                v.push(0x3A);
                push_varint(graph_raw.len() as u64, &mut v);
                v
            }),
            ("RIFF+graph", {
                let mut v = b"RIFF".to_vec();
                v.push(0x3A);
                push_varint(graph_raw.len() as u64, &mut v);
                v
            }),
            ("NUL+graph", {
                let mut v = vec![0x00, 0x00, 0x3A];
                push_varint(graph_raw.len() as u64, &mut v);
                v
            }),
            ("0xFFFFFFFF+meta_len", {
                let mut v = vec![0xFF, 0xFF, 0xFF, 0xFF];
                v.extend_from_slice(&(graph_raw.len() as u32).to_le_bytes());
                v
            }),
        ];
        for (label, prefix_bytes) in malformed_prefixes {
            let mut bytes = prefix_bytes.clone();
            let graph_start = bytes.len() as u64;
            bytes.extend_from_slice(&graph_raw);
            let p_start = graph_start + tensor_off_in_graph + raw_rel_start;
            let p_end = graph_start + tensor_off_in_graph + raw_rel_end;
            let mut reader = TrackedReader::new(bytes.clone());
            let mut rep = make_report("onnx");
            detect_from_reader(&mut reader, bytes.len() as u64, &mut rep)
                .expect("malformed onnx transitional detect");
            assert_eq!(rep.format.bucket, "AI Models", "case {label}");
            assert_eq!(
                rep.format.detected_mime.as_deref(),
                Some("application/x-onnx"),
                "case {label}"
            );
            assert_eq!(rep.format.basis, "extension", "case {label}");
            assert!(!rep.format.disagreement, "case {label}");
            assert!(
                !reader.overlapped(p_start, p_end),
                "transitional malformed .onnx ({label}) must read ZERO payload bytes [{p_start}..{p_end}): {:?}",
                reader.read_ranges
            );
        }

        // 3. Tiny `.safetensors` (header + tensor payload) -> `AI Models`, 0 tensor bytes read.
        let st_header = br#"{"w":{"dtype":"F16","shape":[8],"data_offsets":[0,16]}}"#;
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(st_header.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(st_header);
        let st_payload_start = st_bytes.len() as u64;
        st_bytes.extend_from_slice(&[0xCDu8; 16]);
        let st_payload_end = st_bytes.len() as u64;
        let mut r_st = TrackedReader::new(st_bytes.clone());
        let mut rep_st = make_report("safetensors");
        detect_from_reader(&mut r_st, st_bytes.len() as u64, &mut rep_st)
            .expect("safetensors transitional detect");
        assert_eq!(rep_st.format.bucket, "AI Models");
        assert_eq!(
            rep_st.format.detected_mime.as_deref(),
            Some("application/x-safetensors")
        );
        assert_eq!(rep_st.format.basis, "extension");
        assert!(!rep_st.format.disagreement);
        assert!(
            r_st.max_read_end <= 9 && !r_st.overlapped(st_payload_start, st_payload_end),
            "transitional .safetensors must stop at byte 9 and read ZERO payload bytes: max_read_end={}, ranges={:?}",
            r_st.max_read_end,
            r_st.read_ranges
        );

        // 4. Legacy length-prefixed `.arrows` stream (schema + batch body) -> `Tabular Data`,
        //    0 batch body bytes read.
        let (framed_stream, framed_schema_end) = arrow_stream_with_trailing_body(b"");
        let mut schema_msg = framed_stream[8..framed_schema_end as usize].to_vec();
        while (4 + schema_msg.len()) % 8 != 0 {
            schema_msg.push(0);
        }
        let mut legacy_stream = Vec::new();
        legacy_stream.extend_from_slice(&(schema_msg.len() as u32).to_le_bytes());
        legacy_stream.extend_from_slice(&schema_msg);
        let batch_start = legacy_stream.len() as u64;
        legacy_stream.extend_from_slice(&[0xEFu8; 64]);
        let batch_end = legacy_stream.len() as u64;
        let mut r_arrows = TrackedReader::new(legacy_stream.clone());
        let mut rep_arrows = make_report("arrows");
        detect_from_reader(&mut r_arrows, legacy_stream.len() as u64, &mut rep_arrows)
            .expect("legacy arrows transitional detect");
        assert_eq!(rep_arrows.format.bucket, "Tabular Data");
        assert_eq!(
            rep_arrows.format.detected_mime.as_deref(),
            Some("application/vnd.apache.arrow.stream")
        );
        assert_eq!(rep_arrows.format.basis, "bytes");
        assert!(!rep_arrows.format.disagreement);
        assert!(
            !r_arrows.overlapped(batch_start, batch_end),
            "transitional legacy .arrows must read ZERO batch bytes [{batch_start}..{batch_end}): {:?}",
            r_arrows.read_ranges
        );
    }

    /// Verifies that malformed Arrow/Feather files (corrupt `0xFFFFFFFF` Schema or corrupt
    /// legacy length-prefixed Schema followed immediately by a `RecordBatch` body) NEVER fall
    /// through to the generic 64 KiB read on BOTH `identify_from_reader` and `detect_from_reader`,
    /// while genuine renamed foreign binaries (`PAR1`, `GGUF`) still detect accurately
    /// (Wave 4 Turn-6).
    #[test]
    fn malformed_arrow_stream_and_file_never_read_record_batch_body() {
        let make_report = |ext: &str| {
            let mut report = InspectReport::default();
            report.format.extension = ext.to_owned();
            report
        };

        // 1. `.arrows` and `.ipc` with `0xFFFFFFFF` + valid `meta_len` + corrupt Schema +
        //    intact `RecordBatch` body immediately following -> 0 bytes read inside batch body.
        let corrupt_schema = vec![0xDEu8; 32]; // invalid FlatBuffers Schema message
        let mut framed_corrupt = Vec::new();
        framed_corrupt.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        framed_corrupt.extend_from_slice(&(corrupt_schema.len() as u32).to_le_bytes());
        framed_corrupt.extend_from_slice(&corrupt_schema);
        let framed_batch_start = framed_corrupt.len() as u64;
        framed_corrupt.extend_from_slice(&[0xBEu8; 128]);
        let framed_batch_end = framed_corrupt.len() as u64;

        for ext in ["arrows", "ipc"] {
            let mut r_id = TrackedReader::new(framed_corrupt.clone());
            let id = identify_from_reader(&mut r_id, framed_corrupt.len() as u64, ext)
                .expect("corrupt framed arrow stream identify");
            assert_eq!(id.bucket, "Tabular Data", "ext={ext}");
            assert_eq!(
                id.detected_mime.as_deref(),
                Some("application/vnd.apache.arrow.stream"),
                "ext={ext}"
            );
            assert_eq!(id.basis, "extension", "ext={ext}");
            assert!(!id.disagreement, "ext={ext}");
            assert!(
                !r_id.overlapped(framed_batch_start, framed_batch_end),
                "identify_from_reader(.{ext}) read RecordBatch body [{framed_batch_start}..{framed_batch_end}): {:?}",
                r_id.read_ranges
            );

            let mut r_det = TrackedReader::new(framed_corrupt.clone());
            let mut rep = make_report(ext);
            detect_from_reader(&mut r_det, framed_corrupt.len() as u64, &mut rep)
                .expect("corrupt framed arrow stream detect_from_reader");
            assert_eq!(rep.format.bucket, "Tabular Data", "ext={ext}");
            assert_eq!(
                rep.format.detected_mime.as_deref(),
                Some("application/vnd.apache.arrow.stream"),
                "ext={ext}"
            );
            assert_eq!(rep.format.basis, "extension", "ext={ext}");
            assert!(!rep.format.disagreement, "ext={ext}");
            assert!(
                !r_det.overlapped(framed_batch_start, framed_batch_end),
                "detect_from_reader(.{ext}) read RecordBatch body [{framed_batch_start}..{framed_batch_end}): {:?}",
                r_det.read_ranges
            );
        }

        // 2. `.arrows` with plausible legacy length prefix + corrupt Schema + intact `RecordBatch`
        //    body -> 0 bytes read inside batch body on BOTH entry points.
        let mut legacy_corrupt = Vec::new();
        let legacy_schema_len = 28u32; // (4 + 28) % 8 == 0
        legacy_corrupt.extend_from_slice(&legacy_schema_len.to_le_bytes());
        legacy_corrupt.extend_from_slice(&vec![0xCDu8; legacy_schema_len as usize]);
        let legacy_batch_start = legacy_corrupt.len() as u64;
        legacy_corrupt.extend_from_slice(&[0xEFu8; 128]);
        let legacy_batch_end = legacy_corrupt.len() as u64;

        let mut r_leg_id = TrackedReader::new(legacy_corrupt.clone());
        let leg_id = identify_from_reader(&mut r_leg_id, legacy_corrupt.len() as u64, "arrows")
            .expect("corrupt legacy arrow stream identify");
        assert_eq!(leg_id.bucket, "Tabular Data");
        assert_eq!(
            leg_id.detected_mime.as_deref(),
            Some("application/vnd.apache.arrow.stream")
        );
        assert_eq!(leg_id.basis, "extension");
        assert!(
            !r_leg_id.overlapped(legacy_batch_start, legacy_batch_end),
            "identify_from_reader(legacy .arrows) read RecordBatch body [{legacy_batch_start}..{legacy_batch_end}): {:?}",
            r_leg_id.read_ranges
        );

        let mut r_leg_det = TrackedReader::new(legacy_corrupt.clone());
        let mut leg_rep = make_report("arrows");
        detect_from_reader(&mut r_leg_det, legacy_corrupt.len() as u64, &mut leg_rep)
            .expect("corrupt legacy arrow stream detect_from_reader");
        assert_eq!(leg_rep.format.bucket, "Tabular Data");
        assert_eq!(
            leg_rep.format.detected_mime.as_deref(),
            Some("application/vnd.apache.arrow.stream")
        );
        assert_eq!(leg_rep.format.basis, "extension");
        assert!(
            !r_leg_det.overlapped(legacy_batch_start, legacy_batch_end),
            "detect_from_reader(legacy .arrows) read RecordBatch body [{legacy_batch_start}..{legacy_batch_end}): {:?}",
            r_leg_det.read_ranges
        );

        // 3. Malformed `.arrow` (`ARROW1XX` bad padding + body) -> bounded suffix identity,
        //    reads at most 8 bytes and ZERO batch body bytes.
        let mut bad_arrow_file = b"ARROW1XX".to_vec();
        bad_arrow_file.extend_from_slice(&[0xAAu8; 128]);
        let mut r_bad_file = TrackedReader::new(bad_arrow_file.clone());
        let bad_file_id =
            identify_from_reader(&mut r_bad_file, bad_arrow_file.len() as u64, "arrow")
                .expect("malformed .arrow identify");
        assert_eq!(bad_file_id.bucket, "Tabular Data");
        assert_eq!(
            bad_file_id.detected_mime.as_deref(),
            Some("application/vnd.apache.arrow.file")
        );
        assert_eq!(bad_file_id.basis, "extension");
        assert!(
            !r_bad_file.overlapped(8, bad_arrow_file.len() as u64),
            "malformed .arrow must not read past byte 8: {:?}",
            r_bad_file.read_ranges
        );

        // 4. Genuine foreign binaries renamed `.arrow` still classify accurately:
        //    `PAR1` -> Apache Parquet (4 bytes read), `GGUF` -> AI Models (8 bytes read).
        let mut parq = b"PAR1".to_vec();
        parq.extend_from_slice(&[0u8; 64]);
        let mut r_parq = TrackedReader::new(parq.clone());
        let id_parq = identify_from_reader(&mut r_parq, parq.len() as u64, "arrow")
            .expect("PAR1 renamed .arrow");
        assert_eq!(
            id_parq.detected_mime.as_deref(),
            Some("application/vnd.apache.parquet")
        );
        assert_eq!(id_parq.basis, "bytes");
        assert_eq!(r_parq.max_read_end, 4);

        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&[0u8; 64]);
        let mut r_gguf = TrackedReader::new(gguf.clone());
        let id_gguf = identify_from_reader(&mut r_gguf, gguf.len() as u64, "arrow")
            .expect("GGUF renamed .arrow");
        assert_eq!(id_gguf.bucket, "AI Models");
        assert_eq!(id_gguf.basis, "bytes");
        assert!(id_gguf.disagreement);
        assert_eq!(r_gguf.max_read_end, 8);
    }

    /// Verifies that a valid modern `0xFFFFFFFF` Arrow IPC Stream disguised with an `.onnx`
    /// extension classifies byte-first as `Tabular Data` (`application/vnd.apache.arrow.stream`)
    /// with `disagreement == true` and reads ZERO record-batch body bytes across both
    /// `identify_from_reader` and `detect_from_reader`.
    ///
    /// Accepts no parameters. Panics if `.onnx` suppresses Tier A-4 Arrow continuation detection,
    /// omits `disagreement`, or reads any batch payload byte.
    #[test]
    fn modern_arrow_ipc_stream_named_onnx_detects_as_tabular_with_zero_batch_reads() {
        let body = vec![0xEEu8; 256];
        let (stream_bytes, schema_end) = arrow_stream_with_trailing_body(&body);
        let batch_end = stream_bytes.len() as u64;
        assert!(batch_end > schema_end);

        let mut r_id = TrackedReader::new(stream_bytes.clone());
        let id = identify_from_reader(&mut r_id, stream_bytes.len() as u64, "onnx")
            .expect("Arrow IPC stream named .onnx identify");
        assert_eq!(id.bucket, "Tabular Data");
        assert_eq!(
            id.detected_mime.as_deref(),
            Some("application/vnd.apache.arrow.stream")
        );
        assert_eq!(id.basis, "bytes");
        assert!(
            id.disagreement,
            "Arrow stream named .onnx must flag extension mismatch"
        );
        assert!(
            !r_id.overlapped(schema_end, batch_end),
            "identify_from_reader(disguised.onnx) read batch body [{schema_end}..{batch_end}): {:?}",
            r_id.read_ranges
        );

        let mut r_det = TrackedReader::new(stream_bytes.clone());
        let mut rep = InspectReport::default();
        rep.format.extension = "onnx".to_owned();
        detect_from_reader(&mut r_det, stream_bytes.len() as u64, &mut rep)
            .expect("Arrow IPC stream named .onnx detect_from_reader");
        assert_eq!(rep.format.bucket, "Tabular Data");
        assert_eq!(
            rep.format.detected_mime.as_deref(),
            Some("application/vnd.apache.arrow.stream")
        );
        assert_eq!(rep.format.basis, "bytes");
        assert!(rep.format.disagreement);
        assert!(
            !r_det.overlapped(schema_end, batch_end),
            "detect_from_reader(disguised.onnx) read batch body [{schema_end}..{batch_end}): {:?}",
            r_det.read_ranges
        );
    }

    /// Verifies failed `0xFFFFFFFF` modern Arrow continuation candidates (extensionless, `.bin`,
    /// and `.onnx`) NEVER fall through to a 64 KiB `FileFormat::from_bytes` read across trailing
    /// payload bytes on either `identify_from_reader` or `detect_from_reader`.
    ///
    /// Accepts no parameters. Tests both corrupt schema metadata + trailing payload and
    /// oversized/zero `meta_len` + trailing payload. Panics if any trailing payload byte is read.
    #[test]
    fn failed_arrow_continuation_candidates_never_fall_through_to_64k_payload_read() {
        // Case 1: `0xFFFFFFFF` + valid `meta_len = 32` + valid root uoffset `12` + corrupt
        // FlatBuffer schema bytes + 100 KiB trailing batch payload.
        let mut corrupt_schema = vec![0u8; 32];
        corrupt_schema[0..4].copy_from_slice(&12u32.to_le_bytes()); // plausible root_uoff
        corrupt_schema[4..32].fill(0xDE); // corrupt body
        let mut with_corrupt_schema = Vec::new();
        with_corrupt_schema.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
        with_corrupt_schema.extend_from_slice(&(corrupt_schema.len() as u32).to_le_bytes());
        with_corrupt_schema.extend_from_slice(&corrupt_schema);
        let corrupt_payload_start = with_corrupt_schema.len() as u64; // 40
        with_corrupt_schema.resize(with_corrupt_schema.len() + 100 * 1024, 0xAB);
        let corrupt_payload_end = with_corrupt_schema.len() as u64;

        // Case 2: `0xFFFFFFFF` + `meta_len = 0` (EOS-only / invalid header) + 100 KiB trailing payload.
        let mut zero_meta = Vec::new();
        zero_meta.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0]);
        let zero_payload_start = zero_meta.len() as u64; // 8
        zero_meta.resize(zero_meta.len() + 100 * 1024, 0xCD);
        let zero_payload_end = zero_meta.len() as u64;

        for (label, bytes, p_start, p_end) in [
            (
                "corrupt_schema",
                &with_corrupt_schema,
                corrupt_payload_start,
                corrupt_payload_end,
            ),
            (
                "zero_meta",
                &zero_meta,
                zero_payload_start,
                zero_payload_end,
            ),
        ] {
            for ext in ["", "bin", "onnx"] {
                let mut r_id = TrackedReader::new(bytes.clone());
                let _id = identify_from_reader(&mut r_id, bytes.len() as u64, ext)
                    .expect("failed continuation identify");
                assert!(
                    !r_id.overlapped(p_start, p_end),
                    "identify_from_reader({label}, ext={ext:?}) read trailing payload [{p_start}..{p_end}): max_read_end={}, ranges={:?}",
                    r_id.max_read_end,
                    r_id.read_ranges
                );

                let mut r_det = TrackedReader::new(bytes.clone());
                let mut rep = InspectReport::default();
                rep.format.extension = ext.to_owned();
                detect_from_reader(&mut r_det, bytes.len() as u64, &mut rep)
                    .expect("failed continuation detect_from_reader");
                assert!(
                    !r_det.overlapped(p_start, p_end),
                    "detect_from_reader({label}, ext={ext:?}) read trailing payload [{p_start}..{p_end}): max_read_end={}, ranges={:?}",
                    r_det.max_read_end,
                    r_det.read_ranges
                );
            }
        }
    }
}
