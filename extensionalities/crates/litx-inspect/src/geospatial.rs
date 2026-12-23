//! Module: glassbox-inspect bounded geospatial metadata readers.
//! File: geospatial.rs.
//! Responsibility: Inspect Shapefile (.shp), GeoJSON (.geojson), KML/GPX/GML XML,
//! GeoPackage (.gpkg/.gpkx), and zipped geospatial containers (.kmz/.shz) without
//! extracting payload coordinates or geometry prose, enforcing fixed read and seek caps.

use crate::metadata::{add_count, add_diagnostic, add_provenance, add_schema, mark_partial};
use crate::reports::{
    Completeness, DiagnosticSeverity, DiagnosticStage, DocumentMetadata, EncryptionStatus,
    FactSource, GeoMetadataSignals, NativeUnit, OperationStatus, RasterDimensions, SchemaKind,
    SupportStatus,
};
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::BTreeSet;
use std::io::{Cursor, Read, Seek, SeekFrom};

/// Maximum bytes read when scanning XML- or JSON-based geospatial formats (16 MiB).
const MAX_GEO_TEXT_BYTES: usize = 16 << 20;
/// Maximum XML events processed during bounded KML/GPX/GML inspection.
const MAX_GEO_XML_EVENTS: usize = 200_000;
/// Maximum unique XML element/schema names retained in `structure.names`.
const MAX_GEO_SCHEMA_NAMES: usize = 512;
/// Maximum record headers hopped during seek-only Shapefile `.shp` counting.
const MAX_SHP_RECORD_SEEKS: usize = 4_096;
/// Fixed ESRI Shapefile main-file header length in bytes.
const SHP_HEADER_BYTES: usize = 100;
/// ESRI Shapefile big-endian magic file code (`0x0000270A` = 9994).
const SHP_FILE_CODE: i32 = 9994;
/// Maximum GeoJSON key depth tracked during bounded inspection.
const MAX_GEOJSON_DEPTH: usize = 64;

/// Maps an ESRI Shapefile 32-bit shape type code to its canonical specification name.
fn shapefile_shape_type_name(code: i32) -> Option<&'static str> {
    match code {
        0 => Some("NullShape"),
        1 => Some("Point"),
        3 => Some("PolyLine"),
        5 => Some("Polygon"),
        8 => Some("MultiPoint"),
        11 => Some("PointZ"),
        13 => Some("PolyLineZ"),
        15 => Some("PolygonZ"),
        18 => Some("MultiPointZ"),
        21 => Some("PointM"),
        23 => Some("PolyLineM"),
        25 => Some("PolygonM"),
        28 => Some("MultiPointM"),
        31 => Some("MultiPatch"),
        _ => None,
    }
}

/// Sets confirmed geospatial format identity while preserving the literal filename suffix.
fn identify_geospatial(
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
    metadata.format.bucket = "Geospatial".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = detector.to_owned();
}

/// Inspects an ESRI Shapefile (`.shp`) via its 100-byte header and bounded seek-only record scan.
///
/// Never reads vertex coordinate payloads. Validates the big-endian file code (`9994`),
/// declared 16-bit word file length, little-endian version (`1000`), and shape type code,
/// then hops 8-byte record headers up to [`MAX_SHP_RECORD_SEEKS`] to count records.
pub(crate) fn inspect_shapefile_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    if file_len < SHP_HEADER_BYTES as u64 {
        return Err("Shapefile header shorter than 100 bytes".into());
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; SHP_HEADER_BYTES];
    reader.read_exact(&mut header)?;

    let file_code = i32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    if file_code != SHP_FILE_CODE {
        return Err("invalid ESRI Shapefile file code".into());
    }
    let declared_words = i32::from_be_bytes([header[24], header[25], header[26], header[27]]);
    if declared_words < 50 {
        return Err("invalid ESRI Shapefile declared length".into());
    }
    let version = i32::from_le_bytes([header[28], header[29], header[30], header[31]]);
    if version != 1000 {
        return Err("unsupported ESRI Shapefile version".into());
    }
    let shape_code = i32::from_le_bytes([header[32], header[33], header[34], header[35]]);
    let shape_name = shapefile_shape_type_name(shape_code)
        .ok_or("unrecognized ESRI Shapefile shape type code")?;
    let bbox = parse_shp_bbox(&header);

    identify_geospatial(
        metadata,
        "shp",
        "application/x-esri-shape",
        "ESRI Shapefile",
        "shapefile-header",
    );
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    add_schema(
        metadata,
        SchemaKind::Document,
        format!("shape_type:{shape_name}"),
        FactSource::NativeStructure,
    );
    let geo = metadata.geospatial.get_or_insert_with(Default::default);
    geo.shape_type = Some(shape_name.to_owned());
    if bbox.is_some() {
        geo.bbox = bbox;
    }

    let declared_bytes = (declared_words as u64).saturating_mul(2);
    let scan_end = declared_bytes.min(file_len);
    let mut offset = SHP_HEADER_BYTES as u64;
    let mut records = 0u64;
    let mut truncated = declared_bytes > file_len;

    while offset + 8 <= scan_end {
        if records as usize >= MAX_SHP_RECORD_SEEKS {
            truncated = true;
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                "metadata_cap_exceeded",
                format!("Shapefile record-header scan capped at {MAX_SHP_RECORD_SEEKS} seeks"),
                None,
            );
            mark_partial(metadata);
            break;
        }
        reader.seek(SeekFrom::Start(offset))?;
        let mut rec_hdr = [0u8; 8];
        if reader.read_exact(&mut rec_hdr).is_err() {
            truncated = true;
            break;
        }
        let content_words = i32::from_be_bytes([rec_hdr[4], rec_hdr[5], rec_hdr[6], rec_hdr[7]]);
        if content_words < 0 {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                "shapefile_record_malformed",
                "negative Shapefile record length encountered during header scan",
                Some(records + 1),
            );
            truncated = true;
            mark_partial(metadata);
            break;
        }
        let next = offset
            .saturating_add(8)
            .saturating_add((content_words as u64).saturating_mul(2));
        if next > scan_end {
            truncated = true;
            mark_partial(metadata);
            break;
        }
        records += 1;
        offset = next;
    }

    add_count(
        metadata,
        NativeUnit::Record,
        Some(records),
        FactSource::NativeStructure,
        if truncated {
            Completeness::Partial
        } else {
            Completeness::Exact
        },
    );
    add_provenance(
        metadata,
        "shapefile-header",
        "header-and-record-seeks",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Inspects a GeoJSON (`.geojson`) file boundedly without emitting coordinate or property values.
pub(crate) fn inspect_geojson_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_GEO_TEXT_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_GEO_TEXT_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_GEO_TEXT_BYTES;
    if capped {
        buf.truncate(MAX_GEO_TEXT_BYTES);
    }

    identify_geospatial(
        metadata,
        "geojson",
        "application/geo+json",
        "GeoJSON",
        "geojson-structure",
    );
    metadata.extraction_support = SupportStatus::IdentificationOnly;

    if capped {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "GeoJSON structural inspection capped at 16 MiB",
            None,
        );
        mark_partial(metadata);
        add_provenance(
            metadata,
            "geojson-structure",
            "bounded-prefix",
            FactSource::ByteScan,
        );
        return Ok(());
    }

    let value: serde_json::Value =
        serde_json::from_slice(&buf).map_err(|_| "invalid GeoJSON JSON payload")?;
    let Some(obj) = value.as_object() else {
        return Err("GeoJSON root must be a JSON object".into());
    };
    let root_type = obj
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or("GeoJSON root object missing string `type` member")?;
    let valid_root = matches!(
        root_type,
        "FeatureCollection"
            | "Feature"
            | "Point"
            | "MultiPoint"
            | "LineString"
            | "MultiLineString"
            | "Polygon"
            | "MultiPolygon"
            | "GeometryCollection"
    );
    if !valid_root {
        return Err("unrecognized GeoJSON root `type` value".into());
    }

    add_schema(
        metadata,
        SchemaKind::Document,
        format!("geojson:{root_type}"),
        FactSource::NativeStructure,
    );

    let mut prop_keys = BTreeSet::new();
    let mut feature_count: Option<u64> = None;
    match root_type {
        "FeatureCollection" => {
            if let Some(features) = obj.get("features").and_then(|v| v.as_array()) {
                feature_count = Some(features.len() as u64);
                for feature in features.iter().take(4_096) {
                    collect_geojson_feature_keys(feature, &mut prop_keys, 0);
                }
            }
        }
        "Feature" => {
            feature_count = Some(1);
            collect_geojson_feature_keys(&value, &mut prop_keys, 0);
        }
        _ => {
            feature_count = Some(1);
        }
    }

    if let Some(count) = feature_count {
        add_count(
            metadata,
            NativeUnit::Record,
            Some(count),
            FactSource::NativeStructure,
            Completeness::Exact,
        );
    }
    for key in prop_keys.into_iter().take(MAX_GEO_SCHEMA_NAMES) {
        add_schema(
            metadata,
            SchemaKind::Column,
            key,
            FactSource::NativeStructure,
        );
    }
    add_provenance(
        metadata,
        "geojson-structure",
        "json-schema-scan",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Collects feature property key names (never values) from one GeoJSON Feature object.
fn collect_geojson_feature_keys(
    feature: &serde_json::Value,
    keys: &mut BTreeSet<String>,
    depth: usize,
) {
    if depth >= MAX_GEOJSON_DEPTH || keys.len() >= MAX_GEO_SCHEMA_NAMES {
        return;
    }
    if let Some(props) = feature.get("properties").and_then(|v| v.as_object()) {
        for key in props.keys() {
            if keys.len() >= MAX_GEO_SCHEMA_NAMES {
                break;
            }
            keys.insert(key.clone());
        }
    }
}

/// Inspects XML-based geospatial formats (KML, GPX, GML) via bounded streaming XML parsing.
///
/// Counts spatial features (`Placemark`, `trk`, `wpt`, `rte`, `featureMember`, `member`)
/// and records element names without reading or publishing coordinate or text payloads.
pub(crate) fn inspect_geo_xml_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    kind: &str,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    reader.seek(SeekFrom::Start(0))?;
    let cap = (file_len as usize).min(MAX_GEO_TEXT_BYTES);
    let mut buf = Vec::with_capacity(cap.min(64 * 1024));
    reader
        .take((MAX_GEO_TEXT_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    let capped = buf.len() > MAX_GEO_TEXT_BYTES;
    if capped {
        buf.truncate(MAX_GEO_TEXT_BYTES);
    }

    let (canonical_ext, mime, display_name) = match kind {
        "kml" => (
            "kml",
            "application/vnd.google-earth.kml+xml",
            "Keyhole Markup Language",
        ),
        "gpx" => ("gpx", "application/gpx+xml", "GPS Exchange Format"),
        _ => ("gml", "application/gml+xml", "Geography Markup Language"),
    };

    let mut xml = Reader::from_reader(buf.as_slice());
    xml.config_mut().trim_text(true);
    let mut event_buf = Vec::new();
    let mut events = 0usize;
    let mut elements = 0u64;
    let mut features = 0u64;
    let mut root_name: Option<String> = None;
    let mut names = BTreeSet::new();
    let mut hit_cap = capped;

    loop {
        match xml.read_event_into(&mut event_buf) {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                events += 1;
                elements += 1;
                let local = e.local_name().as_ref().to_owned();
                if root_name.is_none() {
                    root_name = Some(local.clone());
                }
                if names.len() < MAX_GEO_SCHEMA_NAMES {
                    names.insert(local.clone());
                }
                match canonical_ext {
                    "kml"
                        if matches!(
                            local.as_str(),
                            "Placemark" | "NetworkLink" | "GroundOverlay"
                        ) =>
                    {
                        features += 1;
                    }
                    "gpx" if matches!(local.as_str(), "wpt" | "trk" | "rte") => {
                        features += 1;
                    }
                    "gml"
                        if matches!(
                            local.as_str(),
                            "featureMember" | "featureMembers" | "member"
                        ) =>
                    {
                        features += 1;
                    }
                    _ => {}
                }
                if events >= MAX_GEO_XML_EVENTS {
                    hit_cap = true;
                    break;
                }
            }
            Ok(Event::Eof) => break,
            Ok(_) => {
                events += 1;
                if events >= MAX_GEO_XML_EVENTS {
                    hit_cap = true;
                    break;
                }
            }
            Err(_) if capped => {
                hit_cap = true;
                break;
            }
            Err(_) => return Err("malformed geospatial XML document".into()),
        }
        event_buf.clear();
    }

    if root_name.is_none() {
        return Err("empty geospatial XML document".into());
    }

    identify_geospatial(
        metadata,
        canonical_ext,
        mime,
        display_name,
        "geo-xml-stream",
    );
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    if let Some(root) = root_name {
        add_schema(
            metadata,
            SchemaKind::Document,
            format!("root:{root}"),
            FactSource::NativeStructure,
        );
    }
    for name in names {
        add_schema(
            metadata,
            SchemaKind::XmlPath,
            name,
            FactSource::NativeStructure,
        );
    }
    let completeness = if hit_cap {
        add_diagnostic(
            metadata,
            DiagnosticStage::Metadata,
            DiagnosticSeverity::Warning,
            "metadata_cap_exceeded",
            "geospatial XML inspection reached bounded scan cap",
            None,
        );
        mark_partial(metadata);
        Completeness::Partial
    } else {
        Completeness::Exact
    };
    add_count(
        metadata,
        NativeUnit::XmlElement,
        Some(elements),
        FactSource::NativeStructure,
        completeness,
    );
    add_count(
        metadata,
        NativeUnit::Record,
        Some(features),
        FactSource::NativeStructure,
        completeness,
    );
    add_provenance(
        metadata,
        "geo-xml-stream",
        "bounded-xml-events",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Inspects a GeoPackage (`.gpkg` / `.gpkx`) container by verifying its SQLite3 header and
/// reading bounded `sqlite_schema` catalog tables (never reading feature geometry rows).
pub(crate) fn inspect_geopackage_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
    if file_len < 100 {
        return Err("GeoPackage file shorter than 100-byte SQLite header".into());
    }
    reader.seek(SeekFrom::Start(0))?;
    let mut header = [0u8; 100];
    reader.read_exact(&mut header)?;
    if &header[0..16] != SQLITE_MAGIC {
        return Err("GeoPackage missing SQLite 3 header signature".into());
    }
    let app_id = u32::from_be_bytes([header[68], header[69], header[70], header[71]]);
    let ext = if metadata.format.extension == "gpkx" {
        "gpkx"
    } else {
        "gpkg"
    };
    identify_geospatial(
        metadata,
        ext,
        "application/geopackage+sqlite3",
        "OGC GeoPackage",
        "geopackage-sqlite",
    );
    metadata.extraction_support = SupportStatus::IdentificationOnly;
    // OGC GeoPackage application_id is `0x47504B47` ("GPKG") or legacy `0x47503130` ("GP10").
    if app_id == 0x4750_4B47 || app_id == 0x4750_3130 {
        add_schema(
            metadata,
            SchemaKind::Document,
            "ogc_geopackage_application_id",
            FactSource::NativeStructure,
        );
    }

    reader.seek(SeekFrom::Start(0))?;
    match crate::shape::sqlite::profile_sqlite_seeker(&mut *reader, file_len) {
        Ok(output) => {
            let partial = output.shape.truncated;
            add_count(
                metadata,
                NativeUnit::Table,
                Some(output.table_count),
                FactSource::NativeStructure,
                if partial {
                    Completeness::Partial
                } else {
                    Completeness::Exact
                },
            );
            for table in output.table_names {
                add_schema(
                    metadata,
                    SchemaKind::Document,
                    table,
                    FactSource::NativeStructure,
                );
            }
            if partial {
                add_diagnostic(
                    metadata,
                    DiagnosticStage::Metadata,
                    DiagnosticSeverity::Warning,
                    "shape_scan_cap_exceeded",
                    "GeoPackage SQLite schema scan reached bounded page or byte cap",
                    None,
                );
                mark_partial(metadata);
            }
            metadata.shape = Some(output.shape.profile);
        }
        Err(error) => {
            add_diagnostic(
                metadata,
                DiagnosticStage::Metadata,
                DiagnosticSeverity::Warning,
                "geopackage_schema_unreadable",
                format!("GeoPackage SQLite schema catalog could not be profiled: {error}"),
                None,
            );
            mark_partial(metadata);
        }
    }
    add_provenance(
        metadata,
        "geopackage-sqlite",
        "sqlite-schema-catalog",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}

/// Recognizes zipped geospatial packages (`.kmz` containing `.kml`, `.shz` containing `.shp`)
/// from an already-audited ZIP central directory without extracting full geometry payloads.
pub(crate) fn inspect_geo_zip<R: Read + Seek>(
    archive: &mut crate::archive::Archive<R>,
    metadata: &mut DocumentMetadata,
) -> bool {
    let ext = metadata.format.extension.as_str();
    let has_kml = archive
        .names
        .iter()
        .any(|name| name.to_ascii_lowercase().ends_with(".kml"));
    let has_shp = archive
        .names
        .iter()
        .any(|name| name.to_ascii_lowercase().ends_with(".shp"));

    if ext == "kmz" && has_kml {
        identify_geospatial(
            metadata,
            "kmz",
            "application/vnd.google-earth.kmz",
            "Keyhole Markup Language ZIP",
            "geo-zip-directory",
        );
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        add_provenance(
            metadata,
            "geo-zip-directory",
            "central-directory-declared",
            FactSource::ContainerIndex,
        );
        return true;
    }
    if ext == "shz" && has_shp {
        identify_geospatial(
            metadata,
            "shz",
            "application/x-esri-shape-zip",
            "Zipped ESRI Shapefile",
            "geo-zip-directory",
        );
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        // Parse `.prj` WKT CRS and `.shp` header bbox/shape_type when present in the bundle.
        let prj_entry = archive
            .names
            .iter()
            .find(|n| n.to_ascii_lowercase().ends_with(".prj"))
            .cloned();
        let shp_entry = archive
            .names
            .iter()
            .find(|n| n.to_ascii_lowercase().ends_with(".shp"))
            .cloned();
        let mut geo = GeoMetadataSignals::default();
        if let Some(shp_name) = shp_entry
            && let Ok(Some(shp_bytes)) = archive.read_prefix(&shp_name, SHP_HEADER_BYTES)
            && let Some((shape_name, bbox)) = parse_shp_header_from_reader(shp_bytes.as_slice())
        {
            geo.shape_type = Some(shape_name.to_owned());
            geo.bbox = bbox;
        }
        if let Some(prj_name) = prj_entry
            && let Ok(Some(prj_bytes)) = archive.read(&prj_name)
            && let Some(crs) = parse_prj_wkt(&prj_bytes)
        {
            geo.crs_type = Some(crs.kind.to_owned());
            geo.crs_name = Some(crs.name);
            geo.epsg = crs.epsg;
        }
        if !geo.is_empty() {
            metadata.geospatial = Some(geo);
        }
        add_provenance(
            metadata,
            "geo-zip-directory",
            "central-directory-declared",
            FactSource::ContainerIndex,
        );
        return true;
    }
    // Also detect `.kmz` by standard `doc.kml` root marker only for `.kmz` or generic `.zip`
    // containers so other ZIP-based formats containing a `doc.kml` entry are not overwritten.
    if archive
        .names
        .iter()
        .any(|name| name.eq_ignore_ascii_case("doc.kml"))
        && matches!(ext, "kmz" | "zip")
    {
        identify_geospatial(
            metadata,
            "kmz",
            "application/vnd.google-earth.kmz",
            "Keyhole Markup Language ZIP",
            "geo-zip-directory",
        );
        metadata.extraction_support = SupportStatus::IdentificationOnly;
        metadata.status = OperationStatus::Complete;
        add_provenance(
            metadata,
            "geo-zip-directory",
            "central-directory-declared",
            FactSource::ContainerIndex,
        );
        return true;
    }
    false
}

/// Reads and validates ONLY the first 100 bytes of an ESRI Shapefile stream.
///
/// Accepts any [`Read`] stream (such as a bounded ZIP entry reader). Verifies the big-endian
/// Shapefile magic (`9994`) at offset 0, version `1000` at offset 28, and shape type code,
/// returning `(shape_name, optional_bbox)` without reading geometry payloads.
pub(crate) fn parse_shp_header_from_reader<R: Read>(
    reader: R,
) -> Option<(&'static str, Option<[f64; 4]>)> {
    let mut header = Vec::with_capacity(SHP_HEADER_BYTES);
    reader
        .take(SHP_HEADER_BYTES as u64)
        .read_to_end(&mut header)
        .ok()?;
    if header.len() < SHP_HEADER_BYTES {
        return None;
    }
    let file_code = i32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    if file_code != SHP_FILE_CODE {
        return None;
    }
    let version = i32::from_le_bytes([header[28], header[29], header[30], header[31]]);
    if version != 1000 {
        return None;
    }
    let shape_code = i32::from_le_bytes([header[32], header[33], header[34], header[35]]);
    let shape_name = shapefile_shape_type_name(shape_code)?;
    Some((shape_name, parse_shp_bbox(&header)))
}

/// Extracts `[xmin, ymin, xmax, ymax]` from a 100-byte ESRI Shapefile header (`bytes[36..68]`).
fn parse_shp_bbox(header: &[u8]) -> Option<[f64; 4]> {
    if header.len() < 68 {
        return None;
    }
    let xmin = f64::from_le_bytes(header[36..44].try_into().ok()?);
    let ymin = f64::from_le_bytes(header[44..52].try_into().ok()?);
    let xmax = f64::from_le_bytes(header[52..60].try_into().ok()?);
    let ymax = f64::from_le_bytes(header[60..68].try_into().ok()?);
    let vals = [xmin, ymin, xmax, ymax];
    vals.iter().all(|v| v.is_finite()).then_some(vals)
}

// ---------------------------------------------------------------------------
// Ported Xberg MIT `.prj` WKT / WKT2 CRS parser (xberg-io/xberg@98d80248)
// ---------------------------------------------------------------------------

const MAX_PRJ_BYTES: usize = 64 * 1024;

pub(crate) struct ParsedPrjCrs {
    pub(crate) kind: &'static str,
    pub(crate) name: String,
    pub(crate) epsg: Option<u32>,
}

fn crs_kind_of(keyword: &str) -> Option<&'static str> {
    Some(match keyword.to_ascii_uppercase().as_str() {
        "GEOGCS" | "GEOGCRS" | "GEOGRAPHICCRS" => "geographic",
        "PROJCS" | "PROJCRS" | "PROJECTEDCRS" => "projected",
        "GEODCRS" | "GEODETICCRS" => "geodetic",
        "GEOCCS" => "geocentric",
        "COMPD_CS" | "COMPOUNDCRS" => "compound",
        "VERT_CS" | "VERTCRS" | "VERTICALCRS" => "vertical",
        "LOCAL_CS" | "ENGCRS" | "ENGINEERINGCRS" => "engineering",
        _ => return None,
    })
}

enum WktToken<'a> {
    Word(&'a str),
    Quoted(std::borrow::Cow<'a, str>),
    Open,
    Close,
}

fn next_wkt_token(text: &str) -> Option<(WktToken<'_>, &str)> {
    let text = text.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
    let first = text.chars().next()?;
    match first {
        '[' | '(' => Some((WktToken::Open, &text[1..])),
        ']' | ')' => Some((WktToken::Close, &text[1..])),
        '"' => {
            let mut end = 1;
            loop {
                end += text[end..].find('"')?;
                if text[end + 1..].starts_with('"') {
                    end += 2;
                } else {
                    break;
                }
            }
            let inner = &text[1..end];
            let value = if inner.contains("\"\"") {
                std::borrow::Cow::Owned(inner.replace("\"\"", "\""))
            } else {
                std::borrow::Cow::Borrowed(inner)
            };
            Some((WktToken::Quoted(value), &text[end + 1..]))
        }
        _ => {
            let end = text
                .find(|c: char| matches!(c, ',' | '[' | ']' | '(' | ')' | '"') || c.is_whitespace())
                .unwrap_or(text.len());
            Some((WktToken::Word(&text[..end]), &text[end..]))
        }
    }
}

fn wkt_epsg_code(text: &str) -> Option<u32> {
    let (WktToken::Open, text) = next_wkt_token(text)? else {
        return None;
    };
    let (WktToken::Quoted(authority), text) = next_wkt_token(text)? else {
        return None;
    };
    let (code_token, _) = next_wkt_token(text)?;
    let code = match &code_token {
        WktToken::Quoted(code) => code.as_ref(),
        WktToken::Word(code) => code,
        _ => return None,
    };
    authority
        .eq_ignore_ascii_case("EPSG")
        .then(|| code.parse().ok())
        .flatten()
}

/// Parses an OGC WKT / ESRI WKT / WKT2 `.prj` CRS definition into type, name, and optional EPSG.
pub(crate) fn parse_prj_wkt(content: &[u8]) -> Option<ParsedPrjCrs> {
    if content.len() > MAX_PRJ_BYTES {
        return None;
    }
    let text = String::from_utf8_lossy(content);
    let trimmed = text.trim_start_matches('\u{feff}');
    let (WktToken::Word(keyword), rest) = next_wkt_token(trimmed)? else {
        return None;
    };
    let kind = crs_kind_of(keyword)?;
    let (WktToken::Open, rest) = next_wkt_token(rest)? else {
        return None;
    };
    let (WktToken::Quoted(name), mut rest) = next_wkt_token(rest)? else {
        return None;
    };
    let mut depth = 1usize;
    let mut epsg = None;
    let mut steps = 0usize;
    while depth > 0 && steps < 4_096 {
        steps += 1;
        let (token, after) = next_wkt_token(rest)?;
        match token {
            WktToken::Open => depth += 1,
            WktToken::Close => depth -= 1,
            WktToken::Word(word)
                if depth == 1
                    && (word.eq_ignore_ascii_case("AUTHORITY")
                        || word.eq_ignore_ascii_case("ID")) =>
            {
                epsg = epsg.or_else(|| wkt_epsg_code(after));
            }
            WktToken::Word(_) | WktToken::Quoted(_) => {}
        }
        rest = after;
    }
    Some(ParsedPrjCrs {
        kind,
        name: crate::opml::truncate_chars(&name, 256),
        epsg,
    })
}

// ---------------------------------------------------------------------------
// Ported Xberg MIT OGC GeoTIFF 1.1 IFD georeferencing reader (xberg-io/xberg@98d80248)
// ---------------------------------------------------------------------------

const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_MODEL_PIXEL_SCALE: u16 = 33550;
const TAG_MODEL_TIEPOINT: u16 = 33922;
const TAG_MODEL_TRANSFORMATION: u16 = 34264;
const TAG_GEO_KEY_DIRECTORY: u16 = 34735;
const TAG_GEO_ASCII_PARAMS: u16 = 34737;

const TIFF_TYPE_ASCII: u16 = 2;
const TIFF_TYPE_SHORT: u16 = 3;
const TIFF_TYPE_LONG: u16 = 4;
const TIFF_TYPE_DOUBLE: u16 = 12;
const TIFF_TYPE_LONG8: u16 = 16;

const GEO_KEY_MODEL_TYPE: u16 = 1024;
const GEO_KEY_RASTER_TYPE: u16 = 1025;
const GEO_KEY_CITATION: u16 = 1026;
const GEO_KEY_GEOGRAPHIC_CRS: u16 = 2048;
const GEO_KEY_PROJECTED_CRS: u16 = 3072;
const GEO_KEY_VERTICAL_CRS: u16 = 4096;

const MAX_IFD_ENTRIES: u64 = 4_096;
const MAX_GEO_KEYS: usize = 512;
const MAX_ASCII_PARAMS_BYTES: usize = 64 * 1024;
const MAX_CITATION_CHARS: usize = 512;

/// Reports whether `header` begins with Classic TIFF (`II*\0` / `MM\0*`, magic 42) or
/// BigTIFF (`II+\0` / `MM\0+`, magic 43) byte-order and version magic.
///
/// When `header` contains at least 8 bytes and declares BigTIFF (magic 43), also verifies the
/// BigTIFF offset byte-size (`8`) and reserved (`0`) header fields. Performs no I/O.
pub(crate) fn is_tiff_or_bigtiff_magic(header: &[u8]) -> bool {
    TiffLayout::parse(header).is_some()
}

#[derive(Clone, Copy)]
struct TiffLayout {
    big_endian: bool,
    bigtiff: bool,
}

impl TiffLayout {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let big_endian = match bytes.get(..2)? {
            b"II" => false,
            b"MM" => true,
            _ => return None,
        };
        let mut layout = Self {
            big_endian,
            bigtiff: false,
        };
        layout.bigtiff = match layout.read(bytes, 2, 2)? {
            42 => false,
            43 => true,
            _ => return None,
        };
        if layout.bigtiff && bytes.len() >= 8 {
            let offset_size = layout.read(bytes, 4, 2)?;
            let reserved = layout.read(bytes, 6, 2)?;
            if offset_size != 8 || reserved != 0 {
                return None;
            }
        }
        Some(layout)
    }

    fn read(self, bytes: &[u8], at: usize, len: usize) -> Option<u64> {
        let raw = bytes.get(at..at.checked_add(len)?)?;
        Some(raw.iter().enumerate().fold(0u64, |value, (index, byte)| {
            let shift = if self.big_endian {
                len - 1 - index
            } else {
                index
            } * 8;
            value | (u64::from(*byte) << shift)
        }))
    }

    fn pointer_width(self) -> usize {
        if self.bigtiff { 8 } else { 4 }
    }

    fn count_width(self) -> usize {
        if self.bigtiff { 8 } else { 2 }
    }

    fn entry_size(self) -> usize {
        if self.bigtiff { 20 } else { 12 }
    }
}

struct OwnedTiffEntry {
    field_type: u16,
    count: usize,
    data: Vec<u8>,
}

fn tiff_type_size(field_type: u16) -> Option<usize> {
    match field_type {
        TIFF_TYPE_ASCII => Some(1),
        TIFF_TYPE_SHORT => Some(2),
        TIFF_TYPE_LONG => Some(4),
        TIFF_TYPE_DOUBLE | TIFF_TYPE_LONG8 => Some(8),
        _ => None,
    }
}

fn is_tracked_geotiff_tag(tag: u16) -> bool {
    matches!(
        tag,
        TAG_IMAGE_WIDTH
            | TAG_IMAGE_LENGTH
            | TAG_MODEL_PIXEL_SCALE
            | TAG_MODEL_TIEPOINT
            | TAG_MODEL_TRANSFORMATION
            | TAG_GEO_KEY_DIRECTORY
            | TAG_GEO_ASCII_PARAMS
    )
}

struct OwnedTiffIfd {
    layout: TiffLayout,
    entries: Vec<(u16, OwnedTiffEntry)>,
}

impl OwnedTiffIfd {
    /// Parses the first IFD of a Classic TIFF or BigTIFF stream using bounded seeks only.
    ///
    /// Reads only the 8/16-byte header, the bounded IFD entry table (at most 4,096 entries),
    /// and out-of-line tag payloads for tracked dimension and GeoTIFF tags (each capped at
    /// 64 KiB). Never reads pixel strips or tiles, supporting arbitrary `>16 MiB` BigTIFFs.
    fn from_reader<R: Read + Seek>(reader: &mut R, file_len: u64) -> Option<Self> {
        if file_len < 8 {
            return None;
        }
        reader.seek(SeekFrom::Start(0)).ok()?;
        let hdr_len = usize::try_from(file_len.min(16)).ok()?;
        let mut hdr = vec![0u8; hdr_len];
        reader.read_exact(&mut hdr).ok()?;
        let layout = TiffLayout::parse(&hdr)?;
        let min_hdr = if layout.bigtiff { 16 } else { 8 };
        if hdr.len() < min_hdr {
            return None;
        }
        let header_pointer = if layout.bigtiff { 8 } else { 4 };
        let ifd_start = layout.read(&hdr, header_pointer, layout.pointer_width())?;
        let count_width = layout.count_width();
        if ifd_start.checked_add(count_width as u64)? > file_len {
            return None;
        }
        reader.seek(SeekFrom::Start(ifd_start)).ok()?;
        let mut count_buf = [0u8; 8];
        reader.read_exact(&mut count_buf[..count_width]).ok()?;
        let declared = layout.read(&count_buf[..count_width], 0, count_width)?;
        if declared == 0 || declared > MAX_IFD_ENTRIES {
            return None;
        }
        let declared = usize::try_from(declared).ok()?;
        let entry_size = layout.entry_size();
        let entries_start = ifd_start.checked_add(count_width as u64)?;
        let available_entries =
            usize::try_from(file_len.saturating_sub(entries_start) / (entry_size as u64)).ok()?;
        let to_read = declared.min(available_entries);
        if to_read == 0 {
            return None;
        }
        let mut table = vec![0u8; to_read.checked_mul(entry_size)?];
        reader.read_exact(&mut table).ok()?;

        let mut entries = Vec::new();
        for index in 0..to_read {
            let at = index * entry_size;
            let Some(tag) = layout
                .read(&table, at, 2)
                .and_then(|v| u16::try_from(v).ok())
            else {
                continue;
            };
            if !is_tracked_geotiff_tag(tag) || entries.iter().any(|(seen, _)| *seen == tag) {
                continue;
            }
            if let Some(entry) = Self::read_entry(reader, file_len, layout, &table, at) {
                entries.push((tag, entry));
            }
        }
        Some(Self { layout, entries })
    }

    fn read_entry<R: Read + Seek>(
        reader: &mut R,
        file_len: u64,
        layout: TiffLayout,
        table: &[u8],
        at: usize,
    ) -> Option<OwnedTiffEntry> {
        let field_type = u16::try_from(layout.read(table, at + 2, 2)?).ok()?;
        let elem_size = tiff_type_size(field_type)?;
        let count_off = at + 4;
        let count_len = if layout.bigtiff { 8 } else { 4 };
        let count = usize::try_from(layout.read(table, count_off, count_len)?).ok()?;
        let byte_len = count.checked_mul(elem_size)?;
        if byte_len > MAX_ASCII_PARAMS_BYTES {
            return None;
        }
        let val_off = count_off + count_len;
        let data = if byte_len <= layout.pointer_width() {
            table.get(val_off..val_off.checked_add(byte_len)?)?.to_vec()
        } else {
            let ptr = layout.read(table, val_off, layout.pointer_width())?;
            if ptr.checked_add(byte_len as u64)? > file_len {
                return None;
            }
            reader.seek(SeekFrom::Start(ptr)).ok()?;
            let mut buf = vec![0u8; byte_len];
            reader.read_exact(&mut buf).ok()?;
            buf
        };
        Some(OwnedTiffEntry {
            field_type,
            count,
            data,
        })
    }

    fn entry(&self, tag: u16) -> Option<&OwnedTiffEntry> {
        self.entries
            .iter()
            .find_map(|(t, e)| (*t == tag).then_some(e))
    }

    fn scalar(&self, tag: u16) -> Option<u64> {
        let e = self.entry(tag)?;
        if e.count < 1 {
            return None;
        }
        let width = tiff_type_size(e.field_type)?;
        self.layout.read(&e.data, 0, width)
    }

    fn short(&self, entry: &OwnedTiffEntry, idx: usize) -> Option<u16> {
        if entry.field_type != TIFF_TYPE_SHORT || idx >= entry.count {
            return None;
        }
        let at = idx.checked_mul(2)?;
        u16::try_from(self.layout.read(&entry.data, at, 2)?).ok()
    }

    fn double(&self, entry: &OwnedTiffEntry, idx: usize) -> Option<f64> {
        if entry.field_type != TIFF_TYPE_DOUBLE || idx >= entry.count {
            return None;
        }
        let at = idx.checked_mul(8)?;
        let bits = self.layout.read(&entry.data, at, 8)?;
        let val = f64::from_bits(bits);
        val.is_finite().then_some(val)
    }

    fn doubles_exact(&self, tag: u16, expected: usize) -> Option<Vec<f64>> {
        let entry = self.entry(tag)?;
        if entry.field_type != TIFF_TYPE_DOUBLE || entry.count != expected {
            return None;
        }
        (0..expected).map(|i| self.double(entry, i)).collect()
    }
}

/// Decodes OGC GeoTIFF 1.1 georeferencing signals from a parsed first IFD.
fn extract_geotiff_signals(ifd: &OwnedTiffIfd) -> Option<GeoMetadataSignals> {
    let key_entry = ifd
        .entry(TAG_GEO_KEY_DIRECTORY)
        .filter(|e| e.field_type == TIFF_TYPE_SHORT && e.count >= 4);
    let pixel_scale = ifd.doubles_exact(TAG_MODEL_PIXEL_SCALE, 3);
    let transformation = ifd.doubles_exact(TAG_MODEL_TRANSFORMATION, 16);
    let tiepoint_entry = ifd
        .entry(TAG_MODEL_TIEPOINT)
        .filter(|e| e.field_type == TIFF_TYPE_DOUBLE && e.count >= 6 && e.count % 6 == 0);
    if key_entry.is_none()
        && pixel_scale.is_none()
        && transformation.is_none()
        && tiepoint_entry.is_none()
    {
        return None;
    }

    let mut geo = GeoMetadataSignals::default();
    let mut raster_is_point = false;

    if let Some(entry) = key_entry {
        let num_keys = usize::from(ifd.short(entry, 3).unwrap_or(0)).min(MAX_GEO_KEYS);
        let ascii_params = ifd
            .entry(TAG_GEO_ASCII_PARAMS)
            .filter(|e| e.field_type == TIFF_TYPE_ASCII && e.count <= MAX_ASCII_PARAMS_BYTES)
            .map(|e| e.data.as_slice());
        for k in 0..num_keys {
            let base = 4 + k * 4;
            let Some(key_id) = ifd.short(entry, base) else {
                break;
            };
            let location = ifd.short(entry, base + 1).unwrap_or(0);
            let count = usize::from(ifd.short(entry, base + 2).unwrap_or(0));
            let val_or_off = ifd.short(entry, base + 3).unwrap_or(0);
            let valid_epsg = |v: u16| (1..=32766).contains(&v).then_some(u32::from(v));

            match key_id {
                GEO_KEY_MODEL_TYPE if location == 0 => {
                    geo.crs_type = match val_or_off {
                        1 => Some("projected".to_owned()),
                        2 => Some("geographic".to_owned()),
                        3 => Some("geocentric".to_owned()),
                        _ => None,
                    };
                }
                GEO_KEY_RASTER_TYPE if location == 0 => {
                    raster_is_point = val_or_off == 2;
                    geo.raster_type = match val_or_off {
                        1 => Some("pixel_is_area".to_owned()),
                        2 => Some("pixel_is_point".to_owned()),
                        _ => None,
                    };
                }
                GEO_KEY_PROJECTED_CRS if location == 0 => {
                    geo.projected_epsg = valid_epsg(val_or_off);
                }
                GEO_KEY_GEOGRAPHIC_CRS if location == 0 => {
                    geo.geographic_epsg = valid_epsg(val_or_off);
                }
                GEO_KEY_VERTICAL_CRS if location == 0 => {
                    geo.vertical_epsg = valid_epsg(val_or_off);
                }
                GEO_KEY_CITATION if location == TAG_GEO_ASCII_PARAMS => {
                    if let Some(params) = ascii_params {
                        let start = usize::from(val_or_off);
                        if let Some(slice) = params.get(start..start.saturating_add(count)) {
                            let s = String::from_utf8_lossy(slice)
                                .trim_end_matches(['|', '\0'])
                                .trim()
                                .to_owned();
                            if !s.is_empty() {
                                geo.crs_name =
                                    Some(crate::opml::truncate_chars(&s, MAX_CITATION_CHARS));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        geo.epsg = geo.projected_epsg.or(geo.geographic_epsg);
    }

    if let Some(ref s) = pixel_scale {
        geo.pixel_scale = Some([s[0], s[1], s[2]]);
    }

    let mut first_tp = None;
    if let Some(entry) = tiepoint_entry {
        let count = entry.count / 6;
        geo.tiepoint_count = Some(count as u64);
        if count == 1 {
            first_tp = (0..6)
                .map(|i| ifd.double(entry, i))
                .collect::<Option<Vec<f64>>>();
        }
    }

    if let Some((w, h)) = ifd
        .scalar(TAG_IMAGE_WIDTH)
        .zip(ifd.scalar(TAG_IMAGE_LENGTH))
    {
        let edge = if raster_is_point { -0.5 } else { 0.0 };
        let (far_i, far_j) = (w as f64 + edge, h as f64 + edge);
        let compute_bbox = |to_model: &dyn Fn(f64, f64) -> (f64, f64)| -> Option<[f64; 4]> {
            let corners = [(edge, edge), (far_i, edge), (edge, far_j), (far_i, far_j)]
                .map(|(i, j)| to_model(i, j));
            let xs = corners.map(|(x, _)| x);
            let ys = corners.map(|(_, y)| y);
            if xs.iter().chain(&ys).any(|v| !v.is_finite()) {
                return None;
            }
            let min_x = xs.into_iter().fold(f64::INFINITY, f64::min);
            let min_y = ys.into_iter().fold(f64::INFINITY, f64::min);
            let max_x = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let max_y = ys.into_iter().fold(f64::NEG_INFINITY, f64::max);
            Some([min_x, min_y, max_x, max_y])
        };
        if let (Some(scale), Some(tp)) = (pixel_scale.as_deref(), first_tp.as_deref()) {
            let (sx, sy) = (scale[0], scale[1]);
            let (i0, j0, x0, y0) = (tp[0], tp[1], tp[3], tp[4]);
            geo.bbox = compute_bbox(&|i, j| (x0 + (i - i0) * sx, y0 - (j - j0) * sy));
        } else if let Some(m) = transformation.as_deref() {
            geo.bbox =
                compute_bbox(&|i, j| (m[0] * i + m[1] * j + m[3], m[4] * i + m[5] * j + m[7]));
        }
    }

    (!geo.is_empty()).then_some(geo)
}

/// Reads OGC GeoTIFF 1.1 georeferencing from the first IFD of a TIFF/BigTIFF buffer.
///
/// Returns `None` for ordinary non-georeferenced TIFFs or non-TIFF bytes.
pub(crate) fn inspect_geotiff_bytes(bytes: &[u8]) -> Option<GeoMetadataSignals> {
    let mut cursor = Cursor::new(bytes);
    let ifd = OwnedTiffIfd::from_reader(&mut cursor, bytes.len() as u64)?;
    extract_geotiff_signals(&ifd)
}

/// Inspects a Classic TIFF (`42`) or BigTIFF (`43`) stream (including `>16 MiB` and `>16,384 px`
/// GeoTIFFs) via bounded IFD seeks without decoding pixel data or invoking `image`.
///
/// Populates format identity, raster dimensions, `NativeUnit::Image` count, and OGC GeoTIFF 1.1
/// georeferencing signals when present. Rewinds `reader` to offset 0 on success.
pub(crate) fn inspect_geotiff_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    metadata: &mut DocumentMetadata,
) -> Result<(), Box<dyn std::error::Error>> {
    let ifd = OwnedTiffIfd::from_reader(reader, file_len)
        .ok_or("invalid or unreadable TIFF/BigTIFF IFD header")?;
    let width = ifd.scalar(TAG_IMAGE_WIDTH);
    let height = ifd.scalar(TAG_IMAGE_LENGTH);
    let geo = extract_geotiff_signals(&ifd);

    let (_, disagreement) =
        crate::detect::format_type(None, Some("tiff"), &metadata.format.extension);
    let detector = if ifd.layout.bigtiff {
        "bigtiff-ifd"
    } else {
        "tiff-ifd"
    };
    metadata.format.detected_mime = Some("image/tiff".to_owned());
    metadata.format.detected_name = Some(
        if ifd.layout.bigtiff {
            "BigTIFF Image"
        } else {
            "TIFF Image"
        }
        .to_owned(),
    );
    metadata.format.bucket = "Images".to_owned();
    metadata.format.basis = "bytes".to_owned();
    metadata.format.disagreement = disagreement;
    metadata.format.detector = detector.to_owned();
    metadata.encryption = EncryptionStatus::NotEncrypted;
    metadata.extraction_support = if ifd.layout.bigtiff
        || file_len > MAX_GEO_TEXT_BYTES as u64
        || width.is_some_and(|w| w > 16_384)
        || height.is_some_and(|h| h > 16_384)
    {
        SupportStatus::IdentificationOnly
    } else {
        SupportStatus::Supported
    };

    add_count(
        metadata,
        NativeUnit::Image,
        Some(1),
        FactSource::NativeStructure,
        Completeness::Exact,
    );
    if let (Some(w), Some(h)) = (width, height)
        && w > 0
        && h > 0
        && let (Ok(width_pixels), Ok(height_pixels)) = (u32::try_from(w), u32::try_from(h))
    {
        metadata.raster = Some(RasterDimensions {
            width_pixels,
            height_pixels,
        });
    }
    if let Some(geo_signals) = geo {
        metadata.geospatial = Some(geo_signals);
        add_provenance(
            metadata,
            "geotiff-ifd",
            "geotiff-headers",
            FactSource::NativeStructure,
        );
    }
    add_provenance(
        metadata,
        detector,
        "ifd-headers",
        FactSource::NativeStructure,
    );
    let _ = reader.seek(SeekFrom::Start(0));
    Ok(())
}
