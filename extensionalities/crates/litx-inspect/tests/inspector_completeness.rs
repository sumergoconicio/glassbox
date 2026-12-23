//! Module: glassbox-inspect Batch A + Batch B inspector completeness integration tests.
//! File: inspector_completeness.rs.
//! Responsibility: Verify PDF catalog/security/embedded-files/outlines/annotations/XMP,
//! ODF dc:date & author fix + OOXML/ODF active-content/custom-key/hidden-slide triage,
//! GeoTIFF 1.1 IFD georeferencing, Shapefile bbox + .prj CRS WKT, WebVTT/SRT subtitles,
//! JPEG XMP/EXIF, FFmpeg-free WAV audio tags/properties via lofty, TAR/TAR.GZ/ZIP
//! entry listing with unsafe-path detection, HTML OG/canonical metadata, and uncached
//! XLSX formula recovery in `--format csv`.

use glassbox_inspect::reports::{NativeUnit, OperationStatus};
use glassbox_inspect::{ByteExtractOptions, ByteInspectOptions, extract_bytes, inspect_bytes};
use std::io::{Cursor, Write};

fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, data) in entries {
            zip.start_file(*name, opts).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap();
    }
    cursor.into_inner()
}

fn build_pdf_with_catalog_surfaces() -> Vec<u8> {
    let xmp = br#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">XMP Contract Title</rdf:li></rdf:Alt></dc:title><xmp:CreatorTool>GlassboxTest</xmp:CreatorTool></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>"#;
    let objects: Vec<String> = vec![
        // 1: Catalog
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /AcroForm 6 0 R /OpenAction << /S /JavaScript /JS (app.alert(1)) >> /Names << /EmbeddedFiles << /Names [(terms.csv) << /Type /Filespec /UF (terms.csv) >>] >> >> /Outlines 9 0 R /Metadata 12 0 R >>".to_owned(),
        // 2: Pages
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        // 3: Page 1 with 3 annotations (2 Link, 1 Highlight)
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R /Annots [<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] >> << /Type /Annot /Subtype /Highlight /Rect [0 0 10 10] /Contents (SECRET_NOTE) >> << /Type /Annot /Subtype /Link /Rect [0 0 10 10] >>] >>".to_owned(),
        // 4: Font
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
        // 5: Page stream
        "<< /Length 31 >>\nstream\nBT /F1 12 Tf (Hello PDF) Tj ET\nendstream".to_owned(),
        // 6: AcroForm with XFA, SigFlags, and 2 fields (Sig + Tx)
        "<< /SigFlags 3 /XFA [] /Fields [7 0 R 8 0 R] >>".to_owned(),
        // 7: Signature field
        "<< /FT /Sig /T (Signature1) >>".to_owned(),
        // 8: Text field with secret value (must never leak in inspect)
        "<< /FT /Tx /T (SSN) /V (SECRET_FIELD_VAL) >>".to_owned(),
        // 9: Outlines root -> 10 -> 11 (2 outline items)
        "<< /Type /Outlines /First 10 0 R /Last 11 0 R >>".to_owned(),
        // 10: Outline 1
        "<< /Title (SECRET_BOOKMARK_1) /Parent 9 0 R /Next 11 0 R >>".to_owned(),
        // 11: Outline 2
        "<< /Title (SECRET_BOOKMARK_2) /Parent 9 0 R /Prev 10 0 R >>".to_owned(),
        // 12: XMP Metadata stream
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{}\nendstream",
            xmp.len(),
            std::str::from_utf8(xmp).unwrap()
        ),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.7\n");
    let mut offsets = vec![0usize];
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", idx + 1).as_bytes());
    }
    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn pdf_inspect_surfaces_catalog_security_forms_outlines_annots_embedded_and_xmp() {
    let pdf = build_pdf_with_catalog_surfaces();
    let v3 = inspect_bytes(&pdf, "contract.pdf", &ByteInspectOptions::default()).to_v3(false);
    let json = serde_json::to_string(&v3).unwrap();

    // Zero prose / field value / bookmark title / annotation note leaks
    assert!(!json.contains("SECRET_NOTE"));
    assert!(!json.contains("SECRET_FIELD_VAL"));
    assert!(!json.contains("SECRET_BOOKMARK_1"));

    // XMP fallback populates description when /Info is absent
    assert_eq!(v3.description.title.as_deref(), Some("XMP Contract Title"));
    assert_eq!(
        v3.description
            .software
            .as_ref()
            .and_then(|s| s.creator_tool.as_deref()),
        Some("GlassboxTest")
    );

    // Embedded attachment names
    assert!(
        v3.structure
            .names
            .as_ref()
            .unwrap()
            .embedded
            .contains(&"terms.csv".to_owned())
    );

    // Rich structural/security PDF signals
    let pdf_s = v3.structure.pdf.as_ref().unwrap();
    assert_eq!(pdf_s.tagged, Some(true));
    assert_eq!(pdf_s.has_forms, Some(true));
    assert_eq!(pdf_s.has_xfa, Some(true));
    assert_eq!(pdf_s.has_signatures, Some(true));
    assert_eq!(pdf_s.has_javascript, Some(true));
    assert_eq!(pdf_s.has_open_action, Some(true));
    assert_eq!(pdf_s.form_fields, Some(2));
    assert_eq!(pdf_s.outlines, Some(2));
    let annots = pdf_s.annotations.as_ref().unwrap();
    assert_eq!(annots.get("Link"), Some(&2));
    assert_eq!(annots.get("Highlight"), Some(&1));
}

#[test]
fn odf_metadata_fix_and_ooxml_active_content_custom_keys_and_hidden_slides() {
    // 1. ODF .odt: meta:initial-creator vs dc:creator, dc:date -> modified_at, tracked-changes + annotation
    let odt = build_zip(&[
        ("mimetype", b"application/vnd.oasis.opendocument.text"),
        (
            "meta.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-meta xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:meta="urn:oasis:names:tc:opendocument:xmlns:meta:1.0" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <office:meta>
    <dc:title>Policy Brief</dc:title>
    <meta:initial-creator>Original Author</meta:initial-creator>
    <dc:creator>Last Editor</dc:creator>
    <meta:creation-date>2026-01-10T09:00:00Z</meta:creation-date>
    <dc:date>2026-12-23T15:00:00Z</dc:date>
  </office:meta>
</office:document-meta>"#,
        ),
        (
            "content.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:text>
    <text:tracked-changes/>
    <text:p>Visible <office:annotation><text:p>SECRET_COMMENT</text:p></office:annotation></text:p>
  </office:text></office:body>
</office:document-content>"#,
        ),
    ]);
    let odt_v3 = inspect_bytes(&odt, "brief.odt", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(
        odt_v3.description.authors,
        vec!["Original Author".to_owned()]
    );
    assert_eq!(
        odt_v3.description.modified_at.as_deref(),
        Some("2026-12-23T15:00:00Z")
    );
    let odt_off = odt_v3.structure.office.as_ref().unwrap();
    assert_eq!(odt_off.has_revisions, Some(true));
    assert_eq!(odt_off.has_comments, Some(true));
    assert!(
        !serde_json::to_string(&odt_v3)
            .unwrap()
            .contains("SECRET_COMMENT")
    );

    // 2. OOXML .docm with macros, comments, revisions, embedded object, chart, and custom property key
    let docm = build_zip(&[
        (
            "[Content_Types].xml",
            br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/word/document.xml" ContentType="application/vnd.ms-word.document.macroEnabled.main+xml"/></Types>"#,
        ),
        (
            "word/document.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:ins w:id="1"><w:r><w:t>Added</w:t></w:r></w:ins></w:p></w:body></w:document>"#,
        ),
        ("word/vbaProject.bin", b"VBA"),
        ("word/comments.xml", b"<comments/>"),
        ("word/embeddings/embed1.bin", b"OBJ"),
        ("word/charts/chart1.xml", b"<chart/>"),
        (
            "docProps/custom.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?><Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/custom-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><property fmtid="{D5CDD505-2E9C-101B-9397-08002B2CF9AE}" pid="2" name="ClientMatter"><vt:lpwstr>SECRET_CUSTOM_VAL</vt:lpwstr></property></Properties>"#,
        ),
    ]);
    let docm_v3 = inspect_bytes(&docm, "deal.docm", &ByteInspectOptions::default()).to_v3(false);
    let off = docm_v3.structure.office.as_ref().unwrap();
    assert_eq!(off.has_macros, Some(true));
    assert_eq!(off.has_comments, Some(true));
    assert_eq!(off.has_revisions, Some(true));
    assert_eq!(off.embedded_objects, Some(1));
    assert_eq!(off.charts, Some(1));
    assert_eq!(off.custom_property_keys, vec!["ClientMatter".to_owned()]);
    assert!(
        !serde_json::to_string(&docm_v3)
            .unwrap()
            .contains("SECRET_CUSTOM_VAL")
    );

    // 3. PPTX with hidden slide (`show="0"`)
    let pptx = build_zip(&[
        (
            "[Content_Types].xml",
            br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/></Types>"#,
        ),
        (
            "ppt/presentation.xml",
            br#"<?xml version="1.0" encoding="UTF-8"?><p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldIdLst><p:sldId id="256"/><p:sldId id="257"/></p:sldIdLst></p:presentation>"#,
        ),
        ("ppt/slides/slide1.xml", br#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>"#),
        ("ppt/slides/slide2.xml", br#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" show="0"/>"#),
    ]);
    let pptx_v3 = inspect_bytes(&pptx, "deck.pptx", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(
        pptx_v3.structure.office.as_ref().unwrap().hidden_slides,
        Some(1)
    );
}

fn build_minimal_geotiff() -> Vec<u8> {
    // Classic little-endian uncompressed 2x2 grayscale TIFF with GeoTIFF 1.1 tags:
    // ImageWidth(256)=2, ImageLength(257)=2, BitsPerSample(258)=8, Compression(259)=1,
    // Photometric(262)=1, StripOffsets(273), RowsPerStrip(278)=2, StripByteCounts(279)=4,
    // ModelPixelScale(33550)=[10.0, 10.0, 0.0], ModelTiepoint(33922)=[0,0,0, 100, 200, 0],
    // GeoKeyDirectory(34735), GeoAsciiParams(34737)="WGS 84 / Pseudo-Mercator|\0"
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes()); // IFD at offset 8

    let num_entries: u16 = 12;
    let ifd_size = 2 + (num_entries as usize) * 12 + 4;
    let data_start = 8 + ifd_size;

    let pixel_offset = data_start;
    let scale_offset = pixel_offset + 4; // 3 * 8 = 24 bytes
    let tp_offset = scale_offset + 24; // 6 * 8 = 48 bytes
    let geokeys_offset = tp_offset + 48; // 20 shorts = 40 bytes (4 header + 4 keys * 4)
    let ascii_params = b"WGS 84 / Pseudo-Mercator|\0";
    let ascii_offset = geokeys_offset + 40;

    let mut entries: Vec<[u8; 12]> = Vec::new();
    let push_entry = |entries: &mut Vec<[u8; 12]>, tag: u16, ty: u16, count: u32, val: u32| {
        let mut e = [0u8; 12];
        e[0..2].copy_from_slice(&tag.to_le_bytes());
        e[2..4].copy_from_slice(&ty.to_le_bytes());
        e[4..8].copy_from_slice(&count.to_le_bytes());
        e[8..12].copy_from_slice(&val.to_le_bytes());
        entries.push(e);
    };
    push_entry(&mut entries, 256, 4, 1, 2); // width
    push_entry(&mut entries, 257, 4, 1, 2); // height
    push_entry(&mut entries, 258, 3, 1, 8); // bits per sample
    push_entry(&mut entries, 259, 3, 1, 1); // no compression
    push_entry(&mut entries, 262, 3, 1, 1); // BlackIsZero
    push_entry(&mut entries, 273, 4, 1, pixel_offset as u32);
    push_entry(&mut entries, 278, 4, 1, 2);
    push_entry(&mut entries, 279, 4, 1, 4);
    push_entry(&mut entries, 33550, 12, 3, scale_offset as u32);
    push_entry(&mut entries, 33922, 12, 6, tp_offset as u32);
    push_entry(&mut entries, 34735, 3, 20, geokeys_offset as u32);
    push_entry(
        &mut entries,
        34737,
        2,
        ascii_params.len() as u32,
        ascii_offset as u32,
    );

    out.extend_from_slice(&num_entries.to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e);
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0

    // Pixels (4 bytes)
    out.extend_from_slice(&[0u8, 64, 128, 255]);
    // Pixel scale: [10.0, 10.0, 0.0]
    for v in [10.0f64, 10.0, 0.0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // Tiepoint: pixel (0,0,0) -> model (100.0, 200.0, 0.0)
    for v in [0.0f64, 0.0, 0.0, 100.0, 200.0, 0.0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // GeoKeys: header [1, 1, 0, 4], ModelType=1 (Projected), RasterType=1 (Area),
    // Citation in 34737 len 25 off 0, ProjectedCRS=3857
    let geokeys: [u16; 20] = [
        1, 1, 0, 4, // header
        1024, 0, 1, 1, // GTModelTypeGeoKey = Projected
        1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
        1026, 34737, 25, 0, // GTCitationGeoKey
        3072, 0, 1, 3857, // ProjectedCSTypeGeoKey = EPSG:3857
    ];
    for k in geokeys {
        out.extend_from_slice(&k.to_le_bytes());
    }
    out.extend_from_slice(ascii_params);
    out
}

#[test]
fn geotiff_and_shapefile_shz_crs_and_bbox_inspect_cleanly() {
    // 1. GeoTIFF 1.1
    let tif = build_minimal_geotiff();
    let tif_v3 = inspect_bytes(&tif, "elevation.tif", &ByteInspectOptions::default()).to_v3(false);
    let geo = tif_v3.structure.geospatial.as_ref().unwrap();
    assert_eq!(geo.epsg, Some(3857));
    assert_eq!(geo.crs_type.as_deref(), Some("projected"));
    assert_eq!(geo.crs_name.as_deref(), Some("WGS 84 / Pseudo-Mercator"));
    assert_eq!(geo.raster_type.as_deref(), Some("pixel_is_area"));
    assert_eq!(geo.bbox, Some([100.0, 180.0, 120.0, 200.0]));

    // 2. Zipped Shapefile (.shz) with bbox + .prj WKT
    let mut shp = vec![0u8; 100];
    shp[0..4].copy_from_slice(&9994i32.to_be_bytes());
    shp[24..28].copy_from_slice(&50i32.to_be_bytes());
    shp[28..32].copy_from_slice(&1000i32.to_le_bytes());
    shp[32..36].copy_from_slice(&1i32.to_le_bytes()); // Point
    shp[36..44].copy_from_slice(&(-10.0f64).to_le_bytes());
    shp[44..52].copy_from_slice(&20.0f64.to_le_bytes());
    shp[52..60].copy_from_slice(&30.0f64.to_le_bytes());
    shp[60..68].copy_from_slice(&40.0f64.to_le_bytes());
    let prj = br#"GEOGCS["WGS 84",DATUM["WGS_1984"],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]"#;
    let shz = build_zip(&[("sites.shp", &shp), ("sites.prj", prj)]);
    let shz_v3 = inspect_bytes(&shz, "sites.shz", &ByteInspectOptions::default()).to_v3(false);
    let shz_geo = shz_v3.structure.geospatial.as_ref().unwrap();
    assert_eq!(shz_geo.shape_type.as_deref(), Some("Point"));
    assert_eq!(shz_geo.bbox, Some([-10.0, 20.0, 30.0, 40.0]));
    assert_eq!(shz_geo.crs_type.as_deref(), Some("geographic"));
    assert_eq!(shz_geo.crs_name.as_deref(), Some("WGS 84"));
    assert_eq!(shz_geo.epsg, Some(4326));
}

#[test]
fn subtitles_vtt_and_srt_inspect_and_extract_with_time_markers() {
    let vtt = b"WEBVTT - Climate Panel\n\nNOTE internal comment\n\n00:00:01.000 --> 00:00:04.250\n<v Alice>SECRET_VTT_CUE_1</v>\n\n00:00:05.000 --> 00:00:08.500\n<i>Second cue line.</i>\n";
    let ins = inspect_bytes(vtt, "panel.vtt", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(ins.format.format_type, "subtitles");
    assert_eq!(ins.readiness.extractable, "supported");
    assert_eq!(ins.description.title.as_deref(), Some("Climate Panel"));
    assert_eq!(ins.structure.counts.get("time_intervals"), Some(&2));
    assert_eq!(
        ins.structure.audio.as_ref().unwrap().duration_ms,
        Some(8500)
    );
    assert!(
        !serde_json::to_string(&ins)
            .unwrap()
            .contains("SECRET_VTT_CUE_1")
    );

    let ext = extract_bytes(vtt, "panel.vtt", &ByteExtractOptions::default());
    assert_eq!(ext.report.status, OperationStatus::Complete);
    assert_eq!(ext.report.content.units.len(), 2);
    assert_eq!(ext.report.content.units[0].unit, NativeUnit::TimeInterval);
    assert_eq!(ext.report.content.units[0].start_ms, Some(1000));
    assert_eq!(ext.report.content.units[0].end_ms, Some(4250));
    let md = ext.render_markdown_full(true, false);
    assert!(md.contains("start=\"00:00:01.000\" end=\"00:00:04.250\""));
    assert!(md.contains("Alice: SECRET_VTT_CUE_1"));
    assert!(md.contains("Second cue line."));
    assert!(!md.contains("internal comment"));

    let srt = b"1\r\n00:00:00,500 --> 00:00:02,000\r\nHello SRT\r\n\r\n";
    let srt_ext = extract_bytes(srt, "clip.srt", &ByteExtractOptions::default());
    assert_eq!(srt_ext.report.content.units.len(), 1);
    assert_eq!(srt_ext.report.content.units[0].start_ms, Some(500));
}

#[test]
fn jpeg_xmp_and_wav_lofty_audio_and_tar_gz_unsafe_paths_inspect_cleanly() {
    // 1. Minimal valid 1x1 JPEG with embedded APP1 XMP packet
    let mut base_jpg = Vec::new();
    let img = image::RgbImage::from_pixel(1, 1, image::Rgb([10, 20, 30]));
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut base_jpg), image::ImageFormat::Jpeg)
        .unwrap();
    let xmp_xml = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:RDF><rdf:Description><dc:title><rdf:Alt><rdf:li>Field Photo</rdf:li></rdf:Alt></dc:title></rdf:Description></rdf:RDF></x:xmpmeta>";
    let seg_len = (xmp_xml.len() + 2) as u16;
    let mut jpg_with_xmp = Vec::new();
    jpg_with_xmp.extend_from_slice(&base_jpg[..2]); // SOI 0xFFD8
    jpg_with_xmp.extend_from_slice(&[0xFF, 0xE1]);
    jpg_with_xmp.extend_from_slice(&seg_len.to_be_bytes());
    jpg_with_xmp.extend_from_slice(xmp_xml);
    jpg_with_xmp.extend_from_slice(&base_jpg[2..]);

    let jpg_v3 =
        inspect_bytes(&jpg_with_xmp, "site.jpg", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(jpg_v3.description.title.as_deref(), Some("Field Photo"));
    assert_eq!(
        jpg_v3
            .structure
            .exif
            .as_ref()
            .and_then(|e| e.get("XMPTitle"))
            .map(String::as_str),
        Some("Field Photo")
    );

    // 2. Minimal 1-second 16kHz mono 16-bit PCM WAV with RIFF INFO INAM/IART tags (zero FFmpeg)
    let pcm_bytes = vec![0u8; 32_000]; // 16000 samples * 2 bytes = 1.0s
    let mut info_chunk = Vec::new();
    info_chunk.extend_from_slice(b"INFO");
    let mut push_info = |id: &[u8; 4], val: &[u8]| {
        info_chunk.extend_from_slice(id);
        info_chunk.extend_from_slice(&(val.len() as u32).to_le_bytes());
        info_chunk.extend_from_slice(val);
        if val.len() % 2 == 1 {
            info_chunk.push(0);
        }
    };
    push_info(b"INAM", b"Field Recording\0");
    push_info(b"IART", b"Sri\0");

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    let riff_size = (4 + 24 + 8 + pcm_bytes.len() + 8 + info_chunk.len()) as u32;
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16_000u32.to_le_bytes()); // 16 kHz
    wav.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // 16-bit
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm_bytes.len() as u32).to_le_bytes());
    wav.extend_from_slice(&pcm_bytes);
    wav.extend_from_slice(b"LIST");
    wav.extend_from_slice(&(info_chunk.len() as u32).to_le_bytes());
    wav.extend_from_slice(&info_chunk);

    let wav_v3 = inspect_bytes(&wav, "clip.wav", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(wav_v3.format.format_type, "audio");
    let audio = wav_v3.structure.audio.as_ref().unwrap();
    assert_eq!(audio.sample_rate_hz, Some(16_000));
    assert_eq!(audio.channels, Some(1));
    assert_eq!(audio.duration_ms, Some(1000));
    assert_eq!(wav_v3.description.title.as_deref(), Some("Field Recording"));
    assert_eq!(wav_v3.description.authors, vec!["Sri".to_owned()]);

    // 3. TAR.GZ with safe + traversal entry paths
    let mut tar_bytes = Vec::new();
    {
        let mut builder = tar::Builder::new(&mut tar_bytes);
        let data = b"hello tar";
        let mut h1 = tar::Header::new_gnu();
        h1.set_size(data.len() as u64);
        h1.set_cksum();
        builder
            .append_data(&mut h1, "safe/readme.txt", &data[..])
            .unwrap();

        let mut h2 = tar::Header::new_gnu();
        h2.set_size(data.len() as u64);
        // Set raw unsafe path directly in header bytes (tar::Builder::append_data rejects `..` itself)
        h2.as_gnu_mut().unwrap().name[..13].copy_from_slice(b"../escape.txt");
        h2.set_cksum();
        builder.append(&h2, &data[..]).unwrap();
        builder.finish().unwrap();
    }
    let mut gz_bytes = Vec::new();
    {
        let mut enc = flate2::write::GzEncoder::new(&mut gz_bytes, flate2::Compression::default());
        enc.write_all(&tar_bytes).unwrap();
        enc.finish().unwrap();
    }

    let tgz_v3 =
        inspect_bytes(&gz_bytes, "bundle.tar.gz", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(tgz_v3.format.format_type, "archives");
    assert_eq!(tgz_v3.structure.counts.get("entries"), Some(&2));
    let arch = tgz_v3.structure.archive.as_ref().unwrap();
    assert_eq!(arch.format.as_deref(), Some("GZIP+TAR"));
    assert_eq!(arch.unsafe_paths, Some(1));
    assert!(
        tgz_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "archive_unsafe_entry_paths")
    );
}

#[test]
fn html_og_canonical_and_uncached_xlsx_formula_in_csv_export() {
    // 1. HTML with OpenGraph title fallback and canonical URL
    let html = br#"<!doctype html><html><head><meta property="og:title" content="OG Climate Study"><meta property="og:description" content="Summary text"><link rel="canonical" href="https://example.org/study"></head><body><p>Body</p></body></html>"#;
    let html_v3 = inspect_bytes(html, "study.html", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(
        html_v3.description.title.as_deref(),
        Some("OG Climate Study")
    );
    assert_eq!(html_v3.description.subject.as_deref(), Some("Summary text"));
    assert!(
        html_v3
            .structure
            .names
            .as_ref()
            .unwrap()
            .documents
            .contains(&"canonical_url:https://example.org/study".to_owned())
    );

    // 2. XLSX with uncached formula cell (<f>SUM(A2:B2)</f> and no <v>)
    let ct = br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>"#;
    let rels = br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>"#;
    let wb = br#"<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Calc" sheetId="1" r:id="rId1"/></sheets></workbook>"#;
    let wb_rels = br#"<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>"#;
    let s1 = br#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>A</t></is></c><c r="B1" t="inlineStr"><is><t>B</t></is></c><c r="C1" t="inlineStr"><is><t>Total</t></is></c></row><row r="2"><c r="A2"><v>10</v></c><c r="B2"><v>20</v></c><c r="C2"><f>SUM(A2:B2)</f></c></row></sheetData></worksheet>"#;
    let xlsx = build_zip(&[
        ("[Content_Types].xml", ct),
        ("_rels/.rels", rels),
        ("xl/workbook.xml", wb),
        ("xl/_rels/workbook.xml.rels", wb_rels),
        ("xl/worksheets/sheet1.xml", s1),
    ]);

    let exported = glassbox_inspect::csv_export::extract_csv_bytes(
        &xlsx,
        "calc.xlsx",
        &glassbox_inspect::reports::NativeSelection::All,
    )
    .unwrap();
    assert!(
        exported.sheets[0].csv.contains("10,20,=SUM(A2:B2)\n"),
        "expected uncached formula text in CSV, got:\n{}",
        exported.sheets[0].csv
    );
    assert!(
        exported
            .warnings
            .iter()
            .any(|w| w.contains("without cached values")),
        "expected uncached formula warning"
    );
}

/// Builds a minimal single-page PDF with readable text in `/F1` and moderate (~8%)
/// Private Use Area (`U+E001`) glyphs from `/F2`'s `/ToUnicode` CMap.
fn build_pdf_with_moderate_pua_glyphs() -> Vec<u8> {
    let cmap = concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CMapName /ModeratePUA def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n",
        "1 beginbfchar\n<41> <E001>\nendbfchar\n",
        "endcmap\n",
        "CMapName currentdict /CMap defineresource pop\n",
        "end\nend\n"
    );
    // ~50 readable ASCII chars in /F1 + 5 isolated PUA glyphs (U+E001) in /F2 (~10% PUA, no >=3 run)
    let page_stream = concat!(
        "BT /F1 12 Tf 72 720 Td ",
        "(Readable contract clause ) Tj /F2 12 Tf (A) Tj ",
        "/F1 12 Tf ( covering ) Tj /F2 12 Tf (A) Tj ",
        "/F1 12 Tf ( delivery ) Tj /F2 12 Tf (A) Tj ",
        "/F1 12 Tf ( schedules ) Tj /F2 12 Tf (A) Tj ",
        "/F1 12 Tf ( and clear terms ) Tj /F2 12 Tf (A) Tj ET"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>".to_owned(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /CustomPUA /ToUnicode 7 0 R >>".to_owned(),
        format!(
            "<< /Length {} >>\nstream\n{page_stream}\nendstream",
            page_stream.len()
        ),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"%PDF-1.7\n");
    let mut offsets = vec![0usize];
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", idx + 1).as_bytes());
    }
    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// Verifies WP-5: moderate PUA/broken-`ToUnicode` PDF (~10% PUA) retains readable text
/// and emits `pdf_unmapped_glyphs` warning instead of discarding the page to `text: null`.
#[test]
fn wp5_moderate_pua_pdf_retains_partial_text_with_unmapped_glyphs_warning() {
    let pdf = build_pdf_with_moderate_pua_glyphs();
    let ext = extract_bytes(&pdf, "moderate_pua.pdf", &ByteExtractOptions::default());
    assert_eq!(ext.report.content.units.len(), 1);
    let text = ext.report.content.units[0]
        .text
        .as_deref()
        .unwrap_or_else(|| {
            panic!(
                "moderate PUA page must retain readable text instead of null; diagnostics={:?}",
                ext.report.diagnostics
            )
        });
    assert!(
        text.contains("Readable contract clause"),
        "expected retained readable prose, got: {text:?}"
    );
    assert!(
        ext.report
            .diagnostics
            .iter()
            .any(|d| d.code == "pdf_unmapped_glyphs"),
        "expected pdf_unmapped_glyphs warning, got: {:?}",
        ext.report.diagnostics
    );
}

/// Builds a minimal valid uncompressed `.7z` archive with the given entry names and coder ID.
///
/// When `aes_encrypted` is true, attaches an AES-256-SHA256 coder (`[0x06, 0xF1, 0x07, 0x01]`)
/// so the inspector flags the archive as locked.
fn build_minimal_7z(entries: &[&str], aes_encrypted: bool) -> Vec<u8> {
    let payload: &[u8] = if aes_encrypted {
        &[0u8; 16]
    } else {
        b"hello7z"
    };
    let mut header = vec![
        0x01, // kHeader
        0x04, // kMainStreamsInfo
        0x06, // kPackInfo
        0x00, // pack_pos = 0
        0x01, // num_pack_streams = 1
        0x09, // kSize
        payload.len() as u8,
        0x00, // kEnd (PackInfo)
        0x07, // kUnpackInfo
        0x0B, // kFolder
        0x01, // num_folders = 1
        0x00, // external = 0
        0x01, // num_coders = 1
    ];
    if aes_encrypted {
        header.push(0x24); // 4-byte coder ID + properties
        header.extend_from_slice(&[0x06, 0xF1, 0x07, 0x01]); // AES-256-SHA256
        header.push(0x02); // properties size = 2
        header.extend_from_slice(&[0x00, 0x00]); // minimal AES props
    } else {
        // 1-byte COPY coder ID (0x01), ID = 0x00
        header.push(0x01);
        header.push(0x00);
    }
    header.push(0x0C); // kCodersUnpackSize
    header.push(payload.len() as u8);
    header.push(0x00); // kEnd (UnpackInfo)

    // kSubStreamsInfo (0x08)
    header.push(0x08);
    if entries.len() > 1 {
        header.push(0x0D); // kNumUnpackStream
        header.push(entries.len() as u8);
        header.push(0x09); // kSize (n-1 sizes)
        header.extend(std::iter::repeat_n(1u8, entries.len() - 1));
    }
    header.push(0x00); // kEnd (SubStreamsInfo)
    header.push(0x00); // kEnd (MainStreamsInfo)

    // kFilesInfo (0x05)
    header.push(0x05);
    header.push(entries.len() as u8);
    let mut names_utf16 = Vec::new();
    names_utf16.push(0x00); // external = 0
    for name in entries {
        for u in name.encode_utf16() {
            names_utf16.extend_from_slice(&u.to_le_bytes());
        }
        names_utf16.extend_from_slice(&0u16.to_le_bytes());
    }
    header.push(0x11); // kName
    header.push(names_utf16.len() as u8);
    header.extend_from_slice(&names_utf16);
    header.push(0x00); // kEnd (FilesInfo)
    header.push(0x00); // kEnd (Header)

    let next_header_offset = payload.len() as u64;
    let next_header_size = header.len() as u64;
    let next_header_crc = crc32fast::hash(&header);

    let mut start_header = Vec::with_capacity(20);
    start_header.extend_from_slice(&next_header_offset.to_le_bytes());
    start_header.extend_from_slice(&next_header_size.to_le_bytes());
    start_header.extend_from_slice(&next_header_crc.to_le_bytes());
    let start_header_crc = crc32fast::hash(&start_header);

    let mut out = Vec::with_capacity(32 + payload.len() + header.len());
    out.extend_from_slice(b"7z\xBC\xAF\x27\x1C");
    out.extend_from_slice(&[0x00, 0x04]); // version 0.4
    out.extend_from_slice(&start_header_crc.to_le_bytes());
    out.extend_from_slice(&start_header);
    out.extend_from_slice(payload);
    out.extend_from_slice(&header);
    out
}

/// Verifies WP-6 archive and TIFF IFD security hardening:
/// `.7z` normal/traversal/encrypted inspection, TAR symlink traversal, GZIP ISO-8859-1
/// `FNAME` traversal, and TIFF sub-IFD offset `0` preflight rejection without hanging.
#[test]
fn wp6_7z_tar_symlink_gzip_latin1_fname_and_tiff_zero_subifd_preflight() {
    // 1. .7z normal + traversal entry
    let sz_trav = build_minimal_7z(&["safe/readme.txt", "../escape.txt"], false);
    let sz_v3 = inspect_bytes(&sz_trav, "bundle.7z", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(sz_v3.format.format_type, "archives");
    assert_eq!(sz_v3.readiness.encrypted, "none");
    assert_eq!(sz_v3.structure.counts.get("entries"), Some(&2));
    let sz_arch = sz_v3.structure.archive.as_ref().unwrap();
    assert_eq!(sz_arch.format.as_deref(), Some("7Z"));
    assert_eq!(sz_arch.unsafe_paths, Some(1));
    assert!(
        sz_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "archive_unsafe_entry_paths")
    );

    // 2. Encrypted .7z -> readiness.encrypted == "locked"
    let sz_enc = build_minimal_7z(&["secret.txt"], true);
    let sz_enc_v3 =
        inspect_bytes(&sz_enc, "locked.7z", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(sz_enc_v3.format.format_type, "archives");
    assert_eq!(
        sz_enc_v3.readiness.encrypted, "locked",
        "diagnostics={:?}",
        sz_enc_v3.diagnostics
    );

    // 3. TAR symlink traversal (`safe/link -> ../../../etc/passwd`) flagged as unsafe path
    let mut tar_bytes = Vec::new();
    {
        let mut builder = tar::Builder::new(&mut tar_bytes);
        let mut h = tar::Header::new_gnu();
        h.set_entry_type(tar::EntryType::Symlink);
        h.set_size(0);
        h.as_gnu_mut().unwrap().name[..9].copy_from_slice(b"safe/link");
        h.as_gnu_mut().unwrap().linkname[..19].copy_from_slice(b"../../../etc/passwd");
        h.set_cksum();
        builder.append(&h, &[][..]).unwrap();
        builder.finish().unwrap();
    }
    let tar_v3 =
        inspect_bytes(&tar_bytes, "links.tar", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(tar_v3.format.format_type, "archives");
    assert_eq!(
        tar_v3
            .structure
            .archive
            .as_ref()
            .and_then(|a| a.unsafe_paths),
        Some(1)
    );
    assert!(
        tar_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "archive_unsafe_entry_paths")
    );

    // 4. GZIP ISO-8859-1 FNAME traversal (`../caf\xe9.txt`) flagged as unsafe path
    let mut gz_body = Vec::new();
    {
        let mut enc = flate2::write::DeflateEncoder::new(&mut gz_body, flate2::Compression::fast());
        enc.write_all(b"payload").unwrap();
        enc.finish().unwrap();
    }
    let mut gz_latin1 = Vec::new();
    gz_latin1.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x08]); // ID1, ID2, CM=deflate, FLG=FNAME
    gz_latin1.extend_from_slice(&[0, 0, 0, 0, 0, 0xFF]); // MTIME, XFL, OS
    gz_latin1.extend_from_slice(b"../caf\xe9.txt\0");
    gz_latin1.extend_from_slice(&gz_body);
    gz_latin1.extend_from_slice(&crc32fast::hash(b"payload").to_le_bytes());
    gz_latin1.extend_from_slice(&7u32.to_le_bytes());
    let gz_v3 = inspect_bytes(&gz_latin1, "latin1.gz", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(gz_v3.format.format_type, "archives");
    assert_eq!(
        gz_v3
            .structure
            .archive
            .as_ref()
            .and_then(|a| a.unsafe_paths),
        Some(1)
    );
    assert!(
        gz_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "archive_unsafe_entry_paths")
    );

    // 5. TIFF with valid 1x1 raster tags + ExifIFD sub-IFD offset 0 completes immediately without hanging
    let mut bad_tiff = Vec::new();
    bad_tiff.extend_from_slice(b"II");
    bad_tiff.extend_from_slice(&42u16.to_le_bytes());
    bad_tiff.extend_from_slice(&8u32.to_le_bytes());
    let num_entries: u16 = 9;
    let pixel_offset = (8 + 2 + usize::from(num_entries) * 12 + 4) as u32;
    bad_tiff.extend_from_slice(&num_entries.to_le_bytes());
    let push_tag = |buf: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_tag(&mut bad_tiff, 256, 4, 1, 1); // ImageWidth = 1
    push_tag(&mut bad_tiff, 257, 4, 1, 1); // ImageLength = 1
    push_tag(&mut bad_tiff, 258, 3, 1, 8); // BitsPerSample = 8
    push_tag(&mut bad_tiff, 259, 3, 1, 1); // Compression = None
    push_tag(&mut bad_tiff, 262, 3, 1, 1); // Photometric = BlackIsZero
    push_tag(&mut bad_tiff, 273, 4, 1, pixel_offset); // StripOffsets
    push_tag(&mut bad_tiff, 278, 4, 1, 1); // RowsPerStrip = 1
    push_tag(&mut bad_tiff, 279, 4, 1, 1); // StripByteCounts = 1
    push_tag(&mut bad_tiff, 0x8769, 4, 1, 0); // ExifIFD offset = 0 (invalid)
    bad_tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    bad_tiff.push(0x80); // 1 grayscale pixel

    let tiff_v3 =
        inspect_bytes(&bad_tiff, "zero_subifd.tif", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(tiff_v3.format.format_type, "images");
    assert!(
        tiff_v3
            .diagnostics
            .iter()
            .any(|d| d.code == "exif_preflight_rejected"),
        "expected exif_preflight_rejected, got: {:?}",
        tiff_v3.diagnostics
    );
}
