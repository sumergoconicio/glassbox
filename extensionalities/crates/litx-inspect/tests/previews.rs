// Module: glassbox-inspect integration tests.
// File: previews.rs.
// Responsibility: Exercise embedded document previews and bounded five-format workbook preview contracts (V-AOE-03, V-AOE-06, V-AOE-07).
use glassbox_inspect::legacy_office::{
    EncryptionState, SheetDirectoryEntry, SheetKind, SheetVisibility, WorkbookSheetDirectory,
};
use glassbox_inspect::legacy_sheet::{
    LEGACY_SHEET_ENGINE, LegacyWorkbookFormat, MAX_PREVIEW_COLS, MAX_PREVIEW_ROWS,
    SheetOmissionReason, extract_legacy_workbook_preview, extract_legacy_workbook_preview_pinned,
    pair_directory_with_anydoc_blocks, pair_directory_with_anydoc_blocks_for_selection,
};
use glassbox_inspect::office_admission::{PinnedSource, TerminalOutcome};
use glassbox_inspect::reports::{
    Completeness, ContentOrigin, ExtractOptions, FactSource, NativeRange, NativeSelection,
    NativeUnit, OperationStatus,
};
use glassbox_inspect::selection::render_markdown;
use glassbox_inspect::{InspectOptions, extract, extract_transitional as inspect};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

#[test]
fn embedded_preview_under_edge_cap_is_byte_identical() {
    let output = fixture("../target/tests").join(format!(
        "embedded-{}.png",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    let r = inspect(
        &fixture("notes.odt"),
        &InspectOptions {
            thumbnail: Some(output.clone()),
            ..Default::default()
        },
    );
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let thumb = r.thumbnail.unwrap();
    assert_eq!(thumb.basis, "embedded");
    assert_eq!((thumb.width, thumb.height), (64, 40));
    let mut archive =
        zip::ZipArchive::new(std::fs::File::open(fixture("notes.odt")).unwrap()).unwrap();
    let mut expected = vec![];
    archive
        .by_name("Thumbnails/thumbnail.png")
        .unwrap()
        .read_to_end(&mut expected)
        .unwrap();
    assert_eq!(std::fs::read(output).unwrap(), expected);
}

#[test]
fn preview_limit_counts_unicode_scalars_and_does_not_limit_structure() {
    let r = inspect(
        &fixture("notes.odt"),
        &InspectOptions {
            max_chars: 4,
            max_units: 0,
            ..Default::default()
        },
    );
    assert_eq!(r.text.content, "Café");
    assert_eq!(r.text.chars, 4);
    assert!(r.text.truncated);
    assert!(r.counts.chars > 4);
    assert_eq!(r.counts.paragraphs, Some(2));
    assert!(r.preflight.is_empty());
}

#[test]
fn ebook_and_comic_covers_preserve_bytes_and_never_overwrite() {
    for name in ["native.epub", "native.mobi", "native.azw3", "pages.cbz"] {
        let output = fixture("../target/tests").join(format!(
            "cover-{name}-{}.png",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(output.parent().unwrap()).unwrap();
        let options = InspectOptions {
            thumbnail: Some(output.clone()),
            ..Default::default()
        };
        let r = inspect(&fixture(name), &options);
        assert!(r.errors.is_empty(), "{name}: {:?}", r.errors);
        let thumbnail = r.thumbnail.unwrap();
        assert_eq!((thumbnail.width, thumbnail.height), (64, 40));
        let first = std::fs::read(&output).unwrap();
        let expected = if name.ends_with("mobi") || name.ends_with("azw3") {
            let bytes = std::fs::read(fixture(name)).unwrap();
            let offset = u32::from_be_bytes(bytes[94..98].try_into().unwrap()) as usize;
            bytes[offset..].to_vec()
        } else {
            let mut zip =
                zip::ZipArchive::new(std::fs::File::open(fixture(name)).unwrap()).unwrap();
            let mut expected = vec![];
            zip.by_name(if name.ends_with("epub") {
                "Book/images/cover.png"
            } else {
                "02.png"
            })
            .unwrap()
            .read_to_end(&mut expected)
            .unwrap();
            expected
        };
        assert_eq!(first, expected);
        let repeated = inspect(&fixture(name), &options);
        assert!(repeated.errors.iter().any(|e| e.stage == "thumbnail"));
        assert_eq!(std::fs::read(output).unwrap(), first);
    }
}

// ---------------------------------------------------------------------------
// V-AOE-03 / V-AOE-06 / V-AOE-07: Five-Format Bounded Workbook Preview Suite
// ---------------------------------------------------------------------------

const NS_S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const NS_R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const NS_PKG: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const NS_CT: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const XLSX_CT: &str = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml";
const XLSM_CT: &str = "application/vnd.ms-excel.sheet.macroEnabled.main+xml";
const ODS_MIME: &str = "application/vnd.oasis.opendocument.spreadsheet";
const NS_O: &str = "urn:oasis:names:tc:opendocument:xmlns:office:1.0";
const NS_T: &str = "urn:oasis:names:tc:opendocument:xmlns:text:1.0";
const NS_TABLE: &str = "urn:oasis:names:tc:opendocument:xmlns:table:1.0";

/// Creates a unique scratch directory under `target/tests` for one test case.
///
/// Accepts a descriptive test `label`. Returns the created directory path.
fn workbook_scratch(label: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/previews-v-aoe-06")
        .join(format!("{label}-{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Writes an in-memory byte slice to a file inside `dir` and returns its path.
///
/// Accepts destination directory, filename, and raw bytes. Returns the written path.
fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Converts a 0-based column index to Excel A1 letters (`0 -> "A"`, `256 -> "IW"`).
///
/// Accepts a 0-based column index. Returns ASCII uppercase column letters.
fn col_letters(col_idx: usize) -> String {
    let mut n = col_idx + 1;
    let mut chars = Vec::new();
    while n > 0 {
        let rem = (n - 1) % 26;
        chars.push((b'A' + rem as u8) as char);
        n = (n - 1) / 26;
    }
    chars.reverse();
    chars.into_iter().collect()
}

/// Packs a ZIP archive in memory from `(entry_name, bytes)` pairs.
///
/// Accepts ordered `(name, payload)` pairs. Returns valid deterministic ZIP bytes.
fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default();
        for (name, body) in entries {
            zip.start_file(*name, opts).unwrap();
            zip.write_all(body).unwrap();
        }
        zip.finish().unwrap();
    }
    cursor.into_inner()
}

/// Specification for one synthetic OOXML (`.xlsx`/`.xlsm`) sheet entry.
struct OoxmlSheetSpec<'a> {
    name: &'a str,
    state: Option<&'a str>,
    is_chart: bool,
    rows: Vec<Vec<String>>,
    leading_blank_row: bool,
}

/// Builds a synthetic `.xlsx` or `.xlsm` package supporting visible, hidden, veryHidden,
/// chart, empty, and wide/tall worksheets.
///
/// Accepts the OOXML main-part content type and ordered sheet specifications. Returns
/// valid ZIP bytes.
fn build_ooxml_workbook(main_content_type: &str, sheets: &[OoxmlSheetSpec<'_>]) -> Vec<u8> {
    let mut sheet_defs = String::new();
    let mut rels = String::new();
    let mut overrides =
        format!(r#"<Override PartName="/xl/workbook.xml" ContentType="{main_content_type}"/>"#);
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();

    for (idx, sh) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let state_attr = match sh.state {
            Some(s) => format!(r#" state="{s}""#),
            None => String::new(),
        };
        sheet_defs.push_str(&format!(
            r#"<sheet name="{}" sheetId="{num}"{state_attr} r:id="{rid}"/>"#,
            sh.name
        ));
        if sh.is_chart {
            rels.push_str(&format!(
                r#"<Relationship Id="{rid}" Type="{NS_R}/chartsheet" Target="chartsheets/sheet{num}.xml"/>"#
            ));
            overrides.push_str(&format!(
                r#"<Override PartName="/xl/chartsheets/sheet{num}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.chartsheet+xml"/>"#
            ));
            parts.push((
                format!("xl/chartsheets/sheet{num}.xml"),
                format!(r#"<chartsheet xmlns="{NS_S}"/>"#).into_bytes(),
            ));
        } else {
            rels.push_str(&format!(
                r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.xml"/>"#
            ));
            overrides.push_str(&format!(
                r#"<Override PartName="/xl/worksheets/sheet{num}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>"#
            ));
            let mut rows_xml = String::new();
            let row_offset = usize::from(sh.leading_blank_row);
            if sh.leading_blank_row {
                rows_xml.push_str(r#"<row r="1"/>"#);
            }
            for (r_idx, row) in sh.rows.iter().enumerate() {
                let r_num = r_idx + 1 + row_offset;
                rows_xml.push_str(&format!(r#"<row r="{r_num}">"#));
                for (c_idx, val) in row.iter().enumerate() {
                    let cell_ref = format!("{}{}", col_letters(c_idx), r_num);
                    rows_xml.push_str(&format!(
                        r#"<c r="{cell_ref}" t="inlineStr"><is><t>{val}</t></is></c>"#
                    ));
                }
                rows_xml.push_str("</row>");
            }
            parts.push((
                format!("xl/worksheets/sheet{num}.xml"),
                format!(
                    r#"<worksheet xmlns="{NS_S}"><sheetData>{rows_xml}</sheetData></worksheet>"#
                )
                .into_bytes(),
            ));
        }
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
    );
    let wb_xml = format!(
        r#"<workbook xmlns="{NS_S}" xmlns:r="{NS_R}"><sheets>{sheet_defs}</sheets></workbook>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut owned_entries: Vec<(String, Vec<u8>)> = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        ("xl/workbook.xml".to_owned(), wb_xml.into_bytes()),
        (
            "xl/_rels/workbook.xml.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
    ];
    owned_entries.extend(parts);
    let borrowed: Vec<(&str, &[u8])> = owned_entries
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    build_zip(&borrowed)
}

/// Builds a synthetic `.ods` workbook from `(sheet_name, rows)` pairs.
///
/// Accepts ordered sheet definitions. Returns valid ODS ZIP bytes.
fn build_ods_workbook(sheets: &[(&str, Vec<Vec<String>>)]) -> Vec<u8> {
    let mut tables_xml = String::new();
    for (name, rows) in sheets {
        tables_xml.push_str(&format!(r#"<table:table table:name="{name}">"#));
        for row in rows {
            tables_xml.push_str("<table:table-row>");
            for val in row {
                tables_xml.push_str(&format!(
                    r#"<table:table-cell office:value-type="string"><text:p>{val}</text:p></table:table-cell>"#
                ));
            }
            tables_xml.push_str("</table:table-row>");
        }
        tables_xml.push_str("</table:table>");
    }
    let content_xml = format!(
        r#"<office:document-content xmlns:office="{NS_O}" xmlns:text="{NS_T}" xmlns:table="{NS_TABLE}"><office:body><office:spreadsheet>{tables_xml}</office:spreadsheet></office:body></office:document-content>"#
    );
    build_zip(&[
        ("mimetype", ODS_MIME.as_bytes()),
        ("content.xml", content_xml.as_bytes()),
    ])
}

/// Specification for one synthetic BIFF8 `.xls` sheet.
struct XlsSheetSpec<'a> {
    name: &'a str,
    state: u8,
    kind: &'a str, // "worksheet" | "chart" | "empty" | "unreadable"
    rows: Vec<Vec<String>>,
}

/// Packs one BIFF8 record `(type, len, body)`.
fn biff_rec(rec_type: u16, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&rec_type.to_le_bytes());
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// Builds a synthetic BIFF8 `.xls` OLE2 container readable by both `legacy_office` and `anydoc`.
///
/// Accepts sheet specs and an optional `FILEPASS` encryption sentinel. Returns OLE2 bytes.
fn build_xls_workbook(sheets: &[XlsSheetSpec<'_>], filepass_sentinel: Option<&str>) -> Vec<u8> {
    let mut sst_list: Vec<String> = Vec::new();
    let mut sst_index: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut total_refs = 0u32;

    for sh in sheets {
        if sh.kind == "worksheet" {
            for row in &sh.rows {
                for val in row {
                    if !sst_index.contains_key(val) {
                        let idx = sst_list.len() as u32;
                        sst_index.insert(val.clone(), idx);
                        sst_list.push(val.clone());
                    }
                    total_refs += 1;
                }
            }
        }
    }

    let mut sheet_blobs: Vec<Vec<u8>> = Vec::new();
    for sh in sheets {
        match sh.kind {
            "chart" => {
                let mut blob = Vec::new();
                let mut bof = [0u8; 16];
                bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
                bof[2..4].copy_from_slice(&0x0020u16.to_le_bytes()); // chart substream
                blob.extend(biff_rec(0x0809, &bof));
                blob.extend(biff_rec(0x000A, &[]));
                sheet_blobs.push(blob);
            }
            "unreadable" => {
                // Corrupt non-BOF bytes so both directory probe and anydoc classify unreadable.
                sheet_blobs.push(vec![0xFFu8; 12]);
            }
            _ => {
                let mut blob = Vec::new();
                let mut bof = [0u8; 16];
                bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
                bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes()); // worksheet substream
                blob.extend(biff_rec(0x0809, &bof));
                if sh.kind != "empty" {
                    for (r_idx, row) in sh.rows.iter().enumerate() {
                        for (c_idx, val) in row.iter().enumerate() {
                            let isst = sst_index[val];
                            let mut body = Vec::with_capacity(10);
                            body.extend_from_slice(&(r_idx as u16).to_le_bytes());
                            body.extend_from_slice(&(c_idx as u16).to_le_bytes());
                            body.extend_from_slice(&0u16.to_le_bytes());
                            body.extend_from_slice(&isst.to_le_bytes());
                            blob.extend(biff_rec(0x00FD, &body));
                        }
                    }
                }
                blob.extend(biff_rec(0x000A, &[]));
                sheet_blobs.push(blob);
            }
        }
    }

    // Build SST + CONTINUE records (split before 8000 bytes).
    let mut sst_records: Vec<Vec<u8>> = Vec::new();
    if !sst_list.is_empty() {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&total_refs.to_le_bytes());
        chunk.extend_from_slice(&(sst_list.len() as u32).to_le_bytes());
        let mut rec_type = 0x00FCu16;
        for s in &sst_list {
            let raw = s.as_bytes();
            let mut item = Vec::with_capacity(3 + raw.len());
            item.extend_from_slice(&(raw.len() as u16).to_le_bytes());
            item.push(0); // compressed Latin-1
            item.extend_from_slice(raw);
            if chunk.len() + item.len() > 8000 && !chunk.is_empty() {
                sst_records.push(biff_rec(rec_type, &chunk));
                chunk.clear();
                rec_type = 0x003C; // CONTINUE
            }
            chunk.extend_from_slice(&item);
        }
        if !chunk.is_empty() {
            sst_records.push(biff_rec(rec_type, &chunk));
        }
    }

    let mut wb_bof = [0u8; 16];
    wb_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    wb_bof[2..4].copy_from_slice(&0x0005u16.to_le_bytes());
    let mut prefix: Vec<Vec<u8>> = vec![
        biff_rec(0x0809, &wb_bof),
        biff_rec(0x0042, &1252u16.to_le_bytes()),
    ];
    if let Some(sentinel) = filepass_sentinel {
        let mut fp = vec![0x01, 0x00, 0x01, 0x00];
        fp.extend_from_slice(sentinel.as_bytes());
        prefix.push(biff_rec(0x002F, &fp));
    }

    let pack_bs = |offset: u32, sh: &XlsSheetSpec<'_>| -> Vec<u8> {
        let dt: u8 = if sh.kind == "chart" { 0x02 } else { 0x00 };
        let name_bytes = sh.name.as_bytes();
        let mut body = Vec::with_capacity(8 + name_bytes.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(sh.state & 0x03);
        body.push(dt);
        body.push(name_bytes.len() as u8);
        body.push(0); // compressed Latin-1
        body.extend_from_slice(name_bytes);
        biff_rec(0x0085, &body)
    };

    let dummy_bs_len: usize = sheets.iter().map(|sh| pack_bs(0, sh).len()).sum();
    let eof_rec = biff_rec(0x000A, &[]);
    let globals_len: usize = prefix.iter().map(Vec::len).sum::<usize>()
        + dummy_bs_len
        + sst_records.iter().map(Vec::len).sum::<usize>()
        + eof_rec.len();

    let mut stream = Vec::new();
    for rec in &prefix {
        stream.extend_from_slice(rec);
    }
    let mut cursor = globals_len as u32;
    for (sh, blob) in sheets.iter().zip(sheet_blobs.iter()) {
        stream.extend_from_slice(&pack_bs(cursor, sh));
        cursor += blob.len() as u32;
    }
    for rec in &sst_records {
        stream.extend_from_slice(rec);
    }
    stream.extend_from_slice(&eof_rec);
    for blob in &sheet_blobs {
        stream.extend_from_slice(blob);
    }

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("Workbook")
        .unwrap()
        .write_all(&stream)
        .unwrap();
    ole.into_inner().into_inner()
}

/// Packs one MS-XLSB binary record.
fn xlsb_rec(rec_id: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    if rec_id < 0x80 {
        out.push(rec_id as u8);
    } else {
        out.push((rec_id & 0x7F) as u8 | 0x80);
        out.push((rec_id >> 7) as u8);
    }
    let mut size = payload.len();
    loop {
        let low = (size & 0x7F) as u8;
        size >>= 7;
        if size == 0 {
            out.push(low);
            break;
        }
        out.push(low | 0x80);
    }
    out.extend_from_slice(payload);
    out
}

/// Encodes one MS-XLSB `XLWideString`.
fn xlsb_wstr(value: &str) -> Vec<u8> {
    let units: Vec<u16> = value.encode_utf16().collect();
    let mut out = (units.len() as u32).to_le_bytes().to_vec();
    for u in units {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out
}

/// Specification for one synthetic `.xlsb` sheet.
struct XlsbSheetSpec<'a> {
    name: &'a str,
    state: u32,
    kind: &'a str, // "worksheet" | "chart" | "empty" | "missing_part"
    rows: Vec<Vec<String>>,
}

/// Builds a synthetic `.xlsb` OPC ZIP package readable by both `legacy_office` and `anydoc`.
///
/// Accepts ordered sheet specifications. Returns valid XLSB ZIP bytes.
fn build_xlsb_workbook(sheets: &[XlsbSheetSpec<'_>]) -> Vec<u8> {
    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(xlsb_wstr(""));
    wb_recs.extend(xlsb_rec(153, &prop)); // BrtWbProp

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut parts: Vec<(String, Vec<u8>)> = Vec::new();

    for (idx, sh) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut p = Vec::new();
        p.extend_from_slice(&sh.state.to_le_bytes());
        p.extend_from_slice(&(num as u32).to_le_bytes());
        p.extend(xlsb_wstr(&rid));
        p.extend(xlsb_wstr(sh.name));
        wb_recs.extend(xlsb_rec(156, &p)); // BrtBundleSh

        if sh.kind == "chart" {
            rels.push_str(&format!(
                r#"<Relationship Id="{rid}" Type="{NS_R}/chartsheet" Target="chartsheets/sheet{num}.bin"/>"#
            ));
            parts.push((format!("xl/chartsheets/sheet{num}.bin"), Vec::new()));
            continue;
        }

        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));

        if sh.kind == "missing_part" {
            continue;
        }

        let mut s_recs = Vec::new();
        if sh.kind != "empty" {
            for (r_idx, row) in sh.rows.iter().enumerate() {
                let mut rh = (r_idx as u32).to_le_bytes().to_vec();
                rh.extend_from_slice(&[0u8; 13]);
                s_recs.extend(xlsb_rec(0, &rh)); // BrtRowHdr
                for (c_idx, val) in row.iter().enumerate() {
                    let mut cell = Vec::new();
                    cell.extend_from_slice(&(c_idx as u32).to_le_bytes());
                    cell.extend_from_slice(&0u32.to_le_bytes());
                    cell.extend(xlsb_wstr(val));
                    s_recs.extend(xlsb_rec(6, &cell)); // BrtCellSt
                }
            }
        }
        parts.push((format!("xl/worksheets/sheet{num}.bin"), s_recs));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut owned: Vec<(String, Vec<u8>)> = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    owned.extend(parts);
    let borrowed: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    build_zip(&borrowed)
}

/// Generates a rectangular grid of `row_count` rows by `col_count` columns.
fn grid_rows(row_count: usize, col_count: usize) -> Vec<Vec<String>> {
    let mut rows = Vec::with_capacity(row_count);
    for r in 0..row_count {
        let mut row = Vec::with_capacity(col_count);
        for c in 1..=col_count {
            if r == 0 {
                row.push(format!("C{c}"));
            } else {
                row.push(format!("R{r}C{c}"));
            }
        }
        rows.push(row);
    }
    rows
}

fn extract_with_selection(
    path: &Path,
    selection: NativeSelection,
) -> glassbox_inspect::reports::ExtractReport {
    extract(
        path,
        &ExtractOptions {
            selection,
            ..ExtractOptions::default()
        },
    )
}

/// V-AOE-06: All five workbook formats (`.xlsx`, `.xlsm`, `.ods`, `.xls`, `.xlsb`) preserve
/// original 1-based sheet ordinals, declared names, `derived_preview` provenance, and honest
/// partial coverage across full and selected sheets.
#[test]
fn v_aoe_06_five_format_workbook_previews_preserve_ordinals_names_and_provenance() {
    let dir = workbook_scratch("five-formats");
    let small_rows = grid_rows(4, 3);
    let tall_rows = grid_rows(8, 3);

    // 1. XLSX with hidden, chart, empty, and later visible sheet.
    let xlsx_bytes = build_ooxml_workbook(
        XLSX_CT,
        &[
            OoxmlSheetSpec {
                name: "Summary",
                state: None,
                is_chart: false,
                rows: tall_rows.clone(),
                leading_blank_row: false,
            },
            OoxmlSheetSpec {
                name: "HiddenSheet",
                state: Some("hidden"),
                is_chart: false,
                rows: small_rows.clone(),
                leading_blank_row: false,
            },
            OoxmlSheetSpec {
                name: "ChartTab",
                state: None,
                is_chart: true,
                rows: Vec::new(),
                leading_blank_row: false,
            },
            OoxmlSheetSpec {
                name: "EmptyTab",
                state: None,
                is_chart: false,
                rows: Vec::new(),
                leading_blank_row: false,
            },
            OoxmlSheetSpec {
                name: "Metrics",
                state: None,
                is_chart: false,
                rows: small_rows.clone(),
                leading_blank_row: false,
            },
        ],
    );
    let xlsx_path = write_bytes(&dir, "workbook_multi.xlsx", &xlsx_bytes);

    // Full XLSX extraction reports partial (Summary > 6 rows, HiddenSheet/ChartTab omitted).
    let xlsx_full = extract_with_selection(&xlsx_path, NativeSelection::All);
    assert_eq!(xlsx_full.status, OperationStatus::Partial);
    assert_eq!(xlsx_full.completeness, Completeness::Partial);
    assert_eq!(xlsx_full.selection.returned_indices, vec![1, 4, 5]);
    let summary_unit = &xlsx_full.content.units[0];
    assert_eq!(summary_unit.unit_index, 1);
    assert_eq!(summary_unit.unit, NativeUnit::Worksheet);
    assert_eq!(summary_unit.label.as_deref(), Some("Summary"));
    assert_eq!(summary_unit.rows.len(), MAX_PREVIEW_ROWS);
    assert_eq!(summary_unit.completeness, Completeness::Partial);
    assert_eq!(
        summary_unit.provenance[0].origin,
        ContentOrigin::DerivedPreview
    );
    assert_eq!(
        summary_unit.provenance[0].source,
        FactSource::DerivedPreview
    );
    assert!(
        xlsx_full
            .diagnostics
            .iter()
            .any(|d| d.message.contains("hidden worksheet omitted"))
    );
    assert!(
        xlsx_full
            .diagnostics
            .iter()
            .any(|d| d.message.contains("chart sheet omitted"))
    );

    // Frank selects sheet 5 ("Metrics") after hidden, chart, and empty sheets -> keeps ordinal 5!
    let xlsx_sel5 = extract_with_selection(
        &xlsx_path,
        NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 5, end: 5 }],
        },
    );
    assert_eq!(xlsx_sel5.status, OperationStatus::Complete);
    assert_eq!(xlsx_sel5.content.units.len(), 1);
    assert_eq!(xlsx_sel5.content.units[0].unit_index, 5);
    assert_eq!(xlsx_sel5.content.units[0].label.as_deref(), Some("Metrics"));
    assert_eq!(xlsx_sel5.content.units[0].rows.len(), 4);
    assert!(render_markdown(&xlsx_sel5).contains(r#"<sheet number="5" name="Metrics"/>"#));

    // 2. XLSM (within 6x256 -> complete exit 0).
    let xlsm_bytes = build_ooxml_workbook(
        XLSM_CT,
        &[
            OoxmlSheetSpec {
                name: "Budget",
                state: None,
                is_chart: false,
                rows: small_rows.clone(),
                leading_blank_row: false,
            },
            OoxmlSheetSpec {
                name: "Forecast",
                state: None,
                is_chart: false,
                rows: small_rows.clone(),
                leading_blank_row: false,
            },
        ],
    );
    let xlsm_path = write_bytes(&dir, "workbook_macro.xlsm", &xlsm_bytes);
    let xlsm_rep = extract_with_selection(&xlsm_path, NativeSelection::All);
    assert_eq!(xlsm_rep.status, OperationStatus::Complete);
    assert_eq!(xlsm_rep.content.units.len(), 2);
    assert_eq!(xlsm_rep.content.units[0].label.as_deref(), Some("Budget"));
    assert_eq!(xlsm_rep.content.units[1].unit_index, 2);
    assert_eq!(xlsm_rep.content.units[1].label.as_deref(), Some("Forecast"));
    assert_eq!(
        xlsm_rep.content.units[0].provenance[0].origin,
        ContentOrigin::DerivedPreview
    );

    // 3. ODS (tall sheet 1 -> partial, sheet 2 retains ordinal 2 and name "Notes").
    let ods_bytes = build_ods_workbook(&[
        ("Summary", tall_rows.clone()),
        ("Notes", small_rows.clone()),
    ]);
    let ods_path = write_bytes(&dir, "workbook_odf.ods", &ods_bytes);
    let ods_rep = extract_with_selection(&ods_path, NativeSelection::All);
    assert_eq!(ods_rep.status, OperationStatus::Partial);
    assert_eq!(ods_rep.content.units.len(), 2);
    assert_eq!(ods_rep.content.units[0].unit_index, 1);
    assert_eq!(ods_rep.content.units[0].rows.len(), MAX_PREVIEW_ROWS);
    assert_eq!(ods_rep.content.units[0].completeness, Completeness::Partial);
    assert_eq!(ods_rep.content.units[1].unit_index, 2);
    assert_eq!(ods_rep.content.units[1].rows.len(), 4);
    assert_eq!(ods_rep.content.units[1].completeness, Completeness::Exact);
    assert!(render_markdown(&ods_rep).contains(r#"<sheet number="2" name="Notes"/>"#));

    // 4. XLS with hidden, veryHidden, chart, empty, unreadable, and later visible sheet.
    let xls_bytes = build_xls_workbook(
        &[
            XlsSheetSpec {
                name: "Summary",
                state: 0,
                kind: "worksheet",
                rows: tall_rows.clone(),
            },
            XlsSheetSpec {
                name: "HiddenSheet",
                state: 1,
                kind: "worksheet",
                rows: small_rows.clone(),
            },
            XlsSheetSpec {
                name: "VeryHiddenSheet",
                state: 2,
                kind: "worksheet",
                rows: small_rows.clone(),
            },
            XlsSheetSpec {
                name: "ChartTab",
                state: 0,
                kind: "chart",
                rows: Vec::new(),
            },
            XlsSheetSpec {
                name: "EmptyTab",
                state: 0,
                kind: "empty",
                rows: Vec::new(),
            },
            XlsSheetSpec {
                name: "BrokenTab",
                state: 0,
                kind: "unreadable",
                rows: Vec::new(),
            },
            XlsSheetSpec {
                name: "Metrics",
                state: 0,
                kind: "worksheet",
                rows: small_rows.clone(),
            },
        ],
        None,
    );
    let xls_full =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, None).unwrap();
    assert_eq!(xls_full.engine, LEGACY_SHEET_ENGINE);
    assert!(xls_full.partial);
    assert_eq!(xls_full.directory.entries.len(), 7);
    assert_eq!(xls_full.previews.len(), 2);
    assert_eq!(xls_full.previews[0].sheet_index, 1);
    assert_eq!(xls_full.previews[0].sheet_name, "Summary");
    assert_eq!(xls_full.previews[0].rows.len(), MAX_PREVIEW_ROWS);
    assert!(xls_full.previews[0].truncated_rows);
    assert_eq!(xls_full.previews[0].total_observed_rows, 8);
    assert_eq!(xls_full.previews[1].sheet_index, 7);
    assert_eq!(xls_full.previews[1].sheet_name, "Metrics");
    assert_eq!(xls_full.previews[1].rows.len(), 4);
    assert!(!xls_full.previews[1].truncated_rows);

    let omission_map: Vec<(usize, SheetOmissionReason)> = xls_full
        .omissions
        .iter()
        .map(|o| (o.sheet_index, o.reason))
        .collect();
    assert_eq!(
        omission_map,
        vec![
            (2, SheetOmissionReason::Hidden),
            (3, SheetOmissionReason::VeryHidden),
            (4, SheetOmissionReason::Chart),
            (5, SheetOmissionReason::Empty),
            (6, SheetOmissionReason::Unreadable),
        ]
    );

    // Derived preview provenance via ContentUnit projection.
    let xls_unit = xls_full.previews[0].to_content_unit();
    assert_eq!(xls_unit.unit_index, 1);
    assert_eq!(xls_unit.unit, NativeUnit::Worksheet);
    assert_eq!(xls_unit.label.as_deref(), Some("Summary"));
    assert_eq!(xls_unit.provenance[0].origin, ContentOrigin::DerivedPreview);
    assert_eq!(xls_unit.provenance[0].source, FactSource::DerivedPreview);
    assert_eq!(xls_unit.completeness, Completeness::Partial);

    // Frank selects ONLY sheet 7 ("Metrics") -> exact ordinal 7, complete, zero omissions!
    let xls_sel7 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, Some(&[7])).unwrap();
    assert!(!xls_sel7.partial);
    assert!(xls_sel7.omissions.is_empty());
    assert_eq!(xls_sel7.previews.len(), 1);
    assert_eq!(xls_sel7.previews[0].sheet_index, 7);
    assert_eq!(xls_sel7.previews[0].sheet_name, "Metrics");

    // Frank selects sheets 2 (Hidden), 4 (Chart), and 7 (Metrics) -> partial with accurate omissions.
    let xls_sel_mix =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, Some(&[2, 4, 7]))
            .unwrap();
    assert!(xls_sel_mix.partial);
    assert_eq!(xls_sel_mix.previews.len(), 1);
    assert_eq!(xls_sel_mix.previews[0].sheet_index, 7);
    assert_eq!(
        xls_sel_mix
            .omissions
            .iter()
            .map(|o| (o.sheet_index, o.reason))
            .collect::<Vec<_>>(),
        vec![
            (2, SheetOmissionReason::Hidden),
            (4, SheetOmissionReason::Chart),
        ]
    );

    // 5. XLSB with hidden, chart, empty, missing part, and later visible sheet.
    let xlsb_bytes = build_xlsb_workbook(&[
        XlsbSheetSpec {
            name: "Summary",
            state: 0,
            kind: "worksheet",
            rows: tall_rows,
        },
        XlsbSheetSpec {
            name: "HiddenData",
            state: 1,
            kind: "worksheet",
            rows: small_rows.clone(),
        },
        XlsbSheetSpec {
            name: "ChartSheet",
            state: 0,
            kind: "chart",
            rows: Vec::new(),
        },
        XlsbSheetSpec {
            name: "EmptyData",
            state: 0,
            kind: "empty",
            rows: Vec::new(),
        },
        XlsbSheetSpec {
            name: "MissingSheet",
            state: 0,
            kind: "missing_part",
            rows: Vec::new(),
        },
        XlsbSheetSpec {
            name: "Details",
            state: 0,
            kind: "worksheet",
            rows: small_rows,
        },
    ]);
    let xlsb_path = write_bytes(&dir, "workbook_multi.xlsb", &xlsb_bytes);
    let pinned = PinnedSource::open(&xlsb_path).unwrap();
    let xlsb_full =
        extract_legacy_workbook_preview_pinned(LegacyWorkbookFormat::Xlsb, &pinned, None).unwrap();
    assert!(xlsb_full.partial);
    assert_eq!(xlsb_full.previews.len(), 2);
    assert_eq!(xlsb_full.previews[0].sheet_index, 1);
    assert_eq!(xlsb_full.previews[0].sheet_name, "Summary");
    assert_eq!(xlsb_full.previews[0].rows.len(), MAX_PREVIEW_ROWS);
    assert!(xlsb_full.previews[0].truncated_rows);
    assert_eq!(xlsb_full.previews[1].sheet_index, 6);
    assert_eq!(xlsb_full.previews[1].sheet_name, "Details");
    assert_eq!(xlsb_full.previews[1].rows.len(), 4);
    assert_eq!(
        xlsb_full
            .omissions
            .iter()
            .map(|o| (o.sheet_index, o.reason))
            .collect::<Vec<_>>(),
        vec![
            (2, SheetOmissionReason::Hidden),
            (3, SheetOmissionReason::Chart),
            (4, SheetOmissionReason::Empty),
            (5, SheetOmissionReason::Unreadable),
        ]
    );
}

/// V-AOE-06: Single-sheet XLS and XLSB direct-bind bare lone tables when directory has 1 entry,
/// and reject bare lone tables when directory has 2+ entries (never guessing ownership!).
#[test]
fn v_aoe_06_single_sheet_direct_bind_and_multi_entry_bare_table_rejection() {
    let rows = grid_rows(4, 3);

    // Real single-sheet XLS -> anydoc emits bare lone Block::Table -> direct-binds to index 1.
    let single_xls = build_xls_workbook(
        &[XlsSheetSpec {
            name: "SingleBudget",
            state: 0,
            kind: "worksheet",
            rows: rows.clone(),
        }],
        None,
    );
    let res_xls =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &single_xls, None).unwrap();
    assert!(!res_xls.partial);
    assert!(res_xls.omissions.is_empty());
    assert_eq!(res_xls.previews.len(), 1);
    assert_eq!(res_xls.previews[0].sheet_index, 1);
    assert_eq!(res_xls.previews[0].sheet_name, "SingleBudget");
    assert_eq!(res_xls.previews[0].rows.len(), 4);

    // Real single-sheet XLSB -> direct-binds to index 1.
    let single_xlsb = build_xlsb_workbook(&[XlsbSheetSpec {
        name: "SingleBinary",
        state: 0,
        kind: "worksheet",
        rows: rows.clone(),
    }]);
    let res_xlsb =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &single_xlsb, None).unwrap();
    assert!(!res_xlsb.partial);
    assert!(res_xlsb.omissions.is_empty());
    assert_eq!(res_xlsb.previews.len(), 1);
    assert_eq!(res_xlsb.previews[0].sheet_index, 1);
    assert_eq!(res_xlsb.previews[0].sheet_name, "SingleBinary");

    // Real 2-entry XLS (1 visible + 1 hidden): anydoc emits a bare lone table (no heading),
    // and ADR-002 forbids bare direct-binding whenever directory.entries.len() != 1!
    let two_entry_xls = build_xls_workbook(
        &[
            XlsSheetSpec {
                name: "VisibleTab",
                state: 0,
                kind: "worksheet",
                rows: rows.clone(),
            },
            XlsSheetSpec {
                name: "HiddenTab",
                state: 1,
                kind: "worksheet",
                rows,
            },
        ],
        None,
    );
    let res_two =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &two_entry_xls, None).unwrap();
    assert!(res_two.partial);
    assert!(res_two.previews.is_empty());
    assert!(
        res_two
            .omissions
            .iter()
            .any(|o| o.reason == SheetOmissionReason::UnmatchedTable)
    );
}

/// V-AOE-06: Duplicate case-insensitive sheet names and non-monotonic heading/table sequences
/// are rejected fail-closed without misattributing rows.
#[test]
fn v_aoe_06_duplicate_names_and_non_monotonic_order_are_rejected_fail_closed() {
    let rows = grid_rows(3, 2);

    // Real XLS containing case-insensitive duplicate sheet names ("Sales" and "sales").
    let dup_xls = build_xls_workbook(
        &[
            XlsSheetSpec {
                name: "Sales",
                state: 0,
                kind: "worksheet",
                rows: rows.clone(),
            },
            XlsSheetSpec {
                name: "sales",
                state: 0,
                kind: "worksheet",
                rows: rows.clone(),
            },
            XlsSheetSpec {
                name: "UniqueTail",
                state: 0,
                kind: "worksheet",
                rows,
            },
        ],
        None,
    );
    let dup_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &dup_xls, None).unwrap();
    assert!(dup_res.partial);
    // Only the unique tail sheet (ordinal 3) may be paired; both duplicates are rejected!
    assert_eq!(dup_res.previews.len(), 1);
    assert_eq!(dup_res.previews[0].sheet_index, 3);
    assert_eq!(dup_res.previews[0].sheet_name, "UniqueTail");
    let ambig: Vec<usize> = dup_res
        .omissions
        .iter()
        .filter(|o| o.reason == SheetOmissionReason::AmbiguousName)
        .map(|o| o.sheet_index)
        .collect();
    assert_eq!(ambig, vec![1, 2]);

    // Non-monotonic heading/table sequence rejected cleanly.
    let directory = WorkbookSheetDirectory {
        entries: vec![
            SheetDirectoryEntry {
                index: 1,
                name: "First".to_owned(),
                visibility: SheetVisibility::Visible,
                kind: SheetKind::Worksheet,
            },
            SheetDirectoryEntry {
                index: 2,
                name: "Second".to_owned(),
                visibility: SheetVisibility::Visible,
                kind: SheetKind::Worksheet,
            },
            SheetDirectoryEntry {
                index: 3,
                name: "Third".to_owned(),
                visibility: SheetVisibility::Visible,
                kind: SheetKind::Worksheet,
            },
        ],
        encrypted: EncryptionState::None,
    };
    let table = |val: &str| {
        anydoc::model::Table::from_rows(
            vec![
                vec![anydoc::model::Cell::from_inlines(vec![
                    anydoc::model::Inline::plain("H"),
                ])],
                vec![anydoc::model::Cell::from_inlines(vec![
                    anydoc::model::Inline::plain(val),
                ])],
            ],
            1,
            anydoc::model::TableKind::Data,
        )
    };
    let blocks = vec![
        anydoc::model::Block::heading(2, vec![anydoc::model::Inline::plain("Third")]),
        anydoc::model::Block::Table(table("T3")),
        anydoc::model::Block::heading(2, vec![anydoc::model::Inline::plain("First")]),
        anydoc::model::Block::Table(table("T1")),
    ];
    let mono = pair_directory_with_anydoc_blocks(&directory, &blocks);
    assert!(mono.partial);
    assert_eq!(mono.previews.len(), 1);
    assert_eq!(mono.previews[0].sheet_index, 3);
    assert!(
        mono.omissions
            .iter()
            .any(|o| { o.sheet_index == 1 && o.reason == SheetOmissionReason::NonMonotonicOrder })
    );
}

/// V-AOE-06: Exact 6 vs 7 non-empty row boundary and exact 256 vs 257 column boundary
/// hold uniformly across modern (`.xlsx`, `.ods`) and binary (`.xls`, `.xlsb`) workbooks.
#[test]
fn v_aoe_06_exact_six_seven_row_and_256_257_column_boundaries() {
    let dir = workbook_scratch("exact-boundaries");

    let rows_6x3 = grid_rows(6, 3);
    let rows_7x3 = grid_rows(7, 3);
    let rows_2x256 = grid_rows(2, 256);
    let rows_2x257 = grid_rows(2, 257);

    // --- XLSX: 6 rows (even with leading blank row) = complete; 7 rows = partial (capped at 6) ---
    let xlsx_6 = write_bytes(
        &dir,
        "rows6.xlsx",
        &build_ooxml_workbook(
            XLSX_CT,
            &[OoxmlSheetSpec {
                name: "SixRows",
                state: None,
                is_chart: false,
                rows: rows_6x3.clone(),
                leading_blank_row: true,
            }],
        ),
    );
    let rep_xlsx_6 = extract_with_selection(&xlsx_6, NativeSelection::All);
    assert_eq!(rep_xlsx_6.status, OperationStatus::Complete);
    assert_eq!(rep_xlsx_6.content.units[0].rows.len(), 6);
    assert_eq!(
        rep_xlsx_6.content.units[0].completeness,
        Completeness::Exact
    );

    let xlsx_7 = write_bytes(
        &dir,
        "rows7.xlsx",
        &build_ooxml_workbook(
            XLSX_CT,
            &[OoxmlSheetSpec {
                name: "SevenRows",
                state: None,
                is_chart: false,
                rows: rows_7x3.clone(),
                leading_blank_row: false,
            }],
        ),
    );
    let rep_xlsx_7 = extract_with_selection(&xlsx_7, NativeSelection::All);
    assert_eq!(rep_xlsx_7.status, OperationStatus::Partial);
    assert_eq!(rep_xlsx_7.content.units[0].rows.len(), 6);
    assert_eq!(
        rep_xlsx_7.content.units[0].completeness,
        Completeness::Partial
    );

    // --- XLSX: 256 cols = complete; 257 cols = partial (capped at 256) ---
    let xlsx_256 = write_bytes(
        &dir,
        "cols256.xlsx",
        &build_ooxml_workbook(
            XLSX_CT,
            &[OoxmlSheetSpec {
                name: "Cols256",
                state: None,
                is_chart: false,
                rows: rows_2x256.clone(),
                leading_blank_row: false,
            }],
        ),
    );
    let rep_xlsx_256 = extract_with_selection(&xlsx_256, NativeSelection::All);
    assert_eq!(rep_xlsx_256.status, OperationStatus::Complete);
    assert_eq!(rep_xlsx_256.content.units[0].rows[0].values.len(), 256);
    assert_eq!(
        rep_xlsx_256.content.units[0].completeness,
        Completeness::Exact
    );

    let xlsx_257 = write_bytes(
        &dir,
        "cols257.xlsx",
        &build_ooxml_workbook(
            XLSX_CT,
            &[OoxmlSheetSpec {
                name: "Cols257",
                state: None,
                is_chart: false,
                rows: rows_2x257.clone(),
                leading_blank_row: false,
            }],
        ),
    );
    let rep_xlsx_257 = extract_with_selection(&xlsx_257, NativeSelection::All);
    assert_eq!(rep_xlsx_257.status, OperationStatus::Partial);
    assert_eq!(rep_xlsx_257.content.units[0].rows[0].values.len(), 256);
    assert_eq!(
        rep_xlsx_257.content.units[0].completeness,
        Completeness::Partial
    );

    // --- ODS: 6 vs 7 rows and 256 vs 257 cols ---
    let ods_6 = write_bytes(
        &dir,
        "rows6.ods",
        &build_ods_workbook(&[("S6", rows_6x3.clone())]),
    );
    let rep_ods_6 = extract_with_selection(&ods_6, NativeSelection::All);
    assert_eq!(rep_ods_6.status, OperationStatus::Complete);
    assert_eq!(rep_ods_6.content.units[0].rows.len(), 6);

    let ods_7 = write_bytes(
        &dir,
        "rows7.ods",
        &build_ods_workbook(&[("S7", rows_7x3.clone())]),
    );
    let rep_ods_7 = extract_with_selection(&ods_7, NativeSelection::All);
    assert_eq!(rep_ods_7.status, OperationStatus::Partial);
    assert_eq!(rep_ods_7.content.units[0].rows.len(), 6);

    let ods_256 = write_bytes(
        &dir,
        "cols256.ods",
        &build_ods_workbook(&[("C256", rows_2x256.clone())]),
    );
    let rep_ods_256 = extract_with_selection(&ods_256, NativeSelection::All);
    assert_eq!(rep_ods_256.status, OperationStatus::Complete);
    assert_eq!(rep_ods_256.content.units[0].rows[0].values.len(), 256);

    let ods_257 = write_bytes(
        &dir,
        "cols257.ods",
        &build_ods_workbook(&[("C257", rows_2x257.clone())]),
    );
    let rep_ods_257 = extract_with_selection(&ods_257, NativeSelection::All);
    assert_eq!(rep_ods_257.status, OperationStatus::Partial);
    assert_eq!(rep_ods_257.content.units[0].rows[0].values.len(), 256);

    // --- XLS: 6 vs 7 rows and 256 cols ---
    let xls_6 = build_xls_workbook(
        &[XlsSheetSpec {
            name: "S6",
            state: 0,
            kind: "worksheet",
            rows: rows_6x3.clone(),
        }],
        None,
    );
    let res_xls_6 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_6, None).unwrap();
    assert!(!res_xls_6.partial);
    assert_eq!(res_xls_6.previews[0].rows.len(), 6);
    assert!(!res_xls_6.previews[0].truncated_rows);

    let xls_7 = build_xls_workbook(
        &[XlsSheetSpec {
            name: "S7",
            state: 0,
            kind: "worksheet",
            rows: rows_7x3.clone(),
        }],
        None,
    );
    let res_xls_7 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_7, None).unwrap();
    assert!(res_xls_7.partial);
    assert_eq!(res_xls_7.previews[0].rows.len(), 6);
    assert!(res_xls_7.previews[0].truncated_rows);
    assert_eq!(res_xls_7.previews[0].total_observed_rows, 7);

    let xls_256 = build_xls_workbook(
        &[XlsSheetSpec {
            name: "C256",
            state: 0,
            kind: "worksheet",
            rows: rows_2x256.clone(),
        }],
        None,
    );
    let res_xls_256 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_256, None).unwrap();
    assert!(!res_xls_256.partial);
    assert_eq!(res_xls_256.previews[0].rows[0].len(), MAX_PREVIEW_COLS);
    assert!(!res_xls_256.previews[0].truncated_cols);

    // --- XLSB: 6 vs 7 rows and 256 vs 257 cols ---
    let xlsb_6 = build_xlsb_workbook(&[XlsbSheetSpec {
        name: "S6",
        state: 0,
        kind: "worksheet",
        rows: rows_6x3,
    }]);
    let res_xlsb_6 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_6, None).unwrap();
    assert!(!res_xlsb_6.partial);
    assert_eq!(res_xlsb_6.previews[0].rows.len(), 6);
    assert!(!res_xlsb_6.previews[0].truncated_rows);

    let xlsb_7 = build_xlsb_workbook(&[XlsbSheetSpec {
        name: "S7",
        state: 0,
        kind: "worksheet",
        rows: rows_7x3,
    }]);
    let res_xlsb_7 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_7, None).unwrap();
    assert!(res_xlsb_7.partial);
    assert_eq!(res_xlsb_7.previews[0].rows.len(), 6);
    assert!(res_xlsb_7.previews[0].truncated_rows);

    let xlsb_256 = build_xlsb_workbook(&[XlsbSheetSpec {
        name: "C256",
        state: 0,
        kind: "worksheet",
        rows: rows_2x256,
    }]);
    let res_xlsb_256 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_256, None).unwrap();
    assert!(!res_xlsb_256.partial);
    assert_eq!(res_xlsb_256.previews[0].rows[0].len(), 256);
    assert!(!res_xlsb_256.previews[0].truncated_cols);

    let xlsb_257 = build_xlsb_workbook(&[XlsbSheetSpec {
        name: "C257",
        state: 0,
        kind: "worksheet",
        rows: rows_2x257,
    }]);
    let res_xlsb_257 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_257, None).unwrap();
    assert!(res_xlsb_257.partial);
    assert_eq!(res_xlsb_257.previews[0].rows[0].len(), 256);
    assert!(res_xlsb_257.previews[0].truncated_cols);
    assert_eq!(res_xlsb_257.previews[0].total_observed_cols, 257);

    // Pure pairing check for 257-column table with blank whitespace row interspersed among 6 data rows.
    let single_dir = WorkbookSheetDirectory {
        entries: vec![SheetDirectoryEntry {
            index: 1,
            name: "WideAndSparse".to_owned(),
            visibility: SheetVisibility::Visible,
            kind: SheetKind::Worksheet,
        }],
        encrypted: EncryptionState::None,
    };
    let mut wide_grid = Vec::new();
    for r in 0..6 {
        wide_grid.push(
            (1..=257)
                .map(|c| {
                    anydoc::model::Cell::from_inlines(vec![anydoc::model::Inline::plain(format!(
                        "R{r}C{c}"
                    ))])
                })
                .collect(),
        );
        if r == 2 {
            // Blank whitespace row must be filtered out and not consume one of the 6 non-empty rows.
            wide_grid.push(vec![anydoc::model::Cell::from_inlines(vec![
                anydoc::model::Inline::plain("   "),
            ])]);
        }
    }
    let wide_table = anydoc::model::Table::from_rows(wide_grid, 1, anydoc::model::TableKind::Data);
    let paired_wide = pair_directory_with_anydoc_blocks_for_selection(
        &single_dir,
        &[anydoc::model::Block::Table(wide_table)],
        LegacyWorkbookFormat::Xls,
        None,
    );
    assert!(paired_wide.partial);
    assert_eq!(paired_wide.previews[0].rows.len(), 6);
    assert!(!paired_wide.previews[0].truncated_rows);
    assert!(paired_wide.previews[0].truncated_cols);
    assert_eq!(paired_wide.previews[0].rows[0].len(), 256);
}

/// V-AOE-07: Confirmed BIFF8 `FILEPASS` encryption and OLE2 `EncryptedPackage` stop legacy
/// workbook extraction BEFORE `anydoc` runs and never leak sentinel bytes.
#[test]
fn v_aoe_07_encrypted_xls_and_xlsb_stop_before_anydoc_without_leaking_sentinel() {
    let dir = workbook_scratch("encrypted-legacy");
    let sentinel = "SECRET_XLS_FILEPASS_SENTINEL_9001";

    let locked_xls = build_xls_workbook(
        &[XlsSheetSpec {
            name: "LockedTab",
            state: 0,
            kind: "worksheet",
            rows: grid_rows(3, 2),
        }],
        Some(sentinel),
    );
    let err =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &locked_xls, None).unwrap_err();
    assert!(
        matches!(err, TerminalOutcome::ConfirmedEncrypted { .. }),
        "expected ConfirmedEncrypted, got {err:?}"
    );
    assert!(
        !err.message().contains(sentinel),
        "diagnostic leaked FILEPASS sentinel: {}",
        err.message()
    );

    // Also verify pinned-descriptor entry point stops before anydoc.
    let xls_path = write_bytes(&dir, "locked.xls", &locked_xls);
    let pinned_xls = PinnedSource::open(&xls_path).unwrap();
    let pinned_err =
        extract_legacy_workbook_preview_pinned(LegacyWorkbookFormat::Xls, &pinned_xls, None)
            .unwrap_err();
    assert!(matches!(
        pinned_err,
        TerminalOutcome::ConfirmedEncrypted { .. }
    ));
    assert!(!pinned_err.message().contains(sentinel));

    // Encrypted OOXML/XLSB wrapped in OLE2 (`EncryptedPackage` + `EncryptionInfo`).
    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("EncryptionInfo")
        .unwrap()
        .write_all(b"\x04\x00\x04\x00")
        .unwrap();
    ole.create_stream("EncryptedPackage")
        .unwrap()
        .write_all(format!("LOCKED:{sentinel}").as_bytes())
        .unwrap();
    let locked_xlsb = ole.into_inner().into_inner();
    let err_xlsb = extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &locked_xlsb, None)
        .unwrap_err();
    assert!(matches!(
        err_xlsb,
        TerminalOutcome::ConfirmedEncrypted { .. }
    ));
    assert!(!err_xlsb.message().contains(sentinel));

    let xlsb_path = write_bytes(&dir, "locked.xlsb", &locked_xlsb);
    let pinned_xlsb = PinnedSource::open(&xlsb_path).unwrap();
    let pinned_err_xlsb =
        extract_legacy_workbook_preview_pinned(LegacyWorkbookFormat::Xlsb, &pinned_xlsb, None)
            .unwrap_err();
    assert!(matches!(
        pinned_err_xlsb,
        TerminalOutcome::ConfirmedEncrypted { .. }
    ));
    assert!(!pinned_err_xlsb.message().contains(sentinel));
}
