// Module: glassbox-inspect integration tests.
// File: previews.rs.
// Responsibility: Exercise embedded document previews and bounded five-format workbook preview contracts (V-AOE-03, V-AOE-06, V-AOE-07).
use glassbox_inspect::legacy_office::{
    EncryptionState, SheetDirectoryEntry, SheetKind, SheetVisibility, WorkbookSheetDirectory,
};
use glassbox_inspect::legacy_sheet::{
    LEGACY_SHEET_ENGINE, LegacyWorkbookError, LegacyWorkbookFormat, MAX_PREVIEW_COLS,
    MAX_PREVIEW_ROWS, SheetOmissionReason, extract_legacy_workbook_preview,
    extract_legacy_workbook_preview_budgeted, extract_legacy_workbook_preview_pinned,
    extract_legacy_workbook_preview_pinned_budgeted, pair_directory_with_anydoc_blocks,
    pair_directory_with_anydoc_blocks_for_selection,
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
    assert_eq!(
        xls_full.previews[0].total_observed_rows,
        MAX_PREVIEW_ROWS + 1
    );
    assert_eq!(xls_full.anydoc_calls, 2);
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

    // Frank selects ONLY sheet 7 ("Metrics") -> exact ordinal 7, complete, zero omissions, 1 anydoc call!
    let xls_sel7 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, Some(&[7])).unwrap();
    assert!(!xls_sel7.partial);
    assert!(xls_sel7.omissions.is_empty());
    assert_eq!(xls_sel7.anydoc_calls, 1);
    assert_eq!(xls_sel7.previews.len(), 1);
    assert_eq!(xls_sel7.previews[0].sheet_index, 7);
    assert_eq!(xls_sel7.previews[0].sheet_name, "Metrics");

    // Selecting ONLY hidden/chart/empty/unreadable ordinals makes ZERO anydoc calls (AOE-13)!
    let xls_sel_omitted = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xls,
        &xls_bytes,
        Some(&[2, 3, 4, 5, 6]),
    )
    .unwrap();
    assert!(xls_sel_omitted.partial);
    assert!(xls_sel_omitted.previews.is_empty());
    assert_eq!(xls_sel_omitted.anydoc_calls, 0);
    assert_eq!(xls_sel_omitted.omissions.len(), 5);

    // Frank selects sheets 2 (Hidden), 4 (Chart), and 7 (Metrics) -> partial with accurate omissions, 1 call.
    let xls_sel_mix =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, Some(&[2, 4, 7]))
            .unwrap();
    assert!(xls_sel_mix.partial);
    assert_eq!(xls_sel_mix.anydoc_calls, 1);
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
    assert_eq!(xlsb_full.anydoc_calls, 2);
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
    assert_eq!(res_xls.anydoc_calls, 1);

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
    assert_eq!(res_xlsb.anydoc_calls, 1);
    assert_eq!(res_xlsb.previews.len(), 1);
    assert_eq!(res_xlsb.previews[0].sheet_index, 1);
    assert_eq!(res_xlsb.previews[0].sheet_name, "SingleBinary");

    // ADR-002 pure pairing rule: pair_directory_with_anydoc_blocks STILL rejects a bare lone table
    // when directory.entries.len() != 1 (never guessing ownership!).
    let two_entry_dir = WorkbookSheetDirectory {
        entries: vec![
            SheetDirectoryEntry {
                index: 1,
                name: "VisibleTab".to_owned(),
                visibility: SheetVisibility::Visible,
                kind: SheetKind::Worksheet,
            },
            SheetDirectoryEntry {
                index: 2,
                name: "HiddenTab".to_owned(),
                visibility: SheetVisibility::Hidden,
                kind: SheetKind::Worksheet,
            },
        ],
        encrypted: EncryptionState::None,
    };
    let bare_table = anydoc::model::Table::from_rows(
        vec![vec![anydoc::model::Cell::from_inlines(vec![
            anydoc::model::Inline::plain("V"),
        ])]],
        1,
        anydoc::model::TableKind::Data,
    );
    let rej_bare = pair_directory_with_anydoc_blocks(
        &two_entry_dir,
        &[anydoc::model::Block::Table(bare_table)],
    );
    assert!(rej_bare.partial);
    assert!(rej_bare.previews.is_empty());
    assert_eq!(rej_bare.anydoc_calls, 0);
    assert!(
        rej_bare
            .omissions
            .iter()
            .any(|o| o.reason == SheetOmissionReason::UnmatchedTable)
    );

    // AOE-04: Bounded per-sheet isolation extracts the sole visible tab with exact original 1-based
    // ordinal and accurate hidden omission for BOTH visible-first and hidden-first XLS & XLSB!
    // 1. XLS visible-first: [VisibleTab (1), HiddenTab (2)]
    let xls_vis_first = build_xls_workbook(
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
                rows: rows.clone(),
            },
        ],
        None,
    );
    let res_xls_vf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_vis_first, None).unwrap();
    assert!(res_xls_vf.partial);
    assert_eq!(res_xls_vf.anydoc_calls, 1);
    assert_eq!(res_xls_vf.previews.len(), 1);
    assert_eq!(res_xls_vf.previews[0].sheet_index, 1);
    assert_eq!(res_xls_vf.previews[0].sheet_name, "VisibleTab");
    assert_eq!(res_xls_vf.previews[0].rows.len(), 4);
    assert_eq!(res_xls_vf.omissions.len(), 1);
    assert_eq!(res_xls_vf.omissions[0].sheet_index, 2);
    assert_eq!(res_xls_vf.omissions[0].reason, SheetOmissionReason::Hidden);

    // Selecting ordinal 1 directly succeeds completely with zero omissions.
    let res_xls_vf_sel1 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_vis_first, Some(&[1]))
            .unwrap();
    assert!(!res_xls_vf_sel1.partial);
    assert_eq!(res_xls_vf_sel1.anydoc_calls, 1);
    assert_eq!(res_xls_vf_sel1.previews.len(), 1);
    assert_eq!(res_xls_vf_sel1.previews[0].sheet_index, 1);
    assert_eq!(res_xls_vf_sel1.previews[0].sheet_name, "VisibleTab");

    // 2. XLS hidden-first: [HiddenTab (1), VisibleTab (2)]
    let xls_hid_first = build_xls_workbook(
        &[
            XlsSheetSpec {
                name: "HiddenTab",
                state: 1,
                kind: "worksheet",
                rows: rows.clone(),
            },
            XlsSheetSpec {
                name: "VisibleTab",
                state: 0,
                kind: "worksheet",
                rows: rows.clone(),
            },
        ],
        None,
    );
    let res_xls_hf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_hid_first, None).unwrap();
    assert!(res_xls_hf.partial);
    assert_eq!(res_xls_hf.anydoc_calls, 1);
    assert_eq!(res_xls_hf.previews.len(), 1);
    assert_eq!(res_xls_hf.previews[0].sheet_index, 2);
    assert_eq!(res_xls_hf.previews[0].sheet_name, "VisibleTab");
    assert_eq!(res_xls_hf.previews[0].rows.len(), 4);
    assert_eq!(res_xls_hf.omissions.len(), 1);
    assert_eq!(res_xls_hf.omissions[0].sheet_index, 1);
    assert_eq!(res_xls_hf.omissions[0].reason, SheetOmissionReason::Hidden);

    // Selecting ordinal 2 directly preserves ordinal 2 with zero omissions!
    let res_xls_hf_sel2 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_hid_first, Some(&[2]))
            .unwrap();
    assert!(!res_xls_hf_sel2.partial);
    assert!(res_xls_hf_sel2.omissions.is_empty());
    assert_eq!(res_xls_hf_sel2.anydoc_calls, 1);
    assert_eq!(res_xls_hf_sel2.previews.len(), 1);
    assert_eq!(res_xls_hf_sel2.previews[0].sheet_index, 2);
    assert_eq!(res_xls_hf_sel2.previews[0].sheet_name, "VisibleTab");

    // 3. XLSB visible-first: [VisibleTab (1), HiddenTab (2)]
    let xlsb_vis_first = build_xlsb_workbook(&[
        XlsbSheetSpec {
            name: "VisibleTab",
            state: 0,
            kind: "worksheet",
            rows: rows.clone(),
        },
        XlsbSheetSpec {
            name: "HiddenTab",
            state: 1,
            kind: "worksheet",
            rows: rows.clone(),
        },
    ]);
    let res_xlsb_vf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_vis_first, None).unwrap();
    assert!(res_xlsb_vf.partial);
    assert_eq!(res_xlsb_vf.anydoc_calls, 1);
    assert_eq!(res_xlsb_vf.previews.len(), 1);
    assert_eq!(res_xlsb_vf.previews[0].sheet_index, 1);
    assert_eq!(res_xlsb_vf.previews[0].sheet_name, "VisibleTab");
    assert_eq!(res_xlsb_vf.omissions.len(), 1);
    assert_eq!(res_xlsb_vf.omissions[0].sheet_index, 2);
    assert_eq!(res_xlsb_vf.omissions[0].reason, SheetOmissionReason::Hidden);

    // 4. XLSB hidden-first: [HiddenTab (1), VisibleTab (2)]
    let xlsb_hid_first = build_xlsb_workbook(&[
        XlsbSheetSpec {
            name: "HiddenTab",
            state: 1,
            kind: "worksheet",
            rows: rows.clone(),
        },
        XlsbSheetSpec {
            name: "VisibleTab",
            state: 0,
            kind: "worksheet",
            rows,
        },
    ]);
    let res_xlsb_hf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_hid_first, None).unwrap();
    assert!(res_xlsb_hf.partial);
    assert_eq!(res_xlsb_hf.anydoc_calls, 1);
    assert_eq!(res_xlsb_hf.previews.len(), 1);
    assert_eq!(res_xlsb_hf.previews[0].sheet_index, 2);
    assert_eq!(res_xlsb_hf.previews[0].sheet_name, "VisibleTab");
    assert_eq!(res_xlsb_hf.omissions.len(), 1);
    assert_eq!(res_xlsb_hf.omissions[0].sheet_index, 1);
    assert_eq!(res_xlsb_hf.omissions[0].reason, SheetOmissionReason::Hidden);

    // Selecting ordinal 2 directly on hidden-first XLSB preserves ordinal 2 cleanly.
    let res_xlsb_hf_sel2 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_hid_first, Some(&[2]))
            .unwrap();
    assert!(!res_xlsb_hf_sel2.partial);
    assert!(res_xlsb_hf_sel2.omissions.is_empty());
    assert_eq!(res_xlsb_hf_sel2.anydoc_calls, 1);
    assert_eq!(res_xlsb_hf_sel2.previews[0].sheet_index, 2);
    assert_eq!(res_xlsb_hf_sel2.previews[0].sheet_name, "VisibleTab");

    // Selecting ONLY the hidden ordinal 1 makes ZERO anydoc calls!
    let res_xlsb_hf_sel1 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_hid_first, Some(&[1]))
            .unwrap();
    assert!(res_xlsb_hf_sel1.partial);
    assert!(res_xlsb_hf_sel1.previews.is_empty());
    assert_eq!(res_xlsb_hf_sel1.anydoc_calls, 0);
    assert_eq!(res_xlsb_hf_sel1.omissions[0].sheet_index, 1);
    assert_eq!(
        res_xlsb_hf_sel1.omissions[0].reason,
        SheetOmissionReason::Hidden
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
    assert_eq!(dup_res.anydoc_calls, 1);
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

/// AOE-05: A corrupt/undecodable `BoundSheet8` (XLS) or `BrtBundleSh` (XLSB) at declaration #1
/// preserves ordinal 1 as `Unreadable` and keeps the following valid `"SecondSheet"` at ordinal 2.
#[test]
fn aoe_05_corrupt_first_directory_entry_preserves_second_sheet_ordinal_in_xls_and_xlsb() {
    // 1. Real BIFF8 XLS: corrupt BoundSheet8 at #1, valid populated "SecondSheet" at #2.
    let mut wb_bof = [0u8; 16];
    wb_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    wb_bof[2..4].copy_from_slice(&0x0005u16.to_le_bytes());
    let rec_bof = biff_rec(0x0809, &wb_bof);
    let rec_cp = biff_rec(0x0042, &1252u16.to_le_bytes());
    let rec_corrupt_bs1 = biff_rec(0x0085, &[0x00, 0x00, 0x00]); // truncated < 7 bytes

    // Build SST with 2 strings: "Col", "Val"
    let mut sst_body = Vec::new();
    sst_body.extend_from_slice(&2u32.to_le_bytes());
    sst_body.extend_from_slice(&2u32.to_le_bytes());
    for s in ["Col", "Val"] {
        sst_body.extend_from_slice(&(s.len() as u16).to_le_bytes());
        sst_body.push(0);
        sst_body.extend_from_slice(s.as_bytes());
    }
    let rec_sst = biff_rec(0x00FC, &sst_body);
    let rec_eof = biff_rec(0x000A, &[]);

    let pack_bs2 = |offset: u32| {
        let name = b"SecondSheet";
        let mut body = Vec::with_capacity(8 + name.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(0x00); // visible
        body.push(0x00); // worksheet
        body.push(name.len() as u8);
        body.push(0x00); // Latin-1
        body.extend_from_slice(name);
        biff_rec(0x0085, &body)
    };
    let globals_len = rec_bof.len()
        + rec_cp.len()
        + rec_corrupt_bs1.len()
        + pack_bs2(0).len()
        + rec_sst.len()
        + rec_eof.len();

    let mut sheet2 = Vec::new();
    let mut sh_bof = [0u8; 16];
    sh_bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    sh_bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes());
    sheet2.extend(biff_rec(0x0809, &sh_bof));
    for (r, isst) in [(0u16, 0u32), (1u16, 1u32)] {
        let mut cell = Vec::with_capacity(10);
        cell.extend_from_slice(&r.to_le_bytes());
        cell.extend_from_slice(&0u16.to_le_bytes());
        cell.extend_from_slice(&0u16.to_le_bytes());
        cell.extend_from_slice(&isst.to_le_bytes());
        sheet2.extend(biff_rec(0x00FD, &cell));
    }
    sheet2.extend(biff_rec(0x000A, &[]));

    let mut stream = Vec::new();
    stream.extend_from_slice(&rec_bof);
    stream.extend_from_slice(&rec_cp);
    stream.extend_from_slice(&rec_corrupt_bs1);
    stream.extend_from_slice(&pack_bs2(globals_len as u32));
    stream.extend_from_slice(&rec_sst);
    stream.extend_from_slice(&rec_eof);
    stream.extend_from_slice(&sheet2);

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("Workbook")
        .unwrap()
        .write_all(&stream)
        .unwrap();
    let xls_bytes = ole.into_inner().into_inner();

    let xls_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, None).unwrap();
    assert!(xls_res.partial);
    assert_eq!(xls_res.directory.entries.len(), 2);
    assert_eq!(xls_res.anydoc_calls, 1);
    assert_eq!(xls_res.previews.len(), 1);
    assert_eq!(xls_res.previews[0].sheet_index, 2);
    assert_eq!(xls_res.previews[0].sheet_name, "SecondSheet");
    assert_eq!(xls_res.previews[0].rows, vec![vec!["Col"], vec!["Val"]]);
    assert_eq!(xls_res.omissions.len(), 1);
    assert_eq!(xls_res.omissions[0].sheet_index, 1);
    assert_eq!(xls_res.omissions[0].reason, SheetOmissionReason::Unreadable);

    // Selecting ordinal 2 directly returns complete preview at ordinal 2.
    let xls_sel2 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, Some(&[2])).unwrap();
    assert!(!xls_sel2.partial);
    assert_eq!(xls_sel2.anydoc_calls, 1);
    assert_eq!(xls_sel2.previews[0].sheet_index, 2);
    assert_eq!(xls_sel2.previews[0].sheet_name, "SecondSheet");

    // Selecting ordinal 1 directly reports Unreadable with 0 anydoc calls.
    let xls_sel1 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, Some(&[1])).unwrap();
    assert!(xls_sel1.partial);
    assert!(xls_sel1.previews.is_empty());
    assert_eq!(xls_sel1.anydoc_calls, 0);
    assert_eq!(xls_sel1.omissions[0].sheet_index, 1);
    assert_eq!(
        xls_sel1.omissions[0].reason,
        SheetOmissionReason::Unreadable
    );

    // 2. Real BIFF12 XLSB: corrupt BrtBundleSh at #1, valid populated "SecondSheet" at #2.
    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(xlsb_wstr(""));
    wb_recs.extend(xlsb_rec(153, &prop));
    wb_recs.extend(xlsb_rec(156, &[0u8; 4])); // corrupt BrtBundleSh #1
    let mut bs2 = Vec::new();
    bs2.extend_from_slice(&0u32.to_le_bytes());
    bs2.extend_from_slice(&2u32.to_le_bytes());
    bs2.extend(xlsb_wstr("rId2"));
    bs2.extend(xlsb_wstr("SecondSheet"));
    wb_recs.extend(xlsb_rec(156, &bs2));

    let mut sh2_recs = Vec::new();
    for (r_idx, val) in ["Col", "Val"].iter().enumerate() {
        let mut rh = (r_idx as u32).to_le_bytes().to_vec();
        rh.extend_from_slice(&[0u8; 13]);
        sh2_recs.extend(xlsb_rec(0, &rh));
        let mut cell = Vec::new();
        cell.extend_from_slice(&0u32.to_le_bytes());
        cell.extend_from_slice(&0u32.to_le_bytes());
        cell.extend(xlsb_wstr(val));
        sh2_recs.extend(xlsb_rec(6, &cell));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/></Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId2" Type="{NS_R}/worksheet" Target="worksheets/sheet2.bin"/></Relationships>"#
    );
    let xlsb_bytes = build_zip(&[
        ("[Content_Types].xml", ct_xml.as_bytes()),
        ("_rels/.rels", root_rels.as_bytes()),
        ("xl/workbook.bin", &wb_recs),
        ("xl/_rels/workbook.bin.rels", wb_rels.as_bytes()),
        ("xl/worksheets/sheet2.bin", &sh2_recs),
    ]);

    let xlsb_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_bytes, None).unwrap();
    assert!(xlsb_res.partial);
    assert_eq!(xlsb_res.directory.entries.len(), 2);
    assert_eq!(xlsb_res.anydoc_calls, 1);
    assert_eq!(xlsb_res.previews.len(), 1);
    assert_eq!(xlsb_res.previews[0].sheet_index, 2);
    assert_eq!(xlsb_res.previews[0].sheet_name, "SecondSheet");
    assert_eq!(xlsb_res.previews[0].rows, vec![vec!["Col"], vec!["Val"]]);
    assert_eq!(xlsb_res.omissions.len(), 1);
    assert_eq!(xlsb_res.omissions[0].sheet_index, 1);
    assert_eq!(
        xlsb_res.omissions[0].reason,
        SheetOmissionReason::Unreadable
    );
}

/// AOE-07: Bounded per-sheet isolation extracts ordinary large XLS and XLSB workbooks cleanly
/// (stopping cell retention after 7 rows before `anydoc`) and rejects pathological XLSB work
/// exceeding the 262,144-cell pre-allocation cap with `ResourceCap`.
#[test]
fn aoe_07_legacy_workbooks_bound_parser_work_before_anydoc_allocation() {
    // 1. Ordinary large XLS (5,000 rows x 4 cols = 20,000 cells) succeeds cleanly in 1 call.
    let large_rows: Vec<Vec<String>> = (0..5_000)
        .map(|r| {
            if r == 0 {
                vec!["A".into(), "B".into(), "C".into(), "D".into()]
            } else {
                vec![
                    format!("R{r}"),
                    "shared_val".into(),
                    "100".into(),
                    "ok".into(),
                ]
            }
        })
        .collect();
    let large_xls = build_xls_workbook(
        &[XlsSheetSpec {
            name: "LargeLedger",
            state: 0,
            kind: "worksheet",
            rows: large_rows.clone(),
        }],
        None,
    );
    let res_xls =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &large_xls, None).unwrap();
    assert!(res_xls.partial);
    assert_eq!(res_xls.anydoc_calls, 1);
    assert_eq!(res_xls.previews.len(), 1);
    assert_eq!(res_xls.previews[0].rows.len(), MAX_PREVIEW_ROWS);
    assert!(res_xls.previews[0].truncated_rows);
    assert_eq!(res_xls.previews[0].rows[0], vec!["A", "B", "C", "D"]);
    assert_eq!(
        res_xls.previews[0].rows[5],
        vec!["R5", "shared_val", "100", "ok"]
    );

    // 2. Ordinary large XLSB (5,000 rows x 4 cols) with sharedStrings compaction succeeds cleanly.
    let large_xlsb = build_xlsb_workbook(&[XlsbSheetSpec {
        name: "LargeBinary",
        state: 0,
        kind: "worksheet",
        rows: large_rows,
    }]);
    let res_xlsb =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &large_xlsb, None).unwrap();
    assert!(res_xlsb.partial);
    assert_eq!(res_xlsb.anydoc_calls, 1);
    assert_eq!(res_xlsb.previews.len(), 1);
    assert_eq!(res_xlsb.previews[0].rows.len(), MAX_PREVIEW_ROWS);
    assert!(res_xlsb.previews[0].truncated_rows);

    // 3. Pathological XLSB with > 262,144 hidden-row cells before any visible row hits ResourceCap.
    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(xlsb_wstr(""));
    wb_recs.extend(xlsb_rec(153, &prop));
    let mut bs = Vec::new();
    bs.extend_from_slice(&0u32.to_le_bytes());
    bs.extend_from_slice(&1u32.to_le_bytes());
    bs.extend(xlsb_wstr("rId1"));
    bs.extend(xlsb_wstr("HiddenFlood"));
    wb_recs.extend(xlsb_rec(156, &bs));

    // 27 hidden rows x 10,000 RK cells = 270,000 cells > 262,144 work cap.
    let mut flood_sheet = Vec::new();
    for r in 0u32..27 {
        let mut rh = r.to_le_bytes().to_vec();
        rh.extend_from_slice(&[0u8; 7]);
        rh.push(0x10); // fDyZero = hidden row
        rh.extend_from_slice(&[0u8; 5]);
        flood_sheet.extend(xlsb_rec(0, &rh));
        for c in 0u32..10_000 {
            let mut p = Vec::with_capacity(12);
            p.extend_from_slice(&c.to_le_bytes());
            p.extend_from_slice(&0u32.to_le_bytes());
            p.extend_from_slice(&((1u32 << 2) | 2).to_le_bytes());
            flood_sheet.extend(xlsb_rec(2, &p)); // BrtCellRk
        }
    }
    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/></Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/worksheet" Target="worksheets/sheet1.bin"/></Relationships>"#
    );
    let flood_xlsb = build_zip(&[
        ("[Content_Types].xml", ct_xml.as_bytes()),
        ("_rels/.rels", root_rels.as_bytes()),
        ("xl/workbook.bin", &wb_recs),
        ("xl/_rels/workbook.bin.rels", wb_rels.as_bytes()),
        ("xl/worksheets/sheet1.bin", &flood_sheet),
    ]);
    let err =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &flood_xlsb, None).unwrap_err();
    assert!(
        matches!(err, TerminalOutcome::ResourceCap { .. }),
        "expected ResourceCap for >262,144 hidden cell flood, got {err:?}"
    );
}

/// AOE-12: Explicitly demonstrates modern workbook (XLSX, XLSM, ODS) 200,000 XML node allocation
/// limit and 262,144-cell cumulative `WorkBudget` limit separately from the 6-row preview assertion.
#[test]
fn aoe_12_modern_workbook_xml_node_and_cell_work_limits_stop_cleanly() {
    let dir = workbook_scratch("aoe-12-limits");

    // --- 1. 200,000 XML node cap on XLSX and XLSM (Sheet 1 valid, Sheet 2 exceeds 200,000 nodes) ---
    let mut huge_nodes_xml = format!(r#"<worksheet xmlns="{NS_S}"><sheetData>"#);
    for r in 1..=200_005 {
        huge_nodes_xml.push_str(&format!(r#"<row r="{r}"/>"#));
    }
    huge_nodes_xml.push_str("</sheetData></worksheet>");

    for (ext, ct) in [("xlsx", XLSX_CT), ("xlsm", XLSM_CT)] {
        let ct_xml = format!(
            r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{ct}"/></Types>"#
        );
        let root_rels = format!(
            r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
        );
        let wb_xml = format!(
            r#"<workbook xmlns="{NS_S}" xmlns:r="{NS_R}"><sheets><sheet name="Small" sheetId="1" r:id="rId1"/><sheet name="NodeBomb" sheetId="2" r:id="rId2"/></sheets></workbook>"#
        );
        let wb_rels = format!(
            r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="{NS_R}/worksheet" Target="worksheets/sheet2.xml"/></Relationships>"#
        );
        let sheet1_xml = format!(
            r#"<worksheet xmlns="{NS_S}"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>OK</t></is></c></row></sheetData></worksheet>"#
        );
        let bytes = build_zip(&[
            ("[Content_Types].xml", ct_xml.as_bytes()),
            ("_rels/.rels", root_rels.as_bytes()),
            ("xl/workbook.xml", wb_xml.as_bytes()),
            ("xl/_rels/workbook.xml.rels", wb_rels.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1_xml.as_bytes()),
            ("xl/worksheets/sheet2.xml", huge_nodes_xml.as_bytes()),
        ]);
        let path = write_bytes(&dir, &format!("node_cap.{ext}"), &bytes);
        let report = extract_with_selection(&path, NativeSelection::All);
        assert_eq!(report.status, OperationStatus::Partial);
        assert_eq!(report.completeness, Completeness::Partial);
        assert_eq!(report.content.units.len(), 1);
        assert_eq!(report.content.units[0].label.as_deref(), Some("Small"));
        assert!(
            report
                .diagnostics
                .iter()
                .any(|d| d.message.contains("XML node/depth cap exceeded")),
            "expected XML node cap diagnostic for .{ext}: {:?}",
            report.diagnostics
        );
    }

    // --- 2. 200,000 XML node cap on ODS ---
    let mut ods_node_xml = format!(
        r#"<office:document-content xmlns:office="{NS_O}" xmlns:text="{NS_T}" xmlns:table="{NS_TABLE}"><office:body><office:spreadsheet><table:table table:name="NodeBomb">"#
    );
    for _ in 0..200_005 {
        ods_node_xml.push_str("<table:table-row/>");
    }
    ods_node_xml
        .push_str("</table:table></office:spreadsheet></office:body></office:document-content>");
    let ods_node_path = write_bytes(
        &dir,
        "node_cap.ods",
        &build_zip(&[
            ("mimetype", ODS_MIME.as_bytes()),
            ("content.xml", ods_node_xml.as_bytes()),
        ]),
    );
    let ods_node_rep = extract_with_selection(&ods_node_path, NativeSelection::All);
    assert_ne!(ods_node_rep.status, OperationStatus::Complete);
    assert!(
        ods_node_rep
            .diagnostics
            .iter()
            .any(|d| d.message.contains("XML node/depth cap exceeded")),
        "expected XML node cap diagnostic for ODS: {:?}",
        ods_node_rep.diagnostics
    );

    // --- 3. 262,144-cell WorkBudget cap on XLSX & XLSM (each sheet well under 200k XML nodes!) ---
    // 5 sheets x (70 rows x 1,000 <c/> = 70,000 cells, ~70,072 XML nodes/sheet):
    // Sheets 1..=3 succeed (210,000 cells), Sheet 4 exhausts 262,144 cells, Sheet 5 is skipped!
    let mut sheet_70k_cells = format!(r#"<worksheet xmlns="{NS_S}"><sheetData>"#);
    sheet_70k_cells.push_str(r#"<row r="1"><c r="A1" t="inlineStr"><is><t>Hdr</t></is></c>"#);
    for _ in 1..1_000 {
        sheet_70k_cells.push_str("<c/>");
    }
    sheet_70k_cells.push_str("</row>");
    for r in 2..=70 {
        sheet_70k_cells.push_str(&format!(r#"<row r="{r}">"#));
        for _ in 0..1_000 {
            sheet_70k_cells.push_str("<c/>");
        }
        sheet_70k_cells.push_str("</row>");
    }
    sheet_70k_cells.push_str("</sheetData></worksheet>");

    for (ext, ct) in [("xlsx", XLSX_CT), ("xlsm", XLSM_CT)] {
        let ct_xml = format!(
            r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{ct}"/></Types>"#
        );
        let root_rels = format!(
            r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.xml"/></Relationships>"#
        );
        let wb_xml = format!(
            r#"<workbook xmlns="{NS_S}" xmlns:r="{NS_R}"><sheets><sheet name="S1" sheetId="1" r:id="rId1"/><sheet name="S2" sheetId="2" r:id="rId2"/><sheet name="S3" sheetId="3" r:id="rId3"/><sheet name="S4" sheetId="4" r:id="rId4"/><sheet name="S5" sheetId="5" r:id="rId5"/></sheets></workbook>"#
        );
        let wb_rels = format!(
            r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="{NS_R}/worksheet" Target="worksheets/sheet2.xml"/><Relationship Id="rId3" Type="{NS_R}/worksheet" Target="worksheets/sheet3.xml"/><Relationship Id="rId4" Type="{NS_R}/worksheet" Target="worksheets/sheet4.xml"/><Relationship Id="rId5" Type="{NS_R}/worksheet" Target="worksheets/sheet5.xml"/></Relationships>"#
        );
        let bytes = build_zip(&[
            ("[Content_Types].xml", ct_xml.as_bytes()),
            ("_rels/.rels", root_rels.as_bytes()),
            ("xl/workbook.xml", wb_xml.as_bytes()),
            ("xl/_rels/workbook.xml.rels", wb_rels.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet_70k_cells.as_bytes()),
            ("xl/worksheets/sheet2.xml", sheet_70k_cells.as_bytes()),
            ("xl/worksheets/sheet3.xml", sheet_70k_cells.as_bytes()),
            ("xl/worksheets/sheet4.xml", sheet_70k_cells.as_bytes()),
            ("xl/worksheets/sheet5.xml", sheet_70k_cells.as_bytes()),
        ]);
        let path = write_bytes(&dir, &format!("cell_budget.{ext}"), &bytes);
        let report = extract_with_selection(&path, NativeSelection::All);
        assert_eq!(report.status, OperationStatus::Partial);
        assert_eq!(report.completeness, Completeness::Partial);
        assert_eq!(report.content.units.len(), 3);
        assert!(
            report
                .diagnostics
                .iter()
                .any(|d| d.message.contains("cell budget exhausted")),
            "expected 262,144-cell budget diagnostic for .{ext}: {:?}",
            report.diagnostics
        );
        assert!(
            report
                .diagnostics
                .iter()
                .any(|d| d.message.contains("1 declared sheets skipped")),
            "expected skipped trailing sheet diagnostic for .{ext}: {:?}",
            report.diagnostics
        );
    }

    // --- 4. 262,144-cell WorkBudget cap on ODS via repeated cells (< 100 XML nodes total!) ---
    // 30 rows x 10,000 repeated columns = 300,000 logical cells > 262,144 cell budget
    // (each row stays below the 16,384 per-cell column-repeat cap).
    let mut ods_cell_xml = format!(
        r#"<office:document-content xmlns:office="{NS_O}" xmlns:text="{NS_T}" xmlns:table="{NS_TABLE}"><office:body><office:spreadsheet><table:table table:name="Good"><table:table-row><table:table-cell office:value-type="string"><text:p>OK</text:p></table:table-cell></table:table-row></table:table><table:table table:name="RepeatedBomb">"#
    );
    for _ in 0..30 {
        ods_cell_xml.push_str(
            r#"<table:table-row><table:table-cell table:number-columns-repeated="10000" office:value-type="string"><text:p>X</text:p></table:table-cell></table:table-row>"#,
        );
    }
    ods_cell_xml
        .push_str("</table:table></office:spreadsheet></office:body></office:document-content>");
    let ods_cell_path = write_bytes(
        &dir,
        "cell_budget.ods",
        &build_zip(&[
            ("mimetype", ODS_MIME.as_bytes()),
            ("content.xml", ods_cell_xml.as_bytes()),
        ]),
    );
    let ods_cell_rep = extract_with_selection(&ods_cell_path, NativeSelection::All);
    assert_eq!(ods_cell_rep.status, OperationStatus::Partial);
    assert_eq!(ods_cell_rep.content.units.len(), 1);
    assert!(
        ods_cell_rep
            .diagnostics
            .iter()
            .any(|d| d.message.contains("cell budget exhausted")),
        "expected 262,144-cell budget diagnostic for ODS: {:?}",
        ods_cell_rep.diagnostics
    );
}

/// Audit Follow-up #4: Paired readiness (`inspect`) + extraction (`extract` /
/// `extract_legacy_workbook_preview`) for uppercase/mixed-case XLSX/XLSM content types and
/// non-default XLSB workbook part path (`xl/custom_workbook.bin`, including when `[Content_Types].xml`
/// lists a decoy path that disagrees with `_rels/.rels`).
#[test]
fn follow_up_4_case_insensitive_ooxml_content_types_and_canonical_xlsb_workbook_part() {
    let dir = workbook_scratch("follow-up-4");
    let small_rows = grid_rows(3, 2);

    // 1. Mixed/uppercase XLSX & XLSM content types agree across metadata readiness AND extraction.
    for (filename, upper_ct, sheet_name) in [
        (
            "upper_ct.xlsx",
            "APPLICATION/VND.OPENXMLFORMATS-OFFICEDOCUMENT.SPREADSHEETML.SHEET.MAIN+XML",
            "UpperXlsx",
        ),
        (
            "upper_ct.xlsm",
            "Application/Vnd.Ms-Excel.Sheet.MacroEnabled.Main+Xml",
            "UpperXlsm",
        ),
    ] {
        let bytes = build_ooxml_workbook(
            upper_ct,
            &[OoxmlSheetSpec {
                name: sheet_name,
                state: None,
                is_chart: false,
                rows: small_rows.clone(),
                leading_blank_row: false,
            }],
        );
        let path = write_bytes(&dir, filename, &bytes);
        let meta =
            glassbox_inspect::inspect(&path, &glassbox_inspect::reports::InspectOptions::default())
                .to_v3(false);
        assert_eq!(meta.readiness.extractable, "supported");
        assert_eq!(meta.structure.counts.get("sheets"), Some(&1));
        assert_eq!(
            meta.structure.names.as_ref().map(|n| n.sheets.as_slice()),
            Some(&[sheet_name.to_owned()][..])
        );

        let ext_rep = extract_with_selection(&path, NativeSelection::All);
        assert_eq!(ext_rep.status, OperationStatus::Complete);
        assert_eq!(ext_rep.content.units.len(), 1);
        assert_eq!(ext_rep.content.units[0].label.as_deref(), Some(sheet_name));
        assert_eq!(ext_rep.content.units[0].rows.len(), 3);
    }

    // 2. Non-default XLSB workbook part path (`xl/custom_workbook.bin`) + disagreeing decoy in
    // `[Content_Types].xml`: `_rels/.rels` is canonical across BOTH `inspect()` and extraction!
    let make_wb = |sheet_name: &str| {
        let mut wb = Vec::new();
        let mut prop = 0u32.to_le_bytes().to_vec();
        prop.extend_from_slice(&0u32.to_le_bytes());
        prop.extend(xlsb_wstr(""));
        wb.extend(xlsb_rec(153, &prop));
        let mut bs = Vec::new();
        bs.extend_from_slice(&0u32.to_le_bytes());
        bs.extend_from_slice(&1u32.to_le_bytes());
        bs.extend(xlsb_wstr("rId1"));
        bs.extend(xlsb_wstr(sheet_name));
        wb.extend(xlsb_rec(156, &bs));
        wb
    };
    let custom_wb = make_wb("CanonicalCustom");
    let decoy_wb = make_wb("DecoyWrong");

    let mut sh_recs = Vec::new();
    for (r_idx, row) in small_rows.iter().enumerate() {
        let mut rh = (r_idx as u32).to_le_bytes().to_vec();
        rh.extend_from_slice(&[0u8; 13]);
        sh_recs.extend(xlsb_rec(0, &rh));
        for (c_idx, val) in row.iter().enumerate() {
            let mut cell = Vec::new();
            cell.extend_from_slice(&(c_idx as u32).to_le_bytes());
            cell.extend_from_slice(&0u32.to_le_bytes());
            cell.extend(xlsb_wstr(val));
            sh_recs.extend(xlsb_rec(6, &cell));
        }
    }

    // Decoy override in [Content_Types].xml (uppercase ContentType!) disagrees with `_rels/.rels`.
    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Override PartName="/xl/decoy_workbook.bin" ContentType="APPLICATION/VND.MS-EXCEL.SHEET.BINARY.MACROENABLED.MAIN"/></Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/custom_workbook.bin"/></Relationships>"#
    );
    let custom_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/worksheet" Target="worksheets/custom1.bin"/></Relationships>"#
    );
    let xlsb_bytes = build_zip(&[
        ("[Content_Types].xml", ct_xml.as_bytes()),
        ("_rels/.rels", root_rels.as_bytes()),
        ("xl/custom_workbook.bin", &custom_wb),
        ("xl/_rels/custom_workbook.bin.rels", custom_rels.as_bytes()),
        ("xl/decoy_workbook.bin", &decoy_wb),
        ("xl/worksheets/custom1.bin", &sh_recs),
    ]);
    let xlsb_path = write_bytes(&dir, "custom_part.xlsb", &xlsb_bytes);

    let meta = glassbox_inspect::inspect(
        &xlsb_path,
        &glassbox_inspect::reports::InspectOptions::default(),
    )
    .to_v3(false);
    assert_eq!(meta.readiness.extractable, "supported");
    assert_eq!(meta.structure.counts.get("sheets"), Some(&1));
    assert_eq!(
        meta.structure.names.as_ref().map(|n| n.sheets.as_slice()),
        Some(&["CanonicalCustom".to_owned()][..])
    );

    let pinned = PinnedSource::open(&xlsb_path).unwrap();
    let prev =
        extract_legacy_workbook_preview_pinned(LegacyWorkbookFormat::Xlsb, &pinned, None).unwrap();
    assert!(!prev.partial);
    assert_eq!(prev.anydoc_calls, 1);
    assert_eq!(prev.previews.len(), 1);
    assert_eq!(prev.previews[0].sheet_index, 1);
    assert_eq!(prev.previews[0].sheet_name, "CanonicalCustom");
    assert_eq!(prev.previews[0].rows.len(), 3);
}

/// Builds a synthetic BIFF8 `.xls` workbook from pre-assembled worksheet substream blobs,
/// supporting custom `COLINFO`, `ROW`, `MULRK`, and cell flood layouts.
///
/// Accepts ordered `(sheet_name, hs_state, substream_blob)` tuples and shared SST strings.
/// Returns valid OLE2 `.xls` bytes.
fn build_xls_from_raw_sheets(sheets: &[(&str, u8, Vec<u8>)], sst_strings: &[&str]) -> Vec<u8> {
    let mut sst_records: Vec<Vec<u8>> = Vec::new();
    if !sst_strings.is_empty() {
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(sst_strings.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&(sst_strings.len() as u32).to_le_bytes());
        let mut rec_type = 0x00FCu16;
        for s in sst_strings {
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
    let prefix = vec![
        biff_rec(0x0809, &wb_bof),
        biff_rec(0x0042, &1252u16.to_le_bytes()),
    ];
    let pack_bs = |offset: u32, name: &str, state: u8| -> Vec<u8> {
        let name_bytes = name.as_bytes();
        let mut body = Vec::with_capacity(8 + name_bytes.len());
        body.extend_from_slice(&offset.to_le_bytes());
        body.push(state & 0x03);
        body.push(0x00); // worksheet
        body.push(name_bytes.len() as u8);
        body.push(0); // compressed Latin-1
        body.extend_from_slice(name_bytes);
        biff_rec(0x0085, &body)
    };
    let dummy_bs_len: usize = sheets.iter().map(|(n, s, _)| pack_bs(0, n, *s).len()).sum();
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
    for (name, state, blob) in sheets {
        stream.extend_from_slice(&pack_bs(cursor, name, *state));
        cursor += blob.len() as u32;
    }
    for rec in &sst_records {
        stream.extend_from_slice(rec);
    }
    stream.extend_from_slice(&eof_rec);
    for (_, _, blob) in sheets {
        stream.extend_from_slice(blob);
    }

    let mut ole = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
    ole.create_stream("Workbook")
        .unwrap()
        .write_all(&stream)
        .unwrap();
    ole.into_inner().into_inner()
}

/// Packs one BIFF8 `COLINFO` (`0x007D`) record marking columns `[first, last]` hidden or visible.
fn biff_colinfo(first: u16, last: u16, hidden: bool) -> Vec<u8> {
    let mut body = [0u8; 12];
    body[0..2].copy_from_slice(&first.to_le_bytes());
    body[2..4].copy_from_slice(&last.to_le_bytes());
    let flags: u16 = if hidden { 0x0001 } else { 0x0000 };
    body[8..10].copy_from_slice(&flags.to_le_bytes());
    biff_rec(0x007D, &body)
}

/// Packs one BIFF8 `ROW` (`0x0208`) record marking `row` hidden (`0x20`) or visible.
fn biff_row_rec(row: u16, hidden: bool) -> Vec<u8> {
    let mut body = [0u8; 16];
    body[0..2].copy_from_slice(&row.to_le_bytes());
    if hidden {
        body[12] = 0x20;
    }
    biff_rec(0x0208, &body)
}

/// Packs one BIFF8 `LABELSST` (`0x00FD`) cell record at `(row, col)` referencing `isst`.
fn biff_labelsst(row: u16, col: u16, isst: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(10);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&isst.to_le_bytes());
    biff_rec(0x00FD, &body)
}

/// Packs one BIFF8 `MULRK` (`0x00BD`) record for `row` starting at `col_first` with integer RK values.
fn biff_mulrk(row: u16, col_first: u16, values: &[i32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(6 + values.len() * 6);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col_first.to_le_bytes());
    for &v in values {
        body.extend_from_slice(&0u16.to_le_bytes()); // ixfe
        let rk = ((v as u32) << 2) | 0x02; // signed 30-bit integer RK
        body.extend_from_slice(&rk.to_le_bytes());
    }
    let col_last = col_first + values.len().saturating_sub(1) as u16;
    body.extend_from_slice(&col_last.to_le_bytes());
    biff_rec(0x00BD, &body)
}

/// Wraps a BIFF8 worksheet record sequence with a valid worksheet `BOF` and closing `EOF`.
fn wrap_biff_worksheet(body_records: &[Vec<u8>]) -> Vec<u8> {
    let mut blob = Vec::new();
    let mut bof = [0u8; 16];
    bof[0..2].copy_from_slice(&0x0600u16.to_le_bytes());
    bof[2..4].copy_from_slice(&0x0010u16.to_le_bytes());
    blob.extend(biff_rec(0x0809, &bof));
    for rec in body_records {
        blob.extend_from_slice(rec);
    }
    blob.extend(biff_rec(0x000A, &[]));
    blob
}

/// Packs one MS-XLSB `BrtColInfo` (`60`) record marking columns `[first, last]` hidden or visible.
fn xlsb_col_info(first: u32, last: u32, hidden: bool) -> Vec<u8> {
    let mut p = Vec::with_capacity(18);
    p.extend_from_slice(&first.to_le_bytes());
    p.extend_from_slice(&last.to_le_bytes());
    p.extend_from_slice(&[0u8; 8]); // coldx, ixfe
    p.extend_from_slice(&u16::from(hidden).to_le_bytes());
    xlsb_rec(60, &p)
}

/// Packs one MS-XLSB `BrtRowHdr` (`0`) record marking row `rw` hidden (`0x10`) or visible.
fn xlsb_row_hdr(rw: u32, hidden: bool) -> Vec<u8> {
    let mut p = rw.to_le_bytes().to_vec();
    p.extend_from_slice(&[0u8; 7]);
    p.push(if hidden { 0x10 } else { 0x00 });
    p.extend_from_slice(&[0u8; 5]);
    xlsb_rec(0, &p)
}

/// Packs one MS-XLSB `BrtCellSt` (`6`) inline-string cell record at column `col`.
fn xlsb_cell_st(col: u32, value: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend(xlsb_wstr(value));
    xlsb_rec(6, &p)
}

/// Packs one MS-XLSB `BrtCellRk` (`2`) integer RK cell record at column `col`.
fn xlsb_cell_rk(col: u32, value: i32) -> Vec<u8> {
    let mut p = Vec::with_capacity(12);
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    let rk = ((value as u32) << 2) | 0x02;
    p.extend_from_slice(&rk.to_le_bytes());
    xlsb_rec(2, &p)
}

/// Builds a synthetic `.xlsb` OPC ZIP from raw worksheet BIFF12 byte streams plus optional
/// extra package entries (such as worksheet `.rels` and VML drawing parts).
fn build_xlsb_from_raw_sheets(
    sheets: &[(&str, u32, Vec<u8>)],
    extra_parts: &[(&str, Vec<u8>)],
) -> Vec<u8> {
    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(xlsb_wstr(""));
    wb_recs.extend(xlsb_rec(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, state, body)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut p = Vec::new();
        p.extend_from_slice(&state.to_le_bytes());
        p.extend_from_slice(&(num as u32).to_le_bytes());
        p.extend(xlsb_wstr(&rid));
        p.extend(xlsb_wstr(name));
        wb_recs.extend(xlsb_rec(156, &p));
        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));
        owned.push((format!("xl/worksheets/sheet{num}.bin"), body.clone()));
    }
    for (name, body) in extra_parts {
        owned.push(((*name).to_owned(), body.clone()));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Default Extension="vml" ContentType="application/vnd.openxmlformats-officedocument.vmlDrawing"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut all: Vec<(String, Vec<u8>)> = vec![
        ("[Content_Types].xml".to_owned(), ct_xml.into_bytes()),
        ("_rels/.rels".to_owned(), root_rels.into_bytes()),
        (
            "xl/_rels/workbook.bin.rels".to_owned(),
            wb_rels.into_bytes(),
        ),
        ("xl/workbook.bin".to_owned(), wb_recs),
    ];
    all.extend(owned);
    let borrowed: Vec<(&str, &[u8])> = all
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    build_zip(&borrowed)
}

/// AOE-04R: Hidden columns and hidden rows in XLS (BIFF8) and XLSB (BIFF12) must be applied
/// BEFORE charging the 7-row preview quota across 0 vs 7 leading hidden-column rows, leading
/// hidden rows, hidden-first/visible-first tab orders, MULRK splits, and 6 vs 7 visible row
/// boundaries, while still charging hidden cells against the 262,144-cell safety cap.
#[test]
fn aoe_04r_xls_and_xlsb_apply_hidden_columns_and_rows_before_preview_quota() {
    let sst = [
        "HiddenId",
        "Inventory",
        "Item",
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "R6",
    ];

    // --- 1. XLS: 0 vs 7 leading hidden-column-only rows before visible "Inventory" ---
    let make_xls_hidden_col_sheet = |leading_hidden_rows: u16, visible_rows: u16| -> Vec<u8> {
        let mut recs = vec![biff_colinfo(0, 0, true)];
        for r in 0..leading_hidden_rows {
            recs.push(biff_labelsst(r, 0, 0)); // hidden col 0 ONLY
        }
        for v in 0..visible_rows {
            let r = leading_hidden_rows + v;
            recs.push(biff_labelsst(r, 0, 0)); // hidden col 0
            let isst = if v == 0 { 1 } else { 2 + u32::from(v) };
            recs.push(biff_labelsst(r, 1, isst)); // visible col 1
        }
        wrap_biff_worksheet(&recs)
    };

    // Control (0 leading hidden-column rows):
    let xls_ctrl =
        build_xls_from_raw_sheets(&[("Inventory", 0, make_xls_hidden_col_sheet(0, 1))], &sst);
    let res_xls_ctrl =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_ctrl, None).unwrap();
    assert!(!res_xls_ctrl.partial);
    assert_eq!(res_xls_ctrl.previews.len(), 1);
    assert_eq!(res_xls_ctrl.previews[0].rows, vec![vec!["Inventory"]]);

    // 7 leading hidden-column-only rows before visible "Inventory" -> MUST NOT look empty!
    let xls_7_hid_col =
        build_xls_from_raw_sheets(&[("Inventory", 0, make_xls_hidden_col_sheet(7, 1))], &sst);
    let res_xls_7 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_7_hid_col, None).unwrap();
    assert!(!res_xls_7.partial);
    assert!(res_xls_7.omissions.is_empty());
    assert_eq!(res_xls_7.previews.len(), 1);
    assert_eq!(res_xls_7.previews[0].sheet_name, "Inventory");
    assert_eq!(res_xls_7.previews[0].rows, vec![vec!["Inventory"]]);

    // Exact 6 vs 7 visible row boundary preceded by 7 hidden-column-only rows (XLS):
    let xls_7hid_6vis =
        build_xls_from_raw_sheets(&[("Boundary6", 0, make_xls_hidden_col_sheet(7, 6))], &sst);
    let res_xls_6vis =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_7hid_6vis, None).unwrap();
    assert!(!res_xls_6vis.partial);
    assert!(!res_xls_6vis.previews[0].truncated_rows);
    assert_eq!(res_xls_6vis.previews[0].rows.len(), 6);
    assert_eq!(res_xls_6vis.previews[0].rows[0], vec!["Inventory"]);

    let xls_7hid_7vis =
        build_xls_from_raw_sheets(&[("Boundary7", 0, make_xls_hidden_col_sheet(7, 7))], &sst);
    let res_xls_7vis =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_7hid_7vis, None).unwrap();
    assert!(res_xls_7vis.partial);
    assert!(res_xls_7vis.previews[0].truncated_rows);
    assert_eq!(res_xls_7vis.previews[0].rows.len(), 6);
    assert_eq!(res_xls_7vis.previews[0].rows[0], vec!["Inventory"]);

    // XLS leading hidden ROWS (with out-of-order ROW + COLINFO placed AFTER cells!) + MULRK split:
    let mut xls_row_recs = Vec::new();
    for r in 0..8u16 {
        // Hidden rows 0..8 carrying visible col 1 values; ROW records placed AFTER cells to prove pre-scan!
        xls_row_recs.push(biff_labelsst(r, 1, 0));
    }
    // Row 8: MULRK spanning hidden col 0 (999) and visible col 1 (42)
    xls_row_recs.push(biff_mulrk(8, 0, &[999, 42]));
    // Row 9: MULRK entirely in hidden col 0 (must not consume quota)
    xls_row_recs.push(biff_mulrk(9, 0, &[777]));
    // Row 10: visible "Inventory" in col 1
    xls_row_recs.push(biff_labelsst(10, 1, 1));
    // Place ROW hidden flags and COLINFO AFTER cell records!
    for r in 0..8u16 {
        xls_row_recs.push(biff_row_rec(r, true));
    }
    xls_row_recs.push(biff_colinfo(0, 0, true));
    let xls_hidden_rows =
        build_xls_from_raw_sheets(&[("LateMeta", 0, wrap_biff_worksheet(&xls_row_recs))], &sst);
    let res_xls_hr =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_hidden_rows, None).unwrap();
    assert!(!res_xls_hr.partial);
    assert_eq!(res_xls_hr.previews.len(), 1);
    assert_eq!(
        res_xls_hr.previews[0].rows,
        vec![vec!["42"], vec!["Inventory"]]
    );

    // XLS hidden-first AND visible-first hidden tabs combined with hidden columns:
    let xls_hid_first = build_xls_from_raw_sheets(
        &[
            ("SecretTab", 1, make_xls_hidden_col_sheet(0, 1)),
            ("Inventory", 0, make_xls_hidden_col_sheet(7, 1)),
        ],
        &sst,
    );
    let res_xls_hf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_hid_first, None).unwrap();
    assert!(res_xls_hf.partial);
    assert_eq!(res_xls_hf.previews.len(), 1);
    assert_eq!(res_xls_hf.previews[0].sheet_index, 2);
    assert_eq!(res_xls_hf.previews[0].rows, vec![vec!["Inventory"]]);
    assert_eq!(res_xls_hf.omissions[0].reason, SheetOmissionReason::Hidden);

    let xls_vis_first = build_xls_from_raw_sheets(
        &[
            ("Inventory", 0, make_xls_hidden_col_sheet(7, 1)),
            ("SecretTab", 1, make_xls_hidden_col_sheet(0, 1)),
        ],
        &sst,
    );
    let res_xls_vf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_vis_first, None).unwrap();
    assert!(res_xls_vf.partial);
    assert_eq!(res_xls_vf.previews.len(), 1);
    assert_eq!(res_xls_vf.previews[0].sheet_index, 1);
    assert_eq!(res_xls_vf.previews[0].rows, vec![vec!["Inventory"]]);
    assert_eq!(res_xls_vf.omissions[0].reason, SheetOmissionReason::Hidden);

    // --- 2. XLSB: 0 vs 7 leading hidden-column rows, leading hidden rows, tab orders, 6 vs 7 boundary ---
    let make_xlsb_hidden_col_sheet = |leading_hidden_rows: u32, visible_rows: u32| -> Vec<u8> {
        let mut recs = xlsb_col_info(0, 0, true);
        for r in 0..leading_hidden_rows {
            recs.extend(xlsb_row_hdr(r, false));
            recs.extend(xlsb_cell_st(0, "HiddenId"));
        }
        for v in 0..visible_rows {
            let r = leading_hidden_rows + v;
            recs.extend(xlsb_row_hdr(r, false));
            recs.extend(xlsb_cell_st(0, "HiddenId"));
            let label = if v == 0 {
                "Inventory".to_owned()
            } else {
                format!("Row{v}")
            };
            recs.extend(xlsb_cell_st(1, &label));
        }
        recs
    };

    // Control (0 leading hidden-column rows):
    let xlsb_ctrl =
        build_xlsb_from_raw_sheets(&[("Inventory", 0, make_xlsb_hidden_col_sheet(0, 1))], &[]);
    let res_xlsb_ctrl =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_ctrl, None).unwrap();
    assert!(!res_xlsb_ctrl.partial);
    assert_eq!(res_xlsb_ctrl.previews[0].rows, vec![vec!["Inventory"]]);

    // 7 leading hidden-column-only rows before visible "Inventory":
    let xlsb_7_hid_col =
        build_xlsb_from_raw_sheets(&[("Inventory", 0, make_xlsb_hidden_col_sheet(7, 1))], &[]);
    let res_xlsb_7 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_7_hid_col, None).unwrap();
    assert!(!res_xlsb_7.partial);
    assert!(res_xlsb_7.omissions.is_empty());
    assert_eq!(res_xlsb_7.previews.len(), 1);
    assert_eq!(res_xlsb_7.previews[0].rows, vec![vec!["Inventory"]]);

    // Exact 6 vs 7 visible row boundary preceded by 7 hidden-column-only rows (XLSB):
    let xlsb_7hid_6vis =
        build_xlsb_from_raw_sheets(&[("Boundary6", 0, make_xlsb_hidden_col_sheet(7, 6))], &[]);
    let res_xlsb_6vis =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_7hid_6vis, None).unwrap();
    assert!(!res_xlsb_6vis.partial);
    assert!(!res_xlsb_6vis.previews[0].truncated_rows);
    assert_eq!(res_xlsb_6vis.previews[0].rows.len(), 6);

    let xlsb_7hid_7vis =
        build_xlsb_from_raw_sheets(&[("Boundary7", 0, make_xlsb_hidden_col_sheet(7, 7))], &[]);
    let res_xlsb_7vis =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_7hid_7vis, None).unwrap();
    assert!(res_xlsb_7vis.partial);
    assert!(res_xlsb_7vis.previews[0].truncated_rows);
    assert_eq!(res_xlsb_7vis.previews[0].rows.len(), 6);

    // XLSB leading hidden ROWS (BrtRowHdr 0x10) + late BrtColInfo placed AFTER cells:
    let mut xlsb_hr_recs = Vec::new();
    for r in 0..9u32 {
        xlsb_hr_recs.extend(xlsb_row_hdr(r, true));
        xlsb_hr_recs.extend(xlsb_cell_st(1, "HiddenRowVal"));
    }
    for r in 9..16u32 {
        xlsb_hr_recs.extend(xlsb_row_hdr(r, false));
        xlsb_hr_recs.extend(xlsb_cell_st(0, "HiddenColVal"));
    }
    xlsb_hr_recs.extend(xlsb_row_hdr(16, false));
    xlsb_hr_recs.extend(xlsb_cell_st(1, "Inventory"));
    // Place BrtColInfo AFTER cells to verify pre-scan handles out-of-order column metadata:
    xlsb_hr_recs.extend(xlsb_col_info(0, 0, true));
    let xlsb_hr = build_xlsb_from_raw_sheets(&[("Inventory", 0, xlsb_hr_recs)], &[]);
    let res_xlsb_hr =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_hr, None).unwrap();
    assert!(!res_xlsb_hr.partial);
    assert_eq!(res_xlsb_hr.previews.len(), 1);
    assert_eq!(res_xlsb_hr.previews[0].rows, vec![vec!["Inventory"]]);

    // XLSB hidden-first AND visible-first hidden tabs combined with hidden columns:
    let xlsb_hid_first = build_xlsb_from_raw_sheets(
        &[
            ("SecretTab", 1, make_xlsb_hidden_col_sheet(0, 1)),
            ("Inventory", 0, make_xlsb_hidden_col_sheet(7, 1)),
        ],
        &[],
    );
    let res_xlsb_hf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_hid_first, None).unwrap();
    assert!(res_xlsb_hf.partial);
    assert_eq!(res_xlsb_hf.previews.len(), 1);
    assert_eq!(res_xlsb_hf.previews[0].sheet_index, 2);
    assert_eq!(res_xlsb_hf.previews[0].rows, vec![vec!["Inventory"]]);

    let xlsb_vis_first = build_xlsb_from_raw_sheets(
        &[
            ("Inventory", 0, make_xlsb_hidden_col_sheet(7, 1)),
            ("SecretTab", 1, make_xlsb_hidden_col_sheet(0, 1)),
        ],
        &[],
    );
    let res_xlsb_vf =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_vis_first, None).unwrap();
    assert!(res_xlsb_vf.partial);
    assert_eq!(res_xlsb_vf.previews.len(), 1);
    assert_eq!(res_xlsb_vf.previews[0].sheet_index, 1);
    assert_eq!(res_xlsb_vf.previews[0].rows, vec![vec!["Inventory"]]);

    // Adversarial hidden-column cell flood (> 262,144 hidden-column cells) MUST still hit cell cap!
    let mut col_flood = xlsb_col_info(0, 9_999, true);
    for r in 0u32..27 {
        col_flood.extend(xlsb_row_hdr(r, false));
        for c in 0u32..10_000 {
            col_flood.extend(xlsb_cell_rk(c, 1));
        }
    }
    let xlsb_col_flood = build_xlsb_from_raw_sheets(&[("HiddenColFlood", 0, col_flood)], &[]);
    let flood_err = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_col_flood,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(flood_err.anydoc_calls, 0);
    assert!(matches!(
        flood_err.outcome,
        TerminalOutcome::ResourceCap {
            code: "legacy_workbook_cell_cap",
            ..
        }
    ));
}

/// AOE-07R & AOE-13R: Preserves verified earlier sheets and exact observed `anydoc_calls` when a
/// later worksheet hits the 262,144-cell cap (both XLS and XLSB), reports exact `anydoc_calls: 0`
/// on pre-conversion corrupt/encrypted failures, and stops traversing later sheets early when
/// caller `max_chars` or `max_tokens` is exhausted.
#[test]
fn aoe_07r_and_aoe_13r_preserve_verified_earlier_sheets_exact_anydoc_calls_and_doc_budgets() {
    let dir = workbook_scratch("aoe-07r-13r");

    // --- 1. 2-sheet XLS: Sheet 1 "Summary" valid, Sheet 2 "Archive Grid" > 262,144 cells via MULRK ---
    let xls_summary = wrap_biff_worksheet(&[biff_labelsst(0, 0, 0)]);
    // 1,350 hidden rows x 200 MULRK cells = 270,000 cells (> 262,144) in ~2,700 records (<< 500,000)!
    let mut xls_bomb_recs = Vec::with_capacity(2_700);
    let mulrk_vals = vec![1i32; 200];
    for r in 0u16..1_350 {
        xls_bomb_recs.push(biff_row_rec(r, true));
        xls_bomb_recs.push(biff_mulrk(r, 0, &mulrk_vals));
    }
    let xls_bomb = wrap_biff_worksheet(&xls_bomb_recs);
    let two_sheet_xls = build_xls_from_raw_sheets(
        &[("Summary", 0, xls_summary), ("Archive Grid", 0, xls_bomb)],
        &["Verified summary"],
    );

    // Selecting [1] returns Summary cleanly (partial=false, capped=false, anydoc_calls=1):
    let xls_sel1 = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xls,
        &two_sheet_xls,
        Some(&[1]),
        None,
        None,
    )
    .unwrap();
    assert!(!xls_sel1.partial);
    assert!(!xls_sel1.capped);
    assert!(xls_sel1.terminal_cap.is_none());
    assert!(!xls_sel1.budget_exhausted);
    assert_eq!(xls_sel1.anydoc_calls, 1);
    assert_eq!(xls_sel1.previews.len(), 1);
    assert_eq!(xls_sel1.previews[0].sheet_index, 1);
    assert_eq!(xls_sel1.previews[0].sheet_name, "Summary");
    assert_eq!(xls_sel1.previews[0].rows, vec![vec!["Verified summary"]]);

    // Extracting whole workbook retains Summary, records Sheet 2 cap omission, and keeps exact anydoc_calls == 1:
    let xls_all = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xls,
        &two_sheet_xls,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(xls_all.partial);
    assert!(xls_all.capped);
    assert!(!xls_all.budget_exhausted);
    assert_eq!(xls_all.anydoc_calls, 1);
    assert_eq!(xls_all.previews.len(), 1);
    assert_eq!(xls_all.previews[0].sheet_index, 1);
    assert_eq!(xls_all.previews[0].sheet_name, "Summary");
    assert_eq!(xls_all.previews[0].rows, vec![vec!["Verified summary"]]);
    assert!(matches!(
        xls_all.terminal_cap,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_cell_cap",
            ..
        })
    ));
    assert_eq!(xls_all.omissions.len(), 1);
    assert_eq!(xls_all.omissions[0].sheet_index, 2);
    assert_eq!(
        xls_all.omissions[0].sheet_name.as_deref(),
        Some("Archive Grid")
    );
    assert_eq!(
        xls_all.omissions[0].reason,
        SheetOmissionReason::ResourceCap
    );

    // Selecting [2] directly hits cap before anydoc -> Err with exact anydoc_calls == 0:
    let xls_sel2_err = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xls,
        &two_sheet_xls,
        Some(&[2]),
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(xls_sel2_err.anydoc_calls, 0);
    assert!(matches!(
        xls_sel2_err.outcome,
        TerminalOutcome::ResourceCap {
            code: "legacy_workbook_cell_cap",
            ..
        }
    ));

    // --- 2. 2-sheet XLSB: Sheet 1 "Summary" valid, Sheet 2 "Archive Grid" > 262,144 cells ---
    let mut xlsb_summary = xlsb_row_hdr(0, false);
    xlsb_summary.extend(xlsb_cell_st(0, "Verified summary"));
    let mut xlsb_bomb = Vec::new();
    for r in 0u32..27 {
        xlsb_bomb.extend(xlsb_row_hdr(r, true));
        for c in 0u32..10_000 {
            xlsb_bomb.extend(xlsb_cell_rk(c, 1));
        }
    }
    let two_sheet_xlsb = build_xlsb_from_raw_sheets(
        &[("Summary", 0, xlsb_summary), ("Archive Grid", 0, xlsb_bomb)],
        &[],
    );
    let xlsb_path = write_bytes(&dir, "later_sheet_cap.xlsb", &two_sheet_xlsb);
    let pinned_xlsb = PinnedSource::open(&xlsb_path).unwrap();

    // Selecting [1] via pinned budgeted entry point:
    let xlsb_sel1 = extract_legacy_workbook_preview_pinned_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &pinned_xlsb,
        Some(&[1]),
        None,
        None,
    )
    .unwrap();
    assert!(!xlsb_sel1.partial);
    assert!(!xlsb_sel1.capped);
    assert!(xlsb_sel1.terminal_cap.is_none());
    assert_eq!(xlsb_sel1.anydoc_calls, 1);
    assert_eq!(xlsb_sel1.previews[0].rows, vec![vec!["Verified summary"]]);

    // Whole workbook via pinned budgeted entry point retains Summary + exact anydoc_calls == 1:
    let xlsb_all = extract_legacy_workbook_preview_pinned_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &pinned_xlsb,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(xlsb_all.partial);
    assert!(xlsb_all.capped);
    assert_eq!(xlsb_all.anydoc_calls, 1);
    assert_eq!(xlsb_all.previews.len(), 1);
    assert_eq!(xlsb_all.previews[0].sheet_index, 1);
    assert_eq!(xlsb_all.previews[0].sheet_name, "Summary");
    assert_eq!(xlsb_all.previews[0].rows, vec![vec!["Verified summary"]]);
    assert!(matches!(
        xlsb_all.terminal_cap,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_cell_cap",
            ..
        })
    ));
    assert_eq!(xlsb_all.omissions.len(), 1);
    assert_eq!(xlsb_all.omissions[0].sheet_index, 2);
    assert_eq!(
        xlsb_all.omissions[0].reason,
        SheetOmissionReason::ResourceCap
    );

    // --- 3. Pre-conversion corrupt XLS/XLSB returns LegacyWorkbookError with exact anydoc_calls == 0 ---
    let corrupt_xls_err: LegacyWorkbookError = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xls,
        b"not an ole2 file",
        None,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(corrupt_xls_err.anydoc_calls, 0);
    assert!(matches!(
        corrupt_xls_err.outcome,
        TerminalOutcome::LegacyFailure { .. }
    ));

    let corrupt_xlsb_err = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        b"not a zip file",
        None,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(corrupt_xlsb_err.anydoc_calls, 0);
    assert!(matches!(
        corrupt_xlsb_err.outcome,
        TerminalOutcome::LegacyFailure { .. }
    ));

    // --- 4. Multi-sheet XLS and XLSB with tight max_chars / max_tokens stop traversing early ---
    let multi_xls = build_xls_workbook(
        &[
            XlsSheetSpec {
                name: "First",
                state: 0,
                kind: "worksheet",
                rows: vec![vec!["AlphaHeader".into(), "BetaHeader".into()]],
            },
            XlsSheetSpec {
                name: "Second",
                state: 0,
                kind: "worksheet",
                rows: vec![vec!["GammaData".into(), "DeltaData".into()]],
            },
            XlsSheetSpec {
                name: "Third",
                state: 0,
                kind: "worksheet",
                rows: vec![vec!["EpsilonData".into(), "ZetaData".into()]],
            },
        ],
        None,
    );
    let xls_tight_chars = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xls,
        &multi_xls,
        None,
        Some(12),
        None,
    )
    .unwrap();
    assert!(xls_tight_chars.partial);
    assert!(xls_tight_chars.budget_exhausted);
    assert!(!xls_tight_chars.capped);
    assert_eq!(xls_tight_chars.anydoc_calls, 1);
    assert_eq!(xls_tight_chars.previews.len(), 1);
    assert_eq!(xls_tight_chars.previews[0].sheet_name, "First");
    assert_eq!(xls_tight_chars.omissions.len(), 2);
    assert!(
        xls_tight_chars
            .omissions
            .iter()
            .all(|o| o.reason == SheetOmissionReason::BudgetExhausted)
    );

    let multi_xlsb = build_xlsb_workbook(&[
        XlsbSheetSpec {
            name: "First",
            state: 0,
            kind: "worksheet",
            rows: vec![vec!["One Two".into()]],
        },
        XlsbSheetSpec {
            name: "Second",
            state: 0,
            kind: "worksheet",
            rows: vec![vec!["Three Four".into()]],
        },
        XlsbSheetSpec {
            name: "Third",
            state: 0,
            kind: "worksheet",
            rows: vec![vec!["Five Six".into()]],
        },
    ]);
    let xlsb_tight_tokens = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &multi_xlsb,
        None,
        None,
        Some(2),
    )
    .unwrap();
    assert!(xlsb_tight_tokens.partial);
    assert!(xlsb_tight_tokens.budget_exhausted);
    assert_eq!(xlsb_tight_tokens.anydoc_calls, 1);
    assert_eq!(xlsb_tight_tokens.previews.len(), 1);
    assert_eq!(xlsb_tight_tokens.previews[0].sheet_name, "First");
    assert_eq!(xlsb_tight_tokens.omissions.len(), 2);
    assert!(
        xlsb_tight_tokens
            .omissions
            .iter()
            .all(|o| o.reason == SheetOmissionReason::BudgetExhausted)
    );

    // Zero char budget stops BEFORE calling anydoc on any sheet (anydoc_calls == 0):
    let xlsb_zero_budget = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &multi_xlsb,
        None,
        Some(0),
        None,
    )
    .unwrap();
    assert!(xlsb_zero_budget.partial);
    assert!(xlsb_zero_budget.budget_exhausted);
    assert_eq!(xlsb_zero_budget.anydoc_calls, 0);
    assert!(xlsb_zero_budget.previews.is_empty());
    assert_eq!(xlsb_zero_budget.omissions.len(), 3);
}

/// AOE-14: XLSB per-sheet isolation preserves worksheet `.rels` and bounded VML drawing parts
/// so form-control checkboxes survive extraction both alongside cells and on checkbox-only tabs,
/// while enforcing the 4 MiB per-part VML safety cap.
#[test]
fn aoe_14_xlsb_isolation_preserves_worksheet_rels_and_bounded_vml_checkboxes() {
    const VML_REL: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing";
    let sheet2_rels = format!(
        r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{VML_REL}" Target="../drawings/vmlDrawing2.vml"/></Relationships>"#
    );
    let sheet3_rels = format!(
        r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{VML_REL}" Target="../drawings/vmlDrawing3.vml"/></Relationships>"#
    );
    let vml_with_cells = r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
        <v:shape id="_x0000_s1025" type="#_x0000_t201" style="position:absolute">
          <v:textbox><div><font>Roof</font></div></v:textbox>
          <x:ClientData ObjectType="Checkbox"><x:Anchor>1, 5, 0, 2, 2, 10, 1, 1</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
        </v:shape></xml>"##;
    let vml_only = r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
        <v:shape id="_x0000_s1026" type="#_x0000_t201" style="position:absolute">
          <v:textbox><div><font>Approved</font></div></v:textbox>
          <x:ClientData ObjectType="Checkbox"><x:Anchor>0, 0, 0, 0, 1, 0, 1, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
        </v:shape></xml>"##;

    // Sheet 1: hidden tab; Sheet 2: visible cell + VML checkbox; Sheet 3: checkbox-only tab (0 cells)!
    let mut sh1_hidden = xlsb_row_hdr(0, false);
    sh1_hidden.extend(xlsb_cell_st(0, "HiddenSecret"));
    let mut sh2_cells = xlsb_row_hdr(0, false);
    sh2_cells.extend(xlsb_cell_st(0, "Item"));
    let sh3_no_cells = Vec::new();

    let xlsb_bytes = build_xlsb_from_raw_sheets(
        &[
            ("HiddenFirst", 1, sh1_hidden),
            ("Checklist", 0, sh2_cells),
            ("OnlyBox", 0, sh3_no_cells),
        ],
        &[
            (
                "xl/worksheets/_rels/sheet2.bin.rels",
                sheet2_rels.into_bytes(),
            ),
            (
                "xl/drawings/vmlDrawing2.vml",
                vml_with_cells.as_bytes().to_vec(),
            ),
            (
                "xl/worksheets/_rels/sheet3.bin.rels",
                sheet3_rels.into_bytes(),
            ),
            ("xl/drawings/vmlDrawing3.vml", vml_only.as_bytes().to_vec()),
        ],
    );

    let res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_bytes, None).unwrap();
    assert!(res.partial); // HiddenFirst omitted
    assert_eq!(res.anydoc_calls, 2);
    assert_eq!(res.previews.len(), 2);
    assert_eq!(res.previews[0].sheet_index, 2);
    assert_eq!(res.previews[0].sheet_name, "Checklist");
    assert_eq!(res.previews[0].rows, vec![vec!["Item", "[x] Roof"]]);
    assert_eq!(res.previews[1].sheet_index, 3);
    assert_eq!(res.previews[1].sheet_name, "OnlyBox");
    assert_eq!(res.previews[1].rows, vec![vec!["[x] Approved"]]);

    // Bounded VML safety cap: Sheet 1 valid, Sheet 2 references > 4 MiB VML part -> preserves Sheet 1!
    let mut sh_ok = xlsb_row_hdr(0, false);
    sh_ok.extend(xlsb_cell_st(0, "SafeFirst"));
    let mut sh_vml_bomb = xlsb_row_hdr(0, false);
    sh_vml_bomb.extend(xlsb_cell_st(0, "BombRow"));
    let huge_vml = vec![b' '; (4 << 20) + 128];
    let vml_bomb_rels = format!(
        r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{VML_REL}" Target="../drawings/vmlBomb.vml"/></Relationships>"#
    );
    let xlsb_vml_cap = build_xlsb_from_raw_sheets(
        &[("SafeFirst", 0, sh_ok), ("VmlBomb", 0, sh_vml_bomb)],
        &[
            (
                "xl/worksheets/_rels/sheet2.bin.rels",
                vml_bomb_rels.into_bytes(),
            ),
            ("xl/drawings/vmlBomb.vml", huge_vml),
        ],
    );
    let cap_res = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_vml_cap,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(cap_res.partial);
    assert!(cap_res.capped);
    assert_eq!(cap_res.anydoc_calls, 1);
    assert_eq!(cap_res.previews.len(), 1);
    assert_eq!(cap_res.previews[0].sheet_name, "SafeFirst");
    assert!(matches!(
        cap_res.terminal_cap,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_vml_cap",
            ..
        })
    ));
}

/// Packs one BIFF8 `MERGEDCELLS` (`0x00E5`) record from `(r1, r2, c1, c2)` ranges.
fn biff_mergedcells(ranges: &[(u16, u16, u16, u16)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(2 + ranges.len() * 8);
    body.extend_from_slice(&(ranges.len() as u16).to_le_bytes());
    for &(r1, r2, c1, c2) in ranges {
        body.extend_from_slice(&r1.to_le_bytes());
        body.extend_from_slice(&r2.to_le_bytes());
        body.extend_from_slice(&c1.to_le_bytes());
        body.extend_from_slice(&c2.to_le_bytes());
    }
    biff_rec(0x00E5, &body)
}

/// Packs one BIFF8 `NUMBER` (`0x0203`) cell record at `(row, col)`.
fn biff_number(row: u16, col: u16, value: f64) -> Vec<u8> {
    let mut body = Vec::with_capacity(14);
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes()); // ixfe
    body.extend_from_slice(&value.to_le_bytes());
    biff_rec(0x0203, &body)
}

/// Packs one BIFF8 `FORMULA` (`0x0006`) record whose cached value is stored in a trailing `STRING`.
fn biff_formula_cached_str(row: u16, col: u16) -> Vec<u8> {
    let mut body = [0u8; 22];
    body[0..2].copy_from_slice(&row.to_le_bytes());
    body[2..4].copy_from_slice(&col.to_le_bytes());
    body[6] = 0x00; // cached string marker
    body[12] = 0xFF;
    body[13] = 0xFF;
    biff_rec(0x0006, &body)
}

/// Packs one BIFF8 `STRING` (`0x0207`) record in either compressed 8-bit (`wide = false`) or UTF-16LE.
fn biff_string_rec(value: &str, wide: bool) -> Vec<u8> {
    let mut body = Vec::new();
    if wide {
        let units: Vec<u16> = value.encode_utf16().collect();
        body.extend_from_slice(&(units.len() as u16).to_le_bytes());
        body.push(0x01); // UTF-16LE
        for u in units {
            body.extend_from_slice(&u.to_le_bytes());
        }
    } else {
        let raw = value.as_bytes();
        body.extend_from_slice(&(raw.len() as u16).to_le_bytes());
        body.push(0x00); // compressed Latin-1
        body.extend_from_slice(raw);
    }
    biff_rec(0x0207, &body)
}

/// Packs one BIFF8 `LABEL` (`0x0204`) cell record with compressed Latin-1 string.
fn biff_label_rec(row: u16, col: u16, value: &str) -> Vec<u8> {
    let raw = value.as_bytes();
    let mut body = Vec::with_capacity(9 + raw.len());
    body.extend_from_slice(&row.to_le_bytes());
    body.extend_from_slice(&col.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes()); // ixfe
    body.extend_from_slice(&(raw.len() as u16).to_le_bytes());
    body.push(0x00); // compressed Latin-1
    body.extend_from_slice(raw);
    biff_rec(0x0204, &body)
}

/// Packs BIFF8 `MSODRAWING` + `OBJ` + `TXO` + `CONTINUE` records for one anchored checkbox.
fn biff_checkbox_records(row: u16, col: u16, checked: bool, caption: &str) -> Vec<Vec<u8>> {
    // OfficeArt SP_CONTAINER(0xF004) wrapping CLIENT_ANCHOR(0xF010).
    let mut anchor_body = [0u8; 8];
    anchor_body[2..4].copy_from_slice(&col.to_le_bytes());
    anchor_body[6..8].copy_from_slice(&row.to_le_bytes());
    let mut mso = Vec::new();
    mso.extend_from_slice(&0x000Fu16.to_le_bytes()); // container ver_inst
    mso.extend_from_slice(&0xF004u16.to_le_bytes()); // SP_CONTAINER
    mso.extend_from_slice(&(8u32 + anchor_body.len() as u32).to_le_bytes());
    mso.extend_from_slice(&0x0000u16.to_le_bytes());
    mso.extend_from_slice(&0xF010u16.to_le_bytes()); // CLIENT_ANCHOR
    mso.extend_from_slice(&(anchor_body.len() as u32).to_le_bytes());
    mso.extend_from_slice(&anchor_body);

    // OBJ: FT_CMO (checkbox=0x000B) + FT_CBLS_DATA (state) + FT_END.
    let mut obj = Vec::new();
    obj.extend_from_slice(&0x0015u16.to_le_bytes()); // FT_CMO
    obj.extend_from_slice(&18u16.to_le_bytes());
    obj.extend_from_slice(&0x000Bu16.to_le_bytes()); // OT_CHECKBOX
    obj.extend_from_slice(&[0u8; 16]);
    obj.extend_from_slice(&0x0012u16.to_le_bytes()); // FT_CBLS_DATA
    obj.extend_from_slice(&8u16.to_le_bytes());
    obj.extend_from_slice(&u16::from(checked).to_le_bytes());
    obj.extend_from_slice(&[0u8; 6]);
    obj.extend_from_slice(&0x0000u16.to_le_bytes()); // FT_END
    obj.extend_from_slice(&0u16.to_le_bytes());

    // TXO + CONTINUE carrying compressed caption text.
    let mut txo = [0u8; 18];
    txo[10..12].copy_from_slice(&(caption.len() as u16).to_le_bytes());
    let mut cont = Vec::with_capacity(1 + caption.len());
    cont.push(0x00); // compressed Latin-1
    cont.extend_from_slice(caption.as_bytes());

    vec![
        biff_rec(0x00EC, &mso),
        biff_rec(0x005D, &obj),
        biff_rec(0x01B6, &txo),
        biff_rec(0x003C, &cont),
    ]
}

/// Packs one MS-XLSB `BrtMergeCell` (`176`) record covering `[r1..=r2, c1..=c2]`.
fn xlsb_merge_cell(r1: u32, r2: u32, c1: u32, c2: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(16);
    p.extend_from_slice(&r1.to_le_bytes());
    p.extend_from_slice(&r2.to_le_bytes());
    p.extend_from_slice(&c1.to_le_bytes());
    p.extend_from_slice(&c2.to_le_bytes());
    xlsb_rec(176, &p)
}

/// Packs one MS-XLSB `BrtCellReal` (`5`) floating-point cell record at column `col`.
fn xlsb_cell_real(col: u32, value: f64) -> Vec<u8> {
    let mut p = Vec::with_capacity(16);
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&value.to_le_bytes());
    xlsb_rec(5, &p)
}

/// Packs one MS-XLSB `BrtFmlaString` (`8`) cached-string formula record at column `col`.
fn xlsb_fmla_string(col: u32, value: &str) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend(xlsb_wstr(value));
    p.extend_from_slice(&[0u8; 6]); // trailing GrbitFmla + empty CellParsedFormula
    xlsb_rec(8, &p)
}

/// Packs one MS-XLSB `BrtCellIsst` (`7`) shared-string cell record at column `col`.
fn xlsb_cell_isst(col: u32, isst: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(12);
    p.extend_from_slice(&col.to_le_bytes());
    p.extend_from_slice(&0u32.to_le_bytes());
    p.extend_from_slice(&isst.to_le_bytes());
    xlsb_rec(7, &p)
}

/// Packs an MS-XLSB `sharedStrings.bin` stream from string slices.
fn xlsb_shared_strings(items: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in items {
        let mut p = vec![0u8];
        p.extend(xlsb_wstr(s));
        out.extend(xlsb_rec(19, &p)); // BrtSSTItem
    }
    out
}

/// Builds a deflate-compressed synthetic `.xlsb` OPC ZIP supporting optional `styles.bin`,
/// `sharedStrings.bin`, and extra entries (e.g. VML drawings).
fn build_xlsb_with_parts(
    sheets: &[(&str, u32, Vec<u8>)],
    styles: Option<&[u8]>,
    shared: Option<&[u8]>,
    extra_parts: &[(&str, Vec<u8>)],
) -> Vec<u8> {
    let mut wb_recs = Vec::new();
    let mut prop = 0u32.to_le_bytes().to_vec();
    prop.extend_from_slice(&0u32.to_le_bytes());
    prop.extend(xlsb_wstr(""));
    wb_recs.extend(xlsb_rec(153, &prop));

    let mut rels = String::new();
    let mut overrides = String::from(
        r#"<Override PartName="/xl/workbook.bin" ContentType="application/vnd.ms-excel.sheet.binary.macroEnabled.main"/>"#,
    );
    let mut owned: Vec<(String, Vec<u8>)> = Vec::new();
    for (idx, (name, state, body)) in sheets.iter().enumerate() {
        let num = idx + 1;
        let rid = format!("rId{num}");
        let mut p = Vec::new();
        p.extend_from_slice(&state.to_le_bytes());
        p.extend_from_slice(&(num as u32).to_le_bytes());
        p.extend(xlsb_wstr(&rid));
        p.extend(xlsb_wstr(name));
        wb_recs.extend(xlsb_rec(156, &p));
        rels.push_str(&format!(
            r#"<Relationship Id="{rid}" Type="{NS_R}/worksheet" Target="worksheets/sheet{num}.bin"/>"#
        ));
        overrides.push_str(&format!(
            r#"<Override PartName="/xl/worksheets/sheet{num}.bin" ContentType="application/vnd.ms-excel.worksheet"/>"#
        ));
        owned.push((format!("xl/worksheets/sheet{num}.bin"), body.clone()));
    }
    if let Some(st) = styles {
        rels.push_str(&format!(
            r#"<Relationship Id="rId90" Type="{NS_R}/styles" Target="styles.bin"/>"#
        ));
        owned.push(("xl/styles.bin".to_owned(), st.to_vec()));
    }
    if let Some(ss) = shared {
        rels.push_str(&format!(
            r#"<Relationship Id="rId91" Type="{NS_R}/sharedStrings" Target="sharedStrings.bin"/>"#
        ));
        owned.push(("xl/sharedStrings.bin".to_owned(), ss.to_vec()));
    }
    for (name, body) in extra_parts {
        owned.push(((*name).to_owned(), body.clone()));
    }

    let ct_xml = format!(
        r#"<Types xmlns="{NS_CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="bin" ContentType="application/octet-stream"/><Default Extension="vml" ContentType="application/vnd.openxmlformats-officedocument.vmlDrawing"/>{overrides}</Types>"#
    );
    let root_rels = format!(
        r#"<Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{NS_R}/officeDocument" Target="xl/workbook.bin"/></Relationships>"#
    );
    let wb_rels = format!(r#"<Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#);

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        let mut add = |name: &str, body: &[u8]| {
            zip.start_file(name, opts).unwrap();
            zip.write_all(body).unwrap();
        };
        add("[Content_Types].xml", ct_xml.as_bytes());
        add("_rels/.rels", root_rels.as_bytes());
        add("xl/_rels/workbook.bin.rels", wb_rels.as_bytes());
        add("xl/workbook.bin", &wb_recs);
        for (name, body) in &owned {
            add(name, body);
        }
        zip.finish().unwrap();
    }
    cursor.into_inner()
}

/// AOE-18: Hidden merge origins (hidden column OR hidden row, including inside XLS `MULRK`)
/// projecting into surviving visible cells preserve their merged heading identically to `anydoc`.
#[test]
fn aoe_18_xls_and_xlsb_preserve_merged_heading_from_hidden_origin_column() {
    let sst = ["Quarterly total", "Q1", "Q2", "HiddenJunk"];

    // --- 1. XLS: Visible-origin control vs hidden-origin column A1:B1 + hidden-origin row + MULRK ---
    let xls_visible_ctrl = wrap_biff_worksheet(&[
        biff_labelsst(0, 0, 0), // "Quarterly total" at visible A1
        biff_labelsst(1, 0, 1), // "Q1"
        biff_labelsst(1, 1, 2), // "Q2"
        biff_mergedcells(&[(0, 0, 0, 1)]),
    ]);
    let res_xls_ctrl = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xls,
        &build_xls_from_raw_sheets(&[("Totals", 0, xls_visible_ctrl)], &sst),
        None,
    )
    .unwrap();
    assert!(!res_xls_ctrl.partial);
    assert_eq!(res_xls_ctrl.previews[0].rows[0][0], "Quarterly total");

    // XLS hidden-origin column A (col 0 hidden), merge A1:C1 -> relocates (0,0) -> (0,1)!
    let mut xls_hidden_col = vec![biff_colinfo(0, 0, true)];
    // 7 hidden-column-only rows BEFORE the merged heading must NOT exhaust the 7-row quota!
    for r in 0..7u16 {
        xls_hidden_col.push(biff_labelsst(r, 0, 3));
    }
    xls_hidden_col.push(biff_labelsst(7, 0, 0)); // hidden origin (7, 0) = "Quarterly total"
    xls_hidden_col.push(biff_labelsst(8, 1, 1)); // visible (8, 1) = "Q1"
    xls_hidden_col.push(biff_labelsst(8, 2, 2)); // visible (8, 2) = "Q2"
    // Also a hidden-origin MULRK at (9, 0) = 42 merged across A10:B10 -> relocates to (9, 1)!
    xls_hidden_col.push(biff_mulrk(9, 0, &[42]));
    // Place MERGEDCELLS after cells (collected in Pass 1).
    xls_hidden_col.push(biff_mergedcells(&[(7, 7, 0, 2), (9, 9, 0, 1)]));

    let res_xls_hidden = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xls,
        &build_xls_from_raw_sheets(&[("Totals", 0, wrap_biff_worksheet(&xls_hidden_col))], &sst),
        None,
    )
    .unwrap();
    assert!(!res_xls_hidden.partial);
    assert_eq!(res_xls_hidden.previews.len(), 1);
    assert_eq!(
        res_xls_hidden.previews[0].rows,
        vec![
            vec!["Quarterly total", ""],
            vec!["Q1", "Q2"],
            vec!["42", ""],
        ]
    );

    // XLS hidden-origin ROW (row 0 hidden, merge A1:A2) -> relocates (0, 0) -> (1, 0)!
    let xls_hidden_row = wrap_biff_worksheet(&[
        biff_row_rec(0, true),
        biff_labelsst(0, 0, 0), // "Quarterly total" on hidden row 0
        biff_labelsst(2, 0, 1), // "Q1" on visible row 2
        biff_mergedcells(&[(0, 1, 0, 0)]),
    ]);
    let res_xls_hrow = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xls,
        &build_xls_from_raw_sheets(&[("RowMerge", 0, xls_hidden_row)], &sst),
        None,
    )
    .unwrap();
    assert!(!res_xls_hrow.partial);
    assert_eq!(
        res_xls_hrow.previews[0].rows,
        vec![vec!["Quarterly total"], vec!["Q1"]]
    );

    // --- 2. XLSB: Visible-origin control vs hidden-origin column A1:C1 & hidden-origin row ---
    let mut xlsb_ctrl = xlsb_row_hdr(0, false);
    xlsb_ctrl.extend(xlsb_cell_st(0, "Quarterly total"));
    xlsb_ctrl.extend(xlsb_row_hdr(1, false));
    xlsb_ctrl.extend(xlsb_cell_st(0, "Q1"));
    xlsb_ctrl.extend(xlsb_cell_st(1, "Q2"));
    xlsb_ctrl.extend(xlsb_merge_cell(0, 0, 0, 1));
    let res_xlsb_ctrl = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xlsb,
        &build_xlsb_from_raw_sheets(&[("Totals", 0, xlsb_ctrl)], &[]),
        None,
    )
    .unwrap();
    assert!(!res_xlsb_ctrl.partial);
    assert_eq!(res_xlsb_ctrl.previews[0].rows[0][0], "Quarterly total");

    // XLSB hidden-origin column 0 merged across cols 0..=2 (A1:C1) + 7 hidden leading rows.
    let mut xlsb_hidden_col = xlsb_col_info(0, 0, true);
    for r in 0..7u32 {
        xlsb_hidden_col.extend(xlsb_row_hdr(r, false));
        xlsb_hidden_col.extend(xlsb_cell_st(0, "HiddenJunk"));
    }
    xlsb_hidden_col.extend(xlsb_row_hdr(7, false));
    xlsb_hidden_col.extend(xlsb_cell_st(0, "Quarterly total"));
    xlsb_hidden_col.extend(xlsb_row_hdr(8, false));
    xlsb_hidden_col.extend(xlsb_cell_st(1, "Q1"));
    xlsb_hidden_col.extend(xlsb_cell_st(2, "Q2"));
    xlsb_hidden_col.extend(xlsb_merge_cell(7, 7, 0, 2));

    let res_xlsb_hidden = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xlsb,
        &build_xlsb_from_raw_sheets(&[("Totals", 0, xlsb_hidden_col)], &[]),
        None,
    )
    .unwrap();
    assert!(!res_xlsb_hidden.partial);
    assert_eq!(res_xlsb_hidden.previews.len(), 1);
    assert_eq!(
        res_xlsb_hidden.previews[0].rows,
        vec![vec!["Quarterly total", ""], vec!["Q1", "Q2"]]
    );

    // XLSB hidden-origin ROW (row 0 hidden, merge A1:A2) -> relocates (0,0) -> (1,0)!
    let mut xlsb_hidden_row = xlsb_row_hdr(0, true);
    xlsb_hidden_row.extend(xlsb_cell_st(0, "Quarterly total"));
    xlsb_hidden_row.extend(xlsb_row_hdr(2, false));
    xlsb_hidden_row.extend(xlsb_cell_st(0, "Q1"));
    xlsb_hidden_row.extend(xlsb_merge_cell(0, 1, 0, 0));

    let res_xlsb_hrow = extract_legacy_workbook_preview(
        LegacyWorkbookFormat::Xlsb,
        &build_xlsb_from_raw_sheets(&[("RowMerge", 0, xlsb_hidden_row)], &[]),
        None,
    )
    .unwrap();
    assert!(!res_xlsb_hrow.partial);
    assert_eq!(
        res_xlsb_hrow.previews[0].rows,
        vec![vec!["Quarterly total"], vec!["Q1"]]
    );
}

/// AOE-19: Hidden-row form-control checkboxes in XLSB (VML) and XLS (`MSODRAWING`/`OBJ`/`TXO`)
/// are omitted identically to `anydoc`, while visible-row checkboxes are retained.
#[test]
fn aoe_19_xlsb_hides_checkbox_on_hidden_row_and_keeps_visible_checkbox() {
    const VML_REL: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing";

    let vml_single_row0 = r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
        <v:shape id="_x0000_s1025" type="#_x0000_t201" style="position:absolute">
          <v:textbox><div><font>Approved</font></div></v:textbox>
          <x:ClientData ObjectType="Checkbox"><x:Anchor>0, 0, 0, 0, 1, 0, 1, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
        </v:shape></xml>"##;

    let vml_mixed_rows = r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
        <v:shape id="_x0000_s1026" type="#_x0000_t201" style="position:absolute">
          <v:textbox><div><font>Approved</font></div></v:textbox>
          <x:ClientData ObjectType="Checkbox"><x:Anchor>0, 0, 1, 0, 1, 0, 2, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
        </v:shape>
        <v:shape id="_x0000_s1027" type="#_x0000_t201" style="position:absolute">
          <v:textbox><div><font>Verified</font></div></v:textbox>
          <x:ClientData ObjectType="Checkbox"><x:Anchor>0, 0, 2, 0, 1, 0, 3, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
        </v:shape></xml>"##;

    let sh_rels = |n: usize| {
        format!(
            r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}"><Relationship Id="rId1" Type="{VML_REL}" Target="../drawings/vmlDrawing{n}.vml"/></Relationships>"#
        )
    };

    // Sheet 1: Visible row 0 + VML checkbox "Approved" -> MUST emit "[x] Approved".
    let sh1_visible_box = xlsb_row_hdr(0, false);
    // Sheet 2: Hidden row 0 (no cells!) + VML checkbox "Approved" -> MUST be Empty, NEVER "Approved".
    let sh2_hidden_box_only = xlsb_row_hdr(0, true);
    // Sheet 3: Visible cell row 0 ("Item") + hidden row 1 (no cells!) with "Approved" + visible row 2 with "Verified".
    let mut sh3_mixed = xlsb_row_hdr(0, false);
    sh3_mixed.extend(xlsb_cell_st(0, "Item"));
    sh3_mixed.extend(xlsb_row_hdr(1, true));
    sh3_mixed.extend(xlsb_row_hdr(2, false));

    let xlsb_bytes = build_xlsb_from_raw_sheets(
        &[
            ("VisibleBox", 0, sh1_visible_box),
            ("HiddenBoxOnly", 0, sh2_hidden_box_only),
            ("MixedRows", 0, sh3_mixed),
        ],
        &[
            (
                "xl/worksheets/_rels/sheet1.bin.rels",
                sh_rels(1).into_bytes(),
            ),
            (
                "xl/drawings/vmlDrawing1.vml",
                vml_single_row0.as_bytes().to_vec(),
            ),
            (
                "xl/worksheets/_rels/sheet2.bin.rels",
                sh_rels(2).into_bytes(),
            ),
            (
                "xl/drawings/vmlDrawing2.vml",
                vml_single_row0.as_bytes().to_vec(),
            ),
            (
                "xl/worksheets/_rels/sheet3.bin.rels",
                sh_rels(3).into_bytes(),
            ),
            (
                "xl/drawings/vmlDrawing3.vml",
                vml_mixed_rows.as_bytes().to_vec(),
            ),
        ],
    );

    let res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_bytes, None).unwrap();
    assert!(res.partial); // HiddenBoxOnly omitted as Empty
    assert_eq!(res.previews.len(), 2);
    assert_eq!(res.previews[0].sheet_name, "VisibleBox");
    assert_eq!(res.previews[0].rows, vec![vec!["[x] Approved"]]);
    assert_eq!(res.previews[1].sheet_name, "MixedRows");
    assert_eq!(
        res.previews[1].rows,
        vec![vec!["Item"], vec!["[x] Verified"]]
    );
    assert!(
        !res.previews[1]
            .rows
            .iter()
            .flatten()
            .any(|cell| cell.contains("Approved")),
        "hidden-row checkbox leaked into MixedRows preview: {:?}",
        res.previews[1].rows
    );
    assert_eq!(res.omissions.len(), 1);
    assert_eq!(res.omissions[0].sheet_index, 2);
    assert_eq!(res.omissions[0].reason, SheetOmissionReason::Empty);

    // XLS BIFF8 hidden-row checkbox: cell on row 0 ("Item"), hidden checkbox "Approved" on row 1,
    // visible checkbox "Verified" on row 2, with hidden ROW(1) placed AFTER drawings!
    let mut xls_recs = vec![biff_labelsst(0, 0, 0)];
    xls_recs.extend(biff_checkbox_records(1, 0, true, "Approved"));
    xls_recs.extend(biff_checkbox_records(2, 0, true, "Verified"));
    xls_recs.push(biff_row_rec(1, true)); // late hidden ROW record after drawings
    let xls_hidden_only = wrap_biff_worksheet(&{
        let mut r = biff_checkbox_records(0, 0, true, "Approved");
        r.push(biff_row_rec(0, true));
        r
    });
    let xls_bytes = build_xls_from_raw_sheets(
        &[
            ("MixedXls", 0, wrap_biff_worksheet(&xls_recs)),
            ("HiddenXlsOnly", 0, xls_hidden_only),
        ],
        &["Item"],
    );
    let xls_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, None).unwrap();
    assert!(xls_res.partial);
    assert_eq!(xls_res.previews.len(), 1);
    assert_eq!(xls_res.previews[0].sheet_name, "MixedXls");
    assert_eq!(
        xls_res.previews[0].rows,
        vec![vec!["Item"], vec!["[x] Verified"]]
    );
    assert_eq!(xls_res.omissions.len(), 1);
    assert_eq!(xls_res.omissions[0].sheet_index, 2);
    assert_eq!(xls_res.omissions[0].reason, SheetOmissionReason::Empty);
}

/// AOE-23: Leading whitespace-only cached formula strings (`FORMULA`+`STRING` in XLS,
/// `BrtFmlaString` in XLSB) and blank string cells (`LABEL`/`LABELSST`/`BrtCellSt`/`BrtCellIsst`)
/// must NOT consume the 7-row preview quota and drop subsequent visible numeric rows (`123.5`).
#[test]
fn aoe_23_xls_and_xlsb_skip_whitespace_only_cached_formula_and_string_rows() {
    // --- 1. XLS: 7 leading cached " " formulas (both compressed & UTF-16LE) + blank LABEL + blank LABELSST before 123.5 ---
    let mut xls_recs = Vec::new();
    for r in 0..7u16 {
        xls_recs.push(biff_formula_cached_str(r, 0));
        xls_recs.push(biff_string_rec(" ", r % 2 == 1));
    }
    xls_recs.push(biff_label_rec(7, 0, "   ")); // whitespace-only LABEL
    xls_recs.push(biff_labelsst(8, 0, 0)); // whitespace-only SST entry 0
    // Row 9: visible numeric cell 123.5
    xls_recs.push(biff_number(9, 0, 123.5));
    // Row 10: real non-blank cached formula string
    xls_recs.push(biff_formula_cached_str(10, 0));
    xls_recs.push(biff_string_rec("RealFormula", false));

    let xls_bytes = build_xls_from_raw_sheets(
        &[("BlankFormulas", 0, wrap_biff_worksheet(&xls_recs))],
        &["   "],
    );
    let xls_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &xls_bytes, None).unwrap();
    assert!(!xls_res.partial);
    assert_eq!(xls_res.previews.len(), 1);
    assert_eq!(
        xls_res.previews[0].rows,
        vec![vec!["123.5"], vec!["RealFormula"]]
    );

    // --- 2. XLSB: 7 leading BrtFmlaString(" ") + blank BrtCellSt + blank BrtCellIsst before 123.5 ---
    let mut xlsb_recs = Vec::new();
    for r in 0..7u32 {
        xlsb_recs.extend(xlsb_row_hdr(r, false));
        xlsb_recs.extend(xlsb_fmla_string(0, " "));
    }
    xlsb_recs.extend(xlsb_row_hdr(7, false));
    xlsb_recs.extend(xlsb_cell_st(0, " \t "));
    xlsb_recs.extend(xlsb_row_hdr(8, false));
    xlsb_recs.extend(xlsb_cell_isst(0, 0));
    xlsb_recs.extend(xlsb_row_hdr(9, false));
    xlsb_recs.extend(xlsb_cell_real(0, 123.5));
    xlsb_recs.extend(xlsb_row_hdr(10, false));
    xlsb_recs.extend(xlsb_fmla_string(0, "RealFormula"));

    let xlsb_sst = xlsb_shared_strings(&["   "]);
    let xlsb_bytes = build_xlsb_with_parts(
        &[("BlankFormulas", 0, xlsb_recs)],
        None,
        Some(&xlsb_sst),
        &[],
    );
    let xlsb_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_bytes, None).unwrap();
    assert!(!xlsb_res.partial);
    assert_eq!(xlsb_res.previews.len(), 1);
    assert_eq!(
        xlsb_res.previews[0].rows,
        vec![vec!["123.5"], vec!["RealFormula"]]
    );
}

/// AOE-20: Hitting the per-unit `MAX_UNIT_CHARS` (65,536) ceiling on Sheet 1 with only 2 tokens
/// must NOT falsely exhaust an ample `--max-tokens 100` document budget for Sheet 2 (`Summary`).
#[test]
fn aoe_20_per_unit_char_cap_does_not_exhaust_ample_token_budget_for_later_sheets() {
    // Sheet 1: 2 giant words totaling > 65,536 chars so per-unit truncation triggers with only 2 tokens!
    let huge_tok_a = "A".repeat(32_768);
    let huge_tok_b = "B".repeat(32_770);

    let mut sh1 = xlsb_row_hdr(0, false);
    sh1.extend(xlsb_cell_st(0, &huge_tok_a));
    sh1.extend(xlsb_cell_st(1, &huge_tok_b));
    let mut sh2 = xlsb_row_hdr(0, false);
    sh2.extend(xlsb_cell_st(0, "Summary"));

    let xlsb_bytes =
        build_xlsb_with_parts(&[("Giant", 0, sh1), ("Summary", 0, sh2)], None, None, &[]);

    // Ample token budget (100 tokens, unconstrained max_chars): BOTH sheets must be retained!
    let res = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_bytes,
        None,
        None,
        Some(100),
    )
    .unwrap();
    assert!(!res.budget_exhausted);
    assert!(res.omissions.is_empty());
    assert_eq!(res.anydoc_calls, 2);
    assert_eq!(res.previews.len(), 2);
    assert_eq!(res.previews[0].sheet_name, "Giant");
    assert_eq!(res.previews[1].sheet_name, "Summary");
    assert_eq!(res.previews[1].rows, vec![vec!["Summary"]]);

    // Control: when max_tokens == Some(2), Sheet 1 actually exhausts remaining_tokens == Some(0),
    // so Sheet 2 IS omitted as BudgetExhausted without calling anydoc a second time.
    let exhausted = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_bytes,
        None,
        None,
        Some(2),
    )
    .unwrap();
    assert!(exhausted.budget_exhausted);
    assert_eq!(exhausted.anydoc_calls, 1);
    assert_eq!(exhausted.previews.len(), 1);
    assert_eq!(exhausted.omissions.len(), 1);
    assert_eq!(
        exhausted.omissions[0].reason,
        SheetOmissionReason::BudgetExhausted
    );
}

/// AOE-21: Verifies exact row-boundary clamping (`MAX_UNIT_CHARS + 1`), cumulative 64 MiB
/// isolation copy cap preserving verified earlier sheets (`legacy_workbook_isolation_cap`),
/// and typed `TerminalOutcome::ResourceCap` preservation for oversized XLSB ZIP members.
#[test]
fn aoe_21_clamp_preview_exact_row_boundary_and_cumulative_isolation_cap_and_typed_xlsb_member_cap()
{
    // --- 1. Exact row-boundary clamp through real XLSB extraction ---
    // Row 0 has exact `MAX_UNIT_CHARS + 1` (65,537) chars; Row 1 must be clamped away!
    let exact_boundary_cell = "Z".repeat(65_537);
    let mut sh_exact = xlsb_row_hdr(0, false);
    sh_exact.extend(xlsb_cell_st(0, &exact_boundary_cell));
    sh_exact.extend(xlsb_row_hdr(1, false));
    sh_exact.extend(xlsb_cell_st(0, "SecondRowMustBeDroppedByClamp"));
    let xlsb_exact = build_xlsb_with_parts(&[("ExactBoundary", 0, sh_exact)], None, None, &[]);
    let res_exact =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_exact, None).unwrap();
    assert_eq!(res_exact.previews.len(), 1);
    assert_eq!(
        res_exact.previews[0].rows.len(),
        1,
        "Row 1 must be dropped when Row 0 fills exact MAX_UNIT_CHARS + 1 boundary"
    );
    assert_eq!(res_exact.previews[0].rows[0][0].len(), 65_537);

    // --- 2. Cumulative 64 MiB isolation copy cap preserves verified earlier sheets ---
    // One valid 7.8 MB styles.bin (< 8 MiB MAX_LEGACY_STYLES_BYTES) copied across 10 sheets:
    // 8 * 7.8 MB = 62.4 MB <= 64 MiB succeed; Sheet 9 (70.2 MB > 64 MiB) hits isolation cap!
    let big_styles_payload = vec![0u8; 7_800_000];
    let big_styles_bin = xlsb_rec(0x0001, &big_styles_payload);
    let mut ten_sheets: Vec<(String, u32, Vec<u8>)> = Vec::with_capacity(10);
    for idx in 1..=10 {
        let mut sh = xlsb_row_hdr(0, false);
        sh.extend(xlsb_cell_st(0, &format!("Sheet{idx}Val")));
        ten_sheets.push((format!("S{idx}"), 0, sh));
    }
    let ten_refs: Vec<(&str, u32, Vec<u8>)> = ten_sheets
        .iter()
        .map(|(n, s, b)| (n.as_str(), *s, b.clone()))
        .collect();
    let xlsb_iso_cap = build_xlsb_with_parts(&ten_refs, Some(&big_styles_bin), None, &[]);
    let iso_res = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_iso_cap,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(iso_res.partial);
    assert!(iso_res.capped);
    assert_eq!(iso_res.previews.len(), 8);
    assert_eq!(iso_res.anydoc_calls, 8);
    assert_eq!(iso_res.previews[0].sheet_name, "S1");
    assert_eq!(iso_res.previews[7].sheet_name, "S8");
    assert!(matches!(
        iso_res.terminal_cap,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_isolation_cap",
            ..
        })
    ));
    assert_eq!(iso_res.omissions.len(), 1);
    assert_eq!(iso_res.omissions[0].sheet_index, 9);
    assert_eq!(
        iso_res.omissions[0].reason,
        SheetOmissionReason::ResourceCap
    );

    // --- 3. Oversized XLSB worksheet member (> 16 MiB) preserves typed ResourceCap ---
    // Sheet 1 valid, Sheet 2 > 16 MiB decompressed -> preserves Sheet 1 with capped=true & ResourceCap!
    let mut sh1_ok = xlsb_row_hdr(0, false);
    sh1_ok.extend(xlsb_cell_st(0, "VerifiedFirst"));
    let huge_sheet2 = vec![0u8; (16 << 20) + 1024];
    let xlsb_huge_sheet = build_xlsb_with_parts(
        &[("VerifiedFirst", 0, sh1_ok), ("HugeMember", 0, huge_sheet2)],
        None,
        None,
        &[],
    );
    let huge_sheet_res = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_huge_sheet,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(huge_sheet_res.partial);
    assert!(huge_sheet_res.capped);
    assert_eq!(huge_sheet_res.anydoc_calls, 1);
    assert_eq!(huge_sheet_res.previews.len(), 1);
    assert_eq!(huge_sheet_res.previews[0].sheet_name, "VerifiedFirst");
    assert!(
        huge_sheet_res
            .terminal_cap
            .as_ref()
            .is_some_and(TerminalOutcome::is_resource_cap),
        "expected typed ResourceCap on oversized sheet member, got {:?}",
        huge_sheet_res.terminal_cap
    );
    assert_eq!(huge_sheet_res.omissions.len(), 1);
    assert_eq!(
        huge_sheet_res.omissions[0].reason,
        SheetOmissionReason::ResourceCap
    );

    // --- 4. Oversized styles.bin (> 8 MiB) returns Err(ResourceCap), NEVER LegacyFailure ---
    let mut sh_small = xlsb_row_hdr(0, false);
    sh_small.extend(xlsb_cell_st(0, "Ok"));
    let oversized_styles = vec![0u8; (8 << 20) + 1024];
    let xlsb_huge_styles =
        build_xlsb_with_parts(&[("One", 0, sh_small)], Some(&oversized_styles), None, &[]);
    let styles_err = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_huge_styles,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(styles_err.anydoc_calls, 0);
    assert!(
        styles_err.outcome.is_resource_cap(),
        "expected typed ResourceCap for >8 MiB styles.bin, got {:?}",
        styles_err.outcome
    );
}

/// Audit-4 Finding 3: XLSB (and XLS) visible merge geometry is preserved up to the 256-column
/// and 6-row preview caps for both visible and hidden merge origins, while >256-column and giant
/// vertical merges clip safely and report accurate truncation flags.
///
/// Accepts no parameters. Panics if XLSB wide merges clip to populated-cell width or fail to
/// truncate oversized merges cleanly.
#[test]
fn audit4_xlsb_wide_merge_preserves_visible_column_extent_visible_and_hidden_origin() {
    // 1. Visible origin: A1:D1 ("Quarterly total") + B2 = 42 -> 4 columns (A:D).
    let mut vis_sheet = xlsb_row_hdr(0, false);
    vis_sheet.extend(xlsb_cell_st(0, "Quarterly total"));
    vis_sheet.extend(xlsb_row_hdr(1, false));
    vis_sheet.extend(xlsb_cell_real(1, 42.0));
    vis_sheet.extend(xlsb_merge_cell(0, 0, 0, 3));
    let vis_bytes = build_xlsb_from_raw_sheets(&[("Totals", 0, vis_sheet)], &[]);
    let vis_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &vis_bytes, None).unwrap();
    assert!(!vis_res.partial);
    assert_eq!(vis_res.previews.len(), 1);
    assert!(!vis_res.previews[0].truncated_cols);
    assert!(!vis_res.previews[0].truncated_rows);
    assert_eq!(vis_res.previews[0].total_observed_cols, 4);
    assert_eq!(
        vis_res.previews[0].rows,
        vec![vec!["Quarterly total", "", "", ""], vec!["", "42", "", ""],]
    );

    // 2. Hidden origin: col A hidden, A1:D1 ("Quarterly total") + B2 = 42 -> 3 visible columns (B:D).
    let mut hid_sheet = xlsb_col_info(0, 0, true);
    hid_sheet.extend(xlsb_row_hdr(0, false));
    hid_sheet.extend(xlsb_cell_st(0, "Quarterly total"));
    hid_sheet.extend(xlsb_row_hdr(1, false));
    hid_sheet.extend(xlsb_cell_real(1, 42.0));
    hid_sheet.extend(xlsb_merge_cell(0, 0, 0, 3));
    let hid_bytes = build_xlsb_from_raw_sheets(&[("Totals", 0, hid_sheet)], &[]);
    let hid_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &hid_bytes, None).unwrap();
    assert!(!hid_res.partial);
    assert_eq!(hid_res.previews.len(), 1);
    assert!(!hid_res.previews[0].truncated_cols);
    assert!(!hid_res.previews[0].truncated_rows);
    assert_eq!(hid_res.previews[0].total_observed_cols, 3);
    assert_eq!(
        hid_res.previews[0].rows,
        vec![vec!["Quarterly total", "", ""], vec!["42", "", ""]]
    );

    // 3. >256-col merge (cols 0..=300 = 301 visible cols) clips safely at 256 cols with truncated_cols = true.
    let mut wide_sheet = xlsb_row_hdr(0, false);
    wide_sheet.extend(xlsb_cell_st(0, "Wide banner"));
    wide_sheet.extend(xlsb_row_hdr(1, false));
    wide_sheet.extend(xlsb_cell_real(1, 42.0));
    wide_sheet.extend(xlsb_merge_cell(0, 0, 0, 300));
    let wide_bytes = build_xlsb_from_raw_sheets(&[("Wide", 0, wide_sheet)], &[]);
    let wide_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &wide_bytes, None).unwrap();
    assert!(wide_res.partial);
    assert_eq!(wide_res.previews.len(), 1);
    assert!(wide_res.previews[0].truncated_cols);
    assert_eq!(wide_res.previews[0].rows[0].len(), MAX_PREVIEW_COLS);
    assert_eq!(wide_res.previews[0].rows[1].len(), MAX_PREVIEW_COLS);
    assert_eq!(wide_res.previews[0].rows[0][0], "Wide banner");
    assert_eq!(wide_res.previews[0].rows[1][1], "42");
    assert_eq!(wide_res.previews[0].total_observed_cols, 301);

    // 4. Giant vertical merge (A1:A50000) clips safely with truncated_rows = true in XLSB and XLS.
    let mut tall_xlsb = xlsb_row_hdr(0, false);
    tall_xlsb.extend(xlsb_cell_st(0, "TallHeader"));
    tall_xlsb.extend(xlsb_merge_cell(0, 49_999, 0, 0));
    let tall_xlsb_bytes = build_xlsb_from_raw_sheets(&[("Tall", 0, tall_xlsb)], &[]);
    let tall_xlsb_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &tall_xlsb_bytes, None)
            .unwrap();
    assert!(tall_xlsb_res.partial);
    assert!(tall_xlsb_res.previews[0].truncated_rows);
    assert_eq!(tall_xlsb_res.previews[0].rows[0], vec!["TallHeader"]);

    let tall_xls_bytes = build_xls_from_raw_sheets(
        &[(
            "Tall",
            0,
            wrap_biff_worksheet(&[
                biff_labelsst(0, 0, 0),
                biff_mergedcells(&[(0, 49_999, 0, 0)]),
            ]),
        )],
        &["TallHeader"],
    );
    let tall_xls_res =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xls, &tall_xls_bytes, None).unwrap();
    assert!(tall_xls_res.partial);
    assert!(tall_xls_res.previews[0].truncated_rows);
    assert_eq!(tall_xls_res.previews[0].rows[0], vec!["TallHeader"]);
}

/// Audit-4 Finding 4: XLSB 16-part VML drawing quota succeeds completely at 16 parts (retaining
/// all 16 captions) and returns typed `TerminalOutcome::ResourceCap { code: "legacy_workbook_vml_cap" }`
/// at 17 parts instead of silently dropping the 17th part, preserving earlier verified sheets.
///
/// Accepts no parameters. Panics if 16 parts fail, captions drop, or 17 parts succeed silently.
#[test]
fn audit4_xlsb_vml_part_quota_16_succeeds_and_17_returns_typed_vml_cap() {
    const VML_REL: &str =
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/vmlDrawing";

    let build_vml_parts = |sheet_num: usize, count: usize| -> Vec<(String, Vec<u8>)> {
        let mut rels = String::new();
        let mut extras: Vec<(String, Vec<u8>)> = Vec::with_capacity(count + 1);
        for idx in 0..count {
            let num = idx + 1;
            let row = idx / 4;
            let col = idx % 4;
            rels.push_str(&format!(
                r#"<Relationship Id="rId{num}" Type="{VML_REL}" Target="../drawings/vmlDrawing{sheet_num}_{num}.vml"/>"#
            ));
            let vml = format!(
                r##"<xml xmlns:v="urn:schemas-microsoft-com:vml" xmlns:x="urn:schemas-microsoft-com:office:excel">
                  <v:shape id="_x0000_s{num}" type="#_x0000_t201" style="position:absolute">
                    <v:textbox><div><font>Cap{num:02}</font></div></v:textbox>
                    <x:ClientData ObjectType="Checkbox"><x:Anchor>{col}, 0, {row}, 0, {col}, 0, {row}, 0</x:Anchor><x:Checked>1</x:Checked></x:ClientData>
                  </v:shape></xml>"##
            );
            extras.push((
                format!("xl/drawings/vmlDrawing{sheet_num}_{num}.vml"),
                vml.into_bytes(),
            ));
        }
        let sh_rels = format!(
            r#"<?xml version="1.0"?><Relationships xmlns="{NS_PKG}">{rels}</Relationships>"#
        );
        extras.push((
            format!("xl/worksheets/_rels/sheet{sheet_num}.bin.rels"),
            sh_rels.into_bytes(),
        ));
        extras
    };

    // 1. Exactly 16 VML parts on Sheet 1 -> Complete (Ok, partial == false, all 16 captions retained).
    let extras16 = build_vml_parts(1, 16);
    let extras16_refs: Vec<(&str, Vec<u8>)> = extras16
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let xlsb_16 =
        build_xlsb_from_raw_sheets(&[("Controls16", 0, xlsb_row_hdr(0, false))], &extras16_refs);
    let res16 =
        extract_legacy_workbook_preview(LegacyWorkbookFormat::Xlsb, &xlsb_16, None).unwrap();
    assert!(!res16.partial);
    assert!(!res16.capped);
    assert!(res16.omissions.is_empty());
    assert_eq!(res16.previews.len(), 1);
    let flat16: Vec<&str> = res16.previews[0]
        .rows
        .iter()
        .flatten()
        .map(String::as_str)
        .collect();
    for num in 1..=16 {
        let expected = format!("[x] Cap{num:02}");
        assert!(
            flat16.contains(&expected.as_str()),
            "missing caption {expected} in 16-part VML sheet: {flat16:?}"
        );
    }

    // 2. 17 VML parts on Sheet 2 after verified Sheet 1 ("Summary") -> Partial preserving Sheet 1 + legacy_workbook_vml_cap!
    let mut summary_sheet = xlsb_row_hdr(0, false);
    summary_sheet.extend(xlsb_cell_st(0, "Verified summary"));
    let extras17 = build_vml_parts(2, 17);
    let extras17_refs: Vec<(&str, Vec<u8>)> = extras17
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let xlsb_two_17 = build_xlsb_from_raw_sheets(
        &[
            ("Summary", 0, summary_sheet),
            ("Controls17", 0, xlsb_row_hdr(0, false)),
        ],
        &extras17_refs,
    );
    let res17 = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_two_17,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(res17.partial);
    assert!(res17.capped);
    assert_eq!(res17.anydoc_calls, 1);
    assert_eq!(res17.previews.len(), 1);
    assert_eq!(res17.previews[0].sheet_name, "Summary");
    assert_eq!(res17.previews[0].rows, vec![vec!["Verified summary"]]);
    assert_eq!(res17.omissions.len(), 1);
    assert_eq!(res17.omissions[0].sheet_index, 2);
    assert_eq!(res17.omissions[0].reason, SheetOmissionReason::ResourceCap);
    assert!(matches!(
        res17.terminal_cap,
        Some(TerminalOutcome::ResourceCap {
            code: "legacy_workbook_vml_cap",
            ..
        })
    ));

    // 3. 17 VML parts on a single-sheet workbook -> Err(ResourceCap { code: "legacy_workbook_vml_cap" }) with 0 anydoc calls!
    let extras17_single = build_vml_parts(1, 17);
    let extras17_single_refs: Vec<(&str, Vec<u8>)> = extras17_single
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let xlsb_single_17 = build_xlsb_from_raw_sheets(
        &[("Controls17", 0, xlsb_row_hdr(0, false))],
        &extras17_single_refs,
    );
    let err17 = extract_legacy_workbook_preview_budgeted(
        LegacyWorkbookFormat::Xlsb,
        &xlsb_single_17,
        None,
        None,
        None,
    )
    .unwrap_err();
    assert_eq!(err17.anydoc_calls, 0);
    assert!(matches!(
        err17.outcome,
        TerminalOutcome::ResourceCap {
            code: "legacy_workbook_vml_cap",
            ..
        }
    ));
}
