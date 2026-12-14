//! Module: glassbox-inspect pure-Rust PDF integration tests (`V-PWA-02`, `V-PWA-03`).
//! File: pdf.rs.
//! Responsibility: Verify pure-Rust PDF structural inspection (`lopdf`), ADR-002 OCR-needed
//! physical slots and verified blank vs annotated blank classification, ADR-003 contentless
//! metadata inspection (encryption states, geometry/rotation/UserUnit, `/PageLabels`, cyclic
//! trees, `/ObjStm`), hostile GFM and link allowlist safety, and unsupported PDF thumbnail
//! no-write guarantees.

use flate2::Compression;
use flate2::write::ZlibEncoder;
use glassbox_inspect::bodymatter::{ParsedBodymatterMarker, parse_strict_marker_line};
use glassbox_inspect::reports::{
    Completeness, ContentOrigin, ContentUnitStatus, DiagnosticSeverity, DiagnosticStage,
    EmbeddedMetadataField, EncryptionStatus, ExtractOptions,
    InspectOptions as MetadataInspectOptions, NativeRange, NativeSelection, NativeUnit, OcrOptions,
    OcrRecommendation, OperationStatus, SupportStatus, TextLayerStatus, ThumbnailOptions,
};
use glassbox_inspect::selection::render_text;
use glassbox_inspect::{
    ByteExtractOptions, ByteInspectOptions, InspectOptions, extract, extract_bytes, extract_output,
    extract_transitional, inspect, inspect_bytes,
};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::PathBuf;

/// Returns a checked-in fixture path under `extensionalities/fixtures/`.
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Creates a unique scratch directory under the ignored `extensionalities/target/tests/` tree.
fn scratch(tag: &str) -> PathBuf {
    let directory = fixture("../target/tests").join(format!(
        "pdf-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

/// Computes lowercase SHA-256 hex digest of a byte slice.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// Escapes parentheses and backslashes inside a PDF literal string `(...)`.
fn pdf_escape_literal(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

/// Page specification for synthetic PDF generation.
#[derive(Clone)]
enum PageSpec<'a> {
    /// Digital page with Helvetica text lines.
    Digital(&'a [&'a str]),
    /// Verified blank page: absent `/Contents` and no annotations.
    VerifiedBlank,
    /// Suspect blank page: absent `/Contents` WITH an annotation carrying `/AP`.
    SuspectAnnotatedBlank,
    /// Image-only scanned page referencing the shared 1x1 `/Scan` XObject.
    Scanned,
}

/// Assembles a deterministic PDF 1.7 with customizable pages, `/PageLabels`, `/Info`, and prefix.
fn build_custom_pdf(
    pages: &[PageSpec<'_>],
    page_labels_nums: Option<&str>,
    info_dict: Option<&str>,
    prefix: &[u8],
) -> Vec<u8> {
    let mut pdf = prefix.to_vec();
    let base = pdf.len();
    pdf.extend_from_slice(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n");
    let mut offsets: Vec<usize> = vec![0];
    let mut push_obj = |body: &[u8]| -> usize {
        let num = offsets.len();
        offsets.push(pdf.len() - base);
        pdf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
        num
    };

    // Fixed header objects:
    // 1: Catalog, 2: Pages, 3: Font Helvetica, 4: Image XObject /Scan, 5: Info (optional)
    let labels_entry = page_labels_nums
        .map(|nums| format!(" /PageLabels << /Nums [{nums}] >>"))
        .unwrap_or_default();
    let _catalog = push_obj(format!("<< /Type /Catalog /Pages 2 0 R{labels_entry} >>").as_bytes());

    let first_page_obj = if info_dict.is_some() { 6usize } else { 5usize };
    let mut next_obj = first_page_obj;
    let mut kids = Vec::new();
    let mut content_ids: Vec<Option<usize>> = Vec::new();
    let mut annot_ids: Vec<Option<usize>> = Vec::new();
    for spec in pages {
        let pid = next_obj;
        next_obj += 1;
        kids.push(format!("{pid} 0 R"));
        match spec {
            PageSpec::Digital(_) | PageSpec::Scanned => {
                content_ids.push(Some(next_obj));
                next_obj += 1;
                annot_ids.push(None);
            }
            PageSpec::VerifiedBlank => {
                content_ids.push(None);
                annot_ids.push(None);
            }
            PageSpec::SuspectAnnotatedBlank => {
                content_ids.push(None);
                annot_ids.push(Some(next_obj));
                next_obj += 1;
            }
        }
    }

    let _pages = push_obj(
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} /MediaBox [0 0 600 800] >>",
            kids.join(" "),
            pages.len()
        )
        .as_bytes(),
    );
    let _font = push_obj(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let _scan_img = push_obj(
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\nstream\n\xff\xff\xff\nendstream",
    );
    let info_obj_num = info_dict.map(|dict| push_obj(dict.as_bytes()));

    for (idx, spec) in pages.iter().enumerate() {
        let contents_ref = content_ids[idx]
            .map(|cid| format!(" /Contents {cid} 0 R"))
            .unwrap_or_default();
        let annots_ref = annot_ids[idx]
            .map(|aid| format!(" /Annots [{aid} 0 R]"))
            .unwrap_or_default();
        let resources = match spec {
            PageSpec::Digital(_) => " /Resources << /Font << /F1 3 0 R >> >>",
            PageSpec::Scanned => " /Resources << /XObject << /Scan 4 0 R >> >>",
            PageSpec::VerifiedBlank | PageSpec::SuspectAnnotatedBlank => "",
        };
        let _page = push_obj(
            format!("<< /Type /Page /Parent 2 0 R{resources}{contents_ref}{annots_ref} >>")
                .as_bytes(),
        );
        match spec {
            PageSpec::Digital(lines) => {
                let mut stream_body = String::new();
                for (li, line) in lines.iter().enumerate() {
                    let y = 740_i32 - (li as i32 * 22);
                    stream_body.push_str(&format!(
                        "BT /F1 12 Tf 50 {y} Td ({}) Tj ET\n",
                        pdf_escape_literal(line)
                    ));
                }
                let obj = format!(
                    "<< /Length {} >>\nstream\n{stream_body}endstream",
                    stream_body.len()
                );
                let _c = push_obj(obj.as_bytes());
            }
            PageSpec::Scanned => {
                let body = b"q 600 0 0 800 0 0 cm /Scan Do Q";
                let mut obj = format!("<< /Length {} >>\nstream\n", body.len()).into_bytes();
                obj.extend_from_slice(body);
                obj.extend_from_slice(b"\nendstream");
                let _c = push_obj(&obj);
            }
            PageSpec::VerifiedBlank => {}
            PageSpec::SuspectAnnotatedBlank => {
                let _a = push_obj(
                    b"<< /Type /Annot /Subtype /Stamp /Rect [20 20 180 80] /AP << /N << >> >> >>",
                );
            }
        }
    }

    let xref = pdf.len() - base;
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for offset in &offsets[1..] {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    let info_entry = info_obj_num
        .map(|n| format!(" /Info {n} 0 R"))
        .unwrap_or_default();
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R{info_entry} >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust MD5 + RC4 for Standard PDF V=2 R=3 Encrypted Test Fixtures
// ---------------------------------------------------------------------------

/// Minimal RFC 1321 MD5 implementation used solely to synthesize Standard PDF V=2 R=3 test PDFs.
fn md5_digest(input: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut msg = input.to_vec();
    let bit_len = (input.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0: u32 = 0x6745_2301;
    let mut b0: u32 = 0xefcd_ab89;
    let mut c0: u32 = 0x98ba_dcfe;
    let mut d0: u32 = 0x1032_5476;

    for chunk in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, &word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            m[i] = u32::from_le_bytes(word);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

/// RC4 stream cipher for ISO 32000-1 Standard Security Handler V=2 R=3 test fixtures.
fn rc4_crypt(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut s = [0u8; 256];
    for (i, slot) in s.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let mut j: u8 = 0;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, j as usize);
    }
    let mut i: u8 = 0;
    let mut j: u8 = 0;
    let mut out = Vec::with_capacity(data.len());
    for &b in data {
        i = i.wrapping_add(1);
        j = j.wrapping_add(s[i as usize]);
        s.swap(i as usize, j as usize);
        let k = s[s[i as usize].wrapping_add(s[j as usize]) as usize];
        out.push(b ^ k);
    }
    out
}

/// Formats bytes as an uppercase PDF hex string `<...>`.
fn pdf_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2 + 2);
    out.push('<');
    for b in bytes {
        out.push_str(&format!("{b:02X}"));
    }
    out.push('>');
    out
}

/// Builds a genuine RC4-128 (V=2 R=3) encrypted 1-page PDF containing `body_text`.
///
/// Pass `user_pw = b""` for an empty-user-password (`accessible`) PDF or a non-empty
/// `user_pw` for a password-protected (`locked`) PDF.
fn build_rc4_128_encrypted_pdf(
    user_pw: &[u8],
    owner_pw: &[u8],
    permissions_p: i32,
    title: &str,
    body_text: &str,
) -> Vec<u8> {
    const PAD: [u8; 32] = [
        0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01,
        0x08, 0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53,
        0x69, 0x7A,
    ];
    let pad32 = |pw: &[u8]| -> [u8; 32] {
        let mut buf = [0u8; 32];
        let n = pw.len().min(32);
        buf[..n].copy_from_slice(&pw[..n]);
        buf[n..].copy_from_slice(&PAD[..32 - n]);
        buf
    };
    let file_id: [u8; 16] = *b"GLASSBOXTESTID01";
    let padded_user = pad32(user_pw);
    let padded_owner = pad32(if owner_pw.is_empty() {
        user_pw
    } else {
        owner_pw
    });

    // Algorithm 3 (/O)
    let mut h = md5_digest(&padded_owner);
    for _ in 0..50 {
        h = md5_digest(&h);
    }
    let mut o_val = rc4_crypt(&h, &padded_user);
    for i in 1u8..20 {
        let k: Vec<u8> = h.iter().map(|b| b ^ i).collect();
        o_val = rc4_crypt(&k, &o_val);
    }

    // Algorithm 2 (file encryption key)
    let mut key_in = Vec::new();
    key_in.extend_from_slice(&padded_user);
    key_in.extend_from_slice(&o_val);
    key_in.extend_from_slice(&permissions_p.to_le_bytes());
    key_in.extend_from_slice(&file_id);
    let mut enc_key = md5_digest(&key_in);
    for _ in 0..50 {
        enc_key = md5_digest(&enc_key);
    }

    // Algorithm 5 (/U)
    let mut u_in = Vec::new();
    u_in.extend_from_slice(&PAD);
    u_in.extend_from_slice(&file_id);
    let u_hash = md5_digest(&u_in);
    let mut u_val = rc4_crypt(&enc_key, &u_hash);
    for i in 1u8..20 {
        let k: Vec<u8> = enc_key.iter().map(|b| b ^ i).collect();
        u_val = rc4_crypt(&k, &u_val);
    }
    u_val.extend_from_slice(&[0u8; 16]);

    let encrypt_obj = |obj_num: u32, plaintext: &[u8]| -> Vec<u8> {
        let mut obj_key_in = Vec::with_capacity(21);
        obj_key_in.extend_from_slice(&enc_key);
        obj_key_in.extend_from_slice(&obj_num.to_le_bytes()[..3]);
        obj_key_in.extend_from_slice(&[0, 0]);
        let obj_key = md5_digest(&obj_key_in);
        rc4_crypt(&obj_key, plaintext)
    };

    // Objects:
    // 1: Catalog, 2: Pages, 3: Font, 4: Page, 5: Encrypted Content stream, 6: Encrypted Info, 7: Encrypt dict
    let plain_stream = format!(
        "BT /F1 14 Tf 50 700 Td ({}) Tj ET",
        pdf_escape_literal(body_text)
    );
    let enc_stream = encrypt_obj(5, plain_stream.as_bytes());
    let enc_title = encrypt_obj(6, title.as_bytes());

    let mut stream_obj = format!("<< /Length {} >>\nstream\n", enc_stream.len()).into_bytes();
    stream_obj.extend_from_slice(&enc_stream);
    stream_obj.extend_from_slice(b"\nendstream");

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 612 792] >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>"
            .to_vec(),
        stream_obj,
        format!("<< /Title {} >>", pdf_hex(&enc_title)).into_bytes(),
        format!(
            "<< /Filter /Standard /V 2 /R 3 /Length 128 /P {permissions_p} /O {} /U {} >>",
            pdf_hex(&o_val),
            pdf_hex(&u_val)
        )
        .into_bytes(),
    ];

    let mut pdf = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = vec![0usize];
    for (idx, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 6 0 R /Encrypt 7 0 R /ID [{} {}] >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len(),
            pdf_hex(&file_id),
            pdf_hex(&file_id)
        )
        .as_bytes(),
    );
    pdf
}

/// Builds a valid PDF 1.5 using compressed `/ObjStm` and `/XRef` streams.
fn build_compressed_objstm_pdf(text: &str) -> Vec<u8> {
    // Compressed non-stream objects: 1 (Catalog), 2 (Pages), 3 (Font), 4 (Page), 6 (Info).
    // Uncompressed stream object: 5 (Content stream).
    // ObjStm: 7, XRef stream: 8.
    let compressed_objs: &[(usize, &[u8])] = &[
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (
            2,
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 612 792] >>",
        ),
        (
            3,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ),
        (
            4,
            b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        ),
        (6, b"<< /Title (Compressed ObjStm Fixture) >>"),
    ];

    let mut header_tokens = Vec::new();
    let mut bodies = Vec::new();
    for &(obj_num, body) in compressed_objs {
        header_tokens.push(format!("{obj_num} {}", bodies.len()));
        bodies.extend_from_slice(body);
        bodies.push(b'\n');
    }
    let header_str = format!("{}\n", header_tokens.join(" "));
    let mut objstm_plain = header_str.as_bytes().to_vec();
    objstm_plain.extend_from_slice(&bodies);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&objstm_plain).unwrap();
    let objstm_flate = enc.finish().unwrap();

    let content_body = format!(
        "BT /F1 14 Tf 50 700 Td ({}) Tj ET",
        pdf_escape_literal(text)
    );

    let mut pdf = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let off_5 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Length {} >>\nstream\n{content_body}\nendstream\nendobj\n",
            content_body.len()
        )
        .as_bytes(),
    );

    let off_7 = pdf.len();
    pdf.extend_from_slice(
        format!(
            "7 0 obj\n<< /Type /ObjStm /N {} /First {} /Filter /FlateDecode /Length {} >>\nstream\n",
            compressed_objs.len(),
            header_str.len(),
            objstm_flate.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&objstm_flate);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let off_8 = pdf.len();
    // Build XRef entries 0..9 with /W [1 4 2]
    let mut xref_raw = Vec::new();
    let mut push_entry = |kind: u8, f2: u32, f3: u16| {
        xref_raw.push(kind);
        xref_raw.extend_from_slice(&f2.to_be_bytes());
        xref_raw.extend_from_slice(&f3.to_be_bytes());
    };
    push_entry(0, 0, 65535); // 0
    push_entry(2, 7, 0); // 1 -> ObjStm 7 idx 0
    push_entry(2, 7, 1); // 2 -> ObjStm 7 idx 1
    push_entry(2, 7, 2); // 3 -> ObjStm 7 idx 2
    push_entry(2, 7, 3); // 4 -> ObjStm 7 idx 3
    push_entry(1, off_5 as u32, 0); // 5 -> uncompressed
    push_entry(2, 7, 4); // 6 -> ObjStm 7 idx 4
    push_entry(1, off_7 as u32, 0); // 7 -> ObjStm itself
    push_entry(1, off_8 as u32, 0); // 8 -> XRef stream itself

    let mut enc_xref = ZlibEncoder::new(Vec::new(), Compression::default());
    enc_xref.write_all(&xref_raw).unwrap();
    let xref_flate = enc_xref.finish().unwrap();

    pdf.extend_from_slice(
        format!(
            "8 0 obj\n<< /Type /XRef /Size 9 /W [1 4 2] /Root 1 0 R /Info 6 0 R /Filter /FlateDecode /Length {} >>\nstream\n",
            xref_flate.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&xref_flate);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    pdf.extend_from_slice(format!("startxref\n{off_8}\n%%EOF\n").as_bytes());
    pdf
}

/// Verifies ADR-002 digital, verified blank, suspect annotated blank, mixed-scan (page 4 of 5,
/// labels `i,ii,iii,iv,1`), clean subset, all-scanned, `--no-markers`, and text outputs (`V-PWA-02`).
#[test]
fn pdf_digital_blank_suspect_blank_mixed_subset_and_all_scanned_follow_adr002() {
    let dir = scratch("adr002-full");

    // 1. Digital + verified blank + suspect annotated blank (absent /Contents WITH /AP).
    let blank_vs_suspect = build_custom_pdf(
        &[
            PageSpec::Digital(&["Verified digital page one."]),
            PageSpec::VerifiedBlank,
            PageSpec::SuspectAnnotatedBlank,
        ],
        Some("0 << /S /r /St 1 >>"),
        Some("<< /Title (Blank Check) >>"),
        b"",
    );
    let bvs_path = dir.join("blank_vs_suspect.pdf");
    std::fs::write(&bvs_path, &blank_vs_suspect).unwrap();

    let bvs_out = extract_output(&bvs_path, &ExtractOptions::default());
    let bvs = &bvs_out.report;
    assert_eq!(bvs.status, OperationStatus::Partial);
    assert_eq!(bvs.completeness, Completeness::Partial);
    assert_eq!(bvs.pdf_page_count(), Some(3));
    assert_eq!(bvs.pdf_pages_needing_ocr(), Some(vec![3]));
    assert_eq!(bvs.selection.returned_indices, vec![1, 2, 3]);

    // Unit 1: digital
    assert_eq!(bvs.content.units[0].unit, NativeUnit::PhysicalPage);
    assert_eq!(bvs.content.units[0].unit_index, 1);
    assert_eq!(bvs.content.units[0].source_part.as_deref(), Some("page 1"));
    assert_eq!(bvs.content.units[0].label.as_deref(), Some("i"));
    assert_eq!(bvs.content.units[0].status, None);
    assert_eq!(
        bvs.content.units[0].provenance[0].origin,
        ContentOrigin::Native
    );
    assert!(
        bvs.content.units[0]
            .text
            .as_deref()
            .unwrap()
            .contains("Verified digital page one.")
    );

    // Unit 2: verified blank -> status == Blank, text == "", completeness == Exact, ordinary native marker
    assert_eq!(bvs.content.units[1].unit_index, 2);
    assert_eq!(bvs.content.units[1].label.as_deref(), Some("ii"));
    assert_eq!(bvs.content.units[1].status, Some(ContentUnitStatus::Blank));
    assert_eq!(bvs.content.units[1].text.as_deref(), Some(""));
    assert_eq!(bvs.content.units[1].completeness, Completeness::Exact);
    assert_eq!(
        bvs.content.units[1].provenance[0].origin,
        ContentOrigin::Native
    );

    // Unit 3: suspect annotated blank -> MUST NOT be classified as Blank; must be OcrNeeded!
    assert_eq!(bvs.content.units[2].unit_index, 3);
    assert_eq!(bvs.content.units[2].label.as_deref(), Some("iii"));
    assert_ne!(bvs.content.units[2].status, Some(ContentUnitStatus::Blank));
    assert_eq!(
        bvs.content.units[2].status,
        Some(ContentUnitStatus::OcrNeeded)
    );
    assert_eq!(bvs.content.units[2].text, None);
    assert!(bvs.content.units[2].rows.is_empty());
    assert!(bvs.content.units[2].provenance.is_empty());
    assert_eq!(bvs.content.units[2].completeness, Completeness::Partial);
    assert!(bvs.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
            && d.unit_index == Some(3)
    }));

    // Clean slice covering only pages 1-2 (digital + verified blank) -> Complete, pages_needing_ocr == [].
    let clean_blank_slice = extract_output(
        &bvs_path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 1, end: 2 }],
            },
            ..ExtractOptions::default()
        },
    );
    assert_eq!(clean_blank_slice.report.status, OperationStatus::Complete);
    assert_eq!(clean_blank_slice.report.completeness, Completeness::Partial);
    assert_eq!(clean_blank_slice.report.pdf_page_count(), Some(3));
    assert_eq!(
        clean_blank_slice.report.pdf_pages_needing_ocr(),
        Some(vec![])
    );
    let clean_blank_md = clean_blank_slice.render_markdown_full(true, true);
    assert!(
        clean_blank_md
            .contains(r#"<!-- bodymatter:v1 <page number="2" label="ii" origin="native"/> -->"#),
        "verified blank must emit ordinary native marker:\n{clean_blank_md}"
    );
    assert!(!clean_blank_md.contains("ocr_needed"));

    // 2. Mixed 5-page PDF: physical page 4 scanned, labels `i, ii, iii, iv, 1`.
    let mixed = build_custom_pdf(
        &[
            PageSpec::Digital(&["Front matter page one."]),
            PageSpec::Digital(&["Front matter page two."]),
            PageSpec::Digital(&["Front matter page three."]),
            PageSpec::Scanned,
            PageSpec::Digital(&["Main body page five."]),
        ],
        Some("0 << /S /r /St 1 >> 4 << /S /D /St 1 >>"),
        None,
        b"",
    );
    let mixed_path = dir.join("mixed_5p.pdf");
    std::fs::write(&mixed_path, &mixed).unwrap();

    let full_out = extract_output(&mixed_path, &ExtractOptions::default());
    let full = &full_out.report;
    assert_eq!(full.status, OperationStatus::Partial);
    assert_eq!(full.completeness, Completeness::Partial);
    assert_eq!(full.pdf_page_count(), Some(5));
    assert_eq!(full.pdf_pages_needing_ocr(), Some(vec![4]));
    assert_eq!(full.selection.returned_indices, vec![1, 2, 3, 4, 5]);
    let u4 = &full.content.units[3];
    assert_eq!(u4.unit_index, 4);
    assert_eq!(u4.source_part.as_deref(), Some("page 4"));
    assert_eq!(u4.label.as_deref(), Some("iv"));
    assert_eq!(u4.status, Some(ContentUnitStatus::OcrNeeded));
    assert_eq!(u4.text, None);
    assert!(u4.rows.is_empty());
    assert!(u4.provenance.is_empty());
    assert_eq!(u4.completeness, Completeness::Partial);
    assert!(full.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Ocr
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "needs_ocr"
            && d.unit_index == Some(4)
    }));

    let md = full_out.render_markdown_full(true, true);
    let exact_p4_marker = concat!(
        "<!-- bodymatter:v1 <page number=\"4\" label=\"iv\" origin=\"native\" ",
        "completeness=\"partial\" status=\"ocr_needed\" placeholder=\"OCR needed.\"/> -->",
    );
    assert!(
        md.contains(&format!(
            "{exact_p4_marker}\n\n<!-- bodymatter:v1 <page number=\"5\" label=\"1\" origin=\"native\"/> -->"
        )),
        "expected exact column-zero ADR-002 marker with empty body separated by blank line:\n{md}"
    );
    for line in md.lines().filter(|l| l.contains("bodymatter:v1")) {
        assert!(
            parse_strict_marker_line(line).is_ok(),
            "strict marker validation failed for: {line}"
        );
    }

    // `--no-markers` omits markers & placeholder text completely.
    let no_markers = full_out.render_markdown_full(false, true);
    assert!(!no_markers.contains("bodymatter:v1"));
    assert!(!no_markers.contains("OCR needed."));
    assert!(no_markers.contains("Front matter page one."));
    assert!(no_markers.contains("Main body page five."));

    // Plain text retains coverage header and empty unit 4 header without marker/placeholder prose.
    let txt = render_text(full);
    assert!(
        txt.contains("Selection: unit=PhysicalPage; available=5 (exact); returned=[1,2,3,4,5]")
    );
    assert!(txt.contains("[unit 4 PhysicalPage]\n\n[unit 5 PhysicalPage]"));
    assert!(!txt.contains("OCR needed."));

    // Clean subset excluding page 4 (`1-3` and `1-3,5`).
    for ranges in [
        vec![NativeRange { start: 1, end: 3 }],
        vec![
            NativeRange { start: 1, end: 3 },
            NativeRange { start: 5, end: 5 },
        ],
    ] {
        let sub = extract(
            &mixed_path,
            &ExtractOptions {
                selection: NativeSelection::Ranges { ranges },
                ..ExtractOptions::default()
            },
        );
        assert_eq!(sub.status, OperationStatus::Complete);
        assert_eq!(sub.completeness, Completeness::Partial);
        assert_eq!(sub.pdf_page_count(), Some(5));
        assert_eq!(sub.pdf_pages_needing_ocr(), Some(vec![]));
        assert!(sub.diagnostics.iter().all(|d| d.code != "needs_ocr"));
    }

    // 3. All-scanned 2-page PDF.
    let all_scanned = build_custom_pdf(&[PageSpec::Scanned, PageSpec::Scanned], None, None, b"");
    let scanned_out = extract_bytes(&all_scanned, "scanned.pdf", &ByteExtractOptions::default());
    assert_eq!(scanned_out.report.status, OperationStatus::Partial);
    assert_eq!(scanned_out.report.completeness, Completeness::Partial);
    assert_eq!(scanned_out.report.pdf_page_count(), Some(2));
    assert_eq!(scanned_out.report.pdf_pages_needing_ocr(), Some(vec![1, 2]));

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies ADR-003 contentless metadata-only inspection (`V-PWA-03`):
/// - verified page count, effective version (`/Version`), allowlisted `/Info` + 1024-char clipping,
///   inherited `/MediaBox`, `/Rotate`, `/UserUnit` scaling, `/PageLabels` (and malformed labels warning),
/// - independent `readiness.encrypted`: `none`, `accessible` (empty user password), `locked` (password-protected),
/// - locked PDF preserves verified facts, omits inaccessible facts, leaks ZERO body sentinel,
/// - malformed PDF and cyclic `/Pages` tree fail as parse errors (distinguished from `locked`),
/// - compressed PDF 1.5 `/ObjStm` + `/XRef` works within bounds on inspect and extract.
#[test]
fn pdf_contentless_metadata_inspection_encryption_geometry_cycles_and_objstm() {
    let dir = scratch("v-pwa-03-meta");

    // 1. Inherited geometry, `/Rotate 90`, `/UserUnit 2.0`, `/Version /1.7` override, and malformed `/PageLabels`.
    let geom_pdf = {
        let mut pdf = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
        let mut offsets = vec![0usize];
        let mut push_obj = |body: &[u8]| {
            let n = offsets.len();
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        // 1: Catalog with /Version /1.7 and malformed /PageLabels (/Nums has odd count / bad entry)
        push_obj(
            b"<< /Type /Catalog /Version /1.7 /Pages 2 0 R /PageLabels << /Nums [ 0 << /S /r >> (bad_entry) ] >> >>",
        );
        // 2: Pages inheriting MediaBox [0 0 600 800] and Rotate 90
        push_obj(
            b"<< /Type /Pages /Kids [4 0 R 5 0 R] /Count 2 /MediaBox [0 0 600 800] /Rotate 90 >>",
        );
        // 3: Info with allowlisted fields
        push_obj(
            b"<< /Title (Geometry Spec) /Author (Frank) /Subject (V-PWA-03) /Producer (PureRustTest) >>",
        );
        // 4: Page 1 inherits MediaBox & Rotate 90
        push_obj(b"<< /Type /Page /Parent 2 0 R >>");
        // 5: Page 2 overrides UserUnit 2.0 and Rotate 0 (effective 1200 x 1600 points)
        push_obj(b"<< /Type /Page /Parent 2 0 R /Rotate 0 /UserUnit 2.0 >>");

        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
        for off in &offsets[1..] {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R /Info 3 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        pdf
    };
    let geom_meta = inspect_bytes(&geom_pdf, "geom.pdf", &ByteInspectOptions::default());
    assert_eq!(
        geom_meta.metadata.encryption,
        EncryptionStatus::NotEncrypted
    );
    assert_eq!(geom_meta.metadata.text_layer, TextLayerStatus::Unknown);
    assert_eq!(
        geom_meta.metadata.ocr_recommended,
        OcrRecommendation::Unknown
    );
    assert_eq!(geom_meta.metadata.native_page_signals.len(), 2);
    // Page 1: MediaBox 600x800 rotated 90 degrees -> 800x600 points, 1 quarter-turn.
    let p1_sig = &geom_meta.metadata.native_page_signals[0];
    assert_eq!(p1_sig.rotation_quarter_turns, Some(1));
    assert_eq!(p1_sig.width_points, Some(800.0));
    assert_eq!(p1_sig.height_points, Some(600.0));
    // Page 2: MediaBox 600x800 * UserUnit 2.0, Rotate 0 -> 1200x1600 points.
    let p2_sig = &geom_meta.metadata.native_page_signals[1];
    assert_eq!(p2_sig.rotation_quarter_turns, Some(0));
    assert_eq!(p2_sig.width_points, Some(1200.0));
    assert_eq!(p2_sig.height_points, Some(1600.0));
    assert!(
        geom_meta
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "pdf_page_labels_malformed"),
        "expected malformed /PageLabels warning: {:?}",
        geom_meta.metadata.diagnostics
    );
    let geom_v3 = geom_meta.to_v3(false);
    assert_eq!(geom_v3.readiness.encrypted, "none");
    assert_eq!(geom_v3.readiness.text_layer, "unknown");
    assert_eq!(geom_v3.readiness.ocr, "unknown");
    assert_eq!(geom_v3.description.title.as_deref(), Some("Geometry Spec"));
    assert_eq!(geom_v3.structure.counts.get("pages"), Some(&2));
    assert_eq!(
        geom_v3
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.uniform_page_size),
        Some(false)
    );
    // Verify effective version override (/Version /1.7) on extraction summary too.
    let geom_path = dir.join("geom.pdf");
    std::fs::write(&geom_path, &geom_pdf).unwrap();
    let geom_legacy = extract_transitional(&geom_path, &InspectOptions::default());
    assert_eq!(
        geom_legacy
            .pdf
            .as_ref()
            .and_then(|p| p.metadata.version.as_deref()),
        Some("1.7")
    );

    // 2. Empty-user-password RC4-128 PDF -> readiness.encrypted == "accessible", body sentinel NOT leaked in inspect.
    let accessible_sentinel = "ACCESSIBLE_PROSE_SENTINEL_3141";
    let accessible_pdf = build_rc4_128_encrypted_pdf(
        b"",
        b"owner-only",
        -4,
        "Accessible Title",
        accessible_sentinel,
    );
    let accessible_meta = inspect_bytes(
        &accessible_pdf,
        "accessible.pdf",
        &ByteInspectOptions::default(),
    );
    assert_eq!(
        accessible_meta.metadata.encryption,
        EncryptionStatus::EncryptedAccessible
    );
    assert_eq!(
        accessible_meta.metadata.extraction_support,
        SupportStatus::Supported
    );
    let acc_v3 = accessible_meta.to_v3(false);
    assert_eq!(acc_v3.readiness.encrypted, "accessible");
    assert_eq!(acc_v3.structure.counts.get("pages"), Some(&1));
    assert_eq!(
        acc_v3
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.security_handler_revision),
        Some(3)
    );
    let acc_json = serde_json::to_string(&acc_v3).unwrap();
    assert!(
        !acc_json.contains(accessible_sentinel),
        "inspect leaked body prose sentinel on accessible encrypted PDF"
    );

    // 3. Password-locked RC4-128 PDF -> readiness.encrypted == "locked", preserves verified security signals,
    //    omits inaccessible page counts & info, leaks ZERO body sentinel, leaves text_layer/ocr unknown.
    let locked_sentinel = "SECRET_PDF_LOCKED_SENTINEL_9021";
    let locked_pdf = build_rc4_128_encrypted_pdf(
        b"secret-user-pw",
        b"secret-owner-pw",
        -4,
        "Locked Secret Title",
        locked_sentinel,
    );
    let locked_meta = inspect_bytes(&locked_pdf, "locked.pdf", &ByteInspectOptions::default());
    assert_eq!(
        locked_meta.metadata.encryption,
        EncryptionStatus::EncryptedInaccessible
    );
    assert_eq!(
        locked_meta.metadata.extraction_support,
        SupportStatus::Supported
    );
    assert_eq!(locked_meta.metadata.text_layer, TextLayerStatus::Unknown);
    assert_eq!(
        locked_meta.metadata.ocr_recommended,
        OcrRecommendation::Unknown
    );
    let locked_v3 = locked_meta.to_v3(false);
    assert_eq!(locked_v3.readiness.encrypted, "locked");
    assert_eq!(locked_v3.readiness.extractable, "supported");
    assert_eq!(locked_v3.readiness.text_layer, "unknown");
    assert_eq!(locked_v3.readiness.ocr, "unknown");
    assert!(!locked_v3.structure.counts.contains_key("pages"));
    assert!(locked_v3.description.title.is_none());
    let locked_json = serde_json::to_string(&locked_v3).unwrap();
    assert!(!locked_json.contains(locked_sentinel));
    assert!(!locked_json.contains("Locked Secret Title"));

    // Extracting a locked PDF fails cleanly and omits page_count/pages_needing_ocr.
    let locked_extract = extract_bytes(&locked_pdf, "locked.pdf", &ByteExtractOptions::default());
    assert_eq!(locked_extract.report.status, OperationStatus::Failed);
    assert_eq!(locked_extract.report.pdf_page_count(), None);
    assert_eq!(locked_extract.report.pdf_pages_needing_ocr(), None);

    // 4. Malformed PDF and cyclic `/Pages` tree (`2 -> 3 -> 2`) fail as parse failures, NOT `locked`.
    let broken_meta = inspect(&fixture("broken.pdf"), &MetadataInspectOptions::default());
    assert_eq!(broken_meta.metadata.status, OperationStatus::Failed);
    assert_ne!(
        broken_meta.metadata.encryption,
        EncryptionStatus::EncryptedInaccessible
    );
    assert_ne!(broken_meta.to_v3(false).readiness.encrypted, "locked");

    let cyclic_pdf = {
        let mut pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
        let mut offsets = vec![0usize];
        let mut push_obj = |body: &[u8]| {
            let n = offsets.len();
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        push_obj(b"<< /Type /Catalog /Pages 2 0 R >>");
        push_obj(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        push_obj(b"<< /Type /Pages /Parent 2 0 R /Kids [2 0 R] /Count 1 >>");
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
        for off in &offsets[1..] {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        pdf
    };
    let cyclic_meta = inspect_bytes(&cyclic_pdf, "cyclic.pdf", &ByteInspectOptions::default());
    assert_eq!(cyclic_meta.metadata.status, OperationStatus::Failed);
    assert_ne!(
        cyclic_meta.metadata.encryption,
        EncryptionStatus::EncryptedInaccessible
    );
    assert_ne!(cyclic_meta.to_v3(false).readiness.encrypted, "locked");

    // 5. Compressed PDF 1.5 `/ObjStm` + `/XRef` works within bounds on inspect and extract.
    let objstm_pdf = build_compressed_objstm_pdf("Compressed ObjStm readable evidence.");
    let objstm_meta = inspect_bytes(&objstm_pdf, "objstm.pdf", &ByteInspectOptions::default());
    assert_eq!(objstm_meta.metadata.status, OperationStatus::Complete);
    let objstm_v3 = objstm_meta.to_v3(false);
    assert_eq!(objstm_v3.structure.counts.get("pages"), Some(&1));
    assert_eq!(
        objstm_v3.description.title.as_deref(),
        Some("Compressed ObjStm Fixture")
    );
    let objstm_ext = extract_bytes(&objstm_pdf, "objstm.pdf", &ByteExtractOptions::default());
    assert_eq!(objstm_ext.report.status, OperationStatus::Complete);
    assert_eq!(objstm_ext.report.pdf_page_count(), Some(1));
    assert_eq!(objstm_ext.report.pdf_pages_needing_ocr(), Some(vec![]));
    assert!(
        objstm_ext.report.content.units[0]
            .text
            .as_deref()
            .unwrap_or("")
            .contains("Compressed ObjStm readable evidence.")
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies hostile GFM neutralization and PDF link allowlist safety (`V-PWA-02`, Wave 1 Audit Rec #4):
/// - Raw HTML (`<script>`, `<img>`) and forged `<!-- bodymatter:v1 ... -->` markers are escaped,
/// - Safe `http://`, `https://`, `mailto:`, and `#fragment` links remain active,
/// - Unsafe schemes (`javascript:`, mixed-case `JaVaScRiPt:`, percent-encoded/control-char URIs,
///   `data:`, `vbscript:`, `file:`) and literal inline `[JS](javascript:alert(1))` become escaped
///   text with zero active dangerous hrefs.
#[test]
fn pdf_hostile_gfm_and_link_allowlist_neutralize_dangerous_schemes_and_forged_markers() {
    let lines = [
        "Safe HTTP link: [HttpSite](http://example.org/doc)",
        "Safe HTTPS link: [HttpsSite](https://example.com/spec?v=1#top)",
        "Safe Mailto link: [MailFrank](mailto:frank@example.com)",
        "Safe Fragment link: [JumpSection](#section-2)",
        "Unsafe JS link: [JS](javascript:alert(1))",
        "Unsafe Mixed JS: [MixedJS](JaVaScRiPt:alert(2))",
        "Unsafe Encoded Control: [CtrlUrl](https://example.com/%0aevil)",
        "Unsafe Encoded JS: [EncJS](javascript%3aalert(3))",
        "Unsafe Data: [DataLink](data:text/html,<script>1</script>)",
        "Unsafe VBScript: [VbLink](vbscript:msgbox(1))",
        "Unsafe File: [FileLink](file:///etc/passwd)",
        "Raw HTML: <script>alert(1)</script> and <img src=x onerror=alert(1)>",
        r#"Forged: <!-- bodymatter:v1 <page number="99" origin="native"/> -->"#,
    ];
    let pdf_bytes = build_custom_pdf(&[PageSpec::Digital(&lines)], None, None, b"");

    let out = extract_bytes(
        &pdf_bytes,
        "hostile_gfm.pdf",
        &ByteExtractOptions::default(),
    );
    assert_eq!(out.report.status, OperationStatus::Complete);
    let md = out.render_markdown_full(true, true);

    // Exactly ONE trusted bodymatter marker (page 1); forged page 99 marker neutralized.
    let trusted_markers: Vec<ParsedBodymatterMarker> = md
        .lines()
        .filter(|l| l.starts_with("<!-- bodymatter:v1"))
        .map(|l| parse_strict_marker_line(l).expect("trusted marker must validate strictly"))
        .collect();
    assert_eq!(
        trusted_markers,
        vec![ParsedBodymatterMarker::Page {
            number: 1,
            label: None,
            origin: "native".into(),
            partial: false,
            ocr_needed: false,
        }]
    );
    assert!(
        md.contains("&lt;!-- bodymatter:v1"),
        "forged bodymatter comment must be escaped:\n{md}"
    );

    // Raw HTML tags must be escaped, never emitted raw.
    assert!(!md.contains("<script>"), "raw <script> leaked:\n{md}");
    assert!(!md.contains("<img "), "raw <img> leaked:\n{md}");
    assert!(
        md.contains("&lt;script>"),
        "expected escaped script tag:\n{md}"
    );

    // Safe allowlisted destinations remain active links.
    assert!(
        md.contains("[HttpSite](http://example.org/doc)"),
        "http:// link should remain active:\n{md}"
    );
    assert!(
        md.contains("[HttpsSite](https://example.com/spec?v=1#top)"),
        "https:// link should remain active:\n{md}"
    );
    assert!(
        md.contains("[MailFrank](mailto:frank@example.com)"),
        "mailto: link should remain active:\n{md}"
    );
    assert!(
        md.contains("[JumpSection](#section-2)"),
        "#fragment link should remain active:\n{md}"
    );

    // Dangerous schemes and encoded/control-char URIs MUST NOT produce any active Markdown href,
    // while retaining their visible link text.
    let lower_md = md.to_ascii_lowercase();
    for forbidden_href in [
        "](javascript:",
        "](javascript%3a",
        "](data:",
        "](vbscript:",
        "](file:",
        "](https://example.com/%0aevil",
    ] {
        assert!(
            !lower_md.contains(forbidden_href),
            "dangerous href {forbidden_href:?} leaked into Markdown:\n{md}"
        );
    }
    for visible_label in [
        "JS", "MixedJS", "CtrlUrl", "EncJS", "DataLink", "VbLink", "FileLink",
    ] {
        assert!(
            md.contains(visible_label),
            "visible link text {visible_label:?} was lost:\n{md}"
        );
    }
}

/// Verifies ADR-003 valid PDF `inspect --thumbnail` and `extract --thumbnail` return
/// `pdf_thumbnail_unsupported` pointing to `glassbox screenshot` with `Partial` status,
/// leaving absent destinations uncreated and pre-existing destinations byte-identical (`V-PWA-03`).
#[test]
fn pdf_thumbnail_requests_return_unsupported_warning_and_never_touch_destination() {
    let dir = scratch("pdf-thumb-unsupported");
    let pdf_path = fixture("native.pdf");

    // 1. Absent destination for inspect --thumbnail and extract --thumbnail.
    let absent_inspect = dir.join("absent-inspect.png");
    let insp = inspect(
        &pdf_path,
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: absent_inspect.clone(),
                max_edge: 160,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(insp.metadata.status, OperationStatus::Partial);
    assert!(insp.metadata.artifacts.is_empty());
    assert!(!absent_inspect.exists());
    assert!(insp.metadata.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Thumbnail
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "pdf_thumbnail_unsupported"
            && d.message.contains("glassbox screenshot")
    }));

    let absent_extract = dir.join("absent-extract.png");
    let ext = extract(
        &pdf_path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 1, end: 1 }],
            },
            thumbnail: Some(ThumbnailOptions {
                path: absent_extract.clone(),
                max_edge: 160,
            }),
            ..ExtractOptions::default()
        },
    );
    assert_eq!(ext.status, OperationStatus::Partial);
    assert_eq!(ext.metadata.status, OperationStatus::Partial);
    assert!(ext.metadata.artifacts.is_empty());
    assert!(!absent_extract.exists());
    assert!(ext.metadata.diagnostics.iter().any(|d| {
        d.stage == DiagnosticStage::Thumbnail
            && d.severity == DiagnosticSeverity::Warning
            && d.code == "pdf_thumbnail_unsupported"
            && d.message.contains("glassbox screenshot")
    }));

    // 2. Pre-existing destination sentinel must keep identical SHA-256 on both inspect and extract.
    let sentinel = dir.join("preexisting.png");
    let sentinel_bytes = b"DO_NOT_OVERWRITE_PDF_THUMBNAIL_SENTINEL";
    std::fs::write(&sentinel, sentinel_bytes).unwrap();
    let expected_sha = sha256_hex(sentinel_bytes);

    let insp_existing = inspect(
        &pdf_path,
        &MetadataInspectOptions {
            thumbnail: Some(ThumbnailOptions {
                path: sentinel.clone(),
                max_edge: 160,
            }),
            ..MetadataInspectOptions::default()
        },
    );
    assert_eq!(insp_existing.metadata.status, OperationStatus::Partial);
    assert_eq!(sha256_hex(&std::fs::read(&sentinel).unwrap()), expected_sha);

    let ext_existing = extract(
        &pdf_path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 1, end: 1 }],
            },
            thumbnail: Some(ThumbnailOptions {
                path: sentinel.clone(),
                max_edge: 160,
            }),
            ..ExtractOptions::default()
        },
    );
    assert_eq!(ext_existing.status, OperationStatus::Partial);
    assert_eq!(sha256_hex(&std::fs::read(&sentinel).unwrap()), expected_sha);

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies bounded `/Info` properties and 1024-char clipping without body prose leakage.
#[test]
fn pdf_info_dictionary_publishes_bounded_embedded_properties_and_clips_oversized_values() {
    let report = inspect(&fixture("native.pdf"), &MetadataInspectOptions::default());
    assert_eq!(report.metadata.status, OperationStatus::Complete);
    let value = |field: EmbeddedMetadataField| {
        report
            .metadata
            .embedded_metadata
            .iter()
            .find(|p| p.field == field)
            .map(|p| p.value.clone())
    };
    assert_eq!(
        value(EmbeddedMetadataField::Title),
        Some("Native PDF".to_owned())
    );
    assert_eq!(
        value(EmbeddedMetadataField::Author),
        Some("Example Author".to_owned())
    );
    for property in &report.metadata.embedded_metadata {
        assert_eq!(property.completeness, Completeness::Exact);
    }
    assert!(
        !serde_json::to_string(&report)
            .unwrap()
            .contains("bounded preview")
    );

    // Oversized /Info title (> 1024 chars) clips cleanly, marks partial, and emits zero body sentinel.
    let long_title = "T".repeat(5000);
    let info_dict = format!("<< /Title ({long_title}) >>");
    let oversized_pdf = build_custom_pdf(
        &[PageSpec::Digital(&["BODY_SENTINEL_x9f2"])],
        None,
        Some(&info_dict),
        b"",
    );
    let clipped = inspect_bytes(
        &oversized_pdf,
        "oversized.pdf",
        &ByteInspectOptions::default(),
    );
    let title = clipped
        .metadata
        .embedded_metadata
        .iter()
        .find(|p| p.field == EmbeddedMetadataField::Title)
        .expect("clipped title property");
    assert_eq!(title.value.chars().count(), 1024);
    assert_eq!(title.completeness, Completeness::Partial);
    assert!(
        clipped
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "metadata_cap_exceeded")
    );
    assert_eq!(clipped.metadata.status, OperationStatus::Partial);
    assert!(
        !serde_json::to_string(&clipped)
            .unwrap()
            .contains("BODY_SENTINEL_x9f2")
    );
}

/// Verifies space-prefixed PDFs, byte-verified `.bin` PDFs, `/PageLabels` propagation, and
/// multipage geometry survival without conversion fallbacks or local OCR models.
#[test]
fn pdf_space_prefixed_renamed_multipage_and_page_labels_extract_pure_rust() {
    let dir = scratch("pure-rust-compat");

    // 1. Space-prefixed PDF still parses and extracts cleanly via extension routing.
    let prefixed_path = dir.join("prefixed.pdf");
    std::fs::write(
        &prefixed_path,
        build_custom_pdf(
            &[PageSpec::Digital(&["Hello native text"])],
            None,
            None,
            b"                ",
        ),
    )
    .unwrap();
    let prefixed = extract(&prefixed_path, &ExtractOptions::default());
    assert_eq!(
        prefixed.status,
        OperationStatus::Complete,
        "prefixed diagnostics: {:?}, meta diagnostics: {:?}",
        prefixed.diagnostics,
        prefixed.metadata.diagnostics
    );
    assert!(
        prefixed.content.units[0]
            .text
            .as_deref()
            .unwrap()
            .contains("Hello native text")
    );

    // 2. Byte-verified PDF renamed `.bin` works synchronously without any async runtime.
    let bin_path = dir.join("renamed.bin");
    std::fs::write(&bin_path, std::fs::read(fixture("native.pdf")).unwrap()).unwrap();
    let renamed = extract(
        &bin_path,
        &ExtractOptions {
            selection: NativeSelection::Ranges {
                ranges: vec![NativeRange { start: 1, end: 1 }],
            },
            ocr: OcrOptions {
                enabled: false,
                ..OcrOptions::default()
            },
            ..ExtractOptions::default()
        },
    );
    assert_eq!(renamed.status, OperationStatus::Complete);
    assert_eq!(renamed.pdf_page_count(), Some(2));
    assert!(
        renamed.content.units[0]
            .text
            .as_deref()
            .unwrap()
            .contains("Native PDF")
    );

    // 3. Multipage geometry preserves page 6 landscape dimensions (800 x 600 points).
    let multi_meta = inspect(
        &fixture("multipage.pdf"),
        &MetadataInspectOptions::default(),
    );
    assert_eq!(multi_meta.metadata.native_page_signals.len(), 6);
    assert_eq!(
        multi_meta.metadata.native_page_signals[5].width_points,
        Some(800.0)
    );
    assert_eq!(
        multi_meta.metadata.native_page_signals[5].height_points,
        Some(600.0)
    );

    // 4. `/PageLabels` populate `ContentUnit.label`, while unlabeled PDFs leave `label == None`.
    let labeled_pdf = build_custom_pdf(
        &[
            PageSpec::Digital(&["Roman page iv"]),
            PageSpec::Digital(&["Decimal page 1"]),
        ],
        Some("0 << /S /r /St 4 >> 1 << /S /D /St 1 >>"),
        None,
        b"",
    );
    let labeled = extract_bytes(&labeled_pdf, "labeled.pdf", &ByteExtractOptions::default());
    assert_eq!(labeled.report.status, OperationStatus::Complete);
    assert_eq!(labeled.report.content.units[0].label.as_deref(), Some("iv"));
    assert_eq!(labeled.report.content.units[1].label.as_deref(), Some("1"));

    let unlabeled = extract(&fixture("native.pdf"), &ExtractOptions::default());
    assert!(unlabeled.content.units.iter().all(|u| u.label.is_none()));

    std::fs::remove_dir_all(&dir).ok();
}

/// Builds a minimal PDF with explicit `%PDF-{header}` and optional catalog `/Version /{override}`.
fn build_versioned_pdf(header: &str, catalog_version: Option<&str>) -> Vec<u8> {
    let mut pdf = format!("%PDF-{header}\n").into_bytes();
    pdf.extend_from_slice(b"%\xe2\xe3\xcf\xd3\n");
    let mut offsets = vec![0usize];
    let mut push_obj = |body: &[u8]| {
        let n = offsets.len();
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    let ver_entry = catalog_version
        .map(|v| format!(" /Version /{v}"))
        .unwrap_or_default();
    push_obj(format!("<< /Type /Catalog /Pages 2 0 R{ver_entry} >>").as_bytes());
    push_obj(b"<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 600 800] >>");
    push_obj(b"<< /Type /Page /Parent 2 0 R >>");
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );
    pdf
}

/// Verifies canonical v3 inspect projection `structure.pdf.version` across native and byte
/// transports for:
/// 1. Ordinary PDF (`%PDF-1.4` -> `"1.4"`),
/// 2. Catalog `/Version` override (`%PDF-1.4` + `/Version /1.7` -> `"1.7"`, and `1.7` + `/Version /1.10` -> `"1.10"`),
/// 3. Locked encrypted PDF (verified version preserved when catalog resolves; omitted cleanly when catalog is inaccessible, with independent `readiness.encrypted == "locked"` and zero body prose),
/// 4. Malformed/truncated PDF (omitted),
/// 5. Non-PDF files (omitted).
#[test]
fn v3_inspect_reports_verified_pdf_effective_version_across_native_and_byte_transports() {
    let dir = scratch("v-pwa-03-version");

    // 1. Ordinary %PDF-1.4
    let pdf_14 = build_versioned_pdf("1.4", None);
    let p14_path = dir.join("ordinary_14.pdf");
    std::fs::write(&p14_path, &pdf_14).unwrap();
    let nat_14 = inspect(&p14_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_14 =
        inspect_bytes(&pdf_14, "ordinary_14.pdf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(
        nat_14
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.4")
    );
    assert_eq!(
        byt_14
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.4")
    );
    let json_14 = serde_json::to_value(&byt_14).unwrap();
    assert_eq!(json_14["structure"]["pdf"]["version"], "1.4");

    // 2. Catalog /Version override (1.4 -> 1.7, and numeric 1.7 -> 1.10)
    let pdf_override = build_versioned_pdf("1.4", Some("1.7"));
    let ov_path = dir.join("override_17.pdf");
    std::fs::write(&ov_path, &pdf_override).unwrap();
    let nat_ov = inspect(&ov_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_ov = inspect_bytes(
        &pdf_override,
        "override_17.pdf",
        &ByteInspectOptions::default(),
    )
    .to_v3(false);
    assert_eq!(
        nat_ov
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.7")
    );
    assert_eq!(
        byt_ov
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.7")
    );

    let pdf_110 = build_versioned_pdf("1.7", Some("1.10"));
    let p110_path = dir.join("override_110.pdf");
    std::fs::write(&p110_path, &pdf_110).unwrap();
    let nat_110 = inspect(&p110_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_110 =
        inspect_bytes(&pdf_110, "override_110.pdf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(
        nat_110
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.10")
    );
    assert_eq!(
        byt_110
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.10")
    );

    // 3a. Empty-password accessible encrypted PDF -> readiness.encrypted == "accessible",
    //     catalog resolves -> verified effective version preserved, zero body prose leaked.
    let acc_sentinel = "ACCESSIBLE_SECRET_BODY_SENTINEL_V3_VERSION";
    let acc_pdf =
        build_rc4_128_encrypted_pdf(b"", b"owner-secret", -4, "Accessible Title", acc_sentinel);
    let acc_path = dir.join("accessible.pdf");
    std::fs::write(&acc_path, &acc_pdf).unwrap();
    let nat_acc = inspect(&acc_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_acc =
        inspect_bytes(&acc_pdf, "accessible.pdf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(nat_acc.readiness.encrypted, "accessible");
    assert_eq!(byt_acc.readiness.encrypted, "accessible");
    assert_eq!(
        nat_acc
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.4")
    );
    assert_eq!(
        byt_acc
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        Some("1.4")
    );
    assert!(
        !serde_json::to_string(&byt_acc)
            .unwrap()
            .contains(acc_sentinel)
    );

    // 3b. Password-protected locked encrypted PDF -> encrypted catalog is inaccessible so
    //     effective version cannot be verified and is omitted cleanly (`None`), while
    //     preserving `readiness.encrypted == "locked"`, `pages == None`, and zero body prose.
    let sentinel = "LOCKED_SECRET_BODY_SENTINEL_V3_VERSION";
    let locked_pdf = build_rc4_128_encrypted_pdf(
        b"user-secret",
        b"owner-secret",
        -4,
        "Locked Title",
        sentinel,
    );
    let locked_path = dir.join("locked.pdf");
    std::fs::write(&locked_path, &locked_pdf).unwrap();
    let nat_locked = inspect(&locked_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_locked =
        inspect_bytes(&locked_pdf, "locked.pdf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(nat_locked.readiness.encrypted, "locked");
    assert_eq!(byt_locked.readiness.encrypted, "locked");
    assert_eq!(
        nat_locked
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        None,
        "unverified effective version must be omitted on locked PDF when catalog is inaccessible"
    );
    assert_eq!(
        byt_locked
            .structure
            .pdf
            .as_ref()
            .and_then(|p| p.version.as_deref()),
        None,
        "unverified effective version must be omitted on locked PDF when catalog is inaccessible"
    );
    assert_eq!(
        byt_locked.structure.pdf.as_ref().and_then(|p| p.pages),
        None
    );
    let locked_json = serde_json::to_value(&byt_locked).unwrap();
    assert!(locked_json["structure"]["pdf"].get("version").is_none());
    let locked_json_str = serde_json::to_string(&byt_locked).unwrap();
    assert!(!locked_json_str.contains(sentinel));

    // 4. Malformed / truncated PDF -> structure.pdf omitted, status == Failed.
    let truncated = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog";
    let trunc_path = dir.join("truncated.pdf");
    std::fs::write(&trunc_path, truncated).unwrap();
    let nat_trunc = inspect(&trunc_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_trunc =
        inspect_bytes(truncated, "truncated.pdf", &ByteInspectOptions::default()).to_v3(false);
    assert_eq!(nat_trunc.status, OperationStatus::Failed);
    assert_eq!(byt_trunc.status, OperationStatus::Failed);
    assert!(nat_trunc.structure.pdf.is_none());
    assert!(byt_trunc.structure.pdf.is_none());

    // 5. Non-PDF files -> structure.pdf omitted on both native and byte.
    let txt_bytes = b"plain text file\n";
    let txt_path = dir.join("plain.txt");
    std::fs::write(&txt_path, txt_bytes).unwrap();
    let nat_txt = inspect(&txt_path, &MetadataInspectOptions::default()).to_v3(false);
    let byt_txt =
        inspect_bytes(txt_bytes, "plain.txt", &ByteInspectOptions::default()).to_v3(false);
    assert!(nat_txt.structure.pdf.is_none());
    assert!(byt_txt.structure.pdf.is_none());

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies strict `/PageLabels` handling on native and byte transports:
/// - oversized (> 64 chars) page label is OMITTED (`None`, NEVER clipped!), physical ordinal
///   preserved, and `pdf_page_labels_malformed` warning emitted;
/// - cyclic `/PageLabels` `/Kids` tree omits all labels, preserves physical ordinals, and warns.
#[test]
fn pdf_oversized_and_cyclic_page_labels_are_omitted_not_clipped_with_warning() {
    let dir = scratch("v-pwa-03-strict-labels");

    // 1. Oversized (> 64 chars) prefix on page 2 -> page 1 keeps "i", page 2 label is None (NOT clipped!).
    let long_prefix = "P".repeat(72);
    let oversized_pdf = build_custom_pdf(
        &[
            PageSpec::Digital(&["First page text."]),
            PageSpec::Digital(&["Second page text."]),
        ],
        Some(&format!("0 << /S /r >> 1 << /P ({long_prefix}) /S /D >>")),
        None,
        b"",
    );
    let ov_path = dir.join("oversized_label.pdf");
    std::fs::write(&ov_path, &oversized_pdf).unwrap();

    for (label_src, ext) in [
        (
            "native",
            extract_output(&ov_path, &ExtractOptions::default()),
        ),
        (
            "bytes",
            extract_bytes(
                &oversized_pdf,
                "oversized_label.pdf",
                &ByteExtractOptions::default(),
            ),
        ),
    ] {
        assert_eq!(ext.report.content.units.len(), 2, "{label_src}");
        assert_eq!(ext.report.content.units[0].unit_index, 1, "{label_src}");
        assert_eq!(
            ext.report.content.units[0].label.as_deref(),
            Some("i"),
            "{label_src}"
        );
        assert_eq!(ext.report.content.units[1].unit_index, 2, "{label_src}");
        assert_eq!(
            ext.report.content.units[1].label, None,
            "{label_src}: oversized label must be omitted, never clipped"
        );
        assert!(
            ext.report
                .metadata
                .diagnostics
                .iter()
                .chain(ext.report.diagnostics.iter())
                .any(|d| d.code == "pdf_page_labels_malformed"
                    && d.severity == DiagnosticSeverity::Warning),
            "{label_src}: expected pdf_page_labels_malformed warning"
        );
        let md = ext.render_markdown_full(true, true);
        assert!(
            md.contains("number=\"1\" label=\"i\""),
            "{label_src}:\n{md}"
        );
        assert!(
            md.contains("number=\"2\" origin=\"native\""),
            "{label_src}:\n{md}"
        );
        assert!(
            !md.contains(&"P".repeat(32)),
            "{label_src}: clipped prefix leaked"
        );
    }

    // 2. Cyclic /PageLabels /Kids tree -> all labels omitted, physical ordinals preserved, warning emitted.
    let cyclic_labels_pdf = {
        let mut pdf = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
        let mut offsets = vec![0usize];
        let mut push_obj = |body: &[u8]| {
            let n = offsets.len();
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        // 1: Catalog pointing to cyclic PageLabels root 6 0 R
        push_obj(b"<< /Type /Catalog /Pages 2 0 R /PageLabels 6 0 R >>");
        // 2: Pages
        push_obj(b"<< /Type /Pages /Kids [4 0 R] /Count 1 /MediaBox [0 0 600 800] >>");
        // 3: Font
        push_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
        // 4: Page 1
        push_obj(b"<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>");
        // 5: Content
        let body = b"BT /F1 12 Tf 50 700 Td (Cyclic labels page one) Tj ET";
        let stream_obj = format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            body.len(),
            std::str::from_utf8(body).unwrap()
        );
        push_obj(stream_obj.as_bytes());
        // 6: Cyclic PageLabels node referencing itself in /Kids AND having a valid /Nums entry
        push_obj(b"<< /Nums [ 0 << /S /r >> ] /Kids [ 6 0 R ] >>");
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
        for off in &offsets[1..] {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        pdf
    };
    let cyc_ext = extract_bytes(
        &cyclic_labels_pdf,
        "cyclic_labels.pdf",
        &ByteExtractOptions::default(),
    );
    assert_eq!(cyc_ext.report.content.units.len(), 1);
    assert_eq!(cyc_ext.report.content.units[0].unit_index, 1);
    assert_eq!(
        cyc_ext.report.content.units[0].label, None,
        "cyclic /PageLabels tree is ambiguous and must omit all labels"
    );
    assert!(
        cyc_ext
            .report
            .metadata
            .diagnostics
            .iter()
            .any(|d| d.code == "pdf_page_labels_malformed"),
        "{:?}",
        cyc_ext.report.metadata.diagnostics
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Verifies strict `/PageLabels` `/P` prefix encoding validation (V-PWA-02/03) across native and
/// byte transports:
/// - complete UTF-16BE (`\xFE\xFF`) and defined `PDFDocEncoding` high bytes (`0xA0` `€`, `0xE9` `é`)
///   decode cleanly as verified labels;
/// - odd-length UTF-16BE, lone UTF-16BE surrogates, invalid UTF-8 BOM payloads, and undefined
///   `PDFDocEncoding` bytes (`0x9F`, `0xAD`) omit unverified labels, preserve physical ordinals,
///   and emit `pdf_page_labels_malformed`.
#[test]
fn pdf_page_labels_strict_encoding_rejects_incomplete_utf16be_invalid_utf8_and_undefined_pdfdoc() {
    let dir = scratch("v-pwa-03-strict-label-encoding");

    let mixed_encoding_pdf = build_custom_pdf(
        &[
            PageSpec::Digital(&["Page one valid UTF-16BE"]),
            PageSpec::Digital(&["Page two odd UTF-16BE"]),
            PageSpec::Digital(&["Page three lone surrogate"]),
            PageSpec::Digital(&["Page four invalid UTF-8"]),
            PageSpec::Digital(&["Page five undefined 0x9F"]),
            PageSpec::Digital(&["Page six undefined 0xAD"]),
            PageSpec::Digital(&["Page seven valid PDFDocEncoding"]),
        ],
        Some(
            "0 << /P <FEFF004100700070002D> /S /D >> \
             1 << /P <FEFF004100> /S /D >> \
             2 << /P <FEFFD800> /S /D >> \
             3 << /P <EFBBBF41FF> /S /D >> \
             4 << /P <419F2D> /S /D >> \
             5 << /P <41AD2D> /S /D >> \
             6 << /P <A02DE92D> /S /D >>",
        ),
        None,
        b"",
    );
    let pdf_path = dir.join("strict_label_encoding.pdf");
    std::fs::write(&pdf_path, &mixed_encoding_pdf).unwrap();

    for (transport, ext) in [
        (
            "native",
            extract_output(&pdf_path, &ExtractOptions::default()),
        ),
        (
            "bytes",
            extract_bytes(
                &mixed_encoding_pdf,
                "strict_label_encoding.pdf",
                &ByteExtractOptions::default(),
            ),
        ),
    ] {
        assert_eq!(ext.report.content.units.len(), 7, "{transport}");
        let ordinals: Vec<u64> = ext
            .report
            .content
            .units
            .iter()
            .map(|u| u.unit_index)
            .collect();
        assert_eq!(ordinals, vec![1, 2, 3, 4, 5, 6, 7], "{transport}");

        let labels: Vec<Option<&str>> = ext
            .report
            .content
            .units
            .iter()
            .map(|u| u.label.as_deref())
            .collect();
        assert_eq!(
            labels,
            vec![Some("App-1"), None, None, None, None, None, Some("€-é-1"),],
            "{transport}"
        );
        assert!(
            ext.report
                .metadata
                .diagnostics
                .iter()
                .chain(ext.report.diagnostics.iter())
                .any(|d| d.code == "pdf_page_labels_malformed"
                    && d.severity == DiagnosticSeverity::Warning),
            "{transport}: expected pdf_page_labels_malformed warning"
        );

        let md = ext.render_markdown_full(true, true);
        assert!(
            md.contains("number=\"1\" label=\"App-1\""),
            "{transport}:\n{md}"
        );
        assert!(
            md.contains("number=\"7\" label=\"€-é-1\""),
            "{transport}:\n{md}"
        );
        for ordinal in 2..=6 {
            assert!(
                md.contains(&format!("number=\"{ordinal}\" origin=\"native\"")),
                "{transport}: missing unlabeled physical ordinal {ordinal}:\n{md}"
            );
        }
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// Regression test for slide-deck PDFs whose FlateDecode `/Subtype /Image` and attached `/SMask`
/// XObjects expand past the 256 MiB decoded-stream budget alongside clean digital text.
///
/// Covers:
/// 1. Exact 2880x1620 8-bit `DeviceRGB` images (13,996,800 decoded bytes/slide × 20 = 279,936,000
///    bytes > 256 MiB) with canonical PDF names.
/// 2. Equivalent ISO 32000-1 `#XX`-escaped PDF names (`/Typ#65 /XObj#65ct /Sub#74ype /Im#61ge
///    /Wi#64th /He#69ght`) with the same exact RGB payloads.
/// 3. Attached `/SMask` soft-mask XObjects (4096x3584 8-bit `DeviceGray` = 14,680,064 decoded
///    mask bytes/slide × 20 = 293,601,280 mask bytes alone > 256 MiB, alongside exact 4096x3584
///    `DeviceRGB` images).
/// 4. Native file and portable byte `inspect`, full `extract`, and range `extract --pages 1-5`
///    asserting `Complete`, `Exact`, and selected text on every unit.
/// 5. Disguised `/Contents` decompression bomb labeled `/Subtype /Image` still failing safely.
#[test]
fn pdf_high_compression_slide_deck_image_xobjects_exceeding_256mib_extract_cleanly() {
    let dir = scratch("slide-deck-image-cap");

    let compress_zeros = |exact_bytes: usize| -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
        let chunk = vec![0u8; 1 << 20];
        let mut remaining = exact_bytes;
        while remaining > 0 {
            let n = remaining.min(chunk.len());
            encoder.write_all(&chunk[..n]).unwrap();
            remaining -= n;
        }
        encoder.finish().unwrap()
    };

    // Exact sample sizes for 8-bit images with no predictor:
    // - 2880x1620 DeviceRGB = 13,996,800 bytes (x20 = 279,936,000 > 268,435,456)
    // - 4096x3584 DeviceGray SMask = 14,680,064 bytes (x20 = 293,601,280 > 268,435,456 independently)
    // - 4096x3584 DeviceRGB = 44,040,192 bytes (x20 = 880,803,840)
    let rgb_2880_1620 = compress_zeros(2880 * 1620 * 3);
    let mask_4096_3584 = compress_zeros(4096 * 3584);
    let rgb_4096_3584 = compress_zeros(4096 * 3584 * 3);

    let page_count = 20usize;
    let build_slide_deck = |escaped_names: bool,
                            with_large_smask: bool,
                            nul_whitespace: bool|
     -> Vec<u8> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets: Vec<usize> = Vec::new();
        let mut push_obj = |body: &[u8]| -> usize {
            offsets.push(pdf.len());
            let id = offsets.len();
            pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
            id
        };

        let stride = if with_large_smask { 4 } else { 3 };
        let font_id = 3usize;
        let first_page_id = 4usize;
        let kid_refs: String = (0..page_count)
            .map(|i| format!("{} 0 R", first_page_id + i * stride))
            .collect::<Vec<_>>()
            .join(" ");

        assert_eq!(push_obj(b"<< /Type /Catalog /Pages 2 0 R >>"), 1);
        assert_eq!(
            push_obj(
                format!(
                    "<< /Type /Pages /Kids [{kid_refs}] /Count {page_count} /MediaBox [0 0 960 540] >>"
                )
                .as_bytes(),
            ),
            2
        );
        assert_eq!(
            push_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"),
            font_id
        );

        let (width, height, rgb_payload) = if with_large_smask {
            (4096usize, 3584usize, &rgb_4096_3584)
        } else {
            (2880usize, 1620usize, &rgb_2880_1620)
        };

        for slide in 1..=page_count {
            let page_id = first_page_id + (slide - 1) * stride;
            let content_id = page_id + 1;
            let image_id = page_id + 2;
            let mask_id = page_id + 3;

            assert_eq!(
                push_obj(
                    format!(
                        "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 {font_id} 0 R >> /XObject << /Im1 {image_id} 0 R >> >> /Contents {content_id} 0 R >>"
                    )
                    .as_bytes(),
                ),
                page_id
            );

            let content_stream = format!(
                "q 960 0 0 540 0 0 cm /Im1 Do Q\n\
                 BT /F1 24 Tf 72 460 Td (Slide {slide:02} marketing strategy deck text) Tj \
                 0 -36 Td /F1 14 Tf (Quarterly pipeline growth and customer acquisition milestones) Tj \
                 0 -24 Td (Target audience channels, conversion metrics, and regional rollout) Tj ET\n"
            );
            assert_eq!(
                push_obj(
                    format!(
                        "<< /Length {} >>\nstream\n{}\nendstream",
                        content_stream.len(),
                        content_stream
                    )
                    .as_bytes(),
                ),
                content_id
            );

            let smask_entry = if with_large_smask {
                format!(" /SMask {mask_id} 0 R")
            } else {
                String::new()
            };
            let img_header = if nul_whitespace {
                format!(
                    "<<\x00/Type\x00/XObject\x00/Subtype\x00/Image\x00/Width\x00{width}\x00/Height\x00{height}\x00/ColorSpace\x00/DeviceRGB\x00/BitsPerComponent\x008{smask_entry}\x00/Filter\x00/FlateDecode\x00/Length\x00{}\x00>> % raster\nstream\n",
                    rgb_payload.len()
                )
            } else if escaped_names {
                format!(
                    "<< /Typ#65 /XObj#65ct /Sub#74ype /Im#61ge /Wi#64th {width} /He#69ght {height} /ColorSpace /DeviceRGB /BitsPerComponent 8{smask_entry} /Filter /Flate#44ecode /Length {} >>\nstream\n",
                    rgb_payload.len()
                )
            } else {
                format!(
                    "<< /Type /XObject /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceRGB /BitsPerComponent 8{smask_entry} /Filter /FlateDecode /Length {} >>\nstream\n",
                    rgb_payload.len()
                )
            };
            let mut img_obj = img_header.into_bytes();
            img_obj.extend_from_slice(rgb_payload);
            img_obj.extend_from_slice(b"\nendstream");
            assert_eq!(push_obj(&img_obj), image_id);

            if with_large_smask {
                let mut mask_obj = format!(
                    "<< /Subtype /Image /Width {width} /Height {height} /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
                    mask_4096_3584.len()
                )
                .into_bytes();
                mask_obj.extend_from_slice(&mask_4096_3584);
                mask_obj.extend_from_slice(b"\nendstream");
                assert_eq!(push_obj(&mask_obj), mask_id);
            }
        }

        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len() + 1
            )
            .as_bytes(),
        );
        pdf
    };

    for (label, escaped_names, with_large_smask, nul_whitespace) in [
        ("canonical_2880x1620_rgb", false, false, false),
        ("escaped_names_2880x1620_rgb", true, false, false),
        ("nul_whitespace_2880x1620_rgb", false, false, true),
        ("attached_smask_over_256mib", false, true, false),
    ] {
        let pdf = build_slide_deck(escaped_names, with_large_smask, nul_whitespace);
        let deck_path = dir.join(format!("{label}.pdf"));
        std::fs::write(&deck_path, &pdf).unwrap();

        // 1. Metadata-only inspect (native + bytes) succeeds with exact 20-page count and no cap error.
        for (transport, meta_report) in [
            (
                "native",
                inspect(&deck_path, &MetadataInspectOptions::default()),
            ),
            (
                "bytes",
                inspect_bytes(
                    &pdf,
                    &format!("{label}.pdf"),
                    &ByteInspectOptions::default(),
                ),
            ),
        ] {
            assert_eq!(
                meta_report.metadata.status,
                OperationStatus::Complete,
                "{label}/{transport} diagnostics: {:?}",
                meta_report.metadata.diagnostics
            );
            assert!(
                !meta_report
                    .metadata
                    .diagnostics
                    .iter()
                    .any(|d| d.code == "metadata_cap_exceeded" || d.code == "pdf_safety_limit"),
                "{label}/{transport} unexpected cap diagnostic: {:?}",
                meta_report.metadata.diagnostics
            );
            assert_eq!(
                meta_report.metadata.native_page_signals.len(),
                page_count,
                "{label}/{transport}"
            );
        }

        // 2. Full extract (native + bytes) returns Complete, Exact, 20/20 pages with all slide text.
        for (transport, ext) in [
            (
                "native",
                extract_output(&deck_path, &ExtractOptions::default()),
            ),
            (
                "bytes",
                extract_bytes(
                    &pdf,
                    &format!("{label}.pdf"),
                    &ByteExtractOptions::default(),
                ),
            ),
        ] {
            assert_eq!(
                ext.report.status,
                OperationStatus::Complete,
                "{label}/{transport} diagnostics: {:?}, meta: {:?}",
                ext.report.diagnostics,
                ext.report.metadata.diagnostics
            );
            assert_eq!(
                ext.report.completeness,
                Completeness::Exact,
                "{label}/{transport}"
            );
            assert_eq!(
                ext.report.content.units.len(),
                page_count,
                "{label}/{transport}"
            );
            for slide in 1..=page_count {
                let unit = &ext.report.content.units[slide - 1];
                assert_eq!(unit.unit_index, slide as u64, "{label}/{transport}");
                assert!(
                    unit.text
                        .as_deref()
                        .unwrap_or("")
                        .contains(&format!("Slide {slide:02} marketing strategy deck text")),
                    "{label}/{transport} missing slide {slide} text: {:?}",
                    unit.text
                );
            }
        }

        // 3. Range-scoped extract (--pages 1-5) across BOTH native and bytes asserts every selected unit.
        let range_selection = NativeSelection::Ranges {
            ranges: vec![NativeRange { start: 1, end: 5 }],
        };
        let native_ranged = extract(
            &deck_path,
            &ExtractOptions {
                selection: range_selection.clone(),
                ..ExtractOptions::default()
            },
        );
        let bytes_ranged = extract_bytes(
            &pdf,
            &format!("{label}.pdf"),
            &ByteExtractOptions {
                selection: range_selection,
                ..ByteExtractOptions::default()
            },
        )
        .report;
        for (transport, ranged) in [("native", native_ranged), ("bytes", bytes_ranged)] {
            assert_eq!(
                ranged.status,
                OperationStatus::Complete,
                "{label}/{transport} ranged diagnostics: {:?}",
                ranged.diagnostics
            );
            assert_eq!(
                ranged.completeness,
                Completeness::Partial,
                "{label}/{transport} ranged completeness reflects omitted pages"
            );
            assert_eq!(ranged.content.units.len(), 5, "{label}/{transport}");
            for slide in 1..=5 {
                let unit = &ranged.content.units[slide - 1];
                assert_eq!(unit.unit_index, slide as u64, "{label}/{transport}");
                assert_eq!(
                    unit.completeness,
                    Completeness::Exact,
                    "{label}/{transport} ranged unit {slide} completeness"
                );
                assert!(
                    unit.text
                        .as_deref()
                        .unwrap_or("")
                        .contains(&format!("Slide {slide:02} marketing strategy deck text")),
                    "{label}/{transport} missing ranged slide {slide} text: {:?}",
                    unit.text
                );
            }
        }
    }

    // 4. Disguised /Contents decompression bomb labeled /Subtype /Image still fails safely.
    let mut bomb_pdf = b"%PDF-1.7\n".to_vec();
    let mut bomb_offsets = Vec::new();
    bomb_offsets.push(bomb_pdf.len());
    bomb_pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    bomb_offsets.push(bomb_pdf.len());
    bomb_pdf.extend_from_slice(
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 612 792] >>\nendobj\n",
    );
    let bomb_refs: String = (4..=23)
        .map(|id| format!("{id} 0 R"))
        .collect::<Vec<_>>()
        .join(" ");
    bomb_offsets.push(bomb_pdf.len());
    bomb_pdf.extend_from_slice(
        format!("3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents [{bomb_refs}] >>\nendobj\n")
            .as_bytes(),
    );
    for id in 4..=23 {
        bomb_offsets.push(bomb_pdf.len());
        bomb_pdf.extend_from_slice(
            format!(
                "{id} 0 obj\n<< /Type /XObject /Subtype /Image /Width 2880 /Height 1620 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
                rgb_2880_1620.len()
            )
            .as_bytes(),
        );
        bomb_pdf.extend_from_slice(&rgb_2880_1620);
        bomb_pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }
    let bomb_xref = bomb_pdf.len();
    bomb_pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bomb_offsets.len() + 1).as_bytes(),
    );
    for off in &bomb_offsets {
        bomb_pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    bomb_pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{bomb_xref}\n%%EOF\n",
            bomb_offsets.len() + 1
        )
        .as_bytes(),
    );

    let bomb_extract = extract_bytes(
        &bomb_pdf,
        "disguised_contents_bomb.pdf",
        &ByteExtractOptions::default(),
    );
    assert!(bomb_extract.report.content.units.is_empty());
    assert!(
        bomb_extract
            .report
            .diagnostics
            .iter()
            .any(|d| d.code == "pdf_safety_limit"),
        "expected pdf_safety_limit for disguised /Contents bomb, got {:?}",
        bomb_extract.report.diagnostics
    );

    std::fs::remove_dir_all(&dir).ok();
}
