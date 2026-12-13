// Module: glassbox-cli shared jobs integration tests.
// File: batch_jobs.rs.
// Responsibility: Exercise real file/OCR budgets, bounded JSONL behavior, directory ordering, and output cancellation.

use glassbox_inspect::reports::{ExtractOptions, InspectOptions, NativeSelection, OperationStatus};
use glassbox_inspect::{Inspector, SharedWorkBudget};
use serde_json::Value;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Resolves one existing synthetic fixture without reading private or remote data.
///
/// Accepts a fixture filename. Returns its absolute repository path. No file is
/// opened by this helper; missing fixtures fail in the actual operation under test.
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name)
}

/// Creates one unique private test directory under the ignored target tree.
///
/// Accepts a test label. Returns a new directory path. Creation/permission
/// failures panic; no old evidence is removed, truncated, or traversed.
fn workdir(label: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "batch-jobs-{label}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&path).unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    path
}

/// Runs the actual Glassbox binary with bounded supplied stdin.
///
/// Accepts CLI arguments and raw JSONL bytes. Returns captured output. Spawn,
/// stdin write, and process wait failures panic; expected nonzero statuses remain
/// available for assertions and are not hidden by this helper.
fn run(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(input).unwrap();
    drop(child.stdin.take());
    child.wait_with_output().unwrap()
}

/// Decodes strict JSONL without accepting blank or informational output lines.
///
/// Accepts captured process output. Returns ordered JSON records. Invalid UTF-8,
/// malformed JSON, or blank lines panic with process stderr for diagnosis.
fn jsonl(output: &Output) -> Vec<Value> {
    let text = String::from_utf8(output.stdout.clone()).unwrap();
    assert!(!text.lines().any(|line| line.trim().is_empty()));
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Verifies actual mixed file operations never exceed the shared N-slot lease and run zero extract OCR.
///
/// Accepts no parameters. Runs jobs 1, 2, and 4 against repeated native text,
/// native PDF, and raster inputs. Returns unit after join; counter mismatch,
/// nonzero extract OCR activity, or peak>N panics with the actual snapshot.
#[test]
fn instrumented_real_file_and_ocr_budget_peaks_stay_within_jobs() {
    for jobs in [1, 2, 4] {
        let budget = SharedWorkBudget::new(jobs).unwrap();
        let text = fixture("hello.txt");
        let pdf = fixture("multipage.pdf");
        let image = fixture("document-image.png");
        std::thread::scope(|scope| {
            for worker in 0..(jobs * 2) {
                let budget = budget.clone();
                let text = text.clone();
                let pdf = pdf.clone();
                let image = image.clone();
                scope.spawn(move || {
                    let mut inspector = Inspector::with_shared_budget(budget);
                    for round in 0..3 {
                        let mut options = ExtractOptions {
                            selection: NativeSelection::All,
                            ..ExtractOptions::default()
                        };
                        let source = match (worker + round) % 3 {
                            0 => &text,
                            1 => &pdf,
                            _ => &image,
                        };
                        if source == &image && round == 1 {
                            options.ocr.language = "eng".into();
                            options.ocr.raster_long_edge = 1024;
                        }
                        let report = inspector.extract(source, &options);
                        assert_ne!(report.metadata.status, OperationStatus::Unknown);
                        let inspected = inspector.inspect(source, &InspectOptions::default());
                        assert!(inspected.metadata.digest.bytes_hashed.value.is_some());
                    }
                });
            }
        });
        let snapshot = budget.snapshot();
        assert!(snapshot.peak_active <= jobs, "{snapshot:?}");
        assert_eq!(snapshot.active, 0, "{snapshot:?}");
        assert_eq!(snapshot.files_started, snapshot.files_finished);
        assert_eq!(snapshot.ocr_started, 0, "{snapshot:?}");
        assert_eq!(snapshot.ocr_finished, 0, "{snapshot:?}");
        assert_eq!(snapshot.files_started, (jobs * 2 * 3 * 2) as u64);
    }
}

/// Verifies repeated overlapping operations isolate options, run zero extract OCR, and never leak diagnostics.
///
/// Accepts no parameters. Returns unit after repeated raster and text calls with
/// varying deprecated OCR options on the same session. Any extract OCR activity,
/// wrong unsupported/needs_ocr status, or cross-request diagnostic leakage panics.
#[test]
fn repeated_same_file_does_not_contaminate_model_or_option_sessions() {
    let image = fixture("document-image.png");
    let text = fixture("hello.txt");
    let budget = SharedWorkBudget::new(2).unwrap();
    let mut inspector = Inspector::with_shared_budget(budget.clone());
    let missing = ExtractOptions {
        ocr: glassbox_inspect::reports::OcrOptions {
            language: "definitely_missing_glassbox_model".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    let raster_missing = inspector.extract(&image, &missing);
    assert_eq!(
        raster_missing.extraction_status(),
        OperationStatus::Unsupported
    );
    assert!(
        raster_missing
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "needs_ocr"
                && diagnostic.message.contains("glassbox parse"))
    );
    assert_eq!(budget.snapshot().ocr_started, 0);

    let ordinary = inspector.extract(&image, &ExtractOptions::default());
    assert_eq!(ordinary.extraction_status(), OperationStatus::Unsupported);
    assert!(!ordinary.diagnostics.iter().any(|diagnostic| {
        diagnostic
            .message
            .contains("definitely_missing_glassbox_model")
    }));
    assert_eq!(budget.snapshot().ocr_started, 0);

    let no_ocr = inspector.extract(
        &image,
        &ExtractOptions {
            ocr: glassbox_inspect::reports::OcrOptions {
                enabled: false,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    assert_eq!(no_ocr.extraction_status(), OperationStatus::Unsupported);
    assert_eq!(budget.snapshot().ocr_started, 0);
    assert_eq!(budget.snapshot().ocr_finished, 0);

    let clean_text = inspector.extract(&text, &ExtractOptions::default());
    assert_eq!(clean_text.extraction_status(), OperationStatus::Complete);
    assert!(clean_text.diagnostics.is_empty());
    let snapshot = budget.snapshot();
    assert_eq!(snapshot.active, 0);
    assert_eq!(snapshot.files_started, 4);
    assert_eq!(snapshot.files_finished, 4);
    assert_eq!(snapshot.ocr_started, 0);
    assert_eq!(snapshot.ocr_finished, 0);
}

/// Verifies public jobs validation and ordered severity across real JSONL entrypoints.
///
/// Accepts no parameters. Returns unit after invalid 0/negative/overflow checks
/// and jobs 1/2/4 mixed batches. Wrong status, IDs, sequence, continuation, or
/// per-request error classification panics without filtering failed requests.
#[test]
fn cli_jobs_matrix_preserves_order_ids_line_errors_and_status_severity() {
    for invalid in ["0", "-1", "999999999999999999999999999999999999"] {
        let output = run(
            &["inspect", "../../fixtures/hello.txt", "--jobs", invalid],
            b"",
        );
        assert_eq!(output.status.code(), Some(64), "{invalid}");
        assert!(output.stdout.is_empty());
    }
    let valid = |id: &str| {
        format!(
            "{{\"id\":{},\"path\":\"{}\"}}\n",
            serde_json::to_string(id).unwrap(),
            fixture("hello.txt").display()
        )
        .into_bytes()
    };
    let missing = format!(
        "{{\"id\":\"same\",\"path\":\"{}\"}}\n",
        fixture("absent-does-not-exist.txt").display()
    )
    .into_bytes();
    let oversized = format!("{{\"id\":\"large\",\"path\":\"{}\"}}\n", "x".repeat(70_000));
    for jobs in ["1", "2", "4"] {
        let mut input = valid("same");
        input.extend(missing.clone());
        input.extend(b"not-json\n");
        input.extend(oversized.as_bytes());
        input.extend(valid("same"));
        let output = run(&["inspect", "--batch", "--jobs", jobs], &input);
        assert_eq!(output.status.code(), Some(64), "{jobs}");
        let records = jsonl(&output);
        assert_eq!(records.len(), 5);
        assert_eq!(records[0]["id"], "same");
        assert_eq!(records[1]["id"], "same");
        assert_eq!(records[2]["status"], "invalid");
        assert_eq!(records[3]["status"], "invalid");
        assert_eq!(records[3]["id"], Value::Null);
        assert_eq!(records[4]["id"], "same");
        assert_eq!(records[4]["report"]["schema_version"], 3);
        assert_eq!(records[4]["report"]["status"], "complete");
        assert!(
            records
                .iter()
                .enumerate()
                .all(|(index, record)| { record["sequence"] == index + 1 })
        );
    }
}

/// Verifies a completed response flushes while stdin remains open at jobs=4.
///
/// Accepts no parameters. Returns unit after reading one ordered response before
/// EOF and a second after later input. Missing early output, wrong ID, or process
/// failure panics; stdin is closed explicitly so workers can join.
#[test]
fn jobs_four_flushes_before_eof_with_external_ids() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(["inspect", "--batch", "--jobs", "4"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let request = format!(
        "{{\"id\":\"early\",\"path\":\"{}\"}}\n",
        fixture("hello.txt").display()
    );
    input.write_all(request.as_bytes()).unwrap();
    input.flush().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    output.read_line(&mut line).unwrap();
    let first: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(first["id"], "early");
    input
        .write_all(request.replace("early", "late").as_bytes())
        .unwrap();
    input.flush().unwrap();
    line.clear();
    output.read_line(&mut line).unwrap();
    let second: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(second["id"], "late");
    drop(input);
    let status = child.wait().unwrap();
    assert!(status.success());
}

/// Verifies immediate and recursive directory results are byte-identical across jobs.
///
/// Accepts no parameters. Returns unit after jobs=1 and jobs=4 inventories.
/// Reordered records, lost nested files, or status drift panics. All fixtures
/// are ordinary local files in a unique private target directory.
#[test]
fn directory_jobs_preserve_deterministic_streaming_order() {
    let root = workdir("directory");
    std::fs::write(root.join("b.txt"), b"bravo").unwrap();
    std::fs::write(root.join("a.txt"), b"alpha").unwrap();
    std::fs::create_dir(root.join("nested")).unwrap();
    std::fs::write(root.join("nested/c.txt"), b"charlie").unwrap();
    for recursive in [false, true] {
        let mut args = vec!["inspect", root.to_str().unwrap(), "--jobs", "1"];
        if recursive {
            args.push("--recursive");
        }
        let sequential = run(&args, b"");
        args[3] = "4";
        let concurrent = run(&args, b"");
        assert_eq!(sequential.status.code(), concurrent.status.code());
        assert_eq!(sequential.stdout, concurrent.stdout);
        let records = jsonl(&concurrent);
        assert_eq!(records.len(), if recursive { 3 } else { 2 });
    }
}

/// Verifies broken stdout cancels admission and joins despite stdin staying open.
///
/// Accepts no parameters. Returns unit after dropping the child's stdout reader
/// while retaining stdin. A non-operational exit or five-second deadlock panics;
/// the child is killed only as test cleanup after a failed bounded wait.
#[test]
fn broken_stdout_with_open_stdin_returns_one_without_worker_deadlock() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_glassbox"))
        .args(["inspect", "--batch", "--jobs", "4"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let request = format!(
        "{{\"id\":\"broken\",\"path\":\"{}\"}}\n",
        fixture("hello.txt").display()
    );
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(request.as_bytes())
        .unwrap();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > Duration::from_secs(5) {
            let _ = child.kill();
            panic!("broken stdout deadlocked with open stdin");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(1));
    drop(child.stdin.take());
}

/// Verifies batch and directory JSONL emit schema v3 and honor `--verbose`, `--full-hash`, and `--no-markers`.
///
/// Accepts no parameters and exercises inspect `--batch`, inspect directory,
/// and extract `--batch --output-dir --no-markers` with a temporary sparse
/// `> 128 MiB` file that is cleaned up before returning. Wrong schema versions,
/// dropped outer JSONL keys, leaked provenance, or unstripped markers panic.
#[test]
fn batch_and_directory_modes_emit_v3_and_honor_verbose_full_hash_and_no_markers() {
    use glassbox_inspect::hashing::{DEFAULT_FULL_HASH_MAX_BYTES, SAMPLED_FINGERPRINT_SCHEME};
    use std::io::{Seek, SeekFrom};

    let root = workdir("v3-flags");
    let large = root.join("oversized.parquet");
    let total_len = DEFAULT_FULL_HASH_MAX_BYTES + 1;
    let footer: &[u8] = b"\x15\x02\x19\x3c\x48\x06schema\x15\x04\x00\x15\x04\x25\x00\x18\x02id\x00\x15\x0c\x25\x02\x18\x04name\x00\x16\x00\x19\x0c\x00";
    {
        let mut file = std::fs::File::create(&large).unwrap();
        file.set_len(total_len).unwrap();
        file.write_all(b"PAR1BATCH-SPARSE").unwrap();
        let tail_len = (footer.len() + 8) as u64;
        file.seek(SeekFrom::Start(total_len - tail_len)).unwrap();
        file.write_all(footer).unwrap();
        file.write_all(&(footer.len() as u32).to_le_bytes())
            .unwrap();
        file.write_all(b"PAR1").unwrap();
        file.sync_all().unwrap();
    }

    let request = format!("{{\"id\":\"big\",\"path\":\"{}\"}}\n", large.display());
    let sampled_batch = run(&["inspect", "--batch"], request.as_bytes());
    assert_eq!(sampled_batch.status.code(), Some(0));
    let sampled_records = jsonl(&sampled_batch);
    assert_eq!(sampled_records.len(), 1);
    assert_eq!(sampled_records[0]["sequence"], 1);
    assert_eq!(sampled_records[0]["id"], "big");
    assert_eq!(sampled_records[0]["status"], "complete");
    assert_eq!(sampled_records[0]["report"]["schema_version"], 3);
    assert!(sampled_records[0]["report"].get("provenance").is_none());
    assert!(sampled_records[0]["report"]["file"].get("sha256").is_none());
    assert_eq!(
        sampled_records[0]["report"]["file"]["fingerprint"]["scheme"],
        SAMPLED_FINGERPRINT_SCHEME
    );

    let full_verbose_batch = run(
        &["inspect", "--batch", "--full-hash", "--verbose"],
        request.as_bytes(),
    );
    assert_eq!(full_verbose_batch.status.code(), Some(0));
    let full_records = jsonl(&full_verbose_batch);
    assert_eq!(full_records[0]["report"]["schema_version"], 3);
    assert_eq!(
        full_records[0]["report"]["file"]["sha256"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    assert!(
        full_records[0]["report"]["file"]
            .get("fingerprint")
            .is_none()
    );
    assert!(
        full_records[0]["report"]["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    );

    let dir_verbose = run(&["inspect", root.to_str().unwrap(), "--verbose"], b"");
    assert_eq!(dir_verbose.status.code(), Some(0));
    let dir_records = jsonl(&dir_verbose);
    assert_eq!(dir_records.len(), 1);
    assert_eq!(dir_records[0]["sequence"], 1);
    assert_eq!(dir_records[0]["report"]["schema_version"], 3);
    assert!(
        dir_records[0]["report"]["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    );

    let out_dir = workdir("v3-batch-extract-out");
    let pdf_request = format!(
        "{{\"id\":\"pdf1\",\"path\":\"{}\"}}\n",
        fixture("multipage.pdf").display()
    );
    let extract_batch = run(
        &[
            "extract",
            "--batch",
            "--no-ocr",
            "--verbose",
            "--no-markers",
            "--output-dir",
            out_dir.to_str().unwrap(),
        ],
        pdf_request.as_bytes(),
    );
    assert_eq!(extract_batch.status.code(), Some(2));
    let extract_records = jsonl(&extract_batch);
    assert_eq!(extract_records[0]["report"]["schema_version"], 3);
    assert_eq!(extract_records[0]["report"]["status"], "partial");
    assert_eq!(extract_records[0]["report"]["page_count"], 6);
    assert_eq!(
        extract_records[0]["report"]["pages_needing_ocr"],
        serde_json::json!([2])
    );
    assert_eq!(
        String::from_utf8(extract_batch.stderr).unwrap(),
        "OCR needed on PDF pages 2 of 6. Use glassbox parse or external OCR.\n"
    );
    assert!(
        extract_records[0]["report"]["provenance"]
            .as_array()
            .is_some_and(|items| !items.is_empty())
    );
    let md_path = extract_records[0]["report"]["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|artifact| artifact["kind"] == "markdown_content")
        .unwrap()["path"]
        .as_str()
        .unwrap();
    let saved_md = std::fs::read_to_string(md_path).unwrap();
    assert!(!saved_md.contains("<!-- bodymatter:v1"), "{saved_md}");
    assert!(!saved_md.contains("OCR needed."), "{saved_md}");
    assert!(saved_md.contains("Final page confirms full-document extraction."));

    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// Builds a minimal 5-page PDF whose specified 1-based pages carry a suspect
/// appearance annotation (triggering `ocr_needed`) while other pages hold digital text.
fn synthetic_five_page_pdf(ocr_pages: &[usize]) -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");
    let mut offsets = Vec::new();
    // 1: Catalog, 2: Pages, 3: Font, 4: Info, 5..=9: Page dicts, 10..: streams/annots
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"2 0 obj\n<< /Type /Pages /Kids [5 0 R 6 0 R 7 0 R 8 0 R 9 0 R] /Count 5 /MediaBox [0 0 612 792] >>\nendobj\n",
    );
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    );
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"4 0 obj\n<< /Title (Batch Mixed PDF) >>\nendobj\n");

    let mut extras: Vec<Vec<u8>> = Vec::new();
    for page in 1..=5usize {
        let obj_id = 4 + page;
        let extra_id = 10 + (page - 1);
        offsets.push(pdf.len());
        if ocr_pages.contains(&page) {
            pdf.extend_from_slice(
                format!(
                    "{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Annots [{extra_id} 0 R] >>\nendobj\n"
                )
                .as_bytes(),
            );
            extras.push(
                format!(
                    "{extra_id} 0 obj\n<< /Type /Annot /Subtype /Stamp /Rect [10 10 80 40] /AP << /N << >> >> >>\nendobj\n"
                )
                .into_bytes(),
            );
        } else {
            pdf.extend_from_slice(
                format!(
                    "{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents {extra_id} 0 R >>\nendobj\n"
                )
                .as_bytes(),
            );
            let body = format!("BT /F1 12 Tf 72 720 Td (Batch digital page {page}) Tj ET");
            extras.push(
                format!(
                    "{extra_id} 0 obj\n<< /Length {} >>\nstream\n{body}\nendstream\nendobj\n",
                    body.len()
                )
                .into_bytes(),
            );
        }
    }
    for extra in extras {
        offsets.push(pdf.len());
        pdf.extend_from_slice(&extra);
    }
    let xref = pdf.len();
    let total = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {total}\n0000000000 65535 f \n").as_bytes());
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {total} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

/// Verifies batch JSONL stays quiet without `--output-dir` and prints per-document
/// PDF OCR-needed summaries on stderr in exact output order under `--jobs 4` when saving Markdown.
#[test]
fn batch_extract_emits_ordered_pdf_ocr_summaries_only_when_saving_markdown() {
    let dir = workdir("batch-ocr-order");
    let pdf_two_scans = dir.join("scans_1_4.pdf");
    std::fs::write(&pdf_two_scans, synthetic_five_page_pdf(&[1, 4])).unwrap();
    let pdf_one_scan = dir.join("scan_4.pdf");
    std::fs::write(&pdf_one_scan, synthetic_five_page_pdf(&[4])).unwrap();

    let mut input = Vec::new();
    for (id, path) in [
        ("first", fixture("multipage.pdf")),
        ("second", fixture("hello.txt")),
        ("third", pdf_two_scans.clone()),
        ("fourth", pdf_one_scan.clone()),
    ] {
        writeln!(input, "{}", serde_json::json!({"id": id, "path": path})).unwrap();
    }

    // Pure JSONL batch (no --output-dir): clean machine-readable stdout, empty stderr.
    let jsonl_only = run(&["extract", "--batch", "--jobs", "4"], &input);
    assert_eq!(jsonl_only.status.code(), Some(2));
    assert!(
        jsonl_only.stderr.is_empty(),
        "pure JSONL batch must not emit OCR summaries on stderr: {}",
        String::from_utf8_lossy(&jsonl_only.stderr)
    );
    let jsonl_records = jsonl(&jsonl_only);
    assert_eq!(jsonl_records.len(), 4);
    assert_eq!(jsonl_records[0]["id"], "first");
    assert_eq!(jsonl_records[1]["id"], "second");
    assert_eq!(jsonl_records[2]["id"], "third");
    assert_eq!(jsonl_records[3]["id"], "fourth");
    assert_eq!(
        jsonl_records[2]["report"]["pages_needing_ocr"],
        serde_json::json!([1, 4])
    );

    // Saved Markdown batch (--output-dir): stderr prints each affected PDF summary in exact output order.
    let out_dir = dir.join("saved");
    let saved = run(
        &[
            "extract",
            "--batch",
            "--jobs",
            "4",
            "--output-dir",
            out_dir.to_str().unwrap(),
        ],
        &input,
    );
    assert_eq!(saved.status.code(), Some(2));
    let saved_records = jsonl(&saved);
    assert_eq!(saved_records.len(), 4);
    assert_eq!(
        String::from_utf8(saved.stderr).unwrap(),
        concat!(
            "OCR needed on PDF pages 2 of 6. Use glassbox parse or external OCR.\n",
            "OCR needed on PDF pages 1, 4 of 5. Use glassbox parse or external OCR.\n",
            "OCR needed on PDF pages 4 of 5. Use glassbox parse or external OCR.\n",
        )
    );

    let _ = std::fs::remove_dir_all(&dir);
}
