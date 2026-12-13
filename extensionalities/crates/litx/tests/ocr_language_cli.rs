// Module: glassbox-cli deprecated OCR flag and native recovery integration tests.
// File: ocr_language_cli.rs.
// Responsibility: Verify Clap value provenance for deprecated extract OCR flags, standalone raster needs_ocr, alias parity, and native parse/screenshot recovery.

use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const BINARIES: [&str; 2] = [env!("CARGO_BIN_EXE_glassbox"), env!("CARGO_BIN_EXE_litx")];

/// Creates one unique private test directory under the ignored target tree.
///
/// Accepts a test label. Returns a new mode-0700 directory path. Creation or
/// permission failures panic; no checked-in fixture or prior file is removed.
fn workdir(label: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests/ocr-language-cli")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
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

/// Runs one Glassbox binary with an optional isolated tessdata override.
///
/// Accepts the binary path, argument strings, and a tessdata directory that
/// may not exist; `None` keeps the environment's normal model search. Returns
/// captured process output. Launch failures panic.
fn run(binary: &str, args: &[&str], tessdata: Option<&Path>) -> Output {
    let mut command = Command::new(binary);
    command.args(args).current_dir(env!("CARGO_MANIFEST_DIR"));
    if let Some(path) = tessdata {
        command.env("TESSDATA_PREFIX", path);
    }
    command.output().unwrap()
}

/// Parses a canonical report and includes stderr when JSON decoding fails.
///
/// Accepts captured output. Returns a JSON value. Malformed stdout panics
/// with the process diagnostic instead of hiding the failed command.
fn json(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "{error}: exit={:?} stdout={} stderr={}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

/// Counts deprecation warning lines emitted on stderr for deprecated `extract` OCR flags.
fn count_ocr_deprecation_warnings(stderr: &str) -> usize {
    stderr
        .lines()
        .filter(|line| line.contains("deprecated") && line.contains("glassbox parse"))
        .count()
}

/// Verifies standalone raster extraction returns `unsupported` + `needs_ocr` with exit 2
/// offline without OCR models, while Clap provenance distinguishes explicit `--ocr-language eng`
/// from the quiet default `eng` across both `glassbox` and `litx`.
#[test]
fn deprecated_ocr_flags_use_value_provenance_and_standalone_raster_returns_needs_ocr() {
    let tessdata = workdir("offline").join("missing-tessdata");
    assert!(!tessdata.exists());
    let fixture = "../../fixtures/image.png";
    let mut reference_report = None;

    for (label, arguments, expect_warning) in [
        ("default eng (quiet)", vec!["extract", fixture], false),
        (
            "explicit --no-ocr (quiet)",
            vec!["extract", fixture, "--no-ocr"],
            false,
        ),
        (
            "explicit --no-ocr + --ocr-language eng (quiet)",
            vec!["extract", fixture, "--no-ocr", "--ocr-language", "eng"],
            false,
        ),
        (
            "explicit --ocr-language eng (warns once)",
            vec!["extract", fixture, "--ocr-language", "eng"],
            true,
        ),
        (
            "explicit --ocr-language=eng (warns once)",
            vec!["extract", fixture, "--ocr-language=eng"],
            true,
        ),
        (
            "explicit --ocr-language en (warns once)",
            vec!["extract", fixture, "--ocr-language", "en"],
            true,
        ),
        (
            "explicit --ocr-language zz (warns once)",
            vec!["extract", fixture, "--ocr-language", "zz"],
            true,
        ),
        (
            "explicit --probe-ocr (warns once)",
            vec!["extract", fixture, "--probe-ocr"],
            true,
        ),
        (
            "explicit --identify (warns once)",
            vec!["extract", fixture, "--identify"],
            true,
        ),
        (
            "combined --probe-ocr --identify --ocr-language eng (warns ONCE)",
            vec![
                "extract",
                fixture,
                "--probe-ocr",
                "--identify",
                "--ocr-language",
                "eng",
            ],
            true,
        ),
    ] {
        let output = run(BINARIES[0], &arguments, Some(&tessdata));
        assert_eq!(output.status.code(), Some(2), "{label}: {output:?}");
        let stderr = String::from_utf8(output.stderr.clone()).unwrap();
        let warning_count = count_ocr_deprecation_warnings(&stderr);
        if expect_warning {
            assert_eq!(
                warning_count, 1,
                "{label}: expected exactly one deprecation warning, got stderr={stderr:?}"
            );
        } else {
            assert!(
                stderr.is_empty(),
                "{label}: expected quiet stderr, got {stderr:?}"
            );
        }
        let report = json(&output);
        assert_eq!(report["schema_version"], 3, "{label}");
        assert_eq!(report["status"], "unsupported", "{label}");
        assert_eq!(report["completeness"], "unavailable", "{label}");
        assert_eq!(report["metadata"]["status"], "complete", "{label}");
        assert!(report.get("page_count").is_none(), "{label}");
        assert!(report.get("pages_needing_ocr").is_none(), "{label}");
        assert!(
            report["diagnostics"]
                .as_array()
                .expect("diagnostics array")
                .iter()
                .any(|diagnostic| diagnostic["stage"] == "ocr"
                    && diagnostic["code"] == "needs_ocr"
                    && diagnostic["message"]
                        .as_str()
                        .is_some_and(|message| message.contains("glassbox parse"))),
            "{label}: {}",
            report["diagnostics"]
        );
        if label == "explicit --ocr-language eng (warns once)" {
            reference_report = Some(report);
        }
    }

    // Both `glassbox` and `litx` emit identical JSON and the same single warning.
    let alias = run(
        BINARIES[1],
        &["extract", fixture, "--ocr-language", "eng"],
        Some(&tessdata),
    );
    assert_eq!(alias.status.code(), Some(2));
    assert_eq!(
        count_ocr_deprecation_warnings(&String::from_utf8(alias.stderr.clone()).unwrap()),
        1
    );
    assert_eq!(reference_report.expect("reference report"), json(&alias));
    assert!(
        !tessdata.exists(),
        "extract must never touch TESSDATA_PREFIX"
    );

    // Existing flag conflicts remain enforced by Clap with exit 64.
    for conflicting in [
        vec!["extract", fixture, "--no-ocr", "--probe-ocr"],
        vec!["extract", fixture, "--no-ocr", "--identify"],
    ] {
        let output = run(BINARIES[0], &conflicting, Some(&tessdata));
        assert_eq!(output.status.code(), Some(64), "{conflicting:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("cannot be used with"),
            "{conflicting:?}"
        );
    }
}

/// Verifies deprecated non-ASCII `--ocr-language` never triggers OCR model lookup,
/// warns once pointing to `glassbox parse`, and returns `unsupported` + `needs_ocr` exit 2.
#[test]
fn invalid_ocr_language_warns_once_and_returns_needs_ocr_without_model_lookup() {
    let tessdata = workdir("invalid").join("absent-tessdata");
    let output = run(
        BINARIES[0],
        &[
            "extract",
            "../../fixtures/image.png",
            "--ocr-language",
            "eñ",
        ],
        Some(&tessdata),
    );
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr.clone()).unwrap();
    assert_eq!(count_ocr_deprecation_warnings(&stderr), 1, "{stderr}");
    let report = json(&output);
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["status"], "unsupported");
    assert_eq!(report["completeness"], "unavailable");
    assert_eq!(report["metadata"]["status"], "complete");
    assert!(
        report["diagnostics"]
            .as_array()
            .expect("diagnostics array")
            .iter()
            .any(|diagnostic| diagnostic["stage"] == "ocr"
                && diagnostic["code"] == "needs_ocr"
                && diagnostic["message"]
                    .as_str()
                    .is_some_and(|message| message.contains("glassbox parse"))),
        "{}",
        report["diagnostics"]
    );
    assert!(!tessdata.exists());
}

/// Verifies deprecated OCR flags leave non-OCR extraction complete, keep defaults and
/// `--no-ocr` quiet, and emit only one deprecation warning across a multi-item batch invocation.
#[test]
fn ocr_language_leaves_non_ocr_extraction_untouched_and_warns_once_per_batch() {
    let tessdata = workdir("text").join("absent-tessdata");
    let quiet_default = run(
        BINARIES[0],
        &["extract", "../../fixtures/hello.txt"],
        Some(&tessdata),
    );
    assert_eq!(quiet_default.status.code(), Some(0));
    assert!(quiet_default.stderr.is_empty());
    assert_eq!(json(&quiet_default)["status"], "complete");

    let enabled = run(
        BINARIES[0],
        &[
            "extract",
            "../../fixtures/hello.txt",
            "--ocr-language",
            "en",
        ],
        Some(&tessdata),
    );
    assert_eq!(enabled.status.code(), Some(0));
    assert_eq!(
        count_ocr_deprecation_warnings(&String::from_utf8(enabled.stderr.clone()).unwrap()),
        1
    );
    let enabled = json(&enabled);
    assert_eq!(enabled["status"], "complete");
    assert_eq!(enabled["metadata"]["status"], "complete");

    let disabled = run(
        BINARIES[0],
        &[
            "extract",
            "../../fixtures/hello.txt",
            "--no-ocr",
            "--ocr-language",
            "en",
        ],
        Some(&tessdata),
    );
    assert_eq!(disabled.status.code(), Some(0));
    assert!(disabled.stderr.is_empty());
    let disabled = json(&disabled);
    assert_eq!(disabled["status"], "complete");
    assert_eq!(disabled["metadata"]["status"], "complete");
    assert!(disabled["content"]["units"][0]["provenance"][0]["ocr"].is_null());

    // Multi-item batch with explicit `--probe-ocr` emits ONE deprecation warning per invocation.
    let mut child = Command::new(BINARIES[0])
        .args(["extract", "--batch", "--probe-ocr"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .env("TESSDATA_PREFIX", &tessdata)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let input = child.stdin.as_mut().unwrap();
        writeln!(
            input,
            "{}",
            serde_json::json!({"id": 1, "path": "../../fixtures/hello.txt"})
        )
        .unwrap();
        writeln!(
            input,
            "{}",
            serde_json::json!({"id": 2, "path": "../../fixtures/hello.txt"})
        )
        .unwrap();
    }
    drop(child.stdin.take());
    let batch_output = child.wait_with_output().unwrap();
    assert_eq!(batch_output.status.code(), Some(0));
    let batch_stderr = String::from_utf8(batch_output.stderr).unwrap();
    assert_eq!(
        count_ocr_deprecation_warnings(&batch_stderr),
        1,
        "batch invocation must emit at most one deprecation warning: {batch_stderr}"
    );
    assert!(!tessdata.exists());
}

/// Verifies upstream native `glassbox screenshot` renders PDF pages and `glassbox parse`
/// performs local Tesseract OCR recognition on the rendered raster page.
#[cfg(feature = "native-parse")]
#[test]
#[ignore = "requires local eng.traineddata and pdfium cache, set TESSDATA_PREFIX"]
fn native_screenshot_and_parse_perform_pdf_rendering_and_ocr() {
    let directory = workdir("native-parse-screenshot");
    let shots_dir = directory.join("shots");
    let rendered = run(
        BINARIES[0],
        &[
            "screenshot",
            "../../fixtures/native.pdf",
            "--output-dir",
            shots_dir.to_str().unwrap(),
            "--target-pages",
            "1",
            "--dpi",
            "200",
            "--quiet",
        ],
        None,
    );
    assert_eq!(rendered.status.code(), Some(0), "{rendered:?}");
    let pngs: Vec<PathBuf> = std::fs::read_dir(&shots_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("png"))
        .collect();
    assert_eq!(pngs.len(), 1, "expected one rendered PNG in {shots_dir:?}");
    assert!(std::fs::metadata(&pngs[0]).unwrap().len() > 0);

    let parsed = run(
        BINARIES[0],
        &[
            "parse",
            pngs[0].to_str().unwrap(),
            "--ocr-language",
            "eng",
            "--quiet",
        ],
        None,
    );
    assert_eq!(parsed.status.code(), Some(0), "{parsed:?}");
    let stdout = String::from_utf8(parsed.stdout).unwrap();
    assert!(
        stdout.to_lowercase().contains("native pdf"),
        "expected Tesseract OCR to recognize rendered PDF text, got: {stdout}"
    );
    let _ = std::fs::remove_dir_all(&directory);
}
