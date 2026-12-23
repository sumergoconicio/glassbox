//! Module: glassbox-wasm pure-Rust WebAssembly binding crate.
//! File: lib.rs.
//! Responsibility: Expose minimal, package-identical JSON-enveloped `inspect_json` and
//! `extract_json` entry points plus linear-memory telemetry over `glassbox-inspect` byte
//! transports without native, OS, or network dependencies.

use glassbox_inspect::hashing::HashPolicy;
use glassbox_inspect::reports::NativeSelection;
use glassbox_inspect::reports_v3::{ExtractReportV3, extract_to_v3, inspect_to_v3};
use glassbox_inspect::selection::{parse_pages, render_text};
use glassbox_inspect::{
    ByteExtractOptions, ByteInspectOptions, DEFAULT_BYTE_MAX_INPUT_BYTES, MAX_BYTE_INPUT_BYTES,
    extract_bytes, inspect_bytes, validate_logical_filename,
};
use serde::Serialize;
use serde_json::{Map, Value};
use std::cell::Cell;
use wasm_bindgen::prelude::*;

/// Maximum exact integer representable in JavaScript `Number` (`2^53 - 1`).
///
/// Enforced on both the JavaScript facade and the Rust `wasm-bindgen` entry points so
/// JSON-encoded selections and integer options never cross into `JSON.parse` with silent
/// IEEE-754 rounding.
pub const MAX_JS_SAFE_INTEGER: u64 = 9_007_199_254_740_991;

/// Supported output formats for [`extract_json`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtractFormat {
    Markdown,
    Text,
    Json,
    Csv,
}

/// Validated option payload for [`inspect_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedInspectOptions {
    verbose: bool,
    full_hash: bool,
    max_input_bytes: usize,
}

/// Validated option payload for [`extract_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedExtractOptions {
    verbose: bool,
    full_hash: bool,
    max_input_bytes: usize,
    selection: NativeSelection,
    format: ExtractFormat,
    include_markers: bool,
    max_chars: usize,
    max_tokens: Option<usize>,
}

/// Structured boundary error returned inside `{ "ok": false, "error": ... }`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct BoundaryError {
    code: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    field: Option<String>,
}

/// Successful JSON result envelope (`{ "ok": true, "value": ... }`).
#[derive(Debug, Serialize)]
struct OkEnvelope<T: Serialize> {
    ok: bool,
    value: T,
}

/// Failure JSON result envelope (`{ "ok": false, "error": ... }`).
#[derive(Debug, Serialize)]
struct ErrEnvelope {
    ok: bool,
    error: BoundaryError,
}

/// Extract payload matching the ADR-004 `ExtractValue` contract.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum ExtractValue {
    Textual {
        format: &'static str,
        output: String,
        report: ExtractReportV3,
    },
    Json {
        format: &'static str,
        report: ExtractReportV3,
    },
    Csv {
        format: &'static str,
        output: String,
        sheets: Vec<glassbox_inspect::csv_export::CsvSheet>,
        total_sheets: usize,
        truncated: bool,
        warnings: Vec<String>,
    },
}

/// Serializes a successful result envelope, falling back to an internal error envelope on
/// serialization failure without panicking across the WASM boundary.
fn encode_ok<T: Serialize>(value: T) -> String {
    match serde_json::to_string(&OkEnvelope { ok: true, value }) {
        Ok(json) => json,
        Err(err) => encode_err(BoundaryError {
            code: "internal_error",
            message: format!("failed to serialize response envelope: {err}"),
            field: None,
        }),
    }
}

/// Serializes a structured boundary error envelope without panicking.
fn encode_err(error: BoundaryError) -> String {
    serde_json::to_string(&ErrEnvelope { ok: false, error }).unwrap_or_else(|_| {
        r#"{"ok":false,"error":{"code":"internal_error","message":"failed to serialize boundary error"}}"#
            .to_owned()
    })
}

/// Parses an optional JSON options string into a JSON object map.
fn parse_options_object(options_json: &str) -> Result<Map<String, Value>, BoundaryError> {
    let trimmed = options_json.trim();
    if trimmed.is_empty() {
        return Ok(Map::new());
    }
    let parsed: Value = serde_json::from_str(trimmed).map_err(|err| BoundaryError {
        code: "invalid_options",
        message: format!("options_json must be valid JSON: {err}"),
        field: None,
    })?;
    match parsed {
        Value::Object(map) => Ok(map),
        _ => Err(BoundaryError {
            code: "invalid_options",
            message: "options must be a JSON object".to_owned(),
            field: None,
        }),
    }
}

/// Reads an optional boolean field from a JSON object map.
fn read_optional_bool(
    map: &Map<String, Value>,
    field: &str,
    default: bool,
) -> Result<bool, BoundaryError> {
    match map.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err(BoundaryError {
            code: "invalid_options",
            message: format!("option `{field}` must be a boolean"),
            field: Some(field.to_owned()),
        }),
    }
}

/// Reads an optional positive integer (`1..=usize::MAX`) from a JSON object map.
fn read_optional_positive_usize(
    map: &Map<String, Value>,
    field: &str,
) -> Result<Option<usize>, BoundaryError> {
    let Some(value) = map.get(field) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(raw) = value.as_u64() else {
        return Err(BoundaryError {
            code: "invalid_options",
            message: format!("option `{field}` must be a positive integer"),
            field: Some(field.to_owned()),
        });
    };
    if raw == 0 {
        return Err(BoundaryError {
            code: "invalid_options",
            message: format!("option `{field}` must be greater than zero"),
            field: Some(field.to_owned()),
        });
    }
    if raw > MAX_JS_SAFE_INTEGER {
        return Err(BoundaryError {
            code: "invalid_options",
            message: format!(
                "option `{field}` ({raw}) exceeds JavaScript safe integer limit ({MAX_JS_SAFE_INTEGER})"
            ),
            field: Some(field.to_owned()),
        });
    }
    let parsed = usize::try_from(raw).map_err(|_| BoundaryError {
        code: "invalid_options",
        message: format!("option `{field}` exceeds platform integer bounds"),
        field: Some(field.to_owned()),
    })?;
    Ok(Some(parsed))
}

/// Parses and validates `maxInputBytes` against the ADR-004 64 MiB default and 256 MiB hard ceiling.
fn read_max_input_bytes(map: &Map<String, Value>) -> Result<usize, BoundaryError> {
    let Some(limit) = read_optional_positive_usize(map, "maxInputBytes")? else {
        return Ok(DEFAULT_BYTE_MAX_INPUT_BYTES);
    };
    if limit > MAX_BYTE_INPUT_BYTES {
        return Err(BoundaryError {
            code: "invalid_options",
            message: format!(
                "option `maxInputBytes` ({limit}) exceeds hard ceiling of {MAX_BYTE_INPUT_BYTES} bytes"
            ),
            field: Some("maxInputBytes".to_owned()),
        });
    }
    Ok(limit)
}

/// Rejects unrecognized option keys so callers receive deterministic `invalid_options` errors.
fn reject_unknown_fields(map: &Map<String, Value>, allowed: &[&str]) -> Result<(), BoundaryError> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(BoundaryError {
                code: "invalid_options",
                message: format!("unknown option `{key}`"),
                field: Some(key.clone()),
            });
        }
    }
    Ok(())
}

/// Validates and decodes inspect options from `options_json`.
fn parse_inspect_options(options_json: &str) -> Result<ParsedInspectOptions, BoundaryError> {
    let map = parse_options_object(options_json)?;
    reject_unknown_fields(&map, &["verbose", "fullHash", "maxInputBytes"])?;
    let verbose = read_optional_bool(&map, "verbose", false)?;
    let full_hash = read_optional_bool(&map, "fullHash", false)?;
    let max_input_bytes = read_max_input_bytes(&map)?;
    Ok(ParsedInspectOptions {
        verbose,
        full_hash,
        max_input_bytes,
    })
}

/// Ensures every numeric page index in `selection` fits within JavaScript's exact IEEE-754
/// integer bound ([`MAX_JS_SAFE_INTEGER`]) so canonical v3 JSON responses never round in `JSON.parse`.
fn validate_selection_js_safe(selection: &NativeSelection) -> Result<(), BoundaryError> {
    match selection {
        NativeSelection::All => Ok(()),
        NativeSelection::FirstN { count } => {
            if *count > MAX_JS_SAFE_INTEGER {
                return Err(BoundaryError {
                    code: "invalid_options",
                    message: format!(
                        "page count ({count}) exceeds JavaScript safe integer limit ({MAX_JS_SAFE_INTEGER})"
                    ),
                    field: Some("pages".to_owned()),
                });
            }
            Ok(())
        }
        NativeSelection::Ranges { ranges } => {
            for range in ranges {
                if range.start > MAX_JS_SAFE_INTEGER || range.end > MAX_JS_SAFE_INTEGER {
                    return Err(BoundaryError {
                        code: "invalid_options",
                        message: format!(
                            "page index in `{}-{}` exceeds JavaScript safe integer limit ({MAX_JS_SAFE_INTEGER})",
                            range.start, range.end
                        ),
                        field: Some("pages".to_owned()),
                    });
                }
            }
            Ok(())
        }
    }
}

/// Validates and decodes extract options from `options_json`.
fn parse_extract_options(options_json: &str) -> Result<ParsedExtractOptions, BoundaryError> {
    let map = parse_options_object(options_json)?;
    reject_unknown_fields(
        &map,
        &[
            "verbose",
            "fullHash",
            "maxInputBytes",
            "pages",
            "format",
            "includeMarkers",
            "maxChars",
            "maxTokens",
        ],
    )?;
    let verbose = read_optional_bool(&map, "verbose", false)?;
    let full_hash = read_optional_bool(&map, "fullHash", false)?;
    let max_input_bytes = read_max_input_bytes(&map)?;
    let include_markers = read_optional_bool(&map, "includeMarkers", true)?;

    let selection = match map.get("pages") {
        None | Some(Value::Null) => NativeSelection::All,
        Some(Value::String(spec)) => {
            let parsed = parse_pages(spec).map_err(|err| BoundaryError {
                code: "invalid_options",
                message: err,
                field: Some("pages".to_owned()),
            })?;
            validate_selection_js_safe(&parsed)?;
            parsed
        }
        Some(_) => {
            return Err(BoundaryError {
                code: "invalid_options",
                message: "option `pages` must be a string".to_owned(),
                field: Some("pages".to_owned()),
            });
        }
    };

    let format = match map.get("format") {
        None | Some(Value::Null) => ExtractFormat::Markdown,
        Some(Value::String(raw)) => match raw.as_str() {
            "markdown" => ExtractFormat::Markdown,
            "text" => ExtractFormat::Text,
            "json" => ExtractFormat::Json,
            "csv" => ExtractFormat::Csv,
            _ => {
                return Err(BoundaryError {
                    code: "invalid_options",
                    message: format!(
                        "unsupported format `{raw}`; expected `markdown`, `text`, `json`, or `csv`"
                    ),
                    field: Some("format".to_owned()),
                });
            }
        },
        Some(_) => {
            return Err(BoundaryError {
                code: "invalid_options",
                message: "option `format` must be a string (`markdown`, `text`, `json`, or `csv`)"
                    .to_owned(),
                field: Some("format".to_owned()),
            });
        }
    };

    let defaults = ByteExtractOptions::default();
    let max_chars = read_optional_positive_usize(&map, "maxChars")?.unwrap_or(defaults.max_chars);
    let max_tokens = read_optional_positive_usize(&map, "maxTokens")?;

    Ok(ParsedExtractOptions {
        verbose,
        full_hash,
        max_input_bytes,
        selection,
        format,
        include_markers,
        max_chars,
        max_tokens,
    })
}

/// Enforces the logical basename and admitted byte-length guards before entering readers.
fn validate_boundary_inputs<'a>(
    bytes: &[u8],
    filename: &'a str,
    max_input_bytes: usize,
) -> Result<&'a str, BoundaryError> {
    let valid_name = validate_logical_filename(filename).map_err(|err| BoundaryError {
        code: "invalid_input",
        message: err,
        field: Some("filename".to_owned()),
    })?;
    if bytes.len() > max_input_bytes {
        return Err(BoundaryError {
            code: "input_too_large",
            message: format!(
                "input length {} bytes exceeds admitted byte limit of {max_input_bytes} bytes",
                bytes.len()
            ),
            field: Some("bytes".to_owned()),
        });
    }
    Ok(valid_name)
}

/// Maps a [`glassbox_inspect::csv_export::CsvExportError`] onto the canonical `GlassboxErrorCode`
/// boundary union (`invalid_input`, `invalid_options`, `input_too_large`, `internal_error`).
///
/// Accepts any `CsvExportError` produced by `extract_csv_bytes_with_budget`. Returns a
/// [`BoundaryError`] whose `code` is guaranteed to belong to `GlassboxErrorCode`, preserving
/// the diagnostic `message` and assigning `field` when tied to a specific boundary input.
fn map_csv_export_error(err: glassbox_inspect::csv_export::CsvExportError) -> BoundaryError {
    let (code, field) = match err.code {
        "invalid_selection" => ("invalid_options", Some("pages".to_owned())),
        "invalid_filename" | "invalid_logical_filename" => {
            ("invalid_input", Some("filename".to_owned()))
        }
        "input_too_large"
        | "physical_byte_cap_exceeded"
        | "zip_physical_cap_exceeded"
        | "csv_xml_budget_exceeded"
        | "resource_limit" => ("input_too_large", Some("bytes".to_owned())),
        "csv_unsupported_format"
        | "confirmed_encrypted_package"
        | "metadata_admission_failed"
        | "workbook_parse_failed"
        | "numbers_decode_failed"
        | "delimited_parse_failed" => ("invalid_input", None),
        "csv_encode_failed" => ("internal_error", None),
        _ => match err.status {
            glassbox_inspect::reports::OperationStatus::Partial => {
                ("input_too_large", Some("bytes".to_owned()))
            }
            glassbox_inspect::reports::OperationStatus::Unsupported
            | glassbox_inspect::reports::OperationStatus::Failed => ("invalid_input", None),
            _ => ("internal_error", None),
        },
    };
    BoundaryError {
        code,
        message: err.message,
        field,
    }
}

/// Converts a `fullHash` boolean option into [`HashPolicy`].
fn hash_policy_from_flag(full_hash: bool) -> HashPolicy {
    if full_hash {
        HashPolicy::Full
    } else {
        HashPolicy::SampledAboveThreshold
    }
}

thread_local! {
    static WASM_RECEIVED_BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Records input bytes that crossed into the Rust/WASM boundary.
fn record_received_bytes(len: usize) {
    WASM_RECEIVED_BYTES.with(|counter| {
        counter.set(counter.get().saturating_add(len as u64));
    });
}

/// Performs metadata-only inspection on borrowed document bytes and returns a JSON envelope.
///
/// Accepts raw document `bytes`, a validated logical basename `filename`, and an optional
/// JSON string `options_json` supporting `verbose`, `fullHash`, and `maxInputBytes`.
/// Returns `{ "ok": true, "value": InspectReportV3 }` for all document outcomes, or
/// `{ "ok": false, "error": { "code", "message", "field"? } }` for boundary validation errors.
#[wasm_bindgen]
pub fn inspect_json(bytes: &[u8], filename: &str, options_json: &str) -> String {
    record_received_bytes(bytes.len());
    let options = match parse_inspect_options(options_json) {
        Ok(options) => options,
        Err(error) => return encode_err(error),
    };
    let valid_name = match validate_boundary_inputs(bytes, filename, options.max_input_bytes) {
        Ok(name) => name,
        Err(error) => return encode_err(error),
    };
    let byte_options = ByteInspectOptions {
        hash_policy: hash_policy_from_flag(options.full_hash),
        max_input_bytes: Some(options.max_input_bytes),
    };
    let report = inspect_bytes(bytes, valid_name, &byte_options);
    let v3 = inspect_to_v3(&report, options.verbose);
    encode_ok(v3)
}

/// Extracts requested native units from borrowed document bytes and returns a JSON envelope.
///
/// Accepts raw document `bytes`, a validated logical basename `filename`, and an optional
/// JSON string `options_json` supporting `verbose`, `fullHash`, `maxInputBytes`, `pages`,
/// `format` (`"markdown" | "text" | "json"`), `includeMarkers`, `maxChars`, and `maxTokens`.
/// Returns `{ "ok": true, "value": { "format", "output", "report" } }` for Markdown/text
/// or `{ "ok": true, "value": { "format": "json", "report" } }` for JSON, or
/// `{ "ok": false, "error": { "code", "message", "field"? } }` for boundary validation errors.
#[wasm_bindgen]
pub fn extract_json(bytes: &[u8], filename: &str, options_json: &str) -> String {
    record_received_bytes(bytes.len());
    let options = match parse_extract_options(options_json) {
        Ok(options) => options,
        Err(error) => return encode_err(error),
    };
    let valid_name = match validate_boundary_inputs(bytes, filename, options.max_input_bytes) {
        Ok(name) => name,
        Err(error) => return encode_err(error),
    };
    if options.format == ExtractFormat::Csv {
        let budget = glassbox_inspect::csv_export::CsvExportBudget {
            max_chars: Some(options.max_chars),
            max_tokens: options.max_tokens,
            max_output_bytes: None,
        };
        return match glassbox_inspect::csv_export::extract_csv_bytes_with_budget(
            bytes,
            valid_name,
            &options.selection,
            budget,
        ) {
            Ok(exported) => encode_ok(ExtractValue::Csv {
                format: "csv",
                output: exported.render_stdout(),
                sheets: exported.sheets,
                total_sheets: exported.total_sheets,
                truncated: exported.truncated,
                warnings: exported.warnings,
            }),
            Err(err) => encode_err(map_csv_export_error(err)),
        };
    }
    let defaults = ByteExtractOptions::default();
    let byte_options = ByteExtractOptions {
        selection: options.selection,
        max_tokens: options.max_tokens,
        max_chars: options.max_chars,
        max_units: defaults.max_units,
        hash_policy: hash_policy_from_flag(options.full_hash),
        max_input_bytes: Some(options.max_input_bytes),
    };
    let output = extract_bytes(bytes, valid_name, &byte_options);
    let report = extract_to_v3(&output.report, options.verbose);
    let value = match options.format {
        ExtractFormat::Markdown => ExtractValue::Textual {
            format: "markdown",
            output: output.render_markdown_full(options.include_markers, true),
            report,
        },
        ExtractFormat::Text => ExtractValue::Textual {
            format: "text",
            output: render_text(&output.report),
            report,
        },
        ExtractFormat::Json => ExtractValue::Json {
            format: "json",
            report,
        },
        ExtractFormat::Csv => unreachable!("handled above"),
    };
    encode_ok(value)
}

/// Returns cumulative input bytes received across the WASM boundary (`inspect_json`/`extract_json`).
///
/// Accepts no parameters. Returns cumulative byte count as a JS-safe `f64` so callers and
/// verification harnesses can independently confirm zero bytes crossed the WASM boundary
/// when JavaScript pre-copy admission rejects an input.
#[wasm_bindgen]
pub fn wasm_received_bytes() -> f64 {
    WASM_RECEIVED_BYTES.with(|counter| counter.get() as f64)
}

/// Returns the current WebAssembly linear memory size in bytes (`memory.size * 65536`).
///
/// Accepts no parameters. Returns linear memory byte length on `wasm32` targets, or `0`
/// on native hosts where WebAssembly linear memory does not exist.
#[wasm_bindgen]
pub fn wasm_memory_bytes() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::memory_size(0).saturating_mul(65_536)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Builds a minimal single-page digital PDF with an optional catalog `/Version` override.
    fn minimal_digital_pdf_with_catalog_version(
        text: &str,
        catalog_version: Option<&str>,
    ) -> Vec<u8> {
        let stream = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n");
        let catalog = match catalog_version {
            Some(ver) => format!("<< /Type /Catalog /Version /{ver} /Pages 2 0 R >>"),
            None => "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
        };
        let objects: Vec<String> = vec![
            catalog,
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".to_owned(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_owned(),
            format!(
                "<< /Length {} >>\nstream\n{}endstream",
                stream.len(),
                stream
            ),
            "<< /Title (Unit Test PDF) /Author (Glassbox) >>".to_owned(),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets = vec![0usize];
        for (idx, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", idx + 1).as_bytes());
        }
        let xref_offset = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for offset in offsets.iter().skip(1) {
            out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    /// Builds a minimal single-page digital PDF for fast native unit verification.
    fn minimal_digital_pdf(text: &str) -> Vec<u8> {
        minimal_digital_pdf_with_catalog_version(text, None)
    }

    #[test]
    fn inspect_json_returns_v3_envelope_for_pdf() {
        let pdf = minimal_digital_pdf("Wasm Inspect Sentinel");
        let raw = inspect_json(&pdf, "sample.pdf", r#"{"verbose":true,"fullHash":true}"#);
        let parsed: Value = serde_json::from_str(&raw).expect("valid JSON envelope");
        assert_eq!(parsed["ok"], json!(true));
        let report = &parsed["value"];
        assert_eq!(report["schema_version"], json!(3));
        assert_eq!(report["kind"], json!("inspect"));
        assert_eq!(report["file"]["name"], json!("sample.pdf"));
        assert_eq!(report["file"]["path"], json!("sample.pdf"));
        assert_eq!(report["format"]["type"], json!("pdf"));
        assert_eq!(report["structure"]["counts"]["pages"], json!(1));
        assert_eq!(report["description"]["title"], json!("Unit Test PDF"));
        assert!(report["provenance"].is_array());
        assert!(
            !raw.contains("Wasm Inspect Sentinel"),
            "inspect_json must never expose page body prose"
        );
    }

    #[test]
    fn extract_json_supports_markdown_text_and_report_only_json() {
        let pdf = minimal_digital_pdf("Hello Pure Wasm");

        let md_raw = extract_json(&pdf, "sample.pdf", r#"{"pages":"1-1","format":"markdown"}"#);
        let md: Value = serde_json::from_str(&md_raw).expect("valid markdown envelope");
        assert_eq!(md["ok"], json!(true));
        assert_eq!(md["value"]["format"], json!("markdown"));
        assert_eq!(md["value"]["report"]["page_count"], json!(1));
        assert_eq!(md["value"]["report"]["pages_needing_ocr"], json!([]));
        let rendered_md = md["value"]["output"].as_str().expect("markdown string");
        assert!(
            rendered_md.contains("<!-- bodymatter:v1 <page number=\"1\" origin=\"native\"/> -->")
        );
        assert!(rendered_md.contains("Hello Pure Wasm"));

        let nomark_raw = extract_json(
            &pdf,
            "sample.pdf",
            r#"{"format":"markdown","includeMarkers":false}"#,
        );
        let nomark: Value = serde_json::from_str(&nomark_raw).expect("valid no-markers envelope");
        assert_eq!(nomark["ok"], json!(true));
        let nomark_out = nomark["value"]["output"].as_str().expect("markdown string");
        assert!(!nomark_out.contains("bodymatter:v1"));
        assert!(nomark_out.contains("Hello Pure Wasm"));

        let text_raw = extract_json(&pdf, "sample.pdf", r#"{"format":"text"}"#);
        let text: Value = serde_json::from_str(&text_raw).expect("valid text envelope");
        assert_eq!(text["ok"], json!(true));
        assert_eq!(text["value"]["format"], json!("text"));
        assert!(
            text["value"]["output"]
                .as_str()
                .expect("text string")
                .contains("Hello Pure Wasm")
        );

        let json_raw = extract_json(&pdf, "sample.pdf", r#"{"format":"json"}"#);
        let json_val: Value = serde_json::from_str(&json_raw).expect("valid json envelope");
        assert_eq!(json_val["ok"], json!(true));
        assert_eq!(json_val["value"]["format"], json!("json"));
        assert!(json_val["value"].get("output").is_none());
        assert_eq!(json_val["value"]["report"]["schema_version"], json!(3));
    }

    #[test]
    fn boundary_errors_reject_invalid_filename_options_and_size() {
        let bytes = b"hello world";

        let bad_name: Value =
            serde_json::from_str(&inspect_json(bytes, "../escape.pdf", "")).unwrap();
        assert_eq!(bad_name["ok"], json!(false));
        assert_eq!(bad_name["error"]["code"], json!("invalid_input"));
        assert_eq!(bad_name["error"]["field"], json!("filename"));

        let too_large: Value =
            serde_json::from_str(&extract_json(bytes, "note.txt", r#"{"maxInputBytes":4}"#))
                .unwrap();
        assert_eq!(too_large["ok"], json!(false));
        assert_eq!(too_large["error"]["code"], json!("input_too_large"));
        assert_eq!(too_large["error"]["field"], json!("bytes"));

        let bad_pages: Value =
            serde_json::from_str(&extract_json(bytes, "note.txt", r#"{"pages":"5-2"}"#)).unwrap();
        assert_eq!(bad_pages["ok"], json!(false));
        assert_eq!(bad_pages["error"]["code"], json!("invalid_options"));
        assert_eq!(bad_pages["error"]["field"], json!("pages"));

        let bad_format: Value =
            serde_json::from_str(&extract_json(bytes, "note.txt", r#"{"format":"html"}"#)).unwrap();
        assert_eq!(bad_format["ok"], json!(false));
        assert_eq!(bad_format["error"]["code"], json!("invalid_options"));
        assert_eq!(bad_format["error"]["field"], json!("format"));

        let unknown_opt: Value =
            serde_json::from_str(&inspect_json(bytes, "note.txt", r#"{"bogus":1}"#)).unwrap();
        assert_eq!(unknown_opt["ok"], json!(false));
        assert_eq!(unknown_opt["error"]["code"], json!("invalid_options"));
        assert_eq!(unknown_opt["error"]["field"], json!("bogus"));

        let over_ceiling: Value = serde_json::from_str(&inspect_json(
            bytes,
            "note.txt",
            &format!(r#"{{"maxInputBytes":{}}}"#, MAX_BYTE_INPUT_BYTES + 1),
        ))
        .unwrap();
        assert_eq!(over_ceiling["ok"], json!(false));
        assert_eq!(over_ceiling["error"]["code"], json!("invalid_options"));
        assert_eq!(over_ceiling["error"]["field"], json!("maxInputBytes"));
    }

    #[test]
    fn wasm_memory_bytes_returns_zero_on_native_host() {
        assert_eq!(wasm_memory_bytes(), 0);
    }

    #[test]
    fn wasm_received_bytes_tracks_boundary_calls() {
        let before = wasm_received_bytes();
        let payload = b"glassbox boundary probe";
        let _ = inspect_json(payload, "probe.txt", "{}");
        let after = wasm_received_bytes();
        assert_eq!(after - before, payload.len() as f64);
    }

    #[test]
    fn inspect_json_reports_pdf_effective_version_and_catalog_override() {
        let ordinary = minimal_digital_pdf("Ordinary PDF 1.4");
        let ord_parsed: Value =
            serde_json::from_str(&inspect_json(&ordinary, "ordinary.pdf", "{}")).unwrap();
        assert_eq!(ord_parsed["ok"], json!(true));
        assert_eq!(
            ord_parsed["value"]["structure"]["pdf"]["version"],
            json!("1.4")
        );

        let override_pdf =
            minimal_digital_pdf_with_catalog_version("Catalog Override PDF", Some("1.7"));
        let ov_parsed: Value =
            serde_json::from_str(&inspect_json(&override_pdf, "override.pdf", "{}")).unwrap();
        assert_eq!(ov_parsed["ok"], json!(true));
        assert_eq!(
            ov_parsed["value"]["structure"]["pdf"]["version"],
            json!("1.7")
        );

        let txt_parsed: Value =
            serde_json::from_str(&inspect_json(b"plain text line\n", "note.txt", "{}")).unwrap();
        assert_eq!(txt_parsed["ok"], json!(true));
        assert!(txt_parsed["value"]["structure"].get("pdf").is_none());
    }

    #[test]
    fn boundary_errors_reject_colon_filename_and_unsafe_js_integer_selectors() {
        let pdf = minimal_digital_pdf("Boundary Parity Check");

        for bad_name in ["C:report.pdf", "C:", "foo.txt:Zone.Identifier"] {
            let resp: Value = serde_json::from_str(&inspect_json(&pdf, bad_name, "{}")).unwrap();
            assert_eq!(resp["ok"], json!(false), "expected reject for {bad_name}");
            assert_eq!(resp["error"]["code"], json!("invalid_input"));
            assert_eq!(resp["error"]["field"], json!("filename"));
        }

        // Exact MAX_JS_SAFE_INTEGER (2^53 - 1) is accepted by grammar and reflected without rounding.
        let exact_first_n: Value = serde_json::from_str(&extract_json(
            &pdf,
            "sample.pdf",
            r#"{"pages":"9007199254740991","format":"json"}"#,
        ))
        .unwrap();
        assert_eq!(exact_first_n["ok"], json!(true));
        assert_eq!(
            exact_first_n["value"]["report"]["selection"]["requested"]["count"],
            json!(9_007_199_254_740_991_u64)
        );

        let exact_range: Value = serde_json::from_str(&extract_json(
            &pdf,
            "sample.pdf",
            r#"{"pages":"9007199254740991-9007199254740991","format":"json"}"#,
        ))
        .unwrap();
        assert_eq!(exact_range["ok"], json!(true));
        assert_eq!(exact_range["value"]["report"]["status"], json!("failed"));
        assert_eq!(
            exact_range["value"]["report"]["selection"]["requested"]["ranges"][0]["start"],
            json!(9_007_199_254_740_991_u64)
        );
        assert_eq!(
            exact_range["value"]["report"]["selection"]["requested"]["ranges"][0]["end"],
            json!(9_007_199_254_740_991_u64)
        );

        // Values above MAX_JS_SAFE_INTEGER are rejected deterministically as invalid_options.
        for bad_pages in [
            "9007199254740992",
            "9007199254740993",
            "1-9007199254740992",
            "9007199254740992-9007199254740993",
        ] {
            let resp: Value = serde_json::from_str(&extract_json(
                &pdf,
                "sample.pdf",
                &format!(r#"{{"pages":"{bad_pages}"}}"#),
            ))
            .unwrap();
            assert_eq!(resp["ok"], json!(false), "expected reject for {bad_pages}");
            assert_eq!(resp["error"]["code"], json!("invalid_options"));
            assert_eq!(resp["error"]["field"], json!("pages"));
        }

        for (field, payload) in [
            ("maxChars", r#"{"maxChars":9007199254740992}"#),
            ("maxTokens", r#"{"maxTokens":9007199254740992}"#),
        ] {
            let resp: Value =
                serde_json::from_str(&extract_json(&pdf, "sample.pdf", payload)).unwrap();
            assert_eq!(resp["ok"], json!(false), "expected reject for {field}");
            assert_eq!(resp["error"]["code"], json!("invalid_options"));
            assert_eq!(resp["error"]["field"], json!(field));
        }
    }

    #[test]
    fn extract_json_csv_exports_spreadsheet_and_rejects_non_spreadsheet() {
        let csv_input = b"col1,col2\na,1\nb,2\nc,3\nd,4\ne,5\nf,6\ng,7\n";
        let resp: Value =
            serde_json::from_str(&extract_json(csv_input, "data.csv", r#"{"format":"csv"}"#))
                .unwrap();
        assert_eq!(resp["ok"], json!(true));
        assert_eq!(resp["value"]["format"], json!("csv"));
        assert_eq!(resp["value"]["total_sheets"], json!(1));
        assert_eq!(resp["value"]["sheets"][0]["rows"], json!(8));
        assert_eq!(resp["value"]["truncated"], json!(false));
        assert_eq!(resp["value"]["warnings"], json!([]));
        assert!(resp["value"]["output"].as_str().unwrap().contains("g,7\n"));

        let budgeted: Value = serde_json::from_str(&extract_json(
            csv_input,
            "data.csv",
            r#"{"format":"csv","maxChars":15}"#,
        ))
        .unwrap();
        assert_eq!(budgeted["ok"], json!(true));
        assert_eq!(budgeted["value"]["truncated"], json!(true));
        assert!(
            budgeted["value"]["warnings"]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| w == "csv_output_truncated")
        );

        let oob_pages: Value = serde_json::from_str(&extract_json(
            csv_input,
            "data.csv",
            r#"{"format":"csv","pages":"99-100"}"#,
        ))
        .unwrap();
        assert_eq!(oob_pages["ok"], json!(false));
        assert_eq!(oob_pages["error"]["code"], json!("invalid_options"));
        assert_eq!(oob_pages["error"]["field"], json!("pages"));

        let pdf = minimal_digital_pdf_with_catalog_version("Not a sheet", None);
        let non_sheet: Value =
            serde_json::from_str(&extract_json(&pdf, "doc.pdf", r#"{"format":"csv"}"#)).unwrap();
        assert_eq!(non_sheet["ok"], json!(false));
        assert_eq!(non_sheet["error"]["code"], json!("invalid_input"));
    }

    /// Computes IEEE 802.3 CRC-32 for building uncompressed (stored) ZIP fixtures without extra deps.
    fn crc32_ieee(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    /// Builds a valid uncompressed (method 0) ZIP archive from `(name, bytes)` entries.
    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for &(name, data) in entries {
            let local_offset = out.len() as u32;
            let crc = crc32_ieee(data);
            let len = data.len() as u32;
            let name_bytes = name.as_bytes();
            let name_len = name_bytes.len() as u16;

            // Local file header
            out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // stored
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_bytes);
            out.extend_from_slice(data);

            // Central directory header
            central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&len.to_le_bytes());
            central.extend_from_slice(&len.to_le_bytes());
            central.extend_from_slice(&name_len.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&local_offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }

        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&central);

        // End of central directory record
        out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn extract_json_csv_bounds_xlsx_shared_string_amplification_with_max_chars() {
        let payload = "A".repeat(65_536);
        let sst = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="1000" uniqueCount="1">
  <si><t>{payload}</t></si>
</sst>"#
        );
        let mut rows_xml = String::new();
        for r in 1..=1_000 {
            rows_xml.push_str(&format!(
                r#"<row r="{r}"><c r="A{r}" t="s"><v>0</v></c></row>"#
            ));
        }
        let sheet1 = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>{rows_xml}</sheetData>
</worksheet>"#
        );
        let content_types = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
</Types>"#;
        let root_rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#;
        let workbook_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Amp" sheetId="1" r:id="rId1"/></sheets>
</workbook>"#;
        let workbook_rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"#;

        let xlsx = build_stored_zip(&[
            ("[Content_Types].xml", content_types.as_bytes()),
            ("_rels/.rels", root_rels.as_bytes()),
            ("xl/workbook.xml", workbook_xml.as_bytes()),
            ("xl/_rels/workbook.xml.rels", workbook_rels.as_bytes()),
            ("xl/worksheets/sheet1.xml", sheet1.as_bytes()),
            ("xl/sharedStrings.xml", sst.as_bytes()),
        ]);

        let resp: Value = serde_json::from_str(&extract_json(
            &xlsx,
            "amp.xlsx",
            r#"{"format":"csv","maxChars":256}"#,
        ))
        .expect("valid JSON envelope");
        assert_eq!(resp["ok"], json!(true));
        assert_eq!(resp["value"]["format"], json!("csv"));
        assert_eq!(resp["value"]["truncated"], json!(true));
        assert_eq!(resp["value"]["sheets"][0]["rows"], json!(0));
        let warnings = resp["value"]["warnings"]
            .as_array()
            .expect("warnings array");
        assert!(
            warnings
                .iter()
                .any(|w| w == "csv_retained_text_cap_exceeded"),
            "expected csv_retained_text_cap_exceeded warning, got: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w == "csv_output_truncated"),
            "expected csv_output_truncated warning, got: {warnings:?}"
        );
    }
}
