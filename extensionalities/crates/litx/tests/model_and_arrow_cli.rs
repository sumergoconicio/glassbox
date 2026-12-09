//! Module: glassbox-cli end-to-end model and Arrow/Feather CLI tests.
//! File: model_and_arrow_cli.rs.
//! Responsibility: Verify `glassbox inspect` (`--json`, `--markdown`, `--text`, `--verbose`, `--no-companions`, `--batch`, directory inventory over local HF snapshot layouts, `--output-dir`) and `glassbox extract` exit codes across AI models and Arrow/Feather datasets.

use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Creates a unique scratch directory under `extensionalities/target/tests`.
///
/// Accepts a short descriptive `label`. Returns the created [`PathBuf`]. Panics
/// if directory creation fails.
fn scratch_dir(label: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tests")
        .join(format!(
            "model-arrow-cli-{label}-{}-{seq}",
            std::process::id()
        ));
    fs::create_dir_all(&dir).expect("scratch dir created");
    fs::canonicalize(&dir).expect("scratch dir canonicalized")
}

/// Writes `bytes` to `dir.join(rel)` creating parent directories as needed.
///
/// Accepts base directory, relative path, and bytes. Returns the written [`PathBuf`].
/// Panics on filesystem errors.
fn write_file(dir: &Path, rel: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("parent dir created");
    }
    fs::write(&path, bytes).expect("fixture written");
    path
}

/// Builds a minimal valid little-endian GGUF v3 fixture with `general.architecture`,
/// `general.file_type = 15 (Q4_K_M)`, and one F32 tensor.
///
/// Accepts architecture name string. Returns aligned GGUF bytes. Cannot fail.
fn build_minimal_gguf(arch: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    buf.extend_from_slice(&2u64.to_le_bytes()); // 2 KVs

    // KV 1: general.architecture = arch
    let k1 = b"general.architecture";
    buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    buf.extend_from_slice(k1);
    buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch.as_bytes());

    // KV 2: general.file_type = 15 (Q4_K_M)
    let k2 = b"general.file_type";
    buf.extend_from_slice(&(k2.len() as u64).to_le_bytes());
    buf.extend_from_slice(k2);
    buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
    buf.extend_from_slice(&15u32.to_le_bytes());

    // Tensor 0: w [8] F32 at offset 0 (32 bytes)
    let tname = b"w";
    buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
    buf.extend_from_slice(tname);
    buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
    buf.extend_from_slice(&8u64.to_le_bytes()); // ne[0] = 8
    buf.extend_from_slice(&0u32.to_le_bytes()); // F32
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset = 0

    let pad = (32 - (buf.len() % 32)) % 32;
    buf.resize(buf.len() + pad + 32, 0);
    buf
}

/// Builds a minimal valid Safetensors binary from a JSON header and payload byte length.
///
/// Accepts `header_json` and `payload_len`. Returns the Safetensors byte buffer. Cannot fail.
fn build_safetensors(header_json: &str, payload_len: usize) -> Vec<u8> {
    let hb = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + payload_len);
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.resize(out.len() + payload_len, 0x22);
    out
}

/// Builds a minimal valid ONNX `ModelProto` (`ir_version = 10`, `opset_import { version: 17 }`,
/// optional external-data initializer referencing `sidecar`).
///
/// Accepts optional external sidecar filename. Returns valid ONNX Protobuf bytes. Cannot fail.
fn build_minimal_onnx(sidecar: Option<&str>) -> Vec<u8> {
    let mut out = Vec::new();
    // ir_version = 10
    out.extend_from_slice(&[0x08, 10]);
    if let Some(name) = sidecar {
        let mut tensor = Vec::new();
        tensor.extend_from_slice(&[0x08, 4]); // dims = [4]
        tensor.extend_from_slice(&[0x10, 1]); // FLOAT
        // name = "w"
        tensor.extend_from_slice(&[0x42, 1, b'w']);
        // external_data: location = name
        let mut kv = Vec::new();
        kv.extend_from_slice(&[0x0A, 8]);
        kv.extend_from_slice(b"location");
        kv.extend_from_slice(&[0x12, name.len() as u8]);
        kv.extend_from_slice(name.as_bytes());
        tensor.extend_from_slice(&[0x6A, kv.len() as u8]);
        tensor.extend_from_slice(&kv);
        // data_location = EXTERNAL (1)
        tensor.extend_from_slice(&[0x70, 1]);

        let mut graph = Vec::new();
        graph.extend_from_slice(&[0x2A, tensor.len() as u8]);
        graph.extend_from_slice(&tensor);
        out.extend_from_slice(&[0x3A, graph.len() as u8]);
        out.extend_from_slice(&graph);
    }
    // opset_import { version: 17 }
    out.extend_from_slice(&[0x42, 2, 0x10, 17]);
    out
}

/// Builds a minimal valid Feather v1 (`FEA1`) fixture with `num_rows` and one INT64 column named `col_name`.
///
/// Accepts `num_rows` and `col_name`. Returns complete Feather v1 bytes. Cannot fail.
fn build_minimal_feather_v1_with_col(num_rows: i64, col_name: &str) -> Vec<u8> {
    let mut buf = vec![0u8; 4]; // root uoff placeholder
    let align = |b: &mut Vec<u8>, a: usize| {
        let r = b.len() % a;
        if r != 0 {
            b.resize(b.len() + (a - r), 0);
        }
    };
    let write_table =
        |b: &mut Vec<u8>, n: usize, fields: &[(usize, &[u8])]| -> (usize, Vec<Option<usize>>) {
            align(b, 4);
            let vt = b.len();
            let vtl = 4 + 2 * n;
            b.resize(vt + vtl, 0);
            align(b, 4);
            let tp = b.len();
            b.extend_from_slice(&((tp as i32) - (vt as i32)).to_le_bytes());
            let mut slots = vec![None; n];
            let mut rels = vec![0u16; n];
            for &(i, d) in fields {
                align(b, d.len().min(8));
                let p = b.len();
                rels[i] = (p - tp) as u16;
                slots[i] = Some(p);
                b.extend_from_slice(d);
            }
            let tl = (b.len() - tp) as u16;
            b[vt..vt + 2].copy_from_slice(&(vtl as u16).to_le_bytes());
            b[vt + 2..vt + 4].copy_from_slice(&tl.to_le_bytes());
            for (i, r) in rels.into_iter().enumerate() {
                b[vt + 4 + i * 2..vt + 6 + i * 2].copy_from_slice(&r.to_le_bytes());
            }
            (tp, slots)
        };

    let (tbl_pos, tbl_slots) = write_table(
        &mut buf,
        4,
        &[
            (1, &num_rows.to_le_bytes()),
            (2, &[0u8; 4]),
            (3, &2i32.to_le_bytes()),
        ],
    );
    align(&mut buf, 4);
    let vec_pos = buf.len();
    buf.extend_from_slice(&1u32.to_le_bytes());
    let slot_pos = buf.len();
    buf.extend_from_slice(&0u32.to_le_bytes());

    let (col_pos, col_slots) = write_table(&mut buf, 2, &[(0, &[0u8; 4]), (1, &[0u8; 4])]);
    align(&mut buf, 4);
    let name_pos = buf.len();
    buf.extend_from_slice(&(col_name.len() as u32).to_le_bytes());
    buf.extend_from_slice(col_name.as_bytes());
    buf.push(0);
    let (arr_pos, _) = write_table(
        &mut buf,
        4,
        &[
            (0, &[4u8]),
            (2, &8i64.to_le_bytes()),
            (3, &num_rows.to_le_bytes()),
        ],
    );

    let rel_name = (name_pos - col_slots[0].unwrap()) as u32;
    buf[col_slots[0].unwrap()..col_slots[0].unwrap() + 4].copy_from_slice(&rel_name.to_le_bytes());
    let rel_arr = (arr_pos - col_slots[1].unwrap()) as u32;
    buf[col_slots[1].unwrap()..col_slots[1].unwrap() + 4].copy_from_slice(&rel_arr.to_le_bytes());
    let rel_col = (col_pos - slot_pos) as u32;
    buf[slot_pos..slot_pos + 4].copy_from_slice(&rel_col.to_le_bytes());
    let rel_vec = (vec_pos - tbl_slots[2].unwrap()) as u32;
    buf[tbl_slots[2].unwrap()..tbl_slots[2].unwrap() + 4].copy_from_slice(&rel_vec.to_le_bytes());
    buf[0..4].copy_from_slice(&(tbl_pos as u32).to_le_bytes());
    align(&mut buf, 8);

    let mut out = Vec::new();
    out.extend_from_slice(b"FEA1");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&buf);
    out.extend_from_slice(&(buf.len() as u32).to_le_bytes());
    out.extend_from_slice(b"FEA1");
    out
}

/// Builds a minimal valid Feather v1 (`FEA1`) fixture with `num_rows` and one INT64 `id` column.
///
/// Accepts `num_rows`. Returns complete Feather v1 bytes. Cannot fail.
fn build_minimal_feather_v1(num_rows: i64) -> Vec<u8> {
    build_minimal_feather_v1_with_col(num_rows, "id")
}

/// Runs the `glassbox` CLI binary with the provided arguments and optional stdin bytes.
///
/// Accepts `args` slice and optional `stdin_data`. Returns `(exit_code, stdout, stderr)`.
/// Panics if spawning or reading process output fails.
fn run_glassbox(args: &[&str], stdin_data: Option<&str>) -> (i32, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_glassbox"));
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("glassbox binary spawned");
    if let Some(input) = stdin_data {
        child
            .stdin
            .as_mut()
            .expect("stdin piped")
            .write_all(input.as_bytes())
            .expect("stdin written");
    }
    let out = child.wait_with_output().expect("glassbox exited");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Verifies `glassbox inspect` across `--json`, `--markdown`, `--text`, `--verbose`,
/// `--no-companions`, `--output-dir`, and disallowed extraction-flag rejection (`V-MAI-08`).
///
/// Accepts no parameters. Panics if output modes, `sources` verbose gating, `--no-companions`
/// isolation, saved artifacts, or exit codes diverge from contract.
#[test]
fn cli_inspect_modes_verbose_no_companions_and_output_dir() {
    let dir = scratch_dir("modes");
    let gguf = write_file(&dir, "qwen3.gguf", &build_minimal_gguf("qwen3"));

    // 1. JSON default (sources omitted) vs --verbose (sources present).
    let (code, stdout, stderr) = run_glassbox(&["inspect", gguf.to_str().unwrap()], None);
    assert_eq!(code, 0, "stderr: {stderr}");
    let quiet: Value = serde_json::from_str(&stdout).expect("valid v3 json");
    assert_eq!(quiet["schema_version"], 3);
    assert_eq!(quiet["format"]["type"], "ai_models");
    assert_eq!(quiet["structure"]["model"]["format"], "gguf");
    assert_eq!(quiet["structure"]["model"]["architecture"], "qwen3");
    assert_eq!(quiet["structure"]["model"]["task"], "text_generation");
    assert_eq!(quiet["structure"]["model"]["quantization"], "Q4_K_M");
    assert!(quiet["structure"]["model"].get("sources").is_none());

    let (code, stdout, _) = run_glassbox(&["inspect", "--verbose", gguf.to_str().unwrap()], None);
    assert_eq!(code, 0);
    let verbose: Value = serde_json::from_str(&stdout).expect("valid verbose v3 json");
    assert_eq!(
        verbose["structure"]["model"]["sources"]["architecture"],
        "binary_header"
    );

    // 2. Markdown & Text summaries honor verbose for Sources.
    let (code, md_q, _) = run_glassbox(
        &["inspect", "--format", "markdown", gguf.to_str().unwrap()],
        None,
    );
    assert_eq!(code, 0);
    assert!(md_q.contains("## Model\n\n"));
    assert!(md_q.contains("- Architecture: qwen3\n"));
    assert!(!md_q.contains("Sources:"));

    let (code, md_v, _) = run_glassbox(
        &[
            "inspect",
            "--format",
            "markdown",
            "--verbose",
            gguf.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code, 0);
    assert!(md_v.contains("- Sources:"));

    let (code, txt_q, _) = run_glassbox(
        &["inspect", "--format", "text", gguf.to_str().unwrap()],
        None,
    );
    assert_eq!(code, 0);
    assert!(txt_q.contains("\nModel:\n"));
    assert!(!txt_q.contains("Sources:"));

    // 3. `--output-dir` writes private v3 JSON + Markdown summary containing `## Model`.
    let out_dir = dir.join("artifacts");
    let (code, stdout, stderr) = run_glassbox(
        &[
            "inspect",
            "--output-dir",
            out_dir.to_str().unwrap(),
            gguf.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code, 0, "stderr: {stderr}");
    let out_json: Value = serde_json::from_str(&stdout).unwrap();
    let artifacts = out_json["artifacts"].as_array().expect("artifacts emitted");
    let md_artifact = artifacts
        .iter()
        .find(|a| a["kind"] == "metadata_summary")
        .expect("summary artifact written");
    let saved_md = fs::read_to_string(md_artifact["path"].as_str().unwrap()).unwrap();
    assert!(saved_md.contains("## Model\n\n"));
    assert!(saved_md.contains("- Quantization: Q4_K_M\n"));

    // 4. `--no-companions` suppresses sibling config/README reads on Safetensors.
    let st_dir = dir.join("st_model");
    let st_path = write_file(
        &st_dir,
        "model.safetensors",
        &build_safetensors(
            r#"{"w":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#,
            32,
        ),
    );
    write_file(
        &st_dir,
        "config.json",
        br#"{"model_type":"gemma3","architectures":["Gemma3ForCausalLM"],"vocab_size":262144}"#,
    );
    let (code, with_c, _) = run_glassbox(&["inspect", st_path.to_str().unwrap()], None);
    assert_eq!(code, 0);
    let with_c: Value = serde_json::from_str(&with_c).unwrap();
    assert_eq!(with_c["structure"]["model"]["architecture"], "gemma3");
    assert_eq!(with_c["structure"]["model"]["vocab_size"], 262_144);

    let (code, no_c, _) = run_glassbox(
        &["inspect", "--no-companions", st_path.to_str().unwrap()],
        None,
    );
    assert_eq!(code, 0);
    let no_c: Value = serde_json::from_str(&no_c).unwrap();
    assert!(no_c["structure"]["model"].get("architecture").is_none());
    assert!(no_c["structure"]["model"].get("companion_files").is_none());

    // 5. Extraction-only flags on `inspect` are still rejected with exit 64.
    let (code, _, stderr) = run_glassbox(&["inspect", "--identify", gguf.to_str().unwrap()], None);
    assert_eq!(code, 64);
    assert!(stderr.contains("content extraction"));

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies `--batch` and local Hugging Face directory inventory (including 1-hop model leaf
/// symlinks, 2-hop Xet symlink rejection, `--no-companions`, and shared cache) plus `extract`
/// exiting `2` (`unsupported`) on valid models/Arrow and `1` (`failed`) on malformed inputs
/// (`V-MAI-01`, `V-MAI-02`, `V-MAI-05`, `V-MAI-07`, `V-MAI-08`).
///
/// Accepts no parameters. Panics if batch ordering, HF inventory symlink rules, ONNX missing
/// sidecar exit code, or extract exit codes diverge from contract.
#[test]
fn cli_batch_hf_directory_inventory_and_extract_exit_codes() {
    let dir = scratch_dir("batch-inv-extract");

    // Local HF cache layout: models--org--demo/snapshots/rev1/...
    let repo = dir.join("models--org--demo");
    let blobs = repo.join("blobs");
    let snap = repo.join("snapshots").join("rev1");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snap).unwrap();

    let s1 = build_safetensors(
        r#"{"a.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#,
        32,
    );
    let s2 = build_safetensors(
        r#"{"b.weight":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#,
        32,
    );
    write_file(&blobs, "blob_1", &s1);
    write_file(&blobs, "blob_2", &s2);
    write_file(
        &blobs,
        "blob_cfg",
        br#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936}"#,
    );
    write_file(
        &blobs,
        "blob_idx",
        br#"{"metadata":{"total_size":64},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.weight":"model-00002-of-00002.safetensors"}}"#,
    );

    let leaf1 = snap.join("model-00001-of-00002.safetensors");
    let leaf2 = snap.join("model-00002-of-00002.safetensors");
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink("../../blobs/blob_1", &leaf1).unwrap();
        symlink("../../blobs/blob_2", &leaf2).unwrap();
        symlink("../../blobs/blob_cfg", snap.join("config.json")).unwrap();
        symlink(
            "../../blobs/blob_idx",
            snap.join("model.safetensors.index.json"),
        )
        .unwrap();

        // Add a 2-hop Xet external symlink and a non-regular directory blob symlink; BOTH MUST be
        // skipped with `symlink_skipped` (never conflated into `cloud_placeholder_skipped`).
        let xet = dir.join("xet");
        fs::create_dir_all(&xet).unwrap();
        write_file(&xet, "remote_blob", &s1);
        symlink("../../xet/remote_blob", blobs.join("xet_blob")).unwrap();
        symlink("../../blobs/xet_blob", snap.join("xet_escape.safetensors")).unwrap();
        fs::create_dir_all(blobs.join("dir_blob")).unwrap();
        symlink("../../blobs/dir_blob", snap.join("dir_escape.gguf")).unwrap();
    }
    #[cfg(not(unix))]
    {
        fs::write(&leaf1, &s1).unwrap();
        fs::write(&leaf2, &s2).unwrap();
        fs::write(
            snap.join("config.json"),
            br#"{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"],"vocab_size":151936}"#,
        )
        .unwrap();
        fs::write(
            snap.join("model.safetensors.index.json"),
            br#"{"metadata":{"total_size":64},"weight_map":{"a.weight":"model-00001-of-00002.safetensors","b.weight":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
    }

    // 1. Directory inventory over HF snapshot directory (Linux/macOS).
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let (code, stdout, stderr) =
            run_glassbox(&["inspect", "--jobs", "2", snap.to_str().unwrap()], None);
        // Partial (exit 2) because config.json, index.json, and xet_escape.safetensors are
        // non-model/2-hop symlinks emitted as `symlink_skipped` while both 1-hop shards succeed!
        assert_eq!(code, 2, "stderr: {stderr}\nstdout: {stdout}");
        let records: Vec<Value> = stdout
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid jsonl"))
            .collect();
        let shard1_rec = records
            .iter()
            .find(|r| r["path"] == leaf1.to_str().unwrap())
            .expect("shard1 inspected via 1-hop HF symlink");
        assert_eq!(shard1_rec["status"], "complete");
        assert_eq!(shard1_rec["report"]["format"]["type"], "ai_models");
        assert_eq!(
            shard1_rec["report"]["structure"]["model"]["architecture"],
            "qwen3"
        );
        assert_eq!(
            shard1_rec["report"]["structure"]["model"]["shard"]["complete"],
            true
        );
        assert_eq!(
            shard1_rec["report"]["structure"]["model"]["huggingface_repo"],
            "https://huggingface.co/org/demo"
        );
        let xet_rec = records
            .iter()
            .find(|r| {
                r["path"]
                    .as_str()
                    .is_some_and(|p| p.ends_with("xet_escape.safetensors"))
            })
            .expect("2-hop Xet symlink emitted");
        assert_eq!(xet_rec["error"]["code"], "symlink_skipped");
        let dir_rec = records
            .iter()
            .find(|r| {
                r["path"]
                    .as_str()
                    .is_some_and(|p| p.ends_with("dir_escape.gguf"))
            })
            .expect("directory-blob symlink emitted");
        assert_eq!(dir_rec["error"]["code"], "symlink_skipped");

        // Directory inventory with `--no-companions`: shard1 still inspects, companions omitted!
        let (code_nc, stdout_nc, _) = run_glassbox(
            &[
                "inspect",
                "--no-companions",
                "--jobs",
                "2",
                snap.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(code_nc, 2);
        let nc_records: Vec<Value> = stdout_nc
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let nc_s1 = nc_records
            .iter()
            .find(|r| r["path"] == leaf1.to_str().unwrap())
            .unwrap();
        assert!(
            nc_s1["report"]["structure"]["model"]
                .get("companion_files")
                .is_none()
        );
        assert_eq!(
            nc_s1["report"]["structure"]["model"]["shard"]["complete"],
            false
        );
    }

    // 2. `--batch --jobs 2` across both shards + a Feather v1 file.
    let feather = write_file(&dir, "data.feather", &build_minimal_feather_v1(42));
    let batch_input = format!(
        "{{\"id\":\"s1\",\"path\":{}}}\n{{\"id\":\"s2\",\"path\":{}}}\n{{\"id\":\"f1\",\"path\":{}}}\n",
        serde_json::to_string(leaf1.to_str().unwrap()).unwrap(),
        serde_json::to_string(leaf2.to_str().unwrap()).unwrap(),
        serde_json::to_string(feather.to_str().unwrap()).unwrap(),
    );
    let (code, stdout, stderr) =
        run_glassbox(&["inspect", "--batch", "--jobs", "2"], Some(&batch_input));
    assert_eq!(code, 0, "stderr: {stderr}\nstdout: {stdout}");
    let batch_lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(batch_lines.len(), 3);
    assert_eq!(batch_lines[0]["id"], "s1");
    assert_eq!(batch_lines[0]["report"]["format"]["type"], "ai_models");
    assert_eq!(batch_lines[1]["id"], "s2");
    assert_eq!(
        batch_lines[1]["report"]["structure"]["model"]["shard"]["index"],
        2
    );
    assert_eq!(batch_lines[2]["id"], "f1");
    assert_eq!(batch_lines[2]["report"]["format"]["type"], "tabular_data");
    assert_eq!(batch_lines[2]["report"]["structure"]["counts"]["rows"], 42);

    // 3. ONNX missing `.onnx_data` exits 2 (`status: "partial"`).
    let onnx_missing = write_file(
        &dir,
        "missing_ext.onnx",
        &build_minimal_onnx(Some("absent.onnx_data")),
    );
    let (code, stdout, _) = run_glassbox(&["inspect", onnx_missing.to_str().unwrap()], None);
    assert_eq!(code, 2);
    let om_json: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(om_json["status"], "partial");
    assert!(
        om_json["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "model_external_weights_missing")
    );

    // 4. `glassbox extract` exits 2 (`status = unsupported`) on valid models & Feather, and 1 on corrupt.
    let valid_onnx = write_file(&dir, "valid.onnx", &build_minimal_onnx(None));
    let valid_gguf = write_file(&dir, "valid.gguf", &build_minimal_gguf("llama"));
    for target in [&valid_gguf, &leaf1, &valid_onnx, &feather] {
        let (code, stdout, stderr) = run_glassbox(&["extract", target.to_str().unwrap()], None);
        assert_eq!(
            code,
            2,
            "expected exit 2 for extract on {}: stderr={stderr}\nstdout={stdout}",
            target.display()
        );
        let ext_json: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(ext_json["status"], "unsupported");
        assert_eq!(ext_json["content"]["units"], serde_json::json!([]));
        assert_eq!(
            ext_json["metadata"]["readiness"]["extractable"],
            "identification_only"
        );
    }

    let corrupt_onnx = write_file(&dir, "broken.onnx", &[0x08, 0x0A]);
    let (code, stdout, _) = run_glassbox(&["extract", corrupt_onnx.to_str().unwrap()], None);
    assert_eq!(code, 1);
    let broken_json: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(broken_json["status"], "failed");

    let _ = fs::remove_dir_all(&dir);
}

/// Verifies `glassbox inspect` escapes hostile Markdown links, HTML tags, and embedded newlines
/// in Feather column names and filenames across `--format markdown`, `--format text`, and
/// `--output-dir` saved Markdown summary artifacts.
///
/// Accepts no parameters. Panics if unescaped headings, raw Markdown links, or HTML tags appear
/// in stdout or persisted `.md` summary files.
#[test]
fn cli_inspect_escapes_hostile_markdown_and_text_across_stdout_and_output_dir() {
    let dir = scratch_dir("cli-escape");
    let out_dir = dir.join("saved-artifacts");
    let hostile_col = "col\n## Injected [evil](https://evil.test) <script>alert(1)</script>";
    let hostile_feather = write_file(
        &dir,
        "hostile_[link](https://bad.test)_<svg>.feather",
        &build_minimal_feather_v1_with_col(7, hostile_col),
    );

    // 1. `--format markdown` stdout
    let (code_md, md_out, md_err) = run_glassbox(
        &[
            "inspect",
            "--format",
            "markdown",
            "--verbose",
            hostile_feather.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_md, 0, "stderr: {md_err}");
    assert!(!md_out.contains("\n## Injected"));
    assert!(!md_out.contains("[evil](https://evil.test)"));
    assert!(!md_out.contains("<script>"));
    assert!(!md_out.contains("[link](https://bad.test)"));
    assert!(!md_out.contains("<svg>"));
    assert!(md_out.contains(r"\[evil\]\(https://evil.test\)"));
    assert!(md_out.contains(r"\<script\>"));

    // 2. `--format text` stdout
    let (code_txt, txt_out, txt_err) = run_glassbox(
        &[
            "inspect",
            "--format",
            "text",
            hostile_feather.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_txt, 0, "stderr: {txt_err}");
    assert!(!txt_out.contains("\n## Injected"));

    // 3. `--output-dir` saved `.md` summary artifact preserves full Markdown escaping
    let (code_save, _json_out, save_err) = run_glassbox(
        &[
            "inspect",
            "--output-dir",
            out_dir.to_str().unwrap(),
            hostile_feather.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code_save, 0, "stderr: {save_err}");
    let md_files: Vec<PathBuf> = fs::read_dir(&out_dir)
        .expect("read output dir")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("md"))
        .collect();
    assert_eq!(md_files.len(), 1, "expected 1 saved markdown summary file");
    let saved_md = fs::read_to_string(&md_files[0]).expect("read saved summary markdown");
    assert!(!saved_md.contains("\n## Injected"));
    assert!(!saved_md.contains("[evil](https://evil.test)"));
    assert!(!saved_md.contains("<script>"));
    assert!(!saved_md.contains("[link](https://bad.test)"));
    assert!(saved_md.contains(r"\[evil\]\(https://evil.test\)"));
    assert!(saved_md.contains(r"\<script\>"));

    let _ = fs::remove_dir_all(&dir);
}
