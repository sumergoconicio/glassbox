#!/usr/bin/env python3
"""Module: Glassbox downstream automation.
File: ci.py.
Responsibility: Run scoped formatting, native checks, smoke, and workflow validation.

Downstream CI commands. Requires Python 3.11+, Git, and the native build tools.

Run from the repository root. Checks write only Cargo output and isolated
fixtures under extensionalities/target. No upstream tests or formatters run.
Command failures propagate; missing diff objects conservatively enable checks.
The workflows command additionally requires Go 1.24+ and network access.
"""

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "extensionalities/Cargo.toml"
FORBIDDEN_WASM_NATIVE_DEPS = (
    "libtesseract-dev",
    "libleptonica-dev",
    "tesseract-ocr-eng",
    "poppler-utils",
    "pdfium",
)


def relevant(path):
    """Determine whether a changed repository path requires downstream CI checks.

    Accepts path (str): repository-relative POSIX path reported by Git diff.
    Returns bool: True when the path affects downstream Rust crates, pinned
    vendored libraries or their upstream receipt, fixtures, automation scripts,
    Cargo or toolchain configuration, or Glassbox workflows; False for
    documentation-only or unrelated files.
    Raises AttributeError or TypeError if path is not a str.
    """
    return (
        path.startswith((
            "extensionalities/crates/",
            "extensionalities/fixtures/",
            "extensionalities/scripts/",
            "extensionalities/.cargo/",
            "firecrawl/",
            "crates/",
            ".cargo/",
        ))
        or path in {
            "extensionalities/Cargo.toml",
            "extensionalities/Cargo.lock",
            "extensionalities/UPSTREAM.json",
            "Cargo.toml",
            "Cargo.lock",
        }
        or path.startswith("rust-toolchain")
        or path.startswith(".github/workflows/glassbox-")
    )


def upstream_sync_path(path):
    """Report whether a changed path belongs strictly to automated upstream mirror outputs.

    Accepts path (str): repository-relative POSIX path reported by Git diff.
    Returns bool: True for upstream LiteParse paths, vendored firecrawl/anydoc/ files,
    and extensionalities/UPSTREAM.json; False for all downstream-owned crates, scripts,
    manifests, docs, workflows, and protected config files.
    Raises AttributeError or TypeError if path is not a str.
    """
    if path == "extensionalities/UPSTREAM.json" or path.startswith("firecrawl/anydoc/"):
        return True
    protected_roots = (
        "extensionalities",
        "firecrawl",
        ".github/workflows",
        ".github/README.md",
        ".cargo/config.toml",
    )
    return not any(
        path == root or path.startswith(root + "/")
        for root in protected_roots
    )


def changed_paths(root, base, head):
    """Return the list of changed POSIX paths between base and head, or None if unreadable.

    Accepts root (Path), base (str | None), and head (str | None).
    Returns list[str] | None: changed paths when git diff succeeds, or None when inputs
    are missing, all-zero, or git diff exits non-zero.
    Raises subprocess.TimeoutExpired if git diff exceeds 30 seconds.
    """
    if not base or not head or set(base) == {"0"}:
        return None
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "-z", base, head, "--"],
        capture_output=True,
        timeout=30,
    )
    if result.returncode:
        return None
    return [os.fsdecode(p) for p in result.stdout.split(b"\0") if p]


def needs_checks(
    root,
    base,
    head,
    force=False,
    *,
    event_name="",
    head_branch="",
    head_repo="",
    base_repo="",
):
    """Decide whether downstream CI checks must run for a Git diff and event context.

    Accepts root (Path), base (str | None), head (str | None), force (bool), and optional
    GitHub event metadata (event_name, head_branch, head_repo, base_repo).
    Returns bool: False for same-repo automation/upstream-sync/* PRs whose diff touches
    only upstream-owned mirror paths or when no relevant downstream paths changed; True
    when forced, when the diff cannot be read, or when relevant paths changed.
    Raises subprocess.TimeoutExpired if git diff exceeds 30 seconds.
    """
    if force:
        return True
    paths = changed_paths(root, base, head)
    if paths is None:
        return True
    if (
        event_name == "pull_request"
        and base_repo
        and head_repo == base_repo
        and head_branch.startswith("automation/upstream-sync/")
        and all(upstream_sync_path(p) for p in paths)
    ):
        return False
    return any(relevant(p) for p in paths)


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def _split_workflow_jobs(workflow_text):
    """Split top-level job blocks under `jobs:` in a GitHub Actions workflow YAML file.

    Accepts workflow_text (str): full YAML text of a workflow file.
    Returns dict[str, str]: mapping from job ID to the raw indented block text for that job.
    Raises AssertionError if the workflow has no `jobs:` section.
    """
    lines = workflow_text.splitlines()
    jobs_start = next((idx for idx, line in enumerate(lines) if line.strip() == "jobs:"), None)
    assert jobs_start is not None, "Workflow is missing top-level jobs: section"
    jobs = {}
    current_job = None
    current_lines = []
    for line in lines[jobs_start + 1 :]:
        if line and not line.startswith(" ") and not line.startswith("#"):
            break
        match = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if match:
            if current_job is not None:
                jobs[current_job] = "\n".join(current_lines)
            current_job = match.group(1)
            current_lines = [line]
        elif current_job is not None:
            current_lines.append(line)
    if current_job is not None:
        jobs[current_job] = "\n".join(current_lines)
    return jobs


def validate_wasm_workflow_contract(workflow_text=None, lockfile_text=None):
    """Validate the mandatory Ubuntu x86-64 WASM job and aggregate gate wiring in glassbox-ci.yml.

    Accepts optional workflow_text (str) and lockfile_text (str); defaults to reading
    `.github/workflows/glassbox-ci.yml` and `extensionalities/Cargo.lock` from ROOT.
    Returns dict with locked_wasm_bindgen_version and validated gate_needs list.
    Raises AssertionError if any required job, runner, pin, verification command,
    native-dependency isolation guard, or gate propagation invariant is violated.
    """
    if workflow_text is None:
        workflow_text = (ROOT / ".github/workflows/glassbox-ci.yml").read_text(encoding="utf-8")
    if lockfile_text is None:
        lockfile_text = (ROOT / "extensionalities/Cargo.lock").read_text(encoding="utf-8")

    lock = tomllib.loads(lockfile_text)
    locked_versions = sorted({
        str(pkg["version"])
        for pkg in lock.get("package", [])
        if pkg.get("name") == "wasm-bindgen" and "version" in pkg
    })
    assert len(locked_versions) == 1, f"Expected single locked wasm-bindgen version, got {locked_versions!r}"
    locked_version = locked_versions[0]

    jobs = _split_workflow_jobs(workflow_text)
    for required_job in ("changes", "format", "workflows", "checks", "wasm", "gate"):
        assert required_job in jobs, f"Missing required job {required_job!r} in glassbox-ci.yml"

    wasm_job = jobs["wasm"]
    assert re.search(r"^\s+needs:\s*changes\s*$", wasm_job, re.MULTILINE), "wasm job must depend on changes"
    assert re.search(
        r"^\s+if:\s*needs\.changes\.outputs\.run == 'true'\s*$", wasm_job, re.MULTILINE
    ), "wasm job must be gated on needs.changes.outputs.run == 'true'"
    assert re.search(r"^\s+runs-on:\s*ubuntu-24\.04\s*$", wasm_job, re.MULTILINE), (
        "wasm job must run on ubuntu-24.04"
    )
    assert re.search(
        rf'^\s+WASM_BINDGEN_VERSION:\s*["\']?{re.escape(locked_version)}["\']?\s*$',
        wasm_job,
        re.MULTILINE,
    ), f"wasm job must pin WASM_BINDGEN_VERSION to locked {locked_version}"

    required_wasm_snippets = (
        "rustup target add wasm32-unknown-unknown",
        "~/.cargo/bin/wasm-bindgen",
        "cargo install --locked wasm-bindgen-cli --version",
        "~/.cache/ms-playwright",
        "playwright install --with-deps chromium",
        'RUSTFLAGS="-D warnings" cargo check --locked --manifest-path extensionalities/Cargo.toml '
        "-p glassbox-inspect -p glassbox-wasm --target wasm32-unknown-unknown",
        "cargo clippy --locked --manifest-path extensionalities/Cargo.toml "
        "-p glassbox-wasm --all-targets -- -D warnings",
        "cargo test --locked --manifest-path extensionalities/Cargo.toml -p glassbox-wasm",
        "python3 -B extensionalities/scripts/wasm/build.py core --run-id ci-core",
        "extensionalities/scripts/wasm/worker_smoke.py --mode core --run-id ci-core",
    )
    for snippet in required_wasm_snippets:
        assert snippet in wasm_job, f"wasm job missing required step/command: {snippet}"

    wasm_lower = wasm_job.lower()
    for forbidden in FORBIDDEN_WASM_NATIVE_DEPS:
        assert forbidden not in wasm_lower, (
            f"wasm job must not reference native PDF/OCR dependency {forbidden!r}"
        )

    gate_job = jobs["gate"]
    assert re.search(r"^\s+if:\s*always\(\)\s*$", gate_job, re.MULTILINE), "gate job must set if: always()"
    needs_match = re.search(r"^\s+needs:\s*\[([^\]]+)\]\s*$", gate_job, re.MULTILINE)
    assert needs_match is not None, "gate job must declare needs: [...]"
    gate_needs = [item.strip() for item in needs_match.group(1).split(",") if item.strip()]
    for required_need in ("changes", "format", "workflows", "checks", "wasm"):
        assert required_need in gate_needs, f"gate job needs must include {required_need!r}: {gate_needs!r}"
    assert "WASM: ${{ needs.wasm.result }}" in gate_job, "gate job must wire WASM: ${{ needs.wasm.result }}"
    assert 'os.environ["WASM"] == expected' in gate_job, (
        'gate job must assert os.environ["WASM"] == expected'
    )

    return {"locked_wasm_bindgen_version": locked_version, "gate_needs": gate_needs}


def workflows():
    """Validate downstream workflow contracts and lint all Glassbox workflows with pinned actionlint.

    Accepts no parameters and isolates Go module and build caches under extensionalities/target/workflow-lint.
    Returns None after validating the WASM/gate contract and running actionlint across
    glassbox-ci.yml, glassbox-macos-ci.yml, and glassbox-upstream-sync.yml.
    Raises AssertionError, subprocess.CalledProcessError, subprocess.TimeoutExpired, or FileNotFoundError
    if contract validation, Go, or actionlint fails.
    """
    validate_wasm_workflow_contract()
    # Pin actionlint; isolate Go's module/build caches from application sources.
    cache = ROOT / "extensionalities/target/workflow-lint"
    env = {
        **os.environ, "GOPATH": str(cache / "go"),
        "GOMODCACHE": str(cache / "modules"), "GOCACHE": str(cache / "build"),
    }
    subprocess.run(
        ["go", "run", "github.com/rhysd/actionlint/cmd/actionlint@v1.7.12",
         "-shellcheck=", "-pyflakes=",
         ".github/workflows/glassbox-ci.yml",
         ".github/workflows/glassbox-macos-ci.yml",
         ".github/workflows/glassbox-upstream-sync.yml"],
        cwd=ROOT, env=env, check=True, timeout=240,
    )


def _build_smoke_gguf():
    """Build a minimal valid little-endian GGUF v3 binary for offline calculator smoke checks.

    Accepts no parameters.
    Returns bytes containing valid GGUF v3 architectural metadata and one tiny aligned tensor.
    Raises struct.error only if fixed binary packing constants are invalid.
    """
    parts = [b"GGUF", struct.pack("<IQQ", 3, 1, 8)]

    def add_str(key, value):
        kb, vb = key.encode("utf-8"), value.encode("utf-8")
        parts.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb)

    def add_u32(key, value):
        kb = key.encode("utf-8")
        parts.append(struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, value))

    add_str("general.architecture", "llama")
    add_str("general.name", "Smoke-Llama-8B")
    add_u32("general.file_type", 15)
    add_u32("llama.block_count", 32)
    add_u32("llama.embedding_length", 4096)
    add_u32("llama.context_length", 131072)
    add_u32("llama.attention.head_count", 32)
    add_u32("llama.attention.head_count_kv", 8)

    tname = b"w"
    # Tensor header: n_dims(u32=1), ne0(u64=16), dtype(u32=0 F32), offset(u64=0).
    parts.append(struct.pack("<Q", len(tname)) + tname + struct.pack("<IQIQ", 1, 16, 0, 0))
    body = b"".join(parts)
    pad = (32 - (len(body) % 32)) % 32
    return body + (b"\x00" * (pad + 64))


def _smoke_calc(executable, target):
    """Verify offline `glassbox calc modelfit` JSON v1 and <=100-column text smoke behavior.

    Accepts executable (Path to release glassbox binary) and target (Path to Cargo target dir).
    Returns None after asserting exit 0, schema_version 1, non-empty rows, and <=100-col text
    with empty PATH and zero network calls.
    Raises subprocess errors or AssertionError on contract or exit failures.
    """
    env = {**os.environ, "PATH": ""}
    with tempfile.TemporaryDirectory(prefix="ci-calc-", dir=target) as directory:
        gguf_path = Path(directory) / "smoke-Q4_K_M.gguf"
        gguf_path.write_bytes(_build_smoke_gguf())

        json_proc = subprocess.run(
            [str(executable), "calc", "modelfit", str(gguf_path),
             "--host", "psychedervish", "--format", "json", "--offline"],
            cwd=ROOT, env=env, timeout=30, capture_output=True, check=False,
        )
        assert json_proc.returncode == 0, json_proc.stderr.decode(errors="replace")
        calc_report = json.loads(json_proc.stdout)
        assert calc_report["schema_version"] == 1, calc_report
        assert calc_report["hardware"]["profile_id"] == "psychedervish", calc_report
        assert len(calc_report["rows"]) >= 1, calc_report

        text_proc = subprocess.run(
            [str(executable), "calc", "modelfit", str(gguf_path),
             "--host", "psychedervish", "--offline"],
            cwd=ROOT, env=env, timeout=30, capture_output=True, check=False,
        )
        assert text_proc.returncode == 0, text_proc.stderr.decode(errors="replace")
        text_out = text_proc.stdout.decode("utf-8")
        assert "Model: " in text_out and "Hardware: " in text_out and "Setup: " in text_out
        for line in text_out.splitlines():
            assert len(line) <= 100, f"calc text line exceeded 100 cols ({len(line)}): {line}"


def smoke():
    """Exercise release inspect/extract behavior, bodymatter markers, batching, offline OCR, and calc modelfit.

    Accepts no parameters and resolves release binaries and symlinked target directories through CARGO_TARGET_DIR.
    Returns None after asserting schema v3 inspection, canonical native-unit extraction,
    bodymatter:v1 Markdown markers, offline OCR, and offline calc modelfit JSON/text checks.
    Raises subprocess errors or AssertionError for contract, alias, or exit failures.
    """
    target = Path(os.environ.get("CARGO_TARGET_DIR") or (ROOT / "extensionalities/target"))
    if not target.is_absolute():
        target = ROOT / target
    target = target.resolve()
    fixture = ROOT / "extensionalities/fixtures/hello.txt"
    pdf_fixture = ROOT / "extensionalities/fixtures/native.pdf"
    reports = []
    for name in ("glassbox", "litx"):
        executable = target / "release" / name
        for command in ("inspect", "extract"):
            output = subprocess.check_output(
                [str(executable), command, str(fixture)], cwd=ROOT, timeout=30
            )
            report = json.loads(output)
            if command == "inspect":
                assert report["schema_version"] == 3 and report["kind"] == "inspect"
                assert report["status"] == "complete"
                for block in ("file", "format", "description", "structure", "readiness"):
                    assert block in report, report
                assert "diagnostics" not in report, report
                assert "provenance" not in report, report
                assert "text" not in report and "errors" not in report
            else:
                assert report["schema_version"] == 3 and report["kind"] == "extract"
                assert report["status"] == "complete"
                assert report["metadata"]["schema_version"] == 3
                assert report["metadata"]["kind"] == "inspect"
                assert report["metadata"]["status"] == "complete"
                assert "diagnostics" not in report, report
                content = "\n".join(
                    unit.get("text") or "" for unit in report["content"]["units"]
                )
                assert content.strip() == fixture.read_text().strip()
            reports.append(report)
        output = subprocess.check_output(
            [str(executable), "inspect", "--batch"],
            input=json.dumps({"id": "smoke", "path": str(fixture)}).encode() + b"\n",
            cwd=ROOT,
            timeout=30,
        )
        response = json.loads(output)
        assert response["id"] == "smoke"
        assert response["report"]["schema_version"] == 3
        assert response["report"]["kind"] == "inspect"
        assert response["report"]["status"] == "complete"
        assert "text" not in response["report"]
    assert reports[0] == reports[2] and reports[1] == reports[3]
    markdown_output = subprocess.check_output(
        [str(target / "release/glassbox"), "extract", "--pages", "1-1",
         "--format", "markdown", str(pdf_fixture)],
        cwd=ROOT,
        timeout=30,
    ).decode()
    assert '<!-- bodymatter:v1 <page number="1"' in markdown_output, markdown_output
    assert "# Glassbox extraction" not in markdown_output, markdown_output
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="ci-ocr-", dir=target
    ) as directory:
        # Pure-Rust extract needs no OCR models and must never download or create tessdata.
        missing_tessdata = Path(directory) / "missing"
        env = {**os.environ, "TESSDATA_PREFIX": str(missing_tessdata)}
        completed = subprocess.run(
            [str(target / "release/glassbox"), "extract",
             str(pdf_fixture)],
            cwd=ROOT, env=env, timeout=30, capture_output=True, check=False,
        )
        assert completed.returncode == 2, completed.stderr
        assert not missing_tessdata.exists(), "extract must not create or download tessdata"
        report = json.loads(completed.stdout)
        assert report["schema_version"] == 3 and report["kind"] == "extract"
        assert report["status"] == "partial" and report["completeness"] == "partial"
        assert any(item["code"] == "needs_ocr"
                   for item in report["diagnostics"]), report
        assert report["page_count"] == 2, report
        assert report["pages_needing_ocr"] == [2], report
        assert completed.stderr == b"", completed.stderr
        assert "Native PDF evidence" in report["content"]["units"][0]["text"]
    _smoke_calc(target / "release/glassbox", target)
    print("PASS: metadata inspection, canonical extraction, bodymatter markers, batching, offline pure-Rust PDF extract, and offline calc modelfit")


def main():
    """Dispatch one scoped downstream automation command.

    Accepts no parameters and reads the command name from process arguments.
    Returns None after the selected command succeeds.
    Raises SystemExit for invalid arguments and propagates failed checks, missing tools, and timeouts.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("changes", "format", "check", "smoke", "workflows"),
    )
    args = parser.parse_args()
    if args.command == "changes":
        required = needs_checks(
            ROOT,
            os.environ.get("BASE_SHA"),
            os.environ.get("HEAD_SHA"),
            os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch",
            event_name=os.environ.get("GITHUB_EVENT_NAME", ""),
            head_branch=os.environ.get("HEAD_BRANCH", ""),
            head_repo=os.environ.get("HEAD_REPO", ""),
            base_repo=os.environ.get("BASE_REPO", ""),
        )
        value = str(required).lower()
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as stream:
                stream.write(f"run={value}\n")
        print(f"Downstream checks required: {value}")
    elif args.command == "format":
        # --all also follows local path dependencies; name only our packages.
        run(
            "cargo", "fmt", "--manifest-path", MANIFEST,
            "-p", "glassbox-cli", "-p", "glassbox-inspect",
            "-p", "glassbox-calc", "-p", "glassbox-wasm", "--check",
        )
    elif args.command == "workflows":
        workflows()
    elif args.command == "check":
        run("python3", "-B", "extensionalities/scripts/sync_anydoc.py", "--check")
        run(
            "python3", "-B", "-m", "unittest",
            "extensionalities/scripts/tests/test_automation.py",
            "extensionalities/scripts/tests/test_inspect_extract_outputs_driver.py",
            "extensionalities/scripts/tests/test_sync_anydoc.py",
            "-v",
        )
        run(
            "python3", "-B", "-m", "unittest", "discover", "-s",
            "extensionalities/scripts/tests", "-p", "test_install_helpers*.py", "-v",
        )
        run("cargo", "clippy", "--locked", "--manifest-path", MANIFEST,
            "--workspace", "--all-targets", "--no-deps", "--", "-D", "warnings")
        run("cargo", "test", "--locked", "--manifest-path", MANIFEST, "--workspace")
        run("cargo", "build", "--locked", "--release", "--manifest-path", MANIFEST,
            "--workspace", "--bins")
        smoke()
    else:
        smoke()


if __name__ == "__main__":
    main()
