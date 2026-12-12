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
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "extensionalities/Cargo.toml"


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


def needs_checks(root, base, head, force=False):
    if force or not base or not head or set(base) == {"0"}:
        return True
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "-z", base, head, "--"],
        capture_output=True,
        timeout=30,
    )
    if result.returncode:
        return True
    return any(relevant(os.fsdecode(p)) for p in result.stdout.split(b"\0") if p)


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def workflows():
    """Lint all downstream Glassbox GitHub Actions workflows with pinned actionlint.

    Accepts no parameters and isolates Go module and build caches under extensionalities/target/workflow-lint.
    Returns None after actionlint validates glassbox-ci.yml, glassbox-macos-ci.yml, and glassbox-upstream-sync.yml.
    Raises subprocess.CalledProcessError, subprocess.TimeoutExpired, or FileNotFoundError if Go or actionlint fails.
    """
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
        [str(target / "release/glassbox"), "extract", "--no-ocr",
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
        # An explicitly missing model must never cause a runtime download.
        env = {**os.environ, "TESSDATA_PREFIX": str(Path(directory) / "missing")}
        completed = subprocess.run(
            [str(target / "release/glassbox"), "extract", "--identify",
             str(pdf_fixture)],
            cwd=ROOT, env=env, timeout=30, capture_output=True, check=False,
        )
        assert completed.returncode == 2, completed.stderr
        report = json.loads(completed.stdout)
        assert report["schema_version"] == 3 and report["kind"] == "extract"
        assert report["status"] == "partial" and report["completeness"] == "partial"
        assert any(item["code"] == "pdf_ocr"
                   for item in report["diagnostics"])
        assert "Native PDF evidence" in report["content"]["units"][0]["text"]
    _smoke_calc(target / "release/glassbox", target)
    print("PASS: metadata inspection, canonical extraction, bodymatter markers, batching, offline OCR, and offline calc modelfit")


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
            ROOT, os.environ.get("BASE_SHA"), os.environ.get("HEAD_SHA"),
            os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            or os.environ.get("HEAD_BRANCH", "").startswith("automation/upstream-sync/"),
        )
        value = str(required).lower()
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as stream:
                stream.write(f"run={value}\n")
        print(f"Downstream checks required: {value}")
    elif args.command == "format":
        # --all also follows local path dependencies; name only our packages.
        run("cargo", "fmt", "--manifest-path", MANIFEST,
            "-p", "glassbox-cli", "-p", "glassbox-inspect", "-p", "glassbox-calc", "--check")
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
