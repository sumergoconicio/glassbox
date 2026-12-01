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
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "extensionalities/Cargo.toml"


def relevant(path):
    """Determine whether a changed repository path requires downstream CI checks.

    Accepts path (str): repository-relative POSIX path reported by Git diff.
    Returns bool: True when the path affects downstream Rust crates, fixtures,
    automation scripts, Cargo or toolchain configuration, or Glassbox workflows;
    False for documentation-only or unrelated files.
    Raises AttributeError or TypeError if path is not a str.
    """
    return (
        path.startswith((
            "extensionalities/crates/",
            "extensionalities/fixtures/",
            "extensionalities/scripts/",
            "extensionalities/.cargo/",
            "crates/",
            ".cargo/",
        ))
        or path in {
            "extensionalities/Cargo.toml",
            "extensionalities/Cargo.lock",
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
         ".github/workflows/glassbox-upstream-sync.yml"],
        cwd=ROOT, env=env, check=True, timeout=240,
    )


def smoke():
    """Exercise release inspect/extract behavior, bodymatter markers, batching, and offline OCR.

    Accepts no parameters and resolves release binaries through CARGO_TARGET_DIR.
    Returns unit after asserting schema v3 inspection, canonical native-unit extraction,
    and bodymatter:v1 Markdown markers.
    Raises subprocess errors or AssertionError for contract, alias, or exit failures.
    """
    target = Path(os.environ.get("CARGO_TARGET_DIR") or (ROOT / "extensionalities/target"))
    if not target.is_absolute():
        target = ROOT / target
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
    print("PASS: metadata inspection, canonical extraction, bodymatter markers, batching, and offline OCR")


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
            "-p", "glassbox-cli", "-p", "glassbox-inspect", "--check")
    elif args.command == "workflows":
        workflows()
    elif args.command == "check":
        run(
            "python3", "-B", "-m", "unittest",
            "extensionalities/scripts/tests/test_automation.py",
            "extensionalities/scripts/tests/test_inspect_extract_outputs_driver.py",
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
