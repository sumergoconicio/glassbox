---
title: "Automation and directory inventories"
type: "documentation"
content_type: "Runbook"
schema: "chai.metadata/v2"
id: "01M8A8KCH84ZF509VHFNJB9PZT"
tags: ["automation", "batch", "inventory", "ci", "wasm", "glassbox-wasm", "playwright", "anydoc", "modelfit", "cleanup"]
container_id: "01M8A8KCH8CGBADTAZR9N6G7K9"
---

# Automation and directory inventories

Glassbox supports three scripted flows: JSONL batch mode, directory inventory, and offline `calc modelfit` checks.
Batch mode and directory inventory stream ordered JSONL records to stdout and write diagnostics to stderr.
Both accept `--jobs N`, `--output-dir DIR`, `--full-hash`, `--verbose`, and (for `inspect`) `--no-companions`.
Unless `--no-companions` is set, both `inspect` flows share one command-scoped `DirCompanionCache` (capped at 64 directories) across workers.

## JSONL batch mode

Pass `--batch` to `glassbox inspect` or `glassbox extract`.
Send one JSON request per stdin line:

```json
{"id": "lease-1", "path": "/data/contracts/lease.pdf"}
```

`id` is optional and may be null or duplicated; `path` must be a string.
One response line follows each request in request order, carrying a one-based `sequence`:

```json
{"id": "lease-1", "path": "/data/contracts/lease.pdf", "status": "complete", "report": {"schema_version": 3, "kind": "inspect"}, "sequence": 1}
```

The `report` object above is abbreviated; a real response carries the full schema v3 report.
In `extract --batch`, `--no-markers` also applies to saved `.md` artifacts under `--output-dir`.
Without `--output-dir`, `extract --batch` keeps stderr clean for OCR-needed PDFs (consumers read `report.pages_needing_ocr`).
With `--output-dir`, Glassbox emits `OCR needed on PDF pages <ordinals> of <total>. Use glassbox parse or external OCR.` to stderr in output order for each affected PDF.
Cancelled requests carry an `error` object instead of `report`:

```json
{"id": "lease-2", "path": "/data/contracts/lease.pdf", "status": "cancelled", "cancelled": true, "error": {"stage": "cancellation", "code": "request_not_started", "message": "batch cancelled before this request started"}, "sequence": 2}
```

File-reader failures return a failed v3 report with diagnostics.
Malformed lines return an invalid response:

```json
{"id": null, "status": "invalid", "error": {"stage": "batch", "message": "request requires a string path"}, "sequence": 3}
```

An invalid line keeps your `id` when valid JSON parsed; unparseable lines return `id: null`.
Invalid lines never stop later valid requests.
Lines exceeding 65,536 bytes are rejected as invalid and drained.
Batch mode rejects `--pretty`, `--format`, and `--thumbnail` with exit 64.

## Directory inventory

Pass a directory path to `glassbox inspect` to inventory its regular files:

```sh
"$GLASSBOX" inspect /data/archive
```

By default, this inspects immediate regular files only.
Add `--recursive` to descend into real subdirectories on the same mount.
Add `--full-hash` to stream full SHA-256 above 128 MiB, or `--verbose` for provenance and `structure.model.sources`.
Pass `--no-companions` to skip sibling companion reads for AI models.
Output is ordered JSONL using the same envelope as batch mode, with the admission number as `id`:

```json
{"id": 1, "path": "/data/archive/notes.txt", "status": "complete", "report": {"schema_version": 3, "kind": "inspect"}, "sequence": 1}
```

The `report` object above is abbreviated.
Directory inspection rejects `--pretty`, `--thumbnail`, and non-JSON `--format` with exit 64.

Safety rules enforced by traversal and explicit file paths:

- Explicit single-file and `--batch` inspection rejects disallowed symbolic links with `input_symlink_rejected`.
- For explicit model paths, one narrow exception admits a repo-local Hugging Face snapshot leaf (`models--<org>--<repo>/snapshots/<rev>/<model>` for `.safetensors`, `.gguf`, or `.onnx`).
- That one-hop link must target a same-device (`st_dev`) regular file at verbatim `../../blobs/<blob>`. Glassbox preserves the logical snapshot path and rechecks the link binding after reading.
- Directory inventory rejects other symbolic links with partial `symlink_skipped` records.
- For directory inventory only, Linux also checks descriptor `mnt_id` alongside `st_dev` on admitted Hugging Face leaves.
- Both modes reject two-hop Xet links, chained symlinks, non-model leaves, and escaping targets (`input_symlink_rejected` or `symlink_skipped`).
- Explicit inspection rejects cross-device blobs with `input_symlink_rejected`, while directory inventory skips them with `cross_mount_skipped`.
- Every admitted file reuses one pinned read-only descriptor across hashing, detection, and structural parsing without reopening by pathname.
- Directory inventory keeps every entry on the root mount; cross-mount and bind-mount entries emit partial `cross_mount_skipped` records.
- Unknown mount identity fails closed as a failed record.
- Directory inventory rejects network, FUSE (including `fuse.sshfs`), and unknown filesystem roots before traversal with `non_local_root_rejected`. Explicit single regular-file inspection still works on SSHFS mounts.
- On macOS, Glassbox holds `NoMaterializeGuard` (`IOPOL_MATERIALIZE_DATALESS_FILES_OFF`) across explicit single-file, `--batch`, direct library, and directory inspection.
- Pre-open `SF_DATALESS` checks use `fstatat(..., AT_SYMLINK_NOFOLLOW)` without opening leaves. Post-open checks read `st_flags` from the opened descriptor (`is_dataless_descriptor`), preventing cloud-evicted model and companion hydration.
- Directory inventory classifies rejected Hugging Face leaves distinctly as `cloud_placeholder_skipped`, `cross_mount_skipped`, or `symlink_skipped`.
- Non-regular, non-link entries are skipped without records; subdirectories require `--recursive`.
- Non-UTF-8 paths emit a failed diagnostic record instead of a report.
- Linux and macOS support directory inventory and private artifact publication. Other platforms report these operations as unsupported.
- `--output-dir` must sit outside the scanned directory.

A skipped link or mount makes the aggregate exit 2 (`partial`).
A failed record makes the aggregate exit 1 (`failed`).
Traversal checks anchored file identity against inspection; a mismatch withholds any digest or fingerprint and downgrades the report.

## Save artifacts

Both modes accept `--output-dir DIR`.
Inspection saves a content-free Markdown summary (`.md`) and a schema v3 JSON report (`.json`) per file.
Extraction saves Markdown content (`.md`, honoring `--no-markers`) and a schema v3 JSON report (`.json`) per file.

Artifact stems combine a sanitized source basename, a six-digit sequence, and a hash token:

- `<12-char sha256 prefix>` when a consistent full `file.sha256` was computed.
- `fp-<12-char fingerprint prefix>` when a consistent sampled `file.fingerprint` was computed.
- `unhashed` when hashing failed, was unavailable, or detected a source change.

Files publish atomically with mode `0600` into a `0700` directory.
Output directories reject symbolic-link components; on macOS, depth-0 root-owned OS aliases (`/var -> private/var` and `/tmp -> private/tmp`) step atomically through `/private/<name>` with `O_NOFOLLOW`, while all deeper or non-OS symlinks remain rejected.
Existing files are never overwritten; collisions preserve old bytes and fail that record.

## Concurrency and backpressure

`--jobs N` defaults to 1 and accepts 1 to 32.
`N` is one shared concurrency budget across concurrent file work (`extract` runs in pure Rust with zero OCR work).
Admission waits when `N` requests are unfinished.
Responses print in request order using a bounded reorder buffer of 4 MiB per job.
The current head result always writes immediately, regardless of size.

`SIGINT` stops new admissions.
In-flight work finishes cleanly, unstarted requests emit `cancelled` records, and the process exits 1.
A closed stdout exits 1 without panicking.

## Exit codes

| Condition | Exit code |
| --- | ---: |
| Any invalid request or invocation | 64 |
| Any failed file operation or cancellation | 1 |
| Any partial or unsupported report, nothing failed | 2 |
| Everything complete | 0 |

Severity precedence is `64 > 1 > 2 > 0`.
Records print to stdout; diagnostics print to stderr.

## Offline and CI model-fit checks (`calc modelfit`)

Run `glassbox calc modelfit` in CI or air-gapped scripts to gate model memory fit deterministically.
Pass `--offline`, `--host <PROFILE>`, and `--format json` so checks never touch the network or depend on runner hardware:

```sh
"$GLASSBOX" calc modelfit /models/qwen2.5-32b \
  --offline \
  --host psychedervish \
  --ctx 32k \
  --chats 1 \
  --format json > modelfit.json
```

Automation flags and registries:

- `--offline`: Disables all network access and skips Tokio runtime startup. Fails with exit 1 on remote Hugging Face targets.
- `--format json`: Emits one deterministic `ProjectionReport` (`schema_version: 1`) JSON object to stdout (`--verbose` does not alter JSON output). Update strict typed `v1` decoders before upgrading from initial Milestone 1 builds. See [Reports](reports.md#projectionreport-json-schema_version-1) for compatibility rules on strict `v1` readers.
- `--host <HOST>`: Selects a reproducible declarative profile instead of probing the CI runner.
- `--profile-file <PATH>`: Overrides embedded `hardware_profiles.json` with a custom `schema_version: 1` UTF-8 JSON file (max 4 MiB).

### Origin-restricted Hugging Face authentication

For online CI checks against gated Hugging Face repositories, set `HF_TOKEN` (fallback: `HUGGING_FACE_HUB_TOKEN`).
Glassbox sends `Authorization: Bearer` only to `https://huggingface.co` on port 443.
Cross-origin CDN redirects strip `Authorization`, `Cookie`, and `Referer` headers automatically.
Requests allow only `huggingface.co`, `*.huggingface.co`, and `*.hf.co` over public IPs.
Redirects stop after 3 hops, and metadata stays capped at 4 MiB.
Never print or commit `HF_TOKEN` values in CI logs or artifacts.

### Scripted exit-code handling (`calc modelfit`)

`calc modelfit` uses a dedicated three-code contract instead of batch exit 64:

| Exit code | Meaning | Automation action |
| ---: | --- | --- |
| 0 | Valid calculation finished (including `Does not fit` rows) | Parse `recommended_row_id` and `rows[].placement.verdict` from JSON to enforce fit policy. |
| 1 | Invalid arguments, flag conflict, `--offline` remote target, or invalid registry file | Stop the job and fix the CLI flags or custom JSON registry reported on stderr. |
| 2 | Missing, symlink-rejected, corrupt, gated, or unreachable target, or insufficient geometry | Verify local path, symlink policy, network access, or `HF_TOKEN`, then retry. |

## Continuous integration

The [Glassbox CI workflow](../../.github/workflows/glassbox-ci.yml) checks only the downstream Cargo workspace.
It builds upstream dependencies without running upstream tests or lints.
Checks cover:

- Formatting for `glassbox-cli`, `glassbox-inspect`, `glassbox-calc`, and `glassbox-wasm` without following upstream path dependencies.
- Workflow syntax, expressions, and the WASM/gate contract using `ci.py workflows` and pinned `actionlint`.
- Offline custody verification of the vendored `firecrawl/anydoc` core (`python3 -B extensionalities/scripts/sync_anydoc.py --check`, verifying every tracked file and MIT license against `extensionalities/UPSTREAM.json`).
- Clippy with warnings denied, full downstream workspace tests, and Python automation, `anydoc`-sync, verification-driver, and helper-installer tests.
- Release builds and smoke checks: schema v3 inspection, pure-Rust PDF extraction with `pages_needing_ocr` (without touching or creating `TESSDATA_PREFIX`), `bodymatter:v1` markers, batch requests, and offline `calc modelfit`.
- Blocking native checks cover Linux x64 (`ubuntu-24.04`) and Linux ARM64 (`ubuntu-24.04-arm`) on GitHub-hosted runners.
- Mandatory Ubuntu x86-64 `wasm` job (`WebAssembly browser checks`): installs `wasm32-unknown-unknown`, verifies `wasm-bindgen 0.2.130` against `extensionalities/Cargo.lock`, installs `wasm-bindgen-cli 0.2.130`, pinned `typescript 5.9.3` (`npm ci --prefix extensionalities/scripts/wasm`), and Playwright Chromium `1.62.0` with **zero native PDF or OCR packages** (`libtesseract-dev`, `libleptonica-dev`, `tesseract-ocr-eng`, `poppler-utils`, and `pdfium` are forbidden). Runs `RUSTFLAGS="-D warnings" cargo check --locked -p glassbox-inspect -p glassbox-wasm --target wasm32-unknown-unknown`, Clippy and unit tests for `glassbox-wasm`, locked dependency-graph audits, core and packaged builds (`extensionalities/scripts/wasm/build.py`), strict TypeScript consumer type-checking (`tsc --noEmit`), and loopback Web Worker tests (`extensionalities/scripts/wasm/worker_smoke.py`), then uploads the verified `glassbox-wasm-package` CI artifact.
- Aggregate `Glassbox downstream gate` job (`gate`) requires `changes`, `format`, `workflows`, `checks`, and `wasm` to succeed when change detection selects work, and skips them cleanly on docs-only changes.
- macOS Apple Silicon (`macos-latest`) runs non-blocking on demand through the manual [Glassbox macOS CI workflow](../../.github/workflows/glassbox-macos-ci.yml) (`workflow_dispatch`) or local macOS verification.

Upstream dependency, `firecrawl/`, and `extensionalities/UPSTREAM.json` changes trigger downstream checks on ordinary feature PRs and pushes.
Same-repo `automation/upstream-sync/*` PRs whose diff touches only upstream-mirror paths (`run-llama/liteparse` files, `firecrawl/anydoc/`, `extensionalities/UPSTREAM.json`, and `.gitignore`) skip heavy build/test/WASM jobs so `Glassbox downstream gate` passes cleanly without burning build time on upstream code.
Existing ignored Rust tests remain ignored; CI never replaces independent local audit clearance.

Run the same checks locally:

```sh
python3 -B extensionalities/scripts/ci.py format
python3 -B extensionalities/scripts/ci.py check
python3 -B extensionalities/scripts/ci.py workflows
```

Workflow validation additionally requires Go 1.24+ and access to public Go modules.
Workflow checks do not run upstream workflow files.

## Local build cleanup

Use the [local build recipe](installation.md#build) when you only need `glassbox`.
Full verification builds both `glassbox` and the compatibility alias binary `litx`.
Upstream parity checks compare `glassbox parse` against LiteParse's `lit`.

Routine builds share the repository's `target/` for Cargo intermediates. Spikes inside the checkout inherit this configuration.
Parity runs set both `CARGO_TARGET_DIR` and `CARGO_BUILD_BUILD_DIR` to their isolated run path. Use both variables when measuring a clean build. A custom target directory alone selects the final artifact location.
Run cleanup against the intended profile or isolated build path. Cargo can clean the shared build directory from any workspace that uses it.
Keep logs and results separate from disposable build trees.
Record exact disposable paths before starting and confirm approval before deleting non-build paths.
Check for stale build trees before a campaign, after a run ends, and when disk space is low.
Preserve current release binaries, active caches, fixtures, and audit evidence.
See the [agent guide](../AGENTS.md#local-build-cleanup) for full cleanup safety checks.

## Branch and merge policy

Develop and audit changes locally on a feature branch.
After publication approval, push that branch and open a PR targeting Glassbox's `main`.
GitHub Actions is the final external check, never a replacement for local audit.
Wait for every required check to pass, then request explicit permission to merge.
Passing checks alone never authorize merging a feature PR.

After approval, merge through GitHub without bypassing protection.
Fetch the remote commit and fast-forward local `main` to match.
Stop if local `main` diverged or has uncommitted edits.
Never push a local merge commit to protected `main`, and never delete branches without separate permission.
Weekly upstream-sync PRs are the approved automatic exception.

## Daily upstream synchronization

The [sync workflow](../../.github/workflows/glassbox-upstream-sync.yml) runs daily at 03:17 UTC and supports manual dispatch.
It fetches both `run-llama/liteparse` `main` and `firecrawl/anydoc` `main`, opens a verified sync PR, and supersedes any stale open `automation/upstream-sync/*` PR automatically.
Because verified same-repo upstream-sync PRs skip heavy downstream CI jobs, `Glassbox downstream gate` passes once `changes` confirms only upstream-mirror paths changed.
The workflow merges when `Glassbox downstream gate` succeeds and no check fails, cancels, or times out, while base and head SHAs remain unchanged.
Merge commits include `[skip ci]` so post-merge pushes to `main` trigger zero Actions runs.

Ownership boundaries preserved by sync:

- `extensionalities/` keeps its exact Git tree and lockfile, updating only `extensionalities/UPSTREAM.json` when `firecrawl/anydoc` advances.
- `firecrawl/anydoc/` mirrors the allowlisted MIT core of `firecrawl/anydoc` `main` (`Cargo.toml`, `LICENSE`, `README.md`, `src/`), preserving any other `firecrawl/` entries.
- `.github/workflows/` keeps its exact Git tree.
- `.github/README.md` and `.cargo/config.toml` keep their exact blobs.
- Root `.gitignore` mirrors upstream while preserving `/extensionalities/dev/`.
- All other tracked paths mirror `run-llama/liteparse`'s `main`, including upstream deletions.

Keep fork-specific work inside protected paths.
The automation never force-pushes, alters credentials, or edits downstream Rust code or `extensionalities/Cargo.lock`.
If upstream changes cause downstream dependency or API drift, that drift surfaces on the next downstream feature PR rather than blocking upstream mirroring.

## One-time activation checklist

This checklist records the historical one-time repository setup for the committed configuration.
It is a record, not an instruction to repeat setup.
Do not infer live GitHub settings from this page; verify repository state directly.

1. Review local validation and approve cutover.
2. Disable inherited upstream workflows before publishing the setup PR.
3. Protect `main` and require `Glassbox downstream gate` from GitHub Actions.
4. Require PRs and up-to-date branches; enforce protection for administrators.
5. Block force pushes and branch deletion; require resolved conversations.
6. Preserve any other existing branch-protection rules.
7. Add the separately approved `UPSTREAM_SYNC_TOKEN` repository secret.
8. Publish the setup branch and PR, then verify Glassbox jobs on GitHub.
9. Wait for explicit permission before merging the setup PR.
10. After merging, verify the weekly schedule and fast-forward local `main`.

The sync token needs repository writes, PR writes, check reads, and branch-protection reads.
A classic token requires `repo` and `workflow` scopes.
Ordinary CI jobs never receive this token, and the sync job never executes newly fetched upstream code.
Use standard runners only; the workflow does not configure billing, paid runners, or package publishing.
The sync never enables GitHub auto-merge or deletes branches automatically.

## Drive Glassbox from Python

Run from the repository root using the standard library only (no shell invocation):

```python
import json
import os
import pathlib
import subprocess

repo = pathlib.Path.cwd()
glassbox = pathlib.Path(os.environ.get("GLASSBOX", repo / "extensionalities/target/release/glassbox"))
files = [repo / "extensionalities/fixtures/hello.txt"]

requests = "".join(
    json.dumps({"id": path.name, "path": str(path)}) + "\n"
    for path in files
)
result = subprocess.run(
    [str(glassbox), "extract", "--batch"],
    input=requests,
    text=True,
    capture_output=True,
)
for line in result.stdout.splitlines():
    response = json.loads(line)
    if response["status"] == "invalid":
        print("invalid:", response["error"]["message"])
        continue
    report = response.get("report")
    if report is None:
        print(response.get("id"), response["status"], response.get("error", {}).get("message", ""))
        continue
    print(response["id"], report["status"], report["metadata"]["format"]["type"])
print("aggregate exit:", result.returncode)
raise SystemExit(result.returncode)
```

Batch input encodes each path inside JSON, not positional arguments.
`capture_output=True` buffers every response in memory and suits bounded batches only.
For large streams, use `subprocess.Popen` and write one request at a time.
Read each response before sending more, and drain stderr on a background thread.
Inspect the process exit code for the aggregate outcome.

## Where to go next

- [CLI reference and parsing](cli.md) for all flags and migrations.
- [Reports](reports.md) for schema v3 report fields.
- [Metadata inspection](inspect.md) and [Content extraction](extract.md) for single-file workflows.
- [OCR and troubleshooting](ocr-and-troubleshooting.md) for failure handling.
