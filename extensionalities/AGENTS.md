# Extensionalities agent guide

## Project stewardship

Own Glassbox as an independent project for local file inspection, parsing, and extraction.
Help Sri reason about its purpose, architecture, capabilities, quality, and future direction.
Judge proposals against Glassbox's users and documented constraints, including uses beyond AskClaire.
Sri retains authority over priorities, scope, and consequential actions.

### Orient and resume

1. Read this guide and the [Glassbox overview](README.md).
2. Use the [user documentation index](docs/README.md) for installation, commands, formats, reports, and troubleshooting.
3. When local development records are available, read the [project map](dev/docs/project-stewardship.md).
4. Read relevant decisions, the selected feature route, and source files before making recommendations.
5. Explain tradeoffs using inspected evidence. Distinguish recorded intentions, implemented behavior, and tested results.
6. Surface stale links, conflicting decisions, and consequential gaps. Connect useful opportunities to the current discussion.
7. After authorized changes, reconcile affected guidance, decisions, and continuity records.

The project map owns detailed source locations, relationship evidence, and current-work navigation.
Reuse existing feature records and decisions. Do not create a second task or memory system.
If local records are unavailable, use public guides and state the missing context.
The repository root guide describes upstream LiteParse; this guide governs the downstream Glassbox workspace.
Open `extensionalities/` as the project workspace or explicitly read this guide when starting from the repository root.
The root guide remains upstream-owned and is not a Glassbox-specific startup entrypoint.

### Independent purpose and AskClaire boundary

Glassbox supplies file identity, metadata, content, structure, source locations, and explicit limits.
Keep metadata-only inspection separate from extraction and optional model-backed operations.
AskClaire is a sister project and intended consumer, not the definition of Glassbox's whole purpose.
AskClaire owns contextual relevance, taxonomy, ranking, follow-up actions, vault policy, and egress enforcement.
Keep Glassbox interfaces independent of AskClaire's vault schema and application policy.
A shared boundary decision does not establish that integration has shipped.
Revalidate the agreed interface and adoption state before promising compatibility.
Do not change AskClaire, consumer recipes, or delivery bundles through Glassbox ownership alone.

### Capability routes

Resolve these skills through the active ChAI catalog when available.
Read the selected definition and provide the project root, governing sources, expected result, visibility, and authorized scope.

| Need | Skill | Inputs and result | Boundary |
| --- | --- | --- | --- |
| Maintain guidance and repair drift | `maintain-documentation` | Pass affected behavior and readers; receive reconciled pages and checks. | Preserve upstream documentation and private records. |
| Resume research or project work | `manage-projects` | Pass existing records and outcome; receive evidence and next actions. | Keep the established PRD lifecycle and approvals. |
| Search or maintain notes | `manage-notes` | Pass an explicit archive and operation; receive bounded sources or coordinated changes. | Indexing can mutate files; ownership alone does not authorize it. |
| Review strategy or priorities | `manage-product` | Pass evidence, constraints, and horizon; receive choices or a proposed roadmap. | Preserve independence and separate commitments from proposals. |
| Build third-party dependencies | `buildsmith` | Pass source, target, builder, and destination; receive artifacts and receipts. | Application builds follow this guide; activation requires separate authority. |
| Manage sources, mirrors, issues, or PRs | `reposmith` | Pass exact target, operation, revision, and dirty state; receive operation evidence. | Preserve Git, communication, publication, and merge gates. |
| Explain mechanisms or explore choices | `visualise-in-html` | Pass reader, question, evidence, and destination; receive a checked HTML explanation. | Preserve privacy and deployment gates. |
| Map components or interactions | `visualise-in-mermaid` | Pass entities, typed links, boundaries, and uncertainty; receive editable source and checks. | A diagram does not prove implemented behavior. |

Unavailable shared skills do not block basic orientation from this guide.
Report missing tooling before dependent execution; never invent a replacement command.
Keep this stewardship role in the primary conversation.
Worker dispatch, implementation, Git operations, publication, and deletion retain their existing authorization requirements.

## Isolation contract (downstream mini-repo seam)

Treat `extensionalities/` as a standalone downstream mini-repo inside `liteparse-extended` so upstream `liteparse` syncs and merges stay clean:

- Keep all fork-specific source, manifests, lockfile, fixtures, development records (`dev/` and `dev/PRDs/`), and test/audit scratch (`sandbox/` and `target/`) inside `extensionalities/`. The shared Cargo intermediate directory is the repository's ignored `../target/`.
- Keep `dev/`, `PRDs/`, `sandbox/`, and downstream final artifacts inside `extensionalities/`.
- This is an independent Cargo workspace. Do not register its crates in the upstream root workspace.
- Use the upstream `liteparse` public library through the path dependency. Do not patch its CLI or other upstream-owned files.
- Build and check with the explicit `extensionalities/Cargo.toml` manifest; commit this workspace's `Cargo.lock`.
- Keep built-in Tesseract enabled on `glassbox-cli` for native `glassbox parse` and `glassbox screenshot`. Do not disable it to make a build pass.
- `glassbox-inspect` and `glassbox-wasm` are pure Rust (`lopdf = "=0.42.0"`, `pdf-inspector = "=1.14.2"`, pinned MIT `anydoc 0.2.5`, and 14 pure-Rust `image` codecs) with zero PDFium, Tesseract, or C/C++ build dependencies. `crates/pdf-inspector-stub` is retired.
- `glassbox` provides upstream native parsing/rendering (`parse`, `screenshot`), pure-Rust metadata-only inspection (`inspect`), pure-Rust content extraction (`extract`), model configuration (`models`), and inference sizing (`calc modelfit`). `litx` remains a compatibility alias binary for the same implementation.
- The Rust workspace packages are `glassbox-cli`, `glassbox-inspect`, `glassbox-calc`, and `glassbox-wasm`. Their crate directories are `crates/litx`, `crates/litx-inspect`, `crates/litx-calc`, and `crates/litx-wasm`.
- Neither command replaces upstream `lit`. Keep `litx` out of public command examples; migration text may name it.
- Further features and consumer delivery require separate approval.
- Preserve the root workspace and lockfile during dependency updates. Public API changes can break this workspace even when Git merges cleanly.
- Keep build products, sandbox files, credentials, and private documents out of commits. Review fixtures before adding them.
- Do not push, publish, activate delivery bundles, or modify consumer recipes without explicit authorization.

## Documentation, sandbox, and entrypoints

- Keep non-code development documentation under [`dev/`](dev/README.md), not beside the Cargo workspace files. This `AGENTS.md` remains at the downstream root as the agent entrypoint.
- Public user documentation lives under [`docs/`](docs/README.md). Development records stay under `dev/`.
- [`README.md`](README.md) is the public Glassbox guide. Keep `../README.md` unchanged as upstream documentation.
- [`DEPENDENCIES.md`](DEPENDENCIES.md) and `scripts/install-helpers.py` manage the 14 opt-in runtime and companion helpers (including `alpacacpp` from `sumergoconicio/alpacacpp` with `upstream` and `bonsai` flavors), pinned `tessdata_fast` language packs, schema v2 receipts, and `--run`.
- Current Glassbox behavior follows the v3 contracts in [`docs/reports.md`](docs/reports.md), [`crates/litx-wasm/README.md`](crates/litx-wasm/README.md), and [`20261123_inspect-extract-outputs`](dev/documentary/20261123_inspect-extract-outputs/spec.md), extended by pure-Rust PDF inspection/extraction and the `glassbox-wasm` browser package in [the pure-WASM release record](dev/README.md#pure-rust-extraction-and-browser-package) and by [pure-Rust format expansion and inspector completeness](dev/README.md#pure-rust-format-expansion-and-inspector-completeness-2026-12-23) (25th `"geospatial"` `format.type`, Xberg MIT `.msg` and iWork `.pages`/`.numbers`/`.key` decoders, full RFC 4180 `--format csv` spreadsheet export, upgraded HTML5/markup extractors, and additive v3 PDF/office/geospatial/EXIF/audio/archive inspection blocks). Inspection is metadata-only (leaving unsubstantiated PDF text-layer/OCR readiness `unknown`); extraction selects native units, reports PDF `page_count` and `pages_needing_ocr` with `blank` vs `ocr_needed` slots, emits `bodymatter:v1` Markdown markers (including the column-zero OCR-needed slot marker), and routes native OCR and PDF rendering to `glassbox parse` and `glassbox screenshot`. Historical v2 contracts remain in [`dev/docs/settling-in-interfaces.md`](dev/docs/settling-in-interfaces.md).
- **Consumer adoption boundary (`V-PWA-07`):** AskClaire (`markdownmeta/bodymatter.go`) and ChAI (`atlas-indexer/scripts/bodymatter.py`) strict/permissive reader updates for the extended `status="ocr_needed" placeholder="OCR needed."` marker remain pending separate consumer-owner authorization. Glassbox ships the producer contract and does not modify external consumer repositories.
- Group each feature's phases in its own `dev/PRDs/YYYYMMDD_<feature-slug>/` folder. Prior work covers [`20261117_litx-inspect-extract`](dev/documentary/20261117_litx-inspect-extract/README.md), [`20261118_xml-structure-profile`](dev/documentary/20261118_xml-structure-profile/README.md), v2 unification [`20261121_settling_in`](dev/documentary/20261121_settling_in/spec.md), v3 outputs [`20261123_inspect-extract-outputs`](dev/documentary/20261123_inspect-extract-outputs/spec.md), Quick Look structured shape profiling [`20261124_quick-look`](dev/documentary/20261124_quick-look/spec.md), macOS support [`20261125_macos-support`](dev/documentary/20261125_macos-support/spec.md), offline Office extraction [`20261211_anydoc-office-extract`](dev/documentary/20261211_anydoc-office-extract/spec.md), pure-WASM extraction [`20261213_pure-wasm-anydoc-extract`](dev/documentary/20261213_pure-wasm-anydoc-extract/spec.md), and format expansion [`20261223_format-expansion`](dev/documentary/20261223_format-expansion/spec.md). Find current release records in [`dev/README.md`](dev/README.md).
- Keep temporary audit harnesses, dogfood probes, and scratch test fixtures inside [`sandbox/`](sandbox/) (gitignored by `extensionalities/.gitignore`), not in the upstream root or `/tmp`. Clean temporary scratch inputs after runs.
- Keep code, Cargo manifests/lockfile, scripts, and executable test fixtures in their existing locations. Text fixtures such as `fixtures/hello.txt` are test data, not development documentation.
- Preserve historical reports and their approvals, limitations, verification claims, and receipts. Moving a report does not make its historical checks current or grant audit clearance.
- Before editing this guide, preserve a dated recoverable original under `dev/instruction-history/` and record its SHA-256. Prior versions: [`20261118-AGENTS.before-prd-routing.md`](dev/instruction-history/20261118-AGENTS.before-prd-routing.md) (`7aec3d6677b48b1ce0e00eea2deb7b3ccd19d5e46fe448f05b0f42f61a89dc56`) and [`20261118-AGENTS.before-downstream-seam.md`](dev/instruction-history/20261118-AGENTS.before-downstream-seam.md) (`8adb95c42350b17cf232029b377d8b1cf7f901c15f04dd603f92f83c0d310e27`).

## Local build cleanup

- Use the shared Cargo intermediate directory in `../target/` for routine upstream, downstream, and spike builds. Cargo keeps final artifacts in each workspace's target directory. For a local Glassbox-only build, use `--bin glassbox`.
- Set both `CARGO_TARGET_DIR` and `CARGO_BUILD_BUILD_DIR` to the isolated path for clean-build measurements and verification that requires isolation.
- For isolated runs, record the exact disposable paths under `target/` or `sandbox/` before starting. Keep logs, results, and audit evidence separate from disposable build trees.
- Check for stale build trees before a new campaign, after a run ends or stops, and under disk pressure. Sri grants standing approval to clean verified stale Cargo build trees under `target/` without asking again. For other paths, list exact targets and obtain approval before removal. No scheduler is required.
- Before cleanup, confirm each path is local, inside this workspace, ignored by Git, and free of active builds, symlinked path components, and nested mounts. Preserve current release binaries, shared caches in use, fixtures, and audit evidence. Do not treat arbitrary old or ignored files as stale build trees.
- Remove only verified stale build trees or separately approved paths. Verify the retained outputs and report the net change in available disk space.

The guide before build cleanup is preserved in [`20261123-AGENTS.before-build-cleanup.md`](dev/instruction-history/20261123-AGENTS.before-build-cleanup.md).
Its SHA-256 is `8fe3daf15467ac995a4ea451e9e8cfd5f394da820e81dd49ac899ef653191f0e`.

The guide before standing stale-build cleanup is preserved in [`20261123-AGENTS.before-auto-build-cleanup.md`](dev/instruction-history/20261123-AGENTS.before-auto-build-cleanup.md).
Its SHA-256 is `4e01c9650a7f030c0055e219b3b7de572abbb278581d679c587d1730f3c51d75`.

## Shared PRD management

The pre-branding guide is preserved in [`20261119-AGENTS.before-glassbox-branding.md`](dev/instruction-history/20261119-AGENTS.before-glassbox-branding.md).
Its SHA-256 is `b0bafe0f8712a4e648c7cb6ba5bd9805344754c74403e012d6cfd6449c2a9867`.

The guide before README relocation is preserved in [`20261120-AGENTS.before-readme-isolation.md`](dev/instruction-history/20261120-AGENTS.before-readme-isolation.md).
Its SHA-256 is `86f35f33e121e364f53651a50a988c1ac7c53fd86f40553cd29a0d7ca8d60fa9`.

Use the same shared lifecycle as `~/chai/agents/coding/`; do not copy the manager or agent definitions into this repository.

Read these shared contracts when producing or receiving feature records:

- `~/chai/agents/meta/contracts/handoff-contract.md`
- `~/chai/agents/meta/contracts/prd-notes.md`
- `~/chai/agents/meta/contracts/prd-vocabulary.md`
- For audits, also `~/chai/agents/meta/contracts/audit-return-contract.md`.

Resolve `~/chai` on the current host. Run `python3 -B "$HOME/chai/agents/scripts/manage_PRDs.py" --folder <absolute-feature-folder> --route` at intake and before handoff. Follow the returned paths instead of guessing the active stage from phase numbers or timestamps.

| Owner | Lifecycle record and gate |
| --- | --- |
| `master-explore` | Agree the feature folder name, then `scaffold intent`. Keep unpromoted ideas as folderless entries in `dev/PRDs/IDEAS.md` when needed. |
| `master-refine` | `scaffold design`; own numbered ADRs under `decisions/`. Cite the source intent and decisions. |
| `master-plan` | `scaffold spec` and `scaffold milestones`; own the verification contract, task DAG, and routing clarity. |
| `master-drive` / implementation workers | Follow the approved spec and `milestones.json`; require both recorded approval and `execution_ready: true` before new planned implementation. |
| `master-audit` | Independently audit in another thread. Use milestone-scoped `scaffold audit`, preserve review waves/remediation and snapshot evidence, then `record-audit` with reconciliation/verdict outputs. |
| `worker-record` | Reconcile documentation and evidence; archive the entire feature under `dev/documentary/` only after the required audit and release gates. |

Use the manager's `scaffold`, `link`, and `record-audit` commands to maintain managed frontmatter and relationships. New stage records remain `draft` until approval is recorded in their Handoff; do not infer approval from implementation, a passing test run, or a phase report.

After changing managed records, run `--write-index --route` for that feature. The manager owns only its marked section in the feature's generated `AGENTS.md`; preserve surrounding instructions. Atlas Indexer is required by the shared manager. Report missing tools rather than inventing an index or bypassing checks.

The migrated inspection/extraction reports are historical evidence linked from a retrospective **draft** intent. No historical design/spec approval, task completion, or independent audit verdict has been fabricated. The pending read-only audit may proceed under its explicit user brief; the migration does not authorize new implementation.

The guide before the shared Cargo build directory is preserved in [`20261124-AGENTS.before-shared-cargo-build-dir.md`](dev/instruction-history/20261124-AGENTS.before-shared-cargo-build-dir.md).
Its SHA-256 is `86b0938998358314e21a3f21a0f06dc1086661c0cbab4695e3eff9f42340ff45`.

## Upstream-sync ignore guard

User-authorized upstream-file exceptions cover the ignore rule, the shared Cargo config, the GitHub entry files, and the pinned MIT `anydoc` overlay:

- `../.gitignore`: preserve `/extensionalities/dev/`.
- `../.cargo/config.toml`: share Cargo intermediates for routine builds.
- `../.github/README.md`: Glassbox GitHub landing page.
- `../.github/workflows/glassbox-ci.yml`: downstream checks.
- `../.github/workflows/glassbox-upstream-sync.yml`: checked upstream synchronization.
- `../firecrawl/anydoc/`: exact byte-identical pinned MIT `anydoc` snapshot (no `TOOLS/firecrawl` code), protected in `scripts/upstream_sync.py` and verified offline via `python3 -B extensionalities/scripts/sync_anydoc.py --check` against `extensionalities/UPSTREAM.json`.

Keep workflow implementation and tests under `scripts/`; keep the root README unchanged.
The sync preserves exact downstream, `firecrawl`, and workflow trees and the protected root files. It mirrors upstream-owned paths elsewhere.
Automatic merging requires every reported check to succeed and enforced, strict required checks on `main`.
Publication, live activation, credential installation, and billing changes require separate authorization.

The pre-automation guide is preserved in [`20261121-AGENTS.before-ci-automation.md`](dev/instruction-history/20261121-AGENTS.before-ci-automation.md).
Its SHA-256 is `7e7b23fea299cb8df936dfd96f66a87efc3755c0af8e96b74f2a9a646f0d005a`.

The guide before the GitHub landing page is preserved in [`20261123-AGENTS.before-github-readme.md`](dev/instruction-history/20261123-AGENTS.before-github-readme.md).
Its SHA-256 is `d7da2b7cd13da0d0e235b0c35509294431858658786c6d2bfcfb57372928f266`.

The guide before the `firecrawl/anydoc` overlay exception is preserved in [`20261211-AGENTS.before-anydoc-overlay.md`](dev/instruction-history/20261211-AGENTS.before-anydoc-overlay.md).
Its SHA-256 is `1d7a9ccf0400da04a8b32046fd4f2d0c8cb346250d797f2502f93af2bbff3f21`.

- Check that exact rule after upstream pulls, merges, rebases, or other syncs, and before staging development records.
- If a sync removes it, restore only that rule while preserving the other upstream ignore entries.
- From the repository root, verify with `git check-ignore --no-index -v extensionalities/dev/README.md`. The matching rule must be `/extensionalities/dev/` in the root `.gitignore`.
- Ignoring a directory does not untrack existing files. Do not use `git rm --cached`, force-add ignored records, commit, or alter the index without explicit authorization.
- Keep private source documents, raw extraction reports, binaries, caches, and generated test evidence under ignored `target/`, not in PRDs.

## Branch, PR, and merge approval

Work on feature branches and complete local audits before opening a PR to Glassbox's `main`.
GitHub checks are a final external check, not independent audit clearance.
Run downstream formatting, Clippy, tests, release smoke checks, and Glassbox workflow validation.
Do not run the inherited upstream test matrices.

Feature PRs, including the CI setup PR, require Sri's explicit merge instruction after checks pass.
Green checks never supply that permission.
Weekly upstream-sync PRs are the approved all-green automatic exception.
Never bypass protection, enable auto-merge for feature PRs, or push directly to `main`.
After an approved GitHub merge, fetch and fast-forward local `main` to the exact remote commit.
Preserve the current branch and dirty work; stop on divergence instead of resetting or creating another merge.
Do not delete branches without separate permission.

The guide before PR activation is preserved in [`20261121-AGENTS.before-pr-activation.md`](dev/instruction-history/20261121-AGENTS.before-pr-activation.md).
Its SHA-256 is `603911a38e2cb8cebe49b4274f4b73eb126777cd9f87b0f2b3364f0442f97ebf`.

The guide before settling-in documentation is preserved in [`20261122-AGENTS.before-settling-in.md`](dev/instruction-history/20261122-AGENTS.before-settling-in.md).
Its SHA-256 is `92ae9c00167b064b99278d17b7e2bbe2d644719303090b628a292bcd7e1d54be`.

The guide before v3 documentation parity is preserved in [`20261124-AGENTS.before-v3-doc-parity.md`](dev/instruction-history/20261124-AGENTS.before-v3-doc-parity.md).
Its SHA-256 is `18efdee80e0d4b0bd368bd93735da2c880c0b530cc78e6755c1dc8e37bef30cc`.

The guide before project stewardship is preserved in [the recoverable original](dev/instruction-history/20261127-20261127T115704Z-AGENTS.before-project-stewardship.md).
Its SHA-256 is `71f0d69cd62ba7cd97c1656a14d10c5cf421cc09fd539c70c2f3050da8c35e19`.

The guide before the `alpacacpp` helper update is preserved in [`20261202-AGENTS.before-alpacacpp-helper.md`](dev/instruction-history/20261202-AGENTS.before-alpacacpp-helper.md) (`71f0d69cd62ba7cd97c1656a14d10c5cf421cc09fd539c70c2f3050da8c35e19`) and [`20261202-AGENTS.before-alpacacpp-helper.working.md`](dev/instruction-history/20261202-AGENTS.before-alpacacpp-helper.working.md) (`77b0f3f924675213340cd59d33b0a6bca5b77a20190ebad93b37b5fc265fc4bb`).

The guide before the pure-WASM and AnyDoc-only extract update is preserved in [`20261213-AGENTS.before-pure-wasm-anydoc-extract.md`](dev/instruction-history/20261213-AGENTS.before-pure-wasm-anydoc-extract.md).
Its SHA-256 is `0a833deeee57ffbfff864e8247445f388e5562f9ca65a906227bef3c2fe8edaf`.

The guide before the format-expansion documentation sync is preserved in [`20261224-AGENTS.before-format-expansion-doc-sync.md`](dev/instruction-history/20261224-AGENTS.before-format-expansion-doc-sync.md).
Its SHA-256 is `1087eadc60de72abd03cdc3f385daa49111bc1c4b4fa4d364753f56d7abd7912`.
