#!/usr/bin/env python3
"""Module: Glassbox downstream automation.
File: upstream_sync.py.
Responsibility: Plan and automate verified upstream LiteParse and anydoc syncs while preserving protected overlays.

Plan or automate the Glassbox upstream overlay. Python 3.10+, Git, gh.

plan writes Git objects and an isolated ignored index, never working files or
refs. automate additionally publishes a GitHub branch/PR, supersedes stale open
upstream-sync PRs, waits for the required downstream gate (allowing skipped
non-gate jobs), and merges with [skip ci] so post-merge pushes run zero CI.
Network calls time out after 60 seconds; checks have a 40-minute deadline.
Failures leave published PRs open, without force pushes, deletions, credential
changes, or downstream lockfile updates.
"""

import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "sumergoconicio/glassbox"
GATE = "Glassbox downstream gate"
WORKFLOW = "Glassbox downstream CI"
PROTECTED = ("extensionalities", "firecrawl", ".github/workflows")
PROTECTED_FILES = (".github/README.md", ".cargo/config.toml")
IGNORE = b"/extensionalities/dev/"
COAUTHOR = "Co-authored-by: factory-droid[bot] <138933559+factory-droid[bot]@users.noreply.github.com>"
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"

_SYNC_ANYDOC = None


class SyncError(RuntimeError):
    """Error raised when upstream sync planning, verification, or publication stops."""


class NotFoundError(SyncError):
    """GitHub API 404 Not Found error raised when a probed resource does not exist."""


def _load_sync_anydoc():
    """Load the sibling sync_anydoc.py module once without mutating sys.path.

    Accepts no parameters.
    Returns module: loaded sync_anydoc module providing MIT allowlist and receipt helpers.
    Raises SyncError if the sibling script cannot be located or loaded.
    """
    global _SYNC_ANYDOC
    if _SYNC_ANYDOC is not None:
        return _SYNC_ANYDOC
    module_path = Path(__file__).resolve().parent / "sync_anydoc.py"
    spec = importlib.util.spec_from_file_location("_glassbox_sync_anydoc", module_path)
    if spec is None or spec.loader is None:
        raise SyncError(f"Could not load sibling anydoc helper: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _SYNC_ANYDOC = module
    return module


def git(root, *args, data=None, env=None):
    result = subprocess.run(
        ["git", "-C", str(root), *args], input=data, capture_output=True,
        timeout=60, env=env,
    )
    if result.returncode:
        raise SyncError(f"Git command failed: {args[0]}")
    return result.stdout


def oid(root, ref):
    value = git(root, "rev-parse", "--verify", ref).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise SyncError("Expected a SHA-1 Git object")
    return value


def tree_entries(root, ref):
    result = {}
    for record in git(root, "ls-tree", "-rz", "--full-tree", ref).split(b"\0"):
        if record:
            metadata, path = record.split(b"\t", 1)
            result[path] = metadata
    return result


def direct_tree_entries(root, ref):
    """List direct (non-recursive) entries of a Git tree ref as {name: metadata}.

    Accepts root (Path) and ref (str): Git tree-ish expression.
    Returns dict[bytes, bytes]: mapping from entry name to `mode type oid` header.
    Raises SyncError if Git fails.
    """
    result = {}
    for record in git(root, "ls-tree", "-z", ref).split(b"\0"):
        if record:
            metadata, name = record.split(b"\t", 1)
            result[name] = metadata
    return result


def protected(path):
    """Report whether a Git tree path lies inside a protected directory or file slot.

    Accepts path (bytes): repository-relative Git tree entry path.
    Returns bool: True when path matches a protected directory, a protected file,
    or any nested path beneath either slot.
    Raises TypeError or AttributeError if path is not bytes.
    """
    return any(
        path == p.encode() or path.startswith(p.encode() + b"/")
        for p in (*PROTECTED, *PROTECTED_FILES)
    )


def _stage_anydoc_entries(root, anydoc_mirror, anydoc_commit):
    """Read allowlisted MIT core blobs from a local anydoc mirror and hash them into root.

    Accepts root (Path): target repository root, anydoc_mirror (Path): local Git clone of
    firecrawl/anydoc, and anydoc_commit (str): commit-ish inside anydoc_mirror.
    Returns tuple[str, dict[bytes, bytes], bytes]: resolved 40-char commit SHA, mapping of
    repository-relative `firecrawl/anydoc/...` entry paths to Git index metadata, and the
    Git blob OID bytes for the canonical `extensionalities/UPSTREAM.json` receipt.
    Raises SyncError if the mirror, commit, allowlist, or MIT license verification fails.
    """
    sync_anydoc = _load_sync_anydoc()
    mirror_path = Path(anydoc_mirror)
    anydoc_sha = oid(mirror_path, f"{anydoc_commit}^{{commit}}")
    try:
        mirror_entries = sync_anydoc._read_mirror_blobs(mirror_path, anydoc_sha)
    except sync_anydoc.AnydocSyncError as error:
        raise SyncError(f"Anydoc mirror verification failed: {error}") from error

    staged = {}
    digests = {}
    for rel_path, mode, mirror_blob_oid in mirror_entries:
        blob_bytes = git(mirror_path, "cat-file", "blob", mirror_blob_oid)
        if rel_path == "LICENSE" and b"MIT License" not in blob_bytes:
            raise SyncError(
                f"Upstream anydoc LICENSE at {anydoc_sha} does not contain expected MIT License text"
            )
        local_blob_oid = git(root, "hash-object", "-w", "--stdin", data=blob_bytes).strip()
        repo_rel = f"{sync_anydoc.TARGET_ROOT}/{rel_path}"
        digests[repo_rel] = hashlib.sha256(blob_bytes).hexdigest()
        staged[repo_rel.encode("utf-8")] = mode.encode("ascii") + b" blob " + local_blob_oid

    receipt_payload = sync_anydoc._build_receipt_payload(anydoc_sha, digests)
    receipt_bytes = (json.dumps(receipt_payload, indent=2) + "\n").encode("utf-8")
    receipt_oid = git(root, "hash-object", "-w", "--stdin", data=receipt_bytes).strip()
    return anydoc_sha, staged, receipt_oid


def plan(root, base, upstream, anydoc_mirror=None, anydoc_commit="HEAD"):
    """Build a verified sync tree mirroring upstream while preserving protected overlays.

    Accepts root (Path): repository root, base (str): base commit ref, upstream (str):
    upstream LiteParse commit ref, and optional anydoc_mirror (Path | str | None) and
    anydoc_commit (str): local firecrawl/anydoc mirror and commit ref.
    Returns dict: resolved commit SHAs, resulting tree SHA, upstream tree SHA,
    GitHub tree overlay entries, parent commit list, anydoc metadata, and changed flags.
    Raises SyncError or subprocess.TimeoutExpired if refs are invalid, protected
    paths have wrong Git object types or modes, upstream .cargo, .github or .gitignore
    shapes are unsafe, .gitignore is not UTF-8, anydoc mirror verification fails, or
    protected overlays drift.
    """
    base = oid(root, base + "^{commit}")
    upstream = oid(root, upstream + "^{commit}")
    base_entries = tree_entries(root, base)
    overlays = []
    for path in PROTECTED:
        tree = oid(root, f"{base}:{path}")
        if git(root, "cat-file", "-t", tree).strip() != b"tree":
            raise SyncError(f"Protected path must be a directory: {path}")
        overlays.append({"path": path, "mode": "040000", "type": "tree", "sha": tree})
    for path in PROTECTED_FILES:
        blob = oid(root, f"{base}:{path}")
        if git(root, "cat-file", "-t", blob).strip() != b"blob":
            raise SyncError(f"Protected file must be a regular file: {path}")
        entry = base_entries.get(path.encode(), b"").split()
        if len(entry) != 3 or entry[0] not in (b"100644", b"100755") or entry[1] != b"blob":
            raise SyncError(f"Protected file must be a regular file: {path}")
        mode = entry[0]
        overlays.append({"path": path, "mode": mode.decode(), "type": "blob", "sha": blob})
    incoming = tree_entries(root, upstream)
    for directory in (".github", ".cargo"):
        if directory.encode() in incoming:
            raise SyncError(f"Upstream {directory} is not a directory")
    ignore = incoming.get(b".gitignore", b"100644 blob").split()
    if ignore[0] not in (b"100644", b"100755"):
        raise SyncError("Upstream .gitignore must be a regular file")
    content = git(root, "cat-file", "blob", ignore[2].decode()) if len(ignore) == 3 else b""
    if not content.splitlines() or content.splitlines()[-1] != IGNORE:
        content += (b"\n" if content and not content.endswith(b"\n") else b"") + IGNORE + b"\n"
    try:
        ignore_text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SyncError("Upstream .gitignore is not UTF-8") from error
    blob = git(root, "hash-object", "-w", "--stdin", data=content).strip()
    selected = {p: m for p, m in incoming.items() if not protected(p)}
    selected.update({p: m for p, m in base_entries.items() if protected(p)})
    selected[b".gitignore"] = ignore[0] + b" blob " + blob

    base_unprotected = {p: m for p, m in base_entries.items() if not protected(p)}
    new_unprotected = {p: m for p, m in selected.items() if not protected(p)}
    liteparse_changed = new_unprotected != base_unprotected

    anydoc_sha = None
    anydoc_changed = False
    receipt_oid = None
    if anydoc_mirror is not None:
        anydoc_sha, staged_anydoc, receipt_oid = _stage_anydoc_entries(
            root, anydoc_mirror, anydoc_commit
        )
        base_anydoc_slice = {
            p: m for p, m in base_entries.items()
            if p == b"extensionalities/UPSTREAM.json" or p.startswith(b"firecrawl/anydoc/")
        }
        new_anydoc_slice = dict(staged_anydoc)
        new_anydoc_slice[b"extensionalities/UPSTREAM.json"] = b"100644 blob " + receipt_oid
        anydoc_changed = new_anydoc_slice != base_anydoc_slice
        if anydoc_changed:
            selected = {
                p: m for p, m in selected.items()
                if not p.startswith(b"firecrawl/anydoc/")
            }
            selected.update(new_anydoc_slice)

    scratch = root / "extensionalities/target"
    scratch.mkdir(parents=True, exist_ok=True)
    records = b"".join(m + b"\t" + p + b"\0" for p, m in sorted(selected.items()))
    with tempfile.TemporaryDirectory(prefix="sync-plan-", dir=scratch) as tmpdir:
        index = Path(tmpdir) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(index)}
        git(root, "update-index", "-z", "--index-info", data=records, env=env)
        tree = git(root, "write-tree", env=env).decode().strip()

    for overlay in overlays:
        if anydoc_changed and overlay["path"] in ("extensionalities", "firecrawl"):
            continue
        if oid(root, f"{tree}:{overlay['path']}") != overlay["sha"]:
            raise SyncError("Protected overlay changed during planning")

    if anydoc_changed:
        base_ext = direct_tree_entries(root, f"{base}:extensionalities")
        new_ext = direct_tree_entries(root, f"{tree}:extensionalities")
        if {k: v for k, v in new_ext.items() if k != b"UPSTREAM.json"} != {
            k: v for k, v in base_ext.items() if k != b"UPSTREAM.json"
        }:
            raise SyncError("Non-receipt extensionalities entry changed during anydoc planning")
        if oid(root, f"{tree}:extensionalities/UPSTREAM.json") != receipt_oid.decode():
            raise SyncError("Updated extensionalities/UPSTREAM.json blob mismatch")

        base_fc = direct_tree_entries(root, f"{base}:firecrawl")
        new_fc = direct_tree_entries(root, f"{tree}:firecrawl")
        if {k: v for k, v in new_fc.items() if k != b"anydoc"} != {
            k: v for k, v in base_fc.items() if k != b"anydoc"
        }:
            raise SyncError("Non-anydoc firecrawl entry changed during anydoc planning")

    overlays.append({
        "path": ".gitignore", "mode": ignore[0].decode(),
        "type": "blob", "content": ignore_text,
    })
    changed = tree != oid(root, base + "^{tree}")
    parents = [base, upstream] if liteparse_changed else [base]
    return {
        "base": base,
        "upstream": upstream,
        "tree": tree,
        "upstream_tree": oid(root, upstream + "^{tree}"),
        "overlays": overlays,
        "parents": parents,
        "liteparse_changed": liteparse_changed,
        "anydoc_changed": anydoc_changed,
        "anydoc_commit": anydoc_sha,
        "changed": changed,
    }


def _is_not_found(result):
    """Report whether a failed `gh api` subprocess result represents HTTP 404 Not Found.

    Accepts result (subprocess.CompletedProcess): failed `gh api` process output.
    Returns bool: True only when stderr or JSON stdout explicitly signals HTTP 404.
    Never raises on malformed stdout.
    """
    stderr = result.stderr or ""
    if "HTTP 404" in stderr:
        return True
    stdout = (result.stdout or "").strip()
    if stdout:
        try:
            body = json.loads(stdout)
        except json.JSONDecodeError:
            return False
        if isinstance(body, dict) and str(body.get("status", "")) == "404":
            return True
    return False


def api(repository, path="", payload=None, method="GET", paginate=False):
    """Execute one GitHub REST API call via `gh api` with a 60-second timeout.

    Accepts repository (str), path (str), payload (dict | None), method (str), and
    paginate (bool).
    Returns parsed JSON response body (dict or list).
    Raises NotFoundError on HTTP 404, SyncError on any other non-zero exit code,
    subprocess.TimeoutExpired on timeout, or json.JSONDecodeError on invalid JSON.
    """
    args = ["gh", "api", f"repos/{repository}/{path}".rstrip("/"),
            "--method", method]
    if paginate:
        args.extend(["--paginate", "--slurp"])
    if payload is not None:
        args.extend(["--input", "-"])
    result = subprocess.run(
        args, input=json.dumps(payload) if payload is not None else None,
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        if _is_not_found(result):
            raise NotFoundError(f"GitHub resource not found ({method} {path})")
        raise SyncError(f"GitHub request failed ({method} {path}); no retry attempted")
    return json.loads(result.stdout)


def find_existing_ref(repository, branch):
    """Probe GitHub for an exact `refs/heads/{branch}` reference without creating anything.

    Accepts repository (str): `owner/repo` slug, and branch (str): branch name without
    the `refs/heads/` prefix.
    Returns dict | None: exact matching GitHub ref payload when present, or None when the
    ref returns HTTP 404 or only prefix-matched sibling refs exist.
    Raises SyncError on non-404 API failures or unexpected non-ref response shapes.
    """
    expected_ref = f"refs/heads/{branch}"
    try:
        response = api(repository, f"git/ref/heads/{branch}")
    except NotFoundError:
        return None
    if isinstance(response, list):
        for item in response:
            if isinstance(item, dict) and item.get("ref") == expected_ref:
                return item
        return None
    if isinstance(response, dict) and response.get("ref") == expected_ref:
        return response
    raise SyncError(f"Unexpected GitHub ref response for {expected_ref}")


def verify_existing_branch_commit(repository, ref_obj, candidate):
    """Verify an existing upstream-sync branch matches the planned tree and parent SHAs.

    Accepts repository (str): `owner/repo` slug, ref_obj (dict): GitHub ref payload for
    `refs/heads/{branch}`, and candidate (dict): verified planning result from `plan()`.
    Returns str: verified 40-character commit SHA to reuse when creating or resuming the PR.
    Raises SyncError if the ref object is not a valid commit SHA or its commit's tree SHA
    or ordered parents differ from `candidate["tree"]` and `candidate["parents"]`.
    """
    obj = ref_obj.get("object")
    if not isinstance(obj, dict) or obj.get("type") != "commit":
        raise SyncError("Existing upstream-sync branch does not match verified tree/parents")
    existing_sha = obj.get("sha")
    if not isinstance(existing_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", existing_sha):
        raise SyncError("Existing upstream-sync branch does not match verified tree/parents")
    existing_commit = api(repository, f"git/commits/{existing_sha}")
    if not isinstance(existing_commit, dict):
        raise SyncError("Existing upstream-sync branch does not match verified tree/parents")
    tree_obj = existing_commit.get("tree")
    tree_sha = tree_obj.get("sha") if isinstance(tree_obj, dict) else None
    parents = existing_commit.get("parents")
    parent_shas = (
        [p.get("sha") for p in parents if isinstance(p, dict)]
        if isinstance(parents, list)
        else []
    )
    expected_parents = candidate.get("parents", [candidate["base"], candidate["upstream"]])
    if tree_sha != candidate["tree"] or parent_shas != expected_parents:
        raise SyncError("Existing upstream-sync branch does not match verified tree/parents")
    return existing_sha


def require_protection(settings):
    checks = settings.get("required_status_checks") or {}
    contexts = set(checks.get("contexts", []))
    contexts.update(c.get("context") for c in checks.get("checks", []))
    if (
        not checks.get("strict")
        or GATE not in contexts
        or not (settings.get("enforce_admins") or {}).get("enabled")
    ):
        raise SyncError("main must require the downstream gate, strict updates, and administrator enforcement")


def all_green(checks):
    """Gate must succeed; non-gate checks may succeed or skip; pending waits; failures block."""
    if not checks:
        return False
    pending = {"PENDING", "QUEUED", "IN_PROGRESS", "WAITING", "REQUESTED", "EXPECTED"}
    ready = any(
        c.get("name") == GATE and c.get("workflow") == WORKFLOW and c.get("state") == "SUCCESS"
        for c in checks
    )
    for check in checks:
        state = check.get("state")
        is_gate = check.get("name") == GATE and check.get("workflow") == WORKFLOW
        if state in pending:
            ready = False
        elif state == "SUCCESS":
            continue
        elif state == "SKIPPED" and not is_gate:
            continue
        else:
            raise SyncError("A PR check failed, was cancelled, or has an unknown result")
    return ready


def pr_checks(repository, number):
    result = subprocess.run(
        ["gh", "pr", "checks", str(number), "--repo", repository,
         "--json", "name,state,workflow"],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode not in (0, 1, 8):
        raise SyncError("Could not read PR checks")
    if not result.stdout.strip():
        if "no checks reported" in result.stderr.lower():
            return []
        raise SyncError("PR checks returned no readable result")
    checks = json.loads(result.stdout)
    if not isinstance(checks, list):
        raise SyncError("Unexpected PR check response")
    return checks


def verify_refs(repository, number, branch, head, base):
    pr = api(repository, f"pulls/{number}")
    current = api(repository, "branches/main")
    if (
        pr.get("state") != "open" or pr.get("draft") or pr.get("mergeable") is not True
        or pr["base"]["ref"] != "main" or pr["head"]["ref"] != branch
        or pr["base"]["repo"]["full_name"] != repository
        or pr["head"]["repo"]["full_name"] != repository
        or pr["head"]["sha"] != head or current["commit"]["sha"] != base
    ):
        raise SyncError("PR state, mergeability, or base/head changed; manual review required")


def merge_when_green(repository, number, branch, head, base, wait_seconds=2400):
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if all_green(pr_checks(repository, number)):
            verify_refs(repository, number, branch, head, base)
            require_protection(api(repository, "branches/main/protection"))
            # Re-read all checks after state/protection verification.
            if all_green(pr_checks(repository, number)):
                result = api(repository, f"pulls/{number}/merge", {
                    "sha": head, "merge_method": "merge",
                    "commit_message": f"[skip ci]\n\n{COAUTHOR}",
                }, method="PUT")
                if not result.get("merged"):
                    raise SyncError("GitHub refused the merge; PR remains open")
                return result
        time.sleep(15)
    raise SyncError("Checks did not all pass within 40 minutes; PR remains open")


def _sync_metadata(candidate):
    """Build deterministic branch name, commit message, PR title, and PR body for candidate.

    Accepts candidate (dict): verified result from `plan()`.
    Returns tuple[str, str, str, str]: (branch, commit_message, pr_title, pr_body).
    Raises KeyError if required candidate fields are missing.
    """
    lp = candidate["upstream"][:12]
    base = candidate["base"][:12]
    ad = (candidate.get("anydoc_commit") or "")[:12]
    lp_changed = candidate.get("liteparse_changed", True)
    ad_changed = candidate.get("anydoc_changed", False)

    if lp_changed and ad_changed:
        branch = f"automation/upstream-sync/{lp}-{ad}-{base}"
        title = f"Sync upstream LiteParse {lp} + anydoc {ad}"
        subject = f"chore: sync upstream LiteParse {lp} and anydoc {ad}"
        sources = (
            f"Upstreams:\n"
            f"- `run-llama/liteparse@{candidate['upstream']}`\n"
            f"- `firecrawl/anydoc@{candidate['anydoc_commit']}`"
        )
    elif ad_changed:
        branch = f"automation/upstream-sync/anydoc-{ad}-{base}"
        title = f"Sync upstream anydoc {ad}"
        subject = f"chore: sync upstream anydoc {ad}"
        sources = f"Upstream: `firecrawl/anydoc@{candidate['anydoc_commit']}`."
    else:
        branch = f"automation/upstream-sync/{lp}-{base}"
        title = f"Sync upstream LiteParse {lp}"
        subject = f"chore: sync upstream LiteParse {lp}"
        sources = f"Upstream: `run-llama/liteparse@{candidate['upstream']}`."

    commit_message = f"{subject}\n\n{COAUTHOR}"
    body = (
        f"{sources}\n\n"
        "Upstream-owned paths mirror the latest upstream snapshot. "
        "Protected downstream code, workflows, and configs retain their exact base trees. "
        "The downstream ignore rule is preserved. "
        "Heavy downstream CI jobs are skipped for verified upstream-sync PRs; "
        "automatic merge requires the downstream gate to succeed and unchanged "
        "base/head commits."
    )
    return branch, commit_message, title, body


def _close_stale_sync_pr(repository, pr, reason):
    """Post a brief superseding note and close a stale open upstream-sync PR.

    Accepts repository (str), pr (dict): GitHub PR object, and reason (str): comment body.
    Returns None.
    Raises SyncError if the GitHub API requests fail.
    """
    number = pr["number"]
    api(repository, f"issues/{number}/comments", {"body": reason}, method="POST")
    api(repository, f"pulls/{number}", {"state": "closed"}, method="PATCH")


def _push_local_sync_branch(root, repository, branch, candidate, commit_message):
    """Create a local verified commit for candidate and push it to GitHub using GH_TOKEN.

    Accepts root (Path), repository (str), branch (str), candidate (dict), and commit_message (str).
    Returns str: pushed 40-character commit SHA verified on GitHub.
    Raises SyncError if commit creation, authenticated push, or remote verification fails.
    """
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        raise SyncError("Set the separately approved UPSTREAM_SYNC_TOKEN repository secret")
    commit_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": BOT_NAME,
        "GIT_AUTHOR_EMAIL": BOT_EMAIL,
        "GIT_COMMITTER_NAME": BOT_NAME,
        "GIT_COMMITTER_EMAIL": BOT_EMAIL,
    }
    commit_args = ["commit-tree", candidate["tree"]]
    for parent in candidate["parents"]:
        commit_args.extend(["-p", parent])
    head_sha = git(
        root, *commit_args, data=commit_message.encode("utf-8"), env=commit_env
    ).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        raise SyncError("Expected a SHA-1 Git commit from commit-tree")

    basic = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    remote_url = f"https://github.com/{repository}.git"
    push_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            f"http.https://github.com/.extraheader=AUTHORIZATION: basic {basic}",
            "push",
            "--no-verify",
            remote_url,
            f"{head_sha}:refs/heads/{branch}",
        ],
        input=b"",
        capture_output=True,
        timeout=60,
        env=push_env,
    )
    if result.returncode:
        raise SyncError("Git push of verified upstream-sync branch failed")

    pushed_ref = find_existing_ref(repository, branch)
    if pushed_ref is None:
        raise SyncError("Pushed upstream-sync branch could not be verified on GitHub")
    return verify_existing_branch_commit(repository, pushed_ref, candidate)


def automate(root, base, upstream, anydoc_mirror=None, anydoc_commit="HEAD"):
    """Publish a verified upstream-sync PR and merge it when the gate and guards pass.

    Accepts root (Path): repository root, base (str): base commit ref on main,
    upstream (str): upstream LiteParse commit ref, and optional anydoc_mirror and
    anydoc_commit for firecrawl/anydoc.
    Returns None after creating (or recovering/superseding) and merging the sync PR,
    or exiting early when no upstream-owned files changed.
    Raises SyncError if environment guards, branch protection, tree/ref verification,
    PR publication, or check/merge gates fail.
    """
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise SyncError("Live automation is restricted to Glassbox GitHub Actions")
    if not os.environ.get("GH_TOKEN"):
        raise SyncError("Set the separately approved UPSTREAM_SYNC_TOKEN repository secret")
    repository = REPOSITORY
    require_protection(api(repository, "branches/main/protection"))
    metadata = api(repository)
    if metadata.get("default_branch") != "main" or not metadata.get("allow_merge_commit"):
        raise SyncError("Expected main and merge-commit support")

    query = urlencode({"state": "open", "base": "main", "per_page": 100})
    pages = api(repository, f"pulls?{query}", paginate=True)
    open_sync_prs = [
        pr for page in pages for pr in page
        if pr["head"]["ref"].startswith("automation/upstream-sync/")
    ]

    candidate = plan(
        root, base, upstream,
        anydoc_mirror=anydoc_mirror, anydoc_commit=anydoc_commit,
    )
    if api(repository, "branches/main")["commit"]["sha"] != candidate["base"]:
        raise SyncError("main moved during planning")
    if not candidate["changed"]:
        for stale in open_sync_prs:
            _close_stale_sync_pr(
                repository,
                stale,
                "Closing stale upstream-sync PR because `main` already matches upstream.",
            )
        print("No upstream-owned file changes")
        return

    branch, commit_message, pr_title, pr_body = _sync_metadata(candidate)
    matching_pr = None
    for open_pr in open_sync_prs:
        if open_pr["head"]["ref"] == branch and matching_pr is None:
            matching_pr = open_pr
        else:
            _close_stale_sync_pr(
                repository,
                open_pr,
                f"Superseded by upstream sync branch `{branch}`.",
            )

    if matching_pr is not None:
        existing_ref = find_existing_ref(repository, branch)
        if existing_ref is None:
            raise SyncError("Matching open upstream-sync PR branch is missing")
        head_sha = verify_existing_branch_commit(repository, existing_ref, candidate)
        pr = matching_pr
        print(f"Reusing {pr['html_url']}", flush=True)
    else:
        existing_ref = find_existing_ref(repository, branch)
        if existing_ref is not None:
            head_sha = verify_existing_branch_commit(repository, existing_ref, candidate)
        elif not candidate["anydoc_changed"]:
            # Confirm the fork network can resolve the upstream parent before any write.
            api(repository, f"git/commits/{candidate['upstream']}")
            tree = api(repository, "git/trees", {
                "base_tree": candidate["upstream_tree"], "tree": candidate["overlays"],
            }, method="POST")
            if tree["sha"] != candidate["tree"]:
                raise SyncError("GitHub tree differs from the verified local tree")
            commit = api(repository, "git/commits", {
                "message": commit_message,
                "tree": tree["sha"], "parents": candidate["parents"],
            }, method="POST")
            api(repository, "git/refs", {
                "ref": f"refs/heads/{branch}", "sha": commit["sha"],
            }, method="POST")
            head_sha = commit["sha"]
        else:
            head_sha = _push_local_sync_branch(
                root, repository, branch, candidate, commit_message
            )

        pr = api(repository, "pulls", {
            "title": pr_title,
            "base": "main",
            "head": branch,
            "body": pr_body,
        }, method="POST")
        print(f"Created {pr['html_url']}", flush=True)

    merge_when_green(repository, pr["number"], branch, head_sha, candidate["base"])
    print(f"Merged {pr['html_url']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "automate"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--anydoc-mirror", type=Path, default=None)
    parser.add_argument("--anydoc-commit", default="HEAD")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(
                plan(
                    ROOT,
                    args.base,
                    args.upstream,
                    anydoc_mirror=args.anydoc_mirror,
                    anydoc_commit=args.anydoc_commit,
                ),
                indent=2,
            ))
        else:
            automate(
                ROOT,
                args.base,
                args.upstream,
                anydoc_mirror=args.anydoc_mirror,
                anydoc_commit=args.anydoc_commit,
            )
    except (SyncError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        parser.exit(1, f"Upstream sync stopped: {error}\n")


if __name__ == "__main__":
    main()
