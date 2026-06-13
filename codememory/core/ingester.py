"""Git metadata ingestion.

Uses the git CLI via subprocess (one ``git log`` pass for the whole history)
rather than GitPython — fewer deps, identical data. Optionally enriches merge
commits with PR descriptions from the GitHub API when a token is configured.
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from pathlib import Path

from ..models import ChangeEvent, parse_dt

RECORD_SEP = "\x1e"
FIELD_SEP = "\x1f"
_NUMSTAT_RE = re.compile(r"^(\d+|-)\t(\d+|-)\t(.+)$")
_RENAME_BRACE_RE = re.compile(r"\{[^{}]*? => ([^{}]*?)\}")


class GitError(RuntimeError):
    pass


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout


def is_git_repo(repo: Path) -> bool:
    try:
        _git(repo, "rev-parse", "--git-dir")
        return True
    except (GitError, FileNotFoundError):
        return False


def head_sha(repo: Path) -> str | None:
    try:
        return _git(repo, "rev-parse", "HEAD").strip() or None
    except GitError:
        return None


def diff_paths(repo: Path, ref: str = "HEAD") -> list[str]:
    """Files changed relative to ``ref``: staged + unstaged + untracked.

    Designed for the pre-commit / CI guard. ``ref=HEAD`` answers "what is this
    commit/PR about to change?"; an explicit ``ref`` (e.g. ``origin/main``)
    answers "what does this branch change?".
    """
    if not is_git_repo(repo):
        return []
    paths: set[str] = set()
    for args in (("diff", "--name-only", ref),
                 ("diff", "--name-only", "--staged"),
                 ("ls-files", "--others", "--exclude-standard")):
        try:
            out = _git(repo, *args)
        except GitError:
            continue
        for line in out.splitlines():
            line = line.strip()
            if line:
                paths.add(normalize_path(line))
    return sorted(paths)


def normalize_path(p: str) -> str:
    p = _RENAME_BRACE_RE.sub(r"\1", p)
    if " => " in p:
        p = p.split(" => ", 1)[1]
    p = p.strip().replace("//", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def read_commits(repo: Path, since_sha: str | None = None) -> list[ChangeEvent]:
    """All commits (oldest first), each with touched files + diff stats."""
    if not is_git_repo(repo):
        return []
    fmt = f"{RECORD_SEP}%H{FIELD_SEP}%an{FIELD_SEP}%ae{FIELD_SEP}%aI{FIELD_SEP}%s{FIELD_SEP}%b"
    args = ["log", "--reverse", "--no-color", f"--pretty=format:{fmt}", "--numstat"]
    if since_sha:
        args.append(f"{since_sha}..HEAD")
    try:
        out = _git(repo, *args)
    except GitError:
        return []  # empty repo / bad range

    events: list[ChangeEvent] = []
    for block in out.split(RECORD_SEP):
        if not block.strip():
            continue
        parts = block.split(FIELD_SEP)
        if len(parts) < 6:
            continue
        sha, author, email, iso_ts, subject = (p.strip("\n") for p in parts[:5])
        lines = parts[5].split("\n")

        # trailing contiguous numstat block (blank lines included); the rest is body
        j = len(lines)
        while j > 0 and (not lines[j - 1].strip() or _NUMSTAT_RE.match(lines[j - 1])):
            j -= 1
        files: list[str] = []
        ins = dels = 0
        for ln in lines[j:]:
            m = _NUMSTAT_RE.match(ln)
            if not m:
                continue
            a, d, path = m.groups()
            files.append(normalize_path(path))
            if a.isdigit():
                ins += int(a)
            if d.isdigit():
                dels += int(d)
        body = "\n".join(lines[:j]).strip()
        try:
            ts = parse_dt(iso_ts)
        except ValueError:
            continue
        events.append(ChangeEvent(
            id=sha, author=author, email=email, timestamp=ts,
            subject=subject, body=body, files=files,
            insertions=ins, deletions=dels,
        ))
    return events


# --------------------------------------------------------------------------
# Optional: GitHub PR enrichment (merge commit -> PR body), off by default.
# --------------------------------------------------------------------------
_REMOTE_RE = re.compile(r"github\.com[:/]+([^/]+)/([^/.]+)")


def fetch_pr_bodies(repo: Path, token: str, max_prs: int = 100) -> dict[str, str]:
    """Map merge_commit_sha -> PR title+body for closed PRs. Best effort."""
    try:
        remote = _git(repo, "remote", "get-url", "origin").strip()
    except GitError:
        return {}
    m = _REMOTE_RE.search(remote)
    if not m:
        return {}
    owner, name = m.group(1), m.group(2)
    url = (f"https://api.github.com/repos/{owner}/{name}/pulls"
           f"?state=closed&per_page={min(max_prs, 100)}&sort=updated&direction=desc")
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "codememory",
    })
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:  # noqa: S310
            prs = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}
    out: dict[str, str] = {}
    for pr in prs:
        sha = pr.get("merge_commit_sha")
        if sha:
            out[sha] = f"{pr.get('title', '')}\n\n{pr.get('body') or ''}".strip()
    return out


def enrich_with_prs(repo: Path, events: list[ChangeEvent], token: str,
                    max_prs: int = 100) -> int:
    bodies = fetch_pr_bodies(repo, token, max_prs)
    enriched = 0
    for ev in events:
        extra = bodies.get(ev.id)
        if extra and extra not in ev.body:
            ev.body = (ev.body + "\n\n[PR] " + extra).strip()
            enriched += 1
    return enriched
