"""End-to-end tests over a real (temporary) git repository."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from codememory import CodeMemory
from codememory.updates.delta_processor import DeltaProcessor


def git(repo: Path, *args: str, when: str | None = None) -> None:
    env = dict(os.environ)
    if when:
        env["GIT_AUTHOR_DATE"] = when
        env["GIT_COMMITTER_DATE"] = when
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=dev@example.com",
         "-c", "user.name=Dev One", *args],
        check=True, capture_output=True, env=env)


def write(repo: Path, rel: str, content: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


@pytest.fixture()
def demo_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "proj"
    repo.mkdir()
    git(repo, "init", "-b", "main")

    write(repo, "app/db.py", "def connect():\n    'sqlite connection'\n    return 'sqlite'\n")
    write(repo, "app/util.py", "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n")
    write(repo, "main.py", "from app import db\n\nif __name__ == '__main__':\n    db.connect()\n")
    git(repo, "add", "."); git(
        repo, "commit", "-m",
        "Add storage layer\n\nChose SQLite over Postgres because the tool is "
        "local-first and must be zero-config. Revisit if multi-user lands.",
        when="2025-03-10T10:00:00 +0000")

    write(repo, "app/cache.py",
          "import redis\n\ndef get_cache():\n    return redis.Redis()\n")
    git(repo, "add", "."); git(
        repo, "commit", "-m",
        "Add Redis cache because results must be shared across processes",
        when="2025-06-02T10:00:00 +0000")

    write(repo, "app/cache.py",
          "from functools import lru_cache\n\n@lru_cache(maxsize=512)\n"
          "def get_cached(key):\n    return key\n")
    git(repo, "add", "."); git(
        repo, "commit", "-m",
        "refactor: replace Redis cache with in-process LRU\n\n"
        "Decided to drop Redis instead of tuning it — deployment simplicity "
        "outweighed multi-node consistency.\n\nTradeoff: per-process cache only.",
        when="2025-09-14T10:00:00 +0000")

    write(repo, "app/auth.py",
          "def refresh_token(tok):\n    # retry twice\n    return tok\n")
    git(repo, "add", "."); git(
        repo, "commit", "-m",
        "Patch token refresh race\n\nTemporary hack until SDK 2.0 lands; "
        "remove the double-retry workaround then.",
        when="2026-01-10T10:00:00 +0000")
    return repo


def test_full_pipeline_and_temporal_validity_query(demo_repo: Path):
    cm, stats = CodeMemory.init(demo_repo)
    try:
        assert stats.files >= 5 and stats.commits == 4 and stats.decisions >= 3

        res = cm.query("Why was Redis dropped?")
        text = res.to_text().lower()
        assert res.decisions
        assert "simplicity" in text and "redis" in text

        res2 = cm.query(
            "What was the reasoning behind the cache refactor in Q3 2025 "
            "and is it still valid?")
        assert res2.time_range and res2.time_range.label == "Q3 2025"
        assert res2.validity_requested
        top = res2.decisions[0]
        assert top.in_range and top.decision.created_at.month == 9
        assert 0.0 <= top.staleness <= 1.0 and top.verdict
        assert any("cache" in f for f in top.files)

        entries = cm.status()
        assert entries and all(e.verdict for e in entries)
        assert {e.path for e in entries} >= {"app/cache.py", "app/db.py"}

        md = cm.onboard("backend engineer")
        assert "Decision timeline" in md and "2025 Q3" in md and "mermaid" in md

        assert cm.history.get_meta("last_indexed_sha")
    finally:
        cm.close()


def test_incremental_update_and_working_tree(demo_repo: Path):
    cm, _ = CodeMemory.init(demo_repo)
    try:
        before = cm.history.commit_count()
        write(demo_repo, "app/cache.py",
              "from functools import lru_cache\n\n@lru_cache(maxsize=2048)\n"
              "def get_cached(key):\n    return key\n")
        git(demo_repo, "add", "."); git(
            demo_repo, "commit", "-m",
            "perf: bump LRU size because hit rate was too low",
            when="2026-06-10T10:00:00 +0000")

        up = cm.update()
        assert up.new_commits == 1 and not up.full_reindex
        assert up.reindexed_files == 1 and cm.history.commit_count() == before + 1
        res = cm.query("why was the LRU size changed")
        assert any("hit rate" in f.decision.rationale for f in res.decisions)

        # uncommitted edit -> resurrection, no new history
        write(demo_repo, "app/util.py",
              "def clamp(x, lo, hi):\n    'clamp helper'\n"
              "    return max(lo, min(x, hi))\n")
        wt = DeltaProcessor(cm).process_working_tree(["app/util.py"])
        assert wt.reindexed_files == 1
        node = next(d for _, d in cm.graph.nodes(data=True)
                    if d.get("path") == "app/util.py" and d.get("kind") == "file")
        assert node["staleness"] == 0.0
        assert cm.history.commit_count() == before + 1
    finally:
        cm.close()


def test_open_requires_index(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        CodeMemory.open(tmp_path)
