"""Tests for the critique-driven revision: coverage, gaps, annotate, check,
calibration, graph freshness, confidence decay, diagnostics, and the web view.

Reuses the git/write helpers and the structure of the integration suite but
builds purpose-shaped repos for each new capability.
"""
from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from codememory import CodeMemory
from codememory.llm.utils import extract_decisions, near_miss_score
from codememory.models import ChangeEvent, DecisionKind, DecisionNode
from codememory.onboarding import webview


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
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    r.mkdir()
    git(r, "init", "-b", "main")
    write(r, "app/__init__.py", "")
    write(r, "app/db.py", "import sqlite3\n\n\ndef connect(p=':memory:'):\n    return sqlite3.connect(p)\n")
    write(r, "app/cache.py", "def get_cached(key):\n    return key\n")
    write(r, "main.py", "from app import db, cache\n\n\ndef run():\n    return db.connect(), cache.get_cached('k')\n")
    git(r, "add", ".")
    git(r, "commit", "-m",
        "Add storage on SQLite\n\nChose SQLite over Postgres because the tool "
        "is local-first and must be zero-config. Revisit if multi-user lands.",
        when="2025-03-10T10:00:00 +0000")

    write(r, "app/cache.py",
          "from functools import lru_cache\n\n\n@lru_cache(maxsize=512)\n"
          "def get_cached(key):\n    return key\n")
    git(r, "add", ".")
    git(r, "commit", "-m",
        "refactor: replace Redis cache with in-process LRU\n\n"
        "Decided to drop Redis instead of tuning it — deployment simplicity "
        "outweighed multi-node consistency.\n\nTradeoff: per-process cache only.",
        when="2025-09-14T10:00:00 +0000")

    # A deliberate near-miss: intent verbs + a real body, but no explicit
    # rationale language the heuristic can latch onto.
    write(r, "app/auth.py", "def refresh(tok):\n    return tok\n")
    git(r, "add", ".")
    git(r, "commit", "-m",
        "Rework the auth refresh path\n\nRestructured the retry handling and "
        "cleaned up the token lifecycle across the module entirely.",
        when="2026-01-10T10:00:00 +0000")
    return r


# --- coverage & gaps (action 2) ----------------------------------------------
def test_init_reports_extraction_coverage(repo: Path):
    cm, stats = CodeMemory.init(repo)
    try:
        assert stats.commits == 3
        assert stats.decision_commits == 2          # SQLite + LRU, not the rework
        assert stats.extraction_rate == pytest.approx(2 / 3, abs=0.01)
    finally:
        cm.close()


def test_gaps_surfaces_the_near_miss(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        report = cm.gaps()
        assert report.total_commits == 3
        assert report.decision_commits == 2
        assert report.near_miss_total >= 1
        subjects = [ev.subject for _, ev in report.near_misses]
        assert any("auth refresh" in s for s in subjects)
        assert all(score > 0 for score, _ in report.near_misses)
    finally:
        cm.close()


def test_near_miss_score_zero_for_extracted_and_trivial():
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    extracted = ChangeEvent(id="a" * 40, timestamp=now,
                            subject="refactor x because perf mattered",
                            body="we chose A instead of B", files=["x.py"])
    assert extract_decisions(extracted)               # it does extract
    assert near_miss_score(extracted) == 0.0          # so not a gap
    trivial = ChangeEvent(id="b" * 40, timestamp=now, subject="typo", files=["x.py"])
    assert near_miss_score(trivial) == 0.0


# --- manual annotation (action 3) --------------------------------------------
def test_annotate_creates_linked_validated_decision(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        before = cm.history.decision_count()
        d = cm.annotate(
            files=["app/auth.py"],
            summary="Double-retry on token refresh",
            rationale="SDK 1.x loses the race under concurrent refresh.",
            kind="workaround", alternatives=["tune the SDK"])
        assert cm.history.decision_count() == before + 1
        assert d.extraction == "manual"
        assert d.validated_at is not None
        assert d.decision_kind == DecisionKind.WORKAROUND
        # queryable and linked to the file
        res = cm.query("token refresh retry")
        assert any("Double-retry" in f.decision.summary for f in res.decisions)
        check = cm.check_paths(["app/auth.py"])
        assert any("Double-retry" in i.decision.summary for i in check.impacts)
    finally:
        cm.close()


# --- pre-commit / CI guard (action 4) ----------------------------------------
def test_check_paths_flags_touched_decisions(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        # cache.py carries the LRU tradeoff decision
        report = cm.check_paths(["app/cache.py"])
        assert report.impacts
        assert any("LRU" in i.decision.summary or "Redis" in i.decision.summary
                   for i in report.impacts)
        # a path with no node in the graph carries no decisions
        clean = cm.check_paths(["docs/nonexistent.py"])
        assert clean.impacts == []
        assert clean.worst_risk == "none"
    finally:
        cm.close()


def test_check_diff_reads_working_tree(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        # edit + stage the decision-bearing file
        write(repo, "app/cache.py",
              "from functools import lru_cache\n\n\n@lru_cache(maxsize=4096)\n"
              "def get_cached(key):\n    return key\n")
        git(repo, "add", "app/cache.py")
        report = cm.check_diff("HEAD")
        assert "app/cache.py" in report.changed
        assert any("cache" in i.file for i in report.impacts)
    finally:
        cm.close()


# --- calibration (action 6) --------------------------------------------------
def test_calibration_persists_and_locks_validated(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        assert cm.cfg.decay.calibrated is False
        ids = [d.id for d in cm.decisions()][:1]
        cm.apply_calibration(fresh_below=0.30, stale_above=0.65, validated=ids)
        assert cm.cfg.decay.calibrated is True
        assert cm.cfg.decay.fresh_below == 0.30
        assert cm.cfg.decay.stale_above == 0.65
        # persisted to disk
        reopened = CodeMemory.open(repo)
        assert reopened.cfg.decay.calibrated is True
        assert reopened.cfg.decay.fresh_below == 0.30
        validated = [d for d in reopened.decisions() if d.validated_at]
        assert len(validated) == 1
        reopened.close()
    finally:
        cm.close()


# --- confidence decay (missing-feature #3) -----------------------------------
def test_effective_confidence_decays_by_age_and_source():
    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    heuristic = DecisionNode(id="h", summary="s", rationale="r" * 20,
                             created_at=old, confidence=0.9, extraction="heuristic")
    llm = heuristic.model_copy(update={"extraction": "llm"})
    manual = heuristic.model_copy(update={"extraction": "manual"})
    eff_h = heuristic.effective_confidence(now=now)
    eff_l = llm.effective_confidence(now=now)
    assert eff_h < 0.9                       # heuristic decays
    assert eff_l > eff_h                      # llm decays less (higher floor)
    assert manual.effective_confidence(now=now) == 0.9   # manual exempt
    # validated is also exempt regardless of source
    val = heuristic.model_copy(update={"validated_at": now})
    assert val.effective_confidence(now=now) == 0.9


# --- graph freshness (action 7) ----------------------------------------------
def test_graph_freshness_zero_after_full_index(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        fresh = cm.graph_freshness()
        assert fresh.commits_since_full == 0
        assert fresh.unresolved_nodes == 0
        assert fresh.drift == 0.0
        assert fresh.recommend_reindex is False
    finally:
        cm.close()


def test_incremental_update_tracks_commits_since_full(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        write(repo, "app/cache.py",
              "from functools import lru_cache\n\n\n@lru_cache(maxsize=8192)\n"
              "def get_cached(key):\n    return key\n")
        git(repo, "add", "."); git(
            repo, "commit", "-m", "perf: bump LRU because hit rate was low",
            when="2026-06-10T10:00:00 +0000")
        up = cm.update()
        assert not up.full_reindex
        fresh = cm.graph_freshness()
        assert fresh.commits_since_full == 1
    finally:
        cm.close()


def test_full_reindex_floor_triggers(repo: Path):
    # With full_reindex_every=1, the very next commit forces a full reindex.
    cm, _ = CodeMemory.init(repo, full_reindex_every=1)
    try:
        write(repo, "app/db.py",
              "import sqlite3\n\n\ndef connect(p=':memory:'):\n    'docstring'\n"
              "    return sqlite3.connect(p)\n")
        git(repo, "add", "."); git(
            repo, "commit", "-m", "tweak db", when="2026-06-11T10:00:00 +0000")
        up = cm.update()
        assert up.full_reindex is True
        assert cm.graph_freshness().commits_since_full == 0   # reset by full
    finally:
        cm.close()


# --- zero-result diagnosis (action 8) ----------------------------------------
def test_diagnose_explains_empty_results(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        res = cm.query("xyzzy plugh frobnicate quux nonexistent")
        if not res.decisions and not res.code:
            msg = cm.diagnose(res)
            assert "decision" in msg.lower()
            assert len(msg) > 20
    finally:
        cm.close()


def test_diagnose_on_zero_decision_index(tmp_path: Path):
    r = tmp_path / "nodec"
    r.mkdir()
    git(r, "init", "-b", "main")
    write(r, "a.py", "x = 1\n")
    git(r, "add", "."); git(r, "commit", "-m", "init")
    cm, stats = CodeMemory.init(r)
    try:
        assert stats.decisions == 0
        res = cm.query("zzz qqq nonsense token")
        msg = cm.diagnose(res)
        assert "no decisions" in msg.lower()
        assert "gaps" in msg or "annotate" in msg
    finally:
        cm.close()


# --- web view (action 9) -----------------------------------------------------
def test_build_html_is_self_contained(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        html = webview.build_html(cm)
        assert "<!doctype html>" in html.lower()
        assert cm.repo.name in html
        assert "Redis" in html                    # a decision made it in
        # self-contained: no external script/style/link fetches
        head = html.split("generated by CodeMemory")[0]
        assert "src=\"http" not in head
        assert "href=\"http" not in head
        assert "<script" in html                  # interactivity is inline
    finally:
        cm.close()


# --- knowledge map (action 5) ------------------------------------------------
def test_knowledge_map_uses_decisions_not_imports(repo: Path):
    cm, _ = CodeMemory.init(repo)
    try:
        md = cm.onboard("engineer")
        assert "Knowledge map" in md
        assert "mermaid" in md
        # decision-bearing files should be labeled with a decision count
        assert "decision" in md.split("Knowledge map")[1][:1200]
    finally:
        cm.close()
