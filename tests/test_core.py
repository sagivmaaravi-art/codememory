"""Unit tests for the core layers (no git required)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from codememory.core.embeddings import HashingEmbedder
from codememory.core.parser import PythonParser
from codememory.llm.utils import extract_decisions, reverted_sha
from codememory.models import ChangeEvent, DecisionKind, DecisionNode, NodeKind
from codememory.query.decay import compute_staleness, decision_staleness, verdict
from codememory.query.engine import parse_time_hint, wants_validity
from codememory.storage.vector_store import SqliteVectorStore
from codememory.utils.config import DecayConfig

NOW = datetime(2026, 6, 12, tzinfo=timezone.utc)
SHA = "a" * 40


def ev(subject: str, body: str = "", ts: datetime = NOW,
       files: list[str] | None = None) -> ChangeEvent:
    return ChangeEvent(id=SHA, author="Dev", timestamp=ts, subject=subject,
                       body=body, files=files or ["app/x.py"])


# --- parser -------------------------------------------------------------------
SRC = '''"""Module doc."""
import json
from os import path


def top(a: int) -> int:
    """Adds via helper."""
    return helper(a)


def helper(x):
    return x + 1


class Greeter:
    def greet(self, name):
        return f"hi {name}"
'''


def test_parser_extracts_entities_and_edges():
    parsed = PythonParser().parse(SRC, "pkg/mod.py")
    names = {n.name for n in parsed.nodes}
    assert {"top", "helper", "Greeter", "Greeter.greet"} <= names
    kinds = {n.kind for n in parsed.nodes}
    assert NodeKind.FILE in kinds and NodeKind.CLASS in kinds
    file_node = next(n for n in parsed.nodes if n.kind == NodeKind.FILE)
    assert any(p == file_node.id for p, _ in parsed.contains)
    assert any(callee == "helper" for _, callee in parsed.calls)
    assert {"json", "os"} <= {m for _, m in parsed.imports}
    fn = next(n for n in parsed.nodes if n.name == "top")
    assert "helper" in fn.snippet and fn.docstring


def test_parser_survives_syntax_errors():
    parsed = PythonParser().parse("def broken(:\n  pass", "bad.py")
    assert len(parsed.nodes) == 1
    assert parsed.nodes[0].kind == NodeKind.FILE


# --- decay ----------------------------------------------------------------------
def test_staleness_matches_spec_formula():
    cfg = DecayConfig()
    year_old = NOW - timedelta(days=365)
    assert compute_staleness(last_validated=year_old, now=NOW,
                             churn_rate=0.0, cfg=cfg) == pytest.approx(0.4)
    assert compute_staleness(last_validated=NOW, now=NOW,
                             churn_rate=1.0, cfg=cfg) == pytest.approx(0.6)
    assert compute_staleness(last_validated=year_old, now=NOW,
                             churn_rate=1.0, cfg=cfg) == 1.0  # capped


def test_staleness_monotonic_in_age():
    vals = [compute_staleness(last_validated=NOW - timedelta(days=d), now=NOW,
                              churn_rate=0.2) for d in (0, 90, 180, 365)]
    assert vals == sorted(vals)


def test_verdict_thresholds():
    assert verdict(0.1) == "likely still valid"
    assert "review" in verdict(0.5)
    assert "stale" in verdict(0.9)


def test_decision_staleness_superseded_and_workaround():
    base = DecisionNode(id="d1", summary="s", rationale="r" * 20,
                        created_at=NOW, source_commit=SHA)
    sup = base.model_copy(update={"superseded_by": "d2"})
    assert decision_staleness(sup, now=NOW, post_activity=0.0) == 1.0
    wk = base.model_copy(update={"decision_kind": DecisionKind.WORKAROUND})
    assert decision_staleness(wk, now=NOW, post_activity=0.0) == pytest.approx(0.2)
    drifted = decision_staleness(base, now=NOW, post_activity=5.0)
    assert drifted > decision_staleness(base, now=NOW, post_activity=0.0)


# --- rationale heuristics -----------------------------------------------------
def test_alternative_marker_and_alternatives_capture():
    [d] = extract_decisions(ev("Use in-process LRU instead of Redis",
                               "Simpler ops story."))
    assert d.decision_kind == DecisionKind.ALTERNATIVE
    assert any("redis" in a.lower() for a in d.alternatives)
    assert d.extraction == "heuristic"


def test_tradeoff_takes_priority_and_captures_tradeoffs():
    [d] = extract_decisions(ev(
        "refactor: replace Redis cache with in-process LRU",
        "Decided to drop Redis instead of tuning it — deployment simplicity "
        "outweighed multi-node consistency.\n\nTradeoff: per-process cache only."))
    assert d.decision_kind == DecisionKind.TRADEOFF
    assert d.tradeoffs
    assert d.confidence >= 0.85


def test_revert_detection():
    [d] = extract_decisions(ev('Revert "add redis cache"',
                               "This reverts commit abc1234abcdef."))
    assert d.decision_kind == DecisionKind.REVERT
    assert reverted_sha(ev("x", "This reverts commit abc1234abcdef.")) \
        == "abc1234abcdef"


def test_workaround_and_plain_commits():
    [d] = extract_decisions(ev("Patch token refresh race",
                               "Temporary hack until SDK 2.0 lands."))
    assert d.decision_kind == DecisionKind.WORKAROUND
    assert extract_decisions(ev("Fix typo in README")) == []


# --- embeddings ------------------------------------------------------------------
def test_hashing_embedder_is_deterministic_and_semantic_ish():
    emb = HashingEmbedder(dim=256)
    v = emb.embed(["redis cache eviction policy", "redis cache",
                   "banana smoothie recipe"])
    assert v.shape == (3, 256)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])
    again = emb.embed(["redis cache"])
    assert np.allclose(v[1], again[0])


# --- temporal query parsing -----------------------------------------------------
def test_parse_quarter_month_year_and_validity():
    tr = parse_time_hint("the cache refactor in Q3 2025, still valid?", now=NOW)
    assert tr and tr.label == "Q3 2025"
    assert tr.start == datetime(2025, 7, 1, tzinfo=timezone.utc)
    assert tr.end == datetime(2025, 10, 1, tzinfo=timezone.utc)
    assert tr.contains(datetime(2025, 9, 14, tzinfo=timezone.utc))

    tm = parse_time_hint("what changed in March 2024?", now=NOW)
    assert tm and tm.start.month == 3 and tm.end.month == 4

    ty = parse_time_hint("decisions made in 2025", now=NOW)
    assert ty and ty.label == "2025" and ty.end.year == 2026

    assert parse_time_hint("why do we use sqlite", now=NOW) is None
    assert wants_validity("is it still valid?")
    assert wants_validity("is that approach outdated by now")
    assert not wants_validity("why was redis dropped")


# --- vector store -----------------------------------------------------------------
def test_sqlite_vector_store_roundtrip(tmp_path):
    store = SqliteVectorStore(tmp_path / "v.db")
    emb = HashingEmbedder(dim=64)
    texts = ["redis cache layer", "auth token refresh", "sqlite storage"]
    vecs = emb.embed(texts)
    store.add("code", ["a", "b", "c"], texts, vecs,
              [{"path": p} for p in ("x.py", "y.py", "z.py")],
              ["x.py", "y.py", "z.py"])
    hits = store.search("code", emb.embed(["redis caching"])[0], k=2)
    assert hits and hits[0].id == "a"
    assert store.count("code") == 3
    assert store.delete_by_path("code", ["y.py"]) == 1
    assert store.count("code") == 2
    assert store.search("missing", vecs[0], k=2) == []
    store.close()
