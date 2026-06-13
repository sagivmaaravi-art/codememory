"""The unified facade. ``CodeMemory.init(repo)`` builds the index;
``CodeMemory.open(repo)`` attaches to an existing one. Everything the CLI/API
exposes routes through this class.

Index layout (all local, all inside the repo):
    <repo>/.codememory/
        config.yaml    user-tunable knobs
        history.db     commits + decisions + meta   (temporal layer)
        graph.db       nodes + typed edges          (graph layer)
        vectors.db     embeddings                   (vector layer)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import networkx as nx

from ..core.embeddings import Embedder, get_embedder
from ..core.graph_builder import build_graph, out_neighbors
from ..core.ingester import enrich_with_prs, head_sha, is_git_repo, read_commits
from ..core.parser import ParseResult, get_parser_for
from ..models import ChangeEvent, DecisionNode, EdgeKind, NodeKind
from ..query.decay import (StalenessEntry, compute_staleness, decision_staleness,
                          staleness_report, verdict)
from ..query.engine import QueryEngine, QueryResult
from ..query.retriever import HybridRetriever
from .graph_store import GraphStore
from .history_db import HistoryDB
from .vector_store import SqliteVectorStore
from ..utils.config import INDEX_DIR, CodeMemoryConfig
from ..utils.helpers import discover_files, read_text_safe
from ..models import utcnow

META_LAST_SHA = "last_indexed_sha"
META_INDEXED_AT = "indexed_at"
META_FULL_REINDEX_AT = "full_reindex_at"        # ISO ts of last full ingest
META_FULL_REINDEX_SHA = "full_reindex_sha"      # head sha at last full ingest
META_COMMITS_SINCE_FULL = "commits_since_full"  # incremental commits folded in since
META_UNRESOLVED_NODES = "unresolved_nodes"      # nodes added incrementally w/o inbound edges


@dataclass
class GapReport:
    """Commits where rationale likely exists but extraction missed it."""
    total_commits: int
    decision_commits: int
    near_misses: list[tuple[float, ChangeEvent]]
    near_miss_total: int

    @property
    def extraction_rate(self) -> float:
        return round(self.decision_commits / self.total_commits, 3) if self.total_commits else 0.0


@dataclass
class DecisionImpact:
    file: str
    decision: DecisionNode
    verdict: str
    risk: str  # "superseded" | "high" | "medium" | "low"


@dataclass
class CheckReport:
    changed: list[str]
    impacts: list[DecisionImpact]

    @property
    def worst_risk(self) -> str:
        order = ["superseded", "high", "medium", "low"]
        for level in order:
            if any(i.risk == level for i in self.impacts):
                return level
        return "none"

    @property
    def should_warn(self) -> bool:
        return self.worst_risk in ("superseded", "high")


@dataclass
class GraphFreshness:
    commits_since_full: int
    unresolved_nodes: int
    last_full_reindex: str | None
    drift: float
    recommend_reindex: bool


@dataclass
class IngestStats:
    files: int
    nodes: int
    commits: int
    decisions: int
    duration_s: float
    decision_commits: int = 0  # commits that yielded >=1 decision

    @property
    def extraction_rate(self) -> float:
        """Fraction of commits that produced at least one decision."""
        return round(self.decision_commits / self.commits, 3) if self.commits else 0.0


class CodeMemory:
    """Hybrid vector + graph + temporal memory for one repository."""

    def __init__(self, repo: Path, cfg: CodeMemoryConfig) -> None:
        self.repo = Path(repo).resolve()
        self.cfg = cfg
        self.index_dir = self.repo / INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        gi = self.index_dir / ".gitignore"
        if not gi.exists():  # keep the index out of git history
            gi.write_text("*\n", encoding="utf-8")
        self.embedder: Embedder = get_embedder(cfg.embedding)
        self.vectors = SqliteVectorStore(self.index_dir / "vectors.db")
        self.graph_store = GraphStore(self.index_dir / "graph.db")
        self.history = HistoryDB(self.index_dir / "history.db")
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._engine: QueryEngine | None = None

    # --- lifecycle ----------------------------------------------------------
    @classmethod
    def init(cls, repo: Path, **config_overrides) -> tuple["CodeMemory", IngestStats]:
        """Create (or refresh) the index for a repository and fully ingest it."""
        repo = Path(repo).resolve()
        cfg = CodeMemoryConfig.load(repo)
        if config_overrides:
            cfg = CodeMemoryConfig.model_validate(
                {**cfg.model_dump(), **config_overrides})
        cfg.save(repo)
        cm = cls(repo, cfg)
        stats = cm.ingest_full()
        return cm, stats

    @classmethod
    def open(cls, repo: Path) -> "CodeMemory":
        repo = Path(repo).resolve()
        if not (repo / INDEX_DIR / "graph.db").exists():
            raise FileNotFoundError(
                f"No CodeMemory index at {repo}. Run `codememory init` first.")
        cm = cls(repo, CodeMemoryConfig.load(repo))
        cm.graph = cm.graph_store.load()
        return cm

    def close(self) -> None:
        self.vectors.close()
        self.graph_store.close()
        self.history.close()

    # --- ingestion pipeline -----------------------------------------------
    def _parse_repo(self, files: list[Path]) -> ParseResult:
        parsed = ParseResult()
        for f in files:
            rel = f.relative_to(self.repo).as_posix()
            parser = get_parser_for(f.suffix, self.cfg.snippet_chars)
            parsed.merge(parser.parse(read_text_safe(f), rel))
        return parsed

    def _read_history(self, since_sha: str | None = None) -> list[ChangeEvent]:
        if not is_git_repo(self.repo):
            return []
        events = read_commits(self.repo, since_sha=since_sha)
        gh = self.cfg.github
        token = os.environ.get(gh.token_env, "") if gh.enabled else ""
        if token:
            enrich_with_prs(self.repo, events, token, gh.max_prs)
        return events

    def extract_decisions_for(
        self, events: list[ChangeEvent], *, track_coverage: bool = False
    ) -> list[DecisionNode] | tuple[list[DecisionNode], int]:
        """Extract decisions from commits.

        With ``track_coverage=True`` also returns the number of commits that
        produced at least one decision, so callers can report the extraction
        rate (the share of history that actually carried recoverable rationale).
        """
        from ..llm.utils import LLMClient, extract_decisions, extract_decisions_llm
        decisions: list[DecisionNode] = []
        productive = 0
        client = None
        if self.cfg.llm.provider != "none":
            client = LLMClient(self.cfg.llm)
            if not client.available():
                client = None
        for ev in events:
            found = (extract_decisions_llm(ev, client) if client
                     else extract_decisions(ev))
            if found:
                productive += 1
            decisions.extend(found)
        if track_coverage:
            return decisions, productive
        return decisions

    def _apply_staleness(self, parsed: ParseResult, decisions: list[DecisionNode],
                         *, now: datetime) -> None:
        d = self.cfg.decay
        stats = self.history.file_stats(
            now=now, half_life_days=d.churn_half_life_days,
            saturation=d.churn_saturation)
        for node in parsed.nodes:
            st = stats.get(node.path)
            if st:
                node.churn_rate = st.churn_rate
                node.last_updated = st.last_commit
                node.last_validated = st.last_commit
            node.staleness = compute_staleness(
                last_validated=node.last_validated, now=now,
                churn_rate=node.churn_rate, cfg=d)
        for dec in decisions:
            paths = self._justified_paths(dec)
            post = self.history.weighted_activity(
                paths, dec.created_at, now=now,
                half_life_days=d.churn_half_life_days)
            dec.staleness = decision_staleness(dec, now=now, post_activity=post, cfg=d)
            if dec.id in self.graph:
                self.graph.nodes[dec.id]["staleness"] = dec.staleness

    def _justified_paths(self, decision: DecisionNode) -> list[str]:
        out = []
        for fid in out_neighbors(self.graph, decision.id, EdgeKind.JUSTIFIES):
            p = self.graph.nodes[fid].get("path")
            if p:
                out.append(p)
        return out

    def _embed_code(self, parsed: ParseResult) -> None:
        if not parsed.nodes:
            return
        ids = [n.id for n in parsed.nodes]
        texts = [n.embed_text() for n in parsed.nodes]
        metas = [{"kind": n.kind.value, "name": n.name, "path": n.path,
                  "staleness": n.staleness, "churn_rate": n.churn_rate}
                 for n in parsed.nodes]
        self.vectors.add("code", ids, texts, self.embedder.embed(texts),
                         metas, [n.path for n in parsed.nodes])

    def _embed_decisions(self, decisions: list[DecisionNode]) -> None:
        if not decisions:
            return
        ids = [d.id for d in decisions]
        texts = [d.embed_text() for d in decisions]
        metas = [{"decision_kind": d.decision_kind.value,
                  "source_commit": d.source_commit,
                  "created_at": d.created_at.isoformat(),
                  "staleness": d.staleness} for d in decisions]
        # paths column holds the source commit so file deletions never evict
        # decision memories — decisions are append-only and superseded, not erased.
        self.vectors.add("decisions", ids, texts, self.embedder.embed(texts),
                         metas, [d.source_commit for d in decisions])

    def _reset_vectors(self) -> None:
        self.vectors.close()
        path = self.index_dir / "vectors.db"
        path.unlink(missing_ok=True)
        self.vectors = SqliteVectorStore(path)

    def ingest_full(self) -> IngestStats:
        t0 = time.perf_counter()
        now = utcnow()
        files = discover_files(self.repo, ignore=self.cfg.ignore,
                               extensions=self.cfg.extensions,
                               max_file_kb=self.cfg.max_file_kb)
        parsed = self._parse_repo(files)
        events = self._read_history()
        decisions, productive = self.extract_decisions_for(events, track_coverage=True)
        self.graph = build_graph(parsed, events, decisions)  # sets superseded_by
        self.history.add_changes(events)
        self._apply_staleness(parsed, decisions, now=now)
        self.history.upsert_decisions(decisions)
        self._reset_vectors()
        self._embed_code(parsed)
        self._embed_decisions(decisions)
        self.graph_store.save(self.graph)
        head = head_sha(self.repo)
        if head:
            self.history.set_meta(META_LAST_SHA, head)
            self.history.set_meta(META_FULL_REINDEX_SHA, head)
        self.history.set_meta(META_INDEXED_AT, now.isoformat())
        self.history.set_meta(META_FULL_REINDEX_AT, now.isoformat())
        self.history.set_meta(META_COMMITS_SINCE_FULL, "0")
        self.history.set_meta(META_UNRESOLVED_NODES, "0")
        self._engine = None
        return IngestStats(files=len(files), nodes=len(parsed.nodes),
                           commits=len(events), decisions=len(decisions),
                           duration_s=round(time.perf_counter() - t0, 2),
                           decision_commits=productive)

    # --- queries --------------------------------------------------------------
    @property
    def engine(self) -> QueryEngine:
        if self._engine is None:
            retriever = HybridRetriever(self.embedder, self.vectors, self.graph)
            self._engine = QueryEngine(history=self.history, graph=self.graph,
                                       retriever=retriever, cfg=self.cfg)
        return self._engine

    def query(self, text: str, k: int = 6) -> QueryResult:
        return self.engine.ask(text, k=k)

    def diagnose(self, result: QueryResult) -> str:
        return self.engine.diagnose(result)

    def status(self, top: int = 0) -> list[StalenessEntry]:
        d = self.cfg.decay
        stats = self.history.file_stats(
            half_life_days=d.churn_half_life_days, saturation=d.churn_saturation)
        return staleness_report(self.graph, stats, cfg=d, top=top)

    def decisions(self, limit: int = 100) -> list[DecisionNode]:
        return self.history.list_decisions(limit)

    def update(self):
        from ..updates.delta_processor import DeltaProcessor
        return DeltaProcessor(self).process_commits()

    def onboard(self, role: str = "new-hire") -> str:
        from ..onboarding.report import generate_bible
        return generate_bible(self, role)

    # --- coverage & gaps (critique #2) -------------------------------------
    def gaps(self, limit: int = 25) -> "GapReport":
        """Commits that *looked* decision-adjacent but fell below threshold.

        This is the honesty surface for the heuristic extractor: it shows where
        rationale probably exists in history but the offline matcher could not
        recover it with confidence — exactly the commits an LLM pass or a
        manual annotation would most help.
        """
        from ..llm.utils import near_miss_score
        events = self._read_history()
        productive = {d.source_commit for d in self.history.list_decisions(10_000)}
        near: list[tuple[float, ChangeEvent]] = []
        for ev in events:
            if ev.id in productive:
                continue
            score = near_miss_score(ev)
            if score > 0.0:
                near.append((score, ev))
        near.sort(key=lambda t: t[0], reverse=True)
        return GapReport(
            total_commits=len(events),
            decision_commits=len(productive),
            near_misses=[(round(s, 2), ev) for s, ev in near[:limit]],
            near_miss_total=len(near))

    # --- manual annotation (critique missing-feature #1) -------------------
    def annotate(self, *, files: list[str], summary: str, rationale: str,
                 kind: str = "choice", alternatives: list[str] | None = None,
                 tradeoffs: list[str] | None = None,
                 author: str = "manual") -> DecisionNode:
        """Attach a decision by hand — for rationale that never reached git.

        The decision is anchored to HEAD (or a synthetic id in a non-git repo),
        linked to the named files via JUSTIFIES edges, embedded, and persisted
        exactly like an extracted decision — but flagged ``extraction="manual"``
        and pre-validated, so it is treated as ground truth.
        """
        from ..core.graph_builder import MAX_JUSTIFIED_FILES, _edge
        from ..core.parser import file_node_id
        from ..models import DecisionKind, make_id

        now = utcnow()
        anchor = head_sha(self.repo) or make_id("manual", summary, now.isoformat())
        rel_files = [Path(f).as_posix() for f in files]
        decision = DecisionNode(
            id=make_id("decision", "manual", summary, anchor),
            decision_kind=DecisionKind(kind),
            summary=summary, rationale=rationale,
            alternatives=alternatives or [], tradeoffs=tradeoffs or [],
            source_commit=anchor, author=author, created_at=now,
            confidence=1.0, extraction="manual", validated_at=now)

        self.graph.add_node(decision.id, **decision.model_dump(mode="json"),
                            kind=NodeKind.DECISION.value, name=summary, path="")
        linked = 0
        for rel in rel_files:
            fid = file_node_id(rel)
            if fid in self.graph:
                _edge(self.graph, decision.id, fid, EdgeKind.JUSTIFIES,
                      commit=anchor[:8], manual=True)
                linked += 1
                if linked >= MAX_JUSTIFIED_FILES:
                    break
        self.history.upsert_decisions([decision])
        self._embed_decisions([decision])
        self.graph_store.save(self.graph)
        self._engine = None
        return decision

    # --- pre-commit / CI guard (critique missing-feature #2) ---------------
    def check_paths(self, paths: list[str]) -> "CheckReport":
        """Given changed files, surface the decisions they carry and warn on risk.

        This is the push-mode primitive: a developer (or CI) hands in the files
        a change touches; CodeMemory answers "what reasoning are you about to
        step on, and is any of it shaky?"
        """
        from ..core.graph_builder import in_neighbors
        from ..core.parser import file_node_id

        d = self.cfg.decay
        rel = [Path(p).as_posix() for p in paths]
        impacted: list[DecisionImpact] = []
        seen: set[str] = set()
        for p in rel:
            fid = file_node_id(p)
            if fid not in self.graph:
                continue
            for did in in_neighbors(self.graph, fid, EdgeKind.JUSTIFIES):
                if did in seen:
                    continue
                seen.add(did)
                dec = self.history.get_decision(did)
                if dec is None:
                    continue
                impacted.append(DecisionImpact(
                    file=p, decision=dec,
                    verdict=verdict(dec.staleness, d),
                    risk=("superseded" if dec.superseded_by
                          else "high" if dec.staleness > d.stale_above
                          else "medium" if dec.staleness >= d.fresh_below
                          else "low")))
        impacted.sort(key=lambda i: i.decision.staleness, reverse=True)
        return CheckReport(changed=rel, impacts=impacted)

    def check_diff(self, ref: str = "HEAD") -> "CheckReport":
        """Run :meth:`check_paths` over the files in ``git diff <ref>``."""
        from ..core.ingester import diff_paths
        return self.check_paths(diff_paths(self.repo, ref))

    # --- calibration (critique #3 / action 6) ------------------------------
    def graph_freshness(self) -> "GraphFreshness":
        """How much the graph may have drifted since the last full reindex."""
        since = int(self.history.get_meta(META_COMMITS_SINCE_FULL) or "0")
        unresolved = int(self.history.get_meta(META_UNRESOLVED_NODES) or "0")
        last_full = self.history.get_meta(META_FULL_REINDEX_AT)
        nodes = max(1, self.graph_store.node_count())
        drift = min(1.0, (unresolved / nodes) + (since / 200.0))
        return GraphFreshness(
            commits_since_full=since, unresolved_nodes=unresolved,
            last_full_reindex=last_full, drift=round(drift, 3),
            recommend_reindex=drift > 0.25)

    def apply_calibration(self, *, fresh_below: float, stale_above: float,
                          validated: list[str]) -> None:
        """Persist human-tuned thresholds and mark validated decisions."""
        self.cfg.decay.fresh_below = round(fresh_below, 3)
        self.cfg.decay.stale_above = round(stale_above, 3)
        self.cfg.decay.calibrated = True
        self.cfg.save(self.repo)
        now = utcnow()
        touched = []
        for did in validated:
            dec = self.history.get_decision(did)
            if dec:
                dec.validated_at = now
                touched.append(dec)
        if touched:
            self.history.upsert_decisions(touched)

    # --- introspection ---------------------------------------------------------
    def file_node_count(self) -> int:
        return sum(1 for _, d in self.graph.nodes(data=True)
                   if d.get("kind") == NodeKind.FILE.value)
