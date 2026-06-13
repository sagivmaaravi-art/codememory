"""Incremental updates.

``process_commits``  — fold new commits (since the last indexed sha) into the
index: new ChangeEvents, freshly extracted decisions, reparse of touched
files, churn/staleness recompute, supersede detection. Falls back to a full
re-ingest when the change surface exceeds ``full_reindex_ratio``.

``process_working_tree`` — cheap refresh for uncommitted edits: reparse +
re-embed the touched files and *resurrect* them (staleness age resets).

Known limitation (documented): node-level incremental. Inbound edges from
unchanged files are preserved when the target node id survives the reparse
(ids are content-path stable), and dropped when the symbol was renamed.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

from ..core.graph_builder import MAX_CALL_TARGETS, MAX_JUSTIFIED_FILES, _edge
from ..core.ingester import head_sha, is_git_repo, read_commits
from ..core.parser import ParseResult, file_node_id, get_parser_for
from ..llm.utils import reverted_sha
from ..models import (ChangeEvent, DecisionNode, EdgeKind, NodeKind, parse_dt,
                      utcnow)
from ..query.decay import compute_staleness
from ..storage.index_manager import (META_COMMITS_SINCE_FULL, META_LAST_SHA,
                                      META_UNRESOLVED_NODES, CodeMemory)
from ..utils.helpers import is_ignored, read_text_safe

_CODE_KINDS = {NodeKind.FILE.value, NodeKind.FUNCTION.value,
               NodeKind.CLASS.value, NodeKind.MODULE.value}


@dataclass
class UpdateStats:
    new_commits: int = 0
    new_decisions: int = 0
    reindexed_files: int = 0
    removed_files: int = 0
    full_reindex: bool = False
    duration_s: float = 0.0


class DeltaProcessor:
    def __init__(self, cm: CodeMemory) -> None:
        self.cm = cm

    @property
    def G(self) -> nx.MultiDiGraph:
        return self.cm.graph

    # --- index helpers ------------------------------------------------------
    def _indexes(self) -> tuple[dict[str, list[str]], dict[str, str], set[str]]:
        name_index: dict[str, list[str]] = defaultdict(list)
        module_index: dict[str, str] = {}
        indexed_paths: set[str] = set()
        for nid, data in self.G.nodes(data=True):
            kind = data.get("kind")
            if kind == NodeKind.FILE.value:
                path = data.get("path", "")
                indexed_paths.add(path)
                stem = Path(path).stem
                module_index.setdefault(stem, nid)
                if stem == "__init__":
                    module_index.setdefault(Path(path).parent.name, nid)
            elif kind in (NodeKind.FUNCTION.value, NodeKind.CLASS.value):
                name_index[data.get("name", "").split(".")[-1]].append(nid)
        return name_index, module_index, indexed_paths

    def _nodes_for_path(self, path: str) -> list[str]:
        return [nid for nid, d in self.G.nodes(data=True)
                if d.get("kind") in _CODE_KINDS and d.get("path") == path]

    def _remove_path_nodes(self, paths: list[str]) -> list[tuple[str, str, str, dict]]:
        """Remove all code nodes for `paths`; return survivable inbound edges."""
        doomed: set[str] = set()
        for p in paths:
            doomed.update(self._nodes_for_path(p))
        saved: list[tuple[str, str, str, dict]] = []
        for nid in doomed:
            for u, _, key, data in self.G.in_edges(nid, keys=True, data=True):
                if u not in doomed:
                    saved.append((u, nid, key, dict(data)))
        self.G.remove_nodes_from(doomed)
        return saved

    def _reindex_paths(self, paths: list[str]) -> ParseResult:
        """Reparse files, splice nodes/edges back into the live graph."""
        cm = self.cm
        saved = self._remove_path_nodes(paths)
        cm.vectors.delete_by_path("code", paths)

        parsed = ParseResult()
        for rel in paths:
            f = cm.repo / rel
            if not f.exists():
                continue
            parser = get_parser_for(f.suffix, cm.cfg.snippet_chars)
            parsed.merge(parser.parse(read_text_safe(f), rel))

        for node in parsed.nodes:
            self.G.add_node(node.id, **node.model_dump(mode="json"))
        for parent, child in parsed.contains:
            _edge(self.G, parent, child, EdgeKind.CONTAINS)

        name_index, module_index, _ = self._indexes()
        for caller, callee in parsed.calls:
            targets = name_index.get(callee, [])
            if 0 < len(targets) <= MAX_CALL_TARGETS:
                for t in targets:
                    if t != caller:
                        _edge(self.G, caller, t, EdgeKind.CALLS,
                              resolved=len(targets) == 1, callee=callee)
        for fid, module in parsed.imports:
            target = module_index.get(module)
            if target and target != fid:
                _edge(self.G, fid, target, EdgeKind.IMPORTS, module=module)
                _edge(self.G, fid, target, EdgeKind.DEPENDS_ON)

        for u, dst, key, data in saved:  # re-attach surviving inbound edges
            if dst in self.G and u in self.G and not self.G.has_edge(u, dst, key=key):
                self.G.add_edge(u, dst, key=key, **data)
        return parsed

    def _splice_changes(self, events: list[ChangeEvent],
                        decisions: list[DecisionNode]) -> None:
        _, _, indexed_paths = self._indexes()
        by_commit = {ev.id: ev for ev in events}
        for ev in events:
            self.G.add_node(ev.id, kind=NodeKind.CHANGE.value, name=ev.subject,
                            path="", timestamp=ev.timestamp.isoformat(),
                            author=ev.author, short_sha=ev.short_sha)
            for path in ev.files:
                if path in indexed_paths:
                    _edge(self.G, ev.id, file_node_id(path), EdgeKind.TOUCHES)
        for d in decisions:
            self.G.add_node(d.id, **d.model_dump(mode="json"),
                            kind=NodeKind.DECISION.value, name=d.summary, path="")
            ev = by_commit.get(d.source_commit)
            if not ev:
                continue
            _edge(self.G, d.id, ev.id, EdgeKind.EXTRACTED_FROM)
            linked = 0
            for path in ev.files:
                if path in indexed_paths:
                    _edge(self.G, d.id, file_node_id(path), EdgeKind.JUSTIFIES,
                          commit=ev.short_sha)
                    linked += 1
                    if linked >= MAX_JUSTIFIED_FILES:
                        break
        # supersede: a new revert can invalidate any older decision
        for ev in events:
            target_sha = reverted_sha(ev)
            if not target_sha:
                continue
            newer = [d for d in decisions if d.source_commit == ev.id]
            if not newer:
                continue
            for older in self.cm.history.list_decisions(limit=10_000):
                if older.source_commit.startswith(target_sha):
                    older.superseded_by = newer[0].id
                    if older.id in self.G:
                        self.G.nodes[older.id]["superseded_by"] = newer[0].id
                    self.cm.history.upsert_decisions([older])

    def _refresh_staleness(self) -> None:
        cm, d = self.cm, self.cm.cfg.decay
        now = utcnow()
        stats = cm.history.file_stats(
            now=now, half_life_days=d.churn_half_life_days,
            saturation=d.churn_saturation)
        for nid, data in self.G.nodes(data=True):
            if data.get("kind") not in _CODE_KINDS:
                continue
            st = stats.get(data.get("path", ""))
            if st:
                data["churn_rate"] = st.churn_rate
                data["last_updated"] = st.last_commit.isoformat()
                data["last_validated"] = st.last_commit.isoformat()
            anchor = parse_dt(data.get("last_validated", now.isoformat()))
            data["staleness"] = compute_staleness(
                last_validated=anchor, now=now,
                churn_rate=float(data.get("churn_rate", 0.0)), cfg=d)

    # --- entry points -----------------------------------------------------------
    def process_commits(self) -> UpdateStats:
        t0 = time.perf_counter()
        cm = self.cm
        if not is_git_repo(cm.repo):
            return UpdateStats(duration_s=round(time.perf_counter() - t0, 2))
        last = cm.history.get_meta(META_LAST_SHA)
        head = head_sha(cm.repo)
        if not head or head == last:
            return UpdateStats(duration_s=round(time.perf_counter() - t0, 2))

        events = read_commits(cm.repo, since_sha=last)
        if not events:
            cm.history.set_meta(META_LAST_SHA, head)
            return UpdateStats(duration_s=round(time.perf_counter() - t0, 2))

        exts = set(cm.cfg.extensions)
        changed = sorted({
            p for ev in events for p in ev.files
            if Path(p).suffix in exts and not is_ignored(p, cm.cfg.ignore)})
        total = max(1, cm.file_node_count())
        commits_since_full = int(cm.history.get_meta(META_COMMITS_SINCE_FULL) or "0")
        # Two triggers for a full reindex: a large single change surface, or
        # enough accumulated incremental drift that edge loss is likely. The
        # second is the correctness floor the critique asked for.
        big_change = len(changed) / total > cm.cfg.full_reindex_ratio
        drifted = commits_since_full + len(events) >= cm.cfg.full_reindex_every
        if big_change or drifted:
            stats = cm.ingest_full()
            return UpdateStats(new_commits=stats.commits,
                               new_decisions=stats.decisions,
                               reindexed_files=stats.files, full_reindex=True,
                               duration_s=round(time.perf_counter() - t0, 2))

        cm.history.add_changes(events)
        decisions = cm.extract_decisions_for(events)

        existing = [p for p in changed if (cm.repo / p).exists()]
        deleted = [p for p in changed if not (cm.repo / p).exists()]
        if deleted:
            self._remove_path_nodes(deleted)
            cm.vectors.delete_by_path("code", deleted)

        parsed = self._reindex_paths(existing)
        self._splice_changes(events, decisions)
        self._refresh_staleness()
        cm._apply_staleness(parsed, decisions, now=utcnow())
        cm.history.upsert_decisions(decisions)
        cm._embed_code(parsed)
        cm._embed_decisions(decisions)
        cm.graph_store.save(self.G)
        cm.history.set_meta(META_LAST_SHA, head)

        # Graph-freshness accounting (critique #4): incremental updates are
        # node-level, so inbound edges into renamed/moved symbols can be lost.
        # We track that drift explicitly instead of letting it accrue silently.
        unresolved = sum(
            1 for node in parsed.nodes
            if node.kind in (NodeKind.FUNCTION, NodeKind.CLASS)
            and self.G.in_degree(node.id) == 0)
        prev_unresolved = int(cm.history.get_meta(META_UNRESOLVED_NODES) or "0")
        prev_since = int(cm.history.get_meta(META_COMMITS_SINCE_FULL) or "0")
        cm.history.set_meta(META_UNRESOLVED_NODES, str(prev_unresolved + unresolved))
        cm.history.set_meta(META_COMMITS_SINCE_FULL, str(prev_since + len(events)))

        cm._engine = None
        return UpdateStats(new_commits=len(events), new_decisions=len(decisions),
                           reindexed_files=len(existing),
                           removed_files=len(deleted),
                           duration_s=round(time.perf_counter() - t0, 2))

    def process_working_tree(self, paths: list[str]) -> UpdateStats:
        """Uncommitted edits: reparse, re-embed, resurrect (no history yet)."""
        t0 = time.perf_counter()
        cm = self.cm
        now = utcnow()
        exts = set(cm.cfg.extensions)
        rel_paths = []
        for p in paths:
            pp = Path(p)
            try:
                rel = (pp.relative_to(cm.repo) if pp.is_absolute() else pp).as_posix()
            except ValueError:
                continue
            if (Path(rel).suffix in exts and not is_ignored(rel, cm.cfg.ignore)
                    and (cm.repo / rel).exists()):
                rel_paths.append(rel)
        if not rel_paths:
            return UpdateStats(duration_s=round(time.perf_counter() - t0, 2))
        parsed = self._reindex_paths(rel_paths)
        for node in parsed.nodes:  # resurrection: fresh edit == re-validated
            node.last_validated = now
            node.staleness = 0.0
            if node.id in self.G:
                self.G.nodes[node.id]["last_validated"] = now.isoformat()
                self.G.nodes[node.id]["staleness"] = 0.0
        cm._embed_code(parsed)
        cm.graph_store.save(self.G)
        cm._engine = None
        return UpdateStats(reindexed_files=len(rel_paths),
                           duration_s=round(time.perf_counter() - t0, 2))
