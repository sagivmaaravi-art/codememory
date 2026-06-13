"""Builds the knowledge graph: CodeNodes, DecisionNodes, ChangeEvents and the
ContextLinks between them (CALLS / IMPORTS / TOUCHES / JUSTIFIES / SUPERSEDES).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import networkx as nx

from ..llm.utils import reverted_sha
from ..models import ChangeEvent, DecisionNode, EdgeKind, NodeKind
from .parser import ParseResult, file_node_id

MAX_JUSTIFIED_FILES = 8
MAX_CALL_TARGETS = 3


def build_graph(
    parsed: ParseResult,
    changes: list[ChangeEvent],
    decisions: list[DecisionNode],
) -> nx.MultiDiGraph:
    G: nx.MultiDiGraph = nx.MultiDiGraph()

    # --- code nodes -------------------------------------------------------
    indexed_paths: set[str] = set()
    name_index: dict[str, list[str]] = defaultdict(list)   # simple name -> ids
    module_index: dict[str, str] = {}                      # module name -> file id
    for node in parsed.nodes:
        G.add_node(node.id, **node.model_dump(mode="json"))
        if node.kind == NodeKind.FILE:
            indexed_paths.add(node.path)
            stem = Path(node.path).stem
            module_index.setdefault(stem, node.id)
            if stem == "__init__":
                module_index.setdefault(Path(node.path).parent.name, node.id)
        else:
            name_index[node.name.split(".")[-1]].append(node.id)

    for parent, child in parsed.contains:
        _edge(G, parent, child, EdgeKind.CONTAINS)

    # --- CALLS (best-effort name resolution within the repo) --------------
    for caller, callee in parsed.calls:
        targets = name_index.get(callee, [])
        if 0 < len(targets) <= MAX_CALL_TARGETS:
            for t in targets:
                if t != caller:
                    _edge(G, caller, t, EdgeKind.CALLS,
                          resolved=len(targets) == 1, callee=callee)

    # --- IMPORTS / DEPENDS_ON ---------------------------------------------
    for fid, module in parsed.imports:
        target = module_index.get(module)
        if target and target != fid:
            _edge(G, fid, target, EdgeKind.IMPORTS, module=module)
            _edge(G, fid, target, EdgeKind.DEPENDS_ON)

    # --- change events ------------------------------------------------------
    for ev in changes:
        G.add_node(ev.id, kind=NodeKind.CHANGE.value, name=ev.subject,
                   path="", timestamp=ev.timestamp.isoformat(),
                   author=ev.author, short_sha=ev.short_sha)
        for path in ev.files:
            if path in indexed_paths:
                _edge(G, ev.id, file_node_id(path), EdgeKind.TOUCHES)

    # --- decisions + ContextLinks -------------------------------------------
    by_commit = {ev.id: ev for ev in changes}
    decisions_by_commit: dict[str, list[DecisionNode]] = defaultdict(list)
    for d in decisions:
        decisions_by_commit[d.source_commit].append(d)

    for d in decisions:
        ev = by_commit.get(d.source_commit)
        G.add_node(d.id, **d.model_dump(mode="json"), kind=NodeKind.DECISION.value,
                   name=d.summary, path="")
        if ev:
            _edge(G, d.id, ev.id, EdgeKind.EXTRACTED_FROM)
            linked = 0
            for path in ev.files:
                if path in indexed_paths:
                    _edge(G, d.id, file_node_id(path), EdgeKind.JUSTIFIES,
                          commit=ev.short_sha)
                    linked += 1
                    if linked >= MAX_JUSTIFIED_FILES:
                        break

    # --- SUPERSEDES via explicit reverts ------------------------------------
    for ev in changes:
        target_sha = reverted_sha(ev)
        if not target_sha:
            continue
        for newer in decisions_by_commit.get(ev.id, []):
            for older in decisions:
                if older.source_commit.startswith(target_sha) and older.id != newer.id:
                    _edge(G, newer.id, older.id, EdgeKind.SUPERSEDES)
                    older.superseded_by = newer.id
                    if older.id in G:
                        G.nodes[older.id]["superseded_by"] = newer.id
    return G


def _edge(G: nx.MultiDiGraph, src: str, dst: str, kind: EdgeKind, **data) -> None:
    if src in G and dst in G and not G.has_edge(src, dst, key=kind.value):
        G.add_edge(src, dst, key=kind.value, kind=kind.value, **data)


# --- graph query helpers (used by retriever / reports) -----------------------
def out_neighbors(G: nx.MultiDiGraph, node: str, kind: EdgeKind) -> list[str]:
    if node not in G:
        return []
    return [v for _, v, k in G.out_edges(node, keys=True) if k == kind.value]


def in_neighbors(G: nx.MultiDiGraph, node: str, kind: EdgeKind) -> list[str]:
    if node not in G:
        return []
    return [u for u, _, k in G.in_edges(node, keys=True) if k == kind.value]
