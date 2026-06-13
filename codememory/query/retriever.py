"""Hybrid retrieval: vector similarity + lexical overlap, then graph expansion
(decisions <-> files <-> commits) so every hit arrives with its context.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.graph_builder import in_neighbors, out_neighbors
from ..core.parser import file_node_id
from ..models import EdgeKind
from ..utils.helpers import query_terms

DECISION_WEIGHT = 1.0
CODE_WEIGHT = 0.85
LEXICAL_CAP = 0.30
LEXICAL_PER_TERM = 0.10


@dataclass
class Retrieved:
    kind: str                      # "decision" | "code"
    id: str
    score: float
    text: str
    meta: dict[str, Any]
    decision_ids: list[str] = field(default_factory=list)  # for code hits
    file_ids: list[str] = field(default_factory=list)      # for decision hits
    commit_sha: str = ""


class HybridRetriever:
    def __init__(self, embedder, vectors, graph) -> None:
        self.embedder = embedder
        self.vectors = vectors
        self.graph = graph

    def _lexical_bonus(self, terms: list[str], text: str) -> float:
        low = text.lower()
        hits = sum(1 for t in terms if t in low)
        return min(LEXICAL_CAP, LEXICAL_PER_TERM * hits)

    def retrieve(self, query: str, k: int = 6) -> list[Retrieved]:
        terms = query_terms(query)
        qvec = self.embedder.embed([query])[0]
        pool: list[Retrieved] = []

        for hit in self.vectors.search("decisions", qvec, k=k * 2):
            score = DECISION_WEIGHT * hit.score + self._lexical_bonus(terms, hit.text)
            pool.append(Retrieved(
                kind="decision", id=hit.id, score=score, text=hit.text,
                meta=hit.meta,
                file_ids=out_neighbors(self.graph, hit.id, EdgeKind.JUSTIFIES),
                commit_sha=str(hit.meta.get("source_commit", ""))))

        for hit in self.vectors.search("code", qvec, k=k * 2):
            score = CODE_WEIGHT * hit.score + self._lexical_bonus(terms, hit.text)
            fid = file_node_id(str(hit.meta.get("path", "")))
            pool.append(Retrieved(
                kind="code", id=hit.id, score=score, text=hit.text, meta=hit.meta,
                decision_ids=in_neighbors(self.graph, fid, EdgeKind.JUSTIFIES)))

        pool.sort(key=lambda r: r.score, reverse=True)
        seen: set[str] = set()
        out: list[Retrieved] = []
        for r in pool:
            if r.id in seen:
                continue
            seen.add(r.id)
            out.append(r)
            if len(out) >= k:
                break
        return out
