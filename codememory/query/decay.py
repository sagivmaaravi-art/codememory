"""Staleness & decay.

Code staleness (spec formula, weights configurable):
    staleness = min(1, w_age * age/horizon + w_churn * churn + w_neighbor * neighbor_churn)

Decision staleness ("is this rationale still valid?"):
    1.0 if explicitly superseded, otherwise a blend of how much the justified
    code has moved *since* the decision (recency-weighted), the decision's
    age, and a penalty for self-declared workarounds.

Resurrection: a commit touching a node resets ``last_validated`` to the commit
timestamp, dropping the age component back to zero — knowledge that gets
re-confirmed by activity stays fresh.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..models import CodeNode, DecisionKind, DecisionNode, utcnow
from ..utils.config import DecayConfig


def compute_staleness(*, last_validated: datetime, now: datetime,
                      churn_rate: float, neighbor_churn: float = 0.0,
                      cfg: DecayConfig | None = None) -> float:
    cfg = cfg or DecayConfig()
    age_days = max(0.0, (now - last_validated).total_seconds() / 86400.0)
    age_c = min(1.0, age_days / max(1, cfg.horizon_days))
    raw = cfg.w_age * age_c + cfg.w_churn * churn_rate + cfg.w_neighbor * neighbor_churn
    return round(min(1.0, max(0.0, raw)), 4)


def decision_staleness(decision: DecisionNode, *, now: datetime,
                       post_activity: float, cfg: DecayConfig | None = None) -> float:
    """post_activity: recency-weighted commits on justified files after the decision."""
    cfg = cfg or DecayConfig()
    if decision.superseded_by:
        return 1.0
    age_days = max(0.0, (now - decision.created_at).total_seconds() / 86400.0)
    age_c = min(1.0, age_days / (2 * max(1, cfg.horizon_days)))  # decisions age slower
    drift = post_activity / (post_activity + 2.0)                # saturating 0..1
    workaround_penalty = 0.2 if decision.decision_kind == DecisionKind.WORKAROUND else 0.0
    return round(min(1.0, 0.3 * age_c + 0.5 * drift + workaround_penalty), 4)


def verdict(staleness: float, cfg: DecayConfig | None = None) -> str:
    cfg = cfg or DecayConfig()
    if staleness < cfg.fresh_below:
        return "likely still valid"
    if staleness <= cfg.stale_above:
        return "review recommended — surrounding code has moved"
    return "probably stale — re-validate"


def resurrect(node: CodeNode, ts: datetime | None = None) -> CodeNode:
    node.last_validated = ts or utcnow()
    node.staleness = 0.0
    return node


@dataclass
class StalenessEntry:
    path: str
    name: str
    kind: str
    staleness: float
    churn_rate: float
    age_days: int
    last_commit: datetime | None
    decision_count: int
    verdict: str


def staleness_report(graph, file_stats: dict, *, now: datetime | None = None,
                     cfg: DecayConfig | None = None,
                     top: int = 0) -> list[StalenessEntry]:
    """File-level staleness across the indexed repo, most-at-risk first."""
    from ..core.graph_builder import in_neighbors
    from ..models import EdgeKind, NodeKind, parse_dt

    now = now or utcnow()
    cfg = cfg or DecayConfig()
    entries: list[StalenessEntry] = []
    for nid, data in graph.nodes(data=True):
        if data.get("kind") != NodeKind.FILE.value:
            continue
        path = data.get("path", "")
        stat = file_stats.get(path)
        churn = stat.churn_rate if stat else 0.0
        last_commit = stat.last_commit if stat else None
        anchor = last_commit or parse_dt(data.get("last_validated", now.isoformat()))
        s = compute_staleness(last_validated=anchor, now=now,
                              churn_rate=churn, cfg=cfg)
        entries.append(StalenessEntry(
            path=path, name=data.get("name", path), kind="file",
            staleness=s, churn_rate=churn,
            age_days=int(max(0.0, (now - anchor).total_seconds() / 86400.0)),
            last_commit=last_commit,
            decision_count=len(in_neighbors(graph, nid, EdgeKind.JUSTIFIES)),
            verdict=verdict(s, cfg)))
    entries.sort(key=lambda e: e.staleness, reverse=True)
    return entries[:top] if top else entries
