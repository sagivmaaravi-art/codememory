"""Natural-language query engine.

Understands lightweight temporal hints ("Q3 2025", "March 2024", "in 2025",
"last month") and validity intent ("...and is it still valid?"), then runs the
hybrid retriever and assembles findings with *fresh* staleness verdicts
computed against the temporal layer at query time.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from ..core.graph_builder import out_neighbors
from ..models import ChangeEvent, DecisionNode, EdgeKind, parse_dt, utcnow
from ..storage.history_db import HistoryDB
from ..utils.config import CodeMemoryConfig
from .decay import decision_staleness, verdict
from .retriever import HybridRetriever, Retrieved

_QUARTER_RE = re.compile(r"\bq([1-4])\s*(?:of\s+)?(\d{4})\b", re.I)
_MONTH_RE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{4})\b", re.I)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_VALIDITY_RE = re.compile(
    r"\b(still|valid|validity|outdated|out[- ]of[- ]date|stale|up[- ]to[- ]date|"
    r"current|relevant|hold(?:s)? up)\b", re.I)

TIME_BOOST = 0.5  # added to hits whose decision falls inside the asked range


@dataclass
class TimeRange:
    start: datetime
    end: datetime
    label: str

    def contains(self, ts: datetime) -> bool:
        return self.start <= ts < self.end


def parse_time_hint(query: str, *, now: datetime | None = None) -> TimeRange | None:
    """Best-effort extraction of a time window from the query text."""
    now = now or utcnow()
    if m := _QUARTER_RE.search(query):
        q, year = int(m.group(1)), int(m.group(2))
        start = datetime(year, 3 * (q - 1) + 1, 1, tzinfo=timezone.utc)
        end = (datetime(year + 1, 1, 1, tzinfo=timezone.utc) if q == 4
               else datetime(year, 3 * q + 1, 1, tzinfo=timezone.utc))
        return TimeRange(start, end, f"Q{q} {year}")
    if m := _MONTH_RE.search(query):
        month, year = _MONTHS[m.group(1).lower()[:3]], int(m.group(2))
        start = datetime(year, month, 1, tzinfo=timezone.utc)
        end = (datetime(year + 1, 1, 1, tzinfo=timezone.utc) if month == 12
               else datetime(year, month + 1, 1, tzinfo=timezone.utc))
        return TimeRange(start, end, f"{calendar.month_name[month]} {year}")
    low = query.lower()
    for phrase, days in (("last week", 7), ("last month", 31), ("last year", 366)):
        if phrase in low:
            return TimeRange(now - timedelta(days=days), now, phrase)
    if m := _YEAR_RE.search(query):
        year = int(m.group(1))
        return TimeRange(datetime(year, 1, 1, tzinfo=timezone.utc),
                         datetime(year + 1, 1, 1, tzinfo=timezone.utc), str(year))
    return None


def wants_validity(query: str) -> bool:
    return bool(_VALIDITY_RE.search(query))


@dataclass
class DecisionFinding:
    decision: DecisionNode
    score: float
    files: list[str]
    commit: ChangeEvent | None
    staleness: float
    verdict: str
    superseded_by: DecisionNode | None = None
    in_range: bool = False


@dataclass
class CodeFinding:
    id: str
    name: str
    path: str
    kind: str
    score: float
    staleness: float
    churn_rate: float
    snippet: str
    decisions: list[DecisionNode] = field(default_factory=list)
    recent_commits: list[ChangeEvent] = field(default_factory=list)


@dataclass
class QueryResult:
    query: str
    time_range: TimeRange | None
    validity_requested: bool
    decisions: list[DecisionFinding]
    code: list[CodeFinding]
    asked_at: datetime

    # --- rendering --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "time_range": (
                {"label": self.time_range.label,
                 "start": self.time_range.start.isoformat(),
                 "end": self.time_range.end.isoformat()}
                if self.time_range else None),
            "validity_requested": self.validity_requested,
            "decisions": [
                {**f.decision.model_dump(mode="json"), "score": round(f.score, 4),
                 "files": f.files, "staleness": f.staleness, "verdict": f.verdict,
                 "commit": f.commit.short_sha if f.commit else None,
                 "in_range": f.in_range,
                 "superseded_by_summary": (
                     f.superseded_by.summary if f.superseded_by else None)}
                for f in self.decisions],
            "code": [
                {"id": c.id, "name": c.name, "path": c.path, "kind": c.kind,
                 "score": round(c.score, 4), "staleness": c.staleness,
                 "churn_rate": c.churn_rate,
                 "decisions": [d.summary for d in c.decisions],
                 "recent_commits": [
                     {"sha": e.short_sha, "subject": e.subject,
                      "when": e.timestamp.isoformat()} for e in c.recent_commits]}
                for c in self.code],
        }

    def to_text(self) -> str:
        lines: list[str] = []
        if self.time_range:
            lines.append(f"[time filter: {self.time_range.label}]")
        if not self.decisions and not self.code:
            lines.append("No matching knowledge found. Try `codememory status` "
                         "or broaden the question.")
            return "\n".join(lines)
        for i, f in enumerate(self.decisions, 1):
            d = f.decision
            when = d.created_at.strftime("%Y-%m-%d")
            head = (f"{i}. [{d.decision_kind.value}] {d.summary} "
                    f"({when}, {f.commit.short_sha if f.commit else d.source_commit[:8]}"
                    f", {d.author or 'unknown'})")
            lines.append(head)
            lines.append(f"   rationale: {d.rationale}")
            if d.alternatives:
                lines.append(f"   alternatives considered: {'; '.join(d.alternatives)}")
            if d.tradeoffs:
                lines.append(f"   tradeoffs: {'; '.join(d.tradeoffs)}")
            if f.files:
                lines.append(f"   touches: {', '.join(f.files)}")
            badge = ("SUPERSEDED by: " + f.superseded_by.summary
                     if f.superseded_by else f.verdict)
            lines.append(f"   staleness {f.staleness:.2f} -> {badge}")
        for c in self.code:
            lines.append(f"*  {c.kind} {c.name} ({c.path})  "
                         f"staleness {c.staleness:.2f}, churn {c.churn_rate:.2f}")
            for d in c.decisions[:2]:
                lines.append(f"   - decision: {d.summary}")
        return "\n".join(lines)


class QueryEngine:
    def __init__(self, *, history: HistoryDB, graph, retriever: HybridRetriever,
                 cfg: CodeMemoryConfig) -> None:
        self.history = history
        self.graph = graph
        self.retriever = retriever
        self.cfg = cfg

    # --- diagnostics (critique #5) -----------------------------------------
    def diagnose(self, result: "QueryResult") -> str:
        """Explain *why* a query returned nothing — never a bare empty result.

        Treats zero results as a diagnostic event: distinguishes an empty index
        from an over-narrow time filter from a genuine semantic miss, and tells
        the user the next concrete move.
        """
        total = self.history.decision_count()
        if total == 0:
            commits = self.history.commit_count()
            if commits == 0:
                return ("No commits were indexed — this may not be a git "
                        "repository, or history is empty. CodeMemory still "
                        "indexes code structure; try `codememory annotate` to "
                        "record decisions by hand.")
            return (f"No decisions were extracted from {commits} commit(s): the "
                    f"offline heuristic found no explicit rationale language. "
                    f"Run `codememory gaps` to see commits that likely carry "
                    f"un-extracted reasoning, re-init with `--llm ollama` for a "
                    f"deeper pass, or add one with `codememory annotate`.")
        if result.time_range:
            in_range = sum(1 for d in self.history.list_decisions(10_000)
                           if result.time_range.contains(d.created_at))
            if in_range == 0:
                return (f"{total} decision(s) exist, but none fall within "
                        f"{result.time_range.label}. Drop the time filter or "
                        f"widen the range.")
        sample = self.history.list_decisions(3)
        hint = "; ".join(f'"{d.summary}"' for d in sample)
        return (f"{total} decision(s) are indexed but none matched this query. "
                f"Try different terms or ask about one of: {hint}.")

    # --- helpers ------------------------------------------------------------
    def _file_paths(self, file_ids: list[str]) -> list[str]:
        out = []
        for fid in file_ids:
            if fid in self.graph:
                p = self.graph.nodes[fid].get("path")
                if p:
                    out.append(p)
        return out

    def _decision_finding(self, hit: Retrieved, *, now: datetime,
                          time_range: TimeRange | None) -> DecisionFinding | None:
        d = self.history.get_decision(hit.id)
        if d is None:  # fall back to graph attrs
            data = self.graph.nodes.get(hit.id)
            if not data:
                return None
            d = DecisionNode.model_validate(
                {k: v for k, v in data.items() if k not in ("kind", "name", "path")})
        files = self._file_paths(
            hit.file_ids or out_neighbors(self.graph, d.id, EdgeKind.JUSTIFIES))
        post = self.history.weighted_activity(
            files, d.created_at, now=now,
            half_life_days=self.cfg.decay.churn_half_life_days)
        s = decision_staleness(d, now=now, post_activity=post, cfg=self.cfg.decay)
        sup = self.history.get_decision(d.superseded_by) if d.superseded_by else None
        in_range = bool(time_range and time_range.contains(d.created_at))
        return DecisionFinding(
            decision=d, score=hit.score + (TIME_BOOST if in_range else 0.0),
            files=files, commit=self.history.get_commit(d.source_commit),
            staleness=s, verdict=verdict(s, self.cfg.decay),
            superseded_by=sup, in_range=in_range)

    def _code_finding(self, hit: Retrieved) -> CodeFinding:
        meta = hit.meta
        path = str(meta.get("path", ""))
        node = self.graph.nodes[hit.id] if hit.id in self.graph else {}
        decs = [d for did in hit.decision_ids
                if (d := self.history.get_decision(did))]
        commits = self.history.commits_for_file(path)[-3:]
        return CodeFinding(
            id=hit.id, name=str(meta.get("name", "")), path=path,
            kind=str(meta.get("kind", "code")), score=hit.score,
            staleness=float(node.get("staleness", meta.get("staleness", 0.0))),
            churn_rate=float(node.get("churn_rate", meta.get("churn_rate", 0.0))),
            snippet=hit.text, decisions=decs,
            recent_commits=list(reversed(commits)))

    # --- entry point ----------------------------------------------------------
    def ask(self, query: str, k: int = 6, *, now: datetime | None = None) -> QueryResult:
        now = now or utcnow()
        time_range = parse_time_hint(query, now=now)
        validity = wants_validity(query)
        hits = self.retriever.retrieve(query, k=max(k * 2, 8))

        dec_findings: list[DecisionFinding] = []
        code_findings: list[CodeFinding] = []
        for h in hits:
            if h.kind == "decision":
                if f := self._decision_finding(h, now=now, time_range=time_range):
                    dec_findings.append(f)
            else:
                code_findings.append(self._code_finding(h))

        # Time filter: prefer in-range decisions; keep best out-of-range as context.
        if time_range and any(f.in_range for f in dec_findings):
            in_r = [f for f in dec_findings if f.in_range]
            out_r = [f for f in dec_findings if not f.in_range]
            dec_findings = in_r + out_r[:1]

        dec_findings.sort(key=lambda f: f.score, reverse=True)
        code_findings.sort(key=lambda f: f.score, reverse=True)
        return QueryResult(
            query=query, time_range=time_range, validity_requested=validity,
            decisions=dec_findings[:k], code=code_findings[: max(2, k // 2)],
            asked_at=now)
