"""Onboarding-mode report: generate a "project bible" for a newcomer.

Pure read over the three layers — decisions grouped by quarter with freshness
badges, churn hotspots, knowledge-at-risk, a mermaid architecture sketch from
the dependency graph, and a suggested first tour.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime

from ..models import DecisionNode, EdgeKind, NodeKind, utcnow
from ..utils.helpers import truncate

_BADGES = ((0.35, "✅"), (0.70, "🟡"), (10.0, "🔴"))
_ENTRY_RE = re.compile(r"(^|/)(main|app|cli|__main__|server|index)\.\w+$")
_MAX_SKETCH_NODES = 12


def _badge(staleness: float, superseded: bool = False) -> str:
    if superseded:
        return "🔴 superseded"
    for threshold, icon in _BADGES:
        if staleness < threshold:
            return icon
    return "🔴"


def _quarter(ts: datetime) -> str:
    return f"{ts.year} Q{(ts.month - 1) // 3 + 1}"


def _decision_lines(decisions: list[DecisionNode], graph) -> list[str]:
    from ..core.graph_builder import out_neighbors
    by_q: dict[str, list[DecisionNode]] = defaultdict(list)
    for d in sorted(decisions, key=lambda d: d.created_at):
        by_q[_quarter(d.created_at)].append(d)
    lines: list[str] = []
    for q in sorted(by_q):
        lines.append(f"\n### {q}\n")
        for d in by_q[q]:
            files = [graph.nodes[f].get("path", "") for f in
                     out_neighbors(graph, d.id, EdgeKind.JUSTIFIES) if f in graph]
            when = d.created_at.strftime("%Y-%m-%d")
            lines.append(
                f"- {_badge(d.staleness, bool(d.superseded_by))} "
                f"**{d.summary}** _({d.decision_kind.value}, {when}, "
                f"staleness {d.staleness:.2f})_")
            lines.append(f"  - why: {truncate(d.rationale, 220)}")
            if d.alternatives:
                lines.append(f"  - alternatives: {'; '.join(d.alternatives[:3])}")
            if files:
                lines.append(f"  - code: `{'`, `'.join(f for f in files if f)}`")
    return lines


def _mermaid_sketch(graph) -> list[str]:
    """Knowledge map: the files that carry the most *decisions*, not the most
    imports. The import graph's hubs are usually config/constants modules — the
    wrong thing to put in front of a new hire. The decision-weighted view puts
    the reasoning-dense code at the center, which is what onboarding needs.

    Files are sized by decision count and connected by shared decisions
    (two files a single decision justifies are drawn adjacent). Falls back to
    the import view only when no decisions are attached anywhere.
    """
    from ..core.graph_builder import in_neighbors, out_neighbors

    files = [(nid, d) for nid, d in graph.nodes(data=True)
             if d.get("kind") == NodeKind.FILE.value]
    dec_count = {nid: len(in_neighbors(graph, nid, EdgeKind.JUSTIFIES))
                 for nid, _ in files}
    decisioned = [(nid, d) for nid, d in files if dec_count[nid] > 0]

    lines = ["```mermaid", "graph LR"]
    if not decisioned:  # graceful fallback: import view
        ranked = sorted(files, key=lambda nd: graph.degree(nd[0]), reverse=True)
        keep = {nid for nid, _ in ranked[:_MAX_SKETCH_NODES]}
        alias = {nid: f"n{i}" for i, nid in enumerate(keep)}
        for nid in keep:
            lines.append(f'    {alias[nid]}["{graph.nodes[nid].get("path", "?")}"]')
        drawn = set()
        for u, v, k in graph.edges(keys=True):
            if k == EdgeKind.IMPORTS.value and u in keep and v in keep and (u, v) not in drawn:
                lines.append(f"    {alias[u]} --> {alias[v]}")
                drawn.add((u, v))
        lines.append("```")
        lines.append("\n_No decisions are attached yet — showing the import "
                     "graph. Run `codememory gaps` or add decisions with "
                     "`codememory annotate` to grow the knowledge map._")
        return lines

    ranked = sorted(decisioned, key=lambda nd: dec_count[nd[0]], reverse=True)
    keep = [nid for nid, _ in ranked[:_MAX_SKETCH_NODES]]
    keep_set = set(keep)
    alias = {nid: f"n{i}" for i, nid in enumerate(keep)}
    for nid in keep:
        path = graph.nodes[nid].get("path", "?")
        n = dec_count[nid]
        lines.append(f'    {alias[nid]}["{path}<br/>{n} decision'
                     f'{"s" if n != 1 else ""}"]')

    # Connect files that share a decision (co-justified ⇒ conceptually linked).
    drawn: set[tuple[str, str]] = set()
    decisions = [nid for nid, d in graph.nodes(data=True)
                 if d.get("kind") == NodeKind.DECISION.value]
    for did in decisions:
        just = [f for f in out_neighbors(graph, did, EdgeKind.JUSTIFIES)
                if f in keep_set]
        for i in range(len(just)):
            for j in range(i + 1, len(just)):
                a, b = sorted((just[i], just[j]))
                if (a, b) not in drawn:
                    lines.append(f"    {alias[a]} --- {alias[b]}")
                    drawn.add((a, b))
    lines.append("```")
    lines.append("\n_Files sized by how much recorded reasoning they carry; "
                 "links connect code shaped by the same decision. Start with "
                 "the most-annotated files._")
    return lines
    return lines


def _first_tour(graph) -> list[str]:
    from ..core.graph_builder import in_neighbors
    files = [(nid, d) for nid, d in graph.nodes(data=True)
             if d.get("kind") == NodeKind.FILE.value]
    by_imports = sorted(
        files, key=lambda nd: len(in_neighbors(graph, nd[0], EdgeKind.IMPORTS)),
        reverse=True)
    tour: list[str] = []
    seen: set[str] = set()
    for nid, d in files:  # entry points first
        path = d.get("path", "")
        if _ENTRY_RE.search(path) and path not in seen:
            tour.append(f"1. `{path}` — entry point; start here to see the wiring")
            seen.add(path)
    for nid, d in by_imports[:4]:
        path = d.get("path", "")
        deg = len(in_neighbors(graph, nid, EdgeKind.IMPORTS))
        if path not in seen and deg:
            tour.append(f"1. `{path}` — imported by {deg} file(s); a load-bearing module")
            seen.add(path)
    return tour or ["1. Run `codememory status` to find the busiest files."]


def generate_bible(cm, role: str = "new-hire") -> str:
    """Render the full onboarding markdown for the indexed repository."""
    now = utcnow()
    graph = cm.graph
    decisions = cm.history.list_decisions(limit=500)
    span = cm.history.commit_span()
    contributors = cm.history.top_contributors(5)
    entries = cm.status()
    hotspots = sorted(entries, key=lambda e: e.churn_rate, reverse=True)[:8]
    at_risk = [e for e in entries
               if e.staleness > cm.cfg.decay.stale_above][:8]

    md: list[str] = [
        f"# Project Bible — {cm.repo.name}",
        f"\n_Generated by CodeMemory on {now.strftime('%Y-%m-%d')} · "
        f"tailored for: **{role}**_\n",
        "## At a glance\n",
        f"- **Files indexed:** {cm.file_node_count()}  ·  "
        f"**Code entities:** {cm.graph_store.node_count()}",
        f"- **Commits:** {cm.history.commit_count()}"
        + (f"  ·  **History span:** {span[0].date()} → {span[1].date()}" if span else ""),
        f"- **Decisions captured:** {len(decisions)}",
        "- **Top contributors:** "
        + (", ".join(f"{a} ({c})" for a, c in contributors) or "n/a"),
        "\n## Decision timeline\n",
        "_Why the code is the way it is — freshest knowledge first to last._",
        *_decision_lines(decisions, graph),
        "\n## Hotspots (highest churn)\n",
        "| file | churn | staleness | last change | decisions |",
        "|---|---|---|---|---|",
        *[f"| `{e.path}` | {e.churn_rate:.2f} | {e.staleness:.2f} "
          f"| {e.last_commit.date() if e.last_commit else '—'} | {e.decision_count} |"
          for e in hotspots],
    ]
    if at_risk:
        md += [
            "\n## Knowledge at risk\n",
            "_Stale areas — the rationale below them may no longer hold; "
            "good candidates for a re-validation pass._\n",
            *[f"- 🔴 `{e.path}` — staleness {e.staleness:.2f}, "
              f"{e.age_days}d since last touch, {e.decision_count} linked decision(s)"
              for e in at_risk],
        ]
    md += [
        "\n## Knowledge map\n",
        "_The code that carries the most recorded reasoning — the true center "
        "of gravity for understanding this project._\n",
        *_mermaid_sketch(graph),
        "\n## Suggested first tour\n",
        *_first_tour(graph),
        "\n## Ask CodeMemory\n",
        "```bash",
        'codememory query "Why was <X> chosen over <Y>?"',
        'codememory query "What was decided about caching in Q3 2025 '
        'and is it still valid?"',
        "codememory status   # what is going stale",
        "```",
        "",
    ]
    return "\n".join(md)
