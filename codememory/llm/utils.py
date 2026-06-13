"""Decision-rationale extraction from change history.

Two layers:
  1. Heuristic extractor (default, offline): mines decision language —
     "because", "instead of", "tradeoff", "decided", "revert", "workaround",
     "switched from X to Y" — and classifies + scores it. Works everywhere.
  2. LLM extractor (opt-in via config): sends the commit to a local Ollama
     model or the Anthropic API with the prompt in ``prompts.yaml`` and
     parses structured JSON. Falls back to heuristics on any failure.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

import yaml

from ..models import ChangeEvent, DecisionKind, DecisionNode, make_id
from ..utils.config import LLMConfig
from ..utils.helpers import sentences, truncate

# (label, pattern, kind, base confidence) — order encodes priority
_MARKERS: list[tuple[str, re.Pattern[str], DecisionKind, float]] = [
    ("revert", re.compile(r"\brevert(s|ed|ing)?\b", re.I), DecisionKind.REVERT, 0.90),
    ("workaround", re.compile(r"\b(workaround|temporary hack|stop-?gap)\b", re.I), DecisionKind.WORKAROUND, 0.85),
    ("tradeoff", re.compile(r"\btrade-?offs?\b|\boutweigh(s|ed)?\b", re.I), DecisionKind.TRADEOFF, 0.85),
    ("alternative", re.compile(r"\binstead of\b|\brather than\b|\bover using\b", re.I), DecisionKind.ALTERNATIVE, 0.80),
    ("migration", re.compile(r"\b(switch(ed|ing)?|migrat\w+|replac\w+|mov(ed|ing)|drop(ped|ping)?)\b.*\b(from|to|with)\b", re.I), DecisionKind.ALTERNATIVE, 0.75),
    ("decision", re.compile(r"\b(decided|decision|chose|chosen|choosing|opt(ed)?|picked|selected|went with)\b", re.I), DecisionKind.CHOICE, 0.75),
    ("constraint", re.compile(r"\b(must|required?|cannot|can't)\b.*\b(because|since|until)\b", re.I), DecisionKind.CONSTRAINT, 0.60),
    ("because", re.compile(r"\bbecause\b|\bdue to\b|\bso that\b|\bin order to\b|\bto avoid\b", re.I), DecisionKind.CHOICE, 0.55),
]

_ALT_RE = re.compile(r"\b(?:instead of|rather than|over)\s+([A-Za-z0-9_./ -]{2,40}?)(?=[,.;\n]|$)", re.I)
_FROM_TO_RE = re.compile(r"\bfrom\s+([A-Za-z0-9_./-]{2,30})\s+to\s+([A-Za-z0-9_./-]{2,30})", re.I)
_REVERTS_SHA_RE = re.compile(r"reverts commit ([0-9a-f]{7,40})", re.I)


def extract_decisions(change: ChangeEvent) -> list[DecisionNode]:
    """Heuristic extraction; returns 0 or 1 DecisionNode per commit (MVP)."""
    text = change.message
    if len(text) < 12:
        return []

    matched: list[tuple[str, DecisionKind, float]] = []
    marked: list[str] = []
    for sent in sentences(text):
        for label, pat, kind, conf in _MARKERS:
            if pat.search(sent):
                matched.append((label, kind, conf))
                if sent not in marked:
                    marked.append(sent)
                break
    if not matched:
        return []

    body_marked = [s for s in marked if s.strip() != change.subject.strip()]
    rationale = truncate(" ".join(body_marked or marked), 600)
    if len(rationale) < 15:
        return []

    matched.sort(key=lambda m: m[2], reverse=True)
    kind = matched[0][1]
    confidence = min(0.95, matched[0][2] + 0.05 * (len(matched) - 1))

    alternatives = [a.strip() for a in _ALT_RE.findall(text)]
    for old, _new in _FROM_TO_RE.findall(text):
        if old.strip() and old.strip() not in alternatives:
            alternatives.append(old.strip())
    tradeoffs = [s for s in marked
                 if re.search(r"trade-?off|outweigh", s, re.I) and s != change.subject]

    return [DecisionNode(
        id=make_id("decision", change.id),
        decision_kind=kind,
        summary=truncate(change.subject or marked[0], 160),
        rationale=rationale,
        alternatives=alternatives[:5],
        tradeoffs=[truncate(t, 200) for t in tradeoffs[:3]],
        source_commit=change.id,
        author=change.author,
        created_at=change.timestamp,
        confidence=round(confidence, 2),
        extraction="heuristic",
    )]


def reverted_sha(change: ChangeEvent) -> str | None:
    m = _REVERTS_SHA_RE.search(change.message)
    return m.group(1) if m else None


# Soft signals that a commit *might* carry rationale even when the strict
# extractor found nothing — used by `codememory gaps` to show coverage holes.
_NEARMISS_HINTS: list[re.Pattern[str]] = [
    re.compile(r"\b(refactor|rewrite|redesign|rework)\b", re.I),
    re.compile(r"\b(perf|performance|optimi[sz]e|speed up|slow)\b", re.I),
    re.compile(r"\b(fix|bug|issue|broken|regression)\b", re.I),
    re.compile(r"\b(remove|delete|drop|deprecate)\b", re.I),
    re.compile(r"\b(add|introduce|implement|support)\b", re.I),
    re.compile(r"\b(security|auth|race|deadlock|leak|timeout)\b", re.I),
    re.compile(r"\b(temp|temporary|hack|todo|fixme|for now|revisit)\b", re.I),
]


def near_miss_score(change: ChangeEvent) -> float:
    """0..1 estimate that a commit carries un-extracted rationale.

    A commit with a substantive body and intent verbs but no explicit decision
    language scores higher — it is the kind of commit where the *why* exists in
    the author's head (or a linked PR) but never made it into a "because"
    clause the heuristic could catch. Pure-noise commits score 0.
    """
    if extract_decisions(change):  # already recovered — not a gap
        return 0.0
    text = change.message
    if len(text) < 12:
        return 0.0
    hits = sum(1 for pat in _NEARMISS_HINTS if pat.search(text))
    if not hits:
        return 0.0
    body_bonus = 0.3 if len(change.body.strip()) > 40 else 0.0
    size_bonus = 0.2 if (change.insertions + change.deletions) > 30 else 0.0
    return round(min(1.0, 0.25 * hits + body_bonus + size_bonus), 3)


# --------------------------------------------------------------------------
# Optional LLM path
# --------------------------------------------------------------------------
def load_prompt(name: str) -> str:
    path = Path(__file__).parent / "prompts.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return str(data.get(name, ""))


class LLMClient:
    """Minimal completion client (stdlib only). provider: ollama | anthropic."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg

    def available(self) -> bool:
        return self.cfg.provider in {"ollama", "anthropic"}

    def complete(self, prompt: str) -> str:
        if self.cfg.provider == "ollama":
            return self._ollama(prompt)
        if self.cfg.provider == "anthropic":
            return self._anthropic(prompt)
        raise RuntimeError("no LLM provider configured")

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
        )
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))

    def _ollama(self, prompt: str) -> str:
        data = self._post(f"{self.cfg.base_url.rstrip('/')}/api/generate",
                          {"model": self.cfg.model, "prompt": prompt, "stream": False}, {})
        return str(data.get("response", ""))

    def _anthropic(self, prompt: str) -> str:
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        data = self._post(
            "https://api.anthropic.com/v1/messages",
            {"model": self.cfg.model or "claude-haiku-4-5",
             "max_tokens": self.cfg.max_tokens,
             "messages": [{"role": "user", "content": prompt}]},
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        blocks = data.get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


_KIND_VALUES = {k.value for k in DecisionKind}


def extract_decisions_llm(change: ChangeEvent, client: LLMClient) -> list[DecisionNode]:
    """LLM extraction with strict JSON parsing; falls back to heuristics."""
    try:
        prompt = load_prompt("rationale").replace("{commit}", change.message)
        raw = client.complete(prompt).strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
        items = json.loads(raw)
        if isinstance(items, dict):
            items = [items]
        out: list[DecisionNode] = []
        for i, item in enumerate(items):
            summary = str(item.get("summary", "")).strip()
            rationale = str(item.get("rationale", "")).strip()
            if not summary or not rationale:
                continue
            kind = str(item.get("kind", "choice")).lower()
            out.append(DecisionNode(
                id=make_id("decision", change.id, str(i)),
                decision_kind=DecisionKind(kind) if kind in _KIND_VALUES else DecisionKind.CHOICE,
                summary=truncate(summary, 160),
                rationale=truncate(rationale, 600),
                alternatives=[str(a) for a in item.get("alternatives", [])][:5],
                tradeoffs=[str(t) for t in item.get("tradeoffs", [])][:3],
                source_commit=change.id, author=change.author,
                created_at=change.timestamp,
                confidence=float(item.get("confidence", 0.7)),
                extraction="llm",
            ))
        if out:
            return out
    except Exception:
        pass
    return extract_decisions(change)
