"""Core data model for CodeMemory.

Entities mirror the spec:
  CodeNode      — file / function / class / module, with embedding-ready text
  DecisionNode  — rationale / tradeoff / alternative, extracted from history
  ChangeEvent   — a commit (timestamp, author, diff stats, touched files)
  ContextLink   — typed edge connecting code <-> decisions <-> history
  StalenessScore — computed in query.decay (0..1), stored on nodes
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def make_id(*parts: str) -> str:
    """Stable, short, deterministic id from semantic parts."""
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def parse_dt(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class NodeKind(str, Enum):
    FILE = "file"
    FUNCTION = "function"
    CLASS = "class"
    MODULE = "module"
    DECISION = "decision"
    CHANGE = "change"


class EdgeKind(str, Enum):
    CONTAINS = "CONTAINS"          # file -> function/class, class -> method
    CALLS = "CALLS"                # function -> function
    IMPORTS = "IMPORTS"            # file -> file
    DEPENDS_ON = "DEPENDS_ON"      # alias-level dependency, file -> file
    TOUCHES = "TOUCHES"            # commit -> file
    JUSTIFIES = "JUSTIFIES"        # decision -> file (ContextLink)
    EXTRACTED_FROM = "EXTRACTED_FROM"  # decision -> commit
    SUPERSEDES = "SUPERSEDES"      # decision -> older decision


class CodeNode(BaseModel):
    id: str
    kind: NodeKind
    name: str
    path: str
    language: str = "python"
    start_line: int = 0
    end_line: int = 0
    signature: str = ""
    docstring: str = ""
    snippet: str = ""
    last_updated: datetime = Field(default_factory=utcnow)   # last commit touching it
    last_validated: datetime = Field(default_factory=utcnow)  # resurrection anchor
    churn_rate: float = 0.0
    staleness: float = 0.0

    def embed_text(self) -> str:
        return "\n".join(
            p for p in (
                f"{self.kind.value} {self.name} in {self.path}",
                self.signature,
                self.docstring,
                self.snippet,
            ) if p
        )


class DecisionKind(str, Enum):
    CHOICE = "choice"
    TRADEOFF = "tradeoff"
    ALTERNATIVE = "alternative"
    REVERT = "revert"
    WORKAROUND = "workaround"
    CONSTRAINT = "constraint"


class DecisionNode(BaseModel):
    id: str
    decision_kind: DecisionKind = DecisionKind.CHOICE
    summary: str
    rationale: str
    alternatives: list[str] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    source_commit: str = ""
    author: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    confidence: float = 0.5
    extraction: str = "heuristic"  # "heuristic" | "llm" | "manual"
    staleness: float = 0.0
    superseded_by: Optional[str] = None
    # Set when a human validated this decision (see `codememory calibrate`).
    # A validated decision is treated as ground truth and never decays its
    # extraction confidence.
    validated_at: Optional[datetime] = None

    def embed_text(self) -> str:
        extra = ""
        if self.alternatives:
            extra = " alternatives: " + "; ".join(self.alternatives)
        return f"{self.summary}\n{self.rationale}{extra}"

    def effective_confidence(self, now: datetime | None = None,
                             half_life_days: float = 540.0) -> float:
        """Confidence adjusted for *how* and *when* it was extracted.

        A regex match on a terse 2020 commit is less trustworthy today than a
        fresh LLM extraction or a human-validated annotation. Manual and
        validated decisions are exempt; heuristic and LLM extractions decay on
        a slow exponential so the displayed number tracks real reliability.
        """
        if self.extraction == "manual" or self.validated_at is not None:
            return self.confidence
        now = now or utcnow()
        age_days = max(0.0, (now - self.created_at).total_seconds() / 86400.0)
        floor = 0.85 if self.extraction == "llm" else 0.6  # heuristics decay further
        decay = 0.5 ** (age_days / max(1.0, half_life_days))
        return round(self.confidence * (floor + (1.0 - floor) * decay), 3)


class ChangeEvent(BaseModel):
    id: str  # full commit sha
    author: str = ""
    email: str = ""
    timestamp: datetime = Field(default_factory=utcnow)
    subject: str = ""
    body: str = ""
    files: list[str] = Field(default_factory=list)
    insertions: int = 0
    deletions: int = 0

    @property
    def message(self) -> str:
        return (self.subject + ("\n\n" + self.body if self.body else "")).strip()

    @property
    def short_sha(self) -> str:
        return self.id[:8]


class ContextLink(BaseModel):
    src: str
    dst: str
    kind: EdgeKind
    data: dict[str, Any] = Field(default_factory=dict)
