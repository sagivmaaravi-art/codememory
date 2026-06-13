"""Temporal layer: change history, per-file churn statistics, decision records,
and index metadata (e.g. last indexed commit). SQLite-backed.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..models import ChangeEvent, DecisionNode, parse_dt, utcnow


@dataclass
class FileStat:
    path: str
    commit_count: int
    last_commit: datetime
    weighted_activity: float  # recency-decayed commit count
    churn_rate: float         # saturated 0..1


class HistoryDB:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(db_path), check_same_thread=False)
        self._con.executescript(
            """CREATE TABLE IF NOT EXISTS commits (
                 sha TEXT PRIMARY KEY, author TEXT, email TEXT, ts TEXT,
                 subject TEXT, body TEXT, insertions INTEGER, deletions INTEGER);
               CREATE TABLE IF NOT EXISTS commit_files (
                 sha TEXT, path TEXT, PRIMARY KEY (sha, path));
               CREATE TABLE IF NOT EXISTS decisions (
                 id TEXT PRIMARY KEY, source_commit TEXT, created_at TEXT, data TEXT);
               CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
               CREATE INDEX IF NOT EXISTS ix_cf_path ON commit_files(path);"""
        )
        self._con.commit()

    # --- commits ----------------------------------------------------------
    def add_changes(self, events: list[ChangeEvent]) -> None:
        cur = self._con.cursor()
        cur.executemany(
            "INSERT OR REPLACE INTO commits VALUES (?,?,?,?,?,?,?,?)",
            [(e.id, e.author, e.email, e.timestamp.isoformat(), e.subject,
              e.body, e.insertions, e.deletions) for e in events])
        cur.executemany(
            "INSERT OR IGNORE INTO commit_files VALUES (?,?)",
            [(e.id, p) for e in events for p in e.files])
        self._con.commit()

    def _row_to_event(self, row, files: list[str]) -> ChangeEvent:
        sha, author, email, ts, subject, body, ins, dels = row
        return ChangeEvent(id=sha, author=author, email=email,
                           timestamp=parse_dt(ts), subject=subject, body=body,
                           files=files, insertions=ins, deletions=dels)

    def get_commit(self, sha: str) -> ChangeEvent | None:
        row = self._con.execute(
            "SELECT * FROM commits WHERE sha=?", (sha,)).fetchone()
        if not row:
            return None
        files = [p for (p,) in self._con.execute(
            "SELECT path FROM commit_files WHERE sha=?", (sha,))]
        return self._row_to_event(row, files)

    def commits_for_file(self, path: str) -> list[ChangeEvent]:
        shas = [s for (s,) in self._con.execute(
            "SELECT sha FROM commit_files WHERE path=?", (path,))]
        out = [c for s in shas if (c := self.get_commit(s))]
        return sorted(out, key=lambda c: c.timestamp)

    def commit_count(self) -> int:
        return int(self._con.execute("SELECT COUNT(*) FROM commits").fetchone()[0])

    def commit_span(self) -> tuple[datetime, datetime] | None:
        row = self._con.execute("SELECT MIN(ts), MAX(ts) FROM commits").fetchone()
        if not row or not row[0]:
            return None
        return parse_dt(row[0]), parse_dt(row[1])

    def top_contributors(self, limit: int = 5) -> list[tuple[str, int]]:
        return list(self._con.execute(
            "SELECT author, COUNT(*) c FROM commits GROUP BY author"
            " ORDER BY c DESC LIMIT ?", (limit,)))

    # --- churn --------------------------------------------------------------
    def file_stats(self, *, now: datetime | None = None,
                   half_life_days: float = 90.0,
                   saturation: float = 3.0) -> dict[str, FileStat]:
        now = now or utcnow()
        rows = self._con.execute(
            "SELECT cf.path, c.ts FROM commit_files cf JOIN commits c ON c.sha = cf.sha")
        acc: dict[str, list[datetime]] = {}
        for path, ts in rows:
            acc.setdefault(path, []).append(parse_dt(ts))
        stats: dict[str, FileStat] = {}
        for path, timestamps in acc.items():
            weighted = sum(
                math.pow(0.5, max(0.0, (now - ts).total_seconds() / 86400.0)
                         / half_life_days)
                for ts in timestamps)
            stats[path] = FileStat(
                path=path, commit_count=len(timestamps),
                last_commit=max(timestamps),
                weighted_activity=round(weighted, 4),
                churn_rate=round(weighted / (weighted + saturation), 4))
        return stats

    def weighted_activity(self, paths: list[str], since: datetime,
                          *, now: datetime | None = None,
                          half_life_days: float = 90.0) -> float:
        """Recency-weighted commit activity on `paths` strictly after `since`.

        Drives decision decay: how much have the justified files moved since
        the decision was made?
        """
        if not paths:
            return 0.0
        now = now or utcnow()
        q = ",".join("?" for _ in paths)
        rows = self._con.execute(
            f"SELECT DISTINCT c.sha, c.ts FROM commits c"
            f" JOIN commit_files cf ON cf.sha = c.sha WHERE cf.path IN ({q})",
            paths).fetchall()
        total = 0.0
        for _sha, ts in rows:
            t = parse_dt(ts)
            if t > since:
                total += math.pow(
                    0.5, max(0.0, (now - t).total_seconds() / 86400.0) / half_life_days)
        return round(total, 4)

    # --- decisions ------------------------------------------------------------
    def upsert_decisions(self, decisions: list[DecisionNode]) -> None:
        self._con.executemany(
            "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?)",
            [(d.id, d.source_commit, d.created_at.isoformat(),
              json.dumps(d.model_dump(mode="json"))) for d in decisions])
        self._con.commit()

    def get_decision(self, decision_id: str) -> DecisionNode | None:
        row = self._con.execute(
            "SELECT data FROM decisions WHERE id=?", (decision_id,)).fetchone()
        return DecisionNode.model_validate(json.loads(row[0])) if row else None

    def list_decisions(self, limit: int = 100) -> list[DecisionNode]:
        rows = self._con.execute(
            "SELECT data FROM decisions ORDER BY created_at DESC LIMIT ?", (limit,))
        return [DecisionNode.model_validate(json.loads(r[0])) for r in rows]

    def decision_count(self) -> int:
        return int(self._con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])

    # --- meta ---------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        self._con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))
        self._con.commit()

    def get_meta(self, key: str) -> str | None:
        row = self._con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self._con.close()
