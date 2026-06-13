"""SQLite persistence for the NetworkX knowledge graph."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import networkx as nx


class GraphStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(db_path), check_same_thread=False)
        self._con.executescript(
            """CREATE TABLE IF NOT EXISTS nodes (
                 id TEXT PRIMARY KEY, kind TEXT, name TEXT, path TEXT, data TEXT);
               CREATE TABLE IF NOT EXISTS edges (
                 src TEXT, dst TEXT, kind TEXT, data TEXT,
                 PRIMARY KEY (src, dst, kind));
               CREATE INDEX IF NOT EXISTS ix_nodes_path ON nodes(path);
               CREATE INDEX IF NOT EXISTS ix_edges_dst ON edges(dst);"""
        )
        self._con.commit()

    def save(self, G: nx.MultiDiGraph) -> None:
        cur = self._con.cursor()
        cur.execute("DELETE FROM nodes")
        cur.execute("DELETE FROM edges")
        cur.executemany(
            "INSERT INTO nodes (id, kind, name, path, data) VALUES (?,?,?,?,?)",
            [(n, d.get("kind", ""), d.get("name", ""), d.get("path", ""),
              json.dumps(d)) for n, d in G.nodes(data=True)])
        cur.executemany(
            "INSERT OR REPLACE INTO edges (src, dst, kind, data) VALUES (?,?,?,?)",
            [(u, v, k, json.dumps(d)) for u, v, k, d in G.edges(keys=True, data=True)])
        self._con.commit()

    def load(self) -> nx.MultiDiGraph:
        G: nx.MultiDiGraph = nx.MultiDiGraph()
        for nid, data in self._con.execute("SELECT id, data FROM nodes"):
            G.add_node(nid, **json.loads(data))
        for src, dst, kind, data in self._con.execute(
                "SELECT src, dst, kind, data FROM edges"):
            attrs = json.loads(data)
            attrs.pop("kind", None)
            G.add_edge(src, dst, key=kind, kind=kind, **attrs)
        return G

    def node_count(self) -> int:
        return int(self._con.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])

    def close(self) -> None:
        self._con.close()
