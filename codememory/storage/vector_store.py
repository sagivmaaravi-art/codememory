"""Vector storage.

Default: ``SqliteVectorStore`` — embedded, zero-server, numpy cosine search
with an in-memory matrix cache per collection. Comfortable to ~100k chunks,
which covers the local-first target. A guarded Chroma adapter is provided for
the ``[chroma]`` extra (same interface) for bigger repos.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass
class Hit:
    id: str
    score: float
    text: str
    meta: dict[str, Any]


class VectorStore(Protocol):
    def add(self, collection: str, ids: list[str], texts: list[str],
            vectors: np.ndarray, metas: list[dict], paths: list[str]) -> None: ...
    def delete_by_path(self, collection: str, paths: list[str]) -> int: ...
    def search(self, collection: str, query_vec: np.ndarray, k: int = 8) -> list[Hit]: ...
    def count(self, collection: str) -> int: ...


class SqliteVectorStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(db_path), check_same_thread=False)
        self._con.execute(
            """CREATE TABLE IF NOT EXISTS embeddings (
                 id TEXT NOT NULL, collection TEXT NOT NULL,
                 path TEXT NOT NULL DEFAULT '',
                 dim INTEGER NOT NULL, vector BLOB NOT NULL,
                 text TEXT NOT NULL, meta TEXT NOT NULL,
                 PRIMARY KEY (collection, id))"""
        )
        self._con.execute(
            "CREATE INDEX IF NOT EXISTS ix_emb_path ON embeddings(collection, path)"
        )
        self._con.commit()
        self._cache: dict[str, tuple[list[str], list[str], list[dict], np.ndarray]] = {}

    def add(self, collection: str, ids: list[str], texts: list[str],
            vectors: np.ndarray, metas: list[dict], paths: list[str]) -> None:
        rows = [
            (ids[i], collection, paths[i], int(vectors.shape[1]),
             vectors[i].astype(np.float32).tobytes(), texts[i], json.dumps(metas[i]))
            for i in range(len(ids))
        ]
        self._con.executemany(
            "INSERT OR REPLACE INTO embeddings (id, collection, path, dim, vector, text, meta)"
            " VALUES (?,?,?,?,?,?,?)", rows)
        self._con.commit()
        self._cache.pop(collection, None)

    def delete_by_path(self, collection: str, paths: list[str]) -> int:
        if not paths:
            return 0
        q = ",".join("?" for _ in paths)
        cur = self._con.execute(
            f"DELETE FROM embeddings WHERE collection=? AND path IN ({q})",
            [collection, *paths])
        self._con.commit()
        self._cache.pop(collection, None)
        return cur.rowcount

    def _load(self, collection: str):
        if collection not in self._cache:
            cur = self._con.execute(
                "SELECT id, text, meta, dim, vector FROM embeddings WHERE collection=?",
                (collection,))
            ids, texts, metas, vecs = [], [], [], []
            for rid, text, meta, dim, blob in cur.fetchall():
                ids.append(rid)
                texts.append(text)
                metas.append(json.loads(meta))
                vecs.append(np.frombuffer(blob, dtype=np.float32, count=dim))
            matrix = (np.vstack(vecs) if vecs
                      else np.zeros((0, 1), dtype=np.float32))
            self._cache[collection] = (ids, texts, metas, matrix)
        return self._cache[collection]

    def search(self, collection: str, query_vec: np.ndarray, k: int = 8) -> list[Hit]:
        ids, texts, metas, matrix = self._load(collection)
        if not ids:
            return []
        q = query_vec.astype(np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        scores = matrix @ q
        order = np.argsort(scores)[::-1][:k]
        return [Hit(id=ids[i], score=float(scores[i]), text=texts[i], meta=metas[i])
                for i in order]

    def count(self, collection: str) -> int:
        cur = self._con.execute(
            "SELECT COUNT(*) FROM embeddings WHERE collection=?", (collection,))
        return int(cur.fetchone()[0])

    def close(self) -> None:
        self._con.close()


class ChromaVectorStore:  # pragma: no cover - optional extra, experimental
    def __init__(self, db_path: Path) -> None:
        import chromadb  # type: ignore
        self._client = chromadb.PersistentClient(path=str(db_path))

    def _col(self, name: str):
        return self._client.get_or_create_collection(name)

    def add(self, collection, ids, texts, vectors, metas, paths) -> None:
        for m, p in zip(metas, paths):
            m["_path"] = p
        self._col(collection).upsert(
            ids=ids, documents=texts, embeddings=vectors.tolist(), metadatas=metas)

    def delete_by_path(self, collection, paths) -> int:
        if paths:
            self._col(collection).delete(where={"_path": {"$in": paths}})
        return 0

    def search(self, collection, query_vec, k: int = 8) -> list[Hit]:
        res = self._col(collection).query(
            query_embeddings=[query_vec.tolist()], n_results=k)
        out: list[Hit] = []
        for i, rid in enumerate(res["ids"][0]):
            out.append(Hit(
                id=rid, score=1.0 - float(res["distances"][0][i]),
                text=res["documents"][0][i], meta=res["metadatas"][0][i] or {}))
        return out

    def count(self, collection) -> int:
        return self._col(collection).count()
