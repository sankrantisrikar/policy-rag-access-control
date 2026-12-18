"""All storage goes through this module.

Default backend: SQLite. To move to PostgreSQL plus pgvector, re-implement the
Store class against sql/pgvector_schema.sql. Nothing outside this file runs SQL.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    department TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    ord INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL
);
-- One row per (chunk, role). The permission filter is a join on this table.
CREATE TABLE IF NOT EXISTS chunk_roles (
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    role TEXT NOT NULL,
    PRIMARY KEY (chunk_id, role)
);
CREATE INDEX IF NOT EXISTS idx_chunk_roles_role ON chunk_roles(role);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user TEXT NOT NULL,
    role TEXT NOT NULL,
    question TEXT NOT NULL,
    retrieved_chunk_ids TEXT NOT NULL,
    retrieved_doc_ids TEXT NOT NULL,
    cited_doc_ids TEXT NOT NULL,
    refused INTEGER NOT NULL,
    answerer TEXT NOT NULL
);
"""

_CHUNK_SELECT = """
SELECT c.chunk_id, c.doc_id, d.title, d.department, c.ord, c.text, c.embedding,
       (SELECT group_concat(r2.role) FROM chunk_roles r2 WHERE r2.chunk_id = c.chunk_id)
FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
"""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    department: str
    ord: int
    text: str
    allowed_roles: tuple[str, ...]
    embedding: np.ndarray

    @property
    def search_text(self) -> str:
        return f"{self.title}. {self.text}"


class Store:
    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    # ---- corpus -----------------------------------------------------------
    def reset_corpus(self) -> None:
        with self._lock, self._conn:
            for table in ("chunk_roles", "chunks", "documents", "meta"):
                self._conn.execute(f"DELETE FROM {table}")

    def add_document(self, doc_id: str, title: str, department: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO documents VALUES (?, ?, ?)", (doc_id, title, department))

    def add_chunk(self, chunk_id: str, doc_id: str, ord_: int, text: str,
                  embedding: np.ndarray, allowed_roles: list[str]) -> None:
        if not allowed_roles:
            raise ValueError(f"chunk {chunk_id} has no allowed roles")
        blob = np.asarray(embedding, dtype=np.float32).tobytes()
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", (chunk_id, doc_id, ord_, text, blob))
            self._conn.executemany("INSERT INTO chunk_roles VALUES (?, ?)", [(chunk_id, r) for r in allowed_roles])

    def chunks_for_role(self, role: str) -> list[Chunk]:
        """The permission filter. Only chunks the role may read leave the database."""
        sql = (_CHUNK_SELECT + "JOIN chunk_roles r ON r.chunk_id = c.chunk_id "
               "WHERE r.role = ? ORDER BY c.chunk_id")
        return self._chunks(sql, (role,))

    def all_chunks_unfiltered(self) -> list[Chunk]:
        """No permission filter. For ingestion checks, tests and the unsafe eval baseline only."""
        return self._chunks(_CHUNK_SELECT + "ORDER BY c.chunk_id", ())

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        rows = self._chunks(_CHUNK_SELECT + "WHERE c.chunk_id = ?", (chunk_id,))
        return rows[0] if rows else None

    def _chunks(self, sql: str, params: tuple) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [Chunk(r[0], r[1], r[2], r[3], r[4], r[5], tuple(sorted(r[7].split(","))),
                      np.frombuffer(r[6], dtype=np.float32)) for r in rows]

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    # ---- audit log --------------------------------------------------------
    def log_request(self, user: str, role: str, question: str, retrieved_chunk_ids: list[str],
                    retrieved_doc_ids: list[str], cited_doc_ids: list[str], refused: bool, answerer: str) -> int:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO audit_log (ts, user, role, question, retrieved_chunk_ids, retrieved_doc_ids,"
                " cited_doc_ids, refused, answerer) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, user, role, question, json.dumps(retrieved_chunk_ids), json.dumps(retrieved_doc_ids),
                 json.dumps(cited_doc_ids), int(refused), answerer))
        return cur.lastrowid

    def audit_rows(self, user: str | None = None, doc_id: str | None = None, limit: int = 100) -> list[dict]:
        """Newest first. Filter by user, or by a doc id that was retrieved."""
        sql, params = "SELECT * FROM audit_log WHERE 1=1", []
        if user:
            sql += " AND user = ?"
            params.append(user)
        if doc_id:
            sql += " AND retrieved_doc_ids LIKE ?"
            params.append(f'%"{doc_id}"%')
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            cur = self._conn.execute(sql, params)
            cols = [c[0] for c in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        for row in rows:
            for key in ("retrieved_chunk_ids", "retrieved_doc_ids", "cited_doc_ids"):
                row[key] = json.loads(row[key])
            row["refused"] = bool(row["refused"])
        return rows

    def close(self) -> None:
        self._conn.close()
