"""Single-file index: SQLite tables + FTS5 keyword index + NumPy cosine search."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..ranking import build_fts_query
from .base import ADDED_DOC_COLUMNS, DOC_FIELDS, KEY_FIELDS

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, company TEXT NOT NULL, path TEXT NOT NULL, topics TEXT NOT NULL,
    region TEXT NOT NULL, sha256 TEXT NOT NULL, revision TEXT NOT NULL, size INTEGER NOT NULL,
    blob_key TEXT NOT NULL, passages INTEGER NOT NULL, uploaded_by TEXT, indexed_at TEXT,
    embedder TEXT, UNIQUE(company, path)
);
CREATE TABLE IF NOT EXISTS passages (
    id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, revision TEXT NOT NULL, ord INTEGER NOT NULL,
    page INTEGER NOT NULL, section TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_doc ON passages(doc_id, revision);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
    text, section, id UNINDEXED, doc_id UNINDEXED, revision UNINDEXED,
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, label TEXT, user_name TEXT,
    company TEXT NOT NULL, role TEXT NOT NULL, topics TEXT NOT NULL, created_at TEXT,
    revoked_at TEXT
);
"""

HIT_COLUMNS = "p.id, p.doc_id, d.path AS source, p.page, p.section, p.text, d.doc_number, d.doc_revision"


class SQLiteIndex:
    def __init__(self, path: Path | str, dim: int):
        self.dim = dim
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        with self.lock, self.conn:
            if str(path) != ":memory:":
                self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)
            have = {r["name"] for r in self.conn.execute("PRAGMA table_info(documents)")}
            for column in ADDED_DOC_COLUMNS:
                if column not in have:
                    self.conn.execute(f"ALTER TABLE documents ADD COLUMN {column} TEXT")

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    # ------------------------------------------------------------------ documents
    @staticmethod
    def _doc(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        doc = dict(row)
        doc["topics"] = json.loads(doc["topics"])
        return doc

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.lock:
            return self._doc(self.conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone())

    def list_documents(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM documents ORDER BY company, path").fetchall()
        return [self._doc(r) for r in rows]

    def save_document(self, doc: dict[str, Any]) -> None:
        values = [json.dumps(doc["topics"]) if f == "topics" else doc.get(f) for f in DOC_FIELDS]
        with self.lock, self.conn:
            self.conn.execute(
                f"INSERT OR REPLACE INTO documents ({', '.join(DOC_FIELDS)}) "
                f"VALUES ({', '.join('?' * len(DOC_FIELDS))})",
                values,
            )

    def delete_document(self, doc_id: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            self.conn.execute("DELETE FROM passages WHERE doc_id=?", (doc_id,))
            self.conn.execute("DELETE FROM passages_fts WHERE doc_id=?", (doc_id,))

    # ------------------------------------------------------------------ passages
    def add_passages(self, doc_id: str, revision: str, rows: list[tuple]) -> None:
        with self.lock, self.conn:
            for ord_, page, section, text, vector in rows:
                pid = f"{doc_id}:{revision}:{ord_}"
                blob = np.asarray(vector, dtype=np.float32).tobytes()
                self.conn.execute(
                    "INSERT INTO passages (id, doc_id, revision, ord, page, section, text, vector) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (pid, doc_id, revision, ord_, page, section, text, blob),
                )
                self.conn.execute(
                    "INSERT INTO passages_fts (text, section, id, doc_id, revision) VALUES (?, ?, ?, ?, ?)",
                    (text, section, pid, doc_id, revision),
                )

    def get_passages(self, doc_id: str, revision: str) -> list[tuple]:
        """Rows (ord, page, section, text, vector) of one revision, in order (used by publish)."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT ord, page, section, text, vector FROM passages WHERE doc_id=? AND revision=? ORDER BY ord",
                (doc_id, revision),
            ).fetchall()
        return [(r["ord"], r["page"], r["section"], r["text"],
                 np.frombuffer(r["vector"], dtype=np.float32).tolist()) for r in rows]

    def delete_passages(self, doc_id: str, keep_revision: str | None = None) -> None:
        with self.lock, self.conn:
            for table in ("passages", "passages_fts"):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE doc_id=? AND revision != ?", (doc_id, keep_revision or "")
                )

    def storage(self) -> dict[str, int]:
        """File size, the part of it that is free (left by deleted passages and reused by new
        ones), and the number of passages."""
        with self.lock:
            page = self.conn.execute("PRAGMA page_size").fetchone()[0]
            pages = self.conn.execute("PRAGMA page_count").fetchone()[0]
            free = self.conn.execute("PRAGMA freelist_count").fetchone()[0]
            passages = self.conn.execute("SELECT count(*) FROM passages").fetchone()[0]
        return {"bytes": page * pages, "free_bytes": page * free, "passages": int(passages)}

    def compact(self) -> None:
        """Give the free space back to the disk (VACUUM)."""
        with self.lock:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.conn.execute("VACUUM")
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def count_passages(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT count(*) FROM passages").fetchone()[0])

    def vector_search(self, vector: list[float], doc_ids: list[str], limit: int) -> list[dict[str, Any]]:
        if not doc_ids or limit <= 0:
            return []
        with self.lock:
            rows = self.conn.execute(
                f"SELECT {HIT_COLUMNS}, p.vector FROM passages p "
                "JOIN documents d ON d.doc_id = p.doc_id AND d.revision = p.revision "
                "WHERE p.doc_id IN (SELECT value FROM json_each(?))",
                (json.dumps(doc_ids),),
            ).fetchall()
        if not rows:
            return []
        matrix = np.frombuffer(b"".join(r["vector"] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        query = np.asarray(vector, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(query) or 1.0)
        similarity = (matrix @ query) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-similarity)[:limit]
        hits = []
        for i in order:
            hit = {k: rows[i][k] for k in ("id", "doc_id", "source", "page", "section", "text",
                                           "doc_number", "doc_revision")}
            hit["distance"] = round(float(1.0 - similarity[i]), 4)
            hits.append(hit)
        return hits

    def keyword_search(self, query: str, doc_ids: list[str], limit: int) -> list[dict[str, Any]]:
        match = build_fts_query(query)
        if not match or not doc_ids or limit <= 0:
            return []
        with self.lock:
            try:
                rows = self.conn.execute(
                    f"SELECT {HIT_COLUMNS}, bm25(passages_fts, 1.0, 0.4) AS rank FROM passages_fts f "
                    "JOIN passages p ON p.id = f.id "
                    "JOIN documents d ON d.doc_id = p.doc_id AND d.revision = p.revision "
                    "WHERE passages_fts MATCH ? AND f.doc_id IN (SELECT value FROM json_each(?)) "
                    "ORDER BY rank LIMIT ?",
                    (match, json.dumps(doc_ids), int(limit)),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ API keys
    @staticmethod
    def _key(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        key = dict(row)
        key["topics"] = json.loads(key["topics"])
        return key

    def save_key(self, key: dict[str, Any]) -> None:
        values = [json.dumps(key["topics"]) if f == "topics" else key.get(f) for f in KEY_FIELDS]
        with self.lock, self.conn:
            self.conn.execute(
                f"INSERT OR REPLACE INTO api_keys ({', '.join(KEY_FIELDS)}) "
                f"VALUES ({', '.join('?' * len(KEY_FIELDS))})",
                values,
            )

    def get_key_by_hash(self, key_hash: str) -> dict[str, Any] | None:
        with self.lock:
            return self._key(self.conn.execute("SELECT * FROM api_keys WHERE key_hash=?", (key_hash,)).fetchone())

    def list_keys(self) -> list[dict[str, Any]]:
        with self.lock:
            return [self._key(r) for r in self.conn.execute("SELECT * FROM api_keys ORDER BY created_at").fetchall()]

    def revoke_key(self, key_id: str, when: str) -> bool:
        with self.lock, self.conn:
            cur = self.conn.execute(
                "UPDATE api_keys SET revoked_at=? WHERE key_id=? AND revoked_at IS NULL", (when, key_id)
            )
            return cur.rowcount > 0
