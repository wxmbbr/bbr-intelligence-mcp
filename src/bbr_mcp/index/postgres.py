"""Production index: Postgres + pgvector (HNSW, cosine) + Postgres full-text search.

Text is tokenised the same way as the SQLite FTS5 index: lowercase, every
non-letter/digit is a separator, so "CMI-BT 0.6-15" becomes "cmi bt 0 6 15" and
codes are matched as adjacent token phrases.
"""

from __future__ import annotations

import json
from typing import Any

from ..ranking import build_pg_tsquery
from .base import DOC_FIELDS, KEY_FIELDS

TSV = "to_tsvector('simple', regexp_replace(lower(coalesce(section, '') || ' ' || text), '[^[:alnum:]]+', ' ', 'g'))"


def schema(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, company TEXT NOT NULL, path TEXT NOT NULL, topics JSONB NOT NULL,
    region TEXT NOT NULL, sha256 TEXT NOT NULL, revision TEXT NOT NULL, size BIGINT NOT NULL,
    blob_key TEXT NOT NULL, passages INTEGER NOT NULL, uploaded_by TEXT, indexed_at TEXT,
    embedder TEXT, UNIQUE(company, path)
);
CREATE TABLE IF NOT EXISTS passages (
    id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, revision TEXT NOT NULL, ord INTEGER NOT NULL,
    page INTEGER NOT NULL, section TEXT NOT NULL, text TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS ({TSV}) STORED
);
CREATE INDEX IF NOT EXISTS passages_doc ON passages(doc_id, revision);
CREATE INDEX IF NOT EXISTS passages_tsv ON passages USING gin(tsv);
CREATE INDEX IF NOT EXISTS passages_embedding ON passages USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, label TEXT, user_name TEXT,
    company TEXT NOT NULL, role TEXT NOT NULL, topics JSONB NOT NULL, created_at TEXT,
    revoked_at TEXT
);
ALTER TABLE documents ADD COLUMN IF NOT EXISTS doc_number TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS doc_revision TEXT;
"""


def _vec(vector: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.7g}" for v in vector) + "]"


HIT_COLUMNS = "p.id, p.doc_id, d.path AS source, p.page, p.section, p.text, d.doc_number, d.doc_revision"
ACTIVE_JOIN = "JOIN documents d ON d.doc_id = p.doc_id AND d.revision = p.revision"


class PostgresIndex:
    def __init__(self, database_url: str, dim: int):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        self.dim = dim
        self.pool = ConnectionPool(database_url, min_size=1, max_size=10,
                                   kwargs={"row_factory": dict_row}, open=True)
        with self.pool.connection() as conn:
            conn.execute(schema(dim))

    def close(self) -> None:
        self.pool.close()

    def _all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self.pool.connection() as conn:
            return list(conn.execute(sql, params).fetchall())

    def _one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        with self.pool.connection() as conn:
            return conn.execute(sql, params).fetchone()

    # ------------------------------------------------------------------ documents
    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM documents WHERE doc_id=%s", (doc_id,))

    def list_documents(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM documents ORDER BY company, path")

    def save_document(self, doc: dict[str, Any]) -> None:
        values = [json.dumps(doc["topics"]) if f == "topics" else doc.get(f) for f in DOC_FIELDS]
        updates = ", ".join(f"{f}=EXCLUDED.{f}" for f in DOC_FIELDS if f != "doc_id")
        with self.pool.connection() as conn:
            conn.execute(
                f"INSERT INTO documents ({', '.join(DOC_FIELDS)}) VALUES ({', '.join(['%s'] * len(DOC_FIELDS))}) "
                f"ON CONFLICT (doc_id) DO UPDATE SET {updates}",
                values,
            )

    def delete_document(self, doc_id: str) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id=%s", (doc_id,))
            conn.execute("DELETE FROM passages WHERE doc_id=%s", (doc_id,))

    # ------------------------------------------------------------------ passages
    def add_passages(self, doc_id: str, revision: str, rows: list[tuple]) -> None:
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO passages (id, doc_id, revision, ord, page, section, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)",
                [(f"{doc_id}:{revision}:{o}", doc_id, revision, o, page, section, text, _vec(vec))
                 for o, page, section, text, vec in rows],
            )

    def get_passages(self, doc_id: str, revision: str) -> list[tuple]:
        """Rows (ord, page, section, text, vector) of one revision, in order."""
        rows = self._all(
            "SELECT ord, page, section, text, embedding::text AS v FROM passages "
            "WHERE doc_id=%s AND revision=%s ORDER BY ord",
            (doc_id, revision),
        )
        return [(r["ord"], r["page"], r["section"], r["text"], json.loads(r["v"])) for r in rows]

    def delete_passages(self, doc_id: str, keep_revision: str | None = None) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM passages WHERE doc_id=%s AND revision <> %s", (doc_id, keep_revision or ""))

    def count_passages(self) -> int:
        return int(self._one("SELECT count(*) AS n FROM passages")["n"])

    def vector_search(self, vector: list[float], doc_ids: list[str], limit: int) -> list[dict[str, Any]]:
        if not doc_ids or limit <= 0:
            return []
        rows = self._all(
            f"SELECT {HIT_COLUMNS}, p.embedding <=> %s::vector AS distance FROM passages p {ACTIVE_JOIN} "
            "WHERE p.doc_id = ANY(%s) ORDER BY distance LIMIT %s",
            (_vec(vector), doc_ids, int(limit)),
        )
        for r in rows:
            r["distance"] = round(float(r["distance"]), 4)
        return rows

    def keyword_search(self, query: str, doc_ids: list[str], limit: int) -> list[dict[str, Any]]:
        tsquery = build_pg_tsquery(query)
        if not tsquery or not doc_ids or limit <= 0:
            return []
        return self._all(
            f"SELECT {HIT_COLUMNS}, -ts_rank_cd(p.tsv, q) AS rank "
            f"FROM passages p {ACTIVE_JOIN}, to_tsquery('simple', %s) q "
            "WHERE p.tsv @@ q AND p.doc_id = ANY(%s) ORDER BY rank LIMIT %s",
            (tsquery, doc_ids, int(limit)),
        )

    # ------------------------------------------------------------------ API keys
    def save_key(self, key: dict[str, Any]) -> None:
        values = [json.dumps(key["topics"]) if f == "topics" else key.get(f) for f in KEY_FIELDS]
        updates = ", ".join(f"{f}=EXCLUDED.{f}" for f in KEY_FIELDS if f != "key_id")
        with self.pool.connection() as conn:
            conn.execute(
                f"INSERT INTO api_keys ({', '.join(KEY_FIELDS)}) VALUES ({', '.join(['%s'] * len(KEY_FIELDS))}) "
                f"ON CONFLICT (key_id) DO UPDATE SET {updates}",
                values,
            )

    def get_key_by_hash(self, key_hash: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM api_keys WHERE key_hash=%s", (key_hash,))

    def list_keys(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM api_keys ORDER BY created_at")

    def revoke_key(self, key_id: str, when: str) -> bool:
        with self.pool.connection() as conn:
            cur = conn.execute(
                "UPDATE api_keys SET revoked_at=%s WHERE key_id=%s AND revoked_at IS NULL", (when, key_id)
            )
            return cur.rowcount > 0
