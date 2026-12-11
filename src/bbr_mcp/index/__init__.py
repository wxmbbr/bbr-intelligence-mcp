"""Search index back-ends. Both store the same data and answer the same calls.

* ``SQLiteIndex``: one file, FTS5 for keywords and exact cosine in NumPy.
  For a laptop, tests and small pilots (up to roughly 100k passages).
* ``PostgresIndex``: Postgres + pgvector (HNSW) + full-text search. For
  production (managed Postgres on AWS RDS, Huawei RDS, Render, or Swiss/EU hosts).

Search only ever returns passages of a document's *active* revision, so a
re-upload becomes visible atomically when ``save_document`` switches revision.
"""

from __future__ import annotations

from ..config import Settings
from .base import IndexStore


def make_index(settings: Settings) -> IndexStore:
    if settings.index_backend == "sqlite":
        from .sqlite import SQLiteIndex

        settings.data_dir.mkdir(parents=True, exist_ok=True)
        return SQLiteIndex(settings.data_dir / "index.sqlite3", settings.embedding_dim)
    if settings.index_backend == "postgres":
        from .postgres import PostgresIndex

        if not settings.database_url:
            raise RuntimeError("BBR_INDEX_BACKEND=postgres needs DATABASE_URL")
        return PostgresIndex(settings.database_url, settings.embedding_dim)
    raise RuntimeError(f"Unknown BBR_INDEX_BACKEND: {settings.index_backend}")


__all__ = ["IndexStore", "make_index"]
