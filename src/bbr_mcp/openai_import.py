"""Import the text of files already in an OpenAI vector store, and re-embed it here.

OpenAI does not let you download the vectors of a vector store, and embeddings from
different models cannot be mixed anyway. What it does return is the *parsed text* of
each file (``GET /v1/vector_stores/{id}/files/{file_id}/content``). This command
fetches that text and indexes it like a Markdown document, under
``openai-import/<vector store>/<file name>.md``, with the topic tags you give.

Use it for documents you no longer have locally. Where you still have the original
file, index the original instead: it keeps page numbers and headings.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .ranking import parse_topics

SAFE = re.compile(r"[^\w.() -]+", re.UNICODE)


def import_vector_store(service, principal, vector_store_id: str, topics: Any, company: str,
                        client=None, log: Callable[[str], None] = print) -> dict[str, int]:
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=service.settings.openai_api_key or None)
    stats = {"indexed": 0, "unchanged": 0, "retagged": 0, "empty": 0, "failed": 0}
    store = SAFE.sub("_", vector_store_id)[:60]
    for item in client.vector_stores.files.list(vector_store_id=vector_store_id, limit=100):
        try:
            name = item.id
            try:
                name = client.files.retrieve(item.id).filename or item.id
            except Exception:  # the file object may be gone; the vector store copy remains
                pass
            parts = [c.text for c in client.vector_stores.files.content(item.id, vector_store_id=vector_store_id)
                     if getattr(c, "text", None)]
            text = "\n\n".join(parts).strip()
            if not text:
                stats["empty"] += 1
                log(f"empty: {name}")
                continue
            body = f"<!-- Imported from OpenAI vector store {vector_store_id}, file {item.id} -->\n# {name}\n\n{text}\n"
            path = f"openai-import/{store}/{SAFE.sub('_', name).strip(' .')[:120]}.md"
            result = service.ingest(principal, path, body.encode("utf-8"), parse_topics(topics), company)
            stats[result["status"]] = stats.get(result["status"], 0) + 1
            log(f"{result['status']}: {path}")
        except Exception as exc:
            stats["failed"] += 1
            log(f"failed: {item.id}: {exc}")
    return stats
