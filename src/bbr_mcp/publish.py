"""Publish: copy what the document manager indexed on this computer to a shared index.

The manager on your Mac is the authoring tool: it reads your folders, cuts documents
into passages and embeds them into ``BBR_DATA_DIR/index.sqlite3``. *Publish* copies
those documents, passages and vectors as they are into the index the MCP server
serves (Postgres + pgvector, locally in Docker today, in the cloud later). Nothing is
extracted or embedded again, so publishing costs no API calls.

* Only what changed is copied (a document's index revision changes whenever its
  passages change). Changing tags or a document number updates only the document row.
* A changed document switches to its new passages in one step, as on the server.
* ``originals``: optionally also upload the original files (read from the manager's
  source folders) to the server's file storage, for example MinIO or S3.
* ``prune``: also remove documents from the target that are no longer on this computer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .blobstore import BlobStore
from .index.base import IndexStore

# Document fields that may change without new passages.
META_FIELDS = ("company", "path", "topics", "region", "sha256", "size", "blob_key", "passages",
               "uploaded_by", "indexed_at", "embedder", "doc_number", "doc_revision")


class SourceFiles:
    """Finds the original file of a logical document path in the manager's source folders
    (``BBR_DATA_DIR/sources.json``): the first folder has no prefix, later ones ``prefix/``."""

    def __init__(self, data_dir: Path | str):
        config = Path(data_dir) / "sources.json"
        sources = json.loads(config.read_text("utf-8")).get("sources", []) if config.exists() else []
        # longest prefix first, so "cmi-drawings/x" is not taken for the unprefixed source
        self.sources = sorted(sources, key=lambda s: len(s.get("prefix") or ""), reverse=True)

    def find(self, path: str) -> Path | None:
        for source in self.sources:
            prefix = source.get("prefix") or ""
            if prefix and not path.startswith(prefix + "/"):
                continue
            rel = path[len(prefix) + 1:] if prefix else path
            file = Path(source["path"]) / rel
            if file.is_file():
                return file
        return None


def publish(source: IndexStore, target: IndexStore, *, originals: BlobStore | None = None,
            files: SourceFiles | None = None, prune: bool = False, dry_run: bool = False,
            region: str | None = None, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Copy documents, passages and vectors from ``source`` to ``target``. Returns counts.

    ``region``: record this data region on the published documents (a server serves only
    its own region, e.g. "ch" for a Swiss deployment), whatever the local index says."""
    say = progress or (lambda _msg: None)
    stats = {"published": 0, "updated": 0, "unchanged": 0, "removed": 0, "skipped": 0,
             "originals_uploaded": 0, "originals_missing": 0, "passages_copied": 0,
             "only_in_target": 0, "embedders": {}, "problems": []}
    target_dim = getattr(target, "dim", None)
    existing = {d["doc_id"]: d for d in target.list_documents()}
    docs = source.list_documents()
    for n, doc in enumerate(docs, 1):
        if region:
            doc = {**doc, "region": region}
        stats["embedders"][doc.get("embedder") or "unknown"] = stats["embedders"].get(doc.get("embedder") or "unknown", 0) + 1
        old = existing.get(doc["doc_id"])
        same_passages = old is not None and old["revision"] == doc["revision"]
        if same_passages:
            changed = any(_norm(old.get(f)) != _norm(doc.get(f)) for f in META_FIELDS)
            action = "updated" if changed else "unchanged"
        else:
            action = "published"
        if action != "unchanged" and not dry_run:
            if action == "published":
                rows = source.get_passages(doc["doc_id"], doc["revision"])
                if not rows:
                    stats["skipped"] += 1
                    stats["problems"].append(f"{doc['path']}: no passages in the local index")
                    continue
                if target_dim and len(rows[0][4]) != target_dim:
                    stats["skipped"] += 1
                    stats["problems"].append(
                        f"{doc['path']}: vectors have {len(rows[0][4])} dimensions, the target index "
                        f"{target_dim} (set BBR_EMBEDDING_DIM the same on both sides)")
                    continue
                # clear a half-copied earlier attempt, keep what is live until the switch
                target.delete_passages(doc["doc_id"], keep_revision=old["revision"] if old else None)
                target.add_passages(doc["doc_id"], doc["revision"], rows)
                target.save_document(doc)  # the new passages become searchable here
                target.delete_passages(doc["doc_id"], keep_revision=doc["revision"])
                stats["passages_copied"] += len(rows)
            else:
                target.save_document(doc)
        stats[action] += 1
        if originals is not None and not dry_run:
            _upload_original(doc, originals, files, stats)
        if action != "unchanged":
            say(f"[{n}/{len(docs)}] {action}: {doc['path']}")
    local_ids = {d["doc_id"] for d in docs}
    for doc_id, old in existing.items():
        if doc_id in local_ids:
            continue
        if not prune:
            stats["only_in_target"] += 1
            continue
        if not dry_run:
            target.delete_document(doc_id)
            if originals is not None and old.get("blob_key"):
                originals.delete(old["blob_key"])
        stats["removed"] += 1
        say(f"removed: {old['path']}")
    return stats


def _upload_original(doc: dict[str, Any], originals: BlobStore, files: SourceFiles | None,
                     stats: dict[str, Any]) -> None:
    key = doc.get("blob_key")
    if not key or originals.exists(key):
        return
    file = files.find(doc["path"]) if files else None
    if file is None:
        stats["originals_missing"] += 1
        return
    originals.put(key, file.read_bytes())
    stats["originals_uploaded"] += 1


def _norm(value: Any) -> Any:
    return list(value) if isinstance(value, (list, tuple)) else value
