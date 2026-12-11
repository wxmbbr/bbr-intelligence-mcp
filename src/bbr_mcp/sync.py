"""Sync a local document folder (the person's master copy) to a running server.

Folder layout: the first folder level is the topic.

    BBR Documents/
      cmi/CMI technical manual.pdf        -> topics ["cmi"]
      stay-cable/...                      -> topics ["stay-cable"]
      bbr-topics.json                     -> optional: {"cmi": ["cmi", "cmx"]}

Only new or changed files are uploaded (compared by SHA-256). ``--prune`` also
deletes documents on the server that no longer exist locally, limited to the
topic folders that were synced.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import httpx

from .extract import ALLOWED_EXTENSIONS
from .ranking import parse_topics
from .service import normalize_path

TOPIC_FILE = "bbr-topics.json"


def plan_files(root: Path) -> list[dict[str, Any]]:
    root = Path(root)
    mapping: dict[str, list[str]] = {}
    topic_file = root / TOPIC_FILE
    if topic_file.exists():
        mapping = {k: parse_topics(v) for k, v in json.loads(topic_file.read_text("utf-8")).items()}
    files = []
    for file in sorted(root.rglob("*")):
        rel = file.relative_to(root)
        if not file.is_file() or file.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        if any(part.startswith((".", "~$")) for part in rel.parts):
            continue  # hidden files and Office lock files
        folder = rel.parts[0] if len(rel.parts) > 1 else ""
        topics = mapping.get(folder) or parse_topics(folder)
        files.append({"file": file, "path": normalize_path(rel.as_posix()), "topics": topics,
                      "folder": folder})
    return files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_folder(root: Path, url: str, key: str, company: str | None = None, prune: bool = False,
                dry_run: bool = False, client: httpx.Client | None = None,
                log: Callable[[str], None] = print) -> dict[str, int]:
    own_client = client is None
    client = client or httpx.Client(base_url=url.rstrip("/"), timeout=600)
    headers = {"Authorization": f"Bearer {key}"}
    try:
        who = client.get("/api/whoami", headers=headers)
        who.raise_for_status()
        company = company or who.json()["company"]
        remote_list = client.get("/api/documents", headers=headers)
        remote_list.raise_for_status()
        remote = {d["path"]: d for d in remote_list.json() if d["company"] == company}
        stats = {"uploaded": 0, "retagged": 0, "unchanged": 0, "deleted": 0, "failed": 0}
        local = plan_files(root)
        for item in local:
            existing = remote.get(item["path"])
            if existing and existing["sha256"] == sha256_file(item["file"]) \
                    and existing["topics"] == item["topics"]:
                stats["unchanged"] += 1
                continue
            log(f"{'would upload' if dry_run else 'upload'}: {item['path']} {item['topics']}")
            if dry_run:
                continue
            with item["file"].open("rb") as handle:
                response = client.post(
                    "/api/documents", headers=headers,
                    data={"path": item["path"], "topics": ",".join(item["topics"]), "company": company},
                    files={"file": (item["file"].name, handle)},
                )
            if response.status_code >= 400:
                stats["failed"] += 1
                log(f"  failed ({response.status_code}): {response.text[:300]}")
                continue
            status = response.json()["status"]
            stats["uploaded" if status == "indexed" else status] += 1
        if prune:
            synced_folders = {i["folder"] for i in local}
            local_paths = {i["path"] for i in local}
            for path in remote:
                folder = path.split("/", 1)[0] if "/" in path else ""
                if path in local_paths or folder not in synced_folders:
                    continue
                log(f"{'would delete' if dry_run else 'delete'}: {path}")
                if not dry_run:
                    r = client.delete("/api/documents", headers=headers,
                                      params={"path": path, "company": company})
                    stats["deleted" if r.status_code == 200 else "failed"] += 1
        return stats
    finally:
        if own_client:
            client.close()
