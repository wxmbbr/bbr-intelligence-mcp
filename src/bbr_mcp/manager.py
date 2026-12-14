"""Local document manager: a localhost web page to manage documents and their embeddings.

    bbr-mcp manager "$HOME/BBR Documents"      -> http://127.0.0.1:8100

* The local folder is the master copy. Its first folder level is the topic tag
  (``cmi/...`` -> ``cmi``); ``bbr-topics.json`` in the folder adds extra tags.
* The page lists every file with its status (new, changed, indexed, failed...),
  lets you set topic tags, preview chunks, index, re-index and remove files, and
  try a search.
* It writes to the same index the MCP server (``bbr-mcp serve``) searches, through
  ``KnowledgeService`` -- the only place embedding happens.
* A small SQLite manifest (``BBR_DATA_DIR/manager.sqlite3``) remembers file hashes,
  per-file tag overrides and the last error of each file.

It binds to 127.0.0.1 only and has no login: it is for one person on their own
computer. Removing a file here removes it from the index, never from your folder.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .auth import ANY_COMPANY, Principal
from .extract import ALLOWED_EXTENSIONS, is_image
from .ranking import parse_topics
from .service import KnowledgeService, document_id, normalize_path
from .sync import TOPIC_FILE, sha256_file

STATIC = Path(__file__).parent / "manager_static"

# US$ per 1M input tokens, for the cost estimate shown on the page (check current prices).
PRICES = {"text-embedding-3-large": 0.13, "text-embedding-3-small": 0.02, "text-embedding-ada-002": 0.10}

MANIFEST_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY, size INTEGER, mtime REAL, sha256 TEXT,
    topics_override TEXT, error TEXT, error_sha TEXT,
    chunks INTEGER, model TEXT, tokens INTEGER, indexed_at TEXT
);
"""

PENDING = ("new", "changed", "retag", "old-model")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Manifest:
    def __init__(self, path: Path | str):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        with self.lock, self.conn:
            self.conn.executescript(MANIFEST_SCHEMA)

    def get(self, path: str) -> dict[str, Any]:
        with self.lock:
            row = self.conn.execute("SELECT * FROM files WHERE path=?", (path,)).fetchone()
        return dict(row) if row else {"path": path}

    def all(self) -> dict[str, dict[str, Any]]:
        with self.lock:
            return {r["path"]: dict(r) for r in self.conn.execute("SELECT * FROM files")}

    def update(self, path: str, **fields: Any) -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT OR IGNORE INTO files (path) VALUES (?)", (path,))
            for key, value in fields.items():
                self.conn.execute(f"UPDATE files SET {key}=? WHERE path=?", (value, path))

    def close(self) -> None:
        self.conn.close()


class Manager:
    def __init__(self, service: KnowledgeService, root: Path | str, company: str | None = None,
                 user: str | None = None):
        self.service = service
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise RuntimeError(f"Document folder not found: {self.root}")
        self.company = company or service.settings.shared_company
        self.admin = Principal("manager", user or os.environ.get("USER", "manager"), ANY_COMPANY, "admin", None)
        service.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = Manifest(service.settings.data_dir / "manager.sqlite3")
        self.job: dict[str, Any] | None = None
        self.job_lock = threading.Lock()
        self._cancel = threading.Event()

    # ------------------------------------------------------------------ folder tags
    def folder_topics(self) -> dict[str, list[str]]:
        file = self.root / TOPIC_FILE
        if not file.exists():
            return {}
        try:
            return {k: parse_topics(v) for k, v in json.loads(file.read_text("utf-8")).items()}
        except (ValueError, AttributeError):
            return {}

    def set_folder_topics(self, folder: str, topics: Any) -> None:
        if not folder or "/" in folder or not (self.root / folder).is_dir():
            raise ValueError("Unknown top-level folder")
        mapping = self.folder_topics()
        tags = parse_topics(topics)
        if tags and tags != parse_topics(folder):
            mapping[folder] = tags
        else:
            mapping.pop(folder, None)  # back to the default: the folder name
        (self.root / TOPIC_FILE).write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n", "utf-8")

    def set_file_topics(self, path: str, topics: Any) -> None:
        tags = parse_topics(topics) if topics not in (None, "") else None
        self.manifest.update(path, topics_override=json.dumps(tags) if tags else None)

    # ------------------------------------------------------------------ scan
    def _local_files(self) -> dict[str, dict[str, Any]]:
        """Normalized path -> file info for every supported file in the folder."""
        mapping = self.folder_topics()
        known = self.manifest.all()
        files: dict[str, dict[str, Any]] = {}
        for file in sorted(self.root.rglob("*")):
            rel = file.relative_to(self.root)
            if not file.is_file() or file.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            if any(part.startswith((".", "~$")) for part in rel.parts):
                continue
            folder = rel.parts[0] if len(rel.parts) > 1 else ""
            try:
                path = normalize_path(rel.as_posix())
            except ValueError as exc:
                files[rel.as_posix()] = {"path": rel.as_posix(), "file": file, "folder": folder,
                                         "invalid": str(exc)}
                continue
            stat = file.stat()
            record = known.get(path, {})
            if record.get("size") == stat.st_size and record.get("mtime") == stat.st_mtime and record.get("sha256"):
                sha = record["sha256"]
            else:
                sha = sha256_file(file)
                self.manifest.update(path, size=stat.st_size, mtime=stat.st_mtime, sha256=sha)
            override = json.loads(record["topics_override"]) if record.get("topics_override") else None
            default = mapping.get(folder) or parse_topics(folder)
            files[path] = {"path": path, "file": file, "folder": folder, "size": stat.st_size,
                           "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                           "sha256": sha, "topics": override or default, "default_topics": default,
                           "custom_topics": override is not None, "record": record}
        return files

    def scan(self) -> list[dict[str, Any]]:
        model = self.service.embedder.name
        vision = self.service.describer is not None
        indexed = {d["path"]: d for d in self.service.index.list_documents() if d["company"] == self.company}
        rows = []
        for path, info in self._local_files().items():
            row = {k: info.get(k) for k in ("path", "folder", "size", "modified", "topics",
                                             "default_topics", "custom_topics")}
            record, doc = info.get("record") or {}, indexed.pop(path, None)
            row.update(chunks=doc["passages"] if doc else None, model=doc["embedder"] if doc else None,
                       indexed_at=doc["indexed_at"] if doc else None, error=None,
                       kind="image" if is_image(path) else path.rsplit(".", 1)[-1].lower())
            if info.get("invalid"):
                row.update(status="failed", error=info["invalid"])
            elif record.get("error") and record.get("error_sha") == info["sha256"]:
                row.update(status="failed", error=record["error"])
            elif is_image(path) and not vision and not doc:
                row.update(status="needs-vision", error="Set BBR_VISION_MODEL to describe photos and drawings")
            elif not doc:
                row["status"] = "new"
            elif doc["sha256"] != info["sha256"]:
                row["status"] = "changed"
            elif doc["embedder"] != model:
                row["status"] = "old-model"
            elif doc["topics"] != info["topics"]:
                row.update(status="retag", indexed_topics=doc["topics"])
            else:
                row["status"] = "indexed"
            rows.append(row)
        for path, doc in indexed.items():  # in the index, but no longer in the folder
            rows.append({"path": path, "folder": path.split("/", 1)[0] if "/" in path else "",
                         "size": doc["size"], "modified": None, "topics": doc["topics"],
                         "default_topics": doc["topics"], "custom_topics": False, "chunks": doc["passages"],
                         "model": doc["embedder"], "indexed_at": doc["indexed_at"], "error": None,
                         "kind": path.rsplit(".", 1)[-1].lower(), "status": "missing"})
        return sorted(rows, key=lambda r: r["path"].lower())

    def state(self) -> dict[str, Any]:
        rows = self.scan()
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        models = self.service.collection_models()
        embedder = self.service.embedder
        base_model = embedder.name.split(":")[1] if embedder.name.startswith("openai:") else embedder.name
        return {
            "root": str(self.root),
            "company": self.company,
            "region": self.service.settings.data_region,
            "data_dir": str(self.service.settings.data_dir.resolve()),
            "model": embedder.name,
            "dim": embedder.dim,
            "price_per_million": PRICES.get(base_model),
            "offline_model": embedder.name.startswith("local-hash"),
            "vision_model": self.service.settings.vision_model or None,
            "collection_models": models,
            "model_mismatch": any(m != embedder.name for m in models),
            "chunk_size": self.service.settings.chunk_size,
            "chunk_overlap": self.service.settings.chunk_overlap,
            "folders": sorted({r["folder"] for r in rows if r["folder"] and r["status"] != "missing"}),
            "folder_topics": self.folder_topics(),
            "counts": counts,
            "files": rows,
            "job": self.job_status(),
        }

    # ------------------------------------------------------------------ actions
    def _file_for(self, path: str) -> tuple[dict[str, Any], bytes]:
        info = self._local_files().get(path)
        if not info or info.get("invalid"):
            raise ValueError(f"Not a supported file in the folder: {path}")
        return info, info["file"].read_bytes()

    def preview(self, path: str) -> dict[str, Any]:
        info, data = self._file_for(path)
        result = self.service.preview(path, data)
        price = self.state_price()
        result["topics"] = info["topics"]
        result["cost_usd"] = round(result["tokens"] / 1e6 * price, 5) if price is not None else None
        return result

    def state_price(self) -> float | None:
        name = self.service.embedder.name
        return PRICES.get(name.split(":")[1]) if name.startswith("openai:") else 0.0

    def remove(self, paths: list[str]) -> int:
        removed = 0
        for path in paths:
            if self.service.delete(self.admin, path, self.company):
                removed += 1
            self.manifest.update(path, error=None, error_sha=None, chunks=None, model=None, indexed_at=None)
        return removed

    def pending_paths(self) -> list[str]:
        return [r["path"] for r in self.scan() if r["status"] in PENDING]

    def index_one(self, path: str, force: bool = False) -> dict[str, Any]:
        info, data = self._file_for(path)
        try:
            result = self.service.ingest(self.admin, path, data, info["topics"], self.company, force=force)
        except Exception as exc:  # recorded per file; the job carries on with the next file
            self.manifest.update(path, error=str(exc)[:500] or exc.__class__.__name__, error_sha=info["sha256"])
            raise
        doc = result["document"]
        self.manifest.update(path, error=None, error_sha=None, chunks=doc["passages"],
                             model=self.service.embedder.name, indexed_at=doc["indexed_at"],
                             tokens=result.get("tokens"))
        return result

    # ------------------------------------------------------------------ background jobs
    def job_status(self) -> dict[str, Any] | None:
        return dict(self.job) if self.job else None

    def _start(self, kind: str, items: list[Any], step) -> dict[str, Any]:
        with self.job_lock:
            if self.job and self.job["state"] == "running":
                raise ValueError("An indexing job is already running")
            self._cancel.clear()
            self.job = {"id": uuid.uuid4().hex[:8], "kind": kind, "state": "running", "total": len(items),
                        "done": 0, "indexed": 0, "unchanged": 0, "failed": 0, "tokens": 0, "current": None,
                        "errors": [], "started_at": utcnow(), "finished_at": None}
        threading.Thread(target=self._run, args=(items, step), daemon=True).start()
        return self.job_status()

    def start_index_job(self, paths: list[str] | None, force: bool = False) -> dict[str, Any]:
        """Index the given files (or every new/changed one). ``force`` re-embeds unchanged files."""
        self.service.check_model()
        targets = list(paths) if paths else self.pending_paths()
        return self._start("reindex" if force else "index", targets,
                           lambda path: (path, self.index_one(path, force)))

    def start_migrate_job(self) -> dict[str, Any]:
        """Re-embed every document made with another model, from the stored originals."""
        docs = [d for d in self.service.index.list_documents() if d["embedder"] != self.service.embedder.name]

        def step(doc):
            data = self.service.blobs.get(doc["blob_key"])
            passages = self.service.extract(doc["path"], data)
            revision = uuid.uuid4().hex[:12]
            self.service._index_passages(doc["doc_id"], revision, passages)
            doc.update(revision=revision, passages=len(passages), indexed_at=utcnow(),
                       embedder=self.service.embedder.name)
            self.service.index.save_document(doc)
            self.service.index.delete_passages(doc["doc_id"], keep_revision=revision)
            return doc["path"], {"status": "indexed", "tokens": sum(len(p.text) // 4 for p in passages)}

        return self._start("migrate", docs, step)

    def cancel_job(self) -> None:
        self._cancel.set()

    def _run(self, items: list[Any], step) -> None:
        job = self.job
        for item in items:
            if self._cancel.is_set():
                job["state"] = "cancelled"
                break
            job["current"] = item if isinstance(item, str) else item.get("path")
            try:
                _, result = step(item)
                status = result["status"]
                job["indexed" if status in ("indexed", "retagged") else "unchanged"] += 1
                job["tokens"] += result.get("tokens") or 0
            except Exception as exc:
                job["failed"] += 1
                job["errors"].append({"path": job["current"], "error": str(exc)[:300]})
            job["done"] += 1
        if job["state"] == "running":
            job["state"] = "finished"
        price = self.state_price()
        job["cost_usd"] = round(job["tokens"] / 1e6 * price, 4) if price is not None else None
        job["current"] = None
        job["finished_at"] = utcnow()

    def wait(self, timeout: float = 30) -> dict[str, Any] | None:
        """Block until the current job ends (tests and scripts)."""
        end = time.time() + timeout
        while self.job and self.job["state"] == "running" and time.time() < end:
            time.sleep(0.02)
        return self.job_status()


# ---------------------------------------------------------------------- web app
def create_manager_app(manager: Manager):
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    from starlette.requests import Request
    from starlette.responses import FileResponse, JSONResponse
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    def guarded(handler):
        async def wrapper(request: Request):
            if request.method == "POST":
                # Same-origin JSON only: stops other web pages from driving this local tool.
                origin = request.headers.get("origin")
                if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
                    return JSONResponse({"error": "Cross-site request refused"}, status_code=403)
                if not request.headers.get("content-type", "").startswith("application/json"):
                    return JSONResponse({"error": "Send JSON"}, status_code=415)
            try:
                return await handler(request)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except Exception as exc:  # show the reason on the page (e.g. OpenAI key missing)
                return JSONResponse({"error": f"{exc.__class__.__name__}: {exc}"}, status_code=500)

        return wrapper

    from starlette.concurrency import run_in_threadpool

    async def body(request: Request) -> dict[str, Any]:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Send a JSON object")
        return data

    async def index_page(_: Request):
        return FileResponse(STATIC / "index.html", headers={
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                       "frame-ancestors 'none'; base-uri 'none'",
            "Cache-Control": "no-store",
        })

    @guarded
    async def state(_: Request):
        return JSONResponse(await run_in_threadpool(manager.state))

    @guarded
    async def job(_: Request):
        return JSONResponse(manager.job_status())

    @guarded
    async def index(request: Request):
        data = await body(request)
        paths = data.get("paths") or None
        return JSONResponse(await run_in_threadpool(manager.start_index_job, paths, bool(data.get("force"))))

    @guarded
    async def migrate(request: Request):
        await body(request)
        return JSONResponse(await run_in_threadpool(manager.start_migrate_job))

    @guarded
    async def cancel(_: Request):
        manager.cancel_job()
        return JSONResponse({"ok": True})

    @guarded
    async def remove(request: Request):
        data = await body(request)
        return JSONResponse({"removed": await run_in_threadpool(manager.remove, list(data.get("paths") or []))})

    @guarded
    async def topics(request: Request):
        data = await body(request)
        if data.get("folder"):
            await run_in_threadpool(manager.set_folder_topics, str(data["folder"]), data.get("topics"))
        elif data.get("path"):
            await run_in_threadpool(manager.set_file_topics, str(data["path"]), data.get("topics"))
        else:
            raise ValueError("Name a folder or a path")
        return JSONResponse({"ok": True})

    @guarded
    async def preview(request: Request):
        return JSONResponse(await run_in_threadpool(manager.preview, request.query_params.get("path", "")))

    @guarded
    async def search(request: Request):
        q = request.query_params
        hits = await run_in_threadpool(manager.service.search, manager.admin, q.get("q", ""),
                                       q.get("topic") or None, 8)
        return JSONResponse(hits)

    routes = [
        Route("/", index_page),
        Route("/api/state", state),
        Route("/api/job", job),
        Route("/api/index", index, methods=["POST"]),
        Route("/api/migrate", migrate, methods=["POST"]),
        Route("/api/cancel", cancel, methods=["POST"]),
        Route("/api/remove", remove, methods=["POST"]),
        Route("/api/topics", topics, methods=["POST"]),
        Route("/api/preview", preview),
        Route("/api/search", search),
        Mount("/static", StaticFiles(directory=STATIC)),
    ]
    middleware = [Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])]
    return Starlette(routes=routes, middleware=middleware)


def run_manager(folder: str, host: str = "127.0.0.1", port: int = 8100, company: str | None = None) -> None:
    import uvicorn

    from .server import build_service

    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit("The manager has no login, so it only listens on 127.0.0.1")
    manager = Manager(build_service(), folder, company)
    print(f"BBR document manager: {manager.root}\n  model {manager.service.embedder.name}, "
          f"index {manager.service.settings.data_dir.resolve()}\n  open http://{host}:{port}")
    uvicorn.run(create_manager_app(manager), host=host, port=port, log_level="warning")
