"""Local document manager: a localhost web page to manage documents and their embeddings.

    bbr-mcp manager "$HOME/BBR Documents" "$HOME/Projects/CMI drawings"
    -> http://127.0.0.1:8100

* **Source folders stay where they are.** Add any number of folders anywhere on the
  computer; files are read in place, never copied. Per source folder you choose how
  topic tags are set:
    - ``subfolders``: each first-level subfolder is a topic (``cmi/...`` -> ``cmi``);
      tags per subfolder can be changed on the page (an existing ``bbr-topics.json``
      in the folder is respected too);
    - ``fixed``: every file in the folder gets the same tags (e.g. ``cmi, cmx``).
  Each source has a short *prefix* that keeps file paths unique in the index
  (``cmi-drawings/GA-001.pdf``).
* The page lists every file with its status (new, changed, indexed, failed...),
  lets you set tags, preview chunks, index, re-index and remove files, and try a
  search. Pictures and PDF pages without text are described by a vision model first
  (on by default with an OpenAI key; switch on the page).
* It writes to the same index the MCP server (``bbr-mcp serve``) searches, through
  ``KnowledgeService`` -- the only place embedding happens.
* Settings live in ``BBR_DATA_DIR/sources.json``; a SQLite manifest
  (``BBR_DATA_DIR/manager.sqlite3``) remembers file hashes, per-file tags and errors.

It binds to 127.0.0.1 only and has no login: it is for one person on their own
computer. Removing a file here removes it from the index, never from your folder.
"""

from __future__ import annotations

import json
import os
import re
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
from .service import KnowledgeService, normalize_path
from .sync import TOPIC_FILE, sha256_file
from .vision import estimate_cost

STATIC = Path(__file__).parent / "manager_static"
IMPORT_PREFIX = "openai-import"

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
NATIVE = (".docx", ".pptx")  # preferred over a PDF export of the same document
PREFIX_PATTERN = re.compile(r"[^a-z0-9_-]+")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def slug(value: str) -> str:
    return PREFIX_PATTERN.sub("-", value.strip().lower()).strip("-_")[:40]


class Manifest:
    def __init__(self, path: Path | str):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        with self.lock, self.conn:
            self.conn.executescript(MANIFEST_SCHEMA)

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
    def __init__(self, service: KnowledgeService, folders: list[str | Path] | str | Path | None = None,
                 company: str | None = None, user: str | None = None):
        self.service = service
        self.company = company or service.settings.shared_company
        self.admin = Principal("manager", user or os.environ.get("USER", "manager"), ANY_COMPANY, "admin", None)
        self.data_dir = Path(service.settings.data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = Manifest(self.data_dir / "manager.sqlite3")
        self.config_file = self.data_dir / "sources.json"
        self.config_lock = threading.RLock()
        self.config = self._load_config()
        if service.describer is not None and "vision" in self.config:
            service.describer.enabled = bool(self.config["vision"])
        if isinstance(folders, (str, Path)):
            folders = [folders]
        for folder in folders or []:
            if not any(Path(s["path"]) == Path(folder).expanduser().resolve() for s in self.config["sources"]):
                self.add_source(str(folder))
        self.job: dict[str, Any] | None = None
        self.job_lock = threading.Lock()
        self._cancel = threading.Event()

    # ------------------------------------------------------------------ settings
    def _load_config(self) -> dict[str, Any]:
        if self.config_file.exists():
            config = json.loads(self.config_file.read_text("utf-8"))
        else:
            config = {}
        config.setdefault("sources", [])
        return config

    def _save_config(self) -> None:
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.config, indent=2) + "\n", "utf-8")
        tmp.replace(self.config_file)

    def sources(self) -> list[dict[str, Any]]:
        with self.config_lock:
            return [dict(s) for s in self.config["sources"]]

    def _source(self, source_id: str) -> dict[str, Any]:
        for source in self.config["sources"]:
            if source["id"] == source_id:
                return source
        raise ValueError("Unknown source folder")

    def add_source(self, path: str, prefix: str | None = None, mode: str = "subfolders",
                   topics: Any = None) -> dict[str, Any]:
        """Add a folder anywhere on this computer. Its files are read in place."""
        root = Path(str(path or "").strip()).expanduser()
        if not str(path or "").strip() or not root.is_dir():
            raise ValueError(f"Folder not found: {path}")
        root = root.resolve()
        if mode not in ("subfolders", "fixed"):
            raise ValueError("Mode must be 'subfolders' or 'fixed'")
        tags = parse_topics(topics)
        if mode == "fixed" and not tags:
            raise ValueError("Give the topic tags for every file in this folder, e.g. cmi, cmx")
        with self.config_lock:
            existing = self.config["sources"]
            for s in existing:
                if Path(s["path"]) == root:
                    raise ValueError("This folder is already a source")
            if prefix is None:
                # The first folder keeps plain paths (cmi/x.pdf, like `bbr-mcp sync`).
                prefix = "" if not existing else slug(root.name) or "source"
                base, n = prefix, 2
                while any(s["prefix"] == prefix for s in existing):
                    prefix, n = f"{base}-{n}", n + 1
            prefix = slug(prefix)
            if prefix == IMPORT_PREFIX or any(s["prefix"] == prefix for s in existing):
                raise ValueError(f"Prefix '{prefix}' is already used; choose another")
            source = {"id": uuid.uuid4().hex[:8], "path": str(root), "prefix": prefix, "mode": mode,
                      "topics": tags, "folder_topics": {}}
            existing.append(source)
            self._save_config()
            return dict(source)

    def update_source(self, source_id: str, mode: str | None = None, topics: Any = None) -> None:
        with self.config_lock:
            source = self._source(source_id)
            if mode is not None:
                if mode not in ("subfolders", "fixed"):
                    raise ValueError("Mode must be 'subfolders' or 'fixed'")
                source["mode"] = mode
            if topics is not None:
                source["topics"] = parse_topics(topics)
            if source["mode"] == "fixed" and not source["topics"]:
                raise ValueError("Give the topic tags for every file in this folder, e.g. cmi, cmx")
            self._save_config()

    def remove_source(self, source_id: str) -> None:
        """Stop watching a folder. Its indexed files then show as 'not in folder'."""
        with self.config_lock:
            source = self._source(source_id)
            self.config["sources"].remove(source)
            self._save_config()

    def set_folder_topics(self, source_id: str, folder: str, topics: Any) -> None:
        with self.config_lock:
            source = self._source(source_id)
            if not folder or "/" in folder or not (Path(source["path"]) / folder).is_dir():
                raise ValueError("Unknown subfolder")
            tags = parse_topics(topics)
            if tags:
                source["folder_topics"][folder] = tags
            else:
                source["folder_topics"].pop(folder, None)  # back to the default
            self._save_config()

    def set_file_topics(self, path: str, topics: Any) -> None:
        tags = parse_topics(topics) if topics not in (None, "") else None
        self.manifest.update(path, topics_override=json.dumps(tags) if tags else None)

    def set_vision(self, on: bool) -> None:
        if self.service.describer is None:
            raise ValueError("Picture description needs OPENAI_API_KEY (and BBR_VISION not 'off')")
        with self.config_lock:
            self.config["vision"] = bool(on)
            self._save_config()
        self.service.describer.enabled = bool(on)

    # ------------------------------------------------------------------ scan
    @staticmethod
    def _bbr_topics_json(root: Path) -> dict[str, list[str]]:
        file = root / TOPIC_FILE
        if not file.exists():
            return {}
        try:
            return {k: parse_topics(v) for k, v in json.loads(file.read_text("utf-8")).items()}
        except (ValueError, AttributeError):
            return {}

    def folder_default_topics(self, source: dict[str, Any], folder: str) -> list[str]:
        if source["mode"] == "fixed" or not folder:
            return list(source["topics"])
        return (source["folder_topics"].get(folder) or self._bbr_topics_json(Path(source["path"])).get(folder)
                or parse_topics(folder))

    def _local_files(self) -> dict[str, dict[str, Any]]:
        """Logical path -> file info for every supported file in every source folder."""
        known = self.manifest.all()
        files: dict[str, dict[str, Any]] = {}
        for source in self.sources():
            root = Path(source["path"])
            if not root.is_dir():
                continue
            for file in sorted(root.rglob("*")):
                if not file.is_file() or file.suffix.lower() not in ALLOWED_EXTENSIONS:
                    continue
                rel = file.relative_to(root)
                if any(part.startswith((".", "~$")) for part in rel.parts):
                    continue  # hidden files and Office lock files
                if self.data_dir in file.resolve().parents:
                    continue  # never index the manager's own data
                folder = rel.parts[0] if len(rel.parts) > 1 else ""
                logical = f"{source['prefix']}/{rel.as_posix()}" if source["prefix"] else rel.as_posix()
                base = {"file": file, "folder": folder, "source": source["id"]}
                try:
                    path = normalize_path(logical)
                except ValueError as exc:
                    files[logical] = {**base, "path": logical, "invalid": str(exc)}
                    continue
                if path in files:
                    continue  # two sources overlap: the first one wins
                stat = file.stat()
                record = known.get(path, {})
                if record.get("size") == stat.st_size and record.get("mtime") == stat.st_mtime and record.get("sha256"):
                    sha = record["sha256"]
                else:
                    sha = sha256_file(file)
                    self.manifest.update(path, size=stat.st_size, mtime=stat.st_mtime, sha256=sha)
                override = json.loads(record["topics_override"]) if record.get("topics_override") else None
                default = self.folder_default_topics(source, folder)
                files[path] = {**base, "path": path, "size": stat.st_size,
                               "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                               "sha256": sha, "topics": override or default, "default_topics": default,
                               "custom_topics": override is not None, "record": record}
        return files

    def scan(self) -> list[dict[str, Any]]:
        model = self.service.embedder.name
        vision = self.service.vision_on
        indexed = {d["path"]: d for d in self.service.index.list_documents() if d["company"] == self.company}
        local = self._local_files()
        # "Manual.pdf" next to "Manual.docx": index the source file only (no duplicates)
        natives = {p.rsplit(".", 1)[0].lower(): p for p in local if p.lower().endswith(NATIVE)}
        rows = []
        for path, info in local.items():
            row = {k: info.get(k) for k in ("path", "folder", "source", "size", "modified", "topics",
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
                row.update(status="needs-vision", error="Switch on picture description to index photos and drawings")
            elif not doc and path.lower().endswith(".pdf") and path.rsplit(".", 1)[0].lower() in natives:
                twin = natives[path.rsplit(".", 1)[0].lower()]
                row.update(status="duplicate", twin=twin,
                           error=f"Skipped: the source file {twin.rsplit('/', 1)[-1]} is indexed instead")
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
        for path, doc in indexed.items():  # in the index, but not in any source folder
            imported = path.startswith(IMPORT_PREFIX + "/")
            rows.append({"path": path, "folder": "", "source": None, "size": doc["size"], "modified": None,
                         "topics": doc["topics"], "default_topics": doc["topics"], "custom_topics": False,
                         "chunks": doc["passages"], "model": doc["embedder"], "indexed_at": doc["indexed_at"],
                         "error": None, "kind": path.rsplit(".", 1)[-1].lower(),
                         "status": "imported" if imported else "missing"})
        return sorted(rows, key=lambda r: r["path"].lower())

    def state(self) -> dict[str, Any]:
        rows = self.scan()
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        models = self.service.collection_models()
        embedder = self.service.embedder
        settings = self.service.settings
        describer = self.service.describer
        pending_pictures = sum(1 for r in rows if r["kind"] == "image" and r["status"] in ("new", "changed", "needs-vision"))
        sources = []
        for source in self.sources():
            root = Path(source["path"])
            subfolders = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) \
                if root.is_dir() and source["mode"] == "subfolders" else []
            sources.append({**source, "exists": root.is_dir(),
                            "files": sum(1 for r in rows if r["source"] == source["id"]),
                            "subfolders": [{"name": f, "topics": self.folder_default_topics(source, f),
                                            "custom": f in source["folder_topics"]} for f in subfolders]})
        return {
            "company": self.company,
            "region": settings.data_region,
            "data_dir": str(self.data_dir),
            "keeps_copies": settings.blob_backend != "none",
            "model": embedder.name,
            "dim": embedder.dim,
            "price_per_million": self.price(),
            "offline_model": embedder.name.startswith("local-hash"),
            "vision": {
                "available": describer is not None,
                "on": self.service.vision_on,
                "model": settings.vision_model if describer is not None else None,
                "pending_pictures": pending_pictures,
                "pending_cost_usd": estimate_cost(settings.vision_model, pending_pictures),
                "per_item_usd": estimate_cost(settings.vision_model, 1),
                "pdf_min_chars": settings.vision_pdf_min_chars,
                "figures": settings.vision_figures,
                "spent_usd": describer.cost_so_far() if hasattr(describer, "cost_so_far") else None,
            },
            "collection_models": models,
            "model_mismatch": any(m != embedder.name for m in models),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "chunk_tokens": settings.chunk_size // 4,
            "overlap_pct": round(100 * settings.chunk_overlap / settings.chunk_size),
            "pdf_reader": self.service.reader_for("x.pdf"),
            "pdf_converter_error": getattr(settings, "pdf_converter_error", ""),
            "split_pages": settings.split_pages,
            "max_file_mb": settings.max_upload_mb,
            "sources": sources,
            "counts": counts,
            "files": rows,
            "job": self.job_status(),
        }

    # ------------------------------------------------------------------ actions
    def _file_for(self, path: str) -> tuple[dict[str, Any], bytes]:
        info = self._local_files().get(path)
        if not info or info.get("invalid"):
            raise ValueError(f"Not a supported file in your source folders: {path}")
        return info, info["file"].read_bytes()

    def price(self) -> float | None:
        name = self.service.embedder.name
        return PRICES.get(name.split(":")[1]) if name.startswith("openai:") else 0.0

    def preview(self, path: str, describe: bool = False) -> dict[str, Any]:
        info, data = self._file_for(path)
        result = self.service.preview(path, data, describe=describe)
        price = self.price()
        result["topics"] = info["topics"]
        result["cost_usd"] = round(result["tokens"] / 1e6 * price, 5) if price is not None else None
        result["vision_cost_usd"] = estimate_cost(
            self.service.settings.vision_model, len(result["vision_needed"]) + len(result.get("figures_needed", [])))
        return result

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
        if not self.job:
            return None
        job = {k: v for k, v in self.job.items() if not k.startswith("_")}
        describer = self.service.describer
        if describer is not None and hasattr(describer, "calls"):
            job["vision_calls"] = describer.calls - self.job["_vision_calls0"]
            spent = describer.cost_so_far()
            job["vision_cost_usd"] = None if spent is None else round(spent - self.job["_vision_cost0"], 4)
        return job

    def _start(self, kind: str, items: list[Any], step) -> dict[str, Any]:
        with self.job_lock:
            if self.job and self.job["state"] == "running":
                raise ValueError("An indexing job is already running")
            self._cancel.clear()
            describer = self.service.describer
            self.job = {"id": uuid.uuid4().hex[:8], "kind": kind, "state": "running", "total": len(items),
                        "done": 0, "indexed": 0, "unchanged": 0, "failed": 0, "tokens": 0, "current": None,
                        "errors": [], "started_at": utcnow(), "finished_at": None,
                        "_vision_calls0": getattr(describer, "calls", 0),
                        "_vision_cost0": (describer.cost_so_far() or 0.0) if hasattr(describer, "cost_so_far") else 0.0}
        self.service.progress = lambda message: self.job.__setitem__("detail", message)
        threading.Thread(target=self._run, args=(items, step), daemon=True).start()
        return self.job_status()

    def start_index_job(self, paths: list[str] | None, force: bool = False) -> dict[str, Any]:
        """Index the given files (or every new/changed one). ``force`` re-embeds unchanged files."""
        self.service.check_model()
        targets = list(paths) if paths else self.pending_paths()
        return self._start("reindex" if force else "index", targets,
                           lambda path: (path, self.index_one(path, force)))

    def start_migrate_job(self) -> dict[str, Any]:
        """Re-embed every document made with another model, from the stored copy or the
        source folder."""
        docs = [d for d in self.service.index.list_documents() if d["embedder"] != self.service.embedder.name]

        def step(doc):
            try:
                data = self.service.blobs.get(doc["blob_key"])
            except (FileNotFoundError, OSError, KeyError):
                data = self._file_for(doc["path"])[1]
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
            job["detail"] = None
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
        price = self.price()
        job["cost_usd"] = round(job["tokens"] / 1e6 * price, 4) if price is not None else None
        job["current"] = job["detail"] = None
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
    from starlette.concurrency import run_in_threadpool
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

    async def body(request: Request) -> dict[str, Any]:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Send a JSON object")
        return data

    def post(fn):
        @guarded
        async def handler(request: Request):
            data = await body(request)
            return JSONResponse(await run_in_threadpool(fn, data))

        return handler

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
    async def preview(request: Request):
        q = request.query_params
        return JSONResponse(await run_in_threadpool(manager.preview, q.get("path", ""), q.get("describe") == "1"))

    @guarded
    async def search(request: Request):
        q = request.query_params
        hits = await run_in_threadpool(manager.service.search, manager.admin, q.get("q", ""),
                                       q.get("topic") or None, 8)
        return JSONResponse(hits)

    def set_topics(data):
        if data.get("source") and data.get("folder"):
            manager.set_folder_topics(str(data["source"]), str(data["folder"]), data.get("topics"))
        elif data.get("path"):
            manager.set_file_topics(str(data["path"]), data.get("topics"))
        else:
            raise ValueError("Name a subfolder or a file")
        return {"ok": True}

    def source_action(data):
        action = data.get("action")
        if action == "add":
            return manager.add_source(str(data.get("path") or ""), data.get("prefix") or None,
                                      data.get("mode") or "subfolders", data.get("topics"))
        if action == "update":
            manager.update_source(str(data.get("id")), data.get("mode"), data.get("topics"))
        elif action == "remove":
            manager.remove_source(str(data.get("id")))
        else:
            raise ValueError("Unknown action")
        return {"ok": True}

    routes = [
        Route("/", index_page),
        Route("/api/state", state),
        Route("/api/job", job),
        Route("/api/preview", preview),
        Route("/api/search", search),
        Route("/api/index", post(lambda d: manager.start_index_job(d.get("paths") or None, bool(d.get("force")))),
              methods=["POST"]),
        Route("/api/migrate", post(lambda d: manager.start_migrate_job()), methods=["POST"]),
        Route("/api/cancel", post(lambda d: manager.cancel_job() or {"ok": True}), methods=["POST"]),
        Route("/api/remove", post(lambda d: {"removed": manager.remove(list(d.get("paths") or []))}),
              methods=["POST"]),
        Route("/api/topics", post(set_topics), methods=["POST"]),
        Route("/api/sources", post(source_action), methods=["POST"]),
        Route("/api/vision", post(lambda d: manager.set_vision(bool(d.get("on"))) or {"ok": True}),
              methods=["POST"]),
        Mount("/static", StaticFiles(directory=STATIC)),
    ]
    middleware = [Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])]
    return Starlette(routes=routes, middleware=middleware)


def run_manager(folders: list[str], host: str = "127.0.0.1", port: int = 8100, company: str | None = None) -> None:
    import uvicorn

    from .config import Settings
    from .server import build_service

    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit("The manager has no login, so it only listens on 127.0.0.1")
    settings = Settings.from_env()
    if not os.environ.get("BBR_BLOB_BACKEND"):
        settings.blob_backend = "none"  # your folders are the master copy: keep no second copy
    # Files are read locally, not uploaded: allow large files (they are processed in parts).
    settings.max_upload_mb = int(os.environ.get("BBR_MAX_FILE_MB", "500"))
    manager = Manager(build_service(settings), folders, company)
    vision = manager.service.settings.vision_model if manager.service.vision_on else "off"
    print(f"BBR document manager\n  sources: {', '.join(s['path'] for s in manager.sources()) or 'none yet'}\n"
          f"  model {manager.service.embedder.name}, pictures: {vision}, "
          f"PDFs: {manager.service.reader_for('x.pdf')}\n"
          f"  index {manager.data_dir}\n  open http://{host}:{port}")
    uvicorn.run(create_manager_app(manager), host=host, port=port, log_level="warning")
