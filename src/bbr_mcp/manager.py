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
* **Online or local models.** The main collection uses the configured embedding model
  (OpenAI). A second collection, ``BBR_DATA_DIR/local``, uses a local Ollama model
  (qwen3-embedding); vectors of different models never mix, so each has its own index
  and the page switches between them and compares their answers side by side.
  Pictures are described online (OpenAI) or locally (Ollama qwen3-vl), chosen apart.
* Settings live in ``BBR_DATA_DIR/sources.json``; a SQLite manifest
  (``BBR_DATA_DIR/manager.sqlite3``) remembers file hashes, per-file tags and errors.

It binds to 127.0.0.1 only and has no login: it is for one person on their own
computer. Removing a file here removes it from the index, never from your folder.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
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
from .service import KnowledgeService, document_id, normalize_path, parse_document_id
from .sync import TOPIC_FILE, sha256_file
from .taxonomy import Taxonomy, TaxonomyEditor
from .embeddings import ollama_status
from .vision import estimate_cost, make_describer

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
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL, event TEXT NOT NULL, at TEXT NOT NULL,
    sha256 TEXT, model TEXT, passages INTEGER, doc_number TEXT, doc_revision TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS history_path ON history(path);
"""
# Columns added after 0.2: per-file document number/revision overrides ("" = none) and an
# explicit "this file replaces that one" link set by Replace file.
MANIFEST_ADDED = ("doc_number TEXT", "doc_revision TEXT", "replaces TEXT", "excluded INTEGER")

def suggest_topics(path: str, taxonomy: Taxonomy | None = None) -> list[str]:
    """Tags suggested from the file name by the tag list (bbr-taxonomy.json)."""
    return (taxonomy or Taxonomy()).suggest(path)


PENDING = ("new", "changed", "retag", "old-model", "moved", "revised")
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
            have = {r["name"] for r in self.conn.execute("PRAGMA table_info(files)")}
            for column in MANIFEST_ADDED:
                if column.split()[0] not in have:
                    self.conn.execute(f"ALTER TABLE files ADD COLUMN {column}")

    def log(self, path: str, event: str, doc: dict[str, Any] | None = None, detail: str | None = None) -> None:
        doc = doc or {}
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO history (path, event, at, sha256, model, passages, doc_number, doc_revision, detail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (path, event, utcnow(), doc.get("sha256"), doc.get("embedder"), doc.get("passages"),
                 doc.get("doc_number"), doc.get("doc_revision"), detail))

    def history(self, path: str) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT * FROM history WHERE path=? ORDER BY id DESC", (path,))]

    def move_history(self, old: str, new: str) -> None:
        with self.lock, self.conn:
            self.conn.execute("UPDATE history SET path=? WHERE path=?", (new, old))
            row = self.conn.execute("SELECT topics_override FROM files WHERE path=?", (old,)).fetchone()
            self.conn.execute("DELETE FROM files WHERE path=?", (old,))
            self.conn.execute("INSERT OR IGNORE INTO files (path) VALUES (?)", (new,))
            if row and row["topics_override"]:
                self.conn.execute("UPDATE files SET topics_override=COALESCE(topics_override, ?) WHERE path=?",
                                  (row["topics_override"], new))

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
                 company: str | None = None, user: str | None = None, local_factory=None):
        self.service = service
        self.company = company or service.settings.shared_company
        self.admin = Principal("manager", user or os.environ.get("USER", "manager"), ANY_COMPANY, "admin", None)
        self.data_dir = Path(service.settings.data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = Manifest(self.data_dir / "manager.sqlite3")
        self.config_file = self.data_dir / "sources.json"
        self.config_lock = threading.RLock()
        self.config = self._load_config()
        self.taxonomy = Taxonomy.for_data_dir(self.data_dir, os.environ.get("BBR_TAXONOMY", ""))
        self.job: dict[str, Any] | None = None
        # Collections: "online" is the configured model; "local" (optional) a local Ollama model
        # in BBR_DATA_DIR/local. local_factory(describer) builds its KnowledgeService on first use.
        self.local_factory = local_factory
        self.collections: dict[str, dict[str, Any]] = {"online": {"service": service, "manifest": self.manifest}}
        self.collection = "online"
        self.describers: dict[str, Any] = {}
        if service.describer is not None:
            self.describers[self._vision_provider()] = service.describer
        wanted = self.config.get("vision_provider")
        if wanted and wanted != self._vision_provider():
            try:
                self._use_describer(wanted)
            except Exception:  # e.g. online chosen but the key was removed: keep what works
                pass
        if service.describer is not None and "vision" in self.config:
            service.describer.enabled = bool(self.config["vision"])
        if self.config.get("collection") == "local" and local_factory is not None:
            self._activate("local")
        if isinstance(folders, (str, Path)):
            folders = [folders]
        for folder in folders or []:
            if not any(Path(s["path"]) == Path(folder).expanduser().resolve() for s in self.config["sources"]):
                self.add_source(str(folder))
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

    def add_files(self, paths: list[str], mode: str = "subfolders", topics: Any = None) -> dict[str, Any]:
        """Add single files (read in place). Files of one folder share a source that lists
        only them; a folder that is already a whole source needs nothing."""
        files = [Path(str(p).strip()).expanduser().resolve() for p in paths if str(p).strip()]
        if not files:
            raise ValueError("Choose one or more files")
        for file in files:
            if not file.is_file():
                raise ValueError(f"File not found: {file}")
            if file.suffix.lower() not in ALLOWED_EXTENSIONS:
                raise ValueError(f"Not a supported file type: {file.name}")
        added = 0
        by_folder: dict[Path, list[str]] = {}
        for file in files:
            by_folder.setdefault(file.parent, []).append(file.name)
        with self.config_lock:
            for folder, names in by_folder.items():
                source = next((s for s in self.config["sources"] if Path(s["path"]) == folder), None)
                if source is None:
                    source = self.add_source(str(folder), None, mode, topics)
                    source = self._source(source["id"])
                    source["only"] = []
                elif "only" not in source:
                    continue  # the whole folder is already a source
                for name in names:
                    if name not in source["only"]:
                        source["only"].append(name)
                        added += 1
            self._save_config()
        return {"added": added}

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

    def set_topics_bulk(self, paths: list[str], topics: Any = None, suggested: bool = False) -> int:
        """Tags for several files at once: the given tags, or each file's suggested tags."""
        local = self._local_files()
        done = 0
        for path in paths:
            if path not in local:
                continue
            if suggested:
                tags = self.taxonomy.suggest(path)
                if not tags:
                    continue
                tags = list(dict.fromkeys(tags + list(local[path]["topics"] or [])))
                self.set_file_topics(path, ", ".join(tags))
            else:
                self.set_file_topics(path, topics)
            done += 1
        return done

    # ------------------------------------------------------------------ admin: tag list
    def tag_usage(self) -> dict[str, int]:
        """Tag -> number of files that carry it (source files and indexed documents)."""
        usage: dict[str, int] = {}
        for row in self.scan():
            for tag in row.get("topics") or []:
                usage[tag] = usage.get(tag, 0) + 1
        return usage

    def edit_tags(self, action: str, data: dict[str, Any]) -> dict[str, Any]:
        """The Admin page's tag list editor. Renames, merges and deletes also change the
        tags on files and on indexed documents (no new embeddings), with a History entry."""
        editor = TaxonomyEditor(self.taxonomy)
        tag = str(data.get("tag") or "").strip().lower()
        if action in ("add", "edit"):
            editor.upsert(tag, data.get("label"), data.get("group"), data.get("aliases"), data.get("implies"),
                          new=action == "add")
            return {"ok": True}
        if action == "add-group":
            return {"group": editor.add_group(str(data.get("label") or ""))}
        if action == "rename-group":
            editor.rename_group(str(data.get("group") or ""), str(data.get("label") or ""))
            return {"ok": True}
        if action == "delete-group":
            editor.delete_group(str(data.get("group") or ""))
            return {"ok": True}
        if action in ("rename", "merge", "delete"):
            self._idle()
            new = None if action == "delete" else str(data.get("to") or "").strip().lower()
            if action != "delete" and not new:
                raise ValueError("Name the new tag")
            if new == tag:
                raise ValueError("That is the same tag")
            if action == "rename" and new in self.taxonomy.tags:
                raise ValueError(f"'{new}' exists already: use Merge")
            if action == "merge" and new not in self.taxonomy.tags:
                raise ValueError(f"'{new}' is not in the list")
            editor.replace(tag, new)
            return {"ok": True, "files": self._retag_everywhere(tag, new, action)}
        raise ValueError("Unknown action")

    def _retag_everywhere(self, old: str, new: str | None, action: str) -> int:
        swap = lambda tags: parse_topics([new if t == old else t for t in tags if new or t != old])  # noqa: E731
        with self.config_lock:  # folder settings: fixed tags, subfolder tags
            for source in self.config["sources"]:
                source["topics"] = swap(source.get("topics") or [])
                for folder, tags in list(source["folder_topics"].items()):
                    source["folder_topics"][folder] = swap(tags)
                root = Path(source["path"])
                if source["mode"] == "subfolders" and root.is_dir():
                    for sub in (p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
                        if sub not in source["folder_topics"]:
                            default = self.folder_default_topics(source, sub)
                            if old in default:
                                source["folder_topics"][sub] = swap(default)
            self._save_config()
        detail = f"tag {old} " + ({"rename": f"renamed to {new}", "merge": f"merged into {new}"}.get(action, "deleted"))
        changed = 0
        for entry in self.collections.values():
            manifest, service = entry["manifest"], entry["service"]
            for path, record in manifest.all().items():  # tags set by hand on single files
                if record.get("topics_override"):
                    tags = json.loads(record["topics_override"])
                    if old in tags:
                        manifest.update(path, topics_override=json.dumps(swap(tags)) if swap(tags) else None)
            for doc in service.index.list_documents():  # indexed documents: tags only, no re-embedding
                if old in doc["topics"]:
                    doc["topics"] = swap(doc["topics"])
                    service.index.save_document(doc)
                    manifest.log(doc["path"], "tags changed", doc, detail)
                    changed += 1
        return changed

    def set_file_identity(self, path: str, doc_number: Any = None, doc_revision: Any = None) -> None:
        """Override the document number/revision read from the file name. None = from the
        file name again; "" = this file has none."""
        clean = lambda v: None if v is None else str(v).strip()[:80]  # noqa: E731
        self.manifest.update(path, doc_number=clean(doc_number), doc_revision=clean(doc_revision))

    def history(self, path: str) -> list[dict[str, Any]]:
        return self.manifest.history(path)

    # The local index searches vectors in memory: fine to about 100,000 passages (roughly
    # 1.3 GB on disk, about 13 KB per passage with 1536-dimension vectors); beyond that use
    # Postgres + pgvector.
    SQLITE_COMFORT_PASSAGES = 100_000

    def storage(self) -> dict[str, Any] | None:
        index = self.service.index
        if not hasattr(index, "storage"):
            return None
        info = index.storage()
        info["comfort_passages"] = self.SQLITE_COMFORT_PASSAGES
        info["advice"] = None
        if info["passages"] >= self.SQLITE_COMFORT_PASSAGES:
            info["advice"] = "big"
        elif info["passages"] >= 0.7 * self.SQLITE_COMFORT_PASSAGES:
            info["advice"] = "growing"
        return info

    def compact(self) -> dict[str, Any] | None:
        self._idle()
        if hasattr(self.service.index, "compact"):
            self.service.index.compact()
        return self.storage()

    def replace_file(self, path: str, new_file: str) -> dict[str, Any]:
        """Put a new version in place of an indexed file. The old file is moved to
        BBR_DATA_DIR/superseded (kept, not searchable); the new one is linked to the old
        entry so the next index run replaces it and keeps its history."""
        info = self._local_files().get(path)
        if not info or info.get("invalid"):
            raise ValueError(f"Not a file in your source folders: {path}")
        new = Path(str(new_file).strip()).expanduser().resolve()
        if not new.is_file():
            raise ValueError(f"File not found: {new_file}")
        if new.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Not a supported file type: {new.name}")
        old: Path = info["file"]
        if new == old.resolve():
            raise ValueError("That is the same file")
        dest = old.parent / new.name
        if dest.exists() and dest.resolve() != old.resolve():
            raise ValueError(f"{new.name} already exists in that folder")
        archive = self.data_dir / "superseded" / datetime.now().strftime("%Y%m%d-%H%M%S") / path
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, archive)
        shutil.copy2(new, dest)
        if dest.resolve() != old.resolve():
            old.unlink()  # its copy is in the archive
        source = self._source(info["source"])
        if source.get("only") is not None:
            with self.config_lock:
                source["only"] = [n for n in source["only"] if n != old.name] + \
                                 ([new.name] if new.name not in source["only"] else [])
                self._save_config()
        new_path = path.rsplit("/", 1)[0] + "/" + new.name if "/" in path else new.name
        new_path = normalize_path(new_path)
        self.manifest.update(new_path, replaces=path if new_path != path else None)
        self.manifest.log(path, "replaced", None, f"by {new.name}; old version kept in {archive}")
        return {"path": new_path, "archived": str(archive)}

    def set_vision(self, on: bool) -> None:
        if self.service.describer is None:
            raise ValueError("Picture description needs OPENAI_API_KEY, or choose the local model")
        with self.config_lock:
            self.config["vision"] = bool(on)
            self._save_config()
        self.service.describer.enabled = bool(on)

    # ------------------------------------------------------------------ models
    def _vision_provider(self) -> str | None:
        d = self.service.describer
        return None if d is None else ("ollama" if type(d).__name__ == "OllamaDescriber" else "openai")

    def _use_describer(self, provider: str) -> None:
        if provider not in ("openai", "ollama"):
            raise ValueError("Choose openai or ollama")
        describer = self.describers.get(provider)
        if describer is None:
            describer = make_describer(self.service.settings, provider)
            if describer is None:
                raise ValueError("Online picture description needs OPENAI_API_KEY in .env (then restart)")
            self.describers[provider] = describer
        describer.enabled = bool(self.config.get("vision", True))
        for entry in self.collections.values():
            entry["service"].describer = describer

    def set_vision_provider(self, provider: str) -> None:
        self._idle()
        self._use_describer(provider)
        with self.config_lock:
            self.config["vision_provider"] = provider
            self._save_config()

    def _idle(self) -> None:
        if self.job and self.job["state"] == "running":
            raise ValueError("Wait until the running job has finished (or stop it) before switching models")

    def _build_local(self) -> dict[str, Any]:
        if "local" not in self.collections:
            if self.local_factory is None:
                raise ValueError("The local collection is not available here")
            local_dir = self.data_dir / "local"
            local_dir.mkdir(parents=True, exist_ok=True)
            manifest_file = local_dir / "manager.sqlite3"
            if not manifest_file.exists() and (self.data_dir / "manager.sqlite3").exists():
                # start from the main manifest: keeps per-file tags and hashes, not index results
                shutil.copyfile(self.data_dir / "manager.sqlite3", manifest_file)
                with sqlite3.connect(manifest_file) as db:
                    db.execute("UPDATE files SET error=NULL, error_sha=NULL, chunks=NULL, model=NULL, "
                               "tokens=NULL, indexed_at=NULL")
            service = self.local_factory(self.collections["online"]["service"].describer)
            self.collections["local"] = {"service": service, "manifest": Manifest(manifest_file)}
        return self.collections["local"]

    def _activate(self, name: str) -> None:
        entry = self._build_local() if name == "local" else self.collections["online"]
        self.service, self.manifest, self.collection = entry["service"], entry["manifest"], name
        self.job = None  # the last job's report belongs to the other collection

    def set_collection(self, name: str) -> None:
        if name not in ("online", "local"):
            raise ValueError("Choose online or local")
        self._idle()
        self._activate(name)
        with self.config_lock:
            self.config["collection"] = name
            self._save_config()

    def collections_info(self) -> list[dict[str, Any]]:
        out = []
        online = self.collections["online"]["service"]
        out.append({"id": "online", "model": online.embedder.name,
                    "documents": len(online.index.list_documents()), "active": self.collection == "online"})
        if self.local_factory is not None:
            local = self.collections.get("local")
            settings = online.settings
            out.append({"id": "local",
                        "model": local["service"].embedder.name if local else
                        f"ollama:{settings.ollama_embedding_model}:{settings.ollama_embedding_dim}",
                        "documents": len(local["service"].index.list_documents()) if local else 0,
                        "active": self.collection == "local"})
        return out

    def compare(self, questions: list[str], topic: str | None = None, limit: int = 3) -> list[dict[str, Any]]:
        """The same questions against both collections, side by side."""
        questions = [q.strip() for q in questions if q and q.strip()][:10]
        if not questions:
            raise ValueError("Write one or more questions, one per line")
        both = {"online": self.collections["online"]["service"], "local": self._build_local()["service"]}
        for name, service in both.items():
            if not service.index.list_documents():
                raise ValueError(f"The {name} collection is empty: index some files there first")
        rows = []
        for question in questions:
            row: dict[str, Any] = {"question": question}
            for name, service in both.items():
                try:
                    hits = service.search(self.admin, question, topic, limit)
                    row[name] = [{"source": h["source"], "page": h["page"], "section": h["section"],
                                  "score": h["score"], "text": h["text"][:300]} for h in hits]
                except Exception as exc:
                    row[name] = {"error": str(exc)[:300]}
            if isinstance(row["online"], list) and isinstance(row["local"], list):
                key = lambda h: (h["source"], h["page"])  # noqa: E731
                row["same_sources"] = len({key(h) for h in row["online"]} & {key(h) for h in row["local"]})
            rows.append(row)
        return rows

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
            only = source.get("only")
            candidates = [root / name for name in only] if only is not None else sorted(root.rglob("*"))
            for file in candidates:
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
                parsed = parse_document_id(path)
                number = record.get("doc_number") if record.get("doc_number") is not None else parsed[0]
                revision = record.get("doc_revision") if record.get("doc_revision") is not None else parsed[1]
                files[path] = {**base, "path": path, "size": stat.st_size,
                               "doc_number": number or None, "doc_revision": revision or None,
                               "custom_identity": record.get("doc_number") is not None
                               or record.get("doc_revision") is not None,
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
                                             "default_topics", "custom_topics", "doc_number", "doc_revision",
                                             "custom_identity")}
            row["sha256"] = info.get("sha256")
            suggested = self.taxonomy.suggest(path)
            if suggested and not set(suggested) <= set(row["topics"] or []):
                row["suggested_topics"] = sorted(set(suggested) | set(row["topics"] or []),
                                                 key=lambda t: (suggested + (row["topics"] or [])).index(t))
            record, doc = info.get("record") or {}, indexed.pop(path, None)
            row.update(chunks=doc["passages"] if doc else None, model=doc["embedder"] if doc else None,
                       indexed_at=doc["indexed_at"] if doc else None, error=None,
                       kind="image" if is_image(path) else path.rsplit(".", 1)[-1].lower())
            if record.get("excluded"):
                row.update(status="excluded")
            elif info.get("invalid"):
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
            elif doc["topics"] != info["topics"] or (doc.get("doc_number") or None) != row["doc_number"] \
                    or (doc.get("doc_revision") or None) != row["doc_revision"]:
                row.update(status="retag", indexed_topics=doc["topics"])
            else:
                row["status"] = "indexed"
            rows.append(row)
        # Files that left their place: a new file with the same content is the same document
        # moved or renamed; one that names it in Replace file, or has the same document number,
        # is its new revision. Either way the old entry is replaced and its history kept.
        gone = {p: d for p, d in indexed.items() if not p.startswith(IMPORT_PREFIX + "/")}
        for row in rows:
            if row["status"] not in ("new", "changed") or not gone:
                continue
            record = local[row["path"]].get("record") or {}
            old = record.get("replaces") if record.get("replaces") in gone else None
            kind = "revised" if old else None
            if not old and row["status"] == "new":
                old = next((p for p, d in gone.items() if d["sha256"] == row["sha256"]), None)
                kind = "moved" if old else None
            if not old and row["status"] == "new" and row["doc_number"]:
                old = next((p for p, d in gone.items() if (d.get("doc_number") or "") == row["doc_number"]), None)
                kind = "revised" if old else None
            if old:
                prev = gone.pop(old)
                indexed.pop(old, None)
                row.update(status=kind, replaces=old, replaces_revision=prev.get("doc_revision"),
                           error=None)
        for path, doc in indexed.items():  # in the index, but not in any source folder
            imported = path.startswith(IMPORT_PREFIX + "/")
            rows.append({"path": path, "folder": "", "source": None, "size": doc["size"], "modified": None,
                         "topics": doc["topics"], "default_topics": doc["topics"], "custom_topics": False,
                         "chunks": doc["passages"], "model": doc["embedder"], "indexed_at": doc["indexed_at"],
                         "error": None, "kind": path.rsplit(".", 1)[-1].lower(),
                         "doc_number": doc.get("doc_number"), "doc_revision": doc.get("doc_revision"),
                         "status": "imported" if imported else "missing"})
        return sorted(rows, key=lambda r: r["path"].lower())

    def state(self) -> dict[str, Any]:
        self.taxonomy.reload()
        rows = self.scan()
        for row in rows:
            unknown = self.taxonomy.unknown(row.get("topics") or [])
            if unknown:
                row["unknown_topics"] = unknown
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        models = self.service.collection_models()
        embedder = self.service.embedder
        settings = self.service.settings
        describer = self.service.describer
        vision_label = getattr(describer, "label", settings.vision_model) if describer is not None else None
        pending_pictures = sum(1 for r in rows if r["kind"] == "image" and r["status"] in ("new", "changed", "needs-vision"))
        sources = []
        for source in self.sources():
            root = Path(source["path"])
            subfolders = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")) \
                if root.is_dir() and source["mode"] == "subfolders" and "only" not in source else []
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
            "storage": self.storage(),
            "taxonomy": self.taxonomy.summary(),
            "tag_usage": {t: n for t, n in ((t, sum(1 for r in rows if t in (r.get("topics") or [])))
                                            for t in {t for r in rows for t in r.get("topics") or []})},
            "collection": self.collection,
            "collections": self.collections_info(),
            "ollama": ollama_status(settings) if self.local_factory is not None else None,
            "ollama_models": {"embedding": settings.ollama_embedding_model, "vision": settings.ollama_vision_model},
            "vision": {
                "available": describer is not None,
                "on": self.service.vision_on,
                "provider": self._vision_provider(),
                "online_available": bool(settings.openai_api_key) and settings.vision != "off",
                "online_model": settings.vision_model,
                "model": vision_label,
                "pending_pictures": pending_pictures,
                "pending_cost_usd": estimate_cost(vision_label or settings.vision_model, pending_pictures),
                "per_item_usd": estimate_cost(vision_label or settings.vision_model, 1),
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
        return PRICES.get(name.split(":")[1]) if name.startswith("openai:") else 0.0  # local: free

    def preview(self, path: str, describe: bool = False) -> dict[str, Any]:
        info, data = self._file_for(path)
        result = self.service.preview(path, data, describe=describe)
        price = self.price()
        result["topics"] = info["topics"]
        result["cost_usd"] = round(result["tokens"] / 1e6 * price, 5) if price is not None else None
        describer = self.service.describer
        result["vision_cost_usd"] = estimate_cost(
            getattr(describer, "label", self.service.settings.vision_model), len(result["vision_needed"]) + len(result.get("figures_needed", [])))
        return result

    def remove(self, paths: list[str]) -> int:
        removed = 0
        for path in paths:
            doc = self.service.index.get_document(document_id(self.company, path))
            if self.service.delete(self.admin, path, self.company):
                removed += 1
                self.manifest.log(path, "removed from index", doc)
            self.manifest.update(path, error=None, error_sha=None, chunks=None, model=None, indexed_at=None)
        return removed

    def exclude(self, paths: list[str], on: bool = True) -> dict[str, int]:
        """Keep files out of the index (and out of the list unless shown), or include them
        again. Excluding an indexed file also removes it from the index."""
        removed = 0
        for path in paths:
            if on:
                doc = self.service.index.get_document(document_id(self.company, path))
                if doc and self.service.delete(self.admin, path, self.company):
                    removed += 1
            for entry in self.collections.values():
                entry["manifest"].update(path, excluded=1 if on else None)
            self.manifest.log(path, "excluded" if on else "included again", None,
                              "removed from the index too" if on and removed else None)
        return {"changed": len(paths), "removed": removed}

    def pending_paths(self) -> list[str]:
        return [r["path"] for r in self.scan() if r["status"] in PENDING]

    def _links(self) -> dict[str, tuple[str, str]]:
        """New path -> (moved|revised, old path) for files that replace an indexed one."""
        return {r["path"]: (r["status"], r["replaces"]) for r in self.scan() if r.get("replaces")}

    def index_one(self, path: str, force: bool = False, link: tuple[str, str] | None = None) -> dict[str, Any]:
        info, data = self._file_for(path)
        previous = self.service.index.get_document(document_id(self.company, path))
        try:
            result = self.service.ingest(self.admin, path, data, info["topics"], self.company, force=force,
                                         doc_number=info.get("doc_number") or "",
                                         doc_revision=info.get("doc_revision") or "")
        except Exception as exc:  # recorded per file; the job carries on with the next file
            self.manifest.update(path, error=str(exc)[:500] or exc.__class__.__name__, error_sha=info["sha256"])
            raise
        doc = result["document"]
        stored = self.service.index.get_document(doc["doc_id"]) or {}
        if link and link[1] != path:
            kind, old = link
            old_doc = self.service.index.get_document(document_id(self.company, old))
            self.service.delete(self.admin, old, self.company)  # the old version leaves the search
            self.manifest.move_history(old, path)
            was = f" (was revision {old_doc['doc_revision']})" if old_doc and old_doc.get("doc_revision") else ""
            self.manifest.log(path, "moved" if kind == "moved" else "new revision", stored,
                              f"{'from' if kind == 'moved' else 'replaces'} {old}{was}")
        elif result["status"] == "indexed":
            if not previous:
                event, detail = "indexed", None
            elif previous["sha256"] != stored.get("sha256"):
                event, detail = "updated", "file content changed; old passages replaced"
                if previous.get("doc_revision") != stored.get("doc_revision"):
                    detail += f" (revision {previous.get('doc_revision') or '-'} -> {stored.get('doc_revision') or '-'})"
            elif previous["embedder"] != stored.get("embedder"):
                event, detail = "re-embedded", f"model {previous['embedder']} -> {stored.get('embedder')}"
            else:
                event, detail = "re-indexed", None
            self.manifest.log(path, event, stored, detail)
        elif result["status"] == "retagged":
            self.manifest.log(path, "details changed", stored,
                              f"tags {', '.join(stored.get('topics') or []) or '-'}")
        self.manifest.update(path, error=None, error_sha=None, chunks=doc["passages"],
                             model=self.service.embedder.name, indexed_at=doc["indexed_at"],
                             tokens=result.get("tokens"), replaces=None)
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
        links = self._links()
        return self._start("reindex" if force else "index", targets,
                           lambda path: (path, self.index_one(path, force, links.get(path))))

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
            self.manifest.log(doc["path"], "re-embedded", doc, f"model -> {doc['embedder']}")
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


# ---------------------------------------------------------------------- native pickers
PICK_SCRIPTS = {
    "folder": 'activate\nPOSIX path of (choose folder with prompt "Choose a folder of documents for the BBR Document Manager")',
    "file": 'activate\nPOSIX path of (choose file with prompt "Choose the new version of this document")',
    "files": 'activate\nset picked to choose file with prompt "Choose documents for the BBR Document Manager" '
             'with multiple selections allowed\nset out to ""\nrepeat with f in picked\n'
             'set out to out & POSIX path of f & linefeed\nend repeat\nreturn out',
}


def pick_paths(kind: str, runner=None) -> dict[str, Any]:
    """Open the macOS Finder dialog on this computer (the browser cannot see real paths)."""
    import subprocess
    import sys

    if kind not in PICK_SCRIPTS:
        raise ValueError("kind must be folder or files")
    if runner is None:
        if sys.platform != "darwin":
            raise ValueError("The Finder dialog works on a Mac only: paste the path instead")
        runner = lambda script: subprocess.run(["osascript", "-e", script], capture_output=True,  # noqa: E731
                                               text=True, timeout=600)
    result = runner(PICK_SCRIPTS[kind])
    if result.returncode != 0:
        if "-128" in (result.stderr or ""):
            return {"cancelled": True, "paths": []}
        raise ValueError(f"The Finder dialog failed: {(result.stderr or '').strip()[:200]}")
    paths = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if kind == "folder":
        paths = [p.rstrip("/") or "/" for p in paths[:1]]
    elif kind == "file":
        paths = paths[:1]
    return {"cancelled": False, "paths": paths}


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
    async def history(request: Request):
        return JSONResponse(await run_in_threadpool(manager.history, request.query_params.get("path", "")))

    def details(data):
        path = str(data.get("path") or "")
        if not path:
            raise ValueError("Name a file")
        if "topics" in data:
            manager.set_file_topics(path, data.get("topics"))
        if "doc_number" in data or "doc_revision" in data:
            manager.set_file_identity(path, data.get("doc_number"), data.get("doc_revision"))
        return {"ok": True}

    def replace(data):
        new_file = data.get("new_file")
        if not new_file:
            picked = pick_paths("file")
            if picked["cancelled"] or not picked["paths"]:
                return {"cancelled": True}
            new_file = picked["paths"][0]
        return manager.replace_file(str(data.get("path") or ""), str(new_file))

    @guarded
    async def pick(request: Request):
        data = await body(request)
        return JSONResponse(await run_in_threadpool(pick_paths, str(data.get("kind") or "folder")))

    @guarded
    async def compare(request: Request):
        data = await body(request)
        questions = str(data.get("questions") or "").splitlines()
        return JSONResponse(await run_in_threadpool(manager.compare, questions, data.get("topic") or None))

    @guarded
    async def search(request: Request):
        q = request.query_params
        hits = await run_in_threadpool(manager.service.search, manager.admin, q.get("q", ""),
                                       q.get("topic") or None, 8)
        return JSONResponse(hits)

    def set_topics(data):
        if isinstance(data.get("paths"), list):
            return {"changed": manager.set_topics_bulk([str(p) for p in data["paths"]], data.get("topics"),
                                                       bool(data.get("suggested")))}
        if data.get("source") and data.get("folder"):
            manager.set_folder_topics(str(data["source"]), str(data["folder"]), data.get("topics"))
        elif data.get("path"):
            manager.set_file_topics(str(data["path"]), data.get("topics"))
        else:
            raise ValueError("Name a subfolder or a file")
        return {"ok": True}

    def set_models(data):
        if data.get("collection"):
            manager.set_collection(str(data["collection"]))
        if data.get("vision_provider"):
            manager.set_vision_provider(str(data["vision_provider"]))
        return {"ok": True}

    def source_action(data):
        action = data.get("action")
        if action == "add-files":
            return manager.add_files(list(data.get("paths") or []), data.get("mode") or "subfolders",
                                     data.get("topics"))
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
        Route("/api/models", post(set_models), methods=["POST"]),
        Route("/api/compare", compare, methods=["POST"]),
        Route("/api/pick", pick, methods=["POST"]),
        Route("/api/history", history),
        Route("/api/exclude", post(lambda d: manager.exclude([str(p) for p in d.get("paths") or []],
                                                             d.get("on", True) is not False)), methods=["POST"]),
        Route("/api/admin/tags", post(lambda d: manager.edit_tags(str(d.get("action") or ""), d)), methods=["POST"]),
        Route("/api/compact", post(lambda d: manager.compact()), methods=["POST"]),
        Route("/api/details", post(details), methods=["POST"]),
        Route("/api/replace", post(replace), methods=["POST"]),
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
    main = build_service(settings)
    local_factory = None
    if settings.embedding_provider != "ollama":
        def local_factory(describer):
            from .embeddings import OllamaEmbedder
            from .index import make_index
            from .service import KnowledgeService

            local = dataclasses.replace(settings, data_dir=Path(settings.data_dir) / "local",
                                        embedding_provider="ollama",
                                        embedding_model=settings.ollama_embedding_model,
                                        embedding_dim=settings.ollama_embedding_dim)
            local.pdf_converter_error = getattr(settings, "pdf_converter_error", "")
            return KnowledgeService(local, make_index(local), main.blobs, OllamaEmbedder(local),
                                    describer, main.pdf_converter)
    manager = Manager(main, folders, company, local_factory=local_factory)
    vision = manager.service.settings.vision_model if manager.service.vision_on else "off"
    print(f"BBR document manager\n  sources: {', '.join(s['path'] for s in manager.sources()) or 'none yet'}\n"
          f"  model {manager.service.embedder.name}, pictures: {vision}, "
          f"PDFs: {manager.service.reader_for('x.pdf')}\n"
          f"  index {manager.data_dir}\n  open http://{host}:{port}")
    uvicorn.run(create_manager_app(manager), host=host, port=port, log_level="warning")
