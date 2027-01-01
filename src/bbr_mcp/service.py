"""Knowledge service: ingest, search, list and rebuild. Transport-independent."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .auth import ANY_COMPANY, AuthError, Principal, allowed_topic, normalize_company
from .blobstore import BlobStore
from .config import Settings
from .embeddings import Embedder
from .extract import (ALLOWED_EXTENSIONS, ALLOWED_TYPES_TEXT, Describer, ExtractOptions, extract_passages,
                      is_image, pdf_page_texts, pdf_vision_pages)
from .index.base import IndexStore
from .ranking import fuse_and_rerank, parse_topics

SEGMENT = re.compile(r"[^\w.() -]", re.UNICODE)
EMBED_BATCH = 64
MAX_LIMIT = 20
log = logging.getLogger(__name__)


def normalize_path(path: str) -> str:
    """'CMI/Manuals/CMI manual v3.pdf' -> safe logical path with folders kept."""
    parts = []
    for raw in (path or "").replace("\\", "/").split("/"):
        seg = SEGMENT.sub("_", raw).strip(" .")
        if seg and seg not in (".", ".."):
            parts.append(seg[:140])
    if not parts or len("/".join(parts)) > 400:
        raise ValueError("Invalid document path")
    name = "/".join(parts)
    if "." + name.rsplit(".", 1)[-1].lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Allowed types: {ALLOWED_TYPES_TEXT}")
    return name


def document_id(company: str, path: str) -> str:
    return hashlib.sha256(f"{company}/{path}".encode("utf-8")).hexdigest()[:24]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def public_document(doc: dict[str, Any]) -> dict[str, Any]:
    out = {k: doc[k] for k in ("doc_id", "company", "path", "topics", "region", "size",
                               "passages", "indexed_at", "sha256")}
    out["document_number"] = doc.get("doc_number") or None
    out["document_revision"] = doc.get("doc_revision") or None
    return out


_REV = re.compile(r"(?:^|[\s_.(\-])(?:rev(?:ision)?[\s_.\-]{0,2}([a-z]{1,2}\d{0,2}|\d{1,3})|[rv](\d{1,3}))"
                  r"(?=$|[\s_.)\-])", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]{1,}(?:[-.][A-Z0-9]+)+(?![A-Za-z0-9])")
# Approvals and standards with their own number formats, tried first.
_KNOWN_NUMBERS = (
    re.compile(r"(?<![A-Za-z0-9])ETA[-_ ]?\d{2}[-/_]\d{4}(?!\d)", re.IGNORECASE),           # ETA-06-0147
    re.compile(r"(?<![A-Za-z0-9])EAD[-_ ]?\d{6}-\d{2}-\d{4}(?!\d)", re.IGNORECASE),        # EAD 160004-00-0301
)
_COPY = re.compile(r"(?:[-_ ]+(?:copy|kopie|copie|copia)(?:[-_ ]?\d+)?|\s*\(\d+\))+$", re.IGNORECASE)


def parse_document_id(filename: str) -> tuple[str | None, str | None]:
    """Document number and revision from a file name, when it follows a usual pattern:
    ``BBR-CMI-TD-001_Rev C.pdf`` -> ("BBR-CMI-TD-001", "C"); ``PT-2025-014 R03.docx`` ->
    ("PT-2025-014", "03"). Either part is None when not found (set it on the page)."""
    stem = _COPY.sub("", filename.rsplit("/", 1)[-1].rsplit(".", 1)[0])  # "x-copy", "x (1)"
    revision = None
    rev = _REV.search(stem)
    if rev:
        revision = (rev.group(1) or rev.group(2)).upper()
        stem = stem[:rev.start()] + " " + stem[rev.end():]
    number = None
    for known in _KNOWN_NUMBERS:
        found = known.search(stem)
        if found:
            value = found.group(0).upper().replace("_", "-")
            return re.sub(r"^(ETA|EAD)(?=\d)", r"\1-" if value.startswith("ETA") else r"\1 ", value), revision
    for match in _NUMBER.finditer(stem):
        candidate = match.group(0).strip("-_.")
        if any(c.isdigit() for c in candidate):
            number = candidate
            break
    return number, revision


class ModelMismatch(ValueError):
    """The collection was embedded with another model; vectors of two models never mix."""


def estimate_tokens(text: str) -> int:
    """Rough token count for cost estimates (about 4 characters per token)."""
    return max(1, len(text) // 4)


class KnowledgeService:
    def __init__(self, settings: Settings, index: IndexStore, blobs: BlobStore, embedder: Embedder,
                 describer: Describer | None = None, pdf_converter=None):
        self.settings = settings
        self.index = index
        self.blobs = blobs
        self.embedder = embedder
        self.describer = describer
        self.pdf_converter = pdf_converter  # optional BBR PDF Converter bridge (pdfconvert.py)
        self.progress = None  # optional callback(str) for long extractions (the manager's job line)

    # ------------------------------------------------------------------ collection
    def collection_models(self, exclude: str | None = None) -> dict[str, int]:
        """Embedding model name -> number of documents embedded with it."""
        return dict(Counter(d["embedder"] or "unknown" for d in self.index.list_documents()
                            if d["doc_id"] != exclude))

    def check_model(self, exclude: str | None = None) -> None:
        """Refuse to add vectors of one model to a collection built with another."""
        others = {m for m in self.collection_models(exclude) if m != self.embedder.name}
        if others:
            raise ModelMismatch(
                f"This collection was embedded with {', '.join(sorted(others))}, but the configured "
                f"model is {self.embedder.name}. Re-index everything (bbr-mcp reindex) or use a new "
                f"BBR_DATA_DIR for the new model."
            )

    @property
    def vision_on(self) -> bool:
        return self.describer is not None and getattr(self.describer, "enabled", True)

    def options(self, describe: bool = True, progress=None) -> ExtractOptions:
        s = self.settings
        opts = ExtractOptions(size=s.chunk_size, overlap=s.chunk_overlap,
                              describe=self.describer if describe and self.vision_on else None,
                              pdf_markdown=self.pdf_converter, min_chars=s.vision_pdf_min_chars,
                              max_vision_pages=s.vision_max_pages, split_pages=s.split_pages,
                              figures=s.vision_figures, max_figures=s.vision_max_figures,
                              min_figure_px=s.vision_min_figure_px)
        if progress is not None:
            opts.progress = progress
        return opts

    def extract(self, path: str, data: bytes, describe: bool = True) -> list:
        if describe and self.vision_on and hasattr(self.describer, "cached"):
            self._describe_in_parallel(path, data)
        return extract_passages(path, data, options=self.options(describe, self.progress))

    def _describe_in_parallel(self, path: str, data: bytes) -> None:
        """Documents with many figures: find every picture, page and figure that needs the
        vision model first, describe them several at a time, and cache each result. The
        real extraction then reads the cache. An interrupted run resumes where it stopped,
        because finished descriptions are already cached."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        jobs: list[tuple] = []

        def collect(name, image, cache_key=None, context=None):
            if cache_key is None or not self.describer.cached(cache_key):
                jobs.append((name, image, cache_key, context))
            return ""

        opts = self.options(describe=True, progress=self.progress)
        opts.describe = collect
        extract_passages(path, data, options=opts)
        if len(jobs) < 2:
            return  # nothing to gain; the normal pass describes it
        done = 0
        report = self.progress or (lambda message: None)
        report(f"describing {len(jobs)} figures and pages")
        with ThreadPoolExecutor(max_workers=self.settings.vision_workers) as pool:
            futures = [pool.submit(self.describer, name, image, key, context=context)
                       if context is not None else pool.submit(self.describer, name, image, key)
                       for name, image, key, context in jobs]
            for future in as_completed(futures):
                done += 1
                try:
                    future.result()
                except Exception:
                    pass  # retried (and reported) by the normal pass
                report(f"described {done} of {len(jobs)} figures and pages")

    def preview(self, path: str, data: bytes, describe: bool = False) -> dict[str, Any]:
        """Chunks a file would produce, without embedding anything. Pictures and PDF pages
        without text are only described (one paid vision call each, then cached) when
        ``describe`` is true; otherwise the preview says which pages need it."""
        path = normalize_path(path)
        vision_pages: list[int] = []
        pages = None
        if is_image(path):
            if not describe or not self.vision_on:
                return {"passages": [], "tokens": 0, "model": self.embedder.name, "described": False,
                        "vision_needed": [1], "vision_on": self.vision_on, "pages": None,
                        "reader": "vision model"}
        elif path.lower().endswith(".pdf"):
            opts = self.options(describe=False)
            texts = pdf_page_texts(path, data, opts)  # converter results are cached
            pages = len(texts)
            vision_pages = pdf_vision_pages(texts, opts)
        figures: list[str] = []
        if describe and self.vision_on:
            passages = self.extract(path, data, describe=True)
        else:
            opts = self.options(describe=False, progress=self.progress)
            opts.plan_figures = self.vision_on  # count the figures that indexing would describe
            passages = extract_passages(path, data, options=opts)
            figures = opts.planned_figures
        tokens = sum(estimate_tokens(p.text) for p in passages)
        return {
            "passages": [{"page": p.page or None, "section": p.section, "text": p.text,
                          "tokens": estimate_tokens(p.text)} for p in passages],
            "tokens": tokens,
            "model": self.embedder.name,
            "described": describe and self.vision_on and (is_image(path) or bool(vision_pages)),
            "vision_needed": [] if describe and self.vision_on else vision_pages,
            "figures_needed": figures,
            "vision_on": self.vision_on,
            "pages": pages,
            "parts": -(-pages // self.settings.split_pages) if pages and self.pdf_converter else 1,
            "reader": self.reader_for(path),
        }

    def reader_for(self, path: str) -> str:
        suffix = path.rsplit(".", 1)[-1].lower()
        if suffix == "pdf":
            return self.pdf_converter.label if self.pdf_converter is not None else "pypdf (built in)"
        return {"docx": "Word (native)", "pptx": "PowerPoint (native, 1 slide = 1 passage)"}.get(
            suffix, "vision model" if is_image(path) else "text")

    # ------------------------------------------------------------------ visibility
    def visible_documents(self, principal: Principal, topic: str | None = None) -> list[dict[str, Any]]:
        """Documents this caller may read, optionally only those tagged with ``topic``."""
        topic = allowed_topic(principal, topic)
        shared = self.settings.shared_company
        docs = []
        for doc in self.index.list_documents():
            if doc["region"] != self.settings.data_region:
                continue  # never serve data recorded for another region
            if not (principal.is_admin and principal.company == ANY_COMPANY) and \
                    doc["company"] not in (shared, principal.company):
                continue
            if self.settings.hq_only_topic in doc["topics"] and not principal.is_admin and \
                    principal.company not in self.settings.hq_companies:
                continue  # HQ-only documents never reach member companies, whatever tool they use
            if topic and topic not in doc["topics"]:
                continue
            if principal.topics is not None and not set(doc["topics"]) & set(principal.topics):
                continue
            docs.append(doc)
        return docs

    # ------------------------------------------------------------------ search
    def search(self, principal: Principal, question: str, topic: str | None = None,
               limit: int = 5) -> list[dict[str, Any]]:
        question = (question or "").strip()[:1000]
        limit = max(1, min(int(limit or 5), MAX_LIMIT))
        if not question:
            return []
        docs = {d["doc_id"]: d for d in self.visible_documents(principal, topic)}
        if not docs:
            return []
        doc_ids = list(docs)
        pool = max(30, limit * 6)
        try:
            if hasattr(self.embedder, "embed_query"):
                vector = self.embedder.embed_query(question)  # some models want a query instruction
            else:
                vector = self.embedder.embed([question])[0]
            vector_hits = self.index.vector_search(vector, doc_ids, pool)
        except Exception as exc:  # embedding API down or unreachable: keyword search still answers
            log.warning("Embedding the question failed (%s); answering with keyword search only", exc)
            vector_hits = []
        keyword_hits = self.index.keyword_search(question, doc_ids, pool)
        results = []
        for hit in fuse_and_rerank(question, vector_hits, keyword_hits, limit):
            doc = docs[hit["doc_id"]]
            results.append({
                "source": hit["source"],
                "page": hit["page"] or None,
                "section": hit["section"] or "",
                "text": hit["text"],
                "topics": doc["topics"],
                "company": doc["company"],
                "region": doc["region"],
                "match": hit["match"],
                "score": round(hit["score"], 5),
                "distance": hit.get("distance"),
                "doc_id": hit["doc_id"],
                "document_number": hit.get("doc_number") or None,
                "document_revision": hit.get("doc_revision") or None,
            })
        return results

    def original(self, principal: Principal, doc_id: str) -> tuple[str, bytes]:
        """The original file of a document this caller may read: (file name, bytes).

        Used by the portal's in-chat preview to open a cited source at the right page.
        Raises AuthError 404 for unknown documents and for documents outside the caller's
        companies or topics, so the answer never reveals that a document exists.
        """
        doc_id = str(doc_id or "").strip()
        doc = next((d for d in self.visible_documents(principal) if d["doc_id"] == doc_id), None)
        if doc is None or not doc.get("blob_key"):
            raise AuthError("Document not found", 404)
        try:
            data = self.blobs.get(doc["blob_key"])
        except Exception as exc:  # missing locally, NoSuchKey on S3, or originals not kept
            raise AuthError("The original file is not stored on this server", 404) from exc
        return doc["path"].rsplit("/", 1)[-1], data

    def list_topics(self, principal: Principal) -> list[dict[str, Any]]:
        counts = Counter(t for d in self.visible_documents(principal) for t in d["topics"])
        return [{"topic": t, "documents": n} for t, n in sorted(counts.items())]

    def list_documents(self, principal: Principal, topic: str | None = None) -> list[dict[str, Any]]:
        return [public_document(d) for d in self.visible_documents(principal, topic)]

    # ------------------------------------------------------------------ writes
    def _target_company(self, principal: Principal, company: str | None) -> str:
        if not principal.can_write:
            raise AuthError("This key may not change documents", 403)
        target = normalize_company(company or principal.company)
        if target == ANY_COMPANY:
            raise ValueError("Name one company for the document (or the shared company)")
        if not principal.is_admin and target != principal.company:
            raise AuthError("Editors may only change their own company's documents", 403)
        return target

    def ingest(self, principal: Principal, path: str, data: bytes, topics: Any = None,
               company: str | None = None, force: bool = False,
               doc_number: str | None = None, doc_revision: str | None = None) -> dict[str, Any]:
        """Store the original, index it, and publish it atomically. Re-uploads replace:
        the new passages become searchable in one step and the old ones are deleted.

        ``force`` re-extracts and re-embeds even when the file is unchanged.
        ``doc_number``/``doc_revision``: the document's own number and revision, returned
        with every search hit (None = taken from the file name when it has one)."""
        target = self._target_company(principal, company)
        path = normalize_path(path)
        topic_list = parse_topics(topics)
        if principal.topics is not None and not principal.is_admin and \
                not set(topic_list) <= set(principal.topics):
            raise AuthError("Some topics are not allowed for this key", 403)
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise ValueError(f"File is larger than {self.settings.max_upload_mb} MB")
        sha = hashlib.sha256(data).hexdigest()
        doc_id = document_id(target, path)
        parsed = parse_document_id(path)
        number = (doc_number if doc_number is not None else parsed[0]) or None
        doc_rev = (doc_revision if doc_revision is not None else parsed[1]) or None
        previous = self.index.get_document(doc_id)
        if previous and not force and previous["sha256"] == sha and previous["embedder"] == self.embedder.name:
            if previous["topics"] == topic_list and previous.get("doc_number") == number \
                    and previous.get("doc_revision") == doc_rev:
                return {"status": "unchanged", "document": public_document(previous)}
            # tags, number and revision live on the document: no re-embedding
            previous.update(topics=topic_list, doc_number=number, doc_revision=doc_rev)
            self.index.save_document(previous)
            return {"status": "retagged", "document": public_document(previous)}

        self.check_model(exclude=doc_id)
        passages = self.extract(path, data)
        if not passages:
            raise ValueError("No text found. Scanned PDFs and drawings need the vision step "
                             "(BBR_VISION_MODEL) or OCR.")
        ext = "." + path.rsplit(".", 1)[-1].lower()
        blob_key = f"{target}/{doc_id}/{sha}{ext}"
        self.blobs.put(blob_key, data)
        revision = secrets.token_hex(6)
        try:
            self._index_passages(doc_id, revision, passages)
            doc = {
                "doc_id": doc_id, "company": target, "path": path, "topics": topic_list,
                "region": self.settings.data_region, "sha256": sha, "revision": revision,
                "size": len(data), "blob_key": blob_key, "passages": len(passages),
                "uploaded_by": principal.user, "indexed_at": now(), "embedder": self.embedder.name,
                "doc_number": number, "doc_revision": doc_rev,
            }
            self.index.save_document(doc)  # the new revision becomes searchable here
        except Exception:
            self.index.delete_passages(doc_id, keep_revision=previous["revision"] if previous else None)
            if not previous or previous["blob_key"] != blob_key:
                self.blobs.delete(blob_key)
            raise
        self.index.delete_passages(doc_id, keep_revision=revision)
        if previous and previous["blob_key"] != blob_key:
            self.blobs.delete(previous["blob_key"])
        return {"status": "indexed", "document": public_document(doc),
                "tokens": sum(estimate_tokens(p.text) for p in passages)}

    def _index_passages(self, doc_id: str, revision: str, passages: list) -> None:
        for start in range(0, len(passages), EMBED_BATCH):
            batch = passages[start:start + EMBED_BATCH]
            vectors = self.embedder.embed([p.text if not p.section else f"{p.section}\n{p.text}" for p in batch])
            self.index.add_passages(doc_id, revision, [
                (start + i, p.page, p.section, p.text, v) for i, (p, v) in enumerate(zip(batch, vectors))
            ])

    def delete(self, principal: Principal, path: str, company: str | None = None) -> bool:
        target = self._target_company(principal, company)
        doc = self.index.get_document(document_id(target, normalize_path(path)))
        if not doc:
            return False
        self.index.delete_document(doc["doc_id"])
        self.blobs.delete(doc["blob_key"])
        return True

    def reindex(self, only_changed_embedder: bool = False) -> dict[str, int]:
        """Rebuild every passage from the original files (the master copy)."""
        done = skipped = 0
        for doc in self.index.list_documents():
            if only_changed_embedder and doc["embedder"] == self.embedder.name:
                skipped += 1
                continue
            data = self.blobs.get(doc["blob_key"])
            passages = self.extract(doc["path"], data)
            revision = secrets.token_hex(6)
            self._index_passages(doc["doc_id"], revision, passages)
            doc.update(revision=revision, passages=len(passages), indexed_at=now(), embedder=self.embedder.name)
            self.index.save_document(doc)
            self.index.delete_passages(doc["doc_id"], keep_revision=revision)
            done += 1
        return {"reindexed": done, "skipped": skipped}
