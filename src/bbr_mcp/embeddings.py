"""Embedding providers.

* ``openai``: OpenAI or any OpenAI-compatible endpoint (set OPENAI_BASE_URL, e.g.
  a provider hosted in the EU, Switzerland or China).
* ``ollama``: a local embedding model through Ollama (default qwen3-embedding:8b), so
  no text leaves the computer. Kept in its own collection: vectors never mix.
* ``local``: deterministic feature hashing, no network. Good enough for
  development and tests; not for production quality.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from .config import Settings


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalHashEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"local-hash-{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            words = re.findall(r"[a-z0-9]+", text.lower())
            grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
            for gram in grams:
                h = int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")
                vec[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        if not settings.openai_api_key:
            raise RuntimeError("BBR_EMBEDDING_PROVIDER=openai needs OPENAI_API_KEY")
        kwargs = {"api_key": settings.openai_api_key, "timeout": 60.0}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self.client = OpenAI(**kwargs)
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.name = f"openai:{self.model}:{self.dim}"  # model and size both pin a collection

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            result = self.client.embeddings.create(model=self.model, input=batch, dimensions=self.dim)
            vectors.extend(item.embedding for item in sorted(result.data, key=lambda d: d.index))
        return vectors


class OllamaUnavailable(RuntimeError):
    pass


QUERY_INSTRUCTION = "Instruct: Given a question, retrieve passages from technical documents that answer it\nQuery: "


class OllamaEmbedder:
    """Local embeddings through Ollama's /api/embed. Matryoshka models such as
    qwen3-embedding are cut to ``dim`` (and normalised again) if the server ignores
    ``dimensions``."""

    def __init__(self, settings: Settings, client=None):
        import httpx

        self.url = settings.ollama_url.rstrip("/")
        self.model = settings.ollama_embedding_model
        self.dim = settings.ollama_embedding_dim
        self.name = f"ollama:{self.model}:{self.dim}"
        self.client = client or httpx.Client(timeout=600.0)

    def _post(self, texts: list[str]) -> list[list[float]]:
        import httpx

        try:
            r = self.client.post(f"{self.url}/api/embed",
                                 json={"model": self.model, "input": texts, "dimensions": self.dim, "truncate": True})
        except httpx.HTTPError as exc:
            raise OllamaUnavailable(
                f"Ollama is not running at {self.url}. Install it from ollama.com, start it, and run "
                f"`ollama pull {self.model}`.") from exc
        if r.status_code == 404:
            raise OllamaUnavailable(f"The model {self.model} is not in Ollama yet: run `ollama pull {self.model}`.")
        r.raise_for_status()
        out = []
        for vec in r.json()["embeddings"]:
            if len(vec) < self.dim:
                raise RuntimeError(f"{self.model} returns {len(vec)} dimensions; set BBR_OLLAMA_EMBEDDING_DIM={len(vec)}")
            vec = vec[: self.dim]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 16):
            vectors.extend(self._post(texts[start:start + 16]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        prefix = QUERY_INSTRUCTION if "qwen3-embedding" in self.model else ""
        return self._post([prefix + text])[0]


def ollama_status(settings: Settings, client=None) -> dict:
    """Is Ollama running, and which of the configured models are pulled?"""
    import httpx

    try:
        r = (client or httpx.Client(timeout=3.0)).get(f"{settings.ollama_url.rstrip('/')}/api/tags")
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
    except Exception:
        return {"running": False, "embedding_model": False, "vision_model": False}

    def has(model: str) -> bool:
        return model in names or (":" not in model and f"{model}:latest" in names)

    return {"running": True, "embedding_model": has(settings.ollama_embedding_model),
            "vision_model": has(settings.ollama_vision_model)}


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings)
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(settings)
    if settings.embedding_provider == "local":
        return LocalHashEmbedder(settings.embedding_dim)
    raise RuntimeError(f"Unknown BBR_EMBEDDING_PROVIDER: {settings.embedding_provider}")
