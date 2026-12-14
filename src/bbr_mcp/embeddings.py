"""Embedding providers.

* ``openai``: OpenAI or any OpenAI-compatible endpoint (set OPENAI_BASE_URL, e.g.
  a provider hosted in the EU, Switzerland or China).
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


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings)
    if settings.embedding_provider == "local":
        return LocalHashEmbedder(settings.embedding_dim)
    raise RuntimeError(f"Unknown BBR_EMBEDDING_PROVIDER: {settings.embedding_provider}")
