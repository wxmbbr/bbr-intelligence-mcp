"""Settings, read once from environment variables (12-factor, cloud-neutral)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass
class Settings:
    data_dir: Path = Path("./data")
    # Index back-end: "sqlite" (local, single file) or "postgres" (pgvector).
    index_backend: str = "sqlite"
    database_url: str = ""
    # Original files, the master copy: "local" folder or any S3-compatible bucket
    # (AWS S3, Huawei OBS, Swiss/EU providers such as Exoscale or Infomaniak).
    blob_backend: str = "local"
    s3_bucket: str = ""
    s3_endpoint_url: str = ""
    s3_region: str = ""
    s3_prefix: str = "bbr-documents/"
    # Optional explicit credentials (e.g. local MinIO); empty = the usual AWS chain (IAM role, env).
    s3_access_key: str = ""
    s3_secret_key: str = ""
    # Create the bucket on start when it is missing (local S3 stand-ins; in the cloud the
    # bucket is created with its policies by the infrastructure, so leave this off there).
    s3_create_bucket: bool = False
    # Embeddings: "openai" (or any OpenAI-compatible endpoint) or "local" (offline hashing, dev/tests only).
    embedding_provider: str = "local"
    embedding_model: str = "text-embedding-3-large"
    embedding_dim: int = 1536
    # Vision step for photos, drawings and PDF pages without text: auto (on when an
    # OpenAI key is set), on, or off.
    vision: str = "auto"
    vision_model: str = "gpt-6.2-sol"
    # PDF pages with fewer characters than this are treated as drawings or scans.
    vision_pdf_min_chars: int = 200
    vision_max_pages: int = 0  # 0 = no limit
    # Figures inside Word, PowerPoint and PDF pages are described in place (same switch).
    vision_figures: bool = True
    vision_max_figures: int = 0  # 0 = no limit
    vision_workers: int = 4  # figures described in parallel
    vision_min_figure_px: int = 150
    openai_api_key: str = ""
    openai_base_url: str = ""
    # Who describes pictures: "openai" (online) or "ollama" (a vision model on this computer).
    vision_provider: str = "openai"
    # Local models through Ollama (https://ollama.com), for the "local" collection and pictures.
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_embedding_model: str = "qwen3-embedding:8b"
    ollama_embedding_dim: int = 1536
    ollama_vision_model: str = "qwen3-vl:8b"
    # Where this deployment keeps data ("eu", "ch", "cn", ...). Recorded on every
    # document and returned with every result so callers know where data lives.
    data_region: str = "eu"
    # Hosts allowed to call the MCP endpoint (DNS-rebinding protection). Empty: localhost only.
    public_hosts: list[str] = field(default_factory=list)
    max_upload_mb: int = 50
    # Chunks in characters (about 4 per token): 2800/320 is about 700 tokens with ~11% overlap.
    chunk_size: int = 2800
    chunk_overlap: int = 320
    # Optional BBR PDF Converter folder (PyMuPDF4LLM / Docling / OCR); empty = pypdf.
    pdf_converter: str = ""
    pdf_converter_engine: str = "fast"
    # Large PDFs are processed in parts of this many pages (page numbers are kept).
    split_pages: int = 50
    # Network-wide documents (all member companies may read them) use this company slug.
    shared_company: str = "network"
    # Documents tagged hq_only_topic are served only to people of these companies (BBR HQ),
    # even when the document is shared with the whole network.
    hq_companies: list[str] = field(default_factory=lambda: ["bbr-vt-international"])
    hq_only_topic: str = "hq-only"

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.data_dir = Path(_env("BBR_DATA_DIR", "./data"))
        s.index_backend = _env("BBR_INDEX_BACKEND", "sqlite").lower()
        s.database_url = _env("DATABASE_URL")
        s.blob_backend = _env("BBR_BLOB_BACKEND", "local").lower()
        s.s3_bucket = _env("BBR_S3_BUCKET")
        s.s3_endpoint_url = _env("BBR_S3_ENDPOINT_URL")
        s.s3_region = _env("BBR_S3_REGION")
        s.s3_prefix = _env("BBR_S3_PREFIX", "bbr-documents/")
        s.s3_access_key = _env("BBR_S3_ACCESS_KEY_ID")
        s.s3_secret_key = _env("BBR_S3_SECRET_ACCESS_KEY")
        s.s3_create_bucket = _env("BBR_S3_CREATE_BUCKET").lower() in ("1", "true", "yes", "on")
        s.embedding_provider = _env("BBR_EMBEDDING_PROVIDER", "local").lower()
        s.embedding_model = _env("BBR_EMBEDDING_MODEL", "text-embedding-3-large")
        s.vision = _env("BBR_VISION", "auto").lower()
        s.vision_model = _env("BBR_VISION_MODEL", "gpt-6.2-sol")
        s.vision_pdf_min_chars = int(_env("BBR_VISION_PDF_MIN_CHARS", "200"))
        s.vision_max_pages = int(_env("BBR_VISION_MAX_PAGES", "0"))
        s.vision_figures = _env("BBR_VISION_FIGURES", "on").lower() not in ("off", "0", "false", "no")
        s.vision_max_figures = int(_env("BBR_VISION_MAX_FIGURES", "0"))
        s.vision_workers = max(1, min(16, int(_env("BBR_VISION_WORKERS", "4"))))
        s.vision_min_figure_px = int(_env("BBR_VISION_MIN_FIGURE_PX", "150"))
        default_dim = "1536" if s.embedding_provider == "openai" else "384"
        s.embedding_dim = int(_env("BBR_EMBEDDING_DIM", default_dim))
        s.openai_api_key = _env("OPENAI_API_KEY")
        s.openai_base_url = _env("OPENAI_BASE_URL")
        s.vision_provider = _env("BBR_VISION_PROVIDER", "openai").lower()
        s.ollama_url = _env("BBR_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        s.ollama_embedding_model = _env("BBR_OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:8b")
        s.ollama_embedding_dim = int(_env("BBR_OLLAMA_EMBEDDING_DIM", "1536"))
        s.ollama_vision_model = _env("BBR_OLLAMA_VISION_MODEL", "qwen3-vl:8b")
        if s.embedding_provider == "ollama":
            s.embedding_model = s.ollama_embedding_model
            s.embedding_dim = s.ollama_embedding_dim
        s.data_region = _env("BBR_DATA_REGION", "eu").lower()
        s.public_hosts = _csv(_env("BBR_PUBLIC_HOSTS"))
        s.hq_companies = [c.lower() for c in _csv(_env("BBR_HQ_COMPANIES"))] or s.hq_companies
        if _env("RENDER_EXTERNAL_HOSTNAME"):
            s.public_hosts.append(_env("RENDER_EXTERNAL_HOSTNAME"))
        s.max_upload_mb = int(_env("BBR_MAX_UPLOAD_MB", "50"))
        s.chunk_size = max(400, min(5000, int(_env("BBR_CHUNK_SIZE", "2800"))))
        s.chunk_overlap = max(0, min(s.chunk_size // 3, int(_env("BBR_CHUNK_OVERLAP", "320"))))
        s.pdf_converter = _env("BBR_PDF_CONVERTER")
        s.pdf_converter_engine = _env("BBR_PDF_CONVERTER_ENGINE", "fast").lower()
        s.split_pages = max(5, int(_env("BBR_SPLIT_PAGES", "50")))
        return s
