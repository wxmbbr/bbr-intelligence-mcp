"""Optional vision step: photos, engineering drawings and scanned PDFs -> Markdown text.

OpenAI has no image embedding model, so a vision-capable GPT model writes a
structured description (title block, part numbers, dimensions, notes), and that
text is chunked and embedded like any other document.

Descriptions are cached by file hash in ``BBR_DATA_DIR/descriptions`` so a
re-index (for example after changing the embedding model) does not pay for the
vision call again.

On by default when the embeddings run on OpenAI (``BBR_VISION=auto``); every picture
and every PDF page without a text layer is then described. ``BBR_VISION=off`` turns it
off; ``BBR_VISION_MODEL`` picks the model (default ``gpt-6.2-sol``).

``OllamaDescriber`` does the same with a vision model on this computer (default
``qwen3-vl:8b``): free and private, slower, and weaker at reading small print.
Its descriptions are cached separately, so the two never get mixed up.
"""

from __future__ import annotations

import base64
import hashlib
import re
import threading
from pathlib import Path

from .config import Settings

PROMPT = """You are indexing a BBR engineering document (post-tensioning, stay cables,
bearings, construction methods) for a search engine. Describe this file in Markdown so
an engineer can find it by searching text. Include, when present:

# <drawing or photo title>
- Title block: drawing number, revision, date, project, client, scale, author
- Product names and codes exactly as written (for example "CMI-BT 0.6-15")
- Part numbers, dimensions, materials, loads and units
- Notes, warnings and tables, transcribed word for word
- For a photo: what is shown, the construction stage, visible labels

Transcribe text exactly; do not guess values you cannot read. Write "(illegible)" instead."""

# US$ per 1M tokens (input, output) for the cost estimate; check current prices.
VISION_PRICES = {"gpt-6.2-sol": (2.0, 10.0), "gpt-6.1-sol": (2.0, 10.0), "gpt-6.1-terra": (0.5, 2.5),
                 "gpt-6.2-astra": (8.0, 40.0)}
# A typical drawing or photo: about 1,500 input tokens (image + prompt), 600 output tokens.
TYPICAL_TOKENS = (1500, 600)


def estimate_cost(model: str, items: int) -> float | None:
    if model.startswith("ollama:"):
        return 0.0
    price = VISION_PRICES.get(model)
    if price is None:
        return None
    return items * (TYPICAL_TOKENS[0] * price[0] + TYPICAL_TOKENS[1] * price[1]) / 1e6


FIGURE_PROMPT = """You are indexing a figure from a BBR engineering document (post-tensioning,
stay cables, bearings, construction) for a search engine. The text around the figure is:

{context}

Describe the figure in one compact paragraph (at most 120 words) so an engineer can find it
by searching text: start with what kind of figure it is and its subject, then labels,
product codes (exactly as written, e.g. "CMI-BT 0.6-15"), dimensions, values, units and
any visible text. Do not repeat the surrounding text. Do not guess values you cannot read.
If the image is purely decorative (a logo, icon, divider or background), answer only: DECORATIVE"""


def sniff_mime(data: bytes) -> str | None:
    if data.startswith(b"%PDF"):
        return "application/pdf"
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return None


MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
        ".pdf": "application/pdf"}


class OpenAIDescriber:
    def __init__(self, settings: Settings, client=None):
        if client is None:
            from openai import OpenAI

            if not settings.openai_api_key:
                raise RuntimeError("The vision step needs OPENAI_API_KEY")
            kwargs = {"api_key": settings.openai_api_key, "timeout": 180.0}
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            client = OpenAI(**kwargs)
        self.client = client
        self.model = settings.vision_model
        self.label = self.model
        self.cache = Path(settings.data_dir) / "descriptions"
        self.enabled = True  # the manager page can switch this off while running
        self.calls = self.input_tokens = self.output_tokens = 0
        self.lock = threading.Lock()

    def cached(self, cache_key: str) -> bool:
        return (self.cache / f"{cache_key}.md").exists()

    def cost_so_far(self) -> float | None:
        price = VISION_PRICES.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6

    def __call__(self, filename: str, data: bytes, cache_key: str | None = None,
                 context: str | None = None) -> str:
        """Markdown description of an image or PDF page. With ``context`` (the text around
        a figure inside a document) a short figure description is written instead."""
        sha = cache_key or hashlib.sha256(data).hexdigest()
        cached = self.cache / f"{sha}.md"
        if cached.exists():
            return cached.read_text("utf-8")
        if not self.enabled:
            raise ValueError("Picture description is switched off")
        suffix = "." + filename.rsplit(".", 1)[-1].lower()
        mime = sniff_mime(data) or MIME.get(suffix, "application/octet-stream")
        prompt = FIGURE_PROMPT.format(context=(context or "(none)")[:1500]) if context is not None else PROMPT
        text, used_in, used_out = self._describe(filename, data, mime, prompt)
        with self.lock:
            self.calls += 1
            self.input_tokens += used_in
            self.output_tokens += used_out
        text = (text or "").strip()
        if not text:
            raise ValueError("The vision model returned no description")
        if context is None:
            text = f"<!-- Described by {self.label} from {filename} -->\n{text}\n"
        self.cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, "utf-8")
        return text

    def _describe(self, filename: str, data: bytes, mime: str, prompt: str) -> tuple[str, int, int]:
        url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        if mime == "application/pdf":
            name = re.sub(r"[^\w.-]+", "_", filename.rsplit("/", 1)[-1].split(" (page")[0]) or "page.pdf"
            part = {"type": "input_file", "filename": name, "file_data": url}
        else:
            part = {"type": "input_image", "image_url": url}
        response = self.client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}, part]}],
        )
        usage = getattr(response, "usage", None)
        return (response.output_text or "",
                int(getattr(usage, "input_tokens", 0) or TYPICAL_TOKENS[0]),
                int(getattr(usage, "output_tokens", 0) or TYPICAL_TOKENS[1]))


def pdf_page_png(data: bytes, scale: float = 2.0) -> bytes:
    """First page of a (one-page) PDF as PNG, for vision models that only take images."""
    import io

    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        page = pdf[0]
        width, height = page.get_size()
        scale = min(scale, 2400 / max(width, height, 1))  # keep the long side near 2400 px
        image = page.render(scale=scale).to_pil()
        out = io.BytesIO()
        image.save(out, format="PNG")
        return out.getvalue()
    finally:
        pdf.close()


class OllamaDescriber(OpenAIDescriber):
    """Pictures described by a local vision model through Ollama's /api/chat."""

    def __init__(self, settings: Settings, client=None):
        import httpx

        self.client = client or httpx.Client(timeout=900.0)
        self.url = settings.ollama_url.rstrip("/")
        self.model = settings.ollama_vision_model
        self.label = f"ollama:{self.model}"
        self.cache = Path(settings.data_dir) / "descriptions" / ("ollama-" + re.sub(r"[^\w.-]+", "_", self.model))
        self.enabled = True
        self.calls = self.input_tokens = self.output_tokens = 0
        self.lock = threading.Lock()

    def cost_so_far(self) -> float | None:
        return 0.0

    def _describe(self, filename: str, data: bytes, mime: str, prompt: str) -> tuple[str, int, int]:
        import httpx

        if mime == "application/pdf":
            data = pdf_page_png(data)
        elif mime in ("image/webp", "image/gif"):
            import io

            from PIL import Image

            out = io.BytesIO()
            Image.open(io.BytesIO(data)).convert("RGB").save(out, format="PNG")
            data = out.getvalue()
        body = {"model": self.model, "stream": False, "options": {"temperature": 0},
                "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(data).decode()]}]}
        try:
            r = self.client.post(f"{self.url}/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Ollama is not running at {self.url} (needed for local picture description)") from exc
        if r.status_code == 404:
            raise RuntimeError(f"The model {self.model} is not in Ollama yet: run `ollama pull {self.model}`")
        r.raise_for_status()
        result = r.json()
        text = re.sub(r"<think>.*?</think>", "", (result.get("message") or {}).get("content", ""), flags=re.S)
        return text, int(result.get("prompt_eval_count") or 0), int(result.get("eval_count") or 0)


def make_describer(settings: Settings, provider: str | None = None):
    """The vision step, or None when it is off (or online without an OpenAI key)."""
    if settings.vision == "off":
        return None
    provider = provider or settings.vision_provider
    if provider == "ollama":
        return OllamaDescriber(settings)
    if not settings.vision_model:
        return None
    if settings.vision == "auto" and not settings.openai_api_key:
        return None
    return OpenAIDescriber(settings)
