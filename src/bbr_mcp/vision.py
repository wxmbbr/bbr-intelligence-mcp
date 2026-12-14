"""Optional vision step: photos, engineering drawings and scanned PDFs -> Markdown text.

OpenAI has no image embedding model, so a vision-capable GPT model writes a
structured description (title block, part numbers, dimensions, notes), and that
text is chunked and embedded like any other document.

Descriptions are cached by file hash in ``BBR_DATA_DIR/descriptions`` so a
re-index (for example after changing the embedding model) does not pay for the
vision call again. Turned on by setting ``BBR_VISION_MODEL``.
"""

from __future__ import annotations

import base64
import hashlib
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
        self.cache = Path(settings.data_dir) / "descriptions"

    def __call__(self, filename: str, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        cached = self.cache / f"{sha}.md"
        if cached.exists():
            return cached.read_text("utf-8")
        suffix = "." + filename.rsplit(".", 1)[-1].lower()
        url = f"data:{MIME.get(suffix, 'application/octet-stream')};base64,{base64.b64encode(data).decode()}"
        if suffix == ".pdf":
            part = {"type": "input_file", "filename": filename.rsplit("/", 1)[-1], "file_data": url}
        else:
            part = {"type": "input_image", "image_url": url}
        response = self.client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": [{"type": "input_text", "text": PROMPT}, part]}],
        )
        text = (response.output_text or "").strip()
        if not text:
            raise ValueError("The vision model returned no description")
        text = f"<!-- Described by {self.model} from {filename} -->\n{text}\n"
        self.cache.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, "utf-8")
        return text


def make_describer(settings: Settings):
    return OpenAIDescriber(settings) if settings.vision_model else None
