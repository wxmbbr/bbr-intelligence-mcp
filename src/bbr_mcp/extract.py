"""Turn PDF, Word, Markdown and text files into cited passages.

Each passage keeps its page number (PDF pages, or ``<!-- PAGE: n -->`` markers
written by the BBR PDF converter into Markdown) and the nearest heading, so the
portal can cite "file, page, section".
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Iterator

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}

PAGE_MARKER = re.compile(r"^\s*<!--\s*(?:SOURCE_PDF_PAGE|SOURCE_PAGE|PAGE)\s*:\s*(\d+)\s*-->\s*$", re.I)
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")


@dataclass
class Passage:
    page: int  # 0 when unknown
    section: str
    text: str


def chunk_text(text: str, size: int = 1600, overlap: int = 240) -> list[str]:
    """Split text into chunks of at most ``size`` characters, ending at word boundaries."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind(" ", start + int(size * 0.7), end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _markdown_passages(text: str, size: int, overlap: int) -> Iterator[Passage]:
    page, section, block = 0, "", []

    def flush() -> Iterator[Passage]:
        body = "\n".join(block).strip()
        if not any(line.strip() and not HEADING.match(line) for line in block):
            return  # headings alone are not evidence
        for piece in chunk_text(body, size, overlap):
            yield Passage(page, section, piece)

    for line in text.splitlines():
        marker = PAGE_MARKER.match(line)
        if marker:
            yield from flush()
            block = []
            page = int(marker.group(1))
            continue
        heading = HEADING.match(line)
        if heading:
            yield from flush()
            block = []
            section = heading.group(2).strip()[:240]
        block.append(line)
    yield from flush()


def extract_passages(filename: str, data: bytes, size: int = 1600, overlap: int = 240) -> list[Passage]:
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Allowed types: PDF, DOCX, Markdown, TXT")
    if suffix in {".md", ".txt"}:
        text = data.decode("utf-8-sig", errors="replace")
        return list(_markdown_passages(text, size, overlap))
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [
            Passage(number, "", piece)
            for number, page in enumerate(reader.pages, 1)
            for piece in chunk_text(page.extract_text() or "", size, overlap)
        ]
    from docx import Document

    doc = Document(io.BytesIO(data))
    passages: list[Passage] = []
    section, block = "", []

    def flush() -> None:
        body = "\n".join(block).strip()
        passages.extend(Passage(0, section, p) for p in chunk_text(body, size, overlap) if body)

    for paragraph in doc.paragraphs:
        if not paragraph.text.strip():
            continue
        if (paragraph.style is not None and paragraph.style.name or "").lower().startswith("heading"):
            flush()
            block = []
            section = paragraph.text.strip()[:240]
        block.append(paragraph.text)
    flush()
    for table in doc.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        passages.extend(Passage(0, "Table", p) for p in chunk_text("\n".join(rows), size, overlap))
    return passages
