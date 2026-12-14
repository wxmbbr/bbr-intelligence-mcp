"""Turn PDF, Word, PowerPoint, Markdown and text files (and, optionally, photos and
drawings) into cited passages.

Each passage keeps its page number (PDF pages, or ``<!-- PAGE: n -->`` markers
written by the BBR PDF converter into Markdown) and the nearest heading, so the
portal can cite "file, page, section".
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
import zipfile
from typing import Callable, Iterator
from xml.etree import ElementTree

TEXT_EXTENSIONS = {".pdf", ".docx", ".pptx", ".md", ".txt"}
# Photos and drawings have no text: a vision model describes them first (optional).
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_EXTENSIONS
ALLOWED_TYPES_TEXT = "PDF, DOCX, PPTX, Markdown, TXT, PNG/JPG/WEBP"

# A describer turns an image or a text-less PDF into Markdown: (filename, data) -> text.
Describer = Callable[[str, bytes], str]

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


A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
SLIDE_NAME = re.compile(r"^ppt/(slides|notesSlides)/(?:slide|notesSlide)(\d+)\.xml$")


def _pptx_passages(data: bytes, size: int, overlap: int) -> list[Passage]:
    """One block per slide (slide text plus speaker notes); the slide number is the page."""
    slides: dict[int, list[str]] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            match = SLIDE_NAME.match(name)
            if not match:
                continue
            root = ElementTree.fromstring(archive.read(name))
            paragraphs = []
            for para in root.iter(f"{A_NS}p"):
                line = "".join(t.text or "" for t in para.iter(f"{A_NS}t")).strip()
                if line and not line.isdigit():  # skip slide-number placeholders
                    paragraphs.append(line)
            if paragraphs:
                prefix = ["Notes:"] if match.group(1) == "notesSlides" else []
                slides.setdefault(int(match.group(2)), []).extend(prefix + paragraphs)
    passages = []
    for number in sorted(slides):
        lines = slides[number]
        title = lines[0][:240] if lines[0] != "Notes:" else ""
        passages.extend(Passage(number, title, piece) for piece in chunk_text("\n".join(lines), size, overlap))
    return passages


def is_image(filename: str) -> bool:
    return ("." + filename.rsplit(".", 1)[-1].lower()) in IMAGE_EXTENSIONS


def extract_passages(filename: str, data: bytes, size: int = 1600, overlap: int = 240,
                     describe: Describer | None = None) -> list[Passage]:
    """Passages for one file. ``describe`` (optional) handles images and PDFs without text."""
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Allowed types: {ALLOWED_TYPES_TEXT}")
    if suffix in IMAGE_EXTENSIONS:
        if describe is None:
            raise ValueError("Photos and drawings need the vision step (set BBR_VISION_MODEL)")
        return list(_markdown_passages(describe(filename, data), size, overlap))
    if suffix in {".md", ".txt"}:
        text = data.decode("utf-8-sig", errors="replace")
        return list(_markdown_passages(text, size, overlap))
    if suffix == ".pptx":
        return _pptx_passages(data, size, overlap)
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        passages = [
            Passage(number, "", piece)
            for number, page in enumerate(reader.pages, 1)
            for piece in chunk_text(page.extract_text() or "", size, overlap)
        ]
        if not passages and describe is not None:
            # A scanned page or an engineering drawing: let the vision model read it.
            return list(_markdown_passages(describe(filename, data), size, overlap))
        return passages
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
