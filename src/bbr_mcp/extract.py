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

# A describer turns an image or a PDF page into Markdown:
# (filename, data, cache_key) -> text. See vision.py.
Describer = Callable[..., str]

PDF_MIN_CHARS = 200  # a PDF page with less text than this is treated as a drawing or scan
PDF_MAX_VISION_PAGES = 40


def _single_page_pdf(reader, index: int) -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_page(reader.pages[index])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def pdf_vision_pages(data: bytes, min_chars: int = PDF_MIN_CHARS) -> list[int]:
    """1-based numbers of PDF pages with (almost) no text: drawings, photos, scans."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return [n for n, page in enumerate(reader.pages, 1) if len((page.extract_text() or "").strip()) < min_chars]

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


def _pdf_passages(filename: str, data: bytes, size: int, overlap: int, describe: Describer | None,
                  min_chars: int, max_vision_pages: int) -> list[Passage]:
    """Text pages are read directly. With ``describe``, pages with (almost) no text --
    drawings, photos, scans -- are described by the vision model, page by page."""
    import hashlib

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    sha = hashlib.sha256(data).hexdigest()
    passages: list[Passage] = []
    described = 0
    for number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""
        if describe is not None and len(text.strip()) < min_chars and described < max_vision_pages:
            described += 1
            page_pdf = _single_page_pdf(reader, number - 1)
            name = f"{filename} (page {number})"
            description = describe(name, page_pdf, f"{sha}-p{number}")
            body = (text.strip() + "\n\n" if text.strip() else "") + description
            passages.extend(Passage(number, p.section, p.text) for p in _markdown_passages(body, size, overlap))
            continue
        passages.extend(Passage(number, "", piece) for piece in chunk_text(text, size, overlap))
    return passages


def extract_passages(filename: str, data: bytes, size: int = 1600, overlap: int = 240,
                     describe: Describer | None = None, min_chars: int = PDF_MIN_CHARS,
                     max_vision_pages: int = PDF_MAX_VISION_PAGES) -> list[Passage]:
    """Passages for one file. ``describe`` (optional) handles pictures, and PDF pages that
    have no text layer."""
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
        return _pdf_passages(filename, data, size, overlap, describe, min_chars, max_vision_pages)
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
