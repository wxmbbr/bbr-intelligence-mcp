"""Turn PDF, Word, PowerPoint, Markdown and text files (and photos and drawings) into
cited passages.

Chunking is structure-aware (see ``pack_blocks``):

* a passage never crosses a heading, a PDF page or a slide, so every passage keeps its
  page / slide number and nearest heading ("file, page, section" citations);
* inside a section, paragraphs are packed up to ``size`` characters (about 4 per token)
  with ``overlap`` characters carried over to the next passage;
* tables are kept whole; a table too big for one passage is split between rows and the
  header row is repeated in every part;
* one PowerPoint slide (with its speaker notes) is one passage whenever it fits.

Word and PowerPoint are read natively (headings, tables and notes come through cleanly).
PDFs are read with pypdf, or with the BBR PDF Converter (``pdf_markdown``) when it is
set up; pages with almost no text (drawings, scans) go to the vision step.

Figures inside documents (images in Word, PowerPoint and on PDF pages that have text)
are described by the vision model with the surrounding text as context, and the
description is inserted where the figure is, as ``[Figure: ...]``. It is then chunked
with its neighbouring text and keeps its page or slide number. Small images (icons),
images repeated on 3+ pages (logos) and repeats of the same image are skipped. There is
no limit on the number of figures unless ``max_figures`` is set.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from collections import Counter
from typing import Callable, Iterator
from xml.etree import ElementTree

TEXT_EXTENSIONS = {".pdf", ".docx", ".pptx", ".md", ".txt"}
# Photos and drawings have no text: a vision model describes them first.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | IMAGE_EXTENSIONS
ALLOWED_TYPES_TEXT = "PDF, DOCX, PPTX, Markdown, TXT, PNG/JPG/WEBP"

# A describer turns an image or a PDF page into Markdown: (filename, data, cache_key) -> text.
Describer = Callable[..., str]
# A PDF-to-Markdown converter: (filename, pdf bytes, cache_key) -> Markdown with
# <!-- SOURCE_PDF_PAGE: n --> markers (n counted from 1 within the bytes given).
PdfMarkdown = Callable[[str, bytes, str], str]

PDF_MIN_CHARS = 200  # a PDF page with less text than this is treated as a drawing or scan
PDF_MAX_VISION_PAGES = 0  # 0 = no limit
SPLIT_PAGES = 50     # large PDFs are processed in parts of this many pages

PAGE_MARKER = re.compile(r"^\s*<!--\s*(?:SOURCE_PDF_PAGE|SOURCE_PAGE|PAGE)\s*:\s*(\d+)\s*-->\s*$", re.I)
DOCLING_BREAK = re.compile(r"^\s*<!--\s*DOCLING_PAGE_BREAK\s*-->\s*$", re.I)
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}")
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)


@dataclass
class Passage:
    page: int  # page or slide number; 0 when unknown
    section: str
    text: str


@dataclass
class ExtractOptions:
    size: int = 1600
    overlap: int = 240
    describe: Describer | None = None
    pdf_markdown: PdfMarkdown | None = None
    min_chars: int = PDF_MIN_CHARS
    max_vision_pages: int = PDF_MAX_VISION_PAGES
    split_pages: int = SPLIT_PAGES
    progress: Callable[[str], None] = field(default=lambda message: None)
    # figures inside documents
    figures: bool = True
    max_figures: int = 0  # 0 = no limit
    min_figure_px: int = 150
    plan_figures: bool = False  # preview: count figures that would be described, call nothing
    planned_figures: list = field(default_factory=list)


# ---------------------------------------------------------------------------- figures
VISION_MIMES = ("image/png", "image/jpeg", "image/webp", "image/gif")
DECORATIVE_REPEATS = 3  # an image on this many pages/slides is a logo or background


class Figures:
    """Describes the figures of one document, at most once per image."""

    def __init__(self, filename: str, opts: ExtractOptions, all_images: list[bytes]):
        self.filename = filename
        self.opts = opts
        self.repeats = Counter(hashlib.sha256(d).hexdigest() for d in all_images)
        self.seen: set[str] = set()
        self.count = 0
        self.active = opts.figures and (opts.describe is not None or opts.plan_figures)

    def usable(self, data: bytes) -> bytes | None:
        """The image as PNG/JPEG/WEBP/GIF bytes, or None when it is too small or unreadable."""
        try:
            from PIL import Image

            image = Image.open(io.BytesIO(data))
            if min(image.size) < self.opts.min_figure_px:
                return None
            if Image.MIME.get(image.format or "") in VISION_MIMES:
                return data
            out = io.BytesIO()  # TIFF, BMP and other formats -> PNG
            image.convert("RGB").save(out, "PNG")
            return out.getvalue()
        except Exception:
            return None  # e.g. EMF/WMF vector images

    def block(self, data: bytes, where: str, context: str) -> str:
        """``[Figure: ...]`` text to insert, or "" when the image is skipped."""
        if not self.active or (self.opts.max_figures and self.count >= self.opts.max_figures):
            return ""
        sha = hashlib.sha256(data).hexdigest()
        if sha in self.seen or self.repeats[sha] >= DECORATIVE_REPEATS:
            return ""
        image = self.usable(data)
        if image is None:
            return ""
        self.seen.add(sha)
        self.count += 1
        if self.opts.describe is None:  # planning only
            self.opts.planned_figures.append(where)
            return ""
        self.opts.progress(f"describing figure {self.count} ({where})")
        text = self.opts.describe(f"{self.filename} ({where})", image, f"fig-{sha}", context=context.strip()[-1200:])
        text = " ".join(line.strip().lstrip("#").strip() for line in text.splitlines() if line.strip())
        if not text or text.upper().startswith("DECORATIVE"):
            return ""
        return f"\n[Figure: {text}]\n"


# ---------------------------------------------------------------------------- chunking
def chunk_text(text: str, size: int = 1600, overlap: int = 240) -> list[str]:
    """Split plain text into chunks of at most ``size`` characters at word boundaries."""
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


def split_blocks(text: str) -> list[tuple[str, str]]:
    """Paragraphs and whole tables, in order: [("para"|"table", text)]."""
    blocks: list[tuple[str, str]] = []
    para: list[str] = []
    table: list[str] = []

    def flush_para():
        if para and "\n".join(para).strip():
            blocks.append(("para", "\n".join(para).strip()))
        para.clear()

    def flush_table():
        if table:
            blocks.append(("table", "\n".join(table)))
        table.clear()

    for line in text.splitlines():
        if TABLE_LINE.match(line):
            flush_para()
            table.append(line.rstrip())
            continue
        flush_table()
        if line.strip():
            para.append(line.rstrip())
        else:
            flush_para()
    flush_para()
    flush_table()
    return blocks


def _split_table(table: str, size: int) -> list[str]:
    rows = table.splitlines()
    header = rows[:2] if len(rows) > 1 and TABLE_RULE.match(rows[1]) else rows[:1]
    body = rows[len(header):]
    parts, current = [], list(header)
    for row in body:
        if len("\n".join(current + [row])) > size and len(current) > len(header):
            parts.append("\n".join(current))
            current = list(header)
        current.append(row[:size])
    if len(current) > len(header) or not parts:
        parts.append("\n".join(current))
    return parts


def pack_blocks(text: str, size: int = 1600, overlap: int = 240) -> list[str]:
    """Structure-aware chunks: whole paragraphs and whole tables, up to ``size`` characters,
    carrying about ``overlap`` characters of the previous paragraph(s) into the next chunk."""
    units: list[tuple[str, str]] = []
    for kind, block in split_blocks(text):
        if kind == "table":
            units.extend(("table", t) for t in (_split_table(block, size) if len(block) > size else [block]))
        elif len(block) > size:
            units.extend(("para", c) for c in chunk_text(block, size, overlap))
        else:
            units.append(("para", block))
    chunks: list[str] = []
    current: list[tuple[str, str]] = []

    def length(items):
        return sum(len(t) + 2 for _, t in items)

    for unit in units:
        if current and length(current) + len(unit[1]) > size:
            chunks.append("\n\n".join(t for _, t in current))
            carry: list[tuple[str, str]] = []
            for kind, piece in reversed(current):  # overlap: trailing paragraphs, never tables
                if kind == "table" or length(carry) + len(piece) > overlap:
                    break
                carry.insert(0, (kind, piece))
            if not carry and current[-1][0] == "para" and overlap:
                tail = current[-1][1][-overlap:]
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                carry = [("para", tail)] if tail and len(tail) + len(unit[1]) <= size else []
            current = carry if length(carry) + len(unit[1]) <= size else []
        current.append(unit)
    if current:
        chunks.append("\n\n".join(t for _, t in current))
    return [c.strip() for c in chunks if c.strip()]


def _markdown_passages(text: str, size: int, overlap: int, page_offset: int = 0) -> Iterator[Passage]:
    """Sections split at headings and page markers; chunks packed inside each section."""
    text = FRONT_MATTER.sub("", text.lstrip("﻿"), count=1)
    page, section, block = 0, "", []
    docling_pages = 1 if any(DOCLING_BREAK.match(line) for line in text.splitlines()) else 0
    if docling_pages:
        page = 1 + page_offset

    def flush() -> Iterator[Passage]:
        body = "\n".join(block).strip()
        if not any(line.strip() and not HEADING.match(line) for line in block):
            return  # headings alone are not evidence
        for piece in pack_blocks(body, size, overlap):
            yield Passage(page, section, piece)

    for line in text.splitlines():
        marker = PAGE_MARKER.match(line)
        if marker or DOCLING_BREAK.match(line):
            yield from flush()
            block = []
            page = int(marker.group(1)) + page_offset if marker else page + 1
            continue
        heading = HEADING.match(line)
        if heading:
            yield from flush()
            block = []
            section = heading.group(2).strip().strip("*_ ")[:240]
        block.append(line)
    yield from flush()


# ---------------------------------------------------------------------------- PowerPoint
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
SLIDE_NAME = re.compile(r"^ppt/(slides|notesSlides)/(?:slide|notesSlide)(\d+)\.xml$")


def _cell_text(cell) -> str:
    return " ".join("".join(t.text or "" for t in p.iter(f"{A_NS}t")).strip()
                    for p in cell.iter(f"{A_NS}p")).strip().replace("|", "/")


R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _slide_lines(element, lines: list[str], on_image=None) -> None:
    """Text of a slide in reading order; tables become Markdown tables; ``on_image(rId,
    lines)`` is called where a picture sits."""
    for child in element:
        if child.tag == f"{A_NS}blip" and on_image is not None and child.get(R_EMBED):
            on_image(child.get(R_EMBED), lines)
            continue
        if child.tag == f"{A_NS}tbl":
            rows = [[_cell_text(c) for c in tr.iter(f"{A_NS}tc")] for tr in child.iter(f"{A_NS}tr")]
            rows = [r for r in rows if any(r)]
            if rows:
                lines.append("")
                lines.append("| " + " | ".join(rows[0]) + " |")
                lines.append("|" + "---|" * len(rows[0]))
                lines.extend("| " + " | ".join(r) + " |" for r in rows[1:])
                lines.append("")
        elif child.tag == f"{A_NS}p":
            line = "".join(t.text or "" for t in child.iter(f"{A_NS}t")).strip()
            if line and not line.isdigit():  # skip slide-number placeholders
                lines.append(line)
        else:
            _slide_lines(child, lines, on_image)


def _media_for(archive: zipfile.ZipFile, part: str) -> dict[str, str]:
    """rId -> media path inside the package, from a part's .rels file."""
    folder, name = part.rsplit("/", 1)
    rels = f"{folder}/_rels/{name}.rels"
    if rels not in archive.namelist():
        return {}
    out = {}
    for rel in ElementTree.fromstring(archive.read(rels)).iter(f"{REL_NS}Relationship"):
        target = rel.get("Target", "")
        if rel.get("TargetMode") == "External" or not target:
            continue
        parts = folder.split("/")
        for piece in target.split("/"):
            if piece == "..":
                parts.pop()
            elif piece and piece != ".":
                parts.append(piece)
        out[rel.get("Id")] = "/".join(parts)
    return out


def _pptx_passages(data: bytes, opts: ExtractOptions, filename: str = "slides.pptx") -> list[Passage]:
    """One passage per slide (slide text, tables, figures and speaker notes) whenever it
    fits; the slide number is the page."""
    size, overlap = opts.size, opts.overlap
    slides: dict[int, dict[str, list[str]]] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [n for n in archive.namelist() if SLIDE_NAME.match(n)]
        slide_media = {n: _media_for(archive, n) for n in names if "/slides/" in n}
        all_images = [archive.read(m) for media in slide_media.values() for m in set(media.values())
                      if m in archive.namelist() and not m.endswith(".xml")]
        figures = Figures(filename, opts, all_images)
        for name in names:
            match = SLIDE_NAME.match(name)
            number = int(match.group(2))
            media = slide_media.get(name, {})

            def on_image(rid, lines, number=number, media=media):
                target = media.get(rid)
                if target and target in archive.namelist():
                    context = "\n".join(lines[-8:])
                    block = figures.block(archive.read(target), f"slide {number}", context)
                    if block:
                        lines.append(block)

            lines: list[str] = []
            _slide_lines(ElementTree.fromstring(archive.read(name)), lines,
                         on_image if match.group(1) == "slides" else None)
            if any(line.strip() for line in lines):
                slides.setdefault(number, {})[match.group(1)] = lines
    passages = []
    for number in sorted(slides):
        body = slides[number].get("slides", [])
        notes = slides[number].get("notesSlides", [])
        title = next((line for line in body if line.strip() and not line.lstrip().startswith("[Figure")), "")[:240]
        text = "\n".join(body) + ("\n\nSpeaker notes:\n" + "\n".join(notes) if notes else "")
        passages.extend(Passage(number, title, piece) for piece in pack_blocks(text, size, overlap))
    return passages


# ---------------------------------------------------------------------------- Word
def docx_markdown(data: bytes, opts: ExtractOptions | None = None, filename: str = "document.docx") -> str:
    """Word document as Markdown in reading order: headings, paragraphs, tables, and
    (with a describer) figure descriptions where the images are."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(data))
    out: list[str] = []
    figures = None
    if opts is not None:
        related = doc.part.related_parts
        images = []
        for blip in doc.element.body.iter(f"{A_NS}blip"):
            part = related.get(blip.get(R_EMBED) or "")
            if part is not None and hasattr(part, "blob"):
                images.append(part.blob)
        figures = Figures(filename, opts, images)
    heading = ""
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if figures is not None:
                for blip in child.iter(f"{A_NS}blip"):
                    part = doc.part.related_parts.get(blip.get(R_EMBED) or "")
                    if part is not None and hasattr(part, "blob"):
                        context = "\n".join(([heading] if heading else []) + out[-3:] + [text])
                        near = text or next((o.strip().lstrip("#").strip() for o in reversed(out)
                                             if o.strip() and not o.lstrip().startswith("[Figure")), heading)
                        block = figures.block(part.blob, f"figure near '{near[:40]}'", context)
                        if block:
                            out.append((text + "\n") if text else "")
                            out.append(block)
                            text = ""
            if not text:
                continue
            style = (para.style.name if para.style is not None else "").lower()
            level = re.search(r"heading\s*(\d)", style)
            if level or style == "title":
                heading = text
                out.append(f"\n{'#' * (int(level.group(1)) if level else 1)} {text}\n")
            else:
                out.append(text + "\n")
        elif tag == "tbl":
            rows = []
            for row in Table(child, doc).rows:
                cells, seen = [], set()
                for cell in row.cells:  # merged cells repeat: keep each once
                    if id(cell._tc) in seen:
                        continue
                    seen.add(id(cell._tc))
                    cells.append(cell.text.strip().replace("\n", " ").replace("|", "/"))
                if any(cells):
                    rows.append(cells)
            if rows:
                out.append("")
                out.append("| " + " | ".join(rows[0]) + " |")
                out.append("|" + "---|" * len(rows[0]))
                out.extend("| " + " | ".join(r) + " |" for r in rows[1:])
                out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------- PDF
def _pdf_part(reader, start: int, end: int) -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    for index in range(start, end):
        writer.add_page(reader.pages[index])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _pages_from_markdown(markdown: str, offset: int) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    page = offset + 1
    markdown = FRONT_MATTER.sub("", markdown, count=1)
    for line in markdown.splitlines():
        marker = PAGE_MARKER.match(line)
        if marker:
            page = int(marker.group(1)) + offset
            continue
        if DOCLING_BREAK.match(line):
            page += 1
            continue
        pages.setdefault(page, []).append(line)
    return {n: "\n".join(lines).strip() for n, lines in pages.items()}


def pdf_page_texts(filename: str, data: bytes, opts: ExtractOptions) -> dict[int, str]:
    """Text of every page (1-based). Large PDFs are processed in parts of
    ``opts.split_pages`` pages; page numbers always refer to the original file."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    total = len(reader.pages)
    texts = {n: "" for n in range(1, total + 1)}
    if opts.pdf_markdown is None:
        for n, page in enumerate(reader.pages, 1):
            texts[n] = page.extract_text() or ""
        return texts
    sha = hashlib.sha256(data).hexdigest()
    step = max(1, opts.split_pages)
    parts = range(0, total, step)
    for index, start in enumerate(parts, 1):
        end = min(total, start + step)
        if len(parts) > 1:
            opts.progress(f"part {index} of {len(parts)} (pages {start + 1}-{end})")
        part = data if len(parts) == 1 else _pdf_part(reader, start, end)
        try:
            markdown = opts.pdf_markdown(filename, part, f"{sha}-{start + 1}-{end}")
            for n, text in _pages_from_markdown(markdown, start).items():
                if start < n <= end:
                    texts[n] = text
        except Exception:  # converter refused (e.g. drawings only): fall back to pypdf
            for n in range(start + 1, end + 1):
                texts[n] = reader.pages[n - 1].extract_text() or ""
    return texts


def pdf_vision_pages(texts: dict[int, str], opts: ExtractOptions) -> list[int]:
    """Pages with (almost) no text -- drawings, photos, scans -- up to the per-file limit."""
    low = [n for n in sorted(texts) if len(re.sub(r"<!--.*?-->|\s", "", texts[n])) < opts.min_chars]
    return low[: opts.max_vision_pages] if opts.max_vision_pages else low


def _pdf_figures(filename: str, data: bytes, texts: dict[int, str], skip: set[int], opts: ExtractOptions) -> None:
    """Describe figures on pages that have text; append them to that page's text."""
    if not opts.figures or (opts.describe is None and not opts.plan_figures):
        return
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    per_page: dict[int, list[bytes]] = {}
    for n, page in enumerate(reader.pages, 1):
        if n in skip:
            continue
        try:
            per_page[n] = [image.data for image in page.images]
        except Exception:
            per_page[n] = []
    figures = Figures(filename, opts, [d for images in per_page.values() for d in images])
    for n, images in per_page.items():
        for index, image in enumerate(images, 1):
            block = figures.block(image, f"page {n}, figure {index}", texts.get(n, "")[:1500])
            if block:
                texts[n] = texts.get(n, "").rstrip() + "\n" + block


def _pdf_passages(filename: str, data: bytes, opts: ExtractOptions) -> list[Passage]:
    texts = pdf_page_texts(filename, data, opts)
    whole_pages = set(pdf_vision_pages(texts, opts)) if opts.describe is not None or opts.plan_figures else set()
    _pdf_figures(filename, data, texts, whole_pages, opts)
    if opts.describe is not None:
        from pypdf import PdfReader

        reader = None
        sha = hashlib.sha256(data).hexdigest()
        for n in pdf_vision_pages(texts, opts):
            reader = reader or PdfReader(io.BytesIO(data))
            opts.progress(f"describing page {n}")
            description = opts.describe(f"{filename} (page {n})", _pdf_part(reader, n - 1, n), f"{sha}-p{n}")
            texts[n] = (texts[n].strip() + "\n\n" if texts[n].strip() else "") + description
    markdown = "\n".join(f"<!-- PAGE: {n} -->\n{texts[n]}" for n in sorted(texts))
    return list(_markdown_passages(markdown, opts.size, opts.overlap))


# ---------------------------------------------------------------------------- entry point
def is_image(filename: str) -> bool:
    return ("." + filename.rsplit(".", 1)[-1].lower()) in IMAGE_EXTENSIONS


def extract_passages(filename: str, data: bytes, size: int = 1600, overlap: int = 240,
                     describe: Describer | None = None, options: ExtractOptions | None = None) -> list[Passage]:
    """Passages for one file. ``describe`` handles pictures and PDF pages without text."""
    opts = options or ExtractOptions(size=size, overlap=overlap, describe=describe)
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Allowed types: {ALLOWED_TYPES_TEXT}")
    if suffix in IMAGE_EXTENSIONS:
        if opts.describe is None:
            raise ValueError("Photos and drawings need picture description (an OpenAI key, BBR_VISION not off)")
        return list(_markdown_passages(opts.describe(filename, data), opts.size, opts.overlap))
    if suffix in {".md", ".txt"}:
        return list(_markdown_passages(data.decode("utf-8-sig", errors="replace"), opts.size, opts.overlap))
    if suffix == ".pptx":
        return _pptx_passages(data, opts, filename)
    if suffix == ".docx":
        return list(_markdown_passages(docx_markdown(data, opts, filename), opts.size, opts.overlap))
    return _pdf_passages(filename, data, opts)
