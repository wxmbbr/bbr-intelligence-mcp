import io
import sys
import zipfile
from pathlib import Path

import pytest

from bbr_mcp.extract import ExtractOptions, extract_passages, pack_blocks
from bbr_mcp.pdfconvert import BBRPdfConverter, ConverterError

from conftest import make_service
from test_manager import NoBlobStore, make_pdf

TABLE = "| Anchor | Strands | Edge distance |\n|---|---|---|\n" + "\n".join(
    f"| CMI-BT 0.6-{n} | {n} | {150 + n * 4} mm |" for n in range(1, 40))


def test_tables_are_never_cut_mid_row_and_keep_their_header():
    text = "Intro paragraph about anchorages.\n\n" + TABLE + "\n\nClosing remark on grouting."
    chunks = pack_blocks(text, 600, 80)
    table_chunks = [c for c in chunks if "| CMI-BT" in c]
    assert len(table_chunks) > 1
    for chunk in table_chunks:
        assert "| Anchor | Strands | Edge distance |" in chunk  # header repeated
        for line in chunk.splitlines():
            if line.startswith("| CMI-BT"):
                assert line.endswith("|")  # whole rows only
    assert all(len(c) <= 600 for c in chunks)


def test_small_table_stays_in_one_passage_with_overlap_between_paragraphs():
    paras = [f"Paragraph {i}: " + "stressing sequence detail " * 12 for i in range(6)]
    chunks = pack_blocks("\n\n".join(paras), 800, 200)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:]):
        assert a[-120:].split(" ", 1)[1] in b  # about 200 characters carried over
    small = pack_blocks("Text.\n\n| a | b |\n|---|---|\n| 1 | 2 |", 800, 100)
    assert small == ["Text.\n\n| a | b |\n|---|---|\n| 1 | 2 |"]


def test_docx_keeps_reading_order_and_tables_in_their_section():
    from docx import Document

    doc = Document()
    doc.add_heading("Anchorages", level=1)
    doc.add_paragraph("Edge distances per anchor:")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Anchor", "Edge"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text = "CMI-BT 0.6-12", "180 mm"
    doc.add_heading("Grouting", level=1)
    doc.add_paragraph("Grout after stressing.")
    buffer = io.BytesIO()
    doc.save(buffer)
    passages = extract_passages("w.docx", buffer.getvalue())
    first = passages[0]
    assert first.section == "Anchorages" and "| CMI-BT 0.6-12 | 180 mm |" in first.text
    assert passages[1].section == "Grouting"


def test_pptx_table_and_notes_in_one_slide_passage():
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    slide = (f'<p:sld xmlns:p="x" xmlns:a="{A}"><a:p><a:r><a:t>CMI sizes</a:t></a:r></a:p>'
             f'<a:tbl><a:tr><a:tc><a:txBody><a:p><a:r><a:t>Anchor</a:t></a:r></a:p></a:txBody></a:tc>'
             f'<a:tc><a:txBody><a:p><a:r><a:t>Strands</a:t></a:r></a:p></a:txBody></a:tc></a:tr>'
             f'<a:tr><a:tc><a:txBody><a:p><a:r><a:t>0.6-15</a:t></a:r></a:p></a:txBody></a:tc>'
             f'<a:tc><a:txBody><a:p><a:r><a:t>15</a:t></a:r></a:p></a:txBody></a:tc></a:tr></a:tbl></p:sld>')
    notes = f'<p:notes xmlns:p="x" xmlns:a="{A}"><a:p><a:r><a:t>Mention the 2025 approval.</a:t></a:r></a:p></p:notes>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("ppt/slides/slide1.xml", slide)
        z.writestr("ppt/notesSlides/notesSlide1.xml", notes)
    [passage] = extract_passages("s.pptx", buffer.getvalue())
    assert passage.page == 1 and passage.section == "CMI sizes"
    assert "| 0.6-15 | 15 |" in passage.text and "Speaker notes:" in passage.text


def test_large_pdf_is_processed_in_parts_with_original_page_numbers():
    pdf = make_pdf([f"Page {n} text about tendon layout and anchorage zones. " * 6 for n in range(1, 12)])
    calls = []

    def fake_converter(name, data, key):
        from pypdf import PdfReader

        pages = PdfReader(io.BytesIO(data)).pages
        calls.append(len(pages))
        return "\n".join(f"<!-- SOURCE_PDF_PAGE: {i} -->\n## Heading {i}\n{p.extract_text()}"
                         for i, p in enumerate(pages, 1))

    progress = []
    opts = ExtractOptions(size=2800, overlap=320, pdf_markdown=fake_converter, split_pages=4,
                          progress=progress.append)
    passages = extract_passages("big.pdf", pdf, options=opts)
    assert calls == [4, 4, 3]
    assert [p.page for p in passages] == list(range(1, 12))
    assert "Page 9 text" in passages[8].text
    assert progress[0] == "part 1 of 3 (pages 1-4)"


def test_pdf_next_to_its_word_source_is_not_indexed_twice(tmp_path):
    from docx import Document

    from bbr_mcp.manager import Manager

    root = tmp_path / "docs" / "cmi"
    root.mkdir(parents=True)
    doc = Document()
    doc.add_paragraph("CMI installation manual text.")
    doc.save(root / "Manual.docx")
    (root / "Manual.pdf").write_bytes(make_pdf(["CMI installation manual text. " * 10]))
    (root / "Other.pdf").write_bytes(make_pdf(["Other document. " * 20]))
    service = make_service(tmp_path / "data")
    service.blobs = NoBlobStore()
    manager = Manager(service, tmp_path / "docs")
    rows = {r["path"]: r for r in manager.scan()}
    assert rows["cmi/Manual.pdf"]["status"] == "duplicate"
    assert rows["cmi/Manual.docx"]["status"] == "new" and rows["cmi/Other.pdf"]["status"] == "new"
    assert "cmi/Manual.pdf" not in manager.pending_paths()
    service.index.close()


def make_fake_converter(folder: Path) -> Path:
    (folder / ".venv" / "bin").mkdir(parents=True)
    (folder / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (folder / "converter.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass\nclass FileOptions:\n    engine: str = 'auto'\n    mark_pages: bool = True\n"
        "def convert_one(src, out, options, stem):\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    (out / f'{stem}.md').write_text('---\\nsource_pdf: x\\n---\\n<!-- SOURCE_PDF_PAGE: 1 -->\\n'\n"
        "        '# Converted heading\\n| A | B |\\n|---|---|\\n| 1 | 2 |\\n')\n"
        "    return {'engine': options.engine, 'pages': 1, 'warnings': []}\n")
    return folder


def test_bbr_pdf_converter_bridge(tmp_path):
    folder = make_fake_converter(tmp_path / "BBR_PDF_Converter")
    converter = BBRPdfConverter(folder, tmp_path / "data", "fast")
    pdf = make_pdf(["x"])
    markdown = converter("a.pdf", pdf, "key1")
    assert "Converted heading" in markdown and converter.last_info["engine"] == "fast"
    assert (tmp_path / "data" / "converted" / "key1-fast.md").exists()  # cached
    passages = extract_passages("a.pdf", pdf, options=ExtractOptions(pdf_markdown=converter))
    assert passages[0].page == 1 and passages[0].section == "Converted heading"
    assert "| 1 | 2 |" in passages[0].text
    with pytest.raises(ConverterError):
        BBRPdfConverter(tmp_path / "nowhere", tmp_path / "data")
