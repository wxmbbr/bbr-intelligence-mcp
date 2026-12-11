from bbr_mcp.extract import chunk_text, extract_passages
from bbr_mcp.ranking import build_fts_query, build_pg_tsquery, parse_topics

from conftest import CMI_MANUAL


def test_topics_are_normalised():
    assert parse_topics("CMI, cmx") == ["cmi", "cmx"]
    assert parse_topics(["CMI", "cmx", "Stay Cable"]) == ["cmi", "cmx", "stay-cable"]
    assert parse_topics(None) == []


def test_queries_quote_codes_and_cannot_inject_operators():
    assert build_fts_query("CMI-BT 0.6-15 edge distance") == '"cmi bt" OR "0 6 15" OR "edge" OR "distance"'
    assert build_fts_query('NEAR(") OR *') is not None and "*" not in build_fts_query('a* OR b')
    assert build_pg_tsquery("CMI-BT 0.6-15; DROP") == "(cmi <-> bt) | (0 <-> 6 <-> 15) | drop"
    assert build_pg_tsquery("!!! &&& |||") is None


def test_markdown_keeps_pages_and_sections():
    passages = extract_passages("m.md", CMI_MANUAL.encode())
    by_page = {p.page: p for p in passages}
    assert by_page[4].section == "Anchor head CMI-BT 0.6-15"
    assert "fifteen strands" in by_page[4].text


def test_chunking_is_bounded_and_overlaps():
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = chunk_text(text, 500, 100)
    assert all(len(c) <= 500 for c in chunks)
    assert chunks[0][-30:].split()[-1] in chunks[1]


def test_docx_extraction(tmp_path):
    import io

    from docx import Document

    doc = Document()
    doc.add_heading("Wedge plate", level=1)
    doc.add_paragraph("CMI wedge plates are galvanised.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "CMI-BT 0.6-12"
    table.rows[0].cells[1].text = "180 mm"
    buffer = io.BytesIO()
    doc.save(buffer)
    passages = extract_passages("w.docx", buffer.getvalue())
    assert passages[0].section == "Wedge plate"
    assert any("CMI-BT 0.6-12 | 180 mm" in p.text for p in passages)
