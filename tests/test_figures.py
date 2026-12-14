import io
import zipfile

from PIL import Image, ImageDraw

from bbr_mcp.extract import ExtractOptions, extract_passages


def picture(w=400, h=300, color="steelblue", fmt="PNG", label="A"):
    image = Image.new("RGB", (w, h), color)
    ImageDraw.Draw(image).text((10, 10), label, fill="white")
    out = io.BytesIO()
    image.save(out, fmt)
    return out.getvalue()


class Describer:
    def __init__(self):
        self.calls = []

    def __call__(self, name, data, cache_key=None, context=None):
        self.calls.append((name, context))
        return f"Section drawing {len(self.calls)} of anchor CMI-BT 0.6-15 with spiral reinforcement."


def opts(describe, **kw):
    return ExtractOptions(size=2800, overlap=320, describe=describe, **kw)


def test_docx_figures_are_described_in_place_with_context():
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    for n in range(3):  # a logo repeated on every page is decorative
        doc.add_picture(io.BytesIO(picture(300, 300, "white", label="LOGO")), width=Inches(1))
    doc.add_heading("Anchorage zone", level=1)
    doc.add_paragraph("The spiral confines the concrete behind the anchor.")
    doc.add_picture(io.BytesIO(picture()), width=Inches(3))
    doc.add_paragraph("Edge distances follow the table below.")
    doc.add_picture(io.BytesIO(picture(32, 32, "red")), width=Inches(0.3))  # icon: skipped
    doc.add_picture(io.BytesIO(picture()), width=Inches(3))  # same figure again: once only
    buffer = io.BytesIO()
    doc.save(buffer)
    describer = Describer()
    passages = extract_passages("cmi/manual.docx", buffer.getvalue(), options=opts(describer))
    assert len(describer.calls) == 1
    name, context = describer.calls[0]
    assert "Anchorage zone" in context and "spiral confines" in context
    text = passages[0].text
    assert passages[0].section == "Anchorage zone"
    assert text.index("spiral confines") < text.index("[Figure: Section drawing 1") < text.index("Edge distances")


def test_pptx_figure_keeps_its_slide_number():
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    slide = (f'<p:sld xmlns:p="x" xmlns:a="{A}" xmlns:r="{R}"><a:p><a:r><a:t>Stressing jack</a:t></a:r></a:p>'
             f'<p:pic><p:blipFill><a:blip r:embed="rId2"/></p:blipFill></p:pic></p:sld>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId2" Target="../media/image1.png" Type="image"/></Relationships>')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("ppt/slides/slide1.xml", "<p:sld xmlns:p='x'/>")
        z.writestr("ppt/slides/slide2.xml", slide)
        z.writestr("ppt/slides/_rels/slide2.xml.rels", rels)
        z.writestr("ppt/media/image1.png", picture())
    describer = Describer()
    [passage] = extract_passages("t.pptx", buffer.getvalue(), options=opts(describer))
    assert passage.page == 2 and passage.section == "Stressing jack"
    assert "[Figure: Section drawing 1" in passage.text
    assert "Stressing jack" in describer.calls[0][1]


def pdf_with_image(text: str, jpeg: bytes) -> bytes:
    content = f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET q 200 0 0 150 20 400 cm /Im1 Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 5 0 R "
        b"/Resources << /Font << /F1 3 0 R >> /XObject << /Im1 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width 400 /Height 300 /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n" % len(jpeg) + jpeg + b"\nendstream",
    ]
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for n, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % n + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref))
    return out.getvalue()


def test_pdf_figure_on_a_text_page_and_planning_mode():
    text = "Anchor head detail with wedges and trumpet, see figure. " * 5
    pdf = pdf_with_image(text, picture(fmt="JPEG"))
    describer = Describer()
    [passage] = extract_passages("eta.pdf", pdf, options=opts(describer))
    assert passage.page == 1 and "[Figure: Section drawing 1" in passage.text
    assert "Anchor head detail" in describer.calls[0][1]

    plan = opts(None, plan_figures=True)  # preview: counts, calls nothing
    extract_passages("eta.pdf", pdf, options=plan)
    assert plan.planned_figures == ["page 1, figure 1"]

    off = opts(describer, figures=False)
    [passage] = extract_passages("eta.pdf", pdf, options=off)
    assert "[Figure" not in passage.text and len(describer.calls) == 1


def test_decorative_answer_is_dropped():
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_paragraph("Text before.")
    doc.add_picture(io.BytesIO(picture()), width=Inches(2))
    buffer = io.BytesIO()
    doc.save(buffer)
    passages = extract_passages("d.docx", buffer.getvalue(), options=opts(lambda *a, **k: "DECORATIVE"))
    assert "[Figure" not in passages[0].text


def test_openai_describer_figure_prompt_and_mime(tmp_path):
    from types import SimpleNamespace

    from bbr_mcp.config import Settings
    from bbr_mcp.vision import OpenAIDescriber

    sent = []

    class Responses:
        def create(self, **kwargs):
            sent.append(kwargs)
            return SimpleNamespace(output_text="Graph of losses", usage=None)

    settings = Settings()
    settings.data_dir = tmp_path
    describer = OpenAIDescriber(settings, client=SimpleNamespace(responses=Responses()))
    out = describer("cmi/a.docx (figure)", picture(fmt="JPEG"), "fig-1", context="Friction losses in ducts")
    assert out == "Graph of losses"  # no comment header inside a figure block
    content = sent[0]["input"][0]["content"]
    assert "Friction losses in ducts" in content[0]["text"] and "DECORATIVE" in content[0]["text"]
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    describer("cmi/x.pdf (page 3)", b"%PDF-1.4 page", "p3")  # page PDFs go as files, not images
    assert sent[1]["input"][0]["content"][1]["type"] == "input_file"
    assert sent[1]["input"][0]["content"][1]["filename"] == "x.pdf"


def test_many_figures_no_cap_parallel_and_resumable(tmp_path):
    import threading

    from docx import Document
    from docx.shared import Inches

    from conftest import make_service

    doc = Document()
    for n in range(70):  # more than the old cap of 60
        doc.add_paragraph(f"Step {n} of the installation.")
        doc.add_picture(io.BytesIO(picture(200 + n, 200, label=str(n))), width=Inches(1))
    buffer = io.BytesIO()
    doc.save(buffer)

    class CachingDescriber:
        enabled = True

        def __init__(self):
            self.cache, self.calls, self.lock = {}, 0, threading.Lock()

        def cached(self, key):
            return key in self.cache

        def __call__(self, name, data, cache_key=None, context=None):
            if cache_key in self.cache:
                return self.cache[cache_key]
            with self.lock:
                self.calls += 1
            self.cache[cache_key] = f"Photo for {name}"
            return self.cache[cache_key]

    service = make_service(tmp_path)
    service.describer = CachingDescriber()
    messages = []
    service.progress = messages.append
    passages = service.extract("cmi/steps.docx", buffer.getvalue())
    assert service.describer.calls == 70
    import re

    assert len({f for p in passages for f in re.findall(r"\[Figure: [^\]]+\]", p.text)}) == 70
    assert any(m.startswith("described 70 of 70") for m in messages)
    service.extract("cmi/steps.docx", buffer.getvalue())  # a re-run (or resume) pays nothing
    assert service.describer.calls == 70
    service.index.close()
