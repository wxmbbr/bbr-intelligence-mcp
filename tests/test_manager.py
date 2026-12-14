import io
import json
import zipfile

import pytest
from starlette.testclient import TestClient

from bbr_mcp.blobstore import NoBlobStore
from bbr_mcp.embeddings import LocalHashEmbedder
from bbr_mcp.extract import extract_passages
from bbr_mcp.manager import Manager, create_manager_app
from bbr_mcp.service import ModelMismatch

from conftest import CMI_MANUAL, STAY_CABLE, make_service

SLIDE = """<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>
 <p:sp><p:txBody><a:p><a:r><a:t>{title}</a:t></a:r></a:p><a:p><a:r><a:t>{body}</a:t></a:r></a:p>
 <a:p><a:r><a:t>7</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"""


def make_pptx(*slides):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for n, (title, body) in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{n}.xml", SLIDE.format(title=title, body=body))
    return buffer.getvalue()


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "docs"
    (root / "cmi").mkdir(parents=True)
    (root / "stay-cable").mkdir()
    (root / "cmi" / "CMI manual.md").write_text(CMI_MANUAL)
    (root / "stay-cable" / "Saddle.md").write_text(STAY_CABLE)
    (root / "cmi" / "Training.pptx").write_bytes(make_pptx(("CMI training", "Stress strands to 75 percent."),
                                                           ("Wedges", "Seat the wedges with 25 kN.")))
    (root / "cmi" / "drawing.png").write_bytes(b"\x89PNG fake drawing")
    (root / "cmi" / "~$lock.docx").write_bytes(b"office lock file")
    (root / "notes.xlsx").write_bytes(b"unsupported")
    return root


@pytest.fixture
def manager(tmp_path, folder):
    service = make_service(tmp_path / "data")
    service.blobs = NoBlobStore()  # the manager's default: no copies of your files
    yield Manager(service, folder)
    service.index.close()


def by_path(manager):
    return {f["path"]: f for f in manager.scan()}


def test_pptx_slides_become_pages():
    passages = extract_passages("t.pptx", make_pptx(("Title A", "Alpha text"), ("Title B", "Beta text")))
    assert [(p.page, p.section) for p in passages] == [(1, "Title A"), (2, "Title B")]
    assert "7" not in passages[0].text.split()  # slide-number placeholder skipped


def test_scan_statuses_and_topics(manager):
    files = by_path(manager)
    assert set(files) == {"cmi/CMI manual.md", "cmi/Training.pptx", "cmi/drawing.png", "stay-cable/Saddle.md"}
    assert files["cmi/CMI manual.md"]["status"] == "new"
    assert files["cmi/CMI manual.md"]["topics"] == ["cmi"]
    assert files["cmi/drawing.png"]["status"] == "needs-vision"


def test_index_job_then_change_detection(manager, folder):
    manager.start_index_job(None)
    job = manager.wait()
    assert job["state"] == "finished" and job["indexed"] == 3 and job["failed"] == 0
    files = by_path(manager)
    assert files["cmi/CMI manual.md"]["status"] == "indexed"
    assert files["cmi/Training.pptx"]["chunks"] == 2
    hits = manager.service.search(manager.admin, "seat the wedges", topic="cmi")
    assert hits[0]["source"] == "cmi/Training.pptx" and hits[0]["page"] == 2

    (folder / "cmi" / "CMI manual.md").write_text(CMI_MANUAL + "\nNew paragraph about grout.\n")
    assert by_path(manager)["cmi/CMI manual.md"]["status"] == "changed"
    assert manager.pending_paths() == ["cmi/CMI manual.md"]


def test_folder_and_file_tags(manager, folder):
    manager.start_index_job(None)
    manager.wait()
    source = manager.sources()[0]["id"]
    manager.set_folder_topics(source, "cmi", "cmi, cmx")
    files = by_path(manager)
    assert files["cmi/CMI manual.md"]["status"] == "retag"
    manager.set_file_topics("stay-cable/Saddle.md", "stay-cable, saddle")
    manager.start_index_job(None)
    job = manager.wait()
    assert job["indexed"] == 3 and job["tokens"] == 0  # retagging needs no embeddings
    files = by_path(manager)
    assert files["cmi/CMI manual.md"]["topics"] == ["cmi", "cmx"]
    assert files["stay-cable/Saddle.md"]["custom_topics"] is True
    assert {h["source"] for h in manager.service.search(manager.admin, "saddle", topic="saddle")} == {"stay-cable/Saddle.md"}
    assert not (folder / "bbr-topics.json").exists()  # nothing is written into your folders


def test_bbr_topics_json_is_respected(manager, folder):
    (folder / "bbr-topics.json").write_text(json.dumps({"stay-cable": ["stay-cable", "sc"]}))
    assert by_path(manager)["stay-cable/Saddle.md"]["topics"] == ["sc", "stay-cable"]


def test_several_source_folders_read_in_place(tmp_path, manager, folder):
    drawings = tmp_path / "Projects" / "CMI drawings"
    (drawings / "2025").mkdir(parents=True)
    (drawings / "2025" / "GA notes.md").write_text("# GA-001\nGeneral arrangement CMI-BT 0.6-15 anchor zone.")
    added = manager.add_source(str(drawings), mode="fixed", topics="cmi, cmx")
    assert added["prefix"] == "cmi-drawings"
    with pytest.raises(ValueError):
        manager.add_source(str(drawings))  # already a source
    with pytest.raises(ValueError):
        manager.add_source(str(tmp_path / "nope"))
    with pytest.raises(ValueError):
        manager.add_source(str(tmp_path), mode="fixed")  # fixed needs tags
    files = by_path(manager)
    row = files["cmi-drawings/2025/GA notes.md"]
    assert row["topics"] == ["cmi", "cmx"] and row["status"] == "new" and row["source"] == added["id"]
    manager.start_index_job(None)
    assert manager.wait()["failed"] == 0
    assert not (manager.data_dir / "originals").exists() or not any((manager.data_dir / "originals").rglob("*.md"))
    hits = manager.service.search(manager.admin, "general arrangement anchor zone", topic="cmx")
    assert hits[0]["source"] == "cmi-drawings/2025/GA notes.md"
    manager.update_source(added["id"], topics="cmi")
    assert by_path(manager)["cmi-drawings/2025/GA notes.md"]["status"] == "retag"
    manager.remove_source(added["id"])
    assert by_path(manager)["cmi-drawings/2025/GA notes.md"]["status"] == "missing"
    # settings survive a restart
    again = Manager(manager.service)
    assert [s["path"] for s in again.sources()] == [str(folder.resolve())]


def test_failed_file_is_recorded_and_retried_after_change(manager, folder):
    (folder / "cmi" / "empty.md").write_text("# Only a heading\n")
    manager.start_index_job(["cmi/empty.md"])
    job = manager.wait()
    assert job["failed"] == 1 and "No text found" in job["errors"][0]["error"]
    assert by_path(manager)["cmi/empty.md"]["status"] == "failed"
    (folder / "cmi" / "empty.md").write_text("# Heading\nNow with text.\n")
    assert by_path(manager)["cmi/empty.md"]["status"] == "new"


def test_remove_keeps_the_file_and_missing_files_show(manager, folder):
    manager.start_index_job(None)
    manager.wait()
    assert manager.remove(["stay-cable/Saddle.md"]) == 1
    assert (folder / "stay-cable" / "Saddle.md").exists()
    assert by_path(manager)["stay-cable/Saddle.md"]["status"] == "new"
    (folder / "cmi" / "CMI manual.md").unlink()
    assert by_path(manager)["cmi/CMI manual.md"]["status"] == "missing"


def test_models_never_mix(manager):
    manager.start_index_job(None)
    manager.wait()
    manager.service.embedder = LocalHashEmbedder(256)
    manager.service.embedder.name = "openai:text-embedding-3-large:256"
    assert manager.state()["model_mismatch"] is True
    assert by_path(manager)["cmi/CMI manual.md"]["status"] == "old-model"
    with pytest.raises(ModelMismatch):
        manager.start_index_job(None)
    manager.start_migrate_job()
    job = manager.wait()
    assert job["indexed"] == 3 and job["failed"] == 0
    assert manager.service.collection_models() == {"openai:text-embedding-3-large:256": 3}
    assert by_path(manager)["cmi/CMI manual.md"]["status"] == "indexed"


class FakeDescriber:
    def __init__(self):
        self.enabled = True
        self.calls = 0
        self.names = []

    def __call__(self, name, data, cache_key=None, context=None):
        self.contexts = getattr(self, "contexts", []) + [context]
        if not self.enabled:
            raise ValueError("off")
        self.calls += 1
        self.names.append(name)
        return f"# Drawing BBR-CMI-00{self.calls}\nAnchor head CMI-BT 0.6-15, rev B, scale 1:5."

    def cost_so_far(self):
        return self.calls * 0.01


def make_pdf(pages):
    """Minimal PDF; each page has the given text (empty string = a drawing without text)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None,
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET".encode() if text else b""
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        content = len(objects)
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents {content} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(len(objects))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for n, obj in enumerate(objects, 1):
        offsets.append(out.tell())
        body = obj if isinstance(obj, bytes) else obj.encode()
        out.write(f"{n} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def test_pictures_and_drawing_pages_are_described(tmp_path, folder):
    long_text = "Grout the duct after stressing and check the vents. " * 6
    (folder / "cmi" / "Mixed.pdf").write_bytes(make_pdf([long_text, ""]))
    service = make_service(tmp_path / "data2")
    describer = FakeDescriber()
    service.describer = describer
    manager = Manager(service, folder)

    preview = manager.preview("cmi/drawing.png")  # no paid call without asking
    assert preview["vision_needed"] == [1] and describer.calls == 0
    preview = manager.preview("cmi/Mixed.pdf")
    assert preview["vision_needed"] == [2] and describer.calls == 0
    preview = manager.preview("cmi/drawing.png", describe=True)
    assert preview["described"] and "BBR-CMI-001" in preview["passages"][0]["text"]

    manager.start_index_job(["cmi/drawing.png", "cmi/Mixed.pdf"])
    job = manager.wait()
    assert job["indexed"] == 2 and job["vision_calls"] == 2
    assert describer.names[-1] == "cmi/Mixed.pdf (page 2)"
    hits = service.search(manager.admin, "BBR-CMI-003 drawing", topic="cmi")
    assert hits[0]["source"] == "cmi/Mixed.pdf" and hits[0]["page"] == 2

    manager.set_vision(False)
    assert manager.state()["vision"]["on"] is False
    (folder / "cmi" / "photo2.jpg").write_bytes(b"jpeg")
    assert by_path(manager)["cmi/photo2.jpg"]["status"] == "needs-vision"
    assert Manager(service).service.describer.enabled is False  # remembered
    service.index.close()


def test_web_app(manager):
    client = TestClient(create_manager_app(manager))
    assert "BBR Document Manager" in client.get("/").text
    state = client.get("/api/state").json()
    assert state["counts"]["new"] == 3
    assert [f["name"] for f in state["sources"][0]["subfolders"]] == ["cmi", "stay-cable"]
    preview = client.get("/api/preview", params={"path": "cmi/CMI manual.md"}).json()
    assert len(preview["passages"]) == 3 and preview["tokens"] > 0
    assert client.post("/api/index", json={"paths": []}).status_code == 200
    manager.wait()
    assert client.get("/api/state").json()["counts"]["indexed"] == 3
    hits = client.get("/api/search", params={"q": "CMI-BT 0.6-15 edge distance", "topic": "cmi"}).json()
    assert hits[0]["page"] == 4
    # other web sites cannot drive the local tool
    evil = client.post("/api/remove", json={"paths": ["cmi/CMI manual.md"]}, headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    assert client.post("/api/remove", content="paths=x", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.get("/api/state", headers={"Host": "attacker.example"}).status_code == 400
    assert client.get("/api/preview", params={"path": "../etc/passwd"}).status_code == 400
    assert client.post("/api/remove", json={"paths": ["cmi/CMI manual.md"]}).json() == {"removed": 1}


def test_openai_describer_request_and_cache(tmp_path):
    from types import SimpleNamespace

    from bbr_mcp.config import Settings
    from bbr_mcp.vision import OpenAIDescriber

    sent = []

    class FakeResponses:
        def create(self, **kwargs):
            sent.append(kwargs)
            return SimpleNamespace(output_text="# Drawing 42\nRev C")

    settings = Settings()
    settings.data_dir = tmp_path
    settings.vision_model = "vision-test"
    describer = OpenAIDescriber(settings, client=SimpleNamespace(responses=FakeResponses()))
    assert "Drawing 42" in describer("cmi/a.png", b"png-bytes")
    assert "Drawing 42" in describer("cmi/a.png", b"png-bytes")  # second call from cache
    assert len(sent) == 1 and sent[0]["model"] == "vision-test"
    part = sent[0]["input"][0]["content"][1]
    assert part["type"] == "input_image" and part["image_url"].startswith("data:image/png;base64,")
    describer("cmi/scan.pdf", b"%PDF-1.4")
    assert sent[1]["input"][0]["content"][1]["type"] == "input_file"


def test_web_app_sources_and_vision(manager, tmp_path):
    client = TestClient(create_manager_app(manager))
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.md").write_text("# A\nAlpha.")
    r = client.post("/api/sources", json={"action": "add", "path": str(other), "mode": "fixed", "topics": "eta"})
    assert r.status_code == 200 and r.json()["prefix"] == "other"
    assert client.post("/api/sources", json={"action": "add", "path": "/no/such/folder"}).status_code == 400
    paths = {f["path"] for f in client.get("/api/state").json()["files"]}
    assert "other/a.md" in paths
    # no OpenAI key in tests: the vision switch explains why it cannot turn on
    r = client.post("/api/vision", json={"on": True})
    assert r.status_code == 400 and "OPENAI_API_KEY" in r.json()["error"]


def test_import_openai_vector_store(manager):
    from types import SimpleNamespace

    from bbr_mcp.openai_import import import_vector_store

    class Files:
        def list(self, vector_store_id, limit):
            return [SimpleNamespace(id="file-1"), SimpleNamespace(id="file-2")]

        def content(self, file_id, vector_store_id):
            if file_id == "file-2":
                return []
            return [SimpleNamespace(type="text", text="CMI-BT 0.6-19 holds nineteen strands."),
                    SimpleNamespace(type="text", text="Edge distance 240 mm.")]

    client = SimpleNamespace(
        vector_stores=SimpleNamespace(files=Files()),
        files=SimpleNamespace(retrieve=lambda fid: SimpleNamespace(filename="CMI old manual.pdf")),
    )
    stats = import_vector_store(manager.service, manager.admin, "vs_123", "cmi", "network", client, log=lambda m: None)
    assert stats["indexed"] == 1 and stats["empty"] == 1
    row = by_path(manager)["openai-import/vs_123/CMI old manual.pdf.md"]
    assert row["status"] == "imported" and row["topics"] == ["cmi"]
    assert manager.service.search(manager.admin, "nineteen strands CMI-BT 0.6-19")[0]["source"].startswith("openai-import/")
