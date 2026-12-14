import io
import json
import zipfile

import pytest
from starlette.testclient import TestClient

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
    manager.set_folder_topics("cmi", "cmi, cmx")
    assert json.loads((folder / "bbr-topics.json").read_text()) == {"cmi": ["cmi", "cmx"]}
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


def test_vision_describer_is_used_and_cached(tmp_path, folder):
    calls = []

    def describe(name, data):
        calls.append(name)
        return "# Drawing BBR-CMI-001\nAnchor head CMI-BT 0.6-15, rev B, scale 1:5."

    service = make_service(tmp_path / "data2")
    service.describer = describe
    manager = Manager(service, folder)
    preview = manager.preview("cmi/drawing.png")
    assert preview["described"] and "BBR-CMI-001" in preview["passages"][0]["text"]
    manager.start_index_job(["cmi/drawing.png"])
    assert manager.wait()["indexed"] == 1
    hits = service.search(manager.admin, "BBR-CMI-001 drawing", topic="cmi")
    assert hits[0]["source"] == "cmi/drawing.png"
    service.index.close()


def test_web_app(manager):
    client = TestClient(create_manager_app(manager))
    assert "BBR Document Manager" in client.get("/").text
    state = client.get("/api/state").json()
    assert state["counts"]["new"] == 3 and state["folders"] == ["cmi", "stay-cable"]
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
