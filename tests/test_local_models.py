"""Local models through Ollama (mocked), the two collections, Finder pickers and file sources."""
import base64
import io
import json
import math
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image
from starlette.testclient import TestClient

from bbr_mcp.blobstore import NoBlobStore
from bbr_mcp.config import Settings
from bbr_mcp.embeddings import LocalHashEmbedder, OllamaEmbedder, OllamaUnavailable, ollama_status
from bbr_mcp.index.sqlite import SQLiteIndex
from bbr_mcp.manager import Manager, create_manager_app, pick_paths
from bbr_mcp.service import KnowledgeService
from bbr_mcp.vision import OllamaDescriber, estimate_cost, pdf_page_png

from conftest import CMI_MANUAL, STAY_CABLE, make_service


def fake_ollama(seen):
    hasher = LocalHashEmbedder(64)

    def handler(request: httpx.Request):
        body = json.loads(request.content or b"{}")
        seen.append((request.url.path, body))
        if request.url.path == "/api/embed":
            # a server that ignores `dimensions` and returns 64 values
            return httpx.Response(200, json={"embeddings": [[v * 3 for v in vec] for vec in hasher.embed(body["input"])]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "<think>hmm</think>Drawing of anchor CMI-BT 0.6-15"},
                                             "prompt_eval_count": 900, "eval_count": 40})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3-embedding:8b"}]})
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def local_settings(tmp_path):
    s = Settings()
    s.data_dir = tmp_path
    s.ollama_embedding_dim = 32
    return s


def test_ollama_embedder_cuts_normalises_and_instructs_queries(tmp_path):
    seen = []
    e = OllamaEmbedder(local_settings(tmp_path), client=fake_ollama(seen))
    assert e.name == "ollama:qwen3-embedding:8b:32"
    vecs = e.embed(["anchor head"] * 20)
    assert len(vecs) == 20 and all(len(v) == 32 for v in vecs)
    assert math.isclose(sum(v * v for v in vecs[0]), 1.0, rel_tol=1e-6)
    assert [len(b["input"]) for p, b in seen] == [16, 4] and seen[0][1]["dimensions"] == 32
    e.embed_query("edge distance")
    assert seen[-1][1]["input"][0].startswith("Instruct:")


def test_ollama_not_running_gives_clear_message(tmp_path):
    def down(request):
        raise httpx.ConnectError("refused")

    e = OllamaEmbedder(local_settings(tmp_path), client=httpx.Client(transport=httpx.MockTransport(down)))
    with pytest.raises(OllamaUnavailable, match="ollama pull"):
        e.embed(["x"])
    assert ollama_status(local_settings(tmp_path), client=httpx.Client(transport=httpx.MockTransport(down)))["running"] is False
    status = ollama_status(local_settings(tmp_path), client=fake_ollama([]))
    assert status == {"running": True, "embedding_model": True, "vision_model": False}


def png_bytes(color="white"):
    out = io.BytesIO()
    Image.new("RGB", (300, 200), color).save(out, format="PNG")
    return out.getvalue()


def test_ollama_describer_images_and_pdf_pages(tmp_path):
    seen = []
    d = OllamaDescriber(local_settings(tmp_path), client=fake_ollama(seen))
    text = d("a.png", png_bytes())
    assert "CMI-BT 0.6-15" in text and "<think>" not in text and "ollama:qwen3-vl:8b" in text
    assert d("a.png", png_bytes()) == text and d.calls == 1  # cached
    assert "ollama-qwen3-vl_8b" in str(d.cache)  # kept apart from the online descriptions
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=200, height=100)
    buf = io.BytesIO()
    w.write(buf)
    assert pdf_page_png(buf.getvalue()).startswith(b"\x89PNG")
    d("x.pdf (page 1)", buf.getvalue(), context="near text")
    image = seen[-1][1]["messages"][0]["images"][0]
    assert base64.b64decode(image).startswith(b"\x89PNG")  # PDFs are sent as rendered pages
    assert d.cost_so_far() == 0.0 and estimate_cost("ollama:qwen3-vl:8b", 5) == 0.0


@pytest.fixture
def two(tmp_path):
    root = tmp_path / "docs"
    (root / "cmi").mkdir(parents=True)
    (root / "cmi" / "CMI manual.md").write_text(CMI_MANUAL)
    (root / "Saddle.md").write_text(STAY_CABLE)
    main = make_service(tmp_path / "data")
    main.blobs = NoBlobStore()
    built = []

    def factory(describer):
        local_dir = tmp_path / "data" / "local"
        local_dir.mkdir(parents=True, exist_ok=True)
        s = Settings()
        s.data_dir = local_dir
        s.embedding_dim = 64
        svc = KnowledgeService(s, SQLiteIndex(local_dir / "index.sqlite3", 64), NoBlobStore(), LocalHashEmbedder(64), describer)
        svc.embedder.name = "ollama:fake:64"
        built.append(svc)
        return svc

    m = Manager(main, root, local_factory=factory)
    yield m, built, root
    for entry in m.collections.values():
        entry["service"].index.close()


def test_two_collections_switch_and_compare(two, tmp_path):
    m, built, root = two
    m.manifest.update("cmi/CMI manual.md", topics_override=json.dumps(["cmx"]))
    m.wait(); m.start_index_job(None); m.wait()
    assert m.state()["collection"] == "online"
    with pytest.raises(ValueError, match="empty"):
        m.compare(["edge distance"])
    m.set_collection("local")
    assert built and m.service is built[0]
    files = {f["path"]: f for f in m.scan()}
    assert {f["status"] for f in files.values()} == {"new"}  # nothing indexed in this collection yet
    assert files["cmi/CMI manual.md"]["topics"] == ["cmx"]  # per-file tags carried over
    m.start_index_job(None); m.wait()
    assert {f["status"] for f in m.scan()} == {"indexed"}
    info = {c["id"]: c for c in m.collections_info()}
    assert info["online"]["documents"] == 2 and info["local"]["documents"] == 2 and info["local"]["active"]
    rows = m.compare(["minimum edge distance CMI-BT 0.6-15", ""])
    assert len(rows) == 1 and rows[0]["online"][0]["source"] == "cmi/CMI manual.md"
    assert rows[0]["local"][0]["source"] == "cmi/CMI manual.md" and rows[0]["same_sources"] >= 1
    # the choice is remembered
    assert json.loads((tmp_path / "data" / "sources.json").read_text())["collection"] == "local"
    m2 = Manager(m.collections["online"]["service"], root, local_factory=lambda d: built[0])
    assert m2.collection == "local"


def test_vision_provider_switch(two):
    m, built, _ = two
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        m.set_vision_provider("openai")
    m.set_vision_provider("ollama")
    assert type(m.service.describer).__name__ == "OllamaDescriber"
    m.set_collection("local")
    assert m.service.describer is m.collections["online"]["service"].describer
    v = m.state()["vision"]
    assert v["provider"] == "ollama" and v["per_item_usd"] == 0.0 and v["model"] == "ollama:qwen3-vl:8b"


def test_add_single_files(two, tmp_path):
    m, _, root = two
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "A.md").write_text("# A\nalpha text")
    (other / "B.md").write_text("# B\nbeta text")
    (other / "C.md").write_text("# C\nnot chosen")
    assert m.add_files([str(other / "A.md")], "fixed", "cmx")["added"] == 1
    assert m.add_files([str(other / "B.md"), str(other / "A.md")])["added"] == 1
    paths = {f["path"]: f for f in m.scan()}
    listed = [p for p in paths if p.startswith("elsewhere/")]
    assert sorted(listed) == ["elsewhere/A.md", "elsewhere/B.md"] and paths["elsewhere/A.md"]["topics"] == ["cmx"]
    assert m.add_files([str(root / "Saddle.md")])["added"] == 0  # its folder is already a source
    with pytest.raises(ValueError, match="not found"):
        m.add_files([str(other / "nope.md")])


def test_finder_pickers():
    ok = lambda out: (lambda script: SimpleNamespace(returncode=0, stdout=out, stderr=""))  # noqa: E731
    assert pick_paths("folder", ok("/Users/x/Docs/\n")) == {"cancelled": False, "paths": ["/Users/x/Docs"]}
    assert pick_paths("files", ok("/a/1.pdf\n/a/2.docx\n"))["paths"] == ["/a/1.pdf", "/a/2.docx"]
    cancel = lambda script: SimpleNamespace(returncode=1, stdout="", stderr="execution error: User canceled. (-128)")  # noqa: E731
    assert pick_paths("files", cancel)["cancelled"] is True
    with pytest.raises(ValueError):
        pick_paths("everything", ok(""))


def test_model_routes(two):
    m, _, _ = two
    client = TestClient(create_manager_app(m))
    r = client.post("/api/models", json={"collection": "local"})
    assert r.status_code == 200 and m.collection == "local"
    assert client.post("/api/models", json={"collection": "x"}).status_code == 400
    r = client.post("/api/compare", json={"questions": "edge distance"})
    assert r.status_code == 400 and "empty" in r.json()["error"]
    assert client.post("/api/compare", content="questions=x",
                       headers={"content-type": "application/x-www-form-urlencoded"}).status_code == 415
    assert "Mac" in client.post("/api/pick", json={"kind": "folder"}).json()["error"]
    state = client.get("/api/state").json()
    assert state["collection"] == "local" and len(state["collections"]) == 2
