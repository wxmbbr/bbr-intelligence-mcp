"""Updating files, moves, new revisions, document numbers and the history."""
import json
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from bbr_mcp.blobstore import NoBlobStore
from bbr_mcp.index.sqlite import SQLiteIndex
from bbr_mcp.manager import Manager, create_manager_app
from bbr_mcp.service import parse_document_id

from conftest import make_service


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "docs"
    (root / "cmi").mkdir(parents=True)
    (root / "cmi" / "BBR-CMI-TD-001_Rev C.md").write_text(
        "# Anchorage\nMinimum edge distance 210 mm.\n\n# Wedges\nSeat wedges with 25 kN.\n\n# Grease\nOld grease note.\n")
    service = make_service(tmp_path / "data")
    service.blobs = NoBlobStore()
    m = Manager(service, root)
    m.start_index_job(None); m.wait()
    yield m, service, root
    service.index.close()


def rows(m):
    return {r["path"]: r for r in m.scan()}


def passages(service):
    return service.index.conn.execute("SELECT doc_id, revision, text FROM passages").fetchall()


@pytest.mark.parametrize("name,expected", [
    ("BBR-CMI-TD-001_Rev C.pdf", ("BBR-CMI-TD-001", "C")),
    ("PT-2025-014 R03.docx", ("PT-2025-014", "03")),
    ("Stay Cable Saddle (Rev. B).pptx", (None, "B")),
    ("Revised plan.docx", (None, None)),
    ("Training 2024.pptx", (None, None)),
])
def test_parse_document_id(name, expected):
    assert parse_document_id(name) == expected


def test_number_in_search_results_and_history(setup):
    m, service, _ = setup
    path = "cmi/BBR-CMI-TD-001_Rev C.md"
    row = rows(m)[path]
    assert (row["doc_number"], row["doc_revision"], row["status"]) == ("BBR-CMI-TD-001", "C", "indexed")
    hit = service.search(m.admin, "edge distance")[0]
    assert (hit["document_number"], hit["document_revision"]) == ("BBR-CMI-TD-001", "C")
    assert [e["event"] for e in m.history(path)] == ["indexed"]
    # a manual number is applied without new embeddings
    m.set_file_identity(path, "TD-001", "C2")
    assert rows(m)[path]["status"] == "retag"
    m.start_index_job(None); m.wait()
    assert service.search(m.admin, "edge distance")[0]["document_number"] == "TD-001"
    assert m.history(path)[0]["event"] == "details changed"


def test_changed_file_replaces_all_old_passages(setup):
    m, service, root = setup
    path = "cmi/BBR-CMI-TD-001_Rev C.md"
    before = passages(service)
    assert len(before) == 3
    (root / path).write_text("# Anchorage\nMinimum edge distance 250 mm.\n")
    assert rows(m)[path]["status"] == "changed"
    m.start_index_job(None); m.wait()
    after = passages(service)
    assert len(after) == 1 and len({r["revision"] for r in after}) == 1  # no orphans
    assert all("Old grease" not in r["text"] for r in after)
    assert "250 mm" in service.search(m.admin, "edge distance")[0]["text"]
    assert all("grease" not in h["text"].lower() for h in service.search(m.admin, "grease note"))  # old text gone
    assert m.history(path)[0]["event"] == "updated"


def test_moved_file_keeps_history(setup):
    m, service, root = setup
    old = "cmi/BBR-CMI-TD-001_Rev C.md"
    (root / "archive").mkdir()
    (root / old).rename(root / "archive" / "anchorage.md")
    r = rows(m)
    assert old not in r and r["archive/anchorage.md"]["status"] == "moved"
    assert r["archive/anchorage.md"]["replaces"] == old
    m.start_index_job(None); m.wait()
    docs = [d["path"] for d in service.index.list_documents()]
    assert docs == ["archive/anchorage.md"]
    events = [e["event"] for e in m.history("archive/anchorage.md")]
    assert events == ["moved", "indexed"] and m.history(old) == []


def test_new_revision_by_number_and_replace(setup, tmp_path):
    m, service, root = setup
    old = "cmi/BBR-CMI-TD-001_Rev C.md"
    (root / old).unlink()
    (root / "cmi" / "BBR-CMI-TD-001_Rev D.md").write_text("# Anchorage\nMinimum edge distance 260 mm.\n")
    r = rows(m)
    new = "cmi/BBR-CMI-TD-001_Rev D.md"
    assert r[new]["status"] == "revised" and r[new]["replaces_revision"] == "C"
    m.start_index_job(None); m.wait()
    assert [d["path"] for d in service.index.list_documents()] == [new]
    hit = service.search(m.admin, "edge distance")[0]
    assert hit["document_revision"] == "D" and "260" in hit["text"]
    assert [e["event"] for e in m.history(new)][:1] == ["new revision"]
    assert "was revision C" in m.history(new)[0]["detail"]

    # Replace file: a differently named new version, picked from anywhere
    elsewhere = tmp_path / "inbox"
    elsewhere.mkdir()
    (elsewhere / "Anchorage manual 2026.md").write_text("# Anchorage\nMinimum edge distance 270 mm.\n")
    result = m.replace_file(new, str(elsewhere / "Anchorage manual 2026.md"))
    assert result["path"] == "cmi/Anchorage manual 2026.md"
    assert not (root / new).exists() and (tmp_path / "data" / "superseded").is_dir()
    assert rows(m)["cmi/Anchorage manual 2026.md"]["status"] == "revised"
    m.start_index_job(None); m.wait()
    assert [d["path"] for d in service.index.list_documents()] == ["cmi/Anchorage manual 2026.md"]
    events = [e["event"] for e in m.history("cmi/Anchorage manual 2026.md")]
    assert events[0] == "new revision" and "replaced" in events and "indexed" in events
    with pytest.raises(ValueError, match="same file"):
        m.replace_file("cmi/Anchorage manual 2026.md", str(root / "cmi" / "Anchorage manual 2026.md"))


def test_remove_is_logged_and_old_index_migrates(setup, tmp_path):
    m, service, _ = setup
    path = "cmi/BBR-CMI-TD-001_Rev C.md"
    m.remove([path])
    assert m.history(path)[0]["event"] == "removed from index"
    # an index made before document numbers existed gets the new columns on open
    import sqlite3

    legacy = tmp_path / "legacy.sqlite3"
    con = sqlite3.connect(legacy)
    con.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, company TEXT NOT NULL, path TEXT NOT NULL, "
                "topics TEXT NOT NULL, region TEXT NOT NULL, sha256 TEXT NOT NULL, revision TEXT NOT NULL, "
                "size INTEGER NOT NULL, blob_key TEXT NOT NULL, passages INTEGER NOT NULL, uploaded_by TEXT, "
                "indexed_at TEXT, embedder TEXT, UNIQUE(company, path))")
    con.commit(); con.close()
    idx = SQLiteIndex(legacy, 8)
    cols = {r["name"] for r in idx.conn.execute("PRAGMA table_info(documents)")}
    assert {"doc_number", "doc_revision"} <= cols
    idx.close()


def test_detail_history_and_replace_routes(setup, monkeypatch):
    m, _, _ = setup
    client = TestClient(create_manager_app(m))
    path = "cmi/BBR-CMI-TD-001_Rev C.md"
    assert client.post("/api/details", json={"path": path, "doc_number": "X-1", "doc_revision": ""}).status_code == 200
    r = rows(m)[path]
    assert (r["doc_number"], r["doc_revision"]) == ("X-1", None)
    assert client.get("/api/history", params={"path": path}).json()[0]["event"] == "indexed"
    import bbr_mcp.manager as mm

    monkeypatch.setattr(mm, "pick_paths", lambda kind: {"cancelled": True, "paths": []})
    assert client.post("/api/replace", json={"path": path}).json() == {"cancelled": True}


def test_repeated_updates_do_not_grow_the_index(tmp_path):
    from conftest import make_service as mk

    service = mk(tmp_path / "grow")
    service.blobs = NoBlobStore()
    root = tmp_path / "g"
    root.mkdir()
    m = Manager(service, root)
    body = "\n\n".join(f"# Section {i}\n" + ("Edge distance and wedge seating text. " * 40) for i in range(40))
    sizes = []
    for round_ in range(8):
        (root / "manual.md").write_text(body + f"\n\nround {round_}")
        m.start_index_job(None); m.wait()
        sizes.append(m.storage()["bytes"])
        assert m.storage()["passages"] == service.index.count_passages() == m.scan()[0]["chunks"]
    assert sizes[-1] <= sizes[1] * 1.15  # freed space is reused: no growth round after round
    before = m.storage()
    m.remove(["manual.md"])
    assert m.storage()["passages"] == 0 and m.storage()["free_bytes"] > 0
    after = m.compact()
    assert after["bytes"] < before["bytes"] and after["free_bytes"] == 0
    service.index.close()


@pytest.mark.parametrize("name,expected", [
    ("02_CMI_ETA-06-0147_CMI_EN_Rev10_0702-copy.pdf", ("ETA-06-0147", "10")),
    ("08_CMG_ETA_CMG-21-1053 Elect.pdf", ("CMG-21-1053", None)),
    ("11_EAD 160004-00-0301-PT.pdf", ("EAD 160004-00-0301", None)),
    ("ETA_06_0147 (1).pdf", ("ETA-06-0147", None)),
    ("01_General Knowledge_250810.pdf", (None, None)),
])
def test_parse_eta_names(name, expected):
    assert parse_document_id(name) == expected


def test_suggested_and_bulk_tags(tmp_path):
    from bbr_mcp.manager import suggest_topics

    assert suggest_topics("02_CMI_ETA-06-0147_CMI_EN_Rev10.pdf") == ["cmi", "eta", "en", "cmx", "pt"]
    assert suggest_topics("Notes 2024.pdf") == []
    root = tmp_path / "eta"
    root.mkdir()
    (root / "02_CMI_ETA-06-0147_CMI_EN_Rev10.md").write_text("# CMI\ntext")
    (root / "03_CME_ETA-07-0168_CME_EN_Rev6.md").write_text("# CME\ntext")
    (root / "Notes 2024.md").write_text("# General\ntext")
    service = make_service(tmp_path / "d")
    service.blobs = NoBlobStore()
    m = Manager(service, root)
    r = rows(m)
    assert r["02_CMI_ETA-06-0147_CMI_EN_Rev10.md"]["suggested_topics"] == ["cmi", "eta", "en", "cmx", "pt"]
    assert "suggested_topics" not in r["Notes 2024.md"]
    assert m.set_topics_bulk(list(r), suggested=True) == 2
    r = rows(m)
    assert r["03_CME_ETA-07-0168_CME_EN_Rev6.md"]["topics"] == ["cme", "cmx", "en", "eta", "pt"]
    assert "suggested_topics" not in r["03_CME_ETA-07-0168_CME_EN_Rev6.md"]
    client = TestClient(create_manager_app(m))
    assert client.post("/api/topics", json={"paths": ["Notes 2024.md"], "topics": "cmx, misc"}).json() == {"changed": 1}
    assert rows(m)["Notes 2024.md"]["topics"] == ["cmx", "misc"]
    files = {f["path"]: f for f in m.state()["files"]}
    assert files["Notes 2024.md"]["unknown_topics"] == ["misc"]  # not in the tag list: flagged
    assert (tmp_path / "d" / "bbr-taxonomy.json").exists()  # editable copy made on first run
    service.index.close()


def test_taxonomy_file_edits_apply_and_bad_edits_keep_last_list(tmp_path):
    import json as _json
    import os
    import time

    from bbr_mcp.taxonomy import Taxonomy

    t = Taxonomy.for_data_dir(tmp_path)
    assert "cmi" in t.tags and t.summary()["groups"][0]["id"] == "product"
    data = _json.loads((tmp_path / "bbr-taxonomy.json").read_text())
    data["tags"]["kappa"] = {"group": "product", "label": "Kappa", "aliases": ["kappa"]}
    (tmp_path / "bbr-taxonomy.json").write_text(_json.dumps(data))
    os.utime(tmp_path / "bbr-taxonomy.json", (time.time() + 5, time.time() + 5))
    t.reload()
    assert t.suggest("For-Kappa-CMG_PL2.pdf")[:2] == ["cmg", "kappa"]
    (tmp_path / "bbr-taxonomy.json").write_text("{broken")
    os.utime(tmp_path / "bbr-taxonomy.json", (time.time() + 10, time.time() + 10))
    t.reload()
    assert "kappa" in t.tags and t.error


def test_exclude_and_include_again(setup):
    m, service, root = setup
    (root / "cmi" / "draft.md").write_text("# Draft\nnot for the index")
    path = "cmi/BBR-CMI-TD-001_Rev C.md"
    r = m.exclude(["cmi/draft.md", path])
    assert r == {"changed": 2, "removed": 1}
    st = rows(m)
    assert st["cmi/draft.md"]["status"] == "excluded" and st[path]["status"] == "excluded"
    assert "cmi/draft.md" not in m.pending_paths() and not service.index.list_documents()
    assert m.history(path)[0]["detail"] == "removed from the index too"
    m.exclude([path], on=False)
    assert rows(m)[path]["status"] == "new" and m.history(path)[0]["event"] == "included again"
    client = TestClient(create_manager_app(m))
    assert client.post("/api/exclude", json={"paths": [path]}).json()["changed"] == 1
    assert rows(m)[path]["status"] == "excluded"
