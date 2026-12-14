"""Tag list editor: validation, backups, and renames/merges/deletes applied to files and index."""
import json

import pytest
from starlette.testclient import TestClient

from bbr_mcp.blobstore import NoBlobStore
from bbr_mcp.manager import Manager, create_manager_app

from conftest import make_service


@pytest.fixture
def m(tmp_path):
    root = tmp_path / "docs"
    (root / "cmi").mkdir(parents=True)
    (root / "fixed").mkdir()
    (root / "cmi" / "manual.md").write_text("# CMI\nEdge distance 210 mm.")
    (root / "general.md").write_text("# General\nAbout BBR.")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "flyer.md").write_text("# Flyer\nStay cables.")
    service = make_service(tmp_path / "data")
    service.blobs = NoBlobStore()
    manager = Manager(service, root)
    manager.add_source(str(tmp_path / "other"), mode="fixed", topics="stay-cable, brochure")
    manager.set_file_topics("general.md", "general-knowledge, cmx")
    manager.start_index_job(None); manager.wait()
    yield manager
    service.index.close()


def tags_of(m):
    return {r["path"]: r["topics"] for r in m.scan()}, {r["path"]: r["status"] for r in m.scan()}


def test_add_edit_validate_and_backup(m, tmp_path):
    m.edit_tags("add", {"tag": "kappa", "label": "Kappa", "group": "product", "aliases": "kappa, kappa anchor", "implies": "cmg"})
    assert m.taxonomy.tags["kappa"]["implies"] == ["cmg"] and m.taxonomy.suggest("For-Kappa.pdf")[:1] == ["kappa"]
    backups = list((tmp_path / "data" / "taxonomy-backups").glob("*.json"))
    assert len(backups) == 1
    with pytest.raises(ValueError, match="lowercase"):
        m.edit_tags("add", {"tag": "Bad Tag!", "group": "product"})
    with pytest.raises(ValueError, match="already"):
        m.edit_tags("add", {"tag": "kappa", "group": "product"})
    with pytest.raises(ValueError, match="not in the list"):
        m.edit_tags("edit", {"tag": "kappa", "implies": "nothing-like-this"})
    m.edit_tags("edit", {"tag": "kappa", "group": "application", "label": "Kappa anchors"})
    assert m.taxonomy.tags["kappa"]["group"] == "application"
    gid = m.edit_tags("add-group", {"label": "Region"})["group"]
    m.edit_tags("add", {"tag": "europe", "group": gid})
    with pytest.raises(ValueError, match="Move or delete"):
        m.edit_tags("delete-group", {"group": gid})


def test_rename_updates_files_and_index_without_reembedding(m):
    before = m.service.index.conn.execute("SELECT count(*) FROM passages").fetchone()[0]
    r = m.edit_tags("rename", {"tag": "cmi", "to": "cona-cmi"})
    assert r["files"] == 1
    topics, status = tags_of(m)
    assert topics["cmi/manual.md"] == ["cona-cmi"] and status["cmi/manual.md"] == "indexed"
    assert "cona-cmi" in m.taxonomy.tags and "cmi" not in m.taxonomy.tags
    assert "cmi" in m.taxonomy.tags["cona-cmi"]["aliases"]  # old file names still suggest it
    assert m.service.index.conn.execute("SELECT count(*) FROM passages").fetchone()[0] == before
    assert m.history("cmi/manual.md")[0]["detail"] == "tag cmi renamed to cona-cmi"
    hit = m.service.search(m.admin, "edge distance", topic="cona-cmi")
    assert hit and hit[0]["source"] == "cmi/manual.md"


def test_merge_and_delete(m):
    m.edit_tags("merge", {"tag": "brochure", "to": "datasheet"})
    topics, status = tags_of(m)
    assert topics["other/flyer.md"] == ["datasheet", "stay-cable"] and status["other/flyer.md"] == "indexed"
    assert "brochure" in m.taxonomy.tags["datasheet"]["aliases"]
    with pytest.raises(ValueError, match="Merge"):
        m.edit_tags("rename", {"tag": "cmx", "to": "pt"})
    assert m.edit_tags("delete", {"tag": "cmx"})["files"] == 1
    topics, status = tags_of(m)
    assert topics["general.md"] == ["general-knowledge"] and status["general.md"] == "indexed"
    assert all("cmx" not in e["implies"] for e in m.taxonomy.tags.values())


def test_admin_route(m):
    client = TestClient(create_manager_app(m))
    assert client.post("/api/admin/tags", json={"action": "add", "tag": "rfq2", "group": "business"}).status_code == 200
    r = client.post("/api/admin/tags", json={"action": "rename", "tag": "rfq2", "to": ""})
    assert r.status_code == 400
    state = client.get("/api/state").json()
    assert state["tag_usage"]["stay-cable"] == 1
