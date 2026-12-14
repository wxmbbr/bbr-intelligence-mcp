"""Publish: the manager's local index is copied to the shared index without re-embedding."""

import json
import os

import pytest

from conftest import ADMIN, CMI_MANUAL, make_service, seed
from test_service import reader

from bbr_mcp.blobstore import LocalBlobStore
from bbr_mcp.embeddings import LocalHashEmbedder
from bbr_mcp.index.sqlite import SQLiteIndex
from bbr_mcp.publish import SourceFiles, publish
from bbr_mcp.service import KnowledgeService


class CountingEmbedder(LocalHashEmbedder):
    calls = 0

    def embed(self, texts):
        CountingEmbedder.calls += len(texts)
        return super().embed(texts)


def targets(tmp_path):
    yield "sqlite", lambda: SQLiteIndex(tmp_path / "shared.sqlite3", 256)
    if os.environ.get("BBR_TEST_DATABASE_URL"):
        import psycopg

        from bbr_mcp.index.postgres import PostgresIndex

        with psycopg.connect(os.environ["BBR_TEST_DATABASE_URL"], autocommit=True) as conn:
            conn.execute("DROP TABLE IF EXISTS passages, documents, api_keys")
        yield "postgres", lambda: PostgresIndex(os.environ["BBR_TEST_DATABASE_URL"], 256)


@pytest.fixture(params=["sqlite", "postgres"])
def target(request, tmp_path):
    for name, factory in targets(tmp_path):
        if name == request.param:
            index = factory()
            yield index
            index.close()
            return
    pytest.skip("no test Postgres")


def serving(tmp_path, index):
    """A server over the published index, with an embedder that counts calls."""
    svc = make_service(tmp_path / "server")
    svc.index.close()
    return KnowledgeService(svc.settings, index, LocalBlobStore(tmp_path / "server-originals"), CountingEmbedder(256))


def test_publish_copies_and_search_works(tmp_path, target):
    local = make_service(tmp_path / "mac")
    seed(local)
    stats = publish(local.index, target)
    assert stats["published"] == 3 and stats["passages_copied"] == local.index.count_passages()
    assert target.count_passages() == local.index.count_passages()
    server = serving(tmp_path, target)
    CountingEmbedder.calls = 0
    hits = server.search(reader("beta"), "edge distance for CMI-BT 0.6-15", topic="cmi")
    assert hits[0]["page"] == 4 and hits[0]["source"] == "cmi/CMI manual.md"
    assert CountingEmbedder.calls == 1  # only the question was embedded, no document

    # second run: nothing to do
    again = publish(local.index, target)
    assert again["unchanged"] == 3 and again["published"] == 0 and again["passages_copied"] == 0

    # a Swiss deployment serves only region "ch": publishing can stamp it without new passages
    swiss = publish(local.index, target, region="ch")
    assert swiss["updated"] == 3 and swiss["passages_copied"] == 0
    assert {d["region"] for d in target.list_documents()} == {"ch"}


def test_publish_changes_retags_and_prune(tmp_path, target):
    local = make_service(tmp_path / "mac")
    seed(local)
    publish(local.index, target)
    before = target.count_passages()

    local.ingest(ADMIN, "cmi/CMI manual.md", CMI_MANUAL.replace("210 mm", "230 mm").encode(), "cmi,cmx", "network")
    local.ingest(ADMIN, "stay-cable/Saddle.md", b"# Stay cable saddle\nThe stay cable saddle guides strands over "
                 b"the pylon. Fatigue tested to two million cycles.\n", "stay-cable,saddle", "network")
    local.delete(ADMIN, "cmi/Acme site notes.md", "acme")
    stats = publish(local.index, target, dry_run=True)
    assert stats["published"] == 1 and stats["updated"] == 1 and stats["only_in_target"] == 1
    assert target.count_passages() == before  # dry run changed nothing

    stats = publish(local.index, target)
    assert stats["published"] == 1 and stats["updated"] == 1 and stats["only_in_target"] == 1
    server = serving(tmp_path, target)
    assert "230 mm" in server.search(reader("x"), "CMI-BT 0.6-15 edge", topic="cmi")[0]["text"]
    saddle = [d for d in target.list_documents() if d["path"] == "stay-cable/Saddle.md"][0]
    assert sorted(saddle["topics"]) == ["saddle", "stay-cable"]

    stats = publish(local.index, target, prune=True)
    assert stats["removed"] == 1
    assert target.count_passages() == local.index.count_passages()


def test_publish_refuses_other_dimensions(tmp_path):
    local = make_service(tmp_path / "mac")
    seed(local)
    other = SQLiteIndex(tmp_path / "shared.sqlite3", 1536)
    other.dim = 1536
    stats = publish(local.index, other)
    assert stats["skipped"] == 3 and "dimensions" in stats["problems"][0]
    assert other.count_passages() == 0


def test_publish_uploads_originals_from_source_folders(tmp_path):
    first = tmp_path / "docs"
    (first / "cmi").mkdir(parents=True)
    (first / "cmi" / "CMI manual.md").write_text(CMI_MANUAL)
    drawings = tmp_path / "drawings"
    drawings.mkdir()
    (drawings / "Saddle.md").write_text("# Saddle\nsaddle text")
    local = make_service(tmp_path / "mac")
    (tmp_path / "mac" / "sources.json").write_text(json.dumps({"sources": [
        {"id": "a", "path": str(first), "prefix": ""},
        {"id": "b", "path": str(drawings), "prefix": "drawings"},
    ]}))
    local.ingest(ADMIN, "cmi/CMI manual.md", (first / "cmi" / "CMI manual.md").read_bytes(), "cmi", "network")
    local.ingest(ADMIN, "drawings/Saddle.md", (drawings / "Saddle.md").read_bytes(), "stay-cable", "network")
    local.ingest(ADMIN, "gone/Old.md", b"# Old\nold text", "cmi", "network")
    store = LocalBlobStore(tmp_path / "bucket")
    target = SQLiteIndex(tmp_path / "shared.sqlite3", 256)
    stats = publish(local.index, target, originals=store, files=SourceFiles(tmp_path / "mac"))
    assert stats["originals_uploaded"] == 2 and stats["originals_missing"] == 1
    doc = [d for d in target.list_documents() if d["path"] == "drawings/Saddle.md"][0]
    assert store.get(doc["blob_key"]) == b"# Saddle\nsaddle text"
    assert publish(local.index, target, originals=store, files=SourceFiles(tmp_path / "mac"))["originals_uploaded"] == 0
