import pytest

from bbr_mcp.auth import AuthError, Principal, authenticate
from bbr_mcp.service import KnowledgeService

from conftest import ADMIN, CMI_MANUAL


def reader(company, topics=None):
    return Principal("k", f"user@{company}", company, "reader", topics)


def test_exact_product_code_ranks_first(service):
    hits = service.search(reader("beta"), "edge distance for CMI-BT 0.6-15", topic="cmi")
    assert hits[0]["page"] == 4
    assert "0.6-15" in hits[0]["text"]
    assert hits[0]["source"] == "cmi/CMI manual.md"
    assert hits[0]["match"] in ("hybrid", "keyword")
    assert hits[0]["region"] == "eu"


def test_topic_limits_search_to_its_documents(service):
    hits = service.search(reader("beta"), "strands saddle anchorage", topic="stay-cable", limit=10)
    assert {h["source"] for h in hits} == {"stay-cable/Saddle.md"}
    assert service.search(reader("beta"), "saddle", topic="mrr") == []


def test_member_company_separation(service):
    acme = {h["source"] for h in service.search(reader("acme"), "Rhine bridge CMI-BT 0.6-15", limit=20)}
    beta = {h["source"] for h in service.search(reader("beta"), "Rhine bridge CMI-BT 0.6-15", limit=20)}
    assert "cmi/Acme site notes.md" in acme
    assert "cmi/Acme site notes.md" not in beta
    assert {t["topic"] for t in service.list_topics(reader("beta"))} == {"cmi", "cmx", "stay-cable"}


def test_topic_restricted_key(service):
    cmi_only = reader("beta", ("cmi",))
    assert all("cmi" in h["topics"] for h in service.search(cmi_only, "saddle strands", limit=20))
    with pytest.raises(AuthError):
        service.search(cmi_only, "saddle", topic="stay-cable")


def test_reupload_replaces_and_retag_does_not_reembed(service):
    first = service.ingest(ADMIN, "cmi/CMI manual.md", CMI_MANUAL.encode(), "cmi,cmx", "network")
    assert first["status"] == "unchanged"
    retag = service.ingest(ADMIN, "cmi/CMI manual.md", CMI_MANUAL.encode(), "cmi,cmx,anchors", "network")
    assert retag["status"] == "retagged"
    before = service.index.count_passages()
    new = CMI_MANUAL.replace("210 mm", "230 mm")
    assert service.ingest(ADMIN, "cmi/CMI manual.md", new.encode(), "cmi", "network")["status"] == "indexed"
    assert service.index.count_passages() == before  # old revision removed
    text = " ".join(h["text"] for h in service.search(reader("x"), "CMI-BT 0.6-15 edge distance", limit=3))
    assert "230 mm" in text and "210 mm" not in text


def test_failed_indexing_keeps_previous_version(service, monkeypatch):
    def broken(texts):
        raise RuntimeError("embedding service down")

    monkeypatch.setattr(service.embedder, "embed", broken)
    with pytest.raises(RuntimeError):
        service.ingest(ADMIN, "cmi/CMI manual.md", b"# New\nreplacement text", "cmi", "network")
    monkeypatch.undo()
    hits = service.search(reader("x"), "CMI-BT 0.6-15", topic="cmi")
    assert any("fifteen strands" in h["text"] for h in hits)


def test_editor_rules(service):
    editor = Principal("e", "ed@acme", "acme", "editor", None)
    service.ingest(editor, "cmi/acme.txt", b"Acme only text about CMI.", "cmi")
    with pytest.raises(AuthError):
        service.ingest(editor, "cmi/x.txt", b"text", "cmi", company="network")
    with pytest.raises(AuthError):
        service.ingest(reader("acme"), "cmi/x.txt", b"text", "cmi")
    assert service.delete(editor, "cmi/acme.txt") is True


def test_bad_paths_and_types_are_rejected(service):
    for path in ("../../etc/passwd", "evil.exe", ""):
        with pytest.raises(ValueError):
            service.ingest(ADMIN, path, b"x", "cmi", "network")
    stored = service.ingest(ADMIN, "../cmi/./ok.md", b"# ok\nfine", "cmi", "network")
    assert stored["document"]["path"] == "cmi/ok.md"


def test_other_region_documents_are_not_served(service):
    doc = next(d for d in service.index.list_documents() if d["path"] == "stay-cable/Saddle.md")
    doc["region"] = "cn"
    service.index.save_document(doc)
    assert service.search(reader("x"), "saddle", topic="stay-cable") == []


def test_reindex_rebuilds_from_originals(service):
    before = service.search(reader("x"), "CMI-BT 0.6-15", topic="cmi")[0]["text"]
    assert service.reindex()["reindexed"] == 3
    assert service.search(reader("x"), "CMI-BT 0.6-15", topic="cmi")[0]["text"] == before


def test_service_key_acts_for_named_user(service, keys):
    p = authenticate(service.index, f"Bearer {keys['portal']}",
                     {"x-bbr-user": "lena@acme.com", "x-bbr-company": "acme"})
    assert (p.user, p.company, p.role) == ("lena@acme.com", "acme", "reader")
    with pytest.raises(AuthError):
        authenticate(service.index, f"Bearer {keys['portal']}", {})
    with pytest.raises(AuthError):
        authenticate(service.index, "Bearer bbr_000000000000_" + "x" * 40, {})
    with pytest.raises(AuthError):
        authenticate(service.index, keys["admin"], {})  # missing "Bearer"


def test_search_falls_back_to_keywords_when_embedding_fails(service, monkeypatch):
    def down(texts):
        raise ConnectionError("embedding API unreachable")
    monkeypatch.setattr(service.embedder, "embed", down)
    hits = service.search(reader("beta"), "edge distance for CMI-BT 0.6-15", topic="cmi")
    assert hits and hits[0]["page"] == 4
    assert all(h["match"] == "keyword" for h in hits)
