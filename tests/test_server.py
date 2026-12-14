import json

import httpx
import pytest
from starlette.testclient import TestClient

from bbr_mcp.server import create_app
from bbr_mcp.sync import sync_folder


@pytest.fixture
def client(service):
    with TestClient(create_app(service)) as c:
        yield c


def auth(key, **extra):
    return {"Authorization": f"Bearer {key}", **extra}


def mcp_call(client, key, name, arguments=None, **headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}}}
    r = client.post("/mcp", json=body, headers={
        **auth(key, **headers), "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": "2025-06-18"})
    return r


def tool_result(response):
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert not result.get("isError"), result
    if "structuredContent" in result:
        value = result["structuredContent"]
        return value.get("result", value)
    return json.loads(result["content"][0]["text"])


def test_health_is_open_and_api_needs_a_key(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/topics").status_code == 401
    assert client.post("/mcp", json={}).status_code == 401
    assert client.get("/api/topics", headers=auth("bbr_aaaaaaaaaaaa_" + "x" * 40)).status_code == 401


def test_mcp_tools_list_and_search(client, keys):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                    headers={**auth(keys["acme_reader"]), "Accept": "application/json, text/event-stream",
                             "MCP-Protocol-Version": "2025-06-18"})
    names = {t["name"] for t in r.json()["result"]["tools"]}
    assert {"search_bbr_documents", "list_bbr_topics", "list_bbr_documents"} <= names

    hits = tool_result(mcp_call(client, keys["acme_reader"], "search_bbr_documents",
                                {"question": "CMI-BT 0.6-15 edge distance", "topic": "cmi"}))
    assert hits[0]["page"] == 4 and hits[0]["source"] == "cmi/CMI manual.md"


def test_mcp_respects_company_and_topic_limits(client, keys):
    question = {"question": "Rhine bridge", "limit": 20}
    beta = tool_result(mcp_call(client, keys["beta_reader"], "search_bbr_documents", question))
    assert all(h["company"] != "acme" for h in beta)
    portal = tool_result(mcp_call(client, keys["portal"], "search_bbr_documents", question,
                                  **{"X-BBR-User": "ana@acme.com", "X-BBR-Company": "acme"}))
    assert any(h["company"] == "acme" for h in portal)
    denied = mcp_call(client, keys["cmi_only"], "search_bbr_documents", {"question": "x", "topic": "stay-cable"})
    assert denied.json()["result"]["isError"] is True


def test_upload_list_delete_over_api(client, keys):
    files = {"file": ("note.md", b"# Grout\nCMI ducts are grouted after stressing.", "text/markdown")}
    r = client.post("/api/documents", headers=auth(keys["acme_editor"]),
                    data={"path": "cmi/grout.md", "topics": "cmi"}, files=files)
    assert r.status_code == 201, r.text
    assert r.json()["document"]["company"] == "acme"
    r = client.post("/api/documents", headers=auth(keys["acme_reader"]), data={"path": "cmi/x.md"}, files=files)
    assert r.status_code == 403
    listed = client.get("/api/documents?topic=cmi", headers=auth(keys["acme_reader"])).json()
    assert "cmi/grout.md" in {d["path"] for d in listed}
    r = client.delete("/api/documents", params={"path": "cmi/grout.md"}, headers=auth(keys["acme_editor"]))
    assert r.json() == {"deleted": True}


def test_sync_folder_uploads_changes_and_prunes(client, keys, tmp_path):
    root = tmp_path / "docs"
    (root / "cmi").mkdir(parents=True)
    (root / "cmi" / "a.md").write_text("# A\nCMI anchor A.")
    (root / "cmi" / "~$lock.docx").write_text("x")
    (root / "notes.txt").write_text("untagged note")
    (root / "bbr-topics.json").write_text('{"cmi": ["cmi", "cmx"]}')
    logs = []
    first = sync_folder(root, "http://testserver", keys["acme_editor"], client=client, log=logs.append)
    assert first["uploaded"] == 2 and first["failed"] == 0
    docs = {d["path"]: d for d in client.get("/api/documents", headers=auth(keys["acme_editor"])).json()}
    assert docs["cmi/a.md"]["topics"] == ["cmi", "cmx"]
    assert sync_folder(root, "http://testserver", keys["acme_editor"], client=client, log=logs.append)["unchanged"] == 2
    (root / "cmi" / "a.md").unlink()
    (root / "cmi" / "b.md").write_text("# B\nCMI anchor B.")
    third = sync_folder(root, "http://testserver", keys["acme_editor"], prune=True, client=client, log=logs.append)
    # a.md and the seeded "cmi/Acme site notes.md" are gone locally; the untagged root folder stays
    assert third["uploaded"] == 1 and third["deleted"] == 2
    left = {d["path"] for d in client.get("/api/documents", headers=auth(keys["acme_editor"])).json()
            if d["company"] == "acme"}
    assert left == {"cmi/b.md", "notes.txt"}


def test_original_file_for_preview_respects_access(client, keys):
    files = {"file": ("grout.md", b"# Grout\nCMI ducts are grouted after stressing.", "text/markdown")}
    doc = client.post("/api/documents", headers=auth(keys["acme_editor"]),
                      data={"path": "cmi/grout.md", "topics": "cmi"}, files=files).json()["document"]
    r = client.get("/api/documents/original", params={"doc_id": doc["doc_id"]}, headers=auth(keys["acme_reader"]))
    assert r.status_code == 200 and r.content.startswith(b"# Grout")
    assert 'filename="grout.md"' in r.headers["content-disposition"]
    assert r.headers["content-type"].startswith("text/markdown")
    # another company's key cannot fetch it, and cannot tell that it exists
    other = next(k for name, k in keys.items() if not name.startswith("acme") and "admin" not in name)
    r = client.get("/api/documents/original", params={"doc_id": doc["doc_id"]}, headers=auth(other))
    assert r.status_code == 404
    assert client.get("/api/documents/original", params={"doc_id": "nope"},
                      headers=auth(keys["acme_reader"])).status_code == 404
    assert client.get("/api/documents/original", params={"doc_id": doc["doc_id"]}).status_code == 401
