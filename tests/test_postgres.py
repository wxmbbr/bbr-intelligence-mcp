"""Same behaviour on Postgres + pgvector. Runs only when BBR_TEST_DATABASE_URL is set,
for example with ``docker compose up -d db`` and
BBR_TEST_DATABASE_URL=postgresql://bbr:bbr@127.0.0.1:5432/bbr
"""

import os

import pytest

from conftest import ADMIN, make_service, seed
from test_service import reader

pytestmark = pytest.mark.skipif(not os.environ.get("BBR_TEST_DATABASE_URL"), reason="no test Postgres")


@pytest.fixture
def pg_service(tmp_path):
    import psycopg

    with psycopg.connect(os.environ["BBR_TEST_DATABASE_URL"], autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS passages, documents, api_keys")
    svc = make_service(tmp_path, backend="postgres")
    seed(svc)
    yield svc
    svc.index.close()


def test_pg_exact_code_topic_and_company(pg_service):
    hits = pg_service.search(reader("beta"), "edge distance for CMI-BT 0.6-15", topic="cmi")
    assert hits[0]["page"] == 4 and hits[0]["match"] in ("hybrid", "keyword")
    assert all(h["company"] != "acme" for h in pg_service.search(reader("beta"), "Rhine bridge", limit=20))
    assert any(h["company"] == "acme" for h in pg_service.search(reader("acme"), "Rhine bridge", limit=20))
    assert {h["source"] for h in pg_service.search(reader("x"), "saddle", topic="stay-cable")} == {"stay-cable/Saddle.md"}


def test_pg_reupload_and_reindex(pg_service):
    before = pg_service.index.count_passages()
    from conftest import CMI_MANUAL

    pg_service.ingest(ADMIN, "cmi/CMI manual.md", CMI_MANUAL.replace("210 mm", "230 mm").encode(), "cmi", "network")
    assert pg_service.index.count_passages() == before
    assert "230 mm" in pg_service.search(reader("x"), "CMI-BT 0.6-15 edge", topic="cmi")[0]["text"]
    assert pg_service.reindex()["reindexed"] == 3
