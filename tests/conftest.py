import os

import pytest

from bbr_mcp.auth import ANY_COMPANY, Principal, create_key
from bbr_mcp.blobstore import LocalBlobStore
from bbr_mcp.config import Settings
from bbr_mcp.embeddings import LocalHashEmbedder
from bbr_mcp.index.sqlite import SQLiteIndex
from bbr_mcp.service import KnowledgeService

CMI_MANUAL = """# CMI-BT anchorage
<!-- PAGE: 3 -->
## Anchor head CMI-BT 0.6-12
The CMI-BT 0.6-12 anchorage holds twelve strands. Minimum edge distance 180 mm.
<!-- PAGE: 4 -->
## Anchor head CMI-BT 0.6-15
The CMI-BT 0.6-15 anchorage holds fifteen strands. Minimum edge distance 210 mm.
<!-- PAGE: 5 -->
## Installation
Install the wedge plate before stressing. Corrosion protection grease fills the cap.
"""

STAY_CABLE = """# Stay cable saddle
The stay cable saddle guides strands over the pylon. Fatigue tested to two million cycles.
"""


def make_service(tmp_path, backend="sqlite"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    settings = Settings()
    settings.data_dir = tmp_path
    settings.embedding_dim = 256
    embedder = LocalHashEmbedder(256)
    if backend == "postgres":
        from bbr_mcp.index.postgres import PostgresIndex

        index = PostgresIndex(os.environ["BBR_TEST_DATABASE_URL"], 256)
    else:
        index = SQLiteIndex(tmp_path / "index.sqlite3", 256)
    return KnowledgeService(settings, index, LocalBlobStore(tmp_path / "originals"), embedder)


ADMIN = Principal("test", "admin", ANY_COMPANY, "admin", None)


def seed(service):
    service.ingest(ADMIN, "cmi/CMI manual.md", CMI_MANUAL.encode(), "cmi,cmx", "network")
    service.ingest(ADMIN, "stay-cable/Saddle.md", STAY_CABLE.encode(), "stay-cable", "network")
    service.ingest(ADMIN, "cmi/Acme site notes.md",
                   b"# Acme notes\nAcme uses CMI-BT 0.6-15 on the Rhine bridge project.", "cmi", "acme")


@pytest.fixture
def service(tmp_path):
    svc = make_service(tmp_path)
    seed(svc)
    yield svc
    svc.index.close()


@pytest.fixture
def keys(service):
    out = {}
    for name, kwargs in {
        "admin": dict(user="admin@bbr", company="*", role="admin"),
        "acme_reader": dict(user="ana@acme", company="acme", role="reader"),
        "beta_reader": dict(user="bo@beta", company="beta", role="reader"),
        "acme_editor": dict(user="ed@acme", company="acme", role="editor"),
        "cmi_only": dict(user="cmi@beta", company="beta", role="reader", topics="cmi"),
        "portal": dict(user="portal", company="*", role="service"),
    }.items():
        out[name], _ = create_key(service.index, **kwargs)
    return out
