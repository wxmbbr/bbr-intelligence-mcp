# BBR Intelligence MCP

The knowledge gateway of the BBR Intelligence Platform. Portal tools (for example the
CMX CMI System pilot) ask this server for evidence from BBR documents over
[MCP](https://modelcontextprotocol.io) and get back cited passages: file, page, section.
The Knowledge Base itself stays behind this server; portal users never see or browse it.

It succeeds the trial server `wxmbbr/bbr-knowledge-hub-trial` and keeps its tool name
`search_bbr_documents` and its result fields (`source`, `page`, `section`, `text`), so the
portal works with either.

## What is new compared with the trial

| | Trial Knowledge Hub | This server |
|---|---|---|
| Document sets | one shared collection | **topic tags** per document (`cmi`, `cmx`, `stay-cable`...); each portal tool searches only its own set |
| Search | vector only | **hybrid**: keyword (BM25 / Postgres full text) + vector, fused and re-ranked so exact product codes such as `CMI-BT 0.6-15` win |
| Access | one shared token | **per-user API keys** with roles, topic limits and **member-company separation**; one portal *service* key acts for each signed-in user |
| Originals | on the Render disk next to the index | **separate master storage** (local folder or any S3-compatible bucket); the index can be rebuilt with `bbr-mcp reindex` |
| Scale | Chroma on one disk | SQLite for a laptop or pilot, **Postgres + pgvector** for production (~500 users, 500 GB) |
| Updates | manual upload in /admin | **`bbr-mcp sync`** from your local document folder (only changed files) |
| Data location | not recorded | every document records its **region** (`eu`, `ch`, `cn`); a server only serves its own region |
| Hosting | Render only | cloud-neutral: plain Python or Docker on a laptop, Render, AWS or Huawei Cloud |

## Quick start (laptop, no cloud, no API key)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # defaults: SQLite index, local originals, offline embeddings
set -a; source .env; set +a

# an admin key for you, and a reader key for the portal
bbr-mcp create-key --user you@bbr --company '*' --role admin
bbr-mcp create-key --user portal --company '*' --role service --label "BBR portal"

# add documents: the first folder level is the topic
bbr-mcp ingest "$HOME/BBR Documents/cmi/CMI manual.pdf" --path "cmi/CMI manual.pdf" --topics cmi,cmx
bbr-mcp serve                   # http://127.0.0.1:8000/mcp
pytest -q                       # 21 tests (23 with a test Postgres, see below)
```

The `local` embedding provider works offline and is fine for trying things out. For real
search quality set `BBR_EMBEDDING_PROVIDER=openai` and `OPENAI_API_KEY` (or an
OpenAI-compatible provider via `OPENAI_BASE_URL`), then run `bbr-mcp reindex`.

## MCP tools

| Tool | Arguments | Returns |
|---|---|---|
| `search_bbr_documents` | `question`, optional `topic`, `limit` (1-20) | passages: `source, page, section, text, topics, company, region, match, score` |
| `list_bbr_topics` | none | topics the caller may search, with document counts |
| `list_bbr_documents` | optional `topic` | documents the caller may search |

Endpoint: `POST /mcp` (Streamable HTTP, stateless, JSON responses), header
`Authorization: Bearer bbr_...`. The same functions are available as a JSON API for scripts:
`GET /api/search?q=&topic=&limit=`, `GET /api/topics`, `GET/POST/DELETE /api/documents`,
`GET /api/whoami`. `GET /health` is open.

## Access model

* **Companies.** Every document belongs to one company slug. Documents of the shared
  company `network` are readable by all BBR network members; documents of a member company
  (for example `bbr-vt`) only by that company's keys.
* **Roles.** `reader` searches; `editor` also uploads and deletes its own company's
  documents; `admin` can do everything for every company; `service` is for the portal.
* **The portal.** One `service` key. On every call the portal names the signed-in person in
  `X-BBR-User` and their company in `X-BBR-Company`; the call then runs as that person
  (reader rights, their company). A service key created with `--company bbr-vt` can only act
  for `bbr-vt`.
* **Topic limits.** `--topics cmi,cmx` on a key restricts it to those topics.
* Keys are stored as SHA-256 hashes and shown only once. `bbr-mcp list-keys`,
  `bbr-mcp revoke-key <id>`.

## Keeping documents in sync from your Mac

Your local folder stays the master copy. Layout:

```
BBR Documents/
  cmi/            -> topic "cmi"
  stay-cable/     -> topic "stay-cable"
  bbr-topics.json -> optional extra tags, e.g. {"cmi": ["cmi", "cmx"]}
```

```bash
export BBR_MCP_URL=http://127.0.0.1:8000 BBR_MCP_KEY=bbr_...   # an editor or admin key
bbr-mcp sync "$HOME/BBR Documents" --company network --dry-run      # show what would change
bbr-mcp sync "$HOME/BBR Documents" --company network                # upload new and changed files
bbr-mcp sync "$HOME/BBR Documents" --company network --prune        # also remove deleted files
```

Unchanged files are skipped (SHA-256). Changing only a file's topics re-tags it without
re-embedding. A re-upload replaces the old version only after the new one is fully indexed,
so searches never see a half-indexed document.

## Production layout (when you are ready, nothing is deployed yet)

* **Index**: managed Postgres 15+ with pgvector (`BBR_INDEX_BACKEND=postgres`,
  `DATABASE_URL`). Tables are created on start. Works with AWS RDS, Huawei RDS for
  PostgreSQL, Render Postgres, or Swiss/EU hosts.
* **Originals**: an S3-compatible bucket in the chosen region (`BBR_BLOB_BACKEND=s3`). For
  Huawei OBS or a Swiss provider set `BBR_S3_ENDPOINT_URL`. Turn on bucket encryption and
  versioning in the provider's console.
* **Region**: set `BBR_DATA_REGION` (`eu`, `ch`, `cn`). Run one deployment per region if
  China data must stay in China.
* **Container**: `docker build .`; `docker compose up` runs the server with Postgres +
  pgvector locally. Set `BBR_PUBLIC_HOSTS` to the public host name.

## Tests

`pytest -q` runs everything against SQLite. To include the Postgres + pgvector tests:

```bash
docker compose up -d db
BBR_TEST_DATABASE_URL=postgresql://bbr:bbr@127.0.0.1:5432/bbr pytest -q
```

GitHub Actions runs both on every push.

## Code map

```
src/bbr_mcp/
  server.py      MCP tools, JSON API, authentication middleware
  service.py     ingest, search, list, delete, reindex (transport-independent)
  auth.py        API keys, roles, service keys, topic limits
  ranking.py     topic tags, safe keyword queries, rank fusion + re-rank (shared with the trial)
  extract.py     PDF / Word / Markdown / text -> passages with page and section
  embeddings.py  OpenAI-compatible or offline embeddings
  blobstore.py   originals: local folder or S3-compatible bucket
  index/         SQLite (FTS5 + NumPy) and Postgres (pgvector + full text) back-ends
  sync.py        local folder -> server
  cli.py         bbr-mcp command
```

## Not yet

Background indexing jobs for very large files, OCR for scanned PDFs, an admin web page,
single sign-on (OIDC) in place of API keys, an evaluation set of real CMI questions, and a
graph layer (Neo4j).
