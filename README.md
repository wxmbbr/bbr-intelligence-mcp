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
pytest -q                       # 30 tests (32 with a test Postgres, see below)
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

## Document manager (local web page)

A page on your own computer to see and manage what is in the index: which files are
new, changed, indexed or failed, their topic tags, and the chunks each file becomes.

```bash
set -a; source .env; set +a            # BBR_EMBEDDING_PROVIDER=openai + OPENAI_API_KEY for real use
bbr-mcp manager "$HOME/BBR Documents"   # open http://127.0.0.1:8100
```

* **Your folder is the master copy.** The first folder level is the topic (`cmi/...` ->
  `cmi`). Extra tags per folder are edited on the page and saved in `bbr-topics.json`;
  tags for a single file are kept in the manager's own manifest.
* **Statuses**: *New*, *Changed* (file hash differs), *Tags changed* (applied without new
  embeddings), *Old model*, *Indexed*, *Failed* (with the reason), *Needs vision*, and
  *Not in folder* (still indexed, file deleted locally).
* **Actions**: index everything new or changed, index / re-index / remove selected files,
  preview chunks with a token and cost estimate (nothing is embedded), try a search.
  *Remove* takes a file out of the index; it never deletes your file.
* **Same index as the MCP server.** The page calls the same ingest code as `bbr-mcp serve`
  and writes to the same `BBR_DATA_DIR`, so the portal finds what you index here.
  A copy of each indexed original is kept under `BBR_DATA_DIR/originals` so the index can be
  rebuilt (for example on a new model) without your folder.
* **One model per collection.** The model name and size are stored with every document.
  If you change `BBR_EMBEDDING_MODEL` or `BBR_EMBEDDING_DIM`, indexing pauses and the page
  offers one button to re-embed everything with the new model. Or start a second
  collection by pointing `BBR_DATA_DIR` elsewhere (this is how a later Ollama/local backup
  would run beside OpenAI).
* **File types**: PDF, Word (.docx), PowerPoint (.pptx, one page per slide, speaker notes
  included), Markdown and text. With `BBR_VISION_MODEL` set, photos and drawings
  (.png/.jpg/.webp) and PDFs without a text layer are described by a vision model first;
  the description is cached in `BBR_DATA_DIR/descriptions` and embedded as text.
* It listens on 127.0.0.1 only, has no login, and refuses requests from other web sites.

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
  extract.py     PDF / Word / PowerPoint / Markdown / text -> passages with page and section
  vision.py      optional: photos, drawings, scanned PDFs -> text via a vision model
  manager.py     local document manager page (bbr-mcp manager) + its manifest
  manager_static/ the page itself (HTML, CSS, JS; no build step)
  embeddings.py  OpenAI-compatible or offline embeddings
  blobstore.py   originals: local folder or S3-compatible bucket
  index/         SQLite (FTS5 + NumPy) and Postgres (pgvector + full text) back-ends
  sync.py        local folder -> server
  cli.py         bbr-mcp command
```

## Not yet

Background indexing jobs for very large files, OCR without a vision model, an embedding
backup on a local model (Ollama, as a second collection),
single sign-on (OIDC) in place of API keys, an evaluation set of real CMI questions, and a
graph layer (Neo4j).
