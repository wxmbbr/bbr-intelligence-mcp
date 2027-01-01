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
pytest -q                       # 80 tests (82 with a test Postgres, see below)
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
`GET /api/search?q=&topic=&limit=`, `GET /api/topics`, `GET/POST/DELETE /api/documents`, `GET /api/documents/original?doc_id=` (the stored original, for the portal's in-chat preview; 404 when the caller may not read it or originals are not kept),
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
* **Limit by tool.** A service call may send `X-BBR-Topics: eta,ead`, the tags that the
  person's portal tools cover. Only documents with one of those tags are searched, listed or
  opened. An empty header means no documents.
* **HQ only.** A document tagged `hq-only` is served only to people of `BBR_HQ_COMPANIES`
  (default `bbr-vt-international`), even when it is shared with the whole network.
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

**Start it from the Dock:** drag **`BBR Document Manager.app`** (in this folder) into the
Dock and click it. It starts the manager in the background (no Terminal window) and opens
the page; clicking it while the manager runs offers *Open* or *Stop it*. The log is
`data/manager.log`. Keep the app inside this folder (the Dock keeps a shortcut to it).
If macOS says it cannot check the app, right-click it in Finder, choose *Open*, then *Open*.

**Or with a Terminal window (shows the log):** double-click **`BBR Document Manager.command`** in Finder. The first start
creates `.venv`, installs everything and creates `.env` (add your `OPENAI_API_KEY` there);
then it opens http://127.0.0.1:8100. Close the Terminal window to stop. For a Terminal
shortcut, add this line to `~/.zshrc`:

```bash
alias bbrdocs='"$HOME/Homedevelopment/BBR_Intelligence_Platform/bbr-intelligence-mcp/BBR Document Manager.command"'
```

Or by hand: `set -a; source .env; set +a; bbr-mcp manager "$HOME/BBR Documents"`.

**How documents are cut into passages (best practice built in):**

* about 700 tokens per passage (`BBR_CHUNK_SIZE=2800` characters) with about 11% overlap
  (`BBR_CHUNK_OVERLAP=320`);
* a passage never crosses a heading, PDF page or slide, so every answer can cite
  file, page and section; tables are never cut mid-row (large tables are split between
  rows with the header row repeated);
* Word and PowerPoint are read natively (headings, tables, speaker notes); one slide is
  one passage when it fits. If `Manual.pdf` sits next to `Manual.docx`/`.pptx`, only the
  source file is indexed (status *Source preferred*); keep PDFs for scans, drawings and
  signed final versions;
* PDFs are read with the **BBR PDF Converter** when `BBR_PDF_CONVERTER` points to it
  (PyMuPDF4LLM by default for exact page numbers; `BBR_PDF_CONVERTER_ENGINE=auto|docling|ocr`
  for its other engines; Docling page numbers are approximate), otherwise with pypdf.
  The converter runs with its own `.venv`; results are cached in `BBR_DATA_DIR/converted`;
* large PDFs are processed in parts of `BBR_SPLIT_PAGES=50` pages, with the original page
  numbers kept; the job line shows "part 2 of 6". Files up to `BBR_MAX_FILE_MB=500`.


* **Add folder… / Add files…** open the Finder dialog (or paste a path). Adding only lists
  the files; nothing is embedded until you click *Index all new and changed* or tick some
  files and click *Index selected*. Single files are read in place like folders.
* **Several source folders, read in place.** Add any folders on your computer (on the page,
  or as extra arguments). Nothing is copied: the manager reads the files where they are and
  keeps no second copy (`BBR_BLOB_BACKEND=none` unless you set another). Per folder you
  choose how tags are set:
  * *Subfolders are topics*: `cmi/...` -> `cmi`. Change a subfolder's tags on the page; an
    existing `bbr-topics.json` in the folder is respected.
  * *Same tags for all files*: e.g. a "CMI drawings" folder where every file gets `cmi, cmx`.

  The first folder keeps plain paths (`cmi/manual.pdf`); later folders get a short prefix
  (`cmi-drawings/2025/GA-001.pdf`) so names never clash. Settings are in
  `BBR_DATA_DIR/sources.json`; nothing is written into your folders.
* **Pictures and drawings.** With an OpenAI key, picture description is on by default: every
  photo or drawing (.png/.jpg/.webp) and every PDF page without text (a drawing or scan) is
  described by a vision model (`gpt-6.2-sol`, about $0.01 per picture), and that description
  is embedded with the page number. The page shows the estimated cost before indexing, the
  amount spent, and an on/off switch. Descriptions are cached, so re-indexing is free.
* **Figures inside documents.** Images in Word, PowerPoint and on PDF pages that do have
  text are described too, with the heading and nearby text as context, and the description
  is inserted where the figure is, as `[Figure: ...]`. It is chunked with the surrounding
  text and keeps its page or slide number, so a question about a drawing finds the passage
  that explains it. Icons (under 150 px), images repeated on 3+ pages (logos) and repeats
  of the same image are skipped; every other figure is described (no limit unless you set
`BBR_VISION_MAX_FIGURES`). Documents with many figures are described 4 at a time
(`BBR_VISION_WORKERS`), with progress on the page; each result is cached at once, so an
interrupted run continues where it stopped without paying twice. Preview shows how many
  figures a file has and the cost before anything is sent. `BBR_VISION_FIGURES=off` turns
  only this part off.
* **Tag list.** The controlled list of tags is `BBR_DATA_DIR/bbr-taxonomy.json` (copied from
  `src/bbr_mcp/bbr-taxonomy.json` on first run; `BBR_TAXONOMY` points elsewhere). Groups:
  product/system, application, document type, language. Each tag has a label, aliases
  (looked for in file names to suggest it) and implied tags (`cmi` -> `cmx`). The page shows
  the list with how many files use each tag, and flags tags that are not in it (orange).
  Manage it on the page under **Admin > Tag list**: add, edit, move between groups, rename,
  merge and delete tags, and add groups. Rename, merge and delete also change the tags on
  files, folder settings and indexed documents (tags only, no new embeddings), with a History
  entry; each change keeps a backup in `BBR_DATA_DIR/taxonomy-backups/`.
* **Tags.** Click a file's tags to edit them; tick several files and use *Set tags…*; or
  set them per folder in *Source folders* (*Same tags for all files*). Product codes in file
  names are suggested as tags with one click, from the tag list's aliases.
* **Updating a document.** Just save the new version over the file (same name): it shows as
  *Changed*, and indexing swaps it in one step. Search only ever sees one version: the new
  passages go live together and every old passage is deleted (no leftovers). To use a new
  file instead, click **Replace…** on the indexed file and pick it in Finder: it is copied
  into the same folder, the old file is moved to `BBR_DATA_DIR/superseded/<date>/` (kept,
  not searchable), and indexing swaps them.
* **Index size.** Updating a file deletes its old passages; SQLite reuses that space, so
  repeated updates do not make the file grow (tested over 8 rounds). Size is about 13 KB per
  passage (1536-dimension vector + text + keyword index), so a 100-page manual is about 2 MB.
  The header shows the size and passage count; *Compact* gives free space back to the disk.
  Past about 100,000 passages (about 1.3 GB) the page advises moving to Postgres + pgvector.
* **Tracing documents.** Each file has a **History**: when it was indexed, updated,
  re-embedded, moved, replaced or removed, with the content hash, model, number of passages
  and document revision. A file moved or renamed (same content) is recognised and keeps its
  history (*Moved*). A new file with the same document number as one that left the folder
  is its next revision (*New revision*). **Document number and revision** are read from the
  file name (`BBR-CMI-TD-001_Rev C.pdf` -> `BBR-CMI-TD-001`, `C`; also `R03`, `v2`), can be set
  under **Details**, and come back with every search hit (`document_number`,
  `document_revision`, next to `source` and `page`), so answers can cite them.
* **Statuses**: *New*, *Changed* (file hash differs), *Moved*, *New revision*, *Tags changed* (applied without new
  embeddings), *Old model*, *Indexed*, *Failed* (with the reason), *Needs vision*,
  *Not in folder* (still indexed, file gone) and *Imported* (from OpenAI, see below).
* **Actions**: index everything new or changed, index / re-index / remove selected files,
  preview chunks with a token and cost estimate (nothing is embedded), try a search.
  *Remove* takes a file out of the index; it never deletes your file (only for indexed
  files). *Exclude* keeps files out of the index for good and hides them from the list
  (filter *Excluded* to see them; *Include again* undoes it); both are noted in History.
* **Same index as the MCP server.** The page calls the same ingest code as `bbr-mcp serve`
  and writes to the same `BBR_DATA_DIR`, so the portal finds what you index here.
* **One model per collection.** The model name and size are stored with every document.
  If you change `BBR_EMBEDDING_MODEL` or `BBR_EMBEDDING_DIM`, indexing pauses and the page
  offers one button to re-embed everything with the new model.
* **Online or local models, chosen on the page.** *Text embeddings*: online (OpenAI
  `text-embedding-3-large`) or on this Mac (Ollama `qwen3-embedding:8b`, cut to 1536
  dimensions). Each has its own collection (the local one in `BBR_DATA_DIR/local`), because
  vectors of different models can't be mixed; switch on the page and index in both.
  *Pictures*: online (`gpt-6.2-sol`) or on this Mac (Ollama `qwen3-vl:8b`); local
  descriptions are cached apart. **Compare** (bottom of the page) runs the same questions
  against both collections and shows each one's top 3 passages side by side.
  Local setup: install Ollama from ollama.com, then `ollama pull qwen3-embedding:8b` and
  `ollama pull qwen3-vl:8b` (about 5 and 6 GB; 16 GB RAM or more recommended). Settings:
  `BBR_OLLAMA_URL`, `BBR_OLLAMA_EMBEDDING_MODEL`, `BBR_OLLAMA_EMBEDDING_DIM`,
  `BBR_OLLAMA_VISION_MODEL`, `BBR_VISION_PROVIDER=openai|ollama`. To serve the local
  collection from the MCP server: `BBR_EMBEDDING_PROVIDER=ollama BBR_DATA_DIR=./data/local`.
  Quality: qwen3-embedding:8b scores at the top of public multilingual retrieval benchmarks,
  close to OpenAI; the local vision model is clearly weaker on small print and dense
  drawings. Check with your own questions before relying on either.
* **File types**: PDF, Word (.docx), PowerPoint (.pptx, one page per slide, speaker notes
  included), Markdown, text, and pictures.
* It listens on 127.0.0.1 only, has no login, and refuses requests from other web sites.

### Bringing over documents that only exist in OpenAI

OpenAI does not hand out the vectors in a vector store (and vectors from two models must
not be mixed anyway), but it does return the parsed text of each file. This indexes that
text here, re-embedded with this collection's model:

```bash
bbr-mcp import-openai vs_abc123 --topics cmi,cmx
```

Imported files appear as `openai-import/<store>/<file>.md` with status *Imported*. Page
numbers and headings are lost, so where you still have the original file, index that instead.

## Publish: from the manager on your Mac to the shared index

The manager is the authoring tool: it embeds into `BBR_DATA_DIR/index.sqlite3` on your
Mac. `bbr-mcp publish` copies those documents, passages and **vectors as they are** into
the Postgres + pgvector index that the server serves, so publishing costs no embedding
calls. Only new and changed documents are copied; a tag or document-number change updates
only the document row; a changed document switches to its new passages in one step.

```bash
export BBR_PUBLISH_DATABASE_URL=postgresql://bbr:<password>@127.0.0.1:5432/bbr
bbr-mcp publish --dry-run          # show what would change
bbr-mcp publish                    # copy new and changed documents
bbr-mcp publish --originals        # also upload the original files (BBR_PUBLISH_S3_*)
bbr-mcp publish --prune            # also remove documents no longer on this Mac
bbr-mcp publish --region ch        # record another data region (a Swiss server serves only "ch")
```

The server must use the same embedding model and size as the manager
(`BBR_EMBEDDING_MODEL`, `BBR_EMBEDDING_DIM`); documents with other vector sizes are skipped
and reported. The platform package (one `docker-compose.yml` for Postgres, file storage, this
server and the portal) runs it from a double-click *Publish to BBR Platform* file.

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
  vision.py      photos, drawings, PDF pages without text -> text via a vision model
  openai_import.py  import parsed text from OpenAI vector stores
  manager.py     local document manager page (bbr-mcp manager) + its manifest
  pdfconvert.py  bridge to the local BBR PDF Converter (own .venv, cached results)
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
