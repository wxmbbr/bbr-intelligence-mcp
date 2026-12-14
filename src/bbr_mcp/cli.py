"""Command line: ``bbr-mcp serve | manager | import-openai | create-key | list-keys | revoke-key | ingest | reindex | sync``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .auth import ANY_COMPANY, Principal, create_key


def _service():
    from .server import build_service

    return build_service()


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("bbr_mcp.server:main_app", factory=True, host=args.host, port=args.port,
                proxy_headers=True, forwarded_allow_ips="*")


def cmd_manager(args) -> None:
    from .manager import run_manager

    run_manager(args.folders, args.host, args.port, args.company)


def cmd_import_openai(args) -> None:
    from .openai_import import import_vector_store

    service = _service()
    admin = Principal("cli", os.environ.get("USER", "cli"), ANY_COMPANY, "admin", None)
    stats = import_vector_store(service, admin, args.vector_store_id, args.topics,
                                args.company or service.settings.shared_company)
    print(json.dumps(stats))


def cmd_create_key(args) -> None:
    service = _service()
    raw, record = create_key(service.index, user=args.user, company=args.company, role=args.role,
                             topics=args.topics, label=args.label or "")
    print(json.dumps({k: record[k] for k in ("key_id", "user_name", "company", "role", "topics")}, indent=2))
    print("\nAPI key (shown once, store it in a password manager):\n" + raw)


def cmd_list_keys(args) -> None:
    for k in _service().index.list_keys():
        state = "revoked" if k["revoked_at"] else "active"
        print(f"{k['key_id']}  {state:7}  {k['role']:7}  {k['company']:12}  {k['user_name']}  "
              f"topics={','.join(k['topics']) or '*'}  {k['label'] or ''}")


def cmd_revoke_key(args) -> None:
    ok = _service().index.revoke_key(args.key_id, datetime.now(timezone.utc).isoformat())
    print("revoked" if ok else "no active key with that id")
    sys.exit(0 if ok else 1)


def cmd_ingest(args) -> None:
    service = _service()
    admin = Principal("cli", os.environ.get("USER", "cli"), ANY_COMPANY, "admin", None)
    company = args.company or service.settings.shared_company
    for raw in args.files:
        file = Path(raw)
        result = service.ingest(admin, args.path or file.name, file.read_bytes(), args.topics, company)
        print(f"{result['status']}: {result['document']['path']} ({result['document']['passages']} passages)")


def cmd_reindex(args) -> None:
    print(json.dumps(_service().reindex(only_changed_embedder=args.changed_embedder)))


def cmd_sync(args) -> None:
    from .sync import sync_folder

    key = args.key or os.environ.get("BBR_MCP_KEY", "")
    if not key:
        sys.exit("Set the editor API key with --key or BBR_MCP_KEY")
    stats = sync_folder(Path(args.folder), args.url, key, args.company, args.prune, args.dry_run)
    print(json.dumps(stats))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bbr-mcp", description="BBR Intelligence MCP server")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the HTTP server (MCP at /mcp)")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("manager", help="local web page to manage documents and embeddings")
    p.add_argument("folders", nargs="*",
                   help="document folders to add as sources (read in place); more can be added on the page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("BBR_MANAGER_PORT", "8100")))
    p.add_argument("--company", help="owner company of these documents (default: network-wide)")
    p.set_defaults(func=cmd_manager)

    p = sub.add_parser("import-openai", help="index the parsed text of files in an OpenAI vector store")
    p.add_argument("vector_store_id", help="vs_...")
    p.add_argument("--topics", required=True, help="tags for the imported files, e.g. cmi,cmx")
    p.add_argument("--company")
    p.set_defaults(func=cmd_import_openai)

    p = sub.add_parser("create-key", help="create a per-user API key")
    p.add_argument("--user", required=True, help="person or application name / email")
    p.add_argument("--company", required=True, help="member company slug, 'network', or '*' (admin/service)")
    p.add_argument("--role", required=True, choices=["reader", "editor", "admin", "service"])
    p.add_argument("--topics", help="comma-separated topic limits, e.g. cmi,cmx (default: all)")
    p.add_argument("--label")
    p.set_defaults(func=cmd_create_key)

    p = sub.add_parser("list-keys")
    p.set_defaults(func=cmd_list_keys)

    p = sub.add_parser("revoke-key")
    p.add_argument("key_id")
    p.set_defaults(func=cmd_revoke_key)

    p = sub.add_parser("ingest", help="index local files directly (server-side, no HTTP)")
    p.add_argument("files", nargs="+")
    p.add_argument("--topics", default="")
    p.add_argument("--company", help="owner company (default: network-wide)")
    p.add_argument("--path", help="logical path for a single file")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("reindex", help="rebuild the search index from the original files")
    p.add_argument("--changed-embedder", action="store_true", help="only documents embedded with another model")
    p.set_defaults(func=cmd_reindex)

    p = sub.add_parser("sync", help="upload a local folder to a server (topic = first folder level)")
    p.add_argument("folder")
    p.add_argument("--url", default=os.environ.get("BBR_MCP_URL", "http://127.0.0.1:8000"))
    p.add_argument("--key", help="editor key (or env BBR_MCP_KEY)")
    p.add_argument("--company")
    p.add_argument("--prune", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_sync)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
