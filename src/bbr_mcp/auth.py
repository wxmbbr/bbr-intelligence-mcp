"""Per-user API keys, roles and member-company separation.

Roles
-----
reader   search and list documents of their own company plus network-wide ones.
editor   reader + upload and delete documents of their own company.
admin    everything, every company, and API-key management.
service  a trusted application (the portal). Each call names the signed-in
         person in headers ``X-BBR-User`` and ``X-BBR-Company``; the call then
         runs with that person's company, as a reader. One portal key serves
         all portal users without giving any of them a key of their own.

A key may be limited to topics (for example only ``cmi`` and ``cmx``).
A service call may also send ``X-BBR-Topics``: the tags the signed-in person's tools
cover. The call then sees only documents with one of those tags; an empty header
means no documents at all. Without the header the key's own limits apply.
Keys are stored only as SHA-256 hashes; the full key is shown once at creation.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .index.base import IndexStore
from .ranking import normalize_topic, parse_topics

ROLES = ("reader", "editor", "admin", "service")
ANY_COMPANY = "*"
COMPANY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
KEY_PATTERN = re.compile(r"^bbr_([0-9a-f]{12})_[A-Za-z0-9_-]{20,}$")


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Principal:
    key_id: str
    user: str
    company: str
    role: str
    topics: tuple[str, ...] | None  # None = every topic

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def can_write(self) -> bool:
        return self.role in ("editor", "admin")


def normalize_company(value: str) -> str:
    company = (value or "").strip().lower()
    if company == ANY_COMPANY:
        return company
    if not COMPANY_PATTERN.match(company):
        raise ValueError("Company must be a short slug such as 'bbr-vt' (letters, digits, hyphens)")
    return company


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_key(index: IndexStore, *, user: str, company: str, role: str,
               topics: Any = None, label: str = "") -> tuple[str, dict[str, Any]]:
    """Create a key. Returns (full key to hand over once, stored record)."""
    if role not in ROLES:
        raise ValueError(f"Role must be one of {', '.join(ROLES)}")
    company = normalize_company(company)
    if company == ANY_COMPANY and role not in ("admin", "service"):
        raise ValueError("Only admin and service keys may use company '*'")
    key_id = secrets.token_hex(6)
    raw = f"bbr_{key_id}_{secrets.token_urlsafe(32)}"
    record = {
        "key_id": key_id,
        "key_hash": hash_key(raw),
        "label": label[:120],
        "user_name": (user or "").strip()[:200],
        "company": company,
        "role": role,
        "topics": parse_topics(topics),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "revoked_at": None,
    }
    index.save_key(record)
    return raw, record


def authenticate(index: IndexStore, authorization: str, headers: dict[str, str]) -> Principal:
    """Resolve an ``Authorization: Bearer bbr_...`` header to a Principal."""
    scheme, _, raw = (authorization or "").partition(" ")
    raw = raw.strip()
    if scheme.lower() != "bearer" or not KEY_PATTERN.match(raw):
        raise AuthError("API key required (Authorization: Bearer bbr_...)")
    record = index.get_key_by_hash(hash_key(raw))
    if not record or record.get("revoked_at") or not secrets.compare_digest(record["key_hash"], hash_key(raw)):
        raise AuthError("Unknown or revoked API key")
    topics = tuple(record["topics"]) or None
    if record["role"] != "service":
        return Principal(record["key_id"], record["user_name"] or record["key_id"],
                         record["company"], record["role"], topics)

    user = (headers.get("x-bbr-user") or "").strip()[:200]
    if not user:
        raise AuthError("Service keys must name the signed-in user in X-BBR-User", 400)
    try:
        company = normalize_company(headers.get("x-bbr-company") or "")
    except ValueError as exc:
        raise AuthError(f"X-BBR-Company: {exc}", 400) from exc
    if company == ANY_COMPANY:
        raise AuthError("X-BBR-Company must name one company", 400)
    if record["company"] not in (ANY_COMPANY, company):
        raise AuthError("This service key may not act for that company", 403)
    if "x-bbr-topics" in headers:
        wanted = {t for t in (normalize_topic(v) for v in headers["x-bbr-topics"].split(",")) if t}
        topics = tuple(sorted(wanted if topics is None else wanted & set(topics)))  # () = nothing
    return Principal(record["key_id"], user, company, "reader", topics)


def allowed_topic(principal: Principal, topic: str | None) -> str | None:
    """Validate a requested topic against the principal's topic limits."""
    wanted = normalize_topic(topic)
    if wanted and principal.topics is not None and wanted not in principal.topics:
        raise AuthError(f"Topic '{wanted}' is not allowed for this key", 403)
    return wanted or None
