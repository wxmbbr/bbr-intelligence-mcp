"""Topic tags, safe keyword-query building and hybrid ranking.

Taken from the trial Knowledge Hub (wxmbbr/bbr-knowledge-hub-trial PR 1,
``search_index.py``) so both servers rank results the same way. The SQLite
keyword index from that file is replaced here by the index back-ends in
``bbr_mcp.index`` (SQLite FTS5 locally, Postgres full-text in production).

Pure Python; no OpenAI, database or network needed.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

# --------------------------------------------------------------------------- topics

TOPIC_PATTERN = re.compile(r"[^a-z0-9_-]+")
MAX_TOPICS_PER_DOCUMENT = 12


def normalize_topic(value: Any) -> str:
    """'  CMI ' -> 'cmi'. Returns '' for empty or invalid values."""
    if value is None:
        return ""
    topic = TOPIC_PATTERN.sub("-", str(value).strip().lower()).strip("-_")
    return topic[:40]


def parse_topics(value: Any) -> list[str]:
    """Accept 'cmi, cmx', ['CMI', 'cmx'] or None; return sorted unique topics."""
    if value is None:
        return []
    if isinstance(value, str):
        raw: Iterable[Any] = re.split(r"[,;\s]+", value)
    else:
        raw = value
    topics = sorted({t for t in (normalize_topic(v) for v in raw) if t})
    return topics[:MAX_TOPICS_PER_DOCUMENT]


# --------------------------------------------------------------------------- query parsing

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers how i if in into is it its itself just me more
    most my no nor not now of off on once only or other our out over own same she should so some
    such than that the their them then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your
    please tell show give find explain describe list need want know get use used using""".split()
)
# A "term" keeps codes such as CMI-BT, 0.6-12, EN1992-1-1, M16/20 or 1,500 together.
TERM_PATTERN = re.compile(r"[^\W_](?:[\w.,/+-]*[^\W_])?", re.UNICODE)
# FTS5 unicode61 splits on everything that is not a letter or digit.
SUBTOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
MAX_QUERY_TERMS = 24


def is_code_term(term: str) -> bool:
    """True for product codes, standards and numbers that must match exactly."""
    if any(ch.isdigit() for ch in term):
        return True
    if re.search(r"[-./+]", term):
        return True
    letters = [ch for ch in term if ch.isalpha()]
    # Short all-capital acronyms: CMI, CMX, ETA, BBR, MRR, HDPE.
    return 2 <= len(letters) <= 6 and term.isupper()


def query_terms(query: str) -> list[dict[str, Any]]:
    """Split a question into searchable terms; each has subtokens and a code flag."""
    terms: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for raw in TERM_PATTERN.findall(query or ""):
        subtokens = tuple(s.lower() for s in SUBTOKEN_PATTERN.findall(raw))
        if not subtokens or subtokens in seen:
            continue
        code = is_code_term(raw)
        if not code and len(subtokens) == 1:
            word = subtokens[0]
            if word in STOPWORDS or len(word) < 2:
                continue
        seen.add(subtokens)
        terms.append({"raw": raw, "subtokens": subtokens, "code": code})
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return terms


def build_fts_query(query: str) -> str | None:
    """Safe FTS5 MATCH expression: every term is a quoted phrase, joined with OR.

    Quoting every term means user text can never inject FTS5 operators. Codes
    such as '0.6-12' become the phrase "0 6 12", i.e. the tokens must be adjacent
    and in order, which is how FTS5 represents the code in the index.
    """
    phrases = ['"' + " ".join(t["subtokens"]) + '"' for t in query_terms(query)]
    return " OR ".join(phrases) if phrases else None


def build_pg_tsquery(query: str) -> str | None:
    """Same terms as ``build_fts_query`` as a Postgres ``to_tsquery('simple', ...)`` string.

    Subtokens are reduced to letters and digits, so the result can never contain
    tsquery operators from user text. Code subtokens are joined with ``<->``
    (adjacent, in order); terms are joined with ``|``.
    """
    parts = []
    for term in query_terms(query):
        tokens = [re.sub(r"[^0-9a-z]", "", t) for t in term["subtokens"]]
        tokens = [t for t in tokens if t]
        if tokens:
            parts.append("(" + " <-> ".join(tokens) + ")" if len(tokens) > 1 else tokens[0])
    return " | ".join(parts) if parts else None


# --------------------------------------------------------------------------- fusion + rerank

RRF_K = 60
CODE_MATCH_WEIGHT = 0.04  # all exact codes present: worth more than a top rank in one list
TERM_COVERAGE_WEIGHT = 0.012


def normalized_text(text: str) -> str:
    """Lowercase; treat hyphens, slashes, dots between letters and spaces alike."""
    return " " + " ".join(SUBTOKEN_PATTERN.findall((text or "").lower())) + " "


def lexical_features(terms: list[dict[str, Any]], text: str) -> tuple[float, float]:
    """(share of code terms present exactly, share of all terms present)."""
    if not terms:
        return 0.0, 0.0
    haystack = normalized_text(text)
    present = [(" " + " ".join(t["subtokens"]) + " ") in haystack for t in terms]
    codes = [hit for hit, t in zip(present, terms) if t["code"]]
    code_share = (sum(codes) / len(codes)) if codes else 0.0
    return code_share, sum(present) / len(present)


def fuse_and_rerank(
    query: str,
    vector_hits: list[dict[str, Any]],
    keyword_hits: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Merge two ranked lists of passages (each with a unique ``id``) and re-rank.

    score = RRF(vector rank) + RRF(keyword rank)
            + CODE_MATCH_WEIGHT * share of exact codes found in the passage
            + TERM_COVERAGE_WEIGHT * share of question terms found in the passage
    """
    terms = query_terms(query)
    merged: dict[str, dict[str, Any]] = {}
    for label, hits in (("vector", vector_hits), ("keyword", keyword_hits)):
        for rank, hit in enumerate(hits):
            entry = merged.get(hit["id"])
            if entry is None:
                entry = dict(hit)
                entry["rrf"] = 0.0
                entry["matched_by"] = []
                merged[hit["id"]] = entry
            elif entry.get("distance") is None and hit.get("distance") is not None:
                entry["distance"] = hit["distance"]
            entry["rrf"] += 1.0 / (RRF_K + rank + 1)
            entry["matched_by"].append(label)
    for entry in merged.values():
        code_share, coverage = lexical_features(terms, entry.get("text", ""))
        entry["score"] = (
            entry["rrf"] + CODE_MATCH_WEIGHT * code_share + TERM_COVERAGE_WEIGHT * coverage
        )
        entry["match"] = "hybrid" if len(entry["matched_by"]) > 1 else entry["matched_by"][0]
    ranked = sorted(merged.values(), key=lambda e: (-e["score"], 9.0 if e.get("distance") is None else e["distance"]))
    return ranked[: max(0, limit)]
