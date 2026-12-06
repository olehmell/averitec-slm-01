"""BM25 search primitives shared by corpus building and the runtime: query terms, FTS5 expressions, source
diversity, snippet windows and the URL family used for the fact-check deny-list."""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit, urlunsplit

from .schema import InvalidOutput

VERSION = "averitec-bm25"
POOL_LIMIT = 50
VISIBLE_LIMIT = 6
MATCH_MODES = ("any", "all", "phrase")
BM25_SQL = ("SELECT chunk_id, doc_id, text, bm25(passages) FROM passages "
            "WHERE passages MATCH ? ORDER BY bm25(passages), chunk_id LIMIT ?")
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
STOPWORDS = frozenset("the and for from with that this are was were have has had not у в на до з із що це та і й "
                      "про для як не від за по без при of to in is it a an by as at or be".split())
ALIASES = {
    "us": ("us", "usa", "u s", "u s a", "u.s.", "u.s.a.", "united states", "сша"),
    "uk": ("uk", "u k", "united kingdom", "велика британія", "великая британия"),
    "eu": ("eu", "e u", "european union", "єс", "ес", "європейський союз"),
    "un": ("un", "u n", "united nations", "оон"),
}


def normalized(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"\bu\s*\.\s*s\s*\.\s*a\.?", "usa", text)
    text = re.sub(r"\b([a-z])\.\s*([a-z])\.", r"\1 \2", text)
    for canonical, variants in ALIASES.items():
        for variant in sorted(variants, key=len, reverse=True):
            text = re.sub(r"(?<!\w)" + re.escape(variant) + r"(?!\w)", canonical, text)
    return text


def terms(query: str) -> list[str]:
    """Up to 16 distinct content terms: three or more characters, digits or known aliases, no stopwords."""
    values = re.findall(r"\w+", normalized(query), flags=re.UNICODE)
    return list(dict.fromkeys(t for t in values
                              if (len(t) >= 3 or t.isdigit() or t in ALIASES) and t not in STOPWORDS))[:16]


def expression_for(needles: list[str]) -> str:
    return " OR ".join('"' + term + '"' for needle in needles for term in ALIASES.get(needle, (needle,)))


def fts_expression(query: str, mode: str) -> str:
    if mode == "phrase":
        # Quotes inside the phrase are escaped, so query text cannot supply FTS operators or column selectors.
        return '"' + query.replace('"', '""') + '"'
    needles = terms(query)
    if mode == "all":
        return " AND ".join(f"({expression_for([needle])})" for needle in needles)
    return expression_for(needles)


def normalize_request(request: object) -> dict:
    """Validate a {query, match} request; a bare string is an 'any' query."""
    if isinstance(request, str):
        query, mode = request, "any"
    elif isinstance(request, dict) and request.keys() == {"query", "match"}:
        query, mode = request["query"], request["match"]
    else:
        raise InvalidOutput("search requires a query string or a query/match object")
    if not isinstance(query, str) or not query.strip() or "\x00" in query:
        raise InvalidOutput("search query must be nonempty text without NUL characters")
    if mode not in MATCH_MODES:
        raise InvalidOutput("search match must be any, all or phrase")
    return {"query": query, "match": mode}


def request_key(request: object) -> tuple:
    """Requests with the same effective terms in one match mode are repeats; phrases keep word order."""
    item = normalize_request(request)
    query, mode = item["query"], item["match"]
    if mode == "phrase":
        return mode, " ".join(query.translate(ASCII_LOWER).split())
    return mode, tuple(sorted(terms(query)))


def visible_rows(rows: list, limit: int) -> list:
    """Source diversity: one chunk per document first, then a second per document, up to the limit."""
    selected, selected_ids, doc_counts = [], set(), {}
    for maximum in (1, 2):
        for row in rows:
            chunk_id, doc_id, _, _ = row
            if chunk_id in selected_ids or doc_counts.get(doc_id, 0) >= maximum:
                continue
            selected.append(row)
            selected_ids.add(chunk_id)
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            if len(selected) == limit:
                return selected
    return selected


def match_window(text: str, query: str, width: int = 480) -> tuple[str, int, int]:
    """The densest window of query hits as an original substring, with its offsets."""
    if len(text) <= width:
        return text, 0, len(text)
    lowered = text.casefold()
    matches = [m.start() for needle in terms(query) for alias in ALIASES.get(needle, (needle,))
               for m in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", lowered)]
    if not matches:
        return text[:width], 0, width
    starts = sorted(set(max(0, min(len(text) - width, at - width // 3)) for at in matches))
    start = max(starts, key=lambda a: (sum(a <= m < a + width for m in matches), -a))
    return text[start:start + width], start, start + width


def url_family(value: str) -> str:
    """Origin key for the deny-list: merges http/https, a leading www. and Wayback captures of the same URL.

    Path and query are kept, so unrelated pages on one host never collapse into one deny-list item.
    """
    candidate = value.strip()
    parsed = urlsplit(candidate)
    if parsed.hostname and parsed.hostname.casefold() == "web.archive.org":
        match = re.match(r"^/web/[^/]+/(https?://.+)$", unquote(parsed.path), flags=re.IGNORECASE)
        if match:
            candidate = match.group(1)
            if parsed.query:
                candidate += "?" + parsed.query
            parsed = urlsplit(candidate)
    if parsed.scheme.casefold() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("url_family")
    host = parsed.hostname.casefold()
    if host.startswith("www."):
        host = host[4:]
    port = parsed.port
    netloc = host if port in {None, 80, 443} else f"{host}:{port}"
    return urlunsplit(("https", netloc, parsed.path.rstrip("/") or "/", parsed.query, ""))
