"""Per-claim corpus: BM25 search over the claim's FTS5 index and passage reads."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from . import retrieval
from .retrieval import MATCH_MODES, url_family  # noqa: F401  (re-exported for contracts and evaluation)
from .schema import InvalidOutput

RETRIEVAL_VERSION = retrieval.VERSION


def read_jsonl(path: Path) -> list[dict]:
    # Split on newlines only: document text may contain U+2028 and other characters splitlines() breaks on.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


class Corpus:
    def __init__(self, bundle: Path, visible_limit: int = retrieval.VISIBLE_LIMIT):
        self.bundle = Path(bundle).resolve()
        self.visible_limit = visible_limit
        self.docs = {row["doc_id"]: row for row in read_jsonl(self.bundle / "documents.jsonl")}
        self.chunks = {row["chunk_id"]: row for row in read_jsonl(self.bundle / "chunks.jsonl")}
        self.index = self.bundle / "search.sqlite"
        if not self.index.is_file() or not self.docs or not self.chunks:
            raise ValueError(f"{self.bundle}: incomplete corpus bundle")

    def search(self, request: dict) -> list[dict]:
        request = retrieval.normalize_request(request)
        expression = retrieval.fts_expression(request["query"], request["match"])
        rows = []
        if expression:
            uri = self.index.as_uri() + "?mode=ro&immutable=1"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                rows = db.execute(retrieval.BM25_SQL, (expression, retrieval.POOL_LIMIT)).fetchall()
        return self._output(retrieval.visible_rows(rows, self.visible_limit), request["query"])

    def _output(self, rows, query: str) -> list[dict]:
        output = []
        for chunk_id, doc_id, text, score in rows:
            chunk = self.chunks.get(chunk_id)
            if chunk is None or chunk["doc_id"] != doc_id or chunk["text"] != text:
                raise ValueError("search index differs from canonical chunks")
            snippet, start, end = retrieval.match_window(text, query)
            doc = self.docs[doc_id]
            output.append({"chunk_id": chunk_id, "doc_id": doc_id, "url": doc["url"],
                           "title": doc.get("title") or "", "snippet": snippet,
                           "snippet_start_char": start, "snippet_end_char": end, "lexical_score": score})
        return output

    def read(self, chunk_id: str) -> dict:
        chunk = self.chunks.get(chunk_id)
        if chunk is None:
            raise InvalidOutput(f"unknown chunk {chunk_id}")
        doc = self.docs[chunk["doc_id"]]
        return {"chunk_id": chunk_id, "doc_id": chunk["doc_id"], "url": doc["url"],
                "title": doc.get("title") or "", "text": chunk["text"]}


GOLD_SQL = ("SELECT chunk_id, doc_id, text, bm25(passages) FROM passages WHERE passages MATCH ? AND doc_id IN ({}) "
            "ORDER BY bm25(passages), chunk_id")


class GoldFirstCorpus(Corpus):
    """Teacher lists: the best-matching chunk of each gold document leads every non-empty result list.

    Gold chunks are matched in 'any' mode whatever the requested mode, one per document, ranked by BM25; the ordinary
    results follow without those documents, cut to the same visible limit. Rows carry no gold mark, so the model sees
    an ordinary result list, and an empty list stays empty, so the 'any' fallback runs as usual.
    """

    def __init__(self, bundle: Path, gold_docs: list[str]):
        super().__init__(bundle)
        unknown = set(gold_docs) - self.docs.keys()
        if unknown:
            raise ValueError(f"{self.bundle}: gold documents not in the corpus: {sorted(unknown)}")
        self.gold_docs = list(gold_docs)

    def search(self, request: dict) -> list[dict]:
        ordinary = super().search(request)
        request = retrieval.normalize_request(request)
        expression = retrieval.fts_expression(request["query"], "any")
        if not ordinary or not self.gold_docs or not expression:
            return ordinary
        uri = self.index.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            rows = db.execute(GOLD_SQL.format(",".join("?" * len(self.gold_docs))),
                              (expression, *self.gold_docs)).fetchall()
        best = {}
        for row in rows:
            best.setdefault(row[1], row)
        gold = self._output(list(best.values())[:self.visible_limit], request["query"])
        taken = {row["doc_id"] for row in gold}
        return (gold + [row for row in ordinary if row["doc_id"] not in taken])[:self.visible_limit]


def request_key(request: dict) -> tuple:
    return retrieval.request_key(request)
