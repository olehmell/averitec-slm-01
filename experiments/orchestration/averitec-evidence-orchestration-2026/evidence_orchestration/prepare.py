"""Build the closed per-claim collections from the AVeriTeC knowledge store.

    uv run python -m evidence_orchestration.prepare --group 02 --averitec data/averitec --out corpora/group02
    uv run python -m evidence_orchestration.prepare --train --averitec data/averitec --out corpora/train

--averitec is a folder with dev.json and train.json from the pinned AVeriTeC revision (see README). The knowledge-store
archives are read by HTTP range requests, so only the claims' members are downloaded. Pages whose URL family is on
the fact-check deny-list are dropped, the rest are cut into overlapping chunks and indexed with SQLite FTS5.
Each claim folder holds case.json (claim and date only) and bundle/{documents,chunks}.jsonl and search.sqlite.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
from io import SEEK_CUR, SEEK_END, SEEK_SET, RawIOBase
import json
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .retrieval import url_family

DATA = Path(__file__).resolve().parents[1] / "data"
REVISION = "74b0b0fa7357e5bbddf83e087a9feed082d8d8f4"
STORE = f"https://huggingface.co/chenxwh/AVeriTeC/resolve/{REVISION}/data_store/knowledge_store/"
RAW_SHA256 = {"dev": "499793726b4a5406780928a3d9dedc48d6dd53de778f22437d129cacdb08e300",
              "train": "ae5eda7c42ddf1695ef185a7ba1bc716928f5adf57103e4f78aae5f9afe00f9c"}
DENY_LIST_SHA256 = "91b0cae4baed201c4e9e7e5866195997ee5561db77c292dca6403ebbfa936f24"
# first index, last index, archive under STORE, bytes
ARCHIVES = {"dev": [(0, 499, "dev_knowledge_store.zip", 11_537_899_362)],
            "train": [(0, 999, "train/train_0_999.zip", 20_730_339_734),
                      (1000, 1999, "train/train_1000_1999.zip", 21_273_604_733),
                      (2000, 3067, "train/train_2000_3067.zip", 21_520_772_573)]}
CHUNK_CHARS, CHUNK_OVERLAP = 2200, 250


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def verified_json(path: Path, expected: str):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"{path}: checksum differs from the pinned file")
    return json.loads(data)


class RangeReader(RawIOBase):
    """A pinned remote archive exposed to zipfile through bounded HTTP range reads, retried on transient errors."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        self.position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence] + offset
        return self.position

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.position + size, self.size)
        if stop <= self.position:
            return b""
        start, end = self.position, stop - 1
        for attempt in range(6):
            try:
                # A unique query per range avoids reusing a range-scoped signed redirect.
                request = Request(f"{self.url}?download=true&range={start}-{end}",
                                  headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
                with urlopen(request, timeout=90) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                        raise OSError("unexpected range response")
                    data = response.read(stop - start + 1)
                if len(data) != stop - start:
                    raise OSError("short range read")
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
        self.position = stop
        return data


def documents(member: bytes, blocked: set[str]) -> list[dict]:
    """One document per URL family and text; deny-listed families and empty pages are dropped."""
    docs = {}
    # Split physical JSONL lines only: U+2028/U+2029 can occur inside JSON strings.
    for line in member.split(b"\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        url, parts = row.get("url"), row.get("url2text")
        if not isinstance(url, str) or not isinstance(parts, list):
            continue
        try:
            family = url_family(url)
        except ValueError:
            continue
        if family in blocked:
            continue
        body = "\n".join(p for p in parts if isinstance(p, str) and p.strip())
        if not body:
            continue
        text_sha = digest(body.encode())
        doc_id = "av-" + digest(f"{family}\n{text_sha}".encode())
        docs.setdefault(doc_id, {"doc_id": doc_id, "url": url, "title": urlsplit(family).hostname, "text": body,
                                 "text_sha256": text_sha, "publication_date": "unknown"})
    return [docs[d] for d in sorted(docs)]


def chunks(docs: list[dict]) -> list[dict]:
    out = []
    for doc in docs:
        text, start = doc["text"], 0
        while start < len(text):
            end = min(len(text), start + CHUNK_CHARS)
            if end < len(text):
                boundary = text.rfind(" ", start + CHUNK_CHARS // 2, end)
                if boundary > start:
                    end = boundary
            piece = text[start:end]
            out.append({"chunk_id": f"{doc['doc_id']}:{start}:{end}", "doc_id": doc["doc_id"], "start_char": start,
                        "end_char": end, "text": piece, "text_sha256": digest(piece.encode())})
            if end == len(text):
                break
            start = max(start + 1, end - CHUNK_OVERLAP)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def index(bundle: Path, rows: list[dict]) -> None:
    with sqlite3.connect(bundle / "search.sqlite") as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, text, "
                   "tokenize='unicode61 remove_diacritics 2')")
        db.executemany("INSERT INTO passages VALUES (?, ?, ?)", [(c["chunk_id"], c["doc_id"], c["text"]) for c in rows])
        db.execute("INSERT INTO passages(passages) VALUES ('optimize')")


def prepare(case_ids: list[str], averitec: Path, out: Path) -> dict:
    blocked = set(verified_json(DATA / "fact_check_deny_list.json", DENY_LIST_SHA256)["blocked_url_families"])
    raw = {}
    by_archive: dict[tuple, list] = {}
    for case_id in case_ids:
        _, split, number = case_id.split("-")
        if split not in raw:
            raw[split] = verified_json(averitec / f"{split}.json", RAW_SHA256[split])
        archive = next(a for a in ARCHIVES[split] if a[0] <= int(number) <= a[1])
        by_archive.setdefault(archive, []).append((case_id, int(number), raw[split][int(number)]))
    built, empty = {}, []
    for (_, _, path, size), cases in by_archive.items():
        with RangeReader(STORE + path, size) as reader, ZipFile(reader) as archive:
            # members are output_dev/N.json or data_store/train/N.json depending on the archive
            members = {info.filename.rsplit("/", 1)[-1]: info for info in archive.infolist() if not info.is_dir()}
            for case_id, number, row in cases:
                member = members[f"{number}.json"]
                payload = archive.read(member)  # zipfile verifies CRC32 on read
                docs = documents(payload, blocked)
                rows = chunks(docs)
                if not rows:
                    empty.append(case_id)
                    continue
                bundle = out / case_id / "bundle"
                bundle.mkdir(parents=True)
                write_jsonl(bundle / "documents.jsonl", docs)
                write_jsonl(bundle / "chunks.jsonl", rows)
                index(bundle, rows)
                case = {"case_id": case_id, "claim": row["claim"],
                        "claim_date": datetime.strptime(row["claim_date"], "%d-%m-%Y").date().isoformat()}
                (out / case_id / "case.json").write_text(json.dumps(case, ensure_ascii=False))
                built[case_id] = {"member_sha256": digest(payload), "documents": len(docs), "chunks": len(rows),
                                  "documents_sha256": digest((bundle / "documents.jsonl").read_bytes()),
                                  "chunks_sha256": digest((bundle / "chunks.jsonl").read_bytes())}
                print(json.dumps({"case_id": case_id, "documents": len(docs), "chunks": len(rows)}), flush=True)
    manifest = {"case_ids": [c for c in case_ids if c in built], "empty_collection": empty, "cases": built}
    (out / "inputs.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--group", choices=("01", "02", "03", "04"))
    which.add_argument("--train", action="store_true", help="the 2,937 train claims used for adapter training")
    parser.add_argument("--averitec", type=Path, required=True, help="folder with dev.json and train.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    if args.train:
        case_ids = json.loads((DATA / "train_claims.json").read_text())["used"]
    else:
        case_ids = json.loads((DATA / "panels.json").read_text())["groups"][args.group]
    manifest = prepare(case_ids, args.averitec, args.out)
    print(json.dumps({"claims": len(manifest["case_ids"]), "empty_collection": manifest["empty_collection"]}))


if __name__ == "__main__":
    main()
