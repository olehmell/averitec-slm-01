"""Teacher episodes for the extractor and finalizer examples: Qwen3.8-27B runs the fixed procedure (L1) over result
lists that put the claim's gold pages first, so that it reads and reports gold evidence.

    uv run python -m evidence_orchestration.teacher --inputs corpora/train --averitec data/averitec --out runs/teacher

The teacher is called through OpenRouter (OPENROUTER_API_KEY) with the request of config.yaml `teacher`. Search and
reading stay local; claims, dates and passages of the public AVeriTeC train split go to the provider. Gold labels,
questions and answers stay local: only the IDs of the corpus documents whose URL family a gold answer cites are used,
to order the result lists. Records and receipts have the layout of evidence_orchestration.run under level L1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import time
import uuid

import yaml

from .controller import Episode, Generation, Limits, ModelError
from .corpus import GoldFirstCorpus
from .evaluate import gold_questions
from .harness import run_case
from .prepare import RAW_SHA256, verified_json
from .retrieval import url_family
from .run import CONFIG, write_json
from .schema import validate

TRANSIENT = {408, 429, 500, 502, 503, 504}


def gold_documents(raw: dict, documents: dict) -> list[str]:
    """Corpus documents in the URL family of a gold answer, in corpus order."""
    families = set().union(*gold_questions(raw))
    out = []
    for doc_id, doc in documents.items():
        try:
            if url_family(doc["url"]) in families:
                out.append(doc_id)
        except ValueError:
            continue
    return out


class TeacherModel:
    """An OpenAI-compatible chat API with the interface of SGLangModel. An output that fails the schema is resampled
    with another seed up to `invalid_resamples` times; every attempt keeps its receipts and counts in the usage."""

    def __init__(self, teacher: dict, receipts: Path, seed: int, deadline: float | None = None, clock=time.monotonic):
        self.teacher, self.receipts, self.seed = teacher, Path(receipts), seed
        self.deadline, self.clock = deadline, clock
        self.key = os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.receipts.mkdir(parents=True, exist_ok=True)

    def _write(self, key: str, kind: str, value) -> None:
        (self.receipts / f"{key}.{kind}.json").write_text(json.dumps(value, ensure_ascii=False, indent=1))

    def generate(self, *, role, messages, schema, max_tokens, extra: dict | None = None):
        total = None
        attempts = self.teacher["invalid_resamples"] + 1
        for attempt in range(attempts):
            generation = self._once(role, messages, schema, max_tokens, self.seed + 7919 * attempt)
            if total is not None:
                for name in ("input_tokens", "output_tokens", "reasoning_tokens", "seconds"):
                    setattr(generation, name, getattr(generation, name) + getattr(total, name))
            total = generation
            try:
                if generation.finish_reason != "stop":
                    raise ValueError(generation.finish_reason)
                validate(json.loads(generation.text), schema)
                break
            except Exception:  # noqa: BLE001 - the harness raises the precise error after the last attempt
                continue
        return total

    def _once(self, role, messages, schema, max_tokens, seed):
        import requests

        payload = {"model": self.teacher["id"], "messages": messages, "max_tokens": max_tokens, "seed": seed,
                   "response_format": {"type": "json_schema",
                                       "json_schema": {"name": f"aeo_{role}", "strict": True, "schema": schema}},
                   **self.teacher["sampling"], "reasoning": self.teacher["reasoning"], **self.teacher["request"]}
        timeout = self.teacher["request_timeout_seconds"]
        if self.deadline is not None:
            timeout = max(1.0, min(timeout, self.deadline - self.clock()))
        key, started = f"{role}-{uuid.uuid4().hex[:12]}", self.clock()
        self._write(key, "request", {"role": role, "timeout_seconds": timeout, "payload": payload})
        error, tries = None, self.teacher["transient_retries"] + 1
        for attempt in range(tries):
            try:
                reply = requests.post(self.teacher["url"], json=payload, timeout=timeout,
                                      headers={"Authorization": f"Bearer {self.key}"})
                raw = reply.json() if reply.status_code == 200 else None
                if raw is not None and "choices" in raw:
                    error = None
                    break
                # OpenRouter reports some upstream failures in a 200 body without choices
                error = f"HTTP {reply.status_code}: {reply.text[:300]}"
                if reply.status_code not in TRANSIENT | {200}:
                    break
            except requests.RequestException as exc:
                error = f"{type(exc).__name__}: {str(exc)[:300]}"
            if attempt < tries - 1:
                time.sleep(min(60, 5 * 2 ** attempt))
        seconds = self.clock() - started
        if error is not None:
            self._write(key, "error", {"message": error, "seconds": seconds})
            raise ModelError(f"{role}: {error}")
        self._write(key, "response", {"seconds": seconds, "raw": raw})
        usage, choice = raw.get("usage") or {}, raw["choices"][0]
        details = usage.get("completion_tokens_details") or {}
        return Generation(text=choice["message"].get("content") or "", input_tokens=usage.get("prompt_tokens", 0),
                          output_tokens=usage.get("completion_tokens", 0),
                          reasoning_tokens=details.get("reasoning_tokens") or 0, seconds=round(seconds, 3),
                          finish_reason=choice.get("finish_reason") or "unknown")


def episode(case_dir: Path, gold: list[str], config: dict, out: Path) -> dict:
    target = out / "records" / case_dir.name / "L1.json"
    if target.is_file():
        return json.loads(target.read_text())
    case = json.loads((case_dir / "case.json").read_text())
    limits = replace(Limits(), **config["limits"])
    model = TeacherModel(config["teacher"], out / "receipts" / case_dir.name / "L1", config["seed"])
    ep = Episode(case, GoldFirstCorpus(case_dir / "bundle", gold), model, limits, "L1")
    model.deadline = ep.started + limits.wall_seconds
    record = run_case("L1", ep)
    write_json(target, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True, help="output folder of evidence_orchestration.prepare --train")
    parser.add_argument("--averitec", type=Path, required=True, help="folder with train.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    train = verified_json(args.averitec / "train.json", RAW_SHA256["train"])
    case_ids = json.loads((args.inputs / "inputs.json").read_text())["case_ids"]

    def slot(case_id: str) -> dict:
        documents = {}
        for line in (args.inputs / case_id / "bundle" / "documents.jsonl").read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                documents[row["doc_id"]] = row
        gold = gold_documents(train[int(case_id.rsplit("-", 1)[1])], documents)
        return episode(args.inputs / case_id, gold, config, args.out)

    with ThreadPoolExecutor(config["teacher"]["concurrent_episodes"]) as pool:
        for record in pool.map(slot, case_ids):
            print(json.dumps({"case_id": record["case_id"], "status": record["status"]}), flush=True)


if __name__ == "__main__":
    main()
