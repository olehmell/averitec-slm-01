"""Score a run against the AVeriTeC gold annotations and write one per-claim row per level (results/*.csv columns).

    uv run python -m evidence_orchestration.evaluate --run runs/group02 --inputs corpora/group02 --group 02 \
        --averitec data/averitec --fever8 FEVER-8/properties.py --out scores/group02.csv [--condition L2=L2_shared]

Training runs are scored the same way (--group train) to select the episodes that become examples.

Gold labels, questions and URLs are read only here, after the run. The funnel follows each gold question with a web
source: is its page in the collection, did it appear in the visible results, was it read, was it cited in the final.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from .corpus import Corpus
from .ev2r import THRESHOLD, Judge
from .prepare import RAW_SHA256, verified_json
from .retrieval import url_family

NEI = "Not Enough Evidence"
MODES = ("any", "all", "phrase")
COLUMNS = ["claim_id", "group", "condition", "gold_label", "gold_questions", "verdict", "status", "correct",
           "ev2r_recall", "averitec_ev2r", "gold_in_collection", "gold_surfaced", "gold_read", "gold_cited",
           "searches", *[f"searches_{m}" for m in MODES], "empty_searches", "fallback_searches", "reads",
           "model_calls", "invalid_outputs", "model_errors", "input_tokens", "output_tokens", "reasoning_tokens",
           "wall_seconds"]


def family(url: str) -> str | None:
    try:
        return url_family(url)
    except ValueError:
        return None


def gold_questions(raw: dict) -> list[set[str]]:
    """URL families of each gold question with at least one web source ("Metadata" and similar are not URLs)."""
    out = []
    for question in raw["questions"]:
        families = {family(a["source_url"]) for a in question["answers"] if a.get("source_url")} - {None}
        if families:
            out.append(families)
    return out


def funnel(record: dict, raw: dict, collection: set[str]) -> dict:
    surfaced = {url_family(url) for entry in record["searches"] for url in entry["urls"]}
    read = {url_family(row["url"]) for row in record["reads"]}
    cited = {url_family(url) for pair in (record["final"] or {}).get("qa_pairs", []) for url in pair["urls"]}
    questions = gold_questions(raw)
    return {"gold_questions": len(questions),
            **{key: sum(bool(q & found) for q in questions)
               for key, found in (("gold_in_collection", collection), ("gold_surfaced", surfaced),
                                  ("gold_read", read), ("gold_cited", cited))}}


def score(record: dict, raw: dict, collection: set[str], recall: float) -> dict:
    verdict = (record["final"] or {}).get("verdict")
    correct = verdict == raw["label"]
    modes = Counter(e["input"]["match"] for e in record["searches"])
    usage = record["usage"]
    return {"gold_label": raw["label"], "verdict": verdict or "", "status": record["status"], "correct": int(correct),
            "ev2r_recall": recall, "averitec_ev2r": int(correct and recall > THRESHOLD),
            **funnel(record, raw, collection), "searches": usage["searches"],
            **{f"searches_{m}": modes.get(m, 0) for m in MODES},
            "empty_searches": sum(not e["refs"] for e in record["searches"]),
            # requests whose own match mode found nothing; the 'any' fallback may have filled them
            "fallback_searches": sum(bool(e.get("fallback")) for e in record["searches"]),
            **{k: usage[k] for k in ("reads", "model_calls", "invalid_outputs", "model_errors", "input_tokens",
                                     "output_tokens", "reasoning_tokens", "wall_seconds")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--averitec", type=Path, required=True, help="folder with dev.json and train.json")
    parser.add_argument("--fever8", type=Path, required=True, help="FEVER-8 properties.py (commit 5bf344f)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--condition", action="append", default=[], help="LEVEL=NAME, e.g. L2=L2_shared")
    args = parser.parse_args()
    names = dict(c.split("=", 1) for c in args.condition)
    splits = {}

    def gold(case_id: str) -> dict:
        _, split, number = case_id.split("-")
        if split not in splits:
            splits[split] = verified_json(args.averitec / f"{split}.json", RAW_SHA256[split])
        return splits[split][int(number)]

    judge = Judge(args.fever8, args.run / "ev2r-cache")
    rows = []
    for case_id in json.loads((args.inputs / "inputs.json").read_text())["case_ids"]:
        raw = gold(case_id)
        collection = {url_family(d["url"]) for d in Corpus(args.inputs / case_id / "bundle").docs.values()}
        for path in sorted((args.run / "records" / case_id).glob("*.json")):
            record = json.loads(path.read_text())
            recall = judge.recall(raw["claim"], raw, (record["final"] or {}).get("qa_pairs", []))
            rows.append({"claim_id": case_id, "group": args.group, "condition": names.get(record["arm"], record["arm"]),
                         **score(record, raw, collection, recall)})
        control = args.run / "claim_only" / f"{case_id}.json"
        if control.is_file():
            verdict = json.loads(control.read_text())["verdict"]
            rows.append({k: "" for k in COLUMNS} | {"claim_id": case_id, "group": args.group, "condition": "C0",
                         "gold_label": raw["label"], "gold_questions": len(gold_questions(raw)),
                         "verdict": verdict or "", "correct": int(verdict == raw["label"])})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "out": str(args.out)}))


if __name__ == "__main__":
    main()
