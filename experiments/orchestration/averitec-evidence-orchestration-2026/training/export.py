"""Export the role calls of kept episodes as Axolotl input_output examples.

    uv run --with transformers==5.19.0 --with tokenizers==0.23.2 python training/export.py \
        --run runs/train-l2 --scores scores/train-l2.csv --level L2 --roles agent --out examples/agent.jsonl

An episode is kept when its verdict is correct and its Ev2R recall exceeds 0.5 (columns of evaluate.py). Every valid
call of an exported role in a kept episode becomes one example. The prompt is rendered with the Qwen3.5-4B chat
template exactly as SGLang renders it (thinking enabled, generation prompt ending in "<think>\\n"), so the adapter
trains on the input the model sees at run time; the loss covers the generated part only: the thinking, "</think>",
the JSON answer and "<|im_end|>". Use the tokenizer versions of the serving lock, which tokenized the receipts.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
THRESHOLD = 0.5
MAX_TOKENS = 16384


def kept(scores: Path, level: str) -> set[str]:
    with scores.open() as f:
        return {r["claim_id"] for r in csv.DictReader(f)
                if r["condition"] == level and r["correct"] == "1" and float(r["ev2r_recall"]) > THRESHOLD}


def calls(folder: Path, roles: set[str]):
    """Valid calls of the given roles in call order; invalid attempts never become targets."""
    from evidence_orchestration.schema import validate

    for path in sorted(folder.glob("*.request.json"), key=lambda p: p.stat().st_mtime_ns):
        request = json.loads(path.read_text())
        response = path.with_name(path.name.replace(".request.", ".response."))
        if request["role"] not in roles or not response.is_file():
            continue
        payload = request["payload"]
        if payload.get("continue_final_message"):  # host-opened thinking (L3 only) has no single target
            continue
        raw = json.loads(response.read_text())["raw"]
        choice = raw["choices"][0]
        try:
            if choice.get("finish_reason") != "stop":
                raise ValueError(choice.get("finish_reason"))
            validate(json.loads(choice["message"].get("content") or ""), payload["response_format"]["json_schema"]["schema"])
        except Exception:  # noqa: BLE001 - an invalid attempt was resampled or ended the episode
            continue
        yield request["role"], payload, choice["message"]


def example(tok, payload: dict, message: dict) -> tuple[dict, int, int]:
    reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
    prompt = tok.apply_chat_template(payload["messages"], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=True)
    if not prompt.endswith("<think>\n"):
        raise ValueError("generation prompt does not open a thinking block")
    thinking, answer = reasoning + "\n</think>\n\n", message["content"].strip() + "<|im_end|>"
    segments = [{"label": False, "text": prompt}, {"label": True, "text": thinking}, {"label": True, "text": answer}]
    thinking_tokens = len(tok(thinking)["input_ids"])
    total = len(tok(prompt)["input_ids"]) + thinking_tokens + len(tok(answer)["input_ids"])
    return {"segments": segments}, total, thinking_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="run folders of evidence_orchestration.run")
    parser.add_argument("--scores", type=Path, nargs="+", required=True, help="evaluate.py CSV of each run")
    parser.add_argument("--level", required=True)
    parser.add_argument("--roles", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import sys

    sys.path.insert(0, str(HERE))
    from transformers import AutoTokenizer

    config = yaml.safe_load((HERE / "config.yaml").read_text())
    tok = AutoTokenizer.from_pretrained(config["model"]["id"], revision=config["model"]["revision"])
    budgets = config["limits"]["role_thinking_budgets"]
    counts, skipped = Counter(), Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for run, scores in zip(args.run, args.scores):
            for case_id in sorted(kept(scores, args.level)):
                for role, payload, message in calls(run / "receipts" / case_id / args.level, set(args.roles)):
                    row, total, thinking = example(tok, payload, message)
                    if total > MAX_TOKENS:
                        skipped[f"{role}: over {MAX_TOKENS} tokens"] += 1
                    elif thinking > budgets.get(role, 10**9) + 8:
                        skipped[f"{role}: thinking over the 4B budget"] += 1  # a target the 4B could never produce
                    else:
                        counts[role] += 1
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"examples": dict(counts), "skipped": dict(skipped)}))


if __name__ == "__main__":
    main()
