"""Claim-only control (C0): the base model judges the claim without evidence, three samples, strict plurality."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from . import contracts, prompts
from .controller import ModelError
from .schema import InvalidOutput, outline, validate
from .sglang_model import SGLangModel

SAMPLES = 3
SEED_STRIDE = 1000


def messages(case: dict) -> tuple[list[dict], dict]:
    schema = contracts.verdict_step([])
    user = (f"Claim: {case['claim']}\nClaim date: {case['claim_date']}\n\nTask: {prompts.CLAIM_ONLY_STEP}\n\n"
            f"Answer format (JSON): {outline(schema)}")
    return [{"role": "system", "content": prompts.CLAIM_ONLY_SYSTEM}, {"role": "user", "content": user}], schema


def majority(labels: list[str | None]) -> str | None:
    """Strict plurality of the valid labels; a tie or no valid label gives none."""
    top = Counter(x for x in labels if x).most_common(2)
    return top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None


def sample(case: dict, k: int, base_url: str, profile: dict, receipts: Path) -> str | None:
    # The control always uses the base model, also in runs that serve adapters to the harness roles.
    model = {key: value for key, value in profile["model"].items() if key != "role_adapters"}
    client = SGLangModel(base_url, model, receipts / f"c0-s{k}", profile["seed"] + SEED_STRIDE * (k + 1))
    chat, schema = messages(case)
    budget = (profile["limits"].get("role_thinking_budgets") or {}).get("finalizer")
    try:
        generation = client.generate(role="finalizer", messages=chat, schema=schema,
                                     max_tokens=profile["limits"]["final_output_tokens"],
                                     extra={"custom_params": {"thinking_budget": budget}} if budget else None)
        if generation.finish_reason != "stop":
            raise InvalidOutput(f"generation ended with {generation.finish_reason}")
        content = json.loads(generation.text)
        validate(content, schema)
        return content["verdict"]
    except (ModelError, InvalidOutput, json.JSONDecodeError):
        return None


def verdict(case: dict, base_url: str, profile: dict, receipts: Path) -> dict:
    labels = [sample(case, k, base_url, profile, receipts) for k in range(SAMPLES)]
    return {"case_id": case["case_id"], "samples": labels, "verdict": majority(labels)}
