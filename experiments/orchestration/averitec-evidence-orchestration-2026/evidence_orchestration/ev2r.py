"""Ev2R evidence recall, the evidence metric of the 2025 AVeriTeC shared task (FEVER-8).

The judge prompt is read as text from FEVER-8 properties.py (Raldir/FEVER-8-Shared-Task@5bf344f; the file is never
executed). The judge is Llama-3.3-70B at temperature 0 with 3,000 output tokens, through OpenRouter with one pinned
provider and no fallbacks (OPENROUTER_API_KEY). A final without question-answer pairs scores recall 0 without a call;
an answer that cannot be parsed scores 0, as in the shared-task script. Replies are cached by prompt.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import time

PROPERTIES_SHA256 = "7561b5ee401a8e78d486e409653f3d120d9d23439b8884fd06f715446eb6164a"
PROMPT = "ATOMIC_REFERENCE_PROMPT_PREC_RECALL"
JUDGE = {"model": "meta-llama/llama-3.3-70b-instruct", "temperature": 0, "max_tokens": 3000,
         "provider": {"only": ["coreweave"], "allow_fallbacks": False}}
URL = "https://openrouter.ai/api/v1/chat/completions"
THRESHOLD = 0.5  # AVeriTeC-Ev2R credits a correct verdict only when recall exceeds it


def template(properties: Path) -> str:
    data = properties.read_bytes()
    if hashlib.sha256(data).hexdigest() != PROPERTIES_SHA256:
        raise ValueError(f"{properties} differs from FEVER-8 commit 5bf344f")
    tree = ast.parse(data.decode())
    return next(node.value.value for node in tree.body if isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == PROMPT)


def gold_evidence(raw: dict) -> str:
    """The shared task's reference string: Boolean answers carry their explanation, unanswered questions a fixed text."""
    out = ""
    for question in raw["questions"]:
        answers = question["answers"] if isinstance(question["answers"], list) else [question["answers"]]
        for answer in answers:
            text = answer["answer"]
            if answer.get("answer_type") == "Boolean" and "boolean_explanation" in answer:
                text += ". " + answer["boolean_explanation"]
            out += question["question"] + "\t\t\n" + text + "\t\t\n\n"
        if not answers:
            out += question["question"] + "\t\t\nNo answer could be found.\t\t\n\n"
    return out


def predicted_evidence(pairs: list[dict]) -> str:
    return "".join(p["question"] + "\t\t\n" + p["answer"] + "\t\t\n\n" for p in pairs)


def parse_recall(text: str) -> float:
    """As the shared-task script: the first {...} block as JSON; any failure scores 0."""
    try:
        reply = json.loads("{" + re.findall(r"\{(.*?)\}", text, re.DOTALL)[0] + "}")
        return reply["support reference evidence"] / reply["facts count reference evidence"]
    except Exception:  # noqa: BLE001 - the script treats every malformed answer the same way
        return 0.0


class Judge:
    def __init__(self, properties: Path, cache: Path):
        self.template, self.cache = template(properties), cache
        self.key = os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")

    def recall(self, claim: str, raw: dict, pairs: list[dict]) -> float:
        if not pairs:
            return 0.0
        prompt = self.template.format(claim, gold_evidence(raw), predicted_evidence(pairs))
        target = self.cache / f"{hashlib.sha256((json.dumps(JUDGE, sort_keys=True) + prompt).encode()).hexdigest()}.json"
        if not target.is_file():
            import requests

            body = {**JUDGE, "messages": [{"role": "user", "content": prompt}]}
            for attempt in range(5):
                try:
                    reply = requests.post(URL, json=body, timeout=300, headers={"Authorization": f"Bearer {self.key}"})
                    reply.raise_for_status()
                    text = reply.json()["choices"][0]["message"]["content"]
                    break
                except Exception:  # noqa: BLE001 - transport errors are retried, then surfaced
                    if attempt == 4:
                        raise
                    time.sleep(5 * 2 ** attempt)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"text": text}))
        return parse_recall(json.loads(target.read_text())["text"])
