"""Episode state, shared tools and all-role budget accounting for one claim and arm."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import time
from typing import Callable, Protocol

from . import prompts
from .corpus import Corpus, RETRIEVAL_VERSION, request_key
from .schema import InvalidOutput, validate

RECORD_SCHEMA = "averitec-evidence-orchestration-episode/v1"


class BudgetStop(Exception):
    """The remaining budget is reserved for the final call."""


class BudgetExhausted(Exception):
    """No budget remains even for the final call."""


class ModelError(Exception):
    """Transport or server failure; the call's token usage is unknown."""


@dataclass(frozen=True)
class Limits:
    searches: int = 16
    reads: int = 24
    token_pool: int = 320_000
    wall_seconds: float = 900
    call_output_tokens: int = 6145
    final_output_tokens: int = 8193
    final_reserve_tokens: int = 16_384
    final_reserve_seconds: float = 120
    max_subquestions: int = 5
    max_requests_per_step: int = 3
    max_reads_per_step: int = 4
    refine_cycles_max: int = 3
    l1_retries: int = 1
    l1_reads_per_subquestion: int = 3
    l2_no_progress_limit: int = 3
    l3_search_streak_max: int = 2
    l3_refine_new_subquestions: int = 1
    search_empty_fallback: str | None = "any"
    max_model_calls: int = 48
    context_tokens: int = 32768
    max_unread_shown: int = 18
    # Search results shown per request (BM25 pool of 50 after source diversity); rows ranked at or past
    # snippet_results within their request are listed by title and URL only. None shows every row with its snippet.
    visible_results: int = 6
    snippet_results: int | None = None
    # Thinking budget per role (None keeps the server-wide cap), L1 rounds, L3 caps.
    role_thinking_budgets: dict | None = None
    l1_rounds: int = 3
    l3_max_questions: int = 3
    l3_searches_to_settle: int = 2
    max_verifications: int = 2


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int = 0
    seconds: float = 0.0
    finish_reason: str = "stop"


class Model(Protocol):
    def generate(self, *, role: str, messages: list[dict], schema: dict, max_tokens: int) -> Generation: ...


class Episode:
    def __init__(self, case: dict, corpus: Corpus, model: Model, limits: Limits, arm: str,
                 clock: Callable[[], float] = time.monotonic):
        if {"label", "questions", "justification"} & case.keys():
            raise ValueError("gold fields must not reach the runtime")
        self.case, self.corpus, self.model, self.limits, self.arm = case, corpus, model, limits, arm
        self.clock, self.started = clock, clock()
        self.subquestions: list[dict] = []
        self.refs: dict[str, str] = {}          # short ref shown to the model -> chunk_id
        self.seen: dict[str, dict] = {}         # ref -> visible search row, in first-seen order
        self.passages: dict[str, dict] = {}     # ref -> read passage
        self.request_keys: set = set()
        self.searches: list[dict] = []
        self.feedback: list[str] = []
        self.events: list[dict] = []
        self.refine_cycles = 0
        self.extracts: dict[str, dict] = {}     # ref -> what the passage reports about a question
        self.h: dict = {}                       # harness node state (round, current question, streak)
        self.usage = {"model_calls": 0, "invalid_outputs": 0, "model_errors": 0, "input_tokens": 0, "output_tokens": 0,
                      "reasoning_tokens": 0, "searches": 0, "reads": 0}
        self.status = self.stop_reason = None
        self.final: dict | None = None

    # Budget
    def elapsed(self) -> float:
        return self.clock() - self.started

    def tokens_left(self) -> int:
        return self.limits.token_pool - self.usage["input_tokens"] - self.usage["output_tokens"]

    def can_continue(self) -> bool:
        return (self.tokens_left() >= self.limits.final_reserve_tokens + self.limits.call_output_tokens
                and self.limits.wall_seconds - self.elapsed() >= self.limits.final_reserve_seconds)

    def searches_left(self) -> int:
        return self.limits.searches - self.usage["searches"]

    def reads_left(self) -> int:
        return self.limits.reads - self.usage["reads"]

    def unread(self) -> list[str]:
        return [ref for ref in self.seen if ref not in self.passages]

    def visible_unread(self) -> list[str]:
        """Newest unread results shown to the model; read choices are limited to these.

        With snippet_results set, unread rows that carry a snippet are kept first and the newest title-only rows fill
        the remaining places, so long result lists do not push out the top results of earlier searches."""
        unread, cap, cut = self.unread(), self.limits.max_unread_shown, self.limits.snippet_results
        if cut is None:
            return unread[-cap:]
        top = [r for r in unread if self.seen[r].get("rank", 0) < cut][-cap:]
        rest = [r for r in unread if self.seen[r].get("rank", 0) >= cut][-(cap - len(top)):] if cap > len(top) else []
        keep = set(top) | set(rest)
        return [r for r in unread if r in keep]

    # Model calls
    def call(self, role: str, stage: str, instruction: str, schema: dict, final: bool = False,
             messages: list[dict] | None = None, budget_role: str | None = None,
             thinking_prefix: dict | None = None) -> dict:
        if not final and (not self.can_continue() or self.usage["model_calls"] >= self.limits.max_model_calls):
            raise BudgetStop(stage)
        if self.tokens_left() <= 0 or self.elapsed() >= self.limits.wall_seconds:
            raise BudgetExhausted(stage)
        cap = self.limits.final_output_tokens if final else self.limits.call_output_tokens
        messages = messages if messages is not None else prompts.render(self, instruction, schema)
        extra = {}
        budget = (self.limits.role_thinking_budgets or {}).get(budget_role or role)
        if budget is not None:
            extra["custom_params"] = {"thinking_budget": budget}
        if thinking_prefix is not None:
            # The host opens the model's thinking; the model continues that assistant turn.
            messages = [*messages, thinking_prefix]
            extra["continue_final_message"] = True
        # Conservative estimate (about 3 characters per token) keeps prompt plus output in context.
        estimate = sum(len(m["content"]) for m in messages) // 3 + len(str(schema)) // 3
        room = self.limits.context_tokens - estimate
        if room < cap:
            if not final:
                raise BudgetStop(f"{stage}: context")
            cap = room
        if cap < 1024:
            raise BudgetExhausted(f"{stage}: context")
        self.usage["model_calls"] += 1
        try:
            generation = self.model.generate(role=role, messages=messages, schema=schema,
                                             max_tokens=min(cap, self.tokens_left()), **({"extra": extra} if extra else {}))
        except ModelError as exc:
            self.usage["model_errors"] += 1
            self.events.append({"type": "model", "role": role, "stage": stage, "valid": False,
                                "error": str(exc), "usage_unknown": True})
            raise
        for key in ("input_tokens", "output_tokens", "reasoning_tokens"):
            self.usage[key] += getattr(generation, key)
        event = {"type": "model", "role": role, "stage": stage, "valid": False,
                 **{k: v for k, v in asdict(generation).items() if k != "text"}}
        self.events.append(event)
        try:
            if generation.finish_reason != "stop":
                raise InvalidOutput(f"{stage}: generation ended with {generation.finish_reason}")
            try:
                content = json.loads(generation.text)
            except json.JSONDecodeError as exc:
                raise InvalidOutput(f"{stage}: not JSON ({exc})") from None
            validate(content, schema)
        except InvalidOutput as exc:
            self.usage["invalid_outputs"] += 1
            event["error"] = str(exc)
            raise
        event["valid"] = True
        event["output"] = content
        return content

    # Tools
    def _ref(self, chunk_id: str) -> str:
        for ref, known in self.refs.items():
            if known == chunk_id:
                return ref
        ref = f"P{len(self.refs) + 1}"
        self.refs[ref] = chunk_id
        return ref

    def search(self, request: dict, subquestion_id: str | None = None) -> list[str]:
        """Run one request; returns refs that became visible for the first time."""
        request = {"query": request["query"], "match": request["match"]}
        key = request_key(request)
        if key in self.request_keys:
            self.events.append({"type": "duplicate_search", "input": request, "subquestion_id": subquestion_id})
            return []
        if self.searches_left() <= 0:
            raise BudgetStop("searches exhausted")
        self.request_keys.add(key)
        self.usage["searches"] += 1
        rows = self.corpus.search(request)
        # An empty all/phrase request reruns as any within the same budget unit; the entry records it.
        fallback = self.limits.search_empty_fallback
        fallback = fallback if not rows and fallback and request["match"] != fallback else None
        if fallback:
            rows = self.corpus.search({"query": request["query"], "match": fallback})
        refs, new = [], []
        for rank, row in enumerate(rows):
            ref = self._ref(row["chunk_id"])
            refs.append(ref)
            if ref not in self.seen:
                self.seen[ref] = dict(row, ref=ref, rank=rank)
                new.append(ref)
        entry = {"input": request, "subquestion_id": subquestion_id, "refs": refs, "new_refs": new,
                 "urls": [row["url"] for row in rows], "fallback": fallback}
        self.searches.append(entry)
        self.events.append({"type": "search", **entry})
        return new

    def read(self, refs: list[str]) -> list[str]:
        added = []
        for ref in refs:
            if ref not in self.seen:
                raise InvalidOutput(f"read of {ref} which no search result showed")
            if ref in self.passages:
                self.events.append({"type": "duplicate_read", "ref": ref})
                continue
            if self.reads_left() <= 0:
                raise BudgetStop("reads exhausted")
            self.usage["reads"] += 1
            self.passages[ref] = dict(self.corpus.read(self.refs[ref]), ref=ref)
            self.events.append({"type": "read", "ref": ref, "chunk_id": self.refs[ref],
                                "url": self.passages[ref]["url"]})
            added.append(ref)
        return added

    # Shared steps
    def add_subquestions(self, texts: list[str], origin: str) -> list[str]:
        ids = []
        for text in texts:
            # Models sometimes copy the rendered "Q4:" or "[Q4]" label into new text.
            text = re.sub(r"^\s*\[?Q\d+\]?[:.)]?\s*", "", text) or text
            sq_id = f"Q{len(self.subquestions) + 1}"
            self.subquestions.append({"id": sq_id, "text": text, "origin": origin})
            ids.append(sq_id)
        return ids

    def sq_ids(self) -> list[str]:
        return [sq["id"] for sq in self.subquestions]

    def finalize(self, content: dict, status: str, reason: str | None = None) -> None:
        pairs = []
        for pair in content["qa_pairs"]:
            refs = list(dict.fromkeys(pair["chunk_refs"]))
            if set(refs) - self.passages.keys():
                raise InvalidOutput("final cites a passage that was not read")
            pairs.append({"question": pair["question"], "answer": pair["answer"], "chunk_refs": refs,
                          "urls": list(dict.fromkeys(self.passages[r]["url"] for r in refs))})
        self.final = {"verdict": content["verdict"], "justification": content["justification"],
                      "qa_pairs": pairs}
        self.status, self.stop_reason = status, reason

    def record(self) -> dict:
        return {
            "schema": RECORD_SCHEMA, "retrieval_version": RETRIEVAL_VERSION,
            "case_id": self.case["case_id"], "arm": self.arm, "status": self.status,
            "stop_reason": self.stop_reason, "final": self.final, "subquestions": self.subquestions,
            "searches": self.searches,
            "reads": [{"ref": r, "chunk_id": p["chunk_id"], "url": p["url"]} for r, p in self.passages.items()],
            "refine_cycles": self.refine_cycles, "extracts": self.extracts,
            "usage": dict(self.usage, wall_seconds=round(self.elapsed(), 3)),
            "limits": asdict(self.limits), "events": self.events,
        }
