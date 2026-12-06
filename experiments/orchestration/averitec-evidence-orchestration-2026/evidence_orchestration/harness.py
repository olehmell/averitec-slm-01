"""The three control levels over one Episode: the host keeps the books, the model makes one narrow choice per call.

Shared parts: an exact state digest, rejected repeats kept out of the history, a per-passage extract after every
read that forms the evidence ledger, role-scoped views and a separate verdict step over the evidence alone.
L1 (fixed procedure) asks one question per round through three fixed rounds and the host reads; L2 (free agent)
chooses search, read or stop; L3 (graph agent) moves through a guarded graph with host-written thinking prefixes.
"""

from __future__ import annotations

import json
import re

from . import contracts, prompts
from .controller import BudgetExhausted, BudgetStop, Episode, ModelError
from .runner import Graph, run
from .schema import InvalidOutput, outline

# A deterministic marker for results that look like fact checks.
FACT_CHECK = re.compile(r"\b(fact[- ]?check\w*|false|fake|hoax|misleading|debunk\w*|no evidence|baseless|misinformation)\b",
                        re.IGNORECASE)


# Views

def _passage(p: dict) -> str:
    return f"[{p['ref']}] {p['title']} | {p['url']}\n{p['text']}"


def looks_like_fact_check(row: dict) -> bool:
    return bool(FACT_CHECK.search(f"{row.get('title', '')} {row.get('snippet', '')}"))


def budget_line(ep: Episode) -> str:
    return (f"Searches: {ep.usage['searches']} used, {ep.searches_left()} left. "
            f"Reads: {ep.usage['reads']} used, {ep.reads_left()} left.")


def searches_block(ep: Episode) -> list[str]:
    if not ep.searches:
        return ["Searches run: none yet."]
    lines = ["Searches run (each query once; repeating one returns nothing new):"]
    for i, s in enumerate(ep.searches, 1):
        target = f" for {s['subquestion_id']}" if s.get("subquestion_id") else ""
        lines.append(f"{i}. {s['input']['query']!r} ({s['input']['match']}){target}: "
                     f"{len(s['refs'])} results, {len(s['new_refs'])} new")
    return lines


def unread_block(ep: Episode) -> list[str]:
    refs = ep.visible_unread()
    if not refs:
        return ["Found, not read: none."]
    lines = ["Found, not read (snippets only; open with read):"]
    cut = ep.limits.snippet_results
    for ref in refs:
        row = ep.seen[ref]
        mark = " [looks like a fact check]" if looks_like_fact_check(row) else ""
        snippet = "" if cut is not None and row.get("rank", 0) >= cut else f"\n  {row['snippet']}"
        lines.append(f"[{ref}]{mark} {row['title']} | {row['url']}{snippet}")
    return lines


def ledger_block(ep: Episode) -> list[str]:
    """What the read passages report, grouped by question; passages that do not address it are listed by ref."""
    if not ep.passages:
        return ["Read so far: nothing."]
    groups: dict[str | None, list[str]] = {}
    for ref in ep.passages:
        row = ep.extracts.get(ref)
        if row is None:
            continue
        line = f"[{ref}] ({row['addresses']}) {row['extract']}" if row["addresses"] != "no" else f"[{ref}] does not address it"
        groups.setdefault(row["question_id"], []).append(line)
    lines = ["What the passages you read report:"]
    for sq in ep.subquestions:
        lines.append(f"{sq['id']}: {sq['text']}")
        lines += [f"  {x}" for x in groups.get(sq["id"], ["no passage read for it yet"])]
    if None in groups:
        lines += [f"  {x}" for x in groups[None]]
    return lines


def messages(system: str, lines: list[str], task: str, schema: dict) -> list[dict]:
    user = "\n".join([*lines, "", f"Task: {task}", "", f"Answer format (JSON): {outline(schema)}"])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def claim_lines(ep: Episode) -> list[str]:
    return [f"Claim: {ep.case['claim']}", f"Claim date: {ep.case['claim_date']}"]


def evidence_refs(ep: Episode) -> list[str]:
    """Passages the verdict sees: everything read, ordered by the extractor's answer (yes, partly, no)."""
    rank = {"yes": 0, "partly": 1, "no": 2}
    return sorted(ep.passages, key=lambda r: rank.get(ep.extracts.get(r, {}).get("addresses"), 1))


# Nodes shared by the levels

def current_question(ep: Episode) -> dict | None:
    current = ep.h.get("question")
    return next((sq for sq in ep.subquestions if sq["id"] == current), None)


def extract(ep: Episode, refs: list[str], question: dict | None) -> None:
    """One short call per newly read passage; L2 asks about the claim itself."""
    asked = question["text"] if question else f"What does the passage report about the claim: {ep.case['claim']}"
    for ref in refs:
        schema = contracts.extract()
        lines = [*claim_lines(ep), "", f"Question: {asked}", "", "Passage:", _passage(ep.passages[ref])]
        out = ep.call("extractor", "extract", "", schema,
                      messages=messages(prompts.EXTRACT_SYSTEM, lines, prompts.EXTRACT_STEP, schema))
        ep.extracts[ref] = {"question_id": question["id"] if question else None, **out}


def ask_question(ep: Episode, first: bool) -> dict:
    schema = contracts.question()
    lines = [*claim_lines(ep)] if first else [*claim_lines(ep), "", *ledger_block(ep)]
    task = prompts.FIRST_QUESTION if first else prompts.NEXT_QUESTION
    out = ep.call("questioner", "question", "", schema, messages=messages(prompts.QUESTION_SYSTEM, lines, task, schema))
    sq_id = ep.add_subquestions([out["question"]], "question")[0]
    ep.h["question"] = sq_id
    ep.h["round"] = ep.h.get("round", 0) + 1
    return current_question(ep)


def write_verdict(ep: Episode, forced: str | None = None) -> dict:
    """The verdict call sees only the claim and the evidence passages."""
    refs = evidence_refs(ep)
    schema = contracts.final(refs)
    instruction = prompts.FORCED_FINAL if forced else prompts.FINAL
    lines = [*claim_lines(ep)]
    if refs:
        lines += ["", "Read passages:", *(_passage(ep.passages[r]) for r in refs)]
    draft = ep.call("finalizer", "forced_final" if forced else "final", instruction, schema, final=True,
                    messages=messages(prompts.SYSTEM, lines, instruction, schema))
    if forced:
        ep.events.append({"type": "forced_final", "reason": forced})
    return draft


RRF_K = 60


def host_reads(ep: Episode, subquestion_ids: list[str]) -> None:
    """L1 read rule: unread results ranked by reciprocal-rank fusion over the subquestion's queries.

    A passage returned by several of the subquestion's queries outranks a single top hit; one per document.
    """
    for sq_id in subquestion_ids:
        fused: dict[str, float] = {}
        for entry in ep.searches:
            if entry["subquestion_id"] == sq_id:
                for rank, ref in enumerate(entry["refs"]):
                    fused[ref] = fused.get(ref, 0.0) + 1 / (RRF_K + rank + 1)
        picked, docs = [], set()
        for ref in sorted(fused, key=fused.get, reverse=True):  # stable: ties keep first appearance
            row = ep.seen[ref]
            if ref in ep.passages or row["doc_id"] in docs:
                continue
            picked.append(ref)
            docs.add(row["doc_id"])
        picked = picked[:ep.limits.l1_reads_per_subquestion][:max(ep.reads_left(), 0)]
        if picked:
            ep.read(picked)


# L1: three fixed rounds of question -> planned queries -> host reads -> extracts, then the verdict

def l1_question(ep):
    ask_question(ep, first=not ep.subquestions)
    return "plan"


def l1_plan(ep):
    question = current_question(ep)
    schema = contracts.queries()
    lines = [*claim_lines(ep), "", f"Current question {question['id']}: {question['text']}", "", *searches_block(ep)]
    out = ep.call("planner", "plan", "", schema, messages=messages(prompts.SEARCH_SYSTEM, lines, prompts.PLAN_STEP, schema))
    for query in out["queries"]:
        if ep.searches_left() <= 0:
            break
        ep.search({"query": query, "match": "any"}, question["id"])
    return "read"


def l1_read(ep):
    before = set(ep.passages)
    host_reads(ep, [ep.h["question"]])
    extract(ep, [r for r in ep.passages if r not in before], current_question(ep))
    return "question" if ep.h["round"] < ep.limits.l1_rounds else "verdict"


def finish(ep):
    ep.finalize(write_verdict(ep), "final")


L1 = Graph("L1", "question", {"question": l1_question, "plan": l1_plan, "read": l1_read, "verdict": finish},
           {"question": ("plan",), "plan": ("read",), "read": ("question", "verdict")})


# L2: the model chooses search, read or stop; stop leads to the verdict

def l2_router(ep):
    if ep.h.get("idle", 0) >= ep.limits.l2_no_progress_limit:
        ep.events.append({"type": "stop", "reason": "no_progress"})
        ep.h["forced"] = "no_progress"
        return "verdict"
    unread = ep.visible_unread()
    max_reads = min(ep.limits.max_reads_per_step, ep.reads_left())
    schema = contracts.l2_router(unread, ep.searches_left() > 0, max_reads)
    lines = [*claim_lines(ep), "", budget_line(ep), "", *searches_block(ep), "", *ledger_block(ep), "",
             *unread_block(ep)]
    action = ep.call("agent", "agent", "", schema, messages=messages(prompts.SEARCH_SYSTEM, lines, prompts.L2_ROUTER, schema))
    kind = action.pop("action")
    if kind == "stop":
        ep.events.append({"type": "stop", "reason": action["reason"]})
        return "verdict"
    if kind == "search":
        progress = bool(ep.search(action))
    else:
        new = ep.read(action["chunk_refs"])
        extract(ep, new, None)
        progress = bool(new)
    ep.h["idle"] = 0 if progress else ep.h.get("idle", 0) + 1
    return "router"


def l2_verdict(ep):
    forced = ep.h.get("forced")
    ep.finalize(write_verdict(ep, forced), "forced_final" if forced else "final", forced)


L2 = Graph("L2", "router", {"router": l2_router, "verdict": l2_verdict}, {"router": ("router", "verdict")})


# L3: question -> {search | read | next_question | verdict} under guards, then the verifier

def searches_for(ep: Episode, sq_id: str) -> int:
    return sum(s["subquestion_id"] == sq_id for s in ep.searches)


def settled(ep: Episode, sq: dict) -> bool:
    addressed = any(row["question_id"] == sq["id"] and row["addresses"] != "no" for row in ep.extracts.values())
    return addressed or searches_for(ep, sq["id"]) >= ep.limits.l3_searches_to_settle


def l3_allowed(ep: Episode) -> list[str]:
    unread, reads = ep.visible_unread(), ep.reads_left() > 0
    must_read = ep.h.get("streak", 0) >= ep.limits.l3_search_streak_max and unread and reads
    fact_checks_unread = reads and any(looks_like_fact_check(ep.seen[r]) for r in unread)
    allowed = []
    if ep.searches_left() > 0 and not must_read:
        allowed.append("search")
    if unread and reads:
        allowed.append("read")
    if settled(ep, current_question(ep)) and len(ep.subquestions) < ep.limits.l3_max_questions and not must_read:
        allowed.append("next_question")
    if all(settled(ep, sq) for sq in ep.subquestions) and not fact_checks_unread and not must_read:
        allowed.append("verdict")
    return allowed


def thinking_prefix(ep: Episode, allowed: list[str]) -> dict:
    """The host opens the thinking with the state, so the model does not rebuild it."""
    question = current_question(ep)
    unread = ep.visible_unread()
    checks = sum(looks_like_fact_check(ep.seen[r]) for r in unread)
    addressed = sum(1 for row in ep.extracts.values() if row["question_id"] == question["id"] and row["addresses"] != "no")
    text = (f"State: current question {question['id']} has {addressed} passages that address it and "
            f"{searches_for(ep, question['id'])} searches. {len(unread)} results are found but not read"
            f"{f', {checks} of them look like fact checks' if checks else ''}. "
            f"{ep.searches_left()} searches and {ep.reads_left()} reads are left. Allowed now: {', '.join(allowed)}. "
            f"Which of these helps the fact-check most, and why:")
    if ep.h["prefix_variant"] == "content":
        return {"role": "assistant", "content": "<think>\n" + text}
    return {"role": "assistant", "content": "", "reasoning_content": text}


def l3_question(ep):
    ask_question(ep, first=True)
    return "step"


def l3_step(ep):
    allowed = l3_allowed(ep)
    if not allowed:
        ep.h["forced"] = "no_allowed_transition"
        return "verdict"
    if ep.h.get("idle", 0) >= ep.limits.l2_no_progress_limit:  # the same rule as L2: three steps without progress
        ep.h["forced"] = "no_progress"
        return "verdict"
    question = current_question(ep)
    unread = ep.visible_unread()
    schema = contracts.l3_step(allowed, unread, min(ep.limits.max_reads_per_step, max(ep.reads_left(), 1)),
                                  ep.limits.max_requests_per_step)
    lines = [*claim_lines(ep), "", budget_line(ep), "", f"Current question {question['id']}: {question['text']}", "",
             *searches_block(ep), "", *ledger_block(ep), "", *unread_block(ep)]
    if ep.feedback:
        lines += ["", "Controller feedback:", *ep.feedback]
    task = prompts.L3_STEP.format(allowed=", ".join(allowed))
    prefix = thinking_prefix(ep, allowed) if ep.h.get("prefix_variant") else None
    step = ep.call("controller", "l3_step", "", schema, thinking_prefix=prefix,
                   messages=messages(prompts.SEARCH_SYSTEM, lines, task, schema))
    choice = step["next"]
    ep.h["streak"] = ep.h.get("streak", 0) + 1 if choice == "search" else 0
    progress = True
    if choice == "search":
        new = []
        for request in step["requests"]:
            if ep.searches_left() <= 0:
                break
            new += ep.search(request, question["id"])
        progress = bool(new)
    elif choice == "read":
        new = ep.read(step["chunk_refs"])
        extract(ep, new, question)
        progress = bool(new)
    elif choice == "next_question":
        ep.h["question"] = ep.add_subquestions([step["question"]], "next_question")[0]
    else:
        return "verdict"
    ep.h["idle"] = 0 if progress else ep.h.get("idle", 0) + 1
    return "step"


def l3_verdict(ep):
    forced = ep.h.get("forced")
    ep.h["draft"] = write_verdict(ep, forced)
    return None if forced else "verify"


def l3_verify(ep):
    draft = ep.h["draft"]
    check = ep.call("verifier", "verify", prompts.VERIFY.format(draft=json.dumps(draft)), contracts.verifier())
    ep.events.append({"type": "verification", **check})
    ep.h["verifications"] = ep.h.get("verifications", 0) + 1
    if check["supported"] or ep.h["verifications"] >= ep.limits.max_verifications:
        return None
    ep.feedback = [f"Verification found unsupported statements: {check['unsupported']}"]
    ep.h["draft"] = None
    return "step"


L3 = Graph("L3", "question",
           {"question": l3_question, "step": l3_step, "verdict": l3_verdict, "verify": l3_verify},
           {"question": ("step",), "step": ("step", "verdict"), "verdict": ("verify",), "verify": ("step",)})

GRAPHS = {"L1": L1, "L2": L2, "L3": L3}


def run_case(arm: str, ep: Episode, thinking_prefix_variant: str | None = None) -> dict:
    # Thinking prefixes apply to L3 only.
    ep.h = {"prefix_variant": thinking_prefix_variant if arm == "L3" else None}
    try:
        try:
            run(GRAPHS[arm], ep)
            if arm == "L3" and ep.final is None and ep.h.get("draft") is not None:
                status = "forced_final" if ep.h.get("forced") else "final"
                ep.finalize(ep.h["draft"], status, ep.h.get("forced"))
        except BudgetStop as exc:
            ep.finalize(write_verdict(ep, f"budget_reserve:{exc}"), "forced_final", f"budget_reserve:{exc}")
    except BudgetExhausted as exc:
        ep.status, ep.stop_reason = "budget_exhausted", str(exc)
    except InvalidOutput as exc:
        ep.status, ep.stop_reason = "invalid_output", str(exc)
    except ModelError as exc:
        ep.status, ep.stop_reason = "model_error", str(exc)
    record = ep.record()
    return record
