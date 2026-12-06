"""Stage output schemas. Allowed IDs are enumerated so decoding cannot invent them."""

from __future__ import annotations

from .corpus import MATCH_MODES
from .schema import TEXT, arr, const, enum, obj

VERDICTS = ("Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking")
QUERY = {"type": "string", "minLength": 1, "maxLength": 300}


def refs(allowed, minimum: int = 0, maximum: int = 4) -> dict:
    return arr(enum(allowed), minimum, maximum) if allowed else arr(TEXT, 0, 0)


def request(subquestion_ids=None) -> dict:
    properties = {"query": QUERY, "match": enum(MATCH_MODES)}
    if subquestion_ids:
        properties = {"subquestion_id": enum(subquestion_ids), **properties}
    return obj(properties)








def final_fields(read_refs) -> dict:
    pair = obj({"question": TEXT, "answer": TEXT, "chunk_refs": refs(read_refs)})
    return {"verdict": enum(VERDICTS), "justification": TEXT, "qa_pairs": arr(pair, 1, 10)}


def final(read_refs) -> dict:
    return obj(final_fields(read_refs))








def verifier() -> dict:
    return obj({"supported": {"type": "boolean"}, "unsupported": arr(TEXT, 0, 5)})


ASSERTION_STATUSES = ("confirmed", "contradicted", "unaddressed")


def verdict_step(read_refs) -> dict:
    """Claim-only verdict: per-question status first, the label last, so the fields carry the reasoning."""
    row = obj({"question": TEXT, "answer": TEXT, "status": enum(ASSERTION_STATUSES), "chunk_refs": refs(read_refs)})
    return obj({"questions": arr(row, 1, 6), "misleading": {"type": "boolean"}, "justification": TEXT,
                "verdict": enum(VERDICTS)})


# Harness role schemas.
EXTRACT_ADDRESSES = ("yes", "partly", "no")


def extract() -> dict:
    return obj({"addresses": enum(EXTRACT_ADDRESSES), "extract": TEXT})


def question() -> dict:
    return obj({"question": TEXT})


def queries() -> dict:
    return obj({"queries": arr(QUERY, 1, 3)})


def l2_router(unread_refs, can_search: bool, max_reads: int) -> dict:
    branches = [obj({"action": const("stop"), "reason": TEXT})]
    if unread_refs and max_reads:
        branches.insert(0, obj({"action": const("read"), "chunk_refs": refs(unread_refs, 1, max_reads)}))
    if can_search:
        branches.insert(0, obj({"action": const("search"), **request()["properties"]}))
    return {"anyOf": branches}


def l3_step(allowed, unread_refs, max_reads: int, max_requests: int) -> dict:
    branch = {
        "search": lambda: obj({"next": const("search"), "requests": arr(request(), 1, max_requests)}),
        "read": lambda: obj({"next": const("read"), "chunk_refs": refs(unread_refs, 1, max_reads)}),
        "next_question": lambda: obj({"next": const("next_question"), "question": TEXT}),
        "verdict": lambda: obj({"next": const("verdict"), "reason": TEXT}),
    }
    return {"anyOf": [branch[name]() for name in allowed]}
