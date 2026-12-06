"""Model-facing text: shared rules, the role prompts of the harness and the claim-only control."""

from __future__ import annotations

from .schema import outline

SEARCH_RULES = (
    "You check a factual claim using only a closed collection of web pages captured for this claim. "
    "Nothing outside the collection is available. "
    "Search ranks passage body text with BM25. The match value chooses broad term matching (any), "
    "one match for each analyzed term (all), or a contiguous phrase (phrase). Inflected forms may "
    "differ, so choose words likely to occur in the body. The query holds search words only; set "
    "the mode in match. Keep queries short, a few key words rather than a sentence, since long "
    "queries dilute the ranking; the exact length does not matter. Use any for key terms, all for "
    "a few terms that must co-occur, and phrase only for an exact name or short quotation; if all "
    "or phrase finds nothing, the search falls back to any. Fact-check "
    "pages use words such as false, fact check, hoax or conspiracy, so a query with such a word can "
    "find a debunk. The collection was gathered by searching "
    "for this claim, so pages that repeat, report or fact-check it are often present: search first "
    "with the claim's own distinctive words (names, numbers, places), then vary them. Search "
    "snippets serve as navigation; read a passage by its P-reference to see its full text, and open "
    "several promising passages in one read step. Treat an empty result as specific to that search "
    "request. Cite only passages you have read.\n"
)
LABEL_RULES = (
    "Verdict labels: Supported (the evidence supports the claim); Refuted (the evidence contradicts "
    "the claim, or the claim is fabricated); Not Enough Evidence (the evidence neither supports nor "
    "refutes it); Conflicting Evidence/Cherrypicking (the evidence both supports and refutes it, or "
    "the claim is technically true but misleading by omission). Judge the claim's main point: "
    "rounding or minor wording differences do not prevent Supported, and a figure may be derived "
    "from read numbers by simple arithmetic (a share from two counts); a credible counterexample to a "
    "general claim, or credible sources calling the claim false, fabricated or a baseless conspiracy "
    "theory, make it Refuted. When the claim reports what someone said, judge whether the statement "
    "itself is true; a page showing that the words were said confirms only the quotation. Use Not "
    "Enough Evidence only when the read passages do not address the main point.\n"
)
ANSWER_JSON = "Answer only with JSON matching the given schema."
SYSTEM = SEARCH_RULES + LABEL_RULES + ANSWER_JSON

CLAIM_ONLY_SYSTEM = (
    "You decide the verdict on a factual claim. No passages are available: use what you know about "
    "the events up to the claim date.\n" + LABEL_RULES + ANSWER_JSON
)
CLAIM_ONLY_STEP = (
    "Follow the same order as a fact-checker: questions for the deciding assertions, each answered from "
    "your own knowledge with status confirmed, contradicted, or unaddressed when you do not know; then "
    "misleading; then the verdict last by the same label rules. Cite no passages."
)

FINAL = (
    "Give the verdict. Each question-answer pair answers one question needed for the verdict and "
    "cites the read passages it comes from."
)
FORCED_FINAL = (
    "The search budget or step limit is reached. Give the verdict that the read passages best "
    "support, by the same label rules as any final."
)
VERIFY = (
    "Check the draft verdict below against the read passages only. It is supported when every "
    "answer and the verdict follow from the cited passages. List any unsupported statements.\n"
    "Draft: {draft}"
)


def _budget(ep) -> str:
    return (f"Budget: searches {ep.usage['searches']}/{ep.limits.searches}, reads "
            f"{ep.usage['reads']}/{ep.limits.reads}, refine cycles {ep.refine_cycles}/"
            f"{ep.limits.refine_cycles_max}.")


def render(ep, instruction: str, schema: dict | None = None) -> list[dict]:
    """Full state view, used by the L3 verifier."""
    lines = [f"Claim: {ep.case['claim']}", f"Claim date: {ep.case['claim_date']}"]
    if ep.subquestions:
        lines += ["", "Subquestions:", *(f"{sq['id']}: {sq['text']}" for sq in ep.subquestions)]
    if ep.searches:
        lines += ["", "Searches so far:"]
        lines += [f"- query: {s['input']['query']!r}, match: {s['input']['match']}"
                  + (f" (no results; fell back to {s['fallback']})" if s.get("fallback") else "")
                  + f", results: {len(s['refs'])}"
                  + ("" if s["refs"] else " (shorten the query)") for s in ep.searches]
    unread = ep.visible_unread()
    if unread:
        lines += ["", "Unread results:"]
        cut = ep.limits.snippet_results
        for ref in unread:
            row = ep.seen[ref]
            snippet = "" if cut is not None and row.get("rank", 0) >= cut else f"\n  {row['snippet']}"
            lines.append(f"[{ref}] {row['title']} | {row['url']}{snippet}")
    if ep.passages:
        lines += ["", "Read passages:"]
        lines += [f"[{ref}] {p['title']} | {p['url']}\n{p['text']}" for ref, p in ep.passages.items()]
    if ep.feedback:
        lines += ["", "Controller feedback:", *ep.feedback]
    lines += ["", _budget(ep), "", f"Task: {instruction}"]
    if schema is not None:
        # Decoding enforces the schema; showing its outline spares the model guessing the format.
        lines += ["", f"Answer format (JSON): {outline(schema)}"]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


# Harness roles: one narrow choice per call over a role-scoped view.
LOOP_NOTE = (
    "You work in steps. After each step the system runs your action and shows the updated state: the searches "
    "run so far with how many new results each gave, the results found but not read (snippets only), and what "
    "each passage you read reports. Counts and lists in the state are exact; you do not need to recompute them.\n"
)
SEARCH_SYSTEM = SEARCH_RULES + LOOP_NOTE + ANSWER_JSON
EXTRACT_SYSTEM = (
    "You read one web passage for a fact-check and report only what the passage itself states.\n" + ANSWER_JSON
)
EXTRACT_STEP = (
    "Say whether the passage addresses the question or any other assertion of the claim (yes, partly or no) and, "
    "in one or two sentences, what it reports about it, keeping names, figures and dates as written. Background "
    "on the same people, events or figures counts as partly. If the passage calls the claim false, misleading or "
    "a hoax, or reports something different from the claim, say so. A passage that only repeats the claim, or "
    "shows who said it, reports that and nothing more. Answer no only when the passage is about something else."
)
QUESTION_SYSTEM = "You plan a fact-check of a claim as a sequence of questions.\n" + ANSWER_JSON
FIRST_QUESTION = (
    "Write the first question to check: the one whose answer most decides whether the claim is true. Keep the "
    "claim's names, figures and dates. For a claim about what someone said, ask whether the statement itself is "
    "true. Ask about the fact, not about whether sources exist."
)
NEXT_QUESTION = (
    "Given the evidence so far, write the next question whose answer most decides the verdict and is not yet "
    "answered. It may follow from an answer above (a figure, date or event that now needs checking) or look for "
    "evidence against the current reading. Ask about the fact, not about whether sources exist."
)
PLAN_STEP = (
    "Write one to three short search queries for the current question. The first uses the claim's own "
    "distinctive words; the others use the words a report or official source would use."
)
L2_ROUTER = (
    "Choose the next action: search, read passages from the results, or stop. Stop when the evidence is enough; "
    "the verdict is written in a separate step from the passages you read. Read all promising results together "
    "in one step.\n"
    "Work as a fact-checker. The claim usually makes several assertions: who acted, what happened, a figure, a "
    "date, a cause. Search for each assertion that decides the verdict, first with the claim's distinctive words, "
    "then with the words a report or official source would use. Before stopping, also search for a fact check or "
    "for evidence against your current reading (for example the topic with false, misleading or fact check). "
    "Results marked as looking like a fact check are worth reading.\n"
    "The evidence is enough when every deciding assertion is answered by a passage you read that reports the fact "
    "itself, or when a credible passage refutes the main point. It is not yet enough when you have run a single "
    "search, when the passages only repeat the claim or show who said it, or when a figure or date in the claim "
    "has not been compared with one you read. Stopping too early is the most common mistake."
)
L3_STEP = (
    "Choose the next step from: {allowed}. search: queries for the current question. read: open promising passages "
    "from the results. next_question: the current question is settled; write the next one. verdict: the evidence "
    "is enough to decide; the verdict is written in a separate step. The system allows verdict only when every "
    "question has a passage that addresses it or was searched without one, and asks you to read after two "
    "searches in a row and to read results that look like fact checks first."
)
