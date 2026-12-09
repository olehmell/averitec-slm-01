"""Recompute Tables 2-4 (0-1 scale), the tests of Table 3, the loss types and the values plotted in Fig. 4 of the article from the released per-claim metrics.

    uv run python experiments/orchestration/averitec-evidence-orchestration-2026/reproduce_tables.py [--check]

Standard library only; no model access or AVeriTeC text is needed. --check compares the output with results/tables.md.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NEI = "Not Enough Evidence"
LABELS = ("Supported", "Refuted", NEI, "Conflicting Evidence/Cherrypicking")
RESAMPLES = 10_000
# One seed per family of contrasts: the three levels, the adapters, the development list-length comparison.
SEEDS = {"levels": 20261203, "adapters": 20261205, "development": 20261206, "tests": 20261209}
# Accuracy contrasts declared primary before compute (RQ1 and RQ6); Holm's correction runs over these four.
PRIMARY = (("L2", "L1"), ("L3", "L1"), ("L2_shared", "L2"), ("L2_per_role", "L2"))
ROLE_BUDGETS = {"agent": 2048, "extractor": 1024, "finalizer": 4096}
LOSSES = (("no_final", "No final (invalid output)"),
          ("submitted_nei", "Submitted Not Enough Evidence"),
          ("wrong_with_gold_evidence", "Gold evidence present (Ev2R > 0.5), wrong verdict"),
          ("gold_not_surfaced", "Gold page never in the visible results"),
          ("gold_surfaced_not_read", "Gold page in the results, not read"),
          ("gold_read_not_carried", "Gold page read, evidence not carried into the final"))
NAMES = {"L1": "L1 fixed procedure", "L2": "L2 free agent", "L3": "L3 graph agent",
         "L2_rerun": "L2 base, same-server rerun", "L2_shared": "L2 + shared adapter",
         "L2_per_role": "L2 + per-role adapters"}
SHORT = {"L2_rerun": "rerun", "L2_shared": "shared", "L2_per_role": "per-role", "AR": "always Refuted"}


def load(name: str) -> dict[str, dict[str, dict]]:
    """claim_id -> condition -> row, in file order."""
    claims: dict[str, dict[str, dict]] = {}
    with (RESULTS / name).open() as f:
        for row in csv.DictReader(f):
            for key in ("correct", "averitec_ev2r", "gold_surfaced", "gold_read", "gold_cited", "input_tokens",
                        "output_tokens"):
                row[key] = int(row[key]) if row[key] else 0
            for key in ("ev2r_recall", "wall_seconds"):
                row[key] = float(row[key]) if row[key] else 0.0
            row["verdict"] = row["verdict"] or NEI
            claims.setdefault(row["claim_id"], {})[row["condition"]] = row
    for rows in claims.values():
        gold = next(iter(rows.values()))["gold_label"]
        rows["AR"] = {"correct": int(gold == "Refuted"), "gold_label": gold}
    return claims


def macro_f1(pairs: list[tuple[str, str]]) -> float:
    scores = []
    for label in LABELS:
        tp = sum(p == label and g == label for p, g in pairs)
        predicted, actual = sum(p == label for p, _ in pairs), sum(g == label for _, g in pairs)
        scores.append(2 * tp / (predicted + actual) if predicted + actual else 0.0)
    return round(fmean(scores), 4)


def fmt(x: float, digits: int, scale: float = 1, sign: bool = False) -> str:
    """Round half away from zero after the 4-decimal precision of the recorded measures; U+2212 for minus."""
    value = Decimal(str(round(x, 4))) * Decimal(str(scale))
    text = str(value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    if sign and not text.startswith("-") and Decimal(text) != 0:
        text = "+" + text
    return text.replace("-", "\u2212")


def paired(claims: list[dict], a: str, b: str, seed: int) -> dict[str, tuple]:
    """Paired bootstrap over claims: difference, 95% interval and (only a, only b) counts per measure."""
    rng = random.Random(seed)
    n = len(claims)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(RESAMPLES)]
    quantile = lambda boot, p: boot[min(RESAMPLES - 1, int(p * RESAMPLES))]  # noqa: E731
    evidence = b not in ("C0", "AR")  # the claim-only control and the majority label have a verdict only
    measures = ("correct", "averitec_ev2r", "ev2r_recall") if evidence else ("correct",)
    out = {}
    for m in measures:
        diff = [c[a][m] - c[b][m] for c in claims]
        boot = sorted(sum(diff[i] for i in d) / n for d in draws)
        out[m] = (sum(diff) / n, quantile(boot, 0.025), quantile(boot, 0.975),
                  sum(x > 0 for x in diff), sum(x < 0 for x in diff))
    if evidence:
        # macro-F1 is not a per-claim mean, so each resample recomputes it for both conditions
        f1 = lambda idx, cond: macro_f1([(claims[i][cond]["verdict"], claims[i][cond]["gold_label"]) for i in idx])  # noqa: E731
        boot = sorted(f1(d, a) - f1(d, b) for d in draws)
        out["macro_f1"] = (f1(range(n), a) - f1(range(n), b), quantile(boot, 0.025), quantile(boot, 0.975))
    return out


def interval(entry: tuple, digits: int, scale: float, counts: bool = False) -> str:
    """Difference [95% interval], bold when the interval excludes zero."""
    diff, low, high = entry[:3]
    head = fmt(diff, digits, scale, sign=True)
    text = (f"**{head}**" if low > 0 or high < 0 else head) + f" [{fmt(low, digits, scale)}, {fmt(high, digits, scale)}]"
    return text + (f" ({entry[3]}:{entry[4]})" if counts else "")


def unit(entry: tuple, counts: bool = False) -> str:
    return interval(entry, 3, 1, counts)


def loss_type(r: dict) -> str | None:
    """Loss type of a wrong verdict, checked in a fixed order."""
    if r["correct"]:
        return None
    if r["status"] == "invalid_output":
        return "no_final"
    if r["verdict"] == NEI:
        return "submitted_nei"
    if r["ev2r_recall"] > 0.5:
        return "wrong_with_gold_evidence"
    if not r["gold_surfaced"]:
        return "gold_not_surfaced"
    return "gold_surfaced_not_read" if not r["gold_read"] else "gold_read_not_carried"


def table2(claims: list[dict]) -> list[str]:
    lines = ["Table 2. Results on the 300 held-out claims", "",
             "| Condition | Accuracy | Macro-F1 | Ev2R recall | AVeriTeC-Ev2R | Tokens per claim | Median episode, s |",
             "|:--|--:|--:|--:|--:|--:|--:|"]
    for cond, name in NAMES.items():
        rows = [c[cond] for c in claims]
        tokens = f"{fmean(r['input_tokens'] + r['output_tokens'] for r in rows) / 1000:.0f}k" if cond in ("L1", "L2", "L3") else "–"
        lines.append(f"| {name} | {fmt(fmean(r['correct'] for r in rows), 3)} | "
                     f"{fmt(macro_f1([(r['verdict'], r['gold_label']) for r in rows]), 3)} | "
                     f"{fmt(fmean(r['ev2r_recall'] for r in rows), 3)} | {fmt(fmean(r['averitec_ev2r'] for r in rows), 3)} | "
                     f"{tokens} | {fmt(median(r['wall_seconds'] for r in rows), 0)} |")
    for cond, name in (("C0", "C0, claim only"), ("AR", "Always Refuted")):
        lines.append(f"| {name} | {fmt(fmean(c[cond]['correct'] for c in claims), 3)} | | | | | |")
    return lines


def table3(claims: list[dict]) -> list[str]:
    """Table 3 of the article, then the claims right under only one side of each contrast (cited in the text)."""
    by_id = sorted(claims, key=lambda c: c["L1"]["claim_id"])
    levels = [("levels", claims, a, b) for a, b in (("L2", "L1"), ("L3", "L1"), ("L3", "L2"))]
    adapters = [("adapters", by_id, a, b) for a, b in (
        ("L2_shared", "L2"), ("L2_per_role", "L2"), ("L2_shared", "L2_per_role"), ("L2_shared", "L2_rerun"),
        ("L2_per_role", "L2_rerun"), ("L2_rerun", "L2"))]
    controls = [("levels", claims, "L2", "C0"), ("levels", claims, "L2", "AR"), ("adapters", by_id, "L2_shared", "C0")]
    name = lambda a, b: f"{SHORT.get(a, a)} − {SHORT.get(b, b)}"
    lines = ["Table 3. Paired differences with 95% bootstrap intervals; bold in the article: the interval excludes zero", "",
             "| Contrast | Accuracy | Macro-F1 | AVeriTeC-Ev2R | Ev2R recall |", "|:--|:--|:--|:--|:--|"]
    extra = ["", "Claims right only under the first : only under the second condition", "",
             "| Contrast | Accuracy | AVeriTeC-Ev2R |", "|:--|--:|--:|"]
    for family, rows, a, b in levels + adapters + controls:
        p = paired(rows, a, b, SEEDS[family])
        if "averitec_ev2r" in p and (family, rows, a, b) not in controls:
            lines.append(f"| {name(a, b)} | {unit(p['correct'])} | {unit(p['macro_f1'])} | {unit(p['averitec_ev2r'])} | "
                         f"{unit(p['ev2r_recall'])} |")
            extra.append(f"| {name(a, b)} | {p['correct'][3]}:{p['correct'][4]} | "
                         f"{p['averitec_ev2r'][3]}:{p['averitec_ev2r'][4]} |")
        else:
            lines.append(f"| {name(a, b)} | {unit(p['correct'])} | – | – | – |")
            extra.append(f"| {name(a, b)} | {p['correct'][3]}:{p['correct'][4]} | – |")
    return lines + extra


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test: a binomial test on the discordant claims."""
    n, k = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def permutation(claims: list[dict], a: str, b: str, measure: str, rng: random.Random) -> float:
    """Two-sided paired permutation test: each claim's two conditions are swapped with probability 1/2."""
    n = len(claims)
    if measure == "macro_f1":
        stat = lambda swap: macro_f1([(c[b if s else a]["verdict"], c[a]["gold_label"]) for c, s in zip(claims, swap)]) - \
            macro_f1([(c[a if s else b]["verdict"], c[a]["gold_label"]) for c, s in zip(claims, swap)])  # noqa: E731
    else:
        diff = [c[a][measure] - c[b][measure] for c in claims]
        stat = lambda swap: sum(-d if s else d for d, s in zip(diff, swap)) / n  # noqa: E731
    observed = abs(stat([False] * n))
    hits = sum(abs(stat([rng.random() < 0.5 for _ in range(n)])) >= observed - 1e-12 for _ in range(RESAMPLES))
    return (hits + 1) / (RESAMPLES + 1)


def holm(pvalues: dict) -> dict:
    """Holm's step-down adjustment."""
    ordered, adjusted, running = sorted(pvalues, key=pvalues.get), {}, 0.0
    for rank, key in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def tests(claims: list[dict]) -> list[str]:
    """Two-sided p-values of the Table 3 contrasts: exact McNemar for accuracy and AVeriTeC-Ev2R, paired permutation
    for macro-F1 and Ev2R recall; Holm over the four primary contrasts and, as a check, over every cell."""
    rng = random.Random(SEEDS["tests"])
    by_id = sorted(claims, key=lambda c: c["L1"]["claim_id"])
    contrasts = [("L2", "L1"), ("L3", "L1"), ("L3", "L2"), ("L2_shared", "L2"), ("L2_per_role", "L2"),
                 ("L2_shared", "L2_per_role"), ("L2_shared", "L2_rerun"), ("L2_per_role", "L2_rerun"),
                 ("L2_rerun", "L2"), ("L2", "C0"), ("L2", "AR"), ("L2_shared", "C0")]
    raw = {}
    for a, b in contrasts:
        for m in ("correct", "averitec_ev2r") if b not in ("C0", "AR") else ("correct",):
            raw[(a, b, m)] = mcnemar(sum(c[a][m] > c[b][m] for c in by_id), sum(c[a][m] < c[b][m] for c in by_id))
        if b not in ("C0", "AR"):
            for m in ("macro_f1", "ev2r_recall"):
                raw[(a, b, m)] = permutation(by_id, a, b, m, rng)
    primary = holm({k: v for k, v in raw.items() if (k[0], k[1]) in PRIMARY and k[2] == "correct"})
    every = holm(raw)
    name = lambda a, b: f"{SHORT.get(a, a)} − {SHORT.get(b, b)}"  # noqa: E731
    cell = lambda k: f"{raw[k]:.3f} ({every[k]:.3f})" if k in raw else "–"  # noqa: E731
    lines = ["Tests of Table 3: two-sided p-value (Holm over all cells)", "",
             "| Contrast | Accuracy | Macro-F1 | AVeriTeC-Ev2R | Ev2R recall |", "|:--|:--|:--|:--|:--|"]
    for a, b in contrasts:
        lines.append(f"| {name(a, b)} | " + " | ".join(cell((a, b, m)) for m in ("correct", "macro_f1", "averitec_ev2r",
                                                                                  "ev2r_recall")) + " |")
    lines += ["", "Primary accuracy contrasts, Holm over the four", "", "| Contrast | p | Holm-adjusted p |", "|:--|--:|--:|"]
    lines += [f"| {name(k[0], k[1])} | {raw[k]:.3f} | {primary[k]:.3f} |" for k in primary]
    return lines


def table4(claims: list[dict]) -> list[str]:
    conds = ("L1", "L2", "L3", "L2_rerun", "L2_shared", "L2_per_role")
    lines = ["Loss types of wrong verdicts and the gold-question funnel on the 300 held-out claims", "",
             "| Loss type of a wrong verdict | " + " | ".join(SHORT.get(c, c) for c in conds) + " |",
             "|:--|" + "--:|" * len(conds)]
    types = {c: [loss_type(x[c]) for x in claims] for c in conds}
    for key, name in LOSSES:
        lines.append(f"| {name} | " + " | ".join(str(types[c].count(key)) for c in conds) + " |")
    lines.append("| Wrong verdicts | " + " | ".join(str(sum(t is not None for t in types[c])) for c in conds) + " |")
    total = sum(int(x["L1"]["gold_in_collection"]) for x in claims)
    funnel = ["/".join(str(sum(x[c][k] for x in claims)) for k in ("gold_surfaced", "gold_read", "gold_cited")) for c in conds]
    lines.append(f"| Gold questions surfaced / read / cited (of {total}) | " + " | ".join(funnel) + " |")
    return lines


def table5() -> list[str]:
    calls: dict[str, dict[str, list[int]]] = {}
    episodes: dict[str, set[str]] = {}
    with (RESULTS / "heldout_role_calls.csv").open() as f:
        for row in csv.DictReader(f):
            calls.setdefault(row["condition"], {r: [] for r in ROLE_BUDGETS})[row["role"]].append(int(row["reasoning_tokens"]))
            episodes.setdefault(row["condition"], set()).add(row["claim_id"])
    lines = ["Fig. 4 values. Thinking per role of the free agent: calls per episode; median thinking tokens per call; "
             "share of calls at the budget", "",
             "| Condition | " + " | ".join(f"{r.capitalize()} ({b:,})" for r, b in ROLE_BUDGETS.items()) + " |",
             "|:--|:--|:--|:--|"]
    for cond in ("L2", "L2_rerun", "L2_shared", "L2_per_role"):
        n = len(episodes[cond])
        cells = [f"{len(v) / n:.1f}; {median(v):,.0f}; {100 * sum(x >= ROLE_BUDGETS[r] for x in v) / len(v):.0f}%"
                 for r, v in calls[cond].items()]
        lines.append(f"| {SHORT.get(cond, 'L2 base')} | " + " | ".join(cells) + " |")
    return lines


def development() -> list[str]:
    claims = sorted(load("development_list_length.csv").values(), key=lambda c: c["L2_six"]["claim_id"])
    lines = ["Table 4. Six visible results against all 50 with snippets on the 100 development claims", "",
             "| Level, visible results | Accuracy | Ev2R recall | Claims with gold page in results | Gold questions read | "
             "Median input tokens | Median episode, s |", "|:--|--:|--:|--:|--:|--:|--:|"]
    for level in ("L2", "L3"):
        for size in ("six", "fifty"):
            rows = [c[f"{level}_{size}"] for c in claims]
            lines.append(f"| {level}, {6 if size == 'six' else 50} | {fmt(fmean(r['correct'] for r in rows), 3)} | "
                         f"{fmt(fmean(r['ev2r_recall'] for r in rows), 3)} | {sum(r['gold_surfaced'] > 0 for r in rows)} | "
                         f"{sum(r['gold_read'] for r in rows)} | {fmt(median(r['input_tokens'] for r in rows), 1, 0.001)}k | "
                         f"{fmt(median(r['wall_seconds'] for r in rows), 0)} |")
    lines += ["", "Differences 50 − 6 on the development claims, cited in the text; bold: the interval excludes zero",
              "", "| Level | Accuracy | Ev2R recall |", "|:--|:--|:--|"]
    for level in ("L2", "L3"):
        p = paired(claims, f"{level}_fifty", f"{level}_six", SEEDS["development"])
        lines.append(f"| {level} | {unit(p['correct'])} | {unit(p['ev2r_recall'])} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with results/tables.md")
    args = parser.parse_args()
    claims = list(load("heldout_claims.csv").values())
    if len(claims) != 300:
        sys.exit(f"expected 300 held-out claims, found {len(claims)}")
    text = "\n\n".join("\n".join(t) for t in (table2(claims), table3(claims), tests(claims), table4(claims), table5(), development())) + "\n"
    if args.check:
        expected = (RESULTS / "tables.md").read_text()
        if text != expected:
            sys.exit("tables differ from results/tables.md")
        print("Tables 2-4, the tests of Table 3, the loss types and the Fig. 4 values match results/tables.md")
        return
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
