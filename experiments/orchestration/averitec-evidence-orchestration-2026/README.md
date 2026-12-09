# Control levels and role adapters for fact-checking agents

Code, run profiles and per-claim results for the article *Control Levels and Role Adapters for
Fact-Checking Agents*. A small model, Qwen3.5-4B, verifies AVeriTeC claims by searching a closed
per-claim collection of web pages. Three control levels give the model the same tools and limits and
differ in who chooses the next step:

| Level | Who chooses the next step |
|:--|:--|
| L1, fixed procedure | the host: three rounds of planning, searching, reading the top passages (reciprocal rank fusion, k = 60) and extraction, then a verdict |
| L2, free agent | the model: search, read or stop, until it writes the verdict |
| L3, graph agent | the model inside a guarded graph of questions, searches, reads and a verifier |

Two controls give the floor: C0 answers from the claim alone (three samples, plurality vote) and
"always Refuted" predicts the majority label. LoRA adapters trained for the free agent's roles (agent,
extractor, finalizer) are released on Hugging Face:
[olehmell/qwen3.5-4b-averitec-role-lora](https://huggingface.co/olehmell/qwen3.5-4b-averitec-role-lora).

## Reproduce the article results

From the repository root:

```bash
uv run python experiments/orchestration/averitec-evidence-orchestration-2026/reproduce_tables.py --check
```

The script recomputes Tables 2–4, the loss types and the values plotted in Fig. 4 from the per-claim results and compares
them with [results/tables.md](results/tables.md). It also tests every contrast of Table 3: the exact McNemar test for
accuracy and AVeriTeC-Ev2R, a paired permutation test (10,000 draws) for macro-F1 and Ev2R recall, and Holm's correction
over the four accuracy contrasts declared primary (L2 − L1, L3 − L1, each adapter layout − L2) and, as a check, over
all 39 tests. It uses the standard library only and needs no model, GPU or AVeriTeC text; the permutation tests take
about a minute and a half. All measures and differences are on the 0–1 scale.

## Results files

| File | Rows |
|:--|:--|
| [results/heldout_claims.csv](results/heldout_claims.csv) | one per held-out claim (Groups 02–04, 300 claims) and condition: L1, L2, L3, C0, L2_rerun, L2_shared, L2_per_role |
| [results/heldout_role_calls.csv](results/heldout_role_calls.csv) | one per model call of the free-agent conditions: role, thinking and output tokens |
| [results/development_list_length.csv](results/development_list_length.csv) | Group 01, L2 and L3 with six visible results and with all 50 |

Each claim row has the gold label and the verdict, the episode status, Ev2R evidence recall, the
gold-question funnel (how many gold questions have a page in the collection, appeared in the results,
were read, were cited in the final), search, read and model-call counts, tokens and wall time. Claim
texts, passages, model outputs and credentials are not included; claim IDs index AVeriTeC `dev.json`
(`averitec-dev-0042` is entry 42).

## Data

- Claims and gold annotations: AVeriTeC at
  [chenxwh/AVeriTeC@74b0b0f](https://huggingface.co/chenxwh/AVeriTeC/tree/74b0b0fa7357e5bbddf83e087a9feed082d8d8f4)
  (`data/dev.json`, `data/train.json`; checksums in `evidence_orchestration/prepare.py`), CC BY-NC 4.0.
- Per-claim collections: the AVeriTeC knowledge store at the same revision. The fact-check articles of the
  AVeriTeC train and dev claims ([data/fact_check_deny_list.json](data/fact_check_deny_list.json),
  2,364 URL families) are removed; the rest are cut into chunks of 2,200 characters
  with 250 overlap and indexed with SQLite FTS5 (BM25).
- Claim panels: [data/panels.json](data/panels.json), four groups of 100 dev claims. Group 01 is for
  development; Groups 02–04 are held out and each condition ran once on them.
- Training claims: [data/train_claims.json](data/train_claims.json), 2,937 AVeriTeC train claims after
  removing claims that duplicate a dev panel claim, invalid claims, claims without a date and claims whose
  collection is empty.
- Ev2R: the judge prompt `ATOMIC_REFERENCE_PROMPT_PREC_RECALL` of
  [FEVER-8 `properties.py`](https://github.com/Raldir/FEVER-8-Shared-Task/blob/5bf344f/properties.py)
  with Llama-3.3-70B at temperature 0 through OpenRouter.

## Protocol

Every level has, per claim, 16 searches, 24 passage reads, 96 model calls, 3,600 seconds and a shared
pool of 320,000 tokens, with a 32,768-token context. A search returns six results with snippets from a
pool of 50 BM25 matches, one passage per page before a second one. Qwen3.5-4B at revision `851bf6e` is served in bfloat16 by
SGLang 0.5.23 on one A100 40 GB with thinking enabled (temperature 1.0, top-p 0.95, top-k 20, presence
penalty 1.5, seed 20261129) and per-role thinking budgets. All values are in [config.yaml](config.yaml).

A verdict is correct when it equals the gold label; AVeriTeC-Ev2R credits a correct verdict only when the
Ev2R recall of its question-answer evidence exceeds 0.5. Differences between conditions are paired over
claims with 10,000 bootstrap resamples and 95% percentile intervals.

## Role adapters

Training examples come from episodes on the training claims that end in a correct verdict with Ev2R recall
above 0.5. Agent examples come from the 4B model's own L2 episodes (profile `train_agent`). Extractor and
finalizer examples come from a teacher, Qwen3.8-27B, running the fixed procedure over result lists that put
the claim's gold pages first, so that it reads and reports gold evidence
([evidence_orchestration/teacher.py](evidence_orchestration/teacher.py)). Each example is the model input
rendered with the Qwen3.5-4B chat template and the assistant turn, thinking included
([training/export.py](training/export.py)): 4,689 agent, 10,116 extractor and 1,123 finalizer examples.
Adapters are trained with Axolotl 0.21.1 ([training/axolotl.yaml](training/axolotl.yaml)): rank 32,
alpha 64, two epochs, one shared adapter on all examples and one adapter per role.

## Run

The environments are pinned in [environments/](environments/): `sglang-0.5.23.lock` for serving and
`axolotl-0.21.1.lock` for training. The commands below need the `orchestration` extra
(`uv sync --extra orchestration`); set `OPENROUTER_API_KEY` for the Ev2R judge and the teacher.

```bash
cd experiments/orchestration/averitec-evidence-orchestration-2026

# 1. Collections for a panel group (or --train), read from the knowledge store by HTTP range requests
uv run python -m evidence_orchestration.prepare --group 02 --averitec data/averitec --out corpora/group02

# 2. Adapters from Hugging Face in the layout SGLang loads
uv run python -m evidence_orchestration.lora --adapter shared --out adapters/shared

# 3. Server and episodes (repeat per profile: heldout_levels, heldout_shared, heldout_per_role, heldout_rerun)
python -m evidence_orchestration.run serve --profile heldout_shared --adapters adapters
uv run python -m evidence_orchestration.run episodes --profile heldout_shared --inputs corpora/group02 --out runs/group02-shared

# 4. Per-claim scores in the columns of results/heldout_claims.csv
uv run python -m evidence_orchestration.evaluate --run runs/group02-shared --inputs corpora/group02 --group 02 \
    --averitec data/averitec --fever8 FEVER-8/properties.py --out scores/group02-shared.csv --condition L2=L2_shared
```

Training data: `prepare --train`, then `run episodes --profile train_agent` and `teacher.py` on the
training collections, `evaluate --group train` on both runs, and `training/export.py` per role
(`--level L2 --roles agent` for the 4B run, `--level L1 --roles extractor finalizer` for the teacher run).

## Layout

| Path | Contents |
|:--|:--|
| `evidence_orchestration/controller.py`, `harness.py` | episode state, limits and the three control levels |
| `evidence_orchestration/prompts.py`, `contracts.py` | role prompts and JSON schemas |
| `evidence_orchestration/retrieval.py`, `corpus.py` | BM25 search, snippets and passage reads |
| `evidence_orchestration/prepare.py` | per-claim collections from the knowledge store |
| `evidence_orchestration/run.py`, `sglang_model.py`, `claim_only.py` | serving, episodes and the claim-only control |
| `evidence_orchestration/lora.py` | adapter conversion for SGLang |
| `evidence_orchestration/teacher.py` | teacher episodes for the training examples |
| `evidence_orchestration/evaluate.py`, `ev2r.py` | per-claim scoring |
| `training/` | example export and the Axolotl recipe |
| `reproduce_tables.py` | the article tables from `results/` |

## Acknowledgements

The author acknowledges the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC
supercomputer Vega, hosted by IZUM (Slovenia), through a Development Access call (project
EHPC-DEV-2026D09-114). All agent runs and adapter training were computed on Vega.
