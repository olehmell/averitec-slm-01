# AVeriTeC SLM 01

Code and per-claim results of two studies of small-model fact-checking on AVeriTeC.

| Study | Folder |
|:--|:--|
| Control levels and role adapters for fact-checking agents (Qwen3.5-4B, 300 held-out claims; adapters on [Hugging Face](https://huggingface.co/olehmell/qwen3.5-4b-averitec-role-lora)) | [averitec-evidence-orchestration-2026](experiments/orchestration/averitec-evidence-orchestration-2026/) |
| Workflow control, evidence selection and HerO verdicts (CSIT, seven deployments, 100 cases) | [averitec-controller-reliability-2026](experiments/orchestration/averitec-controller-reliability-2026/) and the sections below |

Each study has its own table script; for the first:

```bash
uv run python experiments/orchestration/averitec-evidence-orchestration-2026/reproduce_tables.py --check
```

## Acknowledgements

The author acknowledges the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC
supercomputer Vega, hosted by IZUM (Slovenia), through a Development Access call (project
EHPC-DEV-2026D09-114). The agent runs and adapter training of the control-levels study were computed on Vega.

## CSIT study

This part of the repository contains the code, prompts, and results for the CSIT study of
workflow control, evidence selection, and HerO verdicts on 100 AVeriTeC-derived
cases. The seven deployments are Jev, Qwen-4B, Gemini, LFM-1.2B, LFM-2.6B,
Jeff, and Laya typed.

### Reproduce the article tables

With Python 3.12+ and [uv](https://docs.astral.sh/uv/), run:

```bash
uv run python reproduce_tables.py --check
```

The command recalculates Tables 2–5 from the released
[case- and candidate-level results](results/article/README.md). It requires no
model access or AVeriTeC source text.

The revised Table 5, class-level results, and workflow-state accounting are
verified with the commands in the [revision analysis](results/article/analysis-20260929/README.md).

### Files

- [Article results](results/article/README.md): final reference grades, selector
  decisions, workflow actions, verdict outcomes, and file hashes.
- [Workflow summary](experiments/orchestration/averitec-controller-reliability-2026/results/final/workflow.csv)
  and [HerO summary](experiments/orchestration/averitec-controller-reliability-2026/results/final/hero.csv):
  the run totals reported in the article.
- [Experiment code](experiments/orchestration/averitec-controller-reliability-2026/):
  controller, selector, and verifier implementations used in the study.

The released results contain pseudonymous IDs and measured outcomes. Claims,
source snippets, model completions, and credentials are not included. A new
model run requires the upstream AVeriTeC data, model access, and a new frozen
tool set; the released measurements are sufficient to verify the article's
numerical tables.
