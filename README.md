# Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely

CS 182/282A project, Fall 2026. Jack Yang, Manni Cui, Dianyuan Zou, Arda Tuncturk.
Paper: `paper/v2/main.tex`.

A retriever chooses which few past examples ("memories") go into a language model's prompt.
Retrievers are usually trained to pick memories that are relevant to the query. We instead train
them on how much each memory lowers the model's loss on the answer, and show on a controlled
string-transformation testbed that these loss-trained retrievers beat relevance-trained ones at
every context budget, because relevance spends slots on memories the model does not need.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## 1. Generate the data (required before any table or figure)

The query files are not in git (`data/` is ignored). Generate them first; it takes about 3 seconds
on a CPU and is deterministic, so it rewrites the exact files used in the paper:

```bash
python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0
```

This writes `data/visible_steps/{learner,retriever,val,test,stress}.jsonl` and `tasks.json`.
The analysis scripts read `test.jsonl` (and `retriever.jsonl`, `val.jsonl`) to look up each
query's skills; without them they stop with a file-not-found error.

## 2. Trained learners, labels and results

Nothing below needs to be retrained to reproduce the paper's tables and figures.

- **Learner adapters** (LoRA on Qwen2.5-0.5B): `models/visible_learner_seed{0,2,3}/` are
  learners 1, 2 and 3. Each folder also holds the training curve (`curve.json`).
- **Utility labels and per-query test results:** `experiments/2026-12-03_matched/learner{0,2,3}/`
  (learners 1-3): `labels/labels_{retriever,val}.jsonl.gz`, `results_*/per_query.jsonl.gz`,
  retriever training curves, and the best-subset oracle's sets in `oracle/`.
- **Loss-variant labels:** `experiments/2026-12-04_loss_variants/`.
- **Robustness runs (Dec 7):** `experiments/2026-12-07_overnight/`.
- **SmolLM2-1.7B learner (Dec 12):** `experiments/2026-12-11_smollm2/README.md` and
  `paper/results/smollm2.json` (summary numbers; the per-query files are on the Drive backup named there).
- **Controlled pools and the duplicate-aware needed baseline (Dec 11):**
  `experiments/2026-12-11_controlled_pools/` and `experiments/2026-12-11_needed_dedup/`, each with a
  README. The controlled pools themselves are rebuilt by `scripts/make_controlled_pools.py`, and
  `paper/controlled_pools.sh` reruns the evaluation on them (GPU or Apple MPS).
- **Retriever checkpoints and the oracle's full loss tables** are too large for git. They are
  attached to GitHub releases: `learner3-weights`, `learner1-2-weights`, `oracle-loss-tables`.
  They are only needed to rerun evaluation, not to print the paper's numbers.

## 3. One command per table and figure (CPU, seconds)

Run from the repository root after step 1. Each command prints its numbers and writes a JSON file
to `paper/results/` or a figure to `paper/figures/`. All were checked on a CPU; times are wall clock.

| Paper item | Command | Time |
|---|---|---|
| Table 1 (accuracy by budget) and every contrast | `python paper/matched_table.py` | 5 s |
| Appendix figure: training and validation curves | `python paper/plot_curves.py` | 2 s |
| Figure 1 (accuracy against budget) | `python paper/plot_budget.py` | 3 s |
| Tables 2 and 3 (labels by memory kind, slot use) | `python paper/why_analysis.py` | 1 s |
| Results, "memories substitute, they do not complement" | `python paper/label_analysis.py` | 1 s |
| Results, "the loss must score everything a memory informs" | `python paper/loss_variants.py` and `python paper/loss_variant_retriever.py` | 1 s each |
| Appendix "The best-subset oracle" | `python paper/oracle_report.py` | 1 s |
| Appendix "Choosing the utility estimator" (estimator figure) | `python paper/analysis.py` | 15 s |
| Robustness: label efficiency, relevance on 3,000 queries, transfer, dedup | `python paper/overnight_analysis.py` | 3 s |
| Robustness: dose-response | `python paper/dose_response.py` | 3 s |
| Appendix robustness figure | `python paper/plot_robustness.py` | 2 s |
| Figure 2 (controlled pools) | `python paper/plot_controlled_pools.py` | 3 s |
| Results, duplicate-aware needed baseline | `python paper/needed_dedup_table.py` | 2 s |

The paper's Reproducibility appendix gives the same list. Bootstrap intervals use a fixed seed, so repeated runs print
identical numbers.

Build the paper:

```bash
cd paper/v2 && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## 4. Rerunning the experiments (GPU)

These steps run the language model and need a GPU (or Apple MPS).

- One learner end to end (data, learner training, sanity check, utility labels, retrievers,
  test): `bash paper/colab_seed.sh SEED ROOT`. On a Colab T4 this takes about 10 hours per
  learner. Another base model: `MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b bash paper/colab_seed.sh 0 ROOT`.
- The individual steps are `scripts/train_learner.py`, `scripts/label_utility.py`,
  `scripts/train_retriever.py` and `scripts/evaluate.py`; `paper/colab_seed.sh` shows the exact
  flags used for the paper.

## Tests

```bash
pytest -q tests
```

41 tests, on a tiny random Qwen2 model, about 10 seconds on a CPU.

## Layout

```
src/icl_retrieval/   skills and data (tasks.py), learner wrapper (learner.py), utility labels
                     (utility.py), retriever (retriever.py), baselines, metrics, oracle search
scripts/             pipeline steps: make_data, train_learner, label_utility, train_retriever, evaluate
paper/               analysis and plotting scripts, run scripts (*.sh), results/, figures/, v2/ (paper)
experiments/         archived outputs of the runs the paper reports
models/              the three learner adapters
docs/                design notes, analysis plan, decision log
tests/               CPU tests
```
