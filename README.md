# Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely

CS 182/282A project, Fall 2026. Jack Tianxi Yang, Manni Cui, Dianyuan Zou, Arda Tuncturk (UC Berkeley).
The paper is `paper/main.tex`.

A retriever chooses which few past examples ("memories") go into a language model's prompt. Retrievers
are usually trained to pick memories that are relevant to the query. We instead train them on how much
each memory lowers the model's loss on the answer, and show on a controlled string-transformation
testbed that these loss-trained retrievers beat relevance-trained ones at every context budget, because
relevance spends slots on memories the model does not need.

There are two levels of replication. Level 1 recomputes every table and figure from the archived
results on a CPU in about a minute. Level 2 reruns the experiments from scratch on a GPU.

## Repository layout

```
src/icl_retrieval/   the method: skills and data (tasks.py), learner wrapper (learner.py), utility
                     labels (utility.py), retriever (retriever.py), baselines, metrics, oracle search
scripts/             pipeline steps: make_data, train_learner, label_utility, train_retriever, evaluate,
                     plus label_variants, oracle_search, make_controlled_pools
paper/               main.tex and its figures/, bibliography and style file; the analysis and plotting
                     scripts (*.py) that print every number; the GPU launchers (*.sh); results/ (JSON)
experiments/         archived outputs of the runs the paper reports (see experiments/README.md)
models/              the three learner adapters (LoRA on Qwen2.5-0.5B)
tests/               CPU tests on a tiny random model
docs/                the pre-registered analysis plan and the best-subset oracle report
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q        # CPU tests on a tiny random Qwen2 model, about 10 seconds
```

## Level 1: every table and figure from the archived results (CPU, about a minute)

**Generate the data first.** The query files are not in git (`data/` is ignored). The generator is
deterministic, so this rewrites the exact files used in the paper (about 3 seconds):

```bash
python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0
```

This writes `data/visible_steps/{learner,retriever,val,test,stress}.jsonl` and `tasks.json`. The analysis
scripts read them to look up each query's skills; without them they stop with a file-not-found error.

**Then run one command per paper item**, from the repository root. Each prints its numbers and writes a
JSON file to `paper/results/` or a figure to `paper/figures/`. Times are wall clock on a CPU. Two
commands depend on an earlier one: run `matched_table.py` before `loss_variant_retriever.py`, and
`dose_response.py` before `plot_robustness.py`.

| Paper item | Command | Time |
|---|---|---|
| Table 1 (accuracy by budget) and every contrast | `python paper/matched_table.py` | 5 s |
| Appendix figure: training and validation curves | `python paper/plot_curves.py` | 2 s |
| Budget figure (accuracy against budget) | `python paper/plot_budget.py` | 3 s |
| Tables of labels by memory kind and of slot use | `python paper/why_analysis.py` | 1 s |
| Results, "memories substitute, they do not complement" | `python paper/label_analysis.py` | 1 s |
| Results, "the loss must score everything a memory informs" | `python paper/loss_variants.py`, then `python paper/loss_variant_retriever.py` | 1 s each |
| Appendix "The best-subset oracle" | `python paper/oracle_report.py` | 1 s |
| Appendix "Choosing the utility estimator" (estimator figure) | `python paper/analysis.py` | 15 s |
| Robustness: label efficiency, relevance on 3,000 queries, transfer, dedup | `python paper/overnight_analysis.py` | 3 s |
| Robustness: dose-response | `python paper/dose_response.py` | 3 s |
| Appendix robustness figure | `python paper/plot_robustness.py` | 2 s |
| Controlled-pools figure | `python paper/plot_controlled_pools.py` | 3 s |
| Results, duplicate-aware needed baseline | `python paper/needed_dedup_table.py` | 2 s |

Bootstrap intervals use a fixed seed, so repeated runs print identical numbers. The paper's
Reproducibility appendix gives the same list. The SmolLM2-1.7B numbers are the one exception: they are
stored only as a summary (`paper/results/smollm2.json`), see "What is not in git" below.

## Level 2: rerun the experiments from scratch (GPU)

These steps run the language model and need a GPU (Apple MPS works for the evaluation-only steps). In
total they take about 60-80 accelerator-hours. Every launcher skips a step whose output already exists,
so it can be restarted after a crash. Run everything from the repository root. Several launchers call
`.venv/bin/python` by default; set `PY=python` if your environment lives elsewhere.

Use the launchers rather than the scripts' defaults: the defaults of `scripts/train_learner.py` (1,500
steps) and `scripts/label_utility.py` (R = 64, all queries) differ from the paper's settings (2,500 steps;
R = 128 on 600 retriever and 300 validation queries).

**1. Data.** The step-format data above, and a final-answer version of the same queries that the
untuned-model runs use:

```bash
python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0
python scripts/make_data.py --out data/visible_final --mode named --skills visible --seed 0
```

**2. The three learners.** For each learner seed (0, 2, 3 give learners 1, 2, 3), `paper/colab_seed.sh`
trains the LoRA learner on Qwen2.5-0.5B (2,500 steps), checks it on validation, computes the utility labels
(R = 128 on 600 retriever queries and 300 validation queries), sets the softmax temperature τ by the
registered rule, trains four retriever targets (utility, single gain, relevant, needed) with retriever
seeds 0-2, and tests on all 1,000 test queries at k = |N|, then 3 and 5, then 1, 2 and 4. This takes about
10 hours per learner on a T4.

```bash
RUN=runs/local/visible  DATA=data/visible_steps bash paper/colab_seed.sh 0   # learner 1
RUN=runs/local/learner2 DATA=data/visible_steps bash paper/colab_seed.sh 2   # learner 2
RUN=runs/local/learner3 DATA=data/visible_steps bash paper/colab_seed.sh 3   # learner 3
```

Learner 1 must live in `runs/local/visible`, because the later launchers read it from there. To skip
learner training and reuse the archived adapter, copy it first, for example
`mkdir -p runs/local/visible && cp -r models/visible_learner_seed0 runs/local/visible/learner`.

For learner 1 the paper used 5 retriever seeds at k = |N|, 3 and 5 and also ran the skill-rule baseline,
with `paper/matched_visible.sh` (seeds 0-4) and `paper/budget_curve.sh` (k = 1, 2, 4, seeds 0-2). These two
scripts write `results_k3_s*` and `results_k5_s*` where `colab_seed.sh` writes `results_k35_s*`, and
`matched_visible.sh` has learner 1's original temperatures (0.0114 and 0.0231) written into it. To follow
the paper exactly for learner 1, stop `colab_seed.sh` after it prints the τ line, put the values from
`runs/local/visible/tau.txt` into `matched_visible.sh`, and run the two scripts instead.

**3. Extra baselines.** Similarity on the learner's own features (all learners) and the skill rule, BM25
and random for learners 2 and 3; then relevance trained on all 3,000 retriever queries and the full
test with every non-learned baseline for learner 1:

```bash
bash paper/checks.sh
bash paper/overnight_visible.sh
```

**4. Best-subset oracle.** Brute force over every subset of up to 5 memories, about 3.7 hours per learner
on one RTX 4090. The commands are in `docs/oracle_report.md`, Section 7; for learners 2 and 3 change the
adapter and the output folder.

**5. Loss variants.** Learner 1's labels recomputed with three loss definitions, then retrievers trained on
two of them:

```bash
python scripts/label_variants.py --adapter models/visible_learner_seed0 --data_dir data/visible_steps \
    --labels_in experiments/2026-12-03_matched/learner0/labels/labels_retriever.jsonl.gz \
    --limit 200 --batch_size 64 --out runs/loss_variants
bash paper/loss_variant_retriever.sh
```

**6. Robustness** (label efficiency, relevance on 3,000 queries, transfer to learners 2 and 3,
de-duplicated selection, and the models without fine-tuning on `data/visible_final`). Needs steps 2 and 3:

```bash
mkdir -p runs/local && bash paper/overnight_all.sh
```

**7. Controlled pools and the duplicate-aware needed baseline** (learner 1; GPU or Apple MPS):

```bash
bash paper/controlled_pools.sh
```

**8. SmolLM2-1.7B learner.** The whole of step 2 with another base model, on one L4 (bf16):

```bash
MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b DATA=data/visible_steps bash paper/colab_seed.sh 0
python paper/smollm2_colab_eval.py runs/visible_smollm2_1.7b data/visible_steps smollm2_compact.json.gz
```

After a rerun, the Level 1 scripts read the archived folders in `experiments/`, not `runs/`. To analyze
your own runs, copy the result folders into the matching places in `experiments/` (the layout is
described in `experiments/README.md`).

## Build the paper

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## What is not in git

- **The query files** (`data/`): regenerate them with `scripts/make_data.py` as above.
- **Retriever checkpoints and the oracle's full loss tables** are too large for git. They are attached to
  the GitHub releases `learner3-weights`, `learner1-2-weights` and `oracle-loss-tables`. They are only
  needed to rerun an evaluation, not to print the paper's numbers.
- **SmolLM2-1.7B per-query results** were not archived. Only the summary numbers are kept, in
  `paper/results/smollm2.json`, and `experiments/2026-12-11_smollm2/README.md` describes the run. Checking
  those numbers requires rerunning step 8 of Level 2.

## Other branches

- `research-log`: the full development history before the repository was trimmed for replication,
  including the decision log (`docs/autonomous_decisions.md`), the revision plan (`plan.md`), the design
  notes, specs and earlier pilot runs. The paper's statement on AI use cites the decision log and the plan.
- `vla-study`: follow-up work on retrieval for vision-language-action policies, not part of this paper.

## Citation

```bibtex
@misc{yang2026relevant,
  title  = {Relevant $\neq$ Useful: Loss-Trained Retrievers Spend Context Wisely},
  author = {Yang, Jack Tianxi and Cui, Manni and Zou, Dianyuan and Tuncturk, Arda},
  year   = {2026},
  note   = {CS 182/282A project, UC Berkeley},
  url    = {https://github.com/flhkl1/in-context-learning}
}
```
