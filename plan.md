# Plan: V2 work tracks (Fri Dec 4 – Mon Dec 7)

Read this first. It is the single source for who does what until V2 is submitted on Mon Dec 7.

Title: **Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely.** Plan: `docs/v2_plan.pdf`.
**Three trained learners (seeds):** learner 1 = random seed 0 (done), learner 2 = random seed 2 (Jack's M5, running), learner 3 = random seed 3 (Yuan's Colab, tonight). Below we use learner 1, 2, 3.

Results so far (learner 1): `experiments/2026-12-03_matched/`, figure `paper/figures/budget_curve.png`.
The math of the labels and losses: `docs/losses.pdf`.

Jack is splitting the paper into one file per section under `paper/sections/` (pull before you start). Each person edits only their own files, on their own branch off `paper-first-draft`. Jack merges.

## Jack — branch `v2-results`
- **Abstract and introduction.** Context is a budget. Robots get one motivating sentence. Fig. 1: test query 38, where similarity picks *reverse*, relevance picks *swap_ends* and usefulness picks *vowel_to*. Three contributions.
- **Results section.** The budget-curve figure and the main table (matched retrievers, intervals over seeds), the split by task type, and the single-gain tie, stated plainly. "Oracle" is renamed: the gold-needed rule and the best-subset oracle.
- **Experiments on the M5.** Learner 2 (running). Pool learners 1–3 in the table and figure. Pooling is done in `paper/matched_table.py` and `paper/plot_budget.py`. Training-curves figure (rubric).
- **Editor.** Split sections, merge branches Sun Dec 6, cut to 8 pages Mon Dec 7.

## Yuan — branch `v2-oracle`
- **Tonight: learner 3** (random seed 3) on your Colab Pro (T4, ~12 h). In a new notebook with a T4 runtime:
  ```
  from google.colab import drive; drive.mount('/content/drive')
  !cd /content && git clone -q https://github.com/flhkl1/in-context-learning.git icl && cd icl && pip install -q -e .
  !cd /content/icl && setsid nohup bash paper/colab_seed.sh 3 /content/drive/MyDrive/icl-retrieval-draft > /content/drive/MyDrive/icl-retrieval-draft/log_learner3.txt 2>&1 &
  ```
  Then keep one cell running that prints `tail -2` of the log every few minutes, so Colab does not drop the session for inactivity. If it disconnects, rerun the last two lines: every finished step is skipped. When it ends, copy `runs/visible_learner3/matched/results_*` and `learner/curve.json` into `experiments/2026-12-03_matched/learner3/` (gzip each `per_query.jsonl`), and push on your branch.
- **Then: the best-subset oracle**, exactly as in `docs/oracle_spec.md` (code, brute-force check, accuracy at k = 1–5, report). Due Sat Dec 5.

## Manni — branch `v2-story`
- **Setup and method.** What a task, a query, a pool and a memory are, with one worked example. Similar / relevant / needed / useful as precise definitions. The losses and labels (from `docs/losses.pdf`). What each comparison holds fixed (controls paragraph). Pseudocode for labeling and retriever training. No internal names (learner C, run S, script names).
- **Related work, 2 pages, with a comparison table.** Columns: label source, one memory or sets, ground-truth need, generalizes to new queries. Robot retrieval by similarity (STRAP, RA-VLA, Li et al. 2026). Retrievers trained on model feedback (EPR, UDR, LLM-R, REPLUG, Atlas, SCARLet). Scoring examples as sets (datamodels, ContextCite, Chang & Jia 2023, Nguyen & Wong 2023, CEIL, which V1 described wrongly, Se2). Read each PDF before citing it.

## Arda — branch `v2-repro`
- **Discussion.** A verdict table for each hypothesis. Limitations: one testbed, one model, only the relevant-but-redundant direction of relevant ≠ useful, the single-gain tie, feature choice used needed labels. Next steps: the sequential (greedy) retriever, a natural-language task, then robot policies.
- **Appendix.** Move the first testbed, first learner and frozen-model pilot here, as one short "design history". Refresh the hyperparameter table with a column for the visible learner, the τ rule and retriever settings.
- **Reproducibility.** README "Reproduce the paper" with one command per table and figure (`paper/matched_table.py`, `paper/plot_budget.py`, `paper/label_analysis.py`, `paper/colab_seed.sh`). A tiny end-to-end run on the test fixture. A GitHub release with the labels and `models/visible_learner_seed0`. Merge into `main`.

- **Second priority, after the README and appendix drafts: the loss-variants study** in `docs/loss_variants_spec.md` (do utility labels depend on the loss? due Sun Dec 6).

## Timeline
- **Fri Dec 4:** everyone drafts their sections. Learner 2 finishes. Yuan runs the oracle.
- **Sat Dec 5:** oracle report. Learner 3 lands. Second drafts.
- **Sun Dec 6:** Jack merges. Arda checks every number against `paper/results/*.json`.
- **Mon Dec 7:** a clarity read by someone who didn't write the section. Cut to 8 pages. Submit.
