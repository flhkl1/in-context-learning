# Duplicate-aware needed baseline (Dec 11, 2026)

Registered before the run as a secondary baseline (docs/analysis_plan_v2.md, amendment of Dec 11).

**What:** the `needed_dedup` target gives each needed skill equal weight and splits it equally among the
pool memories that show that skill (`src/icl_retrieval/retriever.py: needed_dedup_target`). The plain
`needed` target gives every needed memory equal weight, so a parameter shown by two memories gets twice
the weight. Learner 1 (seed 0), the 600 matched labeled queries, retriever seeds 0-2, matched settings
otherwise (`scripts/train_retriever.py --target needed_dedup`).

**Files:** `results_k{n,3,5}_s{0,1,2}/` hold the test results at k = |N|, 3 and 5 on all 1,000 test queries (gzipped
per-query file and summary); `retriever_needed_dedup_s*_curve.json` are the training curves. The
checkpoints (7 MB each) are not in git.

**Result** (`PYTHONPATH=src:paper python paper/needed_dedup_table.py`, writes
`paper/results/needed_dedup.json`; utility and needed from the matched runs, same seeds 0-2):

| | accuracy (%) | all needed parameters shown (%) |
|---|---|---|
| utility | 80.4 | 73.9 |
| needed | 74.0 | 71.3 |
| needed_dedup | 72.8 | 70.7 |

needed_dedup − needed: −1.3 [−2.9, +0.2]. utility − needed_dedup: +7.7 [+4.2, +11.6].
The duplicate-aware target does not close the gap to utility and does not cover more parameters.

At k = 3 and k = 5 the picture is the same: needed_dedup − needed is −1.8 [−3.3, −0.4] and −0.6
[−1.5, +0.1]; utility − needed_dedup is +4.8 [+2.4, +7.3] and +1.2 [−0.1, +2.9].
