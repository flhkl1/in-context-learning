# Archived results

Each folder holds the outputs of one set of runs that the paper reports. The analysis scripts in `paper/`
read these files directly, so no table or figure needs a GPU (see the main README). Per-query results
are stored gzipped (`per_query.jsonl.gz`) next to a `summary.json`. Learner 1 is learner seed 0, learner 2
is seed 2 and learner 3 is seed 3, which is why the folders are named `learner0`, `learner2` and `learner3`.

| Folder | What it holds | Paper item |
|---|---|---|
| `2026-11-25_visible_skills/` | Only `results_val_sanity/summary.json`: learner 1's validation sanity check (no memories, random, gold-needed memories). | Learners table (validation accuracy of each learner) |
| `2026-12-03_matched/learner{0,2,3}/` | The main matched comparison for learners 1-3: utility labels (`labels/`), learner and retriever training curves, `tau.txt`, test results at every budget (`results_k*_s{seed}`, plus `_sanity` runs for no memories, similarity and the gold-needed rule), the secondary baselines, and the best-subset oracle (`oracle/`, `results_kall_bestsubset/`). | Table 1, the budget figure, the training-curve figure, the label and slot tables, the substitution analysis, the best-subset oracle appendix (`docs/oracle_report.md`) |
| `2026-12-04_loss_variants/` | Learner 1's labels recomputed with three loss definitions (`labels_{A,B,C}.jsonl.gz`, 200 queries) and the retrievers trained on variants A and B (`retriever_{A,B}/`, 5 retriever seeds, k = \|N\|). | Results, "the loss must score everything a memory informs" |
| `2026-12-07_overnight/` | Learner 1 robustness runs: label efficiency (`labeleff_*`), relevance trained on all 3,000 queries (`relevant3000_*`), transfer of learner-1 retrievers to learners 2 and 3 (`transfer_learner*`), de-duplicated selection (`dedup_*`), and the untuned base and instruct models on validation (`untuned_*`). | Robustness appendix (robustness table and figure, dose-response), the top-k against de-duplicated selection table, the paragraph on models without fine-tuning |
| `2026-12-11_controlled_pools/` | Learner 1's matched retrievers evaluated on rebuilt pools with 0-4 relevant-but-unneeded memories. Has its own README. | Controlled-pools figure |
| `2026-12-11_needed_dedup/` | The duplicate-aware needed baseline for learner 1. Has its own README. | Results, duplicate-aware needed baseline |
| `2026-12-11_smollm2/` | README only: the SmolLM2-1.7B learner. Its per-query files were not archived; the summary numbers are in `paper/results/smollm2.json`. | Results, "a second model family", and the learners appendix |

Some archived `summary.json` and curve files record absolute paths (data folders, checkpoints) from the
machines the runs were done on. They are kept as written and can be ignored; the analysis scripts do not
use them.
