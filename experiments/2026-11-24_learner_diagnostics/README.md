# 2026-11-24 learner diagnostics (preliminary, seed 0)

**Final results of the day, including the full pipeline (H1, H2): [RESULTS.md](RESULTS.md).**

First runs of the v2 pipeline (684c6d0) with a fine-tuned learner, plus three learner variants.
Everything here is one seed, named mode, 300 queries per split. Test results use the first 300 of
`test.jsonl`. Validation has only 21 skill combinations, so its 95% cluster-bootstrap intervals are
wide (about ±12 points); differences of a few points between retrievers are not significant.

## Summary

1. **The feature gate passes.** A retriever trained on ground-truth needed memories with the
   fine-tuned learner's hidden states (`--features learner`) reaches val needed-skill hit@3 0.937,
   and 0.528 when each query's features are swapped for another query's
   (`results/A_final_answer/retriever_needed_curve.json`).
2. **The learner is the bottleneck.** With the original target (final answer only) the learner gets
   2-4% on held-out combinations even with oracle memories, against a no-memory ceiling of 24%.
   94% of its answers are not the answer under *any* parameter values of the task's skills, so it
   cannot execute new skill combinations at all. Memories cannot help, so H2 cannot be tested yet.
3. **Writing the intermediate steps (CoT) fixes execution.** When the target lists each skill's
   intermediate string (`ICL_TARGET=trace`), execution errors drop to about 30% and accuracy rises
   to the no-memory ceiling (~20%). Most remaining errors use the right skills with the wrong
   parameters.
4. **The learner still does not read parameters from memories, except the most visible one.** With
   oracle memories, the CoT learner uses the true `repeat_last` parameter in 61/61 (val) and 69/69
   (test) steps, against about a third without memories. For `shift`, `vowel_cycle`, `rotate`,
   `drop_front`, `interleave` and `reverse_blocks`, oracle and no memories are about the same.
   Training longer (15k steps; validation NLL is lowest near step 9.2k and then rises) and showing
   4 examples per memory do not change this.

Next: make in-context parameter inference learnable (a larger learner, training that targets it,
or easier skills) before running utility labels and retrievers.

## Update 21:40: where memories matter, and interim utility labels

`python experiments/2026-11-24_learner_diagnostics/subset_and_labels.py` prints both tables.

**Test, CoT learner C, k = |N|, all 1,000 test queries** (`results/C_cot_9k/results_test_baselines`):

| Queries | n | none | random | BM25 | similarity | oracle |
|---|---|---|---|---|---|---|
| only repeat_last needed | 68 | 33.8 | 41.2 | 36.8 | 39.7 | **97.1** |
| needed-skill hit rate | | – | 0.10 | 0.07 | 0.16 | 1.00 |
| repeat_last not needed | 772 | 18.8 | 19.2 | 18.9 | 18.8 | 18.9 |
| all | 1000 | 18.0 | 18.7 | 18.7 | 18.7 | 24.4 |

Where the learner can read the parameter, the right memory lifts accuracy from about a third to 97%,
but BM25 and similarity rarely select it, so on that subset retrieval is the bottleneck.

**Interim utility labels** (R = 64, learner C, 722 retriever-split queries labeled on the home GPU so far,
`results/C_cot_9k/labels_partial`):

| Queries | n | utility AUROC (needed vs. other) | top-utility memory is needed | single-gain AUROC | fit R² |
|---|---|---|---|---|---|
| repeat_last among needed | 179 | 0.775 | 99% | 0.813 | 0.72 |
| repeat_last not needed | 543 | 0.497 | 24% (needed share 25%) | 0.503 | 0.30 |

Utility finds exactly the memories this learner can use, and is at chance where the learner cannot use
any memory. The full labeling run (3,000 retriever + 300 val queries), learned retrievers and the test
evaluation are in progress.

## Runs

| Run | Learner change (one at a time vs. A) | Hardware | Batch × steps |
|---|---|---|---|
| A `A_final_answer` | none (repo defaults except batch) | RTX 4050 6 GB | 2 × 6000 (= default 8 × 1500 in samples) |
| B `B_final_answer_all_combos` | learner trains on all 951 tasks (new seed 101), so val/test combinations are no longer held out from the learner | RTX 4050 | 2 × 6000 |
| C `C_cot_9k` | `ICL_TARGET=trace` | RTX 4050 | 2 × 9000 (extra checkpoint at 6000) |
| D `D_cot_15k` | trace, longer | RTX 4050 | 2 × 15000 |
| E `E_cot_4examples` | trace + `ICL_PAIRS=4` | Colab L4 | 4 × 6000 (extra checkpoint at 3000) |

Batch 8 runs out of memory on the 6 GB card, and batch 8 with 4 examples per memory runs out of
memory on an L4 (22 GB). Batch 8 with 2 examples needs about 15 GB, so a T4 may not fit.

## Accuracy (none / random / oracle, k = number of needed skills)

| Run | val | test | ceiling (val / test) |
|---|---|---|---|
| A final answer | 2.3 / 3.7 / 4.0 | – | 24.4 |
| A, on its own training combinations | 22.0 / 22.3 / 27.7 | – | 19.5 |
| B all combos | 7.0 / 7.7 / 8.3 | 7.3 / 9.3 / 12.3 | 24.4 / 18.5 |
| C CoT, 6k steps | 19.3 / 19.3 / 19.7 | – | 24.4 |
| C CoT, 9k steps | 21.0 / 23.0 / 22.3 | 18.3 / 17.7 / 23.3 | 24.4 / 18.5 |
| D CoT, 15k steps | 20.3 / 20.3 / 21.0 | 16.3 / 17.0 / 22.7 | 24.4 / 18.5 |
| E CoT + 4 examples, 3k steps | 19.3 / 20.3 / 21.7 | – | 23.3 |
| E CoT + 4 examples, 6k steps | 21.7 / 22.3 / 24.7 | 21.3 / 21.3 / 26.3 | 23.3 / 19.2 |

## Error types (val, oracle memories)

| Run | correct | right skills, wrong parameters | execution error |
|---|---|---|---|
| A final answer | 4% | 4% | 92% |
| B all combos | 8% | 20% | 72% |
| C CoT, 9k | 22% | 46% | 31% |
| E CoT + 4 examples | 25% | 47% | 28% |

`python experiments/2026-11-24_learner_diagnostics/analyze.py` prints all of these tables, the
no-memory rows and the per-skill parameter counts from the saved `per_query.jsonl` files.

## Code changes in this branch

All are opt-in through environment variables, and the defaults behave exactly as before (21 tests pass).

- `ICL_TARGET=trace` (`tasks.target_text`): the target becomes
  `" rotate: q r l i f h | vowel_cycle: q r l e f h"`. `tasks.final_answer` takes the last step for
  accuracy, and `evaluate.py` allows 80 new tokens instead of 16.
- `ICL_PAIRS=N` (`tasks._memory`): examples per memory (default 2).
- `ICL_SAVE_AT=6000,...` (`train_learner.py`): extra adapter checkpoints at those steps.

`scripts/` holds the exact launch scripts (paths are the machines' own: `~/icl182` on the home GPU,
`/content` on Colab).
