# Results, 2026-11-24: fine-tuned learners and the first full pipeline run

Seed 0, named mode, Qwen2.5-0.5B + LoRA. Every number here can be regenerated from files in this folder:
`analyze.py` (learner variants), `subset_and_labels.py` (where memories matter) and
`final_h1_h2.py results/C_cot_9k/pipeline` (H1 and H2). Validation has 21 held-out skill combinations, so
its 95% cluster-bootstrap intervals span about ±12 points; test has 42.

## Main result

**On the test queries where the learner can use its memories, the utility-trained retriever selects the
right memory and nearly matches the oracle, while similarity and BM25 do not.**

| Test, learner C, k = \|N\| | n | none | random | BM25 | similarity | relevance-trained | **utility-trained** | oracle |
|---|---|---|---|---|---|---|---|---|
| only repeat_last needed | 68 | 33.8 | 41.2 | 36.8 | 39.7 | 88.2 | **94.1** | 97.1 |
| needed-skill hit rate | | – | 0.10 | 0.07 | 0.16 | 0.96 | **1.00** | 1.00 |
| repeat_last not needed | 772 | 18.8 | 19.2 | 18.9 | 18.8 | 19.4 | 19.4 | 18.9 |
| all | 1000 | 18.0 | 18.7 | 18.7 | 18.7 | 24.1 | **24.7** | 24.4 |
| needed-skill hit rate | | – | 0.26 | 0.24 | 0.26 | 0.57 | 0.34 | 1.00 |

The utility-trained retriever never sees ground truth. It matches or beats the same architecture trained on
ground-truth relevance, while placing needed memories in context less often overall (0.34 vs. 0.57),
because it concentrates on the memories that change this learner's answer. With one seed and 68 queries,
94.1 vs. 88.2 is not a significant difference; both are far above similarity and BM25.

## 1. The learner is the bottleneck, and only one parameter is readable

| Learner (batch × steps) | val none / random / oracle | test none / random / oracle | val execution errors (oracle) |
|---|---|---|---|
| A final answer (2 × 6k) | 2.3 / 3.7 / 4.0 | – | 92% |
| B final answer, all 951 tasks (2 × 6k) | 7.0 / 7.7 / 8.3 | 7.3 / 9.3 / 12.3 | 72% |
| C labeled step targets (2 × 9k) | 21.0 / 23.0 / 22.3 | 18.3 / 17.7 / 23.3 | 31% |
| D C, longer (2 × 15k) | 20.3 / 20.3 / 21.0 | 16.3 / 17.0 / 22.7 | 29% |
| E C, 4 pairs per memory (4 × 6k) | 21.7 / 22.3 / 24.7 | 21.3 / 21.3 / 26.3 | 28% |
| no-memory level (uniform guessing) | 24.4 (E: 23.3) | 18.5 (E: 19.2) | |

- An execution error is an answer that is not the target under *any* parameter values of the task's
  skills. Writing out each skill's intermediate string (C) fixes most of them and brings accuracy to the
  no-memory level; training longer (D) or more examples per memory (E) do not raise it further.
- Per skill (val and test pooled), with oracle memories all three step-target learners use the true
  `repeat_last` parameter in **130 of 130** steps, against 31–42% without memories. For `drop_front`,
  `interleave`, `reverse_blocks`, `rotate`, `vowel_cycle` and `shift`, oracle and no memories are the same
  (C, `shift`: 6/154 vs. 8/154). The learner reads the parameter it can copy straight off a memory's output
  and does not infer parameters that require comparing a memory's input with its output. Jack's independent
  step-by-step run (S, `experiments/2026-11-24_colab_runs`) shows the same pattern.
- The retriever features pass the gate with learner hidden states: needed-trained retriever val hit@3
  0.937 (0.528 swapped) for learner A, and 0.878 (0.513) for learner C.

## 2. Utility labels find the memories the learner can use (H1)

All 3,000 retriever-split queries labeled with learner C (R = 64, Bernoulli(1/2) masks, single-memory gain
recorded too; `results/C_cot_9k/pipeline/labels_retriever.jsonl`).

| Queries | n | utility AUROC (needed vs. other) | top-utility memory is needed | single-gain AUROC | fit R² |
|---|---|---|---|---|---|
| repeat_last among needed | 737 | 0.782 | 99% | 0.795 | 0.74 |
| repeat_last not needed | 2263 | 0.504 | 24% (needed share ≈ 25%) | 0.500 | 0.30 |
| all | 3000 | 0.572 | 43% | 0.573 | 0.41 |

Utility is at chance exactly where the learner cannot use any memory. It measures what this learner can
use, not ground-truth relevance.

## 3. Learned retrievers (H2)

Set retriever on learner hidden states, τ = 0.1, 100 epochs, model chosen by val KL
(`results/C_cot_9k/pipeline/retriever_*_curve.json`).

| Target | val hit@3 | swapped queries |
|---|---|---|
| needed (feature gate) | 0.878 | 0.513 |
| relevant (GT baseline) | 0.748 | 0.472 |
| utility (ours) | 0.431 | 0.401 |

The utility retriever reads the query only weakly over the whole pool because 75% of its training queries
carry no label signal, but where the signal exists it selects the needed memory every time (table above).

## Caveats

- One seed; learners A–D used batch 2 (same number of examples as batch 8) to fit a 6 GB GPU.
- The test evaluation of the learned retrievers used k = |N| only; k = 3, the stress set and
  `signal_recovery.py` (similarity and BM25 as label signals) were skipped for time.
- Labeling was split across machines (Colab L4 and a home RTX 4050) with different random seeds for the
  masks; rows were merged by query id (`rest_job` merge, no duplicates kept).

## Next steps

Make parameter inference learnable (Jack's `--p_oracle` training, a larger learner, or easier skills), then
rerun labels and retrievers so that the oracle–none gap covers more than the `repeat_last` queries.
