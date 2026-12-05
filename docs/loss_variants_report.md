# Utility across losses (learner 1)

Answers `docs/loss_variants_spec.md`. Learner 1 (`models/visible_learner_seed0`), the first 200 retriever
queries, the saved Bernoulli(½) masks of the main labels, memories in ascending order. Utility u is the
same least-squares fit for every loss (u > 0: the memory lowers the loss). Intervals are 95% cluster
bootstraps over skill combinations.

| loss | what is scored | subsets per query |
|---|---|---|
| A full NLL | mean token NLL of the whole step trace " y1 -> … -> y" | 128 |
| B answer-only NLL | mean token NLL of the final answer y, with the earlier steps given | 128 |
| C 0/1 success | 1 − [the greedy final answer is correct] | 64 |

## Summary

1. **A and C pick largely the same memories.** Spearman of u 0.57 [0.53, 0.61], the same top memory in
   72% of queries, and both give memories of skills the learner already knows u ≈ 0.
2. **B misses the memories for earlier steps.** Given the earlier steps, the final answer depends only on
   the last skill's parameter, so the memories needed for earlier steps get u = −0.0001 [−0.0009, +0.0007]
   under B (A +0.039, C +0.39).
3. **A retriever trained on B labels loses 33 points:** 46.4% against 79.5% at k=|N|
   (B − A = −33.1 [−37.5, −29.6]).

## Labels

200 queries. Under C, 17 queries give the same result on all 64 subsets (no ranking), so C uses the other 183.
Last / earlier step: mean u of the step memory of a needed skill that is the task's last step / an earlier step.

| loss | AUROC needed | full coverage at k=\|N\| | u, relevant not needed | u, last step | u, earlier steps | R² |
|---|---|---|---|---|---|---|
| A | 0.91 [0.89, 0.93] | 0.82 [0.75, 0.89] | −0.0005 | +0.032 | +0.039 | 0.76 |
| B | 0.68 [0.64, 0.71] | 0.34 [0.27, 0.42] | +0.0004 | +0.071 | **−0.0001** | 0.65 |
| C | 0.85 [0.82, 0.87] | 0.65 [0.57, 0.74] | +0.0066 | +0.32 | +0.39 | 0.68 |

| pair | Spearman of u | same top-1 | top-3 overlap |
|---|---|---|---|
| C vs A | 0.57 [0.53, 0.61] | 0.72 | 0.68 |
| B vs A | 0.48 [0.42, 0.54] | 0.41 | 0.51 |
| C vs B | 0.26 [0.22, 0.30] | 0.34 | 0.39 |

## Retrievers trained on A vs B labels (optional step)

600 retriever and 300 val queries relabeled with A and B, τ by the registered rule (A 0.0112, B 0.0138),
the matched recipe, retriever seeds 0–4, all 1,000 test queries at k=|N|. Columns 3–5 split the test
queries by which steps of the task need a memory.

| trained on | all (1,000) | only the last step (170) | only earlier steps (262) | both (568) |
|---|---|---|---|---|
| A full NLL | 79.5% | 88.1% | 88.9% | 72.6% |
| B answer-only NLL | **46.4%** | 87.1% | **35.4%** | **39.3%** |
| main utility retriever | 79.5% | 89.1% | 89.2% | 72.2% |

For reference, learner 1 at k=|N|: relevance retriever 53.9%, random 25.5% (`paper/results/matched.json`).

Tables: `python paper/loss_variants.py` and `python paper/loss_variant_retriever.py` (CPU, seconds), from
the labels and results in `experiments/2026-12-04_loss_variants/`.
