# Utility across losses: report

Manni, Dec 5. This report answers `docs/loss_variants_spec.md` for learner 1 (`models/visible_learner_seed0`),
including its optional step. Every table below is printed by `python paper/loss_variants.py` (Sections 2–4)
and `python paper/loss_variant_retriever.py` (Section 5) from the files in `experiments/2026-12-04_loss_variants/`.

## Summary

- **Full-trace NLL and 0/1 success pick largely the same memories.** Spearman of u 0.57 [0.53, 0.61], the
  same top memory in 72% of queries, and under both a memory of a skill the learner already knows gets
  utility near zero. For ranking memories, the label does not hinge on the exact loss.
- **Answer-only NLL misses every step but the last.** A and B both give the learner the true earlier
  steps (teacher forcing), but only A scores them. Given those steps, the final answer depends only on the
  last skill's parameter, so the memories needed for earlier steps get u = −0.0001 [−0.0009, +0.0007]
  under B, against +0.039 under A and +0.39 under C, and full coverage falls from 0.82 to 0.34.
- **A retriever trained on answer-only labels loses 33 points.** At k=|N| it reaches 46.4% against 79.5%
  for full-trace labels (B − A = −33.1 [−37.5, −29.6]), below the relevance retriever (53.9%). It selects
  the memory of an earlier step in 16% of cases, against 75%.
- **For a VLA:** when memories are retrieved once per episode, score every action chunk along a
  demonstration (or check against rollouts), not one late chunk given the true history. The 0/1 label
  costs about 2.6 times as much per subset as an NLL pass and gave no signal on 17 of 200 queries.

## 1. Setup

| id | loss on subset S | subsets per query |
|---|---|---|
| A full NLL | mean token NLL over the whole step trace y = " y1 -> … -> y_final\n" | 128 |
| B answer-only NLL | mean token NLL over the final-answer tokens only (after the last "->", without the newline); the earlier steps are teacher-forced | 128 |
| C 0/1 success | 1 − [final answer of the greedy completion = target], `max_new_tokens` as in `scripts/evaluate.py` | first 64 |

- The first 200 queries of `retriever.jsonl`, and the saved Bernoulli(½) masks of the main labels
  (`experiments/2026-12-03_matched/learner0/labels/labels_retriever.jsonl.gz`), so the three variants are
  paired. Memories go into the prompt in ascending index order for every variant.
- A and B come from one forward pass per subset (`HFLearner.token_nll`, the span from
  `HFLearner.answer_span`). Utility is `utility.fit_utility` for each variant.
- Means over queries, with 95% cluster-bootstrap intervals over skill combinations.
- Under C, 17 of 200 queries give the same result on all 64 subsets (12 always right, 5 always wrong), so
  u = 0 and there is no ranking. C's rows use the other 183 queries. A and B on those 183 match their
  all-query rows within 0.02.

## 2. Each loss on its own

| labels | queries | AUROC needed | full coverage at k=\|N\| | mean u, needed | mean u, relevant but not needed | R² |
|---|---|---|---|---|---|---|
| A full NLL | 200 | 0.91 [0.89, 0.93] | 0.82 [0.75, 0.89] | +0.027 | −0.0005 [−0.0013, +0.0002] | 0.76 |
| B answer-only NLL | 200 | 0.68 [0.64, 0.71] | 0.34 [0.27, 0.42] | +0.025 | +0.0004 [−0.0004, +0.0013] | 0.65 |
| C 0/1 success | 183 | 0.85 [0.82, 0.87] | 0.65 [0.57, 0.74] | +0.292 | +0.0066 [−0.0043, +0.0183] | 0.68 |

Where the credit goes: the mean u of the step memory of each needed skill, split by whether that skill is
the task's last step.

| labels | last step | earlier steps |
|---|---|---|
| A full NLL | +0.032 [+0.027, +0.037] | +0.039 [+0.034, +0.044] |
| B answer-only NLL | +0.071 [+0.063, +0.082] | **−0.0001 [−0.0009, +0.0007]** |
| C 0/1 success | +0.32 [+0.26, +0.38] | +0.39 [+0.35, +0.44] |

Utility scales differ between losses (nats per token against probability of failure), so compare ranks,
coverage and AUROC across rows, not raw u.

## 3. Agreement between losses

Same query, same memories.

| pair | queries | Spearman of u | same top-1 | top-3 overlap |
|---|---|---|---|---|
| C vs A | 183 | 0.57 [0.53, 0.61] | 0.72 [0.66, 0.78] | 0.68 [0.64, 0.71] |
| B vs A | 200 | 0.48 [0.42, 0.54] | 0.41 [0.34, 0.48] | 0.51 [0.46, 0.56] |
| C vs B | 183 | 0.26 [0.22, 0.30] | 0.34 [0.28, 0.41] | 0.39 [0.35, 0.43] |

## 4. Worked example

Query `retriever-12`: prepend then append, `wmjvyz` → `gpwmjvyzxq`; the learner writes
" g p w m j v y z -> g p w m j v y z x q\n". The needed memories (the script prints all 16):

| memory | kind | skills | u under A | u under B | u under C |
|---|---|---|---|---|---|
| 14 | step | prepend (first step) | +0.051 | **+0.001** | +0.22 |
| 8 | step | append (last step) | +0.032 | +0.046 | +0.15 |
| 13 | composite | append+prepend+repeat_first | +0.086 | +0.057 | +0.35 |
| 5, 6 | composite | prepend + two other skills | −0.003, −0.026 | −0.007, +0.001 | +0.15, −0.11 |
| other 11 | | | −0.011 to +0.016 | −0.007 to +0.007 | −0.24 to +0.08 |

The raw losses of the subsets with and without each step memory:

| step memory | A: mean loss with / without | B: with / without | C: failure rate with / without |
|---|---|---|---|
| prepend (first step) | 0.014 / 0.066 | **0.028 / 0.024** | **0.00 / 0.29** |
| append (last step) | 0.028 / 0.049 | 0.000 / 0.047 | 0.11 / 0.17 |

Without the prepend memory the learner fails 29% of the time, so the memory is needed. B cannot see this:
" g p w m j v y z" is already in the context when the final answer is scored, so only "x q" has to be
inferred.

## 5. Retrievers trained on A vs B labels (optional step)

`paper/loss_variant_retriever.sh`: the first 600 retriever and 300 val queries relabeled with A and B (same
masks, same forward passes), τ by the registered rule (median within-pool std of the val labels: A 0.0112,
B 0.0138), the matched recipe (learner features, the 600 labeled queries), retriever seeds 0–4, all 1,000
test queries at k=|N|. Per-query accuracy is averaged over seeds; B − A is a paired 95% cluster bootstrap
over skill combinations (2,000 resamples).

| retriever trained on | test accuracy, k=\|N\| | seeds | step memory selected: last step | earlier steps |
|---|---|---|---|---|
| A full NLL | 79.5% | 81.2, 77.9, 78.3, 80.3, 79.7 | 51.2% | 75.0% |
| B answer-only NLL | **46.4%** | 46.2, 46.1, 45.5, 46.7, 47.5 | 74.9% | **16.3%** |
| main utility retriever (saved labels, shuffled order) | 79.5% | 79.8, 79.9, 81.6, 78.6, 77.8 | 50.2% | 75.7% |

B − A = **−33.1 points** [−37.5, −29.6]. The failure of the B labels carries through to retrieval: the B
retriever fetches the last step's memory and seldom the memories of earlier steps, so the learner applies
the earlier skills with the wrong parameters. Split by which steps of the test task need a memory, B
matches A when only the last step does and loses everywhere else:

| steps that need a memory | test queries | A full NLL | B answer-only NLL | main utility retriever |
|---|---|---|---|---|
| only the last step | 170 | 88.1% | 87.1% | 89.1% |
| only earlier steps | 262 | 88.9% | **35.4%** | 89.2% |
| both | 568 | 72.6% | **39.3%** | 72.2% |

For scale, learner 1 at k=|N| reaches 53.9% with the relevance retriever, 73.5% with the needed-label
retriever and 25.5% with random memories (`paper/results/matched.json`). The A retriever matches the main utility retriever, so the memory order
used when labeling does not matter downstream.

## 6. Caveats

- One learner, one draw of masks, 200 queries for the label comparison. C uses 64 subsets, A and B 128.
- Memory order: recomputed A agrees with the saved labels (same masks, shuffled order) at Spearman 0.91
  [0.88, 0.93] and loss Pearson 0.98. All variants share one order, so the comparisons are paired.

## 7. Files

In `experiments/2026-12-04_loss_variants/`:

- `labels_{A,B,C}.jsonl.gz`: one row per query, `{"id", "u", "b0", "r2", "masks", "losses"}`. `masks` are
  integers (bit i = memory i; `utility.ints_to_masks(row["masks"], 16)`), and `losses[r]` is the loss of
  subset r. `meta.json`: the arguments of the run.
- `retriever_{A,B}/`: the same layout as `experiments/2026-12-03_matched/learner0/`. `labels/` has the A or
  B labels of 600 retriever and 300 val queries with the meta files (data hash) of the main labels;
  `tau.txt`; `retriever_utility_s{0-4}_curve.json`; `results_kn_s{0-4}/` with `summary.json` and
  `per_query.jsonl.gz`.

Numbers: `paper/results/loss_variants.json` and `paper/results/loss_variant_retriever.json`.
Code: `HFLearner.token_nll` and `HFLearner.answer_span` in `src/icl_retrieval/learner.py`,
`scripts/label_variants.py`, `paper/loss_variants.py`, `paper/loss_variant_retriever.{sh,py}`, and the tests
in `tests/test_loss_variants.py`. The VLA half-page that uses these numbers is `docs/vla_utility.tex`.

## 8. Reproduce

```
python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0
python scripts/label_variants.py --adapter models/visible_learner_seed0 --data_dir data/visible_steps \
    --labels_in experiments/2026-12-03_matched/learner0/labels/labels_retriever.jsonl.gz \
    --limit 200 --batch_size 64 --out runs/loss_variants
bash paper/loss_variant_retriever.sh
python paper/loss_variants.py --run runs/loss_variants
python paper/loss_variant_retriever.py runs/loss_variant_A runs/loss_variant_B
```

Without arguments the last two commands read the archive and run on CPU in seconds. On one A40 the labels
take about 9 minutes for A and B together and 11 minutes for C; the optional step takes about 1.5 hours
(48 minutes of labeling, then about 22 minutes per variant to train and test five retrievers).
`pytest -q tests` passes, with 3 tests in `tests/test_loss_variants.py`.

Tested with Python 3.12, torch 2.15, transformers 5.26 and peft 0.22, on CUDA in bf16 and on CPU (the
tests).
