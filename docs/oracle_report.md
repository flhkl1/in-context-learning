# Best-subset oracle: report

Yuan, Dec 4. This report answers the oracle specification (`docs/oracle_spec.md` on the `research-log` branch) for all
three learners (seeds 0, 2 and 3).
Every table below is printed by `python paper/oracle_report.py` from the files in
`experiments/2026-12-03_matched/learner*/oracle/`.

## Summary

- **The decomposed search does not pass validation.** The spec asks for a 99% match with brute force at
  every validated k. On the validation subsets the match rate is 93.5% to 95.0% at k=2 and 80.0% at k=3,
  for every learner. On all 1,000 queries it falls from about 94% at k=2 to about 78% at k=5.
- **The misses are small.** Another memory sometimes lowers the loss a little more than a needed one. The
  median loss gap of a miss is about 5e-4, and the two searches give the same accuracy within 0.5 points.
- **The oracle below uses brute force instead.** We scored every subset of 0 to 5 memories for every test
  query and every learner, which is 6,885 sets per query. The decomposed sets are kept for comparison.
  The paper uses the brute-force sets.
- **Best-subset oracle accuracy, pooled:** 97.9% at k=|N|, 65.7% at k=1, 94.1% at k=2 and about 98.1% at
  k=3 to 5. The gold-needed rule gives 97.6%, 50.8%, 86.8% and about 97.4%.
- **The oracle is close to the hindsight bound.** The share of queries where some set of the budget gives
  the right answer is 98.4% at k=|N|, 69.5% at k=1 and 96.1% at k=2. The lowest-loss set reaches this bound
  within 0.6 points at k=|N| and k≥3. It is 3.8 points below at k=1 and 2.0 below at k=2.

## 1. Validation

The check of the spec: the decomposed search against brute force over all C(16, k) subsets, on the first
200 queries at k=1, 2 and the first 50 at k=3. A query matches when the two losses differ by at most 1e-4.

| learner | k | queries | match rate | same set | mean gap | max gap |
|---|---|---|---|---|---|---|
| learner 1 | 1 | 200 | 100.0% | 100.0% | 0.0e+00 | 0.0e+00 |
| learner 1 | 2 | 200 | 93.5% | 73.5% | 4.9e-05 | 4.8e-03 |
| learner 1 | 3 | 50 | 80.0% | 30.0% | 1.9e-04 | 5.5e-03 |
| learner 2 | 1 | 200 | 99.5% | 99.5% | 1.6e-04 | 3.1e-02 |
| learner 2 | 2 | 200 | 93.5% | 74.0% | 5.0e-04 | 3.9e-02 |
| learner 2 | 3 | 50 | 80.0% | 26.0% | 1.5e-03 | 6.5e-02 |
| learner 3 | 1 | 200 | 99.5% | 99.5% | 1.8e-04 | 3.6e-02 |
| learner 3 | 2 | 200 | 95.0% | 77.5% | 4.4e-04 | 5.5e-02 |
| learner 3 | 3 | 50 | 80.0% | 46.0% | 2.1e-03 | 1.0e-01 |

**Not accepted:** k=2 and k=3 are below 99% for all three learners. The failures are listed in each
`validation.json`. In all 66 failures at k=2 and k=3 the brute-force set contains a memory that is not
needed: an irrelevant one in 57 cases and a relevant one in 9. The spec assumed that such a memory never
lowers the loss, and this does not hold exactly. At k=1 the search fails twice in 600 queries.

The same comparison on all 1,000 queries, read from the full loss tables of Section 2:

| match rate | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|
| learner 1 | 99.8% | 93.8% | 84.0% | 78.6% | 77.2% |
| learner 2 | 99.9% | 94.4% | 86.3% | 82.1% | 80.6% |
| learner 3 | 99.9% | 92.8% | 83.4% | 78.3% | 76.5% |

The median gap of a miss is between 2.8e-4 and 6.6e-4 for k≥2, and the largest gap is 0.17.

## 2. Brute force over all subsets

Because the check failed, we computed the loss of every subset with 0 to 5 memories: 6,885 sets per query,
1,000 queries and three learners, about 20.7 million sets. The memories are in ascending pool-index order
as in the spec, so the prompt of {a, b, c, d, e} starts with the prompt of {a, b, c, d}. The sweep reuses
the attention keys and values of that prefix and computes only the last memory, the query and the target
(`FastScorer.subset_tables` in `src/icl_retrieval/oracle.py`). One RTX 4090 scores about 515 sets per
second, so a learner takes 3.7 hours.

The same pass records whether the teacher-forced argmax is right at every target token. This is
equivalent to greedy decoding writing the whole step-by-step target, and it gives the hindsight bound of
Section 4 at no extra cost.

The best-subset oracle is the lowest-loss set of each size in these tables (`oracle_sets_exact.jsonl`).

## 3. Accuracy

Test accuracy (%) of the selected sets through the usual `scripts/evaluate.py` path, which shuffles the
selected memories. All rows were run on the same machine.

| sets | learner | k=\|N\| | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|---|---|
| gold-needed rule | learner 1 | 97.8 | 50.8 | 87.4 | 97.5 | 97.3 | 97.0 |
| gold-needed rule | learner 2 | 97.3 | 51.3 | 86.2 | 97.4 | 97.1 | 97.5 |
| gold-needed rule | learner 3 | 97.7 | 50.4 | 86.9 | 97.5 | 97.6 | 97.6 |
| gold-needed rule | pooled | 97.6 | 50.8 | 86.8 | 97.5 | 97.3 | 97.4 |
| decomposed search | learner 1 | 98.0 | 66.5 | 95.2 | 97.6 | 97.8 | 97.6 |
| decomposed search | learner 2 | 97.6 | 66.8 | 93.9 | 97.6 | 97.6 | 97.7 |
| decomposed search | learner 3 | 98.1 | 63.6 | 93.8 | 97.9 | 97.8 | 97.9 |
| decomposed search | pooled | 97.9 | 65.6 | 94.3 | 97.7 | 97.7 | 97.7 |
| **best-subset oracle (brute force)** | learner 1 | 98.1 | 66.9 | 95.0 | 98.3 | 98.3 | 97.9 |
| **best-subset oracle (brute force)** | learner 2 | 97.6 | 66.6 | 93.9 | 97.9 | 97.9 | 98.1 |
| **best-subset oracle (brute force)** | learner 3 | 98.1 | 63.7 | 93.5 | 98.2 | 98.4 | 98.3 |
| **best-subset oracle (brute force)** | pooled | 97.9 | 65.7 | 94.1 | 98.1 | 98.2 | 98.1 |

Pooled contrasts in points, with 95% paired cluster bootstrap intervals over the 40 skill combinations:

| contrast | k=\|N\| | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|---|
| best-subset oracle − gold-needed rule | +0.3 [+0.1, +0.7] | +14.9 [+9.9, +20.1] | +7.3 [+2.8, +13.4] | +0.7 [+0.3, +1.1] | +0.9 [+0.4, +1.4] | +0.7 [+0.4, +1.1] |
| best-subset oracle − decomposed search | +0.0 [-0.1, +0.2] | +0.1 [-0.2, +0.5] | -0.2 [-0.4, +0.1] | +0.4 [+0.1, +0.8] | +0.5 [+0.1, +0.9] | +0.4 [+0.1, +0.7] |
| utility retriever − best-subset oracle | -17.9 [-22.7, -13.6] | -13.8 [-17.6, -10.1] | -16.2 [-21.6, -11.4] | -10.5 [-15.2, -6.5] | -5.4 [-8.0, -3.1] | -3.0 [-4.6, -1.7] |

- The gold-needed rule is a weak reference at small budgets. When the needed memories do not all fit, it
  cannot tell which ones to keep, and the oracle is 14.9 points higher at k=1 and 7.3 at k=2.
- From k=3 on, and at k=|N|, the two references agree within one point.
- The last row is from `paper/matched_table.py`. The best retriever is still 18 points below the oracle
  at k=|N|.

## 4. Hindsight bound

The best-subset oracle picks the set with the lowest loss. A stricter reference picks by the outcome: a
query counts when at least one set of the budget makes the learner right. No selection rule can beat it.
All numbers here use ascending memory order.

| pooled over learners (%) | k=\|N\| | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|---|
| some set writes the whole target (tables) | 98.3 | 69.4 | 96.2 | 98.6 | 98.7 | 98.9 |
| some set writes the whole target (generated) | 98.3 | 69.4 | 96.1 | 98.6 | 98.5 | 98.7 |
| some set gives the right final answer (generated) | 98.4 | 69.5 | 96.1 | 98.6 | 98.6 | 98.7 |
| the lowest-loss set writes the whole target (tables) | 97.9 | 66.5 | 94.5 | 98.4 | 98.6 | 98.8 |
| best-subset oracle accuracy, memories shuffled (Section 3) | 97.9 | 65.7 | 94.1 | 98.1 | 98.2 | 98.1 |

- The "tables" rows come from the teacher-forced bit of the sweep. The "generated" rows check it by
  writing: for each query and size the learner generates from up to four sets, the flagged ones first.
  Every success is a real greedy generation, so these rows are lower bounds on the true hindsight accuracy.
  The check needed about 7,200 generations per learner, and the two versions agree within 0.4 points.
- With up to k memories allowed, the bound is 14.3% (none), 69.6%, 96.1%, 98.7%, 98.7% and 98.8%.
- The lowest-loss set is within 0.6 points of the bound at k=|N| and at k≥3. It loses 3.8 points at k=1 and
  2.0 at k=2. The two oracle definitions therefore draw almost the same reference line.

## 5. Caveats

- **Half precision.** The learner runs in bf16. The loss of the same set changes with the batch it is
  scored in: the median change is 1.5e-3 and the largest we saw is 5e-2. This is larger than the 1e-4
  tolerance and often larger than the gap between the two best sets. The lowest-loss set is therefore
  defined only up to this noise, and the match rates of Section 1 hold within one loss table. The
  accuracies are not sensitive to it.
- **Memory order.** The search uses ascending order and the evaluation shuffles, as the spec says. At k≥2
  the oracle accuracy is thus the accuracy of the best set in a random order.
- **Exact bit against generation.** On 960 random sets per learner the teacher-forced bit agrees with
  real generation on 97.2%, 98.0% and 94.9% of the sets. The disagreements go both ways and nearly cancel.
  The generated rows of Section 4 do not depend on the bit being right.
- **Budget.** Brute force stops at 5 memories. A query with |N| ≤ 3 is covered at k=|N|.
- **One machine.** The `oracle` row of the main table averages the runs archived on each learner's own
  machine. The gold-needed rows above were rerun here and differ from it by at most 0.3 points.

## 6. Files

Per learner, in `experiments/2026-12-03_matched/learner{0,2,3}/`:

- `results_kall_bestsubset/`: the `best_subset` rows of the brute-force sets. `paper/pooled.py` reads this
  folder, so the main table and the budget figure now show the oracle.
- `oracle/validation.json`: the check of Section 1, with every failure.
- `oracle/exact_report.json`: the comparison on all queries, the hindsight numbers and the string check.
- `oracle/oracle_sets.jsonl.gz` and `oracle/oracle_sets_exact.jsonl.gz`: the decomposed and brute-force sets.
- `oracle/hindsight_sets.jsonl.gz`: the sets tried in the generation check.
- `oracle/eval_bruteforce/` and `oracle/eval_decomposed/`: the full evaluations, with the gold-needed rule
  rerun on the same machine. They sit outside `results_*` so that the pooled tables do not count them twice.

The full loss tables are not in the repository (35 MB per learner). They are the asset `oracle_tables.zip`
of the GitHub release `oracle-loss-tables`, with a README. With them, any statistic over sets of up to 5
memories needs no new run.

- `table_k{K}.npy`: float32, shape (1000, C(16, K)), the mean token NLL of each set.
- `exact_k{K}.npy`: uint8, same shape, 1 when the teacher-forced argmax is right at every target token.
- Row i is the i-th query of `test.jsonl`. Column j is the j-th set of
  `itertools.combinations(range(16), K)`, with indices into the query's memory pool.

## 7. Reproduce

```
python scripts/oracle_search.py --data_dir data/visible_steps --adapter models/visible_learner_seed0 \
    --out runs/local/visible/oracle --batch_size 64 --chunk 32 --validate_k12 200 --validate_k3 50
python scripts/oracle_search.py --data_dir data/visible_steps --adapter models/visible_learner_seed0 \
    --out runs/local/visible/oracle --batch_size 64 --no_search --exact_kmax 5 --confirm_hindsight 4
python scripts/evaluate.py --data_dir data/visible_steps --run runs/local/visible/oracle \
    --adapter models/visible_learner_seed0 --split test --seed 0 --k n 1 2 3 4 5 --batch_size 32 \
    --retrievers best_subset oracle --oracle_sets runs/local/visible/oracle/oracle_sets_exact.jsonl \
    --out runs/local/visible/oracle/results_kall_bestsubset
python paper/oracle_report.py && python paper/matched_table.py && python paper/plot_budget.py
```

The first command is the decomposed search with its validation. The second is the brute-force sweep and
the generation check. `pytest -q tests` passes, with 11 tests in `tests/test_oracle.py`.

Tested with Python 3.11, torch 2.8.0, transformers 5.12.1, peft 0.22.0 and numpy 2.4.6, on CUDA in bf16
and on CPU in float32 (the tests). The sweep uses the `DynamicCache` layer interface of transformers, so
run the tests first on another version.
