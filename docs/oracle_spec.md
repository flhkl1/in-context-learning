# Spec: the best-subset oracle (owner: Yuan)

Hand this file to Claude Code. It says exactly what to build, how to check it, and what to deliver.

## Why
The current "oracle" (`baselines.oracle_scores`) is a **gold-needed rule**. It ranks the memories that carry a needed parameter, single-skill ones first. It knows which memories are needed, not which ones help the model most. At k=1 it loses to the loss-trained retrievers (51.4% vs 55.0%), because a composite memory can show two needed parameters in one slot and the rule never picks one first. We need a **true upper bound** that no retriever can beat by construction.

## Definition
For a query q with a pool of n = 16 memories, and a budget k:

$$S^*_k(q) = \arg\min_{S \subseteq \text{pool},\ |S| = k} L_q(S), \qquad L_q(S) = -\tfrac{1}{T}\sum_t \log p_\theta(y_t \mid S, x, y_{<t})$$

L is the mean per-token NLL of the target continuation. It is computed by `HFLearner.batch_loss(build_prompt(q, [memories in S]), target_text(q))`, the same loss used for the utility labels. Inside the prompt, the memories of S appear in **ascending pool-index order** (deterministic). The oracle's *accuracy* is then measured exactly like every retriever's: `scripts/evaluate.py` generates with the selected set, shuffled the same way.

The oracle **may read the answer**. It is an upper bound, not a method.

## Algorithm: decomposed exact search
Brute force is Σ_{k≤5} C(16,k) = 6,884 loss evaluations per query (~160 GPU-hours for 1,000 queries). Instead:

Let C = the indices of memories with `m["needed"] == True` (≈ 4 per pool, at most ~7).

1. **k ≤ |C|:** evaluate L on **every** k-subset of C. That is C(|C|,k) ≤ 35 sets. Keep the argmin.
2. **k > |C|:** start from S = C. Add one memory at a time from the rest of the pool. At each step add the j that minimizes L(S ∪ {j}). Build k+1 from k, so one pass covers k = |C|+1 … 5.
3. Do this for k = 1, 2, 3, 4, 5 and for k = |N(q)| (the number of needed parameters). Batch all candidate sets of a query into `batch_loss` calls.

Cost: ≤ 2^|C| + 5·16 ≈ 80 loss evaluations per query.

**The assumption this relies on.** The best set never swaps a needed memory for an irrelevant one when k ≤ |C|. This is the case when irrelevant memories don't help, and we measured their mean utility at −0.0001 (`paper/results/label_analysis.json`). The assumption is checked below, not taken on faith.

## Validation (must be run and reported)
Run full brute force (all C(16,k) subsets) on a sample and compare its min loss with the decomposed min loss:
- k = 1 and 2: first **200** test queries (136 and 120 sets per query, so 27k evaluations).
- k = 3: first **50** test queries (560 sets each, 28k evaluations).

Report per k:
- the share of queries where decomposed min loss ≤ brute-force min loss + 1e-4 (an exact match);
- the mean and max loss gap.

**Accept** the decomposed oracle if the match rate is ≥ 99% at every validated k. Otherwise report the failures (which memories brute force chose) and stop. Jack decides what to do next.

## Implementation
- `scripts/oracle_search.py`:
  - **Args:** `--data_dir data/visible_steps --adapter <learner dir> --split test --ks 1 2 3 4 5 n --batch_size 16 --out <run>/oracle --validate_k12 200 --validate_k3 50 --limit (optional)`.
  - **Writes** `<out>/oracle_sets.jsonl`, one row per (query, k): `{"id", "k", "selected": [idx...], "loss"}`. Also writes `<out>/validation.json`.
  - **Resumable:** append rows, skip (id, k) pairs already done. The Colab runtime will disconnect.
- `scripts/evaluate.py`: add a retriever `best_subset` that reads `oracle_sets.jsonl` (via `--oracle_sets PATH`) and selects exactly those indices for each (id, k). Accuracy is then computed by the existing code path. Write to `<run>/matched/results_k{K}_bestsubset/` (K = n,1,2,3,4,5; one evaluate call with `--k n 1 2 3 4 5` is fine, then use `results_kall_bestsubset`). That way `paper/matched_table.py`, `paper/status.py` and `paper/plot_budget.py` pick it up. Add `best_subset` to the plot as the oracle line.
- `tests/test_oracle.py`: on the tiny random Qwen2 fixture, check two things. Decomposed == brute force when irrelevant memories are absent. Output rows are resumable.

## Inputs
- **Data:** `python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0` (byte-identical to the main run).
- **Learner seed 0:** `models/visible_learner_seed0/` (committed adapter, 34 MB). Base model `Qwen/Qwen2.5-0.5B`.
- After seed 0: repeat for seed 2 (the adapter goes in `models/visible_learner_seed2/` once Jack's M5 run finishes) and seed 1 if it exists.

## Compute
On a Colab T4 (~6 loss evaluations/s at batch 16):
- decomposed oracle on 1,000 queries ≈ 80k evaluations ≈ **4 h**;
- validation ≈ 55k ≈ **2.5 h**;
- accuracy evaluation ≈ **1 h**.

Mount Drive and write outputs there so a disconnect loses nothing. Keep a cell printing progress every few minutes so Colab doesn't drop the session for inactivity.

## Deliverables (by Sat Dec 5)
1. `scripts/oracle_search.py`, the evaluate.py change, `tests/test_oracle.py` (`pytest -q tests` passes).
2. `validation.json`, and a short `docs/oracle_report.md` with the validation table plus oracle accuracy at each k next to the gold-needed rule.
3. Results copied to `experiments/2026-12-03_matched/learner0/results_k*_bestsubset/` (per_query gzipped, as for the others). Commit on a branch `v2-oracle` and open a PR into `paper-first-draft`.

## What to call it in the paper
- **Best-subset oracle:** the lowest-loss k-memory set, found by decomposed exact search (validated against brute force). An upper bound.
- **Gold-needed rule:** the old `oracle_scores`. It uses the ground-truth needed labels and is not an upper bound at small k.
