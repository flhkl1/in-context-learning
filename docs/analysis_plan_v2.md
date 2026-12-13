# Analysis plan: matched retriever comparison (visible skill set)

Written and committed **before** any of these runs (Dec 3, 2026). Anything not listed here is exploratory and will be labeled so.

## Question
Does a retriever trained on measured utility pick memories that the learner can use better than retrievers trained on fair alternatives, when every retriever sees the same training queries?

## Fixed setup
- Learner: the visible-skill learner (`runs/local/visible/learner`, one learner seed). Features: learner hidden states, last layer.
- Training queries: the **same 600 labeled retriever-split queries** for every target (`train_retriever.py --matched`). Model selection on validation KL against the same kind of target, as before.
- Targets (same architecture and hyperparameters):
  - `utility`: softmax(u / 0.0114). u is the Bernoulli(1/2) subset regression, R = 128.
  - `single`: softmax(gain / 0.0231). gain is the loss drop when a memory is shown alone (17 passes per query). τ is set by the same rule as utility: the median within-pool standard deviation of validation scores.
  - `relevant`: uniform over memories that show any task skill.
  - `needed`: uniform over memories that show a needed parameter (a reference that uses labels no deployed system has).
  - `skillrule` (no training, no query context): each memory scores the mean utility, over the 600 labeled queries, of memories that show the same set of task skills.
- Retriever seeds 0–4. Sanity lines reused from `results_test_full`: none, random, BM25, similarity, oracle.
- Test: all 1,000 test queries (held-out skill combinations), k ∈ {|N|, 3, 5}. Greedy decoding. Selected memories are shuffled with a seed that depends only on (retriever, k).

## Primary outcome
Accuracy at **k = |N|**, averaged over the 5 retriever seeds, for **utility − single** and **utility − relevant**.
95% interval: paired cluster bootstrap over skill combinations (2,000 resamples), applied to the seed-averaged per-query difference.

## Secondary outcomes
- Same contrasts at k = 3 and k = 5; utility − needed; utility − skillrule.
- Contrasts split by whether the task contains a parameter-free skill. This mechanism was predicted in the design doc (`docs/shape.md`, commit a2ba233, on the `research-log` branch) before any result. The split itself was first computed after the Nov 25 results, so it is reported as a designed control, analyzed post hoc.
- Coverage (the fraction of needed skills shown) and the duplicate rate (two picks showing the same parameter).

## Reporting rules
- Every contrast is reported whatever its sign. If single ties with utility, the paper says that subset labels did not beat single-memory labels for top-k retrieval here.
- Greedy, redundancy-aware selection from saved masks is **exploratory** in V2: label-level only, reported as an upper bound.
- No retriever, τ or seed choice is changed after seeing test results.

## Amendment (Dec 3, 2026, before any of these runs)
The paper's framing is now the context budget (title: *Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely*). To draw accuracy against budget, we add **k = 1, 2, 4** for utility, single and relevant (retriever seeds 0–2, for time), plus similarity and oracle once (`paper/budget_curve.sh`). The prediction, stated before these runs: the gap between the loss-trained retrievers and the relevance-trained one is largest at small k and shrinks as k grows. The primary outcome is unchanged (k = |N|).

## Amendment (Dec 11, 2026, before these runs): controlled pools (exploratory / robustness)
Reviewers noted that the utility − relevant gap at k = |N| depends on how many relevant-but-unneeded memories a pool holds, and Fig. 4b (of the first draft of the paper, on the `research-log` branch) only shows a correlation, because that count tracks task type. This analysis varies the count directly. It is **exploratory** (a robustness analysis added after the main results), not a registered outcome.
- **Design.** Test queries, learner 1, the existing matched retrievers (no new labels, no retraining). For each test query we keep the query, all its needed memories and the pool size (16), and set the number c of relevant-but-unneeded memories to 0, 1, 2, 3, 4, swapping them in for irrelevant memories. `relevant` and `needed` are the labels of `tasks.py`. Levels are nested (one swap between neighbouring levels); extra memories are composites from the same composite tasks as the test pools, generated in the query's own world (`src/icl_retrieval/controlled_pools.py`). Only queries with a task skill that is not needed can have c ≥ 1, so the analysis uses those 604 of the 1,000 test queries (28 skill combinations), the same queries at every level.
- **Retrievers.** utility, single, relevant, needed (retriever seed 0 first; seeds 1–2 if time allows), plus similarity, the gold-needed rule (oracle) and none, at k = |N|.
- **Contrasts.** utility − relevant and utility − needed at k = |N| as a function of c, accuracy averaged over the available retriever seeds per query, 95% paired cluster bootstrap over skill combinations (2,000 resamples). Prediction from Fig. 4b: utility − relevant grows with c; the utility retriever's accuracy is roughly flat in c.

## Amendment (Dec 11, 2026, before these runs): duplicate-aware needed baseline (secondary)
A fairer version of the `needed` target: equal mass per needed skill, split equally among the pool memories that show that skill (`--target needed_dedup`). Trained on the same 600 matched queries for learner 1, retriever seeds 0–2, otherwise the matched settings; evaluated on all 1,000 test queries at k = |N| (and k = 3, 5 if time allows). Contrast: utility − needed_dedup, utility seeds 0–2 from the matched runs, same paired cluster bootstrap. Added after the main results, so it is reported as a secondary baseline.
