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
- Contrasts split by whether the task contains a parameter-free skill. This mechanism was predicted in the design doc (`docs/shape.md`, commit a2ba233) before any result. The split itself was first computed after the Nov 25 results, so it is reported as a designed control, analyzed post hoc.
- Coverage (the fraction of needed skills shown) and the duplicate rate (two picks showing the same parameter).

## Reporting rules
- Every contrast is reported whatever its sign. If single ties with utility, the paper says that subset labels did not beat single-memory labels for top-k retrieval here.
- Greedy, redundancy-aware selection from saved masks is **exploratory** in V2: label-level only, reported as an upper bound.
- No retriever, τ or seed choice is changed after seeing test results.

## Amendment (Dec 3, 2026, before any of these runs)
The paper's framing is now the context budget (title: *Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely*). To draw accuracy against budget, we add **k = 1, 2, 4** for utility, single and relevant (retriever seeds 0–2, for time), plus similarity and oracle once (`paper/budget_curve.sh`). The prediction, stated before these runs: the gap between the loss-trained retrievers and the relevance-trained one is largest at small k and shrinks as k grows. The primary outcome is unchanged (k = |N|).
