# Controlled pools (Dec 11, 2026; exploratory, registered as an amendment before the runs)

**Question:** does the gain over relevance depend on how many relevant-but-unneeded memories a pool
holds, with everything else fixed?

**Pools:** `scripts/make_controlled_pools.py` rebuilds learner 1's test pools
(`data/controlled_pools/c{0..4}`, not in git; deterministic). Each pool keeps its query, its needed
memories and its size of 16, and holds exactly c relevant-but-unneeded memories (c = 0..4), swapped in
for irrelevant ones. Only the 604 test queries whose task has a parameter-free skill can hold such
memories; the other 396 are left out. At a query's original count the rebuilt pool equals the
original pool.

**Runs:** `paper/controlled_pools.sh` evaluates learner 1's existing matched retrievers (no retraining)
at k = |N|. `c{c}_s{S}/` holds the gzipped per-query results for level c and retriever seed S
(0-2). Seed 0 also holds similarity, the gold-needed rule and no memories, which do not depend on the
retriever seed.

**Result** (`PYTHONPATH=src:paper python paper/plot_controlled_pools.py`, writes
`paper/results/controlled_pools.json` and `paper/figures/controlled_pools.{pdf,png}`):

| c | utility | single gain | needed | relevance | utility − relevance |
|---|---|---|---|---|---|
| 0 | 83.7 | 83.2 | 80.6 | 69.5 | +14.2 [9.6, 19.9] |
| 4 | 84.1 | 83.6 | 80.6 | 44.5 | +39.6 [33.3, 45.9] |

Change of utility − relevance from c = 0 to 4: +25.4 [17.1, 33.6]. Utility's own change: +0.4
[−0.9, 1.9]. Utility − needed is +3.1 to +3.6 at every level.
