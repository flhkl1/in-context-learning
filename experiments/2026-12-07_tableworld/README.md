# TableWorld: a VLA-motivated task set where memories can be complements (2026-12-07)

**What this is.** An ideal-observer analysis of labels and retrieval rules on a new synthetic
task set. The learner is an exact Bayesian calculator (`L_ideal`) or its one-hop ablation
(`L_onehop`). **No retriever was trained and no neural learner was trained or run**: every
"signal" is a label computed from the ideal learner's loss, and every "retrieval rule" ranks the
16 memories by such a label. Nothing here says what Qwen2.5-0.5B + LoRA will do on this task set.

## 1. Preregistration (written 2026-12-07 18:34 PST, before any experiment number was computed)

Copied from `TABLEWORLD_SPEC.md` (spec v1, 2026-12-07; a copy is in this folder) before `run.py` existed.

**Hypotheses (fixed before running)**
- **H1 (control, F1):** single gain and subset utility both recover the needed memories; top-k accuracy is equal.
- **H2 (chain, F2):** single gain gives the needed open-demo no credit; subset utility does. At k = |needed|,
  top-k by utility beats top-k by single gain on exact-match accuracy; sequential greedy matches utility.
- **H3 (joint, F3):** single gain is 0 for both calibration demos and sequential greedy fails at its first step;
  subset utility recovers both; top-k utility ≈ best-subset oracle.
- **H4 (labels from rollouts, exploratory, no direction claimed):** with 0/1 success labels at a fixed rollout
  budget, how well do single-gain and random-subset designs recover the needed memories, by family?
- **H5 (utility is learner-specific):** for `L_onehop`, the F2 open-demos and F3 calibration demos have zero
  utility; utility-ranked retrieval stops spending budget on them while relevance- and needed-ranked retrieval still do.

**Metrics.** AUROC of each signal against `needed`; needed-hit-rate@k; expected exact-match accuracy and NLL at
k ∈ {1, 2, 3, 4, 5, |needed|}; 95% cluster-bootstrap intervals over queries; everything by family and pooled;
≥ 2,000 test queries per family; 3 seeds.

**Signals and rules (from the spec).** Per memory: similarity (token overlap with the query), `relevant`,
`needed`, single gain g(m) = loss(∅) − loss({m}), subset utility (64 random subsets, each memory kept with
probability 1/2, linear fit). Retrieval at budget k: top-k by each signal; sequential greedy on conditional
gain; best-subset oracle (brute force over C(16, k)); random. Label losses: full NLL; success probability;
sampled 0/1 success at rollout budgets 16 / 64 / 256 per query.

**Decisions fixed here, before running, where the spec left a choice open**
- |needed| = the size of a minimum sufficient set (the number of needed *facts*), so duplicates do not raise the budget.
- Ties in every ranking are broken uniformly at random (seeded); scores are rounded to 1e-9 first.
- Intervals: bootstrap over queries (each query has its own world, so the query is the cluster), 1,000
  resamples, seed 0, on the three seeds pooled; per-seed means are reported next to them.
- "Pooled" = the three per-family test sets together; the mixed-family `test` set is reported separately as "mixed".
- H4 designs at rollout budget B: *single* = B/16 rollouts in each one-memory context; *subset* = B random
  subsets (p = 1/2), one rollout each, the same linear fit.
- **Scoring addendum (found analytically while implementing, before any number existed).** The spec's F2
  argument ("with only the right open-demo, P(correct OPEN token) stays 1/4") is about the *marginal*
  probability of each action token. Under the chain rule (teacher forcing, which is what an autoregressive
  LM's loss and its sampled exact-match success compute), the target's own `REACH <container>` token tells
  the learner which container is meant, so the right open-demo alone lifts P(answer) from 1/16 to 1/4:
  a gain of log 4, not 0. Both scorings are therefore run: `marginal` (the spec's, primary, the
  preregistered tests of H1–H5) and `chain` (exact joint, reported as a sensitivity analysis for H2).
  F1 and F3 are identical under both.


**Additions after this text, all coded before the first number existed:** the all-subsets utility (the
R → ∞ limit of the fit), the breakdown into pools with and without duplicates or substitutes, the 0.05-nat
threshold used in H5, and H4 under chain-rule success. A 1,200-query smoke run (150 queries per set, seeds 0–1)
was looked at before the full run; after it only figure legends and the tables writer changed, no hypothesis,
metric, rule or scale. The by-pool-type table (`results/by_pool_type.json`) was added after the full run, to
test the duplicate explanation of the H1 and H2 shortfalls; `summary.json` is identical before and after.
The optional pairwise-interaction fit of the spec was not done.

## 2. Method

**Task set** (`src/icl_retrieval/tableworld.py`, design in the module docstring). Every query has its own hidden
world; a pool of 16 demonstrations from that world; 1–3 sub-instructions. Three families: F1 `sort` (two
independent facts, additive), F2 `fetch` (item → container → mechanism, a chain), F3 `press` (two calibration
shifts that only matter together). `needed` = the memory reveals a fact of a minimum-size sufficient set.
`relevant` = the memory belongs to the family of one of the query's sub-instructions (a stow- or open-demo is
relevant to any `fetch`; memory-only skills never appear in a query verbatim).
Each parametric sub-instruction gets a duplicate of one needed memory with probability 0.15; `fetch` and `press`
also get a composite memory with probability 0.15 (a full `fetch` of another item; a `press` of another k, which
is a one-memory substitute for the two calibration demos).

**Learners** (`src/icl_retrieval/ideal_learner.py`). `L_ideal`: exact posterior by enumeration, per-token
predictive probabilities, NLL = −Σ log p, success = Π p, rollout = one Bernoulli draw. `L_onehop`: reads only
facts whose key the query names. `batch_loss(prompts, targets)` parses the same prompt text the pipeline writes.
`utility.py` cannot be imported without torch, so `subset_utility` / `single_gain` in `ideal_learner.py` are
torch-free copies that follow it step for step (`sample_masks`, `fit_utility` verbatim). With a local
stand-in for the torch-only `learner.py`, `utility.py`'s own `subset_utility` and `single_gain` accepted
`IdealLearner` unchanged and returned identical labels on 15 queries; a test repeats this where torch is
installed. For scale, `run.py`
uses `subset_tables`: the loss of all 2^16 contexts of a query at once, checked against `batch_loss` in the tests.

**Scale.** 3 seeds × 2,000 test queries for each of F1, F2, F3 (held-out skill combinations with one parametric
family) plus 2,000 mixed-family test queries per seed: **6,000 queries per family, 6,000 mixed, 24,000 in all**,
1 to 2 minutes on 2 CPU cores (70 s for the run behind these files; three full runs gave the same values in
`summary.json`, though the order of its keys can differ between runs). "Pooled" = F1 + F2 + F3 (18,000). k = |needed| is 2 on F1 and F2 and 1.85 on average on F3
(1 when a press demo is in the pool). Accuracy is the ideal learner's expected exact-match probability.

**Hand checks against closed forms** (`results/hand_checks.json`, asserted to 1e-9 on every run):
loss(∅) = log 16 on F2, log 5 on F3, log 12 on F1; gain(stow) = log 4; gain(right open-demo) = 0 and
gain(right open-demo | stow) = log 4; gain(wrong open-demo | stow) = log 4/3; gain(either calibration demo) = 0,
both = log 5; F1 gains log 3 and log 4. The all-subsets utility has a closed form too: log 5 / 2 = 0.805 for a
calibration demo, 0.423 for the right open-demo, 0.112 for a wrong-container open-demo, 2.350 for the stow-demo;
the R = 64 fits average 0.804, 0.422, 0.111, 2.348 on pools without duplicates.

## 3. Results

All tables: `results/tables.md` (written by `run.py`). Cells are mean [95% bootstrap interval over queries].

**Expected exact-match accuracy at k = |needed|, ideal learner, marginal scoring** (`figures/acc_vs_k.png`)

| rule | F1 (n = 6,000) | F2 (n = 6,000) | F3 (n = 6,000) | mixed (n = 6,000) | pooled (n = 18,000) |
|---|---|---|---|---|---|
| top-k single gain | 0.952 [0.947, 0.957] | 0.317 [0.312, 0.321] | 0.324 [0.317, 0.331] | 0.451 [0.442, 0.461] | 0.531 [0.526, 0.536] |
| top-k subset utility, R = 64 | 1.000 | 0.940 [0.935, 0.945] | 0.998 [0.997, 0.999] | 0.929 [0.923, 0.935] | 0.979 [0.977, 0.981] |
| top-k subset utility, all subsets | 1.000 | 0.945 [0.940, 0.951] | 1.000 | 0.949 [0.944, 0.954] | 0.982 [0.980, 0.983] |
| sequential greedy | 1.000 | 1.000 | 0.411 [0.402, 0.420] | 0.752 [0.743, 0.761] | 0.804 [0.798, 0.809] |
| best-subset oracle / top-k needed | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| top-k relevant | 0.231 [0.226, 0.236] | 0.147 [0.142, 0.152] | 0.485 [0.475, 0.495] | 0.231 [0.224, 0.239] | 0.288 [0.283, 0.292] |
| top-k token overlap | 1.000 | 0.253 [0.250, 0.257] | 0.277 [0.271, 0.283] | 0.430 [0.420, 0.440] | 0.510 [0.504, 0.516] |
| random | 0.143 | 0.097 | 0.215 | 0.115 | 0.152 |
| no memories | 0.083 | 0.062 | 0.200 | 0.082 | 0.115 |

Per-seed means (seeds 0 / 1 / 2): single gain 0.948 / 0.950 / 0.958 (F1), 0.317 / 0.321 / 0.313 (F2),
0.335 / 0.322 / 0.316 (F3); utility 1.000 ×3 (F1), 0.941 / 0.940 / 0.939 (F2), 0.998 / 1.000 / 0.997 (F3);
greedy 1.000 ×3 (F1, F2), 0.413 / 0.405 / 0.414 (F3).
The mixed column moves more between seeds than its interval suggests: single gain 0.413 / 0.389 / 0.551,
utility 0.928 / 0.926 / 0.933, greedy 0.734 / 0.734 / 0.786. Which family mixes are held out depends on the
split, and the intervals resample queries only. The order utility > greedy > single gain holds in every seed.
For the same reason top-k relevant on F3 is 0.663 / 0.401 / 0.392 and token overlap on F3 0.312 / 0.260 / 0.260.

**Pools without duplicates or substitutes** (n = 5,120 / 4,349 / 4,335 / 4,177)

| rule | F1 | F2 | F3 | mixed |
|---|---|---|---|---|
| top-k single gain | 1.000 | 0.316 [0.311, 0.322] | 0.205 [0.203, 0.207] | 0.468 [0.457, 0.480] |
| top-k subset utility, R = 64 | 1.000 | 0.996 [0.994, 0.997] | 1.000 | 0.986 [0.983, 0.988] |
| sequential greedy | 1.000 | 1.000 | 0.295 [0.288, 0.303] | 0.733 [0.722, 0.745] |

**By what the pool holds** (`results/by_pool_type.json`; accuracy at k = |needed|, means)

| set | pool | n | top-k single gain | top-k utility, R = 64 | top-k utility, all subsets | greedy |
|---|---|---|---|---|---|---|
| F1 | clean | 5,120 | 1.000 | 1.000 | 1.000 | 1.000 |
| F1 | a needed fact shown twice | 880 | 0.671 | 1.000 | 1.000 | 1.000 |
| F2 | clean | 4,349 | 0.316 | 0.996 | 1.000 | 1.000 |
| F2 | a fetch demo of another item | 780 | 0.327 | 0.983 | 1.000 | 1.000 |
| F2 | stow-demo duplicated | 438 | 0.250 | 0.291 | 0.250 | 1.000 |
| F2 | right open-demo duplicated | 433 | 0.375 | 0.954 | 1.000 | 1.000 |
| F3 | clean | 4,335 | 0.205 | 1.000 | 1.000 | 0.295 |
| F3 | press demo (one-memory substitute) | 901 | 1.000 | 0.996 | 1.000 | 1.000 |
| F3 | calibration demo duplicated | 764 | 0.205 | 0.990 | 1.000 | 0.371 |

**AUROC against `needed`** (`figures/auroc_needed.png`; n as above)

| signal | F1 | F2 | F3 | mixed | pooled |
|---|---|---|---|---|---|
| single gain | 1.000 | 0.747 [0.746, 0.748] | 0.575 [0.571, 0.580] | 0.781 [0.777, 0.786] | 0.774 [0.771, 0.777] |
| subset utility, R = 64 | 1.000 | 0.998 [0.997, 0.998] | 0.999 [0.999, 1.000] | 0.996 [0.996, 0.997] | 0.999 [0.999, 0.999] |
| relevant | 0.809 | 0.768 | 0.948 | 0.795 | 0.841 |
| token overlap | 1.000 | 0.711 | 0.616 | 0.776 | 0.776 |

Labels made from success probability instead of NLL give the same AUROCs to three decimals on F1–F3.
Needed-hit-rate and NLL at every k are in `results/tables.md` (T4, T10) and `results/summary.json`.

**Sensitivity: chain-rule (teacher-forced) scoring, k = |needed|**

| | F1 | F2 | F3 | mixed |
|---|---|---|---|---|
| single gain of the right open-demo (nats) | – | 1.386 (= log 4) | – | – |
| AUROC, single gain | 1.000 | 1.000 | 0.575 | 0.860 |
| accuracy, top-k single gain | 0.952 | 0.952 [0.948, 0.957] | 0.326 [0.319, 0.333] | 0.671 [0.662, 0.681] |
| accuracy, top-k subset utility | 1.000 | 0.994 [0.993, 0.996] | 0.998 [0.997, 0.999] | 0.982 [0.979, 0.985] |
| accuracy, sequential greedy | 1.000 | 1.000 | 0.411 [0.402, 0.420] | 0.757 [0.748, 0.767] |

**H4, labels from sampled 0/1 success** (`figures/h4_rollout_budget.png`; marginal scoring; accuracy of the
top-|needed| set; 16 / 64 / 256 rollouts per query; after the arrow, the same design with exact success
probabilities in place of sampled rollouts. For subsets that reference uses the 64 subsets of the main analysis,
so it is not the limit of the 256-subset design)

| design | F1 | F2 | F3 |
|---|---|---|---|
| single-memory contexts | 0.233 / 0.343 / 0.632 → 0.952 | 0.135 / 0.184 / 0.273 → 0.318 | 0.242 / 0.325 / 0.327 → 0.326 |
| random subsets, linear fit | 0.258 / 0.952 / 1.000 → 1.000 | 0.221 / 0.837 / 0.987 → 0.982 | 0.280 / 0.893 / 1.000 → 0.998 |
| AUROC, single | 0.605 / 0.764 / 0.931 | 0.544 / 0.622 / 0.717 | 0.560 / 0.577 / 0.571 |
| AUROC, subsets | 0.690 / 0.991 / 1.000 | 0.695 / 0.977 / 0.999 | 0.685 / 0.985 / 1.000 |

**H5, `L_onehop`** (`figures/h5_ideal_vs_onehop.png`; "second-hop memories" = open-demos and other-item fetch
demos on F2, calibration demos on F3; the first two F3 rows cover the 5,099 pools where a calibration demo is
needed, that is, pools without a press demo)

| | F2 (n = 6,000) | F3 (n = 6,000) |
|---|---|---|
| utility of the needed second-hop memories, `L_ideal` labels (nats) | 0.408 [0.405, 0.412] | 0.784 [0.781, 0.786] |
| the same, `L_onehop` labels | 0.000 [−0.000, 0.001] | 0.000 |
| share of the top-|needed| budget on second-hop memories: utility (`L_onehop` labels) | 0.130 [0.124, 0.135] | 0.114 [0.109, 0.120] |
| share: relevant / needed | 0.502 / 0.500 | 0.648 / 0.850 |
| share among memories with `L_onehop` utility > 0.05 nats | 0.014 | 0.000 |
| memories with utility > 0.05 nats (`L_onehop` labels) vs |needed| | 1.38 vs 2 | 0.15 vs 1.85 |
| `L_onehop` accuracy: utility- / needed- / relevance-ranked | 0.250 / 0.250 / 0.110 | 0.320 / 0.320 / 0.229 |

## 4. Verdict per hypothesis

- **H1 (control, F1): supported on clean pools, not on all pools.** Both signals recover the needed memories
  (AUROC 1.000 each). Top-k accuracy is equal, 1.000 vs 1.000, on the 5,120 pools without duplicates. On all
  6,000 pools single gain is 4.8 points lower (0.952 [0.947, 0.957] vs 1.000). Checked, real, not a bug: when
  the duplicated fact is the bin (gain log 4 > log 3) single gain ranks both copies first and misses the grasp;
  0.147 × 1/2 × 2/3 = 0.049 predicts the gap, and the 880 pools with a fact shown twice score 0.671 (0.667
  predicted). Subset utility halves the credit of each copy and still ranks one
  copy of each fact on top. Substitutes, not complements, break the tie here.
- **H2 (chain, F2): supported under the spec's marginal scoring, with one part wrong; not supported under
  chain-rule scoring.** Marginal: the right open-demo's single gain is exactly 0 and its utility 0.422 nats;
  top-k utility 0.940 [0.935, 0.945] vs single gain 0.317 [0.312, 0.321]. "Greedy matches utility" is wrong in
  greedy's favour: greedy 1.000, utility 0.940 (0.996 on clean pools). The 6 points are pools with a duplicated
  stow-demo: an additive fit ranks both copies above the open-demo. On those 438 pools utility scores 0.291
  (0.250 with all subsets, so it is not estimation noise) and 0.954 or more on every other kind of F2 pool;
  1 − 0.075 × 0.75 = 0.944 predicts the total. **Chain rule:** the target's own `REACH
  <container>` token names the container, the right open-demo's single gain is log 4, single gain reaches
  AUROC 1.000 and accuracy 0.952 against 0.994 for utility. The 62-point advantage is a property of scoring
  each token marginally. An autoregressive LM scored with teacher forcing computes the chain rule, so **on the
  real pipeline F2 as specified should be expected to look additive**.
- **H3 (joint, F3): supported.** Single gain of both calibration demos is exactly 0; greedy's first pick is a
  needed memory in 26% of queries (11.9% on clean pools, where chance is 2/16 = 12.5%; pools with a press demo make up most of the rest) and
  its accuracy is 0.411 [0.402, 0.420] (0.295 on clean pools; 0.125 + 0.875 × 0.2 = 0.30 predicted). Subset
  utility: AUROC 0.999, accuracy 0.998 [0.997, 0.999] against 1.000 for the best-subset oracle. F3 is identical
  under both scorings, so it is the family to rely on.
- **H4 (exploratory, no direction claimed).** What happened: at 16 rollouts per query both designs are weak
  (AUROC 0.54–0.61 single, 0.69 subsets; accuracy within 0.13 of random retrieval; the subset fit has 16
  equations for 17 unknowns). At 64 and 256 rollouts the random-subset design
  recovered the needed memories far better than single-memory contexts in every family, including the additive
  control F1 (0.952 vs 0.343 at 64). Single-memory contexts were flat on F3 from 64 rollouts on (0.325, 0.327;
  limit 0.326) and rose slowly on F2 toward a noise-free limit of only 0.318 (0.273 at 256). A likely reason for F1, not tested further: exact-match success is a
  conjunction, so one-memory contexts almost always fail (success ≤ 1/3) and carry little signal per rollout.
  Under chain-rule success the F2 single design keeps improving (0.601 at 256, limit 0.954).
- **H5 (utility is learner-specific): supported, with a precise reading of "stops spending".** Under `L_onehop`
  the needed second-hop memories have utility 0.000 (0.408 and 0.784 nats under `L_ideal`). With a fixed budget
  k = |needed|, utility-ranked retrieval puts 13% (F2) and 11% (F3) of the budget on them, the rate at which
  random filler lands there, against 50% and 85% for needed-ranked and 50% and 65% for relevance-ranked. A
  threshold of 0.05 nats retrieves 1.38 (F2) and 0.15 (F3) memories instead of 2 and 1.85, with 1.4% and 0% of
  them second-hop. It saves context; it does not raise `L_onehop`'s accuracy (0.250 and 0.320 either way).

## 5. Other things the run showed

- Wrong-container open-demos are not pure distractors: mechanisms are a permutation, so given the stow-demo
  each wrong container rules out one mechanism (gain log 4/3) and three of them determine the answer. Their
  utility is 0.112 nats. `needed` (minimum-size set) still excludes them, and utility's AUROC stays 0.998.
- The linear fit is a poor model of F3's loss (mean R² 0.760, against 0.984 on F1 and 0.948 on F2). The ranking
  survives at R = 64 with 16 memories; absolute values are noisy, so about 7 memories per F2 or F3 query exceed
  0.05 nats under `L_ideal` labels. A fixed threshold on `L_ideal` utilities is not a clean rule at R = 64.
- Token overlap solves F1 (the needed demos share a word with the query), finds only the stow-demo on F2, and
  is near chance on F3. `relevant` at k = |needed| is 0.23 / 0.15 / 0.49: most relevant memories are not needed.
- Mixed-family queries: utility 0.929, greedy 0.752, single gain 0.451. No rule other than the oracle is safe
  on all three structures: greedy fails on joint complements, top-k utility on duplicates.

## 6. Limitations

- **Ideal observer only.** No retriever was trained and no neural learner was trained or run. The labels come
  from an exact Bayesian calculator; a fine-tuned 0.5B model may not chain or add shifts at all, in which case
  it behaves like `L_onehop` and the complements disappear from its utility labels (that is H5).
- **The F2 result depends on the scoring** (section 4, H2). Only F3 is a complement under every scoring.
- The task set was built to contain complements. It shows what the label designs do when complements exist; it
  says nothing about how common complements are in real robot data.
- Labels use the target, so every "retrieval rule" here is an oracle ranking by that label, not a retriever. A
  retriever trained on a label never sees the target and should be expected to do worse than the label's own
  ranking; with noisy labels (the R = 64 fit, rollouts) it could also average the noise over queries. Neither
  was measured here.
- Pools of 16, R = 64, p = 1/2, uniform priors, noise-free demonstrations, one pool composition (15% duplicates,
  15% composites). Larger pools need more subsets for the same ranking quality; not measured.
- The H4 rollout comparison counts rollouts, not tokens: a random-subset context holds 8 memories on average,
  a single-memory context one. The single design at 16 rollouts has no empty-context baseline.
- Intervals resample queries within the pooled seeds; each per-family test set has two held-out skill
  combinations, so they do not describe variation across combinations.
- Two small edits to existing files, both checked here: `tests/conftest.py` no longer fails to import without
  torch; `metrics.overlap` accepts token lists (unchanged on 200 string-testbed queries).

## 7. Next steps (not run here: they need a GPU and torch)

1. Make F2 a complement for a teacher-forced learner before spending GPU time: drop `REACH <container>` from the
   `fetch` target (then both single gains are 0, like F3), or keep it and treat F2 as a second additive control.
   Checked afterwards by brute force in a minimal model (`exploratory/f2_teacher_forcing.py`, exploratory, not
   part of the registered run): under teacher forcing the registered target gives each memory log 4 alone and
   2 log 4 together (additive); with `REACH` dropped each alone gives 0 and the pair log 4; putting `OPEN`
   before `REACH` instead stays additive. A side effect to expect, not measured: with `REACH` dropped the
   stow-demo has no gain alone under either scoring, so sequential greedy loses its first step and F2 should
   behave like F3 for greedy rather than reach 1.000.
2. Run the existing pipeline on `data/tableworld` (the JSONL reads through `tasks.build_prompt` /
   `target_text` unchanged). **These commands were not run and are untested:**
   ```bash
   python scripts/make_data_tableworld.py --out data/tableworld --seed 0   # CPU only; this one did run
   python scripts/train_learner.py --data data/tableworld/learner.jsonl --val_data data/tableworld/val.jsonl --out runs/tableworld/learner --val_oracle
   python scripts/label_utility.py --data_dir data/tableworld --run runs/tableworld --splits retriever val --single_gain
   for t in utility relevant single; do python scripts/train_retriever.py --data_dir data/tableworld --run runs/tableworld --target $t; done
   python scripts/evaluate.py --data_dir data/tableworld --run runs/tableworld --split test --ckpt single=runs/tableworld/retriever_single.pt --k n 1 2 3 5
   ```
   `evaluate.py --split` accepts only val / test / stress, so a per-family run needs `test_F3.jsonl` copied to
   `test.jsonl` in its own data directory. First check that the trained learner is near-certain with the needed
   memories on F2 and F3 (`--val_oracle`); if it is not, it is an `L_onehop` and no complement can appear. Check
   that `evaluate.py` generates enough tokens for a three-part target (about 25 words).
3. Compare retrievers trained on utility, relevance and single gain at k = |needed|, by family; F3 is the test.
4. Add a pairwise-interaction fit (optional in the spec, not done) and a duplicate-aware rule (greedy on the
   fitted model), since duplicates were what separated greedy from top-k utility.

## 8. Files

`run.py` (single entry point; `--figures_only` redraws from `results/summary.json`), `results/summary.json`
(every metric: mean, interval, n, per-seed means), `results/summary_no_duplicates.json`, `results/tables.md`,
`results/by_pool_type.json`, `results/hand_checks.json`, `results/meta.json`, `figures/{acc_vs_k,auroc_needed,h4_rollout_budget,h5_ideal_vs_onehop}.png`.
Data: `python scripts/make_data_tableworld.py` writes `data/tableworld/` (git-ignored). Tests: `tests/test_tableworld.py`.
