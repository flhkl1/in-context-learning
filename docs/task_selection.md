# Task selection for the skill-based retriever (Qwen2.5-0.5B)

## 1. Model

Learner: `Qwen/Qwen2.5-0.5B` (base) with the LoRA adapter from `train_learner.py`, frozen
after training. "For that model" means this adapter: every number below is measured with it,
and a new adapter means a new selection.

## 2. Candidate tasks

`enumerate_tasks()` gives 864 tasks. Selection runs over the held-out ones only,
since the retriever is evaluated there:

| split | tasks | 1 needed | 2 needed | 3 needed | 2-step | 3-step |
|---|---|---|---|---|---|---|
| val  | 91  | 43 | 42 | 6  | 6  | 85  |
| test | 153 | 91 | 50 | 12 | 24 | 129 |

## 3. What the non-neural baselines can do at all (no model needed)

Probability that all needed memories land in the top-5. Measured on 40 pools per val/test
task, from `tasks.py` and `baselines.py` without the LM:

| setting | n_needed | random | BM25 | alignment |
|---|---|---|---|---|
| mode A | 1 | 0.32 | 0.31 | 0.33 |
| mode A | 2 | 0.09 | 0.08 | 0.09 |
| mode A | 3 | 0.01 | 0.02 | 0.01 |
| mode B natural | 1 / 2 / 3 | 0.32 / 0.09 / 0.03 | 0.28 / 0.09 / 0.02 | 0.31 / 0.09 / 0.02 |
| mode B `sim=high` | 1 / 2 / 3 | 0.29 / 0.07 / 0.02 | 0.88 / 0.76 / 0.61 | 0.69 / 0.55 / 0.44 |
| mode B `sim=low`  | 1 / 2 / 3 | 0.33 / 0.07 / 0.02 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

BM25 and alignment carry no signal on natural pools: they match random. They only
"work" when the needed memories share the demo's input (`sim=high`), and they fall below
random when only distractors do (`sim=low`). LM-embedding similarity needs Qwen, so it
must be measured (step 4).

A step memory's 2 pairs always identify its skill. For 150 pools × 11 step memories, no other
(skill, parameter) fits both pairs, and none of 750 composites fits a single skill. So a
trained skill recognizer can in principle be perfect; how close it gets is measured.

## 4. Selection procedure (`scripts/select_tasks.py`)

To keep selection separate from reporting, choose tasks on fresh queries of the same tasks
(`make_data.py --query_seed 100`), then report on the normal `val`/`test` files. About 40 queries
per task: `--n_val 3600 --n_test 6000`.

Each task gets one label, in this order:

| label | rule (defaults) | meaning |
|---|---|---|
| `memory_free` | none acc ≥ 0.2 | does not need memories (should be empty by design) |
| `capacity_limited` | oracle acc < 0.6 | Qwen-0.5B fails even with the right memories, so no retriever can help |
| `solved` | best baseline ≥ oracle − 0.3 | some existing retriever already works |
| **`hard` (= H)** | everything else | **the set current methods fail on for this model** |

"Best baseline" is the per-task max over random, BM25, similarity and alignment. Taking the max
favors the baselines, so H errs toward being too small rather than too big.

## 5. Hypothesis subset S ⊂ H

The skill-based retriever is hypothesized to help on hard tasks where:

- **(a) the failure is retrieval, not use.** When all needed memories happen to be in context
  (under any retriever), the learner is right ≥ 0.6 of the time. Tasks that fail this are
  `use_failure`: retrieving the right skills will not fix them.
- **(b) every skill of the task is recognizable** by the trained skill model (val accuracy ≥ 0.9,
  from `skill_recognition.json`).
- **(c) optionally, n_needed ≥ 2** (`--min_needed 2`). This is where chance coverage is
  ≤ 9%, and where a similarity retriever tends to fill top-k with one skill. It is the sharpest
  form of the hypothesis.

Predictions to register before running the skill retriever:
1. On S it closes most of the oracle gap (target: within 0.1 of oracle) and beats the best baseline by ≥ 0.3.
2. The gain grows with n_needed.
3. On H \ S (use failures, unrecognized skills) it does not beat the best baseline.
4. On `solved` and `capacity_limited` tasks it matches the baselines (controls).

## 6. The skill-based retriever (training required)

- **Memory skill recognizer** f(m) → 11 skill probabilities (multi-label, since composites
  show 2 to 3 skills). Train it with BCE on the retriever split's pools, using the generator's
  skill labels. Input: frozen Qwen embeddings of the memory text, or a small encoder over the
  (x, y) pairs.
- **Query skill parser** g(q) → task skills. Mode A: parse the named skills (no training).
  Mode B: trained on the demo, with the same labels.
- **Selection:** for each parameterized skill in g(q), take the memory with the highest f(m)ₛ
  (coverage, not independent top-k). Then fill to k with parameter-free skills of the task.
  Then fill with the remaining highest-scoring memories.
- `skill_recognition.json` = f's per-skill accuracy on val step memories. It feeds criterion (b).

Conflict to decide: `shape.md` says the learned retriever uses no ground truth in training.
This retriever trains on generator skill labels (retriever split only, never val/test). If that
is not allowed, train f from utility labels instead: the top-utility memory per query acts as a
weak skill label.

## 7. Commands (Colab, after steps 1–2 of the pipeline)

```bash
python scripts/make_data.py --out data_select --query_seed 100 --n_val 3600 --n_test 6000
python scripts/evaluate.py --data_dir data_select --split test --out runs/seed0/select_test \
    --retrievers none random bm25 similarity alignment oracle
python scripts/select_tasks.py --per_query runs/seed0/select_test/per_query.jsonl --min_needed 1
python scripts/select_tasks.py --per_query runs/seed0/select_test/per_query.jsonl --min_needed 2 \
    --out runs/seed0/select_test/needed2
```

Output: `task_selection.csv` (per-task accuracies and label) and `task_selection.json` (H, S).
`evaluate.py` now logs `task` per row, and `make_data.py` has `--query_seed`.
