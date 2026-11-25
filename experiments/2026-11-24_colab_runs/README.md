# 2026-11-24 Colab T4 runs (seed 0, named mode)

Results copied from the Colab Drive folder `icl-retrieval-draft/` (model adapters, feature
caches and gate checkpoints left out; `learner/adapter_config.json` kept). Each results folder
holds evaluate.py's `summary.json` and `per_query.jsonl`; `learner/curve.json` holds the
training and validation NLL curves. 300 validation queries (21 held-out skill combinations),
so 95% cluster-bootstrap intervals are wide.

## Runs

| Run | Learner | Code |
|---|---|---|
| `runs/named_seed0` | final answer only, 1,500 steps, batch 4×2 | `1d5026f` (`colab_full.sh`, data `make_data.py --mode named`) |
| `runs/named_steps_seed0` | step-by-step targets (`x -> y1 -> y2 -> y`) + 1,000 single-skill learner queries, 1,500 steps | `ad32a3d` (`make_data.py --mode named --steps`) |

## Accuracy (k = number of needed skills unless noted)

| Run / eval | none | random | oracle | ceiling |
|---|---|---|---|---|
| final answer, val (`results_val_sanity`) | 0.023 | 0.017 (k=3: 0.023) | 0.013 (k=3: 0.020) | 0.244 |
| final answer, its own training queries (`results_learner_sanity`) | 0.157 | – | 0.217 | 0.195 |
| final answer, 300 single-skill queries (`results_single_check`) | 0.123 | – | 0.190 | 0.350 |
| step-by-step, val (`results_val_sanity`) | 0.213 | 0.210 (k=3: 0.213) | 0.227 (k=3: 0.223) | 0.244 |

- Final-answer learner: on single-skill queries it scores 0.00 on shift and vowel-cycle even with
  the oracle memory, so it fit whole compositions rather than skills.
- Step-by-step learner: val NLL 0.159 vs train 0.152 (generalizes), reaches the no-memory level,
  but failed the pipeline's sanity gate (oracle must beat none by ≥ 0.10). `paper/diagnose_steps.py`
  on its per-query file: most oracle errors are the right skill with the wrong parameter, and oracle
  memories lower the loss by only 0.012 nats/token.

## Logs

- `log.txt`: final-answer run (`runs/named_seed0`).
- `log_steps.txt`: step-by-step run, ends at the failed sanity gate.
- `log_long.txt`: a continuation of the step-by-step learner (`--init_adapter`, 3,000 steps) that
  was cut off when the Colab runtime disconnected; no results.
