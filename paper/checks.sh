#!/usr/bin/env bash
# Checks before the V2 rewrite (Dec 5): similarity on the learner's own features for all learners
# (k=|N|,1..5), and the secondary baselines (skill rule, BM25, random; k=|N|,3,5) for learners 2 and 3.
set -ex
PY=${PY:-.venv/bin/python}; D=data/visible_steps; BS=${BS:-16}
ev() { [ -f "$1/summary.json" ] || $PY scripts/evaluate.py --data_dir $D --split test --seed 0 --batch_size $BS --out "${@}"; }
ev runs/local/visible/matched/results_kall_simlearner --run runs/local/visible --retrievers simlearner --k n 1 2 3 4 5
for L in 2 3; do
  R=runs/local/learner$L; A=models/visible_learner_seed$L
  ev $R/results_kall_simlearner --run $R --adapter $A --retrievers simlearner --k n 1 2 3 4 5
  ev $R/results_kn35_secondary --run $R --adapter $A --retrievers skillrule bm25 random --k n 3 5
done
echo CHECKS_DONE
