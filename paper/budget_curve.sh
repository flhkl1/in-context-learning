#!/usr/bin/env bash
# Budget curve (analysis plan amendment, Dec 3): k = 1, 2, 4 for utility, single gain and relevance
# (retriever seeds 0-2), plus similarity and oracle once. Runs after paper/matched_visible.sh.
set -x
DATA=${DATA:-data/visible_steps}; RUN=${RUN:-runs/local/visible}; BS=${BS:-16}; PY=${PY:-.venv/bin/python}
OUT=$RUN/matched
for K in 1 2 4; do
  [ -f "$OUT/results_k${K}_sanity/summary.json" ] || $PY scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
      --split test --seed 0 --k $K --batch_size $BS --retrievers similarity oracle --out "$OUT/results_k${K}_sanity"
  for SEED in 0 1 2; do
    [ -f "$OUT/results_k${K}_s$SEED/summary.json" ] || $PY scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
        --split test --seed 0 --k $K --batch_size $BS \
        --ckpt utility=$OUT/retriever_utility_s$SEED.pt --ckpt single=$OUT/retriever_single_s$SEED.pt \
        --ckpt relevant=$OUT/retriever_relevant_s$SEED.pt \
        --retrievers utility single relevant --out "$OUT/results_k${K}_s$SEED"
  done
done
echo BUDGET_DONE
