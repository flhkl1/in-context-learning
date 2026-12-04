#!/usr/bin/env bash
# Matched retriever comparison (docs/analysis_plan_v2.md): every target trained on the same 600 labeled
# queries, retriever seeds 0-4, evaluated on all 1,000 test queries. k=|N| for everything first, then k=3, then k=5.
# Each step skips if its output exists, so the script can be restarted.
set -x
DATA=${DATA:-data/visible_steps}; RUN=${RUN:-runs/local/visible}; BS=${BS:-16}; PY=${PY:-.venv/bin/python}
OUT=$RUN/matched; mkdir -p "$OUT"
tau() { case $1 in utility) echo 0.0114;; single) echo 0.0231;; *) echo 0.1;; esac; }
for SEED in 0 1 2 3 4; do
  for T in utility single relevant needed; do
    [ -f "$OUT/retriever_${T}_s$SEED.pt" ] || $PY scripts/train_retriever.py --data_dir "$DATA" --run "$RUN" \
        --target $T --matched --features learner --tau $(tau $T) --seed $SEED --out "$OUT/retriever_${T}_s$SEED.pt"
  done
done
for K in n 3 5; do
  for SEED in 0 1 2 3 4; do
    EXTRA=(); [ $SEED = 0 ] && EXTRA=(skillrule)
    [ -f "$OUT/results_k${K}_s$SEED/summary.json" ] || $PY scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
        --split test --seed 0 --k $K --batch_size $BS \
        --ckpt utility=$OUT/retriever_utility_s$SEED.pt --ckpt single=$OUT/retriever_single_s$SEED.pt \
        --ckpt relevant=$OUT/retriever_relevant_s$SEED.pt --ckpt needed=$OUT/retriever_needed_s$SEED.pt \
        --retrievers utility single relevant needed "${EXTRA[@]}" --out "$OUT/results_k${K}_s$SEED"
  done
done
echo MATCHED_DONE
