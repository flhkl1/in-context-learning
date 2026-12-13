#!/usr/bin/env bash
# Overnight robustness loop on the visible skill set (decision 27 in docs/autonomous_decisions.md on the
# research-log branch):
# retriever seeds 1-2 for utility and relevance targets, evaluated on the same 500 test queries,
# then the full 1,000-query test at k in {|need|, 3, 5}. Each step skips if its output exists.
set -x
DATA=${DATA:-data/visible_steps}; RUN=${RUN:-runs/local/visible}; BS=${BS:-16}
# tau.txt is "tau: X" (older runs) or "tau utility X single Y" (paper/colab_seed.sh): take the utility value,
# else the last field.
TAU=$(awk '{for (i = 1; i < NF; i++) if ($i == "utility") {print $(i + 1); exit} print $NF; exit}' "$RUN/tau.txt")
for SEED in 1 2; do
  for T in utility relevant; do
    [ -f "$RUN/retriever_${T}_s$SEED.pt" ] || python scripts/train_retriever.py --data_dir "$DATA" --run "$RUN" \
        --target $T --features learner --tau $TAU --seed $SEED --out "$RUN/retriever_${T}_s$SEED.pt"
  done
  [ -f "$RUN/results_test_rseed$SEED/summary.json" ] || python scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
      --split test --retrievers learned gt --learned "$RUN/retriever_utility_s$SEED.pt" \
      --gt "$RUN/retriever_relevant_s$SEED.pt" --seed 0 --limit 500 --k n 3 --batch_size $BS \
      --out "$RUN/results_test_rseed$SEED"
done
[ -f "$RUN/results_test_full/summary.json" ] || python scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
    --split test --seed 0 --k n 3 5 --batch_size $BS --out "$RUN/results_test_full"
echo OVERNIGHT_DONE
