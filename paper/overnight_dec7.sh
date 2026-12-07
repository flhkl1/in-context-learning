#!/usr/bin/env bash
# Robustness runs, night of Dec 7 (learner 1 unless stated). Exploratory or ablation: none of these change the
# registered main results. Each step skips if its output exists, so the script can be restarted.
#   0. (moved to paper/overnight_instruct.sh)
#   1. Relevance trained on all 3,000 retriever queries (its labels are free), retriever seeds 1-2 on all 1,000 test
#      queries (seed 0 is in runs/local/visible/results_test_full).
#   2. Label efficiency: single gain and relevance trained on N = 100, 200, 400 of the 600 labeled queries (nested).
#   3. Transfer: learner-1 retrievers pick, learners 2 and 3 answer.
#   4. De-duplicated selection (exploratory).
#   5. Filler: utility arm of 2.
set -x
PY=${PY:-.venv/bin/python}; D=data/visible_steps; V=runs/local/visible; M=$V/matched; O=$V/overnight; BS=${BS:-16}
mkdir -p $O
ev() { local out=$1; shift; [ -f "$out/summary.json" ] || $PY scripts/evaluate.py --data_dir $D --split test --seed 0 --batch_size $BS --out "$out" "$@"; }
ck() { echo "--ckpt utility=$M/retriever_utility_s$1.pt --ckpt single=$M/retriever_single_s$1.pt --ckpt relevant=$M/retriever_relevant_s$1.pt"; }
tau() { case $1 in utility) echo 0.0114;; single) echo 0.0231;; *) echo 0.1;; esac; }

# 0. Base model: moved to paper/overnight_instruct.sh, on final-answer data (on step-format data it scores 0%
#    because it cannot know the format: none 0.0, gold-needed 0.0, utility 0.0-0.1% in a partial run).

# 1. Relevance on free labels (3,000 queries).
for S in 1 2; do
  ev $O/relevant3000_s$S --run $V --ckpt rel3000=$V/retriever_relevant_s$S.pt --retrievers rel3000 --k n 3 5
done

# 2. Label efficiency.
for N in 100 200 400; do for S in 0 1 2; do for T in single relevant; do
  f=$O/retriever_${T}_n${N}_s$S.pt
  [ -f $f ] || $PY scripts/train_retriever.py --data_dir $D --run $V --target $T --matched --n_labeled $N \
      --features learner --tau $(tau $T) --seed $S --out $f
done
ev $O/labeleff_n${N}_s$S --run $V --ckpt single=$O/retriever_single_n${N}_s$S.pt \
   --ckpt relevant=$O/retriever_relevant_n${N}_s$S.pt --retrievers single relevant --k n 3
done; done

# 3. Transfer to learners 2 and 3 (learner-1 features from a copied cache; the other learner answers).
for L in 2 3; do
  R=$O/transfer_learner$L; mkdir -p $R/cache; cp -n $V/cache/test_learner_*.pt $R/cache/
  for S in 0 1 2; do ev $R/results_kn_s$S --run $R --adapter models/visible_learner_seed$L $(ck $S) \
      --retrievers utility single relevant --k n; done
done

# 4. De-duplicated selection.
for S in 0 1 2; do ev $O/dedup_s$S --run $V $(ck $S) --retrievers utility single relevant --k n 3 --select dedup; done

# 5. Utility arm of the label-efficiency runs.
for N in 100 200 400; do for S in 0 1 2; do
  f=$O/retriever_utility_n${N}_s$S.pt
  [ -f $f ] || $PY scripts/train_retriever.py --data_dir $D --run $V --target utility --matched --n_labeled $N \
      --features learner --tau 0.0114 --seed $S --out $f
  ev $O/labeleff_utility_n${N}_s$S --run $V --ckpt utility=$f --retrievers utility --k n 3
done; done
echo OVERNIGHT_DONE
