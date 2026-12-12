#!/usr/bin/env bash
# Dec 11 night (learner 1, M5). Exploratory; see the Dec 11 amendments in docs/analysis_plan_v2.md.
#   1. Controlled pools: data/controlled_pools/c{0..4}/test.jsonl (scripts/make_controlled_pools.py), existing matched
#      retrievers, k=|N|. Retriever seed 0 with similarity / oracle (and none once), then seeds 1-2.
#   2. Duplicate-aware needed target: train seeds 0-2 (matched), evaluate all 1,000 test queries at k=|N|, then 3, 5.
# Order: 1 (seed 0), 2 (k=|N|), 1 (seeds 1-2), 2 (k=3, 5). Each step skips if its output exists (restartable).
set -x
PY=${PY:-.venv/bin/python}; D=data/visible_steps; V=runs/local/visible; M=$V/matched; BS=${BS:-16}
C=data/controlled_pools; CO=$V/controlled; DO=$V/needed_dedup
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6
mkdir -p $CO $DO
[ -f $C/meta.json ] || $PY scripts/make_controlled_pools.py --data_dir $D --out $C
ck() { echo "--ckpt utility=$M/retriever_utility_s$1.pt --ckpt single=$M/retriever_single_s$1.pt --ckpt relevant=$M/retriever_relevant_s$1.pt --ckpt needed=$M/retriever_needed_s$1.pt"; }
ctrl() {  # ctrl SEED: all five levels
  for c in 0 1 2 3 4; do
    EXTRA=(); [ $1 = 0 ] && EXTRA=(similarity oracle) && [ $c = 0 ] && EXTRA+=(none)
    [ -f $CO/c${c}_s$1/summary.json ] || $PY scripts/evaluate.py --data_dir $C/c$c --run $V --split test --seed 0 \
        --k n --batch_size $BS $(ck $1) --retrievers utility single relevant needed "${EXTRA[@]}" --out $CO/c${c}_s$1
  done
}
ctrl 0
for S in 0 1 2; do
  f=$DO/retriever_needed_dedup_s$S.pt
  [ -f $f ] || $PY scripts/train_retriever.py --data_dir $D --run $V --target needed_dedup --matched --features learner \
      --seed $S --out $f
done
dd() {  # dd K
  for S in 0 1 2; do
    [ -f $DO/results_k$1_s$S/summary.json ] || $PY scripts/evaluate.py --data_dir $D --run $V --split test --seed 0 \
        --k $1 --batch_size $BS --ckpt needed_dedup=$DO/retriever_needed_dedup_s$S.pt --retrievers needed_dedup \
        --out $DO/results_k$1_s$S
  done
}
dd n
ctrl 1
ctrl 2
dd 3
dd 5
echo CONTROLLED_DONE
