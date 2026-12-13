#!/bin/bash
# Optional step of docs/loss_variants_spec.md (on the research-log branch): does a retriever trained on
# answer-only-NLL utility (B) test as well as one trained on full-NLL utility (A)? Both label sets come
# from the same forward passes (scripts/label_variants.py, ascending memory order), so A vs B isolates the loss.
# Learner 1 (models/visible_learner_seed0), 600 retriever + 300 val queries, tau by the registered
# rule, 5 retriever seeds, all 1,000 test queries at k=|N|. Every step skips if its output exists.
#   bash paper/loss_variant_retriever.sh
set -x
PY=${PY:-python}
BS=${BS:-64}
D=data/visible_steps
L=experiments/2026-12-03_matched/learner0/labels
AD=models/visible_learner_seed0

[ -f $D/test.jsonl ] || $PY scripts/make_data.py --out $D --mode named --steps --skills visible --seed 0
mkdir -p runs/loss_variants_600 runs/loss_variants_val
for V in A B; do  # reuse the first 200 queries of the main loss-variant run
  [ -f runs/loss_variants_600/labels_$V.jsonl ] || cp runs/loss_variants/labels_$V.jsonl runs/loss_variants_600/ 2>/dev/null
done
$PY scripts/label_variants.py --adapter $AD --data_dir $D --labels_in $L/labels_retriever.jsonl.gz \
    --limit 600 --variants AB --batch_size $BS --out runs/loss_variants_600
$PY scripts/label_variants.py --adapter $AD --data_dir $D --split val --labels_in $L/labels_val.jsonl.gz \
    --limit 300 --variants AB --batch_size $BS --out runs/loss_variants_val

for V in A B; do
  R=runs/loss_variant_$V
  mkdir -p $R
  ln -sfn "$(pwd)/$AD" $R/learner
  cp runs/loss_variants_600/labels_$V.jsonl $R/labels_retriever.jsonl
  cp runs/loss_variants_val/labels_$V.jsonl $R/labels_val.jsonl
  for s in retriever val; do  # the main labels' meta (data hash), with the adapter used here
    sed "s#\"adapter\": \"[^\"]*\"#\"adapter\": \"$AD\"#" $L/labels_$s.meta.json > $R/labels_$s.meta.json
  done
  TAU=$($PY - $R <<'EOF'
import json, sys, numpy as np
print(f"{np.median([np.std(json.loads(l)['u']) for l in open(f'{sys.argv[1]}/labels_val.jsonl')]):.4f}")
EOF
)
  echo "tau $TAU" | tee $R/tau.txt
  for RS in 0 1 2 3 4; do
    [ -f $R/retriever_utility_s$RS.pt ] || $PY scripts/train_retriever.py --data_dir $D --run $R --target utility \
        --matched --features learner --tau $TAU --seed $RS --out $R/retriever_utility_s$RS.pt
  done
  for RS in 0 1 2 3 4; do
    [ -f $R/results_kn_s$RS/summary.json ] || $PY scripts/evaluate.py --data_dir $D --run $R --split test --seed 0 \
        --k n --batch_size $BS --ckpt utility=$R/retriever_utility_s$RS.pt --retrievers utility --out $R/results_kn_s$RS
  done
done
echo RETRIEVER_DONE
