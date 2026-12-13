#!/usr/bin/env bash
# Off-the-shelf models, never fine-tuned on the task (night of Dec 7, exploratory). Data: data/visible_final, the same
# queries and pools as data/visible_steps but scored on the final answer only (an untuned model cannot know the
# step-by-step format). Labels: single gain only (17 passes per query), the label the main results show is enough.
#   g0. Base Qwen2.5-0.5B and Qwen2.5-1.5B-Instruct on val: no memories vs gold-needed memories (k=|N|, 5).
#   If the 1.5B gains less than 10 points from gold-needed memories, it cannot read the memories; stop there.
#   1. Single-gain labels (600 retriever + 300 val), tau by the registered rule, matched single / relevant
#      retrievers on base features (seeds 0-2), test on all 1,000 queries.
set -x
PY=${PY:-.venv/bin/python}; D=data/visible_final; BS=${BS:-16}; MOD=Qwen/Qwen2.5-1.5B-Instruct
R=runs/local/instruct15; B=runs/local/base05_final; mkdir -p $R $B
# Same generator and seed as data/visible_steps without --steps; rewrites the exact files we used.
[ -f $D/test.jsonl ] || $PY scripts/make_data.py --out $D --mode named --skills visible --seed 0
ev() { local out=$1; shift; [ -f "$out/summary.json" ] || $PY scripts/evaluate.py --data_dir $D --seed 0 --batch_size $BS --out "$out" "$@"; }

ev $B/gate_val --run $B --adapter none --split val --retrievers none oracle --k n 5
ev $R/gate_val --run $R --model $MOD --adapter none --split val --retrievers none oracle --k n 5
GAIN=$($PY -c "import json;s=json.load(open('$R/gate_val/summary.json'))['summary'];print(s['oracle@k=n']['all']['acc']-s['none@k=0']['all']['acc'])")
echo "instruct gate: gold-needed minus none = $GAIN"
if $PY -c "import sys;sys.exit(0 if $GAIN>=0.10 else 1)"; then
  $PY scripts/label_utility.py --data_dir $D --run $R --model $MOD --adapter none --splits val retriever --limit 600 \
      --R 0 --single_gain --batch_size $BS --seed 0
  TAU=$($PY -c "
import json,numpy as np
g=[json.loads(l)['gain'] for l in open('$R/labels_val.jsonl')]
print(round(float(np.median([np.std(x) for x in g])),4))")
  echo "$TAU" > $R/tau.txt
  for S in 0 1 2; do for T in single relevant; do
    f=$R/retriever_${T}_s$S.pt
    [ -f $f ] || $PY scripts/train_retriever.py --data_dir $D --run $R --model $MOD --target $T --matched \
        --features base --tau $TAU --seed $S --out $f
  done; done
  ev $R/test_baselines --run $R --model $MOD --adapter none --split test --retrievers none similarity oracle --k n 3
  for S in 0 1 2; do
    KS="n"; [ $S = 0 ] && KS="n 3"
    ev $R/test_s$S --run $R --model $MOD --adapter none --split test --ckpt single=$R/retriever_single_s$S.pt \
        --ckpt relevant=$R/retriever_relevant_s$S.pt --retrievers single relevant --k $KS
  done
else
  echo "instruct model fails the gate; no retrievers trained"
fi
echo INSTRUCT_DONE
