#!/bin/bash
# One-variable change: the learner trains on all skill combinations (same 6000 queries, same steps/batch as run_b.sh).
cd ~/icl182/code
export PYTHONPATH=src HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/icl182/.venv/bin/python
T0=$(date +%s)
step(){ echo; echo "=== STEP $1 (t=$(( $(date +%s)-T0 ))s) $(date +%H:%M:%S)"; shift; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
D=~/icl182/full/data_named; R=~/icl182/full/runs/named_allcombo_seed0
step C1 $PY ~/icl182/exp/make_allcombo.py ~/icl182/full/learner_allcombo.jsonl
step C2 $PY scripts/train_learner.py --data ~/icl182/full/learner_allcombo.jsonl --val_data $D/val.jsonl --out $R/learner --hinge none --seed 0 --batch 2 --steps 6000
step C3 $PY scripts/evaluate.py --data_dir $D --run $R --split val --retrievers none random oracle --k n --limit 300 --batch_size 16
step C4 $PY scripts/evaluate.py --data_dir $D --run $R --split test --retrievers none random oracle --k n --limit 300 --batch_size 16
echo "=== ALLCOMBO OK (t=$(( $(date +%s)-T0 ))s)"
