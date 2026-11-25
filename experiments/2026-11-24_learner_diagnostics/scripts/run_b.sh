#!/bin/bash
# Phase B on the 6 GB RTX 4050: batch 4 x 3000 steps (same samples as the default batch 8 x 1500), which OOMed.
cd ~/icl182/code
export PYTHONPATH=src HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/icl182/.venv/bin/python
T0=$(date +%s)
step(){ echo; echo "=== STEP $1 (t=$(( $(date +%s)-T0 ))s) $(date +%H:%M:%S)"; shift; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
D=~/icl182/full/data_named; R=~/icl182/full/runs/named_hinge-none_seed0
step B2 $PY scripts/train_learner.py --data $D/learner.jsonl --val_data $D/val.jsonl --out $R/learner --hinge none --seed 0 --batch 2 --steps 6000
step B2b $PY scripts/evaluate.py --data_dir $D --run $R --split val --retrievers none random oracle --k n --limit 300 --batch_size 16
step B3 $PY scripts/train_retriever.py --data_dir $D --run $R --target needed --features learner --seed 0
echo "=== PHASE B OK (t=$(( $(date +%s)-T0 ))s)"
