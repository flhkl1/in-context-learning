#!/bin/bash
# Legion: trace targets, 2 examples per memory (default), batch 2 x 15000 steps (30k samples). Original split.
cd ~/icl182/code_trace
export PYTHONPATH=src HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ICL_TARGET=trace
PY=~/icl182/.venv/bin/python
T0=$(date +%s)
step(){ echo; echo "=== STEP $1 (t=$(( $(date +%s)-T0 ))s) $(date +%H:%M:%S)"; shift; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
D=~/icl182/full/data_named; R=~/icl182/full/runs/named_trace15k_seed0
step L1 $PY scripts/train_learner.py --data $D/learner.jsonl --val_data $D/val.jsonl --out $R/learner --hinge none --seed 0 --batch 2 --steps 15000
step L2 $PY scripts/evaluate.py --data_dir $D --run $R --split val --retrievers none random oracle --k n --limit 300 --batch_size 16
step L3 $PY scripts/evaluate.py --data_dir $D --run $R --split test --retrievers none random oracle --k n --limit 300 --batch_size 16
echo "=== TRACE15K OK (t=$(( $(date +%s)-T0 ))s)"
