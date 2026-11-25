#!/bin/bash
# Experiment: learner writes skill-labelled intermediate states before the answer (ICL_TARGET=trace).
# Original split (val/test combos unseen by the learner). batch 2 x 9000 steps, extra checkpoint at 6000 (= run_b.sh budget).
cd ~/icl182/code_trace
export PYTHONPATH=src HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ICL_TARGET=trace ICL_SAVE_AT=6000
PY=~/icl182/.venv/bin/python
T0=$(date +%s)
step(){ echo; echo "=== STEP $1 (t=$(( $(date +%s)-T0 ))s) $(date +%H:%M:%S)"; shift; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
D=~/icl182/full/data_named; R=~/icl182/full/runs/named_trace_seed0
step T1 $PY scripts/train_learner.py --data $D/learner.jsonl --val_data $D/val.jsonl --out $R/learner --hinge none --seed 0 --batch 2 --steps 9000
step T2 $PY scripts/evaluate.py --data_dir $D --run $R --adapter $R/learner_step6000 --split val --retrievers none random oracle --k n --limit 300 --batch_size 16 --out $R/results_val_step6000
step T3 $PY scripts/evaluate.py --data_dir $D --run $R --split val --retrievers none random oracle --k n --limit 300 --batch_size 16
step T4 $PY scripts/evaluate.py --data_dir $D --run $R --split test --retrievers none random oracle --k n --limit 300 --batch_size 16
echo "=== TRACE OK (t=$(( $(date +%s)-T0 ))s)"
