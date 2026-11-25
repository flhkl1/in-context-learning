#!/bin/bash
# Colab L4: trace targets + 4 examples per memory (ICL_PAIRS=4), batch 4 x 6000 steps (checkpoint at 3000 = 12k samples,
# the budget of the earlier runs). Original split: val/test combos unseen by the learner.
set -o pipefail
cd /content && rm -rf code_trace && mkdir code_trace && tar -xzf icl_trace.tgz -C code_trace 2>/dev/null
cd /content/code_trace
pip uninstall -y -q torchao 2>/dev/null; python -c "import transformers, peft" 2>/dev/null || pip install -q "transformers>=4.56" "peft>=0.13"
python -c "import torch, transformers, peft; print('versions', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false ICL_TARGET=trace ICL_PAIRS=4 ICL_SAVE_AT=3000 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T0=$(date +%s)
step(){ echo; echo "=== STEP $1 (t=$(( $(date +%s)-T0 ))s) $(date +%H:%M:%S)"; shift; "$@" || { echo "!!! FAILED: $*"; exit 1; }; }
D=/content/data_p4; R=/content/runs/named_trace_p4_seed0
step P1 python scripts/make_data.py --out $D --mode named
step P2 python scripts/train_learner.py --data $D/learner.jsonl --val_data $D/val.jsonl --out $R/learner --hinge none --seed 0 --batch 4 --steps 6000
step P3 python scripts/evaluate.py --data_dir $D --run $R --adapter $R/learner_step3000 --split val --retrievers none random oracle --k n --limit 300 --out $R/results_val_step3000
step P4 python scripts/evaluate.py --data_dir $D --run $R --split val --retrievers none random oracle --k n --limit 300
step P5 python scripts/evaluate.py --data_dir $D --run $R --split test --retrievers none random oracle --k n --limit 300
cd /content && tar -czf results_p4.tgz --exclude='*.safetensors' runs data_p4/tasks.json
echo "=== JOB OK (t=$(( $(date +%s)-T0 ))s)"
