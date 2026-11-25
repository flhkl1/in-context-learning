#!/bin/bash
# Continue training the step-by-step learner from runs/named_steps_seed0 (which reached the
# no-memory level but barely used memories), logging the oracle/none validation gap, then run
# the rest of the pipeline (sanity gate first) on the continued learner.
#   STEPS=3000 bash paper/colab_continue.sh /content/drive/MyDrive/icl-retrieval-draft
set -x
ROOT=${1:-/content/drive/MyDrive/icl-retrieval-draft}
DATA=$ROOT/data_named_steps
OLD=$ROOT/runs/named_steps_seed0
export RUN=${RUN:-$ROOT/runs/named_steps_long_seed0}
mkdir -p "$RUN"
pip uninstall -y -q torchao 2>/dev/null || true
[ -f "$RUN/learner/curve.json" ] || python scripts/train_learner.py --data "$DATA/learner.jsonl" \
    --val_data "$DATA/val.jsonl" --out "$RUN/learner" --seed 1 --steps "${STEPS:-3000}" \
    --init_adapter "$OLD/learner" --val_oracle ${TRAIN_FLAGS:-} || exit 1
bash paper/colab_full.sh "$ROOT"
