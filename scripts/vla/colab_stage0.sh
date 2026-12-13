#!/bin/bash
# Stage 0 of docs/vla_analysis_plan.md on one Colab GPU: simulator + data, DINOv2 feature store,
# then seed-0 training of BC and the context mechanisms (each with and without the adherence loss).
#   bash scripts/vla/colab_stage0.sh [ROOT]      (run from the repository root)
# Work happens on the runtime disk (/content/vla); ROOT (Drive) receives a copy every 10 minutes, and
# every step skips or resumes finished work, so rerunning after a disconnect continues where it stopped.
set -x
ROOT=${1:-/content/drive/MyDrive/icl-retrieval-vla}
W=/content/vla
mkdir -p "$W/logs" "$ROOT"
export MPLBACKEND=Agg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=/content/LIBERO:$PWD
step() { echo "=== $(date -u '+%F %T') $*"; }

# Copy results to Drive every 10 minutes (features once, after they exist)
( while true; do rsync -a --exclude '*.tmp' "$W/" "$ROOT/stage0/" 2>/dev/null; sleep 600; done ) &

step setup
bash scripts/vla/colab_libero_setup.sh "$W/setup" libero_90 libero_10 || exit 1
PY=/content/libero_env/bin/python

for S in libero_90 libero_10; do
  step "features $S"
  [ -f "$W/features/$S.h5" ] || $PY -m vla_icl.data --raw_dir /content/libero_data --suite $S --root "$W" --device cuda \
      > "$W/logs/features_$S.log" 2>&1 || { echo "features $S failed"; exit 1; }
done

train() {  # train NAME MECH [extra args]
  local name=$1 mech=$2; shift 2
  [ -f "$W/runs/$name/done" ] && return 0
  step "train $name"
  $PY -m vla_icl.train --mechanism $mech --data-root "$W" --out "$W/runs/$name" --seed 0 \
      --holdout-demos 2 --k 5 --ctx-steps 16 --steps ${STEPS:-100000} --batch-size 64 --device cuda "$@" \
      > "$W/logs/train_$name.log" 2>&1 && touch "$W/runs/$name/done"
}

train none_s0 none
# Adherence margin: 1% of BC's best validation loss (registered in the analysis plan)
M=$($PY -c "import torch;c=torch.load('$W/runs/none_s0/best.pt',map_location='cpu',weights_only=False);print(round(0.01*float(c['best_val']),5))")
echo "adherence margin $M" | tee "$W/logs/adherence_margin.txt"
for MECH in interleaved xattn compressed; do train ${MECH}_s0 $MECH; done
for MECH in interleaved xattn compressed; do
  train ${MECH}_adh_s0 $MECH --adherence-lambda 0.1 --adherence-margin $M
done
rsync -a "$W/" "$ROOT/stage0/"
step STAGE0_DONE
