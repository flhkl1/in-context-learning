#!/bin/bash
# Stage 0 of docs/vla_analysis_plan.md on one Colab GPU: simulator, feature store, and seed-0 training of BC
# and the context mechanisms (each with and without the adherence loss), 20,000 steps each.
#   bash scripts/vla/colab_stage0.sh [ROOT]      (run from the repository root)
# ROOT (Drive) holds features/ and runs/. Features are copied to the runtime disk for fast reads; checkpoints
# are written to ROOT directly, so a new runtime resumes every run from its last checkpoint.
set -x
ROOT=${1:-/content/drive/MyDrive/icl-retrieval-vla}
D=/content/vla_data                     # fast local copy of the feature store
L=$ROOT/logs; mkdir -p "$L" "$D/features" "$ROOT/runs"
export MPLBACKEND=Agg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=/content/LIBERO:$PWD
step() { echo "=== $(date -u '+%F %T') $*"; }

step setup   # simulator env + LIBERO-10 raw data (for the smoke replay); LIBERO-90 raw data is not needed
bash scripts/vla/colab_libero_setup.sh /content/vla_setup libero_10 > "$L/setup.log" 2>&1
grep -q "SMOKE.*success=True" "$L/setup.log" || { echo "setup or smoke replay failed, see $L/setup.log"; exit 1; }
PY=/content/libero_env/bin/python

for S in libero_90 libero_10; do
  step "features $S"
  if [ ! -f "$D/features/$S.h5" ]; then
    if [ -f "$ROOT/features/$S.h5" ]; then cp "$ROOT/features/$S.h5" "$ROOT/features/${S}_stats.json" "$D/features/"
    else $PY -m vla_icl.data --raw_dir /content/libero_data --suite $S --root "$D" --device cuda > "$L/features_$S.log" 2>&1 \
         && cp "$D/features/$S"* "$ROOT/features/" || exit 1
    fi
  fi
done

STEPS=${STEPS:-20000}
train() {  # train NAME MECH [extra args]; resumes from ROOT/runs/NAME/last.pt
  local name=$1 mech=$2; shift 2
  [ -f "$ROOT/runs/$name/done" ] && return 0
  step "train $name"
  $PY -m vla_icl.train --mechanism $mech --data-root "$D" --out "$ROOT/runs/$name" --seed 0 \
      --holdout-demos 2 --k 5 --ctx-steps 16 --steps $STEPS --warmup 1000 --batch-size 64 --num-workers 4 \
      --device cuda "$@" >> "$L/train_$name.log" 2>&1 && touch "$ROOT/runs/$name/done"
}

train none_s0 none
train interleaved_s0 interleaved
# Adherence margin: 1% of BC's best validation loss (registered in the analysis plan)
M=$($PY -c "import torch;c=torch.load('$ROOT/runs/none_s0/best.pt',map_location='cpu',weights_only=False);print(round(0.01*float(c['best_val']),5))")
echo "adherence margin $M" | tee "$L/adherence_margin.txt"
ADH="--adherence-lambda 0.1 --adherence-margin $M"

# Two lanes share the L4 (the model is small; one run alone leaves the GPU mostly idle)
( train xattn_s0 xattn; train interleaved_adh_s0 interleaved $ADH; train compressed_adh_s0 compressed $ADH ) &
( train compressed_s0 compressed; train xattn_adh_s0 xattn $ADH ) &
wait
step STAGE0_DONE
