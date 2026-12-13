#!/bin/bash
# Stage 1 of docs/vla_analysis_plan.md on one Colab L4: the pilot on the 10 validation tasks, the seen-task sanity
# check (Amendment 1), offline validation losses, and the registered pilot decisions.
#   bash scripts/vla/colab_stage1.sh [ROOT]      (run from the repository root, after colab_stage0.sh)
#
# Steps, in order (each resumes: rollouts skip episodes already in their JSONL, offline rows skip finished demos):
#   1. seen-task check: interleaved_s0, oracle demos k=3, schema.SEEN_TASKS (one training task in each validation
#      task's scene) x init states 0-4 -> ROOT/results/pilot_seen.jsonl. The plan stops everything if it is below
#      50%; this script stops there too unless FORCE=1.
#   2. offline losses: the 7 checkpoints x {none, dino, oracle} context on demos 20-49 of the validation tasks
#      -> ROOT/results/offline_val.jsonl
#   3. pilot on schema.VAL_TASKS x init states 0-9 -> ROOT/results/pilot_val.jsonl (appended): BC (k=0); kNN copy
#      with dino and oracle (rows from the earlier session are recognised and skipped); the RICL blend over
#      interleaved_s0 with dino and oracle; each of the 6 trained context checkpoints with dino and oracle, k=3.
#   4. summary (vla_icl.analysis pilot): success per arm x retriever, floor gate, seen-task gate, selection and
#      carry rule -> ROOT/results/pilot_summary.json and ROOT/logs/stage1_summary.txt
#
# Speed: rollout.py runs one vector env per task with --n-envs worker processes; a finished slot takes the next
# episode, and encoder and policy calls are batched over slots. With 10 episodes per task, --n-envs 10 runs a
# task's episodes all at once (more slots than episodes are never created). Tasks and arms run one after another.
#
# Time estimate (one L4): ~1,500 new pilot episodes (15 arm x retriever runs x 100, minus the 200 kNN rows already
# on Drive) + 50 seen-task episodes = ~160 waves of up to 10 parallel episodes. Earlier rows took ~45 s wall per
# episode (one slot's own time), so ~45-60 s per wave: ~2-2.7 h, plus ~1 min per run to load the store and the
# encoder, plus ~10 min of offline losses. About 3 h in all; up to ~4 h if 10 env processes saturate the CPUs.
set -x
ROOT=${1:-/content/drive/MyDrive/icl-retrieval-vla}
D=/content/vla_data                       # fast local copy of the feature store (written by stage 0)
RES=$ROOT/results; L=$ROOT/logs
mkdir -p "$RES" "$L" "$D/features"
export MPLBACKEND=Agg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=/content/LIBERO:$PWD
PY=/content/libero_env/bin/python
step() { echo "=== $(date -u '+%F %T') $*"; }

if [ ! -x "$PY" ]; then       # a fresh runtime: simulator first (same as stage 0)
  step setup
  bash scripts/vla/colab_libero_setup.sh /content/vla_setup libero_10 > "$L/setup_stage1.log" 2>&1
  grep -q "SMOKE.*success=True" "$L/setup_stage1.log" || { echo "setup failed, see $L/setup_stage1.log"; exit 1; }
fi
[ -f "$D/features/libero_90.h5" ] || cp "$ROOT/features/libero_90.h5" "$ROOT/features/libero_90_stats.json" "$D/features/" || exit 1
POOL=$D/features/libero_90.h5

N_ENVS=${N_ENVS:-10}
VAL=$($PY -c "from vla_icl.schema import VAL_TASKS; print(*VAL_TASKS)")
SEEN=$($PY -c "from vla_icl.schema import SEEN_TASKS; print(*SEEN_TASKS)")
# Env seed: the one the existing pilot rows used, so every arm runs the same episodes and those rows are resumed
# (the rollout resume key includes it). 0 if there are no rows yet.
SEED=${SEED:-$($PY - "$RES/pilot_val.jsonl" <<'EOF'
import json, os, sys
seeds = set()
if os.path.exists(sys.argv[1]):
    for line in open(sys.argv[1]):
        try:
            seeds.add(json.loads(line)["seed"])
        except Exception:
            pass
print(seeds.pop() if len(seeds) == 1 else 0)
EOF
)}
echo "env seed $SEED, n_envs $N_ENVS" | tee "$L/stage1_settings.txt"

RUNS="none_s0 interleaved_s0 xattn_s0 compressed_s0 interleaved_adh_s0 xattn_adh_s0 compressed_adh_s0"
for R in $RUNS; do
  [ -f "$ROOT/runs/$R/done" ] && [ -f "$ROOT/runs/$R/best.pt" ] || { echo "stage 0 not finished: $R"; exit 1; }
done
ck() { echo "$ROOT/runs/$1/best.pt"; }

roll() {  # roll LOGNAME OUT TASKS EPISODES [rollout args]
  local name=$1 out=$2 tasks=$3 eps=$4; shift 4
  step "rollout $name"
  $PY -m vla_icl.rollout --pool "$POOL" --task-ids $tasks --episodes $eps --init-start 0 --seed $SEED \
      --n-envs $N_ENVS --device cuda --out "$out" "$@" >> "$L/stage1_$name.log" 2>&1 \
      || echo "rollout $name failed, see $L/stage1_$name.log"
}

# 1. seen-task sanity check (registered gate: >= 50%)
roll seen_interleaved_oracle "$RES/pilot_seen.jsonl" "$SEEN" 5 --policy ckpt --ckpt "$(ck interleaved_s0)" --retriever oracle --k 3
SEEN_OK=$($PY - "$RES/pilot_seen.jsonl" <<'EOF'
import json, sys
from vla_icl.analysis import pilot_summary
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
f = pilot_summary([], rows)["floor_gate"]
print(f"seen-task check: {f['seen_rate']} ({f['seen_counts']})", file=sys.stderr)
print(int(f["seen_ok"]))
EOF
)
if [ "$SEEN_OK" != 1 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "seen-task check below 50%: the plan stops here until the pipeline is fixed (FORCE=1 to go on)"; exit 2
fi

# 2. offline validation losses (cheap; the selection tie-break uses them)
step offline
CKPTS=""; for R in $RUNS; do CKPTS="$CKPTS $(ck $R)"; done
$PY -m vla_icl.offline --ckpt $CKPTS --retriever none dino oracle --data-root "$D" --tasks val --k 3 \
    --out "$RES/offline_val.jsonl" --device cuda >> "$L/stage1_offline.log" 2>&1 || echo "offline losses failed"

# 3. pilot on the validation tasks
P=$RES/pilot_val.jsonl
roll bc "$P" "$VAL" 10 --policy ckpt --ckpt "$(ck none_s0)" --retriever none --k 0
for RET in similarity oracle; do
  roll knn_$RET "$P" "$VAL" 10 --policy knn --retriever $RET --k 3
  roll blend_$RET "$P" "$VAL" 10 --policy blend --ckpt "$(ck interleaved_s0)" --blend-lambda 10 --retriever $RET --k 3
  for R in interleaved_s0 xattn_s0 compressed_s0 interleaved_adh_s0 xattn_adh_s0 compressed_adh_s0; do
    roll ${R}_$RET "$P" "$VAL" 10 --policy ckpt --ckpt "$(ck $R)" --retriever $RET --k 3
  done
done

# 4. registered pilot decisions
step summary
$PY -m vla_icl.analysis pilot --val "$P" --seen "$RES/pilot_seen.jsonl" --offline "$RES/offline_val.jsonl" --k 3 \
    --out "$RES/pilot_summary.json" | tee "$L/stage1_summary.txt"
step STAGE1_DONE
