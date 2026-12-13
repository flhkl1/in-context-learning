#!/bin/bash
# One learner seed of the visible-skill pipeline, end to end, on one GPU (docs/analysis_plan_v2.md).
# Same data and settings as learner seed 0 (runs/local/visible); only the learner seed changes.
# Every step skips if its output exists, so rerunning resumes after a disconnect.
#   bash paper/colab_seed.sh 1                 # outputs under the repository (data/, runs/)
#   bash paper/colab_seed.sh 1 /content/drive/MyDrive/somewhere   # outputs elsewhere, e.g. on Colab's Drive
# Another base model: MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b bash paper/colab_seed.sh 0
set -x
cd "$(dirname "$0")/.."   # the repository root: the scripts/ paths below are relative to it
SEED=${1:?learner seed}
ROOT=${2:-$(pwd)}
DATA=${DATA:-$ROOT/data/visible_steps}
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B}
NAME=${NAME:-learner$SEED}
RUN=${RUN:-$ROOT/runs/visible_$NAME}
OUT=$RUN/matched
BS=${BS:-16}   # T4 (15 GB); 16 avoided the OOM seen on Nov 24
mkdir -p "$OUT"
step() { echo "=== $(date '+%H:%M:%S') $*"; }

# Colab's preinstalled torchao breaks the peft import; nothing here uses it, so remove it only in that case.
python -c "import peft" 2>/dev/null || pip uninstall -y -q torchao 2>/dev/null || true
python -c "import peft" || { echo "peft import failed"; exit 1; }

step data
[ -f "$DATA/test.jsonl" ] || python scripts/make_data.py --out "$DATA" --mode named --steps --skills visible --seed 0

step learner, seed $SEED, same settings as seed 0
[ -f "$RUN/learner/curve.json" ] || python scripts/train_learner.py --model "$MODEL" --data "$DATA/learner.jsonl" \
    --val_data "$DATA/val.jsonl" --out "$RUN/learner" --steps 2500 --batch 2 --grad_accum 4 --lr 2e-4 \
    --val_every 250 --val_oracle --seed $SEED

step sanity gate on val
[ -f "$RUN/results_val_sanity/summary.json" ] || python scripts/evaluate.py --model "$MODEL" --data_dir "$DATA" --run "$RUN" \
    --split val --retrievers none random oracle --k n 3 --limit 300 --batch_size $BS --out "$RUN/results_val_sanity"
python - "$RUN" <<'EOF' || { echo "learner failed the sanity gate; stopping"; exit 1; }
import json, sys
s = json.load(open(f"{sys.argv[1]}/results_val_sanity/summary.json"))["summary"]
none, oracle, ceiling = s["none@k=0"]["all"]["acc"], s["oracle@k=n"]["all"]["acc"], s["none@k=0"]["all"]["ceiling"]
print(f"gate: none {none:.3f} (ceiling {ceiling:.3f}), oracle@k=n {oracle:.3f}")
sys.exit(0 if none >= 0.5 * ceiling and oracle >= none + 0.10 else 1)
EOF

step labels: R=128, 600 retriever + 300 val queries, with single-memory gain
# Skip only when both label files are complete: the .meta.json files are written when labeling starts, so after a
# disconnect they exist while the labels are partial (label_utility.py resumes from the saved lines).
nlines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
[ "$(nlines "$RUN/labels_retriever.jsonl")" -ge 600 ] && [ "$(nlines "$RUN/labels_val.jsonl")" -ge 300 ] || python scripts/label_utility.py --model "$MODEL" \
    --data_dir "$DATA" --run "$RUN" --splits val retriever --limit 600 --R 128 --single_gain --batch_size $BS --seed 0

# tau by the registered rule: median within-pool std of validation scores, fixed before any test run.
TAUS=$(python - "$RUN" <<'EOF'
import json, sys, numpy as np
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/labels_val.jsonl")]
print(f"{np.median([np.std(r['u']) for r in rows]):.4f} {np.median([np.std(r['gain']) for r in rows]):.4f}")
EOF
)
read TAU_U TAU_S <<< "$TAUS"
echo "tau utility $TAU_U single $TAU_S" | tee "$RUN/tau.txt"
tau() { case $1 in utility) echo $TAU_U;; single) echo $TAU_S;; *) echo 0.1;; esac; }

step matched retrievers, retriever seeds 0-2
for RS in 0 1 2; do
  for T in utility single relevant needed; do
    [ -f "$OUT/retriever_${T}_s$RS.pt" ] || python scripts/train_retriever.py --model "$MODEL" --data_dir "$DATA" --run "$RUN" \
        --target $T --matched --features learner --tau $(tau $T) --seed $RS --out "$OUT/retriever_${T}_s$RS.pt"
  done
done

step test: all 1,000 queries; primary k=n for every retriever seed first, then k=3,5, then k=1,2,4
for KS in "n" "3 5" "1 2 4"; do
  TAG=${KS// /}
  [ -f "$OUT/results_k${TAG}_sanity/summary.json" ] || python scripts/evaluate.py --model "$MODEL" --data_dir "$DATA" --run "$RUN" \
      --split test --seed 0 --k $KS --batch_size $BS --retrievers none similarity oracle --out "$OUT/results_k${TAG}_sanity"
  for RS in 0 1 2; do
    [ -f "$OUT/results_k${TAG}_s$RS/summary.json" ] || python scripts/evaluate.py --model "$MODEL" --data_dir "$DATA" --run "$RUN" \
        --split test --seed 0 --k $KS --batch_size $BS \
        --ckpt utility=$OUT/retriever_utility_s$RS.pt --ckpt single=$OUT/retriever_single_s$RS.pt \
        --ckpt relevant=$OUT/retriever_relevant_s$RS.pt --ckpt needed=$OUT/retriever_needed_s$RS.pt \
        --retrievers utility single relevant needed --out "$OUT/results_k${TAG}_s$RS"
  done
  tar czf "$RUN/../results_${NAME}_k${TAG}.tgz" -C "$RUN" learner/curve.json tau.txt results_val_sanity \
      $(cd "$RUN" && ls -d matched/results_k${TAG}_* matched/*_curve.json)
done

step done
echo SEED_DONE
