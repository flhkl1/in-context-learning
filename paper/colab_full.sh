#!/bin/bash
# Full fine-tuned pipeline for the draft (named mode, step-by-step targets, seed 0, no hinge),
# one Colab GPU. The pipeline stops after the sanity check unless the learner both gets near the
# no-memory ceiling without memories and gains from oracle memories (FORCE=1 overrides).
# Every step is skipped if its output exists, so rerunning resumes after a disconnect.
#   bash paper/colab_full.sh /content/drive/MyDrive/icl-retrieval-draft
set -x
ROOT=${1:-/content/drive/MyDrive/icl-retrieval-draft}
DATA=${DATA:-$ROOT/data_named_steps}
RUN=${RUN:-$ROOT/runs/named_steps_seed0}
N_LABEL=${N_LABEL:-600}      # retriever-split queries to label (val is 300)
TEST_LIMIT=${TEST_LIMIT:-500} # test queries to evaluate (stress uses 200)
BS=${BS:-32}
mkdir -p "$RUN"
step() { echo "=== $(date '+%H:%M:%S') $*"; }

# Colab preinstalls torchao 0.10, which peft rejects on import. Nothing here uses torchao.
pip uninstall -y -q torchao 2>/dev/null || true
python -c "import peft" || { echo "peft import failed"; exit 1; }

step data
[ -f "$DATA/test.jsonl" ] || python scripts/make_data.py --out "$DATA" --mode named --steps

step learner
[ -f "$RUN/learner/curve.json" ] || python scripts/train_learner.py --data "$DATA/learner.jsonl" \
    --val_data "$DATA/val.jsonl" --out "$RUN/learner" --seed 0

step sanity: none / random / oracle on val
[ -f "$RUN/results_val_sanity/summary.json" ] || python scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
    --split val --retrievers none random oracle --k n 3 --limit 300 --out "$RUN/results_val_sanity"
# Gate: none@k=0 at least half the no-memory ceiling, and oracle@k=n at least 0.10 above none.
python - "$RUN" <<'EOF' || [ "${FORCE:-0}" = 1 ] || { echo "learner failed the sanity gate; stopping"; exit 1; }
import json, sys
s = json.load(open(f"{sys.argv[1]}/results_val_sanity/summary.json"))["summary"]
none, oracle, ceiling = s["none@k=0"]["all"]["acc"], s["oracle@k=n"]["all"]["acc"], s["none@k=0"]["all"]["ceiling"]
print(f"gate: none {none:.3f} (ceiling {ceiling:.3f}), oracle@k=n {oracle:.3f}")
sys.exit(0 if none >= 0.5 * ceiling and oracle >= none + 0.10 else 1)
EOF

step feature gate
for F in learner cross; do
  [ -f "$RUN/gate_$F/retriever_needed_curve.json" ] || python scripts/train_retriever.py --data_dir "$DATA" \
      --run "$RUN" --target needed --features $F --out "$RUN/gate_$F/retriever_needed.pt"
done
# Features with the largest drop when queries are swapped (validation only).
FEAT=$(python - "$RUN" <<'EOF'
import json, sys
best = max(("learner", "cross"), key=lambda f: (lambda g: g["val_hit"] - g["val_hit_swapped_query"])(
    json.load(open(f"{sys.argv[1]}/gate_{f}/retriever_needed_curve.json"))["gate"]))
print(best)
EOF
)
echo "features: $FEAT" | tee "$RUN/features.txt"

step utility labels: R=128, $N_LABEL retriever + 300 val queries
python scripts/label_utility.py --data_dir "$DATA" --run "$RUN" --splits val retriever --limit $N_LABEL \
    --R 128 --single_gain --batch_size $BS --seed 0

step label stability
[ -f "$RUN/labels_seed1_retriever.jsonl" ] || python scripts/label_utility.py --data_dir "$DATA" --run "$RUN" \
    --splits retriever --limit 50 --R 128 --batch_size $BS --seed 1 --name labels_seed1
python scripts/label_stability.py "$RUN/labels_retriever.jsonl" "$RUN/labels_seed1_retriever.jsonl" \
    | tee "$RUN/label_stability.txt"

# tau from the utilities' own scale (median within-pool std on validation), fixed before any test run.
TAU=$(python - "$RUN" <<'EOF'
import json, sys, numpy as np
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/labels_val.jsonl")]
print(f"{float(np.median([np.std(r['u']) for r in rows])):.4f}")
EOF
)
echo "tau: $TAU" | tee "$RUN/tau.txt"

step retrievers
for T in utility relevant needed; do
  [ -f "$RUN/retriever_${T}_curve.json" ] || python scripts/train_retriever.py --data_dir "$DATA" --run "$RUN" \
      --target $T --features $FEAT --tau $TAU --seed 0
done

step H1 signal recovery
python scripts/signal_recovery.py --data_dir "$DATA" --run "$RUN" --split retriever --k 3 | tee "$RUN/signal_recovery.txt"

step test
[ -f "$RUN/results_test/summary.json" ] || python scripts/evaluate.py --data_dir "$DATA" --run "$RUN" --split test --seed 0 \
    --limit $TEST_LIMIT --k n 3 --batch_size $BS
[ -f "$RUN/results_test_needed/summary.json" ] || python scripts/evaluate.py --data_dir "$DATA" --run "$RUN" \
    --split test --retrievers gt --gt "$RUN/retriever_needed.pt" --seed 0 --out "$RUN/results_test_needed" \
    --limit $TEST_LIMIT --k n 3 --batch_size $BS
[ -f "$RUN/results_stress/summary.json" ] || python scripts/evaluate.py --data_dir "$DATA" --run "$RUN" --split stress --seed 0 \
    --limit 200 --k n 3 --batch_size $BS
step done
echo ALL_DONE
