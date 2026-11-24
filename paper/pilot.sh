#!/bin/bash
# Base-learner pilot reported in Section 5.4 of the draft: the full labeling and retrieval
# pipeline with the frozen base model (no LoRA fine-tuning), at reduced scale.
# Runs on one Apple M5 (MPS, bf16) in about an hour; on a CUDA GPU it is faster.
#   bash paper/pilot.sh && python paper/plot_pilot.py runs/pilot data_pilot
set -ex
D=${D:-data_pilot}
R=${R:-runs/pilot}
mkdir -p "$R"
python scripts/make_data.py --out "$D" --n_learner 6000 --n_retriever 400 --n_val 150 --n_test 300 --n_stress 100
python scripts/label_utility.py --data_dir "$D" --run "$R" --adapter none --splits val retriever \
    --limit 160 --R 64 --single_gain --batch_size 32
python scripts/signal_recovery.py --data_dir "$D" --run "$R" --split retriever --k 3
python scripts/signal_recovery.py --data_dir "$D" --run "$R" --split val --k 3
for T in needed relevant utility; do
  python scripts/train_retriever.py --data_dir "$D" --run "$R" --target $T --features base --adapter none --epochs 100
done
python scripts/evaluate.py --data_dir "$D" --run "$R" --adapter none --split test --limit 150 --k n 3 \
    --retrievers none random bm25 similarity oracle learned gt
# Temperature check: pilot utilities differ by ~0.02 nats/token, so tau=0.1 gives near-uniform
# targets. tau=0.01 was fixed from that scale before looking at test results.
mkdir -p "$R/tau"
for TAU in 0.03 0.01 0.003; do
  python scripts/train_retriever.py --data_dir "$D" --run "$R" --target utility --features base --adapter none \
      --tau $TAU --out "$R/tau/retriever_utility_tau$TAU.pt"
done
python scripts/evaluate.py --data_dir "$D" --run "$R" --adapter none --split test --limit 150 --k n 3 \
    --retrievers learned gt --learned "$R/tau/retriever_utility_tau0.01.pt" --gt "$R/retriever_needed.pt" \
    --out "$R/results_test_extra"
