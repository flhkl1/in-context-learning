# vla_icl runbook (Colab, one L4)

Order: feature store -> train policies -> utility labels -> loss-trained retriever -> rollouts -> analysis.
The split (schema.py, docs/vla_analysis_plan.md): train on 60 LIBERO-90 tasks, validate on 10, test on 20.
Demos 0-19 of validation/test tasks can be retrieved; demos 20-49 are only label/offline-loss queries.
Every step can be rerun after a disconnect: it skips or resumes finished work.

```bash
# 0. Simulator + official datasets (LIBERO-90 and LIBERO-10) into /content/libero_data
bash scripts/vla/colab_libero_setup.sh /content/drive/MyDrive/vla libero_90 libero_10
PY=/content/libero_env/bin/python
export PYTHONPATH=/content/LIBERO:$PWD MUJOCO_GL=egl MPLBACKEND=Agg
ROOT=/content/drive/MyDrive/vla          # features/, runs/, labels/, results/ live here

# 1. Feature store: frozen DINOv2 features of every demo -> $ROOT/features/{suite}.h5
$PY -m vla_icl.data --raw_dir /content/libero_data --suite libero_90 --root $ROOT --device cuda
$PY -m vla_icl.data --raw_dir /content/libero_data --suite libero_10 --root $ROOT --device cuda

# 2. Train each mechanism (training tasks only; demos 48-49 of each held out for validation/labels).
#    Normalisation stats are computed from the training demos and saved in the checkpoint.
for MECH in none interleaved xattn compressed; do
  $PY -m vla_icl.train --mechanism $MECH --data-root $ROOT --out $ROOT/runs/${MECH}_s0 --seed 0 \
      --holdout-demos 2 --k 5 --ctx-steps 16 --steps 100000 --batch-size 64
done
#    adherence twins: add --adherence-lambda 0.1 --adherence-margin <1% of BC val loss>, --out $ROOT/runs/${MECH}_adh_s0

# 3. Utility labels: queries = demos 20-49 of the validation tasks, candidates from the library minus test tasks.
#    Keep --M <= the policy's k_max (8 by default): larger subsets are truncated.
$PY -m vla_icl.retrievers label --ckpt $ROOT/runs/interleaved_s0/best.pt --data-root $ROOT \
    --out $ROOT/labels/interleaved_s0.jsonl --queries val --M 8 --n-similar 4 --R 64 --device cuda

# 4. Loss-trained retrievers (Banzhaf labels: --field u; single-demo gain: --field gain)
$PY -m vla_icl.retrievers train --labels $ROOT/labels/interleaved_s0.jsonl --data-root $ROOT \
    --out $ROOT/runs/retriever_banzhaf_s0.pt --field u --n-similar 4 --epochs 100
$PY -m vla_icl.retrievers train --labels $ROOT/labels/interleaved_s0.jsonl --data-root $ROOT \
    --out $ROOT/runs/retriever_gain_s0.pt --field gain --n-similar 4 --epochs 100

# 5. Rollouts. Defaults: suite libero_90, the 20 test tasks, pool = retrieval library from the store.
#    Pilot: --task-ids 2 7 13 22 31 45 50 57 60 81 --episodes 10 --init-start 0. Test: --episodes 25 --init-start 10.
POOL=$ROOT/features/libero_90.h5
$PY -m vla_icl.rollout --policy ckpt --ckpt $ROOT/runs/none_s0/best.pt --retriever none --k 0 \
    --pool $POOL --episodes 25 --init-start 10 --out $ROOT/results/rollouts.jsonl
for R in similarity random oracle $ROOT/runs/retriever_banzhaf_s0.pt $ROOT/runs/retriever_gain_s0.pt; do
  $PY -m vla_icl.rollout --policy ckpt --ckpt $ROOT/runs/interleaved_s0/best.pt --retriever $R --k 3 \
      --pool $POOL --episodes 25 --init-start 10 --out $ROOT/results/rollouts.jsonl
done
$PY -m vla_icl.rollout --policy knn --retriever similarity --k 3 --pool $POOL --episodes 25 --init-start 10 \
    --out $ROOT/results/rollouts.jsonl
#    REGENT/RICL blend: the checkpoint's chunk mixed with the nearest context step's chunk, weight exp(-10 d)
#    (d = agentview DINOv2 distance scaled by the context's own nearest-state distances; vla_icl/knn.py).
$PY -m vla_icl.rollout --policy blend --ckpt $ROOT/runs/interleaved_s0/best.pt --blend-lambda 10 \
    --retriever similarity --k 3 --pool $POOL --episodes 25 --init-start 10 --out $ROOT/results/rollouts.jsonl
#    Each row names its arm as analysis.py does: arm = bc | knn | blend | interleaved | xattn | perceiver
#    (+ "_adh" when the checkpoint was trained with --adherence-lambda > 0), retriever = none | random | dino |
#    oracle | loss_banzhaf | loss_single, condition = matched. Older rows with class names are mapped on load.
#    LIBERO-10 readout: --suite libero_10 --pool $ROOT/features/libero_10.h5 --pool-all-demos (all 10 tasks)
```

Stage scripts (docs/vla_analysis_plan.md, "Staged plan"), each resumable, run from the repository root:
- `bash scripts/vla/colab_stage0.sh`: simulator, feature store, seed-0 training of BC and the six context checkpoints.
- `bash scripts/vla/colab_stage1.sh`: seen-task check (interleaved_s0, oracle demos, schema.SEEN_TASKS x 5; stops
  below 50% unless FORCE=1), offline validation losses, the pilot on the 10 validation tasks x init states 0-9
  (appended to `$ROOT/results/pilot_val.jsonl`), then `python -m vla_icl.analysis pilot ...`, which prints success
  per arm x retriever, the floor and seen-task gates, the selected arm and the carried arms. About 3 h on one L4.
  N_ENVS (default 10) sets the parallel env processes per task; SEED defaults to the existing pilot rows' env seed.

```bash
# Offline action loss on demos 20-49 (never retrievable) with each retriever's k=3 context; one row per demo
$PY -m vla_icl.offline --ckpt $ROOT/runs/none_s0/best.pt $ROOT/runs/interleaved_s0/best.pt \
    --retriever none dino oracle --data-root /content/vla_data --tasks val --out $ROOT/results/offline_val.jsonl
# Counterfactual test (stage 4): test task A's env, 3 demos of its scene-mate training task B
# (schema.COUNTERFACTUAL_TASKS, drawn with default_rng(0)); rows get condition=counterfactual and follow =
# whether B's goal predicates held at some step (null if they name objects not in A's scene)
$PY -m vla_icl.rollout --policy ckpt --ckpt $CKPT --retriever oracle --k 3 --condition counterfactual \
    --pool $POOL --episodes 10 --init-start 10 --out $ROOT/results/rollouts.jsonl
```

Smoke check of the whole chain on CPU without data: `python -m pytest -q tests/vla/test_end_to_end.py`.
