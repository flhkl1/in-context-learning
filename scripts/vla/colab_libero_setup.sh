#!/bin/bash
# M0a (bead vla-1ou.1): LIBERO simulator + official datasets on a Colab GPU runtime, then a smoke rollout.
#   bash colab_libero_setup.sh OUT [SUITES]
# OUT: where logs, the smoke video and the download log go (e.g. /content/vla). Datasets go to /content/libero_data
# (runtime disk; ~13-30 GB per suite set). SUITES default: libero_spatial libero_object libero_goal libero_10.
# Every step skips if done, so rerunning resumes. Only official sources: github.com/Lifelong-Robot-Learning/LIBERO
# (MIT) and huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets (CC-BY-4.0).
set -x
OUT=${1:?output dir}; shift
SUITES=${*:-libero_spatial libero_object libero_goal libero_10}
DATA=/content/libero_data
ENV=/content/libero_env
mkdir -p "$OUT" "$DATA"
export MPLBACKEND=Agg MUJOCO_GL=egl PYOPENGL_PLATFORM=egl

# 1. Python 3.10 env with uv (Colab's 3.12 is newer than robosuite 1.4 supports)
command -v uv || pip install -q uv
[ -x "$ENV/bin/python" ] || uv venv -p 3.10 "$ENV"
PY=$ENV/bin/python
[ -d /content/LIBERO ] || git clone -q https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
(cd /content/LIBERO && git log --oneline -1) | tee "$OUT/libero_commit.txt"
$PY -c "import libero, robosuite, mujoco" 2>/dev/null || {
  uv pip install -p "$PY" -q "robosuite==1.4.1" "mujoco==3.2.3" "bddl==1.0.1" "easydict" "gym==0.25.2" \
      "h5py" "imageio[ffmpeg]" "numpy<2" "cloudpickle" "hydra-core" "einops" "transformers" "thop" "future" \
      "torch" "torchvision" "huggingface_hub" "opencv-python-headless" "matplotlib"
  uv pip install -p "$PY" -q -e /content/LIBERO --no-deps
}

# 2. LIBERO asks for paths on first import; write its config so it never prompts
mkdir -p ~/.libero
cat > ~/.libero/config.yaml <<EOF
benchmark_root: /content/LIBERO/libero/libero
bddl_files: /content/LIBERO/libero/libero/bddl_files
init_states: /content/LIBERO/libero/libero/init_files
datasets: $DATA
assets: /content/LIBERO/libero/libero/assets
EOF

# 3. Official datasets, one suite at a time; log file, source and size
for S in $SUITES; do
  [ -f "$DATA/$S.done" ] && continue
  $PY - "$S" "$DATA" <<'EOF' && touch "$DATA/$S.done"
import sys
from huggingface_hub import snapshot_download
suite, root = sys.argv[1], sys.argv[2]
snapshot_download("yifengzhu-hf/LIBERO-datasets", repo_type="dataset", allow_patterns=[f"{suite}/*"], local_dir=root)
EOF
  echo "$(date -u +%FT%TZ) huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/$S $(du -sh $DATA/$S | cut -f1) $(ls $DATA/$S | wc -l) files" \
      | tee -a "$OUT/downloads.log"
done

# 4. Smoke rollout: first task of the first suite, its first demo's actions replayed, video saved
PYTHONPATH=/content/LIBERO $PY - "$OUT" "$DATA" $SUITES <<'EOF'
import sys, os, h5py, imageio, numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
out, data, suite = sys.argv[1], sys.argv[2], sys.argv[3]
task = benchmark.get_benchmark_dict()[suite]().get_task(0)
env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                         camera_heights=128, camera_widths=128)
env.seed(0)
f = os.path.join(data, suite, task.name + "_demo.hdf5")
with h5py.File(f) as h:
    demo = h["data/demo_0"]
    acts, init = demo["actions"][()], demo["states"][0]
env.reset(); obs = env.set_init_state(init)
frames, done = [], False
for a in acts:
    obs, r, done, _ = env.step(a)
    frames.append(obs["agentview_image"][::-1])
    if done: break
imageio.mimsave(os.path.join(out, "smoke_replay.mp4"), frames, fps=20)
print(f"SMOKE task={task.name} steps={len(frames)} success={done} obs_keys={sorted(obs)[:6]}...")
env.close()
EOF
echo M0A_DONE
