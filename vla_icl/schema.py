"""Shared data contract for every vla_icl module. Change only with the epic owner's agreement.

Cached demo store (written by vla_icl/data.py, read by everything else): one HDF5 file per suite,
  {root}/features/{suite}.h5
  /meta attrs: suite (str), encoder (str, e.g. "dinov2_vits14"), feat_dim (int), image_size (int)
  /demos/{task_name}/demo_{i}/
      feats    float16 [T, N_VIEWS, feat_dim]   frozen encoder, pooled per view (agentview, wrist)
      proprio  float32 [T, PROPRIO_DIM]         ee_pos(3) ee_ori(3) gripper_states(2)
      actions  float32 [T, ACTION_DIM]          raw LIBERO actions in [-1, 1]
      attrs:   task_name, language, suite, task_index (int, within suite), demo_index (int)
Alignment: LIBERO's create_dataset.py replays actions and records obs after each step, so obs[t] may lag actions[t]
by one 20 Hz step (first 5 sim steps dropped). Check with `python -m vla_icl.rollout --replay-demo` before training.
"""
from dataclasses import dataclass
import numpy as np

N_VIEWS = 2            # agentview_rgb, eye_in_hand_rgb
PROPRIO_DIM = 8
ACTION_DIM = 7
CHUNK = 8              # action-chunk length predicted per step (open-loop for CHUNK steps, or temporal ensembling)
IMAGE_SIZE = 224

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}

# Primary protocol (Option A, decision logged in docs/autonomous_decisions.md): train on libero_90, test on held-out libero_10.
# Secondary check (Option B, RA-VLA style): train on three of spatial/object/goal/10, test on the fourth.
TRAIN_SUITES_A = ("libero_90",)
TEST_SUITES_A = ("libero_10",)


@dataclass
class Demo:
    """One demonstration in memory. Arrays as in the HDF5 layout above."""
    suite: str
    task_name: str
    language: str
    task_index: int
    demo_index: int
    feats: np.ndarray      # [T, N_VIEWS, D] float16
    proprio: np.ndarray    # [T, PROPRIO_DIM] float32
    actions: np.ndarray    # [T, ACTION_DIM] float32

    @property
    def key(self) -> str:
        return f"{self.suite}/{self.task_name}/demo_{self.demo_index}"


@dataclass
class Context:
    """What a policy is given at test time: up to k retrieved demos (or chunks of demos) plus their source keys."""
    demos: list            # list[Demo] (a retriever may pass sub-trajectory slices as Demo objects)
    keys: list             # list[str]


# Policy interface every mechanism implements (vla_icl/policy.py):
#   policy.reset(context: Context, language: str) -> None   # called once per episode
#   policy.act(feats [N_VIEWS, D] np.float16, proprio [PROPRIO_DIM]) -> actions [CHUNK, ACTION_DIM] np.float32
# Retriever interface (vla_icl/retrievers.py):
#   retriever.retrieve(query_feats [N_VIEWS,D], query_proprio [PROPRIO_DIM], language: str,
#                      pool: list[Demo], k: int, exclude=()) -> Context
