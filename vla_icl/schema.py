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

# Registered protocol (docs/vla_analysis_plan.md, "Split"): held-out LIBERO-90 tasks. Indices are task_index within
# libero_90 (= position in data.LIBERO_TASK_MAP["libero_90"] = LIBERO benchmark task id). Derived once by
# data.derive_libero90_split(): scenes in task-map order, one numpy.random.default_rng(0) permutation per scene;
# the first task of each scene is a test task, the second (scenes with >= 5 tasks) a validation task.
SPLIT_SUITE = "libero_90"
TEST_TASKS = (3, 10, 14, 21, 25, 30, 34, 36, 38, 44, 46, 51, 56, 62, 67, 70, 74, 79, 85, 87)   # one per scene
VAL_TASKS = (2, 7, 13, 22, 31, 45, 50, 57, 60, 81)                                              # K10 K1 K2 K4 K5 K9 LR2 LR3 LR4 S3
TRAIN_TASKS = tuple(i for i in range(90) if i not in TEST_TASKS and i not in VAL_TASKS)       # the other 60
# Counterfactual-demo test (plan section of that name): test task A -> scene-mate training task B whose demos are
# shown instead of A's. Derived by data.derive_counterfactual_map(): one numpy.random.default_rng(0), test tasks in
# increasing order, B drawn uniformly from the training tasks of A's scene (sorted).
COUNTERFACTUAL_TASKS = {3: 5, 10: 8, 14: 15, 21: 18, 25: 24, 30: 28, 34: 33, 36: 35, 38: 39, 44: 40,
                        46: 47, 51: 54, 56: 58, 62: 64, 67: 66, 70: 71, 74: 76, 79: 80, 85: 83, 87: 88}
# Seen-task sanity check (Amendment 1): one training task in the scene of each validation task (10 distinct scenes).
# Derived by data.derive_seen_tasks(): one default_rng(0), validation tasks in increasing order, a training task
# drawn uniformly from that scene's training tasks (sorted). Same draw rule as above, so most coincide with B tasks.
SEEN_TASKS = (5, 8, 15, 24, 28, 40, 52, 55, 61, 84)
POOL_DEMOS = range(20)        # test/val tasks: demos that may be retrieved
OFFLINE_DEMOS = range(20, 50) # test/val tasks: never shown to the policy; queries for the offline-loss check only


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
