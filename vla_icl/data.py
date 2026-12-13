"""Data for vla_icl: build the cached feature store from raw LIBERO, load it, and sample ICL training batches.

Layout of the store is fixed by vla_icl/schema.py. Facts about the raw LIBERO files, checked against
github.com/Lifelong-Robot-Learning/LIBERO (master):

* One file per task: {raw_dir}/{suite}/{task_name}_demo.hdf5
  (libero/libero/benchmark/__init__.py, Benchmark.get_task_demonstration).
* Per demo, written by scripts/create_dataset.py:
    data/demo_{i}/actions            [T, 7]  float, in [-1, 1]; last dim is the gripper (-1 open, +1 close)
    data/demo_{i}/obs/agentview_rgb    [T, 128, 128, 3] uint8   (robosuite obs "agentview_image")
    data/demo_{i}/obs/eye_in_hand_rgb  [T, 128, 128, 3] uint8   (robosuite obs "robot0_eye_in_hand_image")
    data/demo_{i}/obs/ee_pos         [T, 3]  robot0_eef_pos
    data/demo_{i}/obs/ee_ori         [T, 3]  axis-angle of robot0_eef_quat (robosuite quat2axisangle)
    data/demo_{i}/obs/gripper_states [T, 2]  robot0_gripper_qpos
    data/demo_{i}/obs/joint_states   [T, 7]  (not used here)
  obs[t] is recorded *after* stepping the action of the previous step and actions[t] is the next action,
  so obs[t] is seen before actions[t]: the alignment schema.py asks for. The first 5 sim steps of every
  demo are dropped by create_dataset.py ("force sensor is not stable"), so demos start after a short settle.
* Language: json.loads(f["data"].attrs["problem_info"])["language_instruction"].
* task_index: position of the task in libero_suite_task_map.py. The benchmark uses task_order_index=0,
  which is the identity order [0..9] for the 10-task suites, and LIBERO-90 always uses the map order.
* Images: robosuite renders with the OpenGL convention (create_dataset.py stores macros.IMAGE_CONVENTION),
  so stored frames are upside down. We rotate both views by 180 degrees (img[::-1, ::-1]), the same transform
  OpenVLA applies (openvla experiments/robot/libero/libero_utils.py, get_libero_image), so the frozen DINOv2
  encoder, trained on upright photos, sees upright scenes. Live env observations come from the same renderer
  with the same convention, so THE ROLLOUT MUST APPLY THE SAME ROTATION: call encode_views() below on
  obs["agentview_image"] and obs["robot0_eye_in_hand_image"], and proprio_from_env_obs() for the proprio.
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset

from vla_icl.policy import aligned_step, reference_length, subsample_indices  # noqa: F401 (aligned_step re-exported)
from vla_icl.schema import (ACTION_DIM, CHUNK, IMAGE_SIZE, N_VIEWS, POOL_DEMOS, PROPRIO_DIM, SPLIT_SUITE, TEST_TASKS,
                            TRAIN_TASKS, VAL_TASKS, Demo)

# Benchmark task order, copied verbatim from LIBERO libero/libero/benchmark/libero_suite_task_map.py.
# task_index of a task = its position in its suite's list.
LIBERO_TASK_MAP = {
    "libero_spatial": [
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
        "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
    ],
    "libero_object": [
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        "pick_up_the_cream_cheese_and_place_it_in_the_basket",
        "pick_up_the_salad_dressing_and_place_it_in_the_basket",
        "pick_up_the_bbq_sauce_and_place_it_in_the_basket",
        "pick_up_the_ketchup_and_place_it_in_the_basket",
        "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
        "pick_up_the_butter_and_place_it_in_the_basket",
        "pick_up_the_milk_and_place_it_in_the_basket",
        "pick_up_the_chocolate_pudding_and_place_it_in_the_basket",
        "pick_up_the_orange_juice_and_place_it_in_the_basket",
    ],
    "libero_goal": [
        "open_the_middle_drawer_of_the_cabinet",
        "put_the_bowl_on_the_stove",
        "put_the_wine_bottle_on_top_of_the_cabinet",
        "open_the_top_drawer_and_put_the_bowl_inside",
        "put_the_bowl_on_top_of_the_cabinet",
        "push_the_plate_to_the_front_of_the_stove",
        "put_the_cream_cheese_in_the_bowl",
        "turn_on_the_stove",
        "put_the_bowl_on_the_plate",
        "put_the_wine_bottle_on_the_rack",
    ],
    "libero_10": [
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket",
        "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
    ],
    "libero_90": [
        "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it",
        "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it",
        "KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it",
        "KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it",
        "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet",
        "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it",
        "KITCHEN_SCENE1_put_the_black_bowl_on_the_plate",
        "KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet",
        "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate",
        "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate",
        "KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate",
        "KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet",
        "KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle",
        "KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl",
        "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove",
        "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove",
        "KITCHEN_SCENE3_turn_on_the_stove",
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it",
        "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet",
        "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer",
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet",
        "KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet",
        "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet",
        "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack",
        "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate",
        "KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet",
        "KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet",
        "KITCHEN_SCENE6_close_the_microwave",
        "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug",
        "KITCHEN_SCENE7_open_the_microwave",
        "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate",
        "KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate",
        "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove",
        "KITCHEN_SCENE8_turn_off_the_stove",
        "KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf",
        "KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet",
        "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf",
        "KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet",
        "KITCHEN_SCENE9_turn_on_the_stove",
        "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it",
        "LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket",
        "LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray",
        "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray",
        "LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray",
        "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate",
        "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate",
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate",
        "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate",
        "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate",
        "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate",
        "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate",
        "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy",
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy",
        "STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy",
        "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
        "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
        "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy",
        "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy",
        "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
        "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy",
        "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy",
        "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy",
        "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy",
        "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf",
        "STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf",
        "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf",
        "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf",
    ],
}


def task_index_of(suite, task_name):
    return LIBERO_TASK_MAP[suite].index(task_name)


def scene_of(task_name):
    """'KITCHEN_SCENE10_close_the_top_drawer...' -> 'KITCHEN_SCENE10'."""
    return re.match(r"^([A-Z_]+SCENE\d+)_", task_name).group(1)


def derive_libero90_split(seed=0):
    """The registered split (docs/vla_analysis_plan.md), recomputed: scenes in task-map order, one
    default_rng(seed) permutation per scene; first task -> test, second (scenes with >= 5 tasks) -> validation.
    Returns (train, val, test) tuples of libero_90 task indices. schema.py stores the result."""
    names = LIBERO_TASK_MAP[SPLIT_SUITE]
    scenes = list(dict.fromkeys(scene_of(n) for n in names))
    rng = np.random.default_rng(seed)
    test, val = [], []
    for sc in scenes:
        idx = [i for i, n in enumerate(names) if scene_of(n) == sc]
        p = rng.permutation(len(idx))
        test.append(idx[p[0]])
        if len(idx) >= 5:
            val.append(idx[p[1]])
    train = [i for i in range(len(names)) if i not in test and i not in val]
    return tuple(train), tuple(sorted(val)), tuple(sorted(test))


def _scene_mates(task, train=TRAIN_TASKS):
    """Training tasks (libero_90 indices, sorted) in the same scene as `task`."""
    names = LIBERO_TASK_MAP[SPLIT_SUITE]
    return sorted(i for i in train if scene_of(names[i]) == scene_of(names[task]))


def _draw_mates(tasks, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for a in sorted(tasks):
        mates = _scene_mates(a)
        if not mates:
            raise ValueError(f"task {a} has no training task in its scene")
        out[a] = int(mates[rng.integers(len(mates))])
    return out


def derive_counterfactual_map(tasks=TEST_TASKS, seed=0):
    """{test task A: scene-mate training task B} for the counterfactual-demo test (schema.COUNTERFACTUAL_TASKS):
    one default_rng(seed), tasks in increasing order, B uniform over the sorted training tasks of A's scene."""
    return _draw_mates(tasks, seed)


def derive_seen_tasks(seed=0):
    """Training tasks for the seen-task sanity check (schema.SEEN_TASKS): one per validation task's scene, drawn
    as in derive_counterfactual_map. The 10 validation tasks lie in 10 distinct scenes."""
    m = _draw_mates(VAL_TASKS, seed)
    return tuple(m[v] for v in sorted(VAL_TASKS))


def in_library(d):
    """Retrieval library of the registered protocol: every demo of a training task, plus demos POOL_DEMOS of
    validation and test tasks. Demos 20-49 of validation/test tasks are never retrievable."""
    if d.suite != SPLIT_SUITE or d.task_index in TRAIN_TASKS:
        return True
    return d.demo_index in POOL_DEMOS


def language_from_task_name(task_name):
    """Fallback instruction from the file name, as LIBERO's grab_language_from_filename does."""
    m = re.match(r"^[A-Z_]+SCENE\d+_(.*)$", task_name)
    return (m.group(1) if m else task_name).replace("_", " ")


def store_path(root, suite):
    return os.path.join(root, "features", f"{suite}.h5")


def stats_path(store):
    """Normalisation stats live next to the store: features/libero_90.h5 -> features/libero_90_stats.json."""
    return os.path.splitext(store)[0] + "_stats.json"


# ---------------------------------------------------------------------------------------------------------
# Image preprocessing shared by the store builder and the rollout
# ---------------------------------------------------------------------------------------------------------

def orient(images):
    """Rotate raw LIBERO/robosuite frames by 180 degrees so they are upright. Works on [H,W,3] or [B,H,W,3]."""
    return np.ascontiguousarray(images[..., ::-1, ::-1, :])


ENCODERS = {"dinov2_vits14": "facebook/dinov2-small"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FrozenEncoder:
    """Frozen image encoder: uint8 [B,H,W,3] -> float16 [B,D] (DINOv2 CLS token).

    Preprocessing: scale to [0,1], bilinear resize of the whole square frame to image_size x image_size
    (no crop, so nothing at the frame edge is lost; 224 = 16 x 16 patches of 14), ImageNet mean/std.
    The model runs in fp16 on GPU and fp32 on CPU. It does not rotate images: use encode_views for raw frames.
    """

    def __init__(self, name="dinov2_vits14", device="cuda", image_size=IMAGE_SIZE):
        from transformers import AutoModel
        self.name = name
        self.device = torch.device(device)
        self.image_size = image_size
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(ENCODERS[name], torch_dtype=self.dtype).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.feat_dim = self.model.config.hidden_size
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, images):
        x = torch.as_tensor(np.ascontiguousarray(images)).to(self.device)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = torch.nn.functional.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear",
                                                align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        out = self.model(pixel_values=x.to(self.dtype)).pooler_output  # pooler_output = layer-normed CLS token
        return out.float().cpu().numpy().astype(np.float16)


def encode_views(encoder, agentview, wrist, batch=256):
    """Raw LIBERO frames (as stored in the HDF5 or returned by the env) -> float16 [B, N_VIEWS, D].

    Rotates both views upright, then encodes them in chunks of `batch` images. Use this in the rollout
    so test-time features match the store exactly.
    """
    agentview, wrist = np.asarray(agentview), np.asarray(wrist)
    if agentview.ndim == 3:
        agentview, wrist = agentview[None], wrist[None]
    n = len(agentview)
    images = np.concatenate([orient(agentview), orient(wrist)], axis=0)  # [2B, H, W, 3]
    feats = np.concatenate([encoder.encode(images[i:i + batch]) for i in range(0, len(images), batch)], axis=0)
    return np.stack([feats[:n], feats[n:]], axis=1)


def quat2axisangle(quat):
    """robosuite.utils.transform_utils.quat2axisangle (quat in x,y,z,w order), copied to avoid the dependency."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


def proprio_from_env_obs(obs):
    """Live robosuite obs dict -> proprio [PROPRIO_DIM] float32, built the same way create_dataset.py built
    ee_pos, ee_ori and gripper_states."""
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                           obs["robot0_gripper_qpos"]]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------
# Building the store
# ---------------------------------------------------------------------------------------------------------

def _demo_keys(data_group):
    return sorted(data_group.keys(), key=lambda k: int(k.split("_")[-1]))


def _read_raw_demo(raw, key):
    """Read one demo from an open raw LIBERO file. Only this demo is held in memory."""
    g = raw["data"][key]
    o = g["obs"]
    proprio = np.concatenate([o["ee_pos"][()], o["ee_ori"][()], o["gripper_states"][()]], axis=1)
    return dict(agentview=o["agentview_rgb"][()], wrist=o["eye_in_hand_rgb"][()],
                proprio=proprio.astype(np.float32), actions=g["actions"][()].astype(np.float32))


def _is_complete(group):
    # attrs are written last, so a demo interrupted mid-write has no demo_index attr and is redone.
    return all(k in group for k in ("feats", "proprio", "actions")) and "demo_index" in group.attrs


def build_feature_store(raw_dir, suite, out_path, encoder="dinov2_vits14", device="cuda", batch=256,
                        image_size=IMAGE_SIZE, encoder_cls=FrozenEncoder, tasks=None, verbose=True):
    """Encode every demo of a LIBERO suite into the cached store at out_path (layout in schema.py).

    Streams one demo at a time and flushes after each, so it can be stopped and rerun: demos already in the
    store are skipped. `encoder` is an encoder name (built with encoder_cls) or a ready encoder object with
    .name, .feat_dim and .encode(uint8 [B,H,W,3]) -> float16 [B,D]. `tasks` limits to a subset of task names.
    Returns the number of demos written in this call.
    """
    import h5py

    suite_dir = os.path.join(raw_dir, suite)
    names = [t for t in LIBERO_TASK_MAP[suite] if tasks is None or t in tasks]
    found = {f[: -len("_demo.hdf5")] for f in os.listdir(suite_dir) if f.endswith("_demo.hdf5")}
    unknown = found - set(LIBERO_TASK_MAP[suite])
    if unknown:
        raise ValueError(f"files in {suite_dir} not in the LIBERO task map: {sorted(unknown)}")
    missing = [t for t in names if t not in found]
    if missing and verbose:
        print(f"[data] warning: {len(missing)} tasks of {suite} have no raw file, e.g. {missing[0]}")
    names = [t for t in names if t in found]

    enc = encoder_cls(encoder, device=device, image_size=image_size) if isinstance(encoder, str) else encoder
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    written = 0
    with h5py.File(out_path, "a") as out:
        meta = out.require_group("meta")
        want = dict(suite=suite, encoder=enc.name, feat_dim=int(enc.feat_dim), image_size=int(image_size))
        for k, v in want.items():
            if k in meta.attrs and meta.attrs[k] != v:
                raise ValueError(f"store {out_path} has meta {k}={meta.attrs[k]!r}, this run wants {v!r}")
            meta.attrs[k] = v
        demos_grp = out.require_group("demos")

        pool = ThreadPoolExecutor(max_workers=1)  # reads the next demo from disk while the GPU encodes this one
        for task_name in names:
            raw_file = os.path.join(suite_dir, f"{task_name}_demo.hdf5")
            with h5py.File(raw_file, "r") as raw:
                info = json.loads(raw["data"].attrs["problem_info"])
                language = str(info.get("language_instruction", "")).strip() or language_from_task_name(task_name)
                task_grp = demos_grp.require_group(task_name)
                todo = []
                for key in _demo_keys(raw["data"]):
                    if key in task_grp and _is_complete(task_grp[key]):
                        continue
                    todo.append(key)
                if verbose:
                    print(f"[data] {suite}/{task_name}: {len(todo)} demos to encode")
                nxt = pool.submit(_read_raw_demo, raw, todo[0]) if todo else None
                for j, key in enumerate(todo):
                    d = nxt.result()
                    nxt = pool.submit(_read_raw_demo, raw, todo[j + 1]) if j + 1 < len(todo) else None
                    T = len(d["actions"])
                    assert len(d["agentview"]) == len(d["wrist"]) == len(d["proprio"]) == T, (task_name, key)
                    assert d["actions"].shape[1] == ACTION_DIM and d["proprio"].shape[1] == PROPRIO_DIM
                    feats = encode_views(enc, d["agentview"], d["wrist"], batch=batch)
                    if key in task_grp:  # left half-written by an interrupted run
                        del task_grp[key]
                    g = task_grp.create_group(key)
                    g.create_dataset("feats", data=feats.astype(np.float16))
                    g.create_dataset("proprio", data=d["proprio"])
                    g.create_dataset("actions", data=d["actions"])
                    g.attrs["task_name"] = task_name
                    g.attrs["language"] = language
                    g.attrs["suite"] = suite
                    g.attrs["task_index"] = task_index_of(suite, task_name)
                    g.attrs["demo_index"] = int(key.split("_")[-1])
                    out.flush()
                    written += 1
        pool.shutdown()
    return written


# ---------------------------------------------------------------------------------------------------------
# Loading the store and normalisation stats
# ---------------------------------------------------------------------------------------------------------

def load_store(path, tasks=None):
    """Read the store into a list of Demo, sorted by (task_index, demo_index). Feats stay float16.

    `tasks` is an optional collection of task names (or task indices) to keep.
    """
    import h5py

    demos = []
    with h5py.File(path, "r") as f:
        for task_name, task_grp in f["demos"].items():
            for key, g in task_grp.items():
                if not _is_complete(g):
                    continue
                a = g.attrs
                if tasks is not None and task_name not in tasks and int(a["task_index"]) not in tasks:
                    continue
                demos.append(Demo(suite=str(a["suite"]), task_name=str(a["task_name"]), language=str(a["language"]),
                                  task_index=int(a["task_index"]), demo_index=int(a["demo_index"]),
                                  feats=g["feats"][()].astype(np.float16), proprio=g["proprio"][()].astype(np.float32),
                                  actions=g["actions"][()].astype(np.float32)))
    demos.sort(key=lambda d: (d.task_index, d.demo_index))
    return demos


def compute_norm_stats(demos):
    """Per-dimension stats of proprio and actions over all steps of `demos` (the training store)."""
    out = {}
    for name in ("proprio", "actions"):
        x = np.concatenate([getattr(d, name) for d in demos], axis=0).astype(np.float64)
        out[name] = dict(mean=x.mean(0).tolist(), std=np.maximum(x.std(0), 1e-6).tolist(),
                         min=x.min(0).tolist(), max=x.max(0).tolist(),
                         q01=np.quantile(x, 0.01, axis=0).tolist(), q99=np.quantile(x, 0.99, axis=0).tolist())
    out["n_demos"] = len(demos)
    out["n_steps"] = int(sum(len(d.actions) for d in demos))
    return out


def save_norm_stats(stats, store):
    with open(stats_path(store), "w") as f:
        json.dump(stats, f, indent=1)
    return stats_path(store)


def load_norm_stats(store):
    with open(stats_path(store)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------
# ICL training examples
# ---------------------------------------------------------------------------------------------------------

class ICLDataset(Dataset):
    """One example = a query step from one demo + k context demos.

    Index i maps to (demo, step t) over all steps of all demos, so every step is a query once per epoch.
    For each example:
      * query: feats[t], proprio[t], target actions[t:t+chunk] padded past the episode end (mask False there);
      * k ~ uniform{0..k_max}; with probability p_same the k context demos are OTHER demos of the query's task
        ("bursty" contexts, Chan et al. 2022), otherwise demos of other randomly chosen tasks;
      * context steps come from policy.subsample_indices, the same rule the policy uses at test time:
        window=None gives whole context demos, as ctx_steps evenly spaced steps (ctx_steps=None: every
        ctx_stride-th step); window=W gives, per context demo, W steps with stride ctx_stride around the
        time-aligned step (aligned to the mean context length, see policy.reference_length).
    If `stats` (from compute_norm_stats) is given, proprio and actions are z-scored with its mean/std.
    Leave stats=None when training ICLPolicy: the policy normalises internally with stats in its checkpoint.
    Randomness comes from torch's global RNG, which DataLoader seeds per worker and per epoch;
    pass `rng` to sample() directly for a fixed stream.
    """

    def __init__(self, demos, k_max=4, p_same=0.9, window=None, window_align="center", ctx_stride=1,
                 chunk=CHUNK, stats=None, ctx_steps=None):
        self.demos = demos
        self.k_max, self.p_same, self.window, self.window_align = k_max, p_same, window, window_align
        self.ctx_stride, self.chunk, self.ctx_steps = ctx_stride, chunk, ctx_steps
        self.lengths = np.array([len(d.actions) for d in demos])
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        self.by_task = {}
        for j, d in enumerate(demos):
            self.by_task.setdefault(d.task_index, []).append(j)
        self.task_ids = sorted(self.by_task)
        self.norm = None
        if stats is not None:
            self.norm = {n: (np.asarray(stats[n]["mean"], np.float32), np.asarray(stats[n]["std"], np.float32))
                         for n in ("proprio", "actions")}

    def __len__(self):
        return int(self.offsets[-1])

    def _normed(self, name, x):
        if self.norm is None:
            return x
        mean, std = self.norm[name]
        return (x - mean) / std

    def _context_ids(self, qi, rng):
        """Pick context demo indices for query demo qi. Returns (ids, same_task flag)."""
        k = int(rng.integers(0, self.k_max + 1))
        task = self.demos[qi].task_index
        same = bool(rng.random() < self.p_same)
        others = [t for t in self.task_ids if t != task]
        if same or not others:
            same = True
            pool = [j for j in self.by_task[task] if j != qi]
            if not pool:
                return [], same
            ids = rng.choice(pool, size=k, replace=k > len(pool))
        else:
            tasks = rng.choice(others, size=k, replace=True)
            ids = [rng.choice(self.by_task[t]) for t in tasks]
        return [int(j) for j in ids], same

    def sample(self, idx, rng):
        qi = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        t = int(idx - self.offsets[qi])
        q = self.demos[qi]
        T = len(q.actions)
        end = min(T, t + self.chunk)
        act = np.zeros((self.chunk, q.actions.shape[1]), np.float32)
        act[: end - t] = self._normed("actions", q.actions[t:end])
        act_mask = np.zeros(self.chunk, bool)
        act_mask[: end - t] = True

        ids, same = self._context_ids(qi, rng)
        ctx = []
        T_ref = reference_length(len(self.demos[j].actions) for j in ids)
        for j in ids:
            c = self.demos[j]
            Tc = len(c.actions)
            if self.window is None:
                sl = subsample_indices(Tc, self.ctx_steps, "uniform", stride=self.ctx_stride)
            else:
                sl = subsample_indices(Tc, self.window, "window", t, self.ctx_stride, T_ref, self.window_align)
            steps = sl
            ctx.append(dict(feats=c.feats[sl], proprio=self._normed("proprio", c.proprio[sl]),
                            actions=self._normed("actions", c.actions[sl]), steps=steps, length=Tc,
                            task_index=c.task_index, same_task=c.task_index == q.task_index, key=c.key))
        return dict(feats=q.feats[t], proprio=self._normed("proprio", q.proprio[t]), actions=act,
                    action_mask=act_mask, t=t, T=T, task_index=q.task_index, language=q.language, key=q.key,
                    context=ctx, bursty=same)

    def __getitem__(self, idx):
        seed = int(torch.randint(0, 2**62, (1,)).item())
        return self.sample(idx, np.random.default_rng(seed))


def icl_collate(items, k_pad=None):
    """Stack examples into padded tensors.

    Query:   feats [B, N_VIEWS, D] float32, proprio [B, P], actions [B, CHUNK, A], action_mask [B, CHUNK] bool,
             t, T, task_index [B] long, language/key lists.
    Context: ctx_feats [B, K, L, N_VIEWS, D], ctx_proprio [B, K, L, P], ctx_actions [B, K, L, A],
             ctx_step_mask [B, K, L] bool (True = real step), ctx_demo_mask [B, K] bool (True = real demo),
             ctx_steps [B, K, L] long (step index in the source demo, -1 at padding), ctx_progress [B, K, L]
             (steps / demo length), ctx_task_index [B, K] (-1 at padding), ctx_same_task [B, K] bool,
             bursty [B] bool (the context was drawn from the query's own task).
    K is the largest k in the batch (at least 1), or k_pad if given; L is the longest context demo/window.
    """
    B = len(items)
    D = items[0]["feats"].shape[-1]
    P, A = items[0]["proprio"].shape[-1], items[0]["actions"].shape[-1]
    K = max(1, max(len(it["context"]) for it in items)) if k_pad is None else k_pad
    L = max([1] + [len(c["steps"]) for it in items for c in it["context"]])
    out = dict(
        feats=torch.from_numpy(np.stack([it["feats"] for it in items]).astype(np.float32)),
        proprio=torch.from_numpy(np.stack([it["proprio"] for it in items]).astype(np.float32)),
        actions=torch.from_numpy(np.stack([it["actions"] for it in items])),
        action_mask=torch.from_numpy(np.stack([it["action_mask"] for it in items])),
        t=torch.tensor([it["t"] for it in items]), T=torch.tensor([it["T"] for it in items]),
        task_index=torch.tensor([it["task_index"] for it in items]),
        bursty=torch.tensor([it["bursty"] for it in items]),
        language=[it["language"] for it in items], key=[it["key"] for it in items],
        ctx_keys=[[c["key"] for c in it["context"]] for it in items],
    )
    cf = np.zeros((B, K, L, N_VIEWS, D), np.float32)
    cp = np.zeros((B, K, L, P), np.float32)
    ca = np.zeros((B, K, L, A), np.float32)
    cs = np.full((B, K, L), -1, np.int64)
    prog = np.zeros((B, K, L), np.float32)
    smask = np.zeros((B, K, L), bool)
    dmask = np.zeros((B, K), bool)
    ctask = np.full((B, K), -1, np.int64)
    csame = np.zeros((B, K), bool)
    for b, it in enumerate(items):
        for k, c in enumerate(it["context"][:K]):
            n = len(c["steps"])
            cf[b, k, :n], cp[b, k, :n], ca[b, k, :n] = c["feats"], c["proprio"], c["actions"]
            cs[b, k, :n] = c["steps"]
            prog[b, k, :n] = c["steps"] / c["length"]
            smask[b, k, :n] = True
            dmask[b, k] = True
            ctask[b, k] = c["task_index"]
            csame[b, k] = c["same_task"]
    out.update(ctx_feats=torch.from_numpy(cf), ctx_proprio=torch.from_numpy(cp), ctx_actions=torch.from_numpy(ca),
               ctx_steps=torch.from_numpy(cs), ctx_progress=torch.from_numpy(prog),
               ctx_step_mask=torch.from_numpy(smask), ctx_demo_mask=torch.from_numpy(dmask),
               ctx_task_index=torch.from_numpy(ctask), ctx_same_task=torch.from_numpy(csame))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build the vla_icl feature store for one LIBERO suite.")
    ap.add_argument("--raw_dir", required=True, help="folder holding {suite}/{task}_demo.hdf5")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--root", required=True, help="store goes to {root}/features/{suite}.h5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--stats", action="store_true", help="also write normalisation stats next to the store")
    a = ap.parse_args()
    out = store_path(a.root, a.suite)
    n = build_feature_store(a.raw_dir, a.suite, out, device=a.device, batch=a.batch)
    print(f"[data] wrote {n} demos to {out}")
    if a.stats:
        print("[data] stats ->", save_norm_stats(compute_norm_stats(load_store(out)), out))


if __name__ == "__main__":
    main()
