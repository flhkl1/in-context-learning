"""Tests for vla_icl/data.py on a tiny synthetic LIBERO-format dataset (CPU only, nothing downloaded)."""
import json
import os

import h5py
import numpy as np
import pytest
import torch

from vla_icl import data
from vla_icl.data import (LIBERO_TASK_MAP, ICLDataset, aligned_step, build_feature_store, compute_norm_stats,
                          encode_views, icl_collate, load_norm_stats, load_store, orient, quat2axisangle,
                          save_norm_stats, stats_path)
from vla_icl.policy import reference_length
from vla_icl.schema import ACTION_DIM, CHUNK, N_VIEWS, PROPRIO_DIM

SUITE = "libero_10"
TASKS = [LIBERO_TASK_MAP[SUITE][i] for i in (0, 2, 5)]   # real names, so task_index is 0, 2, 5
LENGTHS = [12, 15, 9]                                    # three demos per task, different lengths
WRIST_OFFSET = 50


class StubEncoder:
    """Stand-in for FrozenEncoder. feat = [fill value, bottom-right pixel, image width, 0], so tests can see which
    step and view an image came from and whether it was rotated."""
    name = "stub"
    feat_dim = 4
    calls = 0

    def __init__(self, name="stub", device="cpu", image_size=32):
        pass

    def encode(self, images):
        StubEncoder.calls += 1
        images = np.asarray(images)
        f = np.zeros((len(images), 4), np.float16)
        f[:, 0] = images[:, 1, 1, 0]
        f[:, 1] = images[:, -1, -1, 0]
        f[:, 2] = images.shape[2]
        return f


def write_raw_task(path, task_name, lengths):
    """One raw file with the key layout of LIBERO scripts/create_dataset.py."""
    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        g.attrs["problem_info"] = json.dumps({"problem_name": "libero_tabletop_manipulation", "domain_name": "x",
                                              "language_instruction": f"do {task_name.lower()}"})
        g.attrs["env_name"] = "dummy"
        for i, T in enumerate(lengths):
            d = g.create_group(f"demo_{i}")
            o = d.create_group("obs")
            t = np.arange(T)
            av = np.zeros((T, 32, 32, 3), np.uint8) + (t % 200).astype(np.uint8)[:, None, None, None]
            av[:, 0, 0, :] = 255          # marker in the stored top-left corner; upright it is bottom-right
            wr = av.copy()
            wr[:, 1:-1, 1:-1, :] += WRIST_OFFSET
            o.create_dataset("agentview_rgb", data=av)
            o.create_dataset("eye_in_hand_rgb", data=wr)
            o.create_dataset("ee_pos", data=np.stack([t, t, t], 1).astype(np.float64))
            o.create_dataset("ee_ori", data=np.stack([t, t, t], 1) + 0.5)
            o.create_dataset("gripper_states", data=np.full((T, 2), float(i)))
            o.create_dataset("joint_states", data=np.zeros((T, 7)))
            o.create_dataset("ee_states", data=np.zeros((T, 6)))
            a = np.zeros((T, ACTION_DIM))
            a[:, 0] = t / 1000.0
            a[:, 1] = i / 10.0
            d.create_dataset("actions", data=a)
            d.create_dataset("states", data=np.zeros((T, 10)))
            d.attrs["num_samples"] = T


@pytest.fixture
def raw_dir(tmp_path):
    os.makedirs(tmp_path / "raw" / SUITE)
    for name in TASKS:
        write_raw_task(tmp_path / "raw" / SUITE / f"{name}_demo.hdf5", name, LENGTHS)
    return str(tmp_path / "raw")


@pytest.fixture
def store(raw_dir, tmp_path):
    out = str(tmp_path / "features" / f"{SUITE}.h5")
    n = build_feature_store(raw_dir, SUITE, out, encoder="stub", device="cpu", batch=7, image_size=32,
                            encoder_cls=StubEncoder, verbose=False)
    assert n == len(TASKS) * len(LENGTHS)
    return out


def test_store_layout_and_alignment(store):
    with h5py.File(store, "r") as f:
        assert dict(f["meta"].attrs) == dict(suite=SUITE, encoder="stub", feat_dim=4, image_size=32)
        assert sorted(f["demos"].keys()) == sorted(TASKS)
        for name in TASKS:
            for i, T in enumerate(LENGTHS):
                g = f["demos"][name][f"demo_{i}"]
                assert g["feats"].dtype == np.float16 and g["feats"].shape == (T, N_VIEWS, 4)
                assert g["proprio"].dtype == np.float32 and g["proprio"].shape == (T, PROPRIO_DIM)
                assert g["actions"].dtype == np.float32 and g["actions"].shape == (T, ACTION_DIM)
                assert g.attrs["task_index"] == LIBERO_TASK_MAP[SUITE].index(name)
                assert g.attrs["demo_index"] == i and g.attrs["suite"] == SUITE and g.attrs["task_name"] == name
                assert g.attrs["language"] == f"do {name.lower()}"
                feats, t = g["feats"][()], np.arange(T)
                assert np.array_equal(feats[:, 0, 0], t)                   # agentview of step t
                assert np.array_equal(feats[:, 1, 0], t + WRIST_OFFSET)    # wrist view of step t
                assert np.all(feats[:, :, 1] == 255)                       # rotated 180 degrees
                assert np.allclose(g["proprio"][:, 0], t) and np.allclose(g["proprio"][:, 3], t + 0.5)
                assert np.allclose(g["proprio"][:, 6:], i)
                assert np.allclose(g["actions"][:, 0], t / 1000.0)


def test_resume_skips_done_and_redoes_partial(store, raw_dir):
    StubEncoder.calls = 0
    kw = dict(encoder="stub", device="cpu", image_size=32, encoder_cls=StubEncoder, verbose=False)
    assert build_feature_store(raw_dir, SUITE, store, **kw) == 0
    assert StubEncoder.calls == 0
    with h5py.File(store, "a") as f:
        del f["demos"][TASKS[0]]["demo_1"]                       # never written
        g = f["demos"][TASKS[1]]["demo_2"]                       # interrupted before its attrs were written
        for k in list(g.attrs):
            del g.attrs[k]
    assert build_feature_store(raw_dir, SUITE, store, **kw) == 2
    assert len(load_store(store)) == len(TASKS) * len(LENGTHS)
    with pytest.raises(ValueError):                              # a different encoder must not mix into the store
        build_feature_store(raw_dir, SUITE, store, **{**kw, "image_size": 64})


def test_load_store_and_stats(store):
    demos = load_store(store)
    assert [(d.task_index, d.demo_index) for d in demos] == [(ti, i) for ti in (0, 2, 5) for i in range(3)]
    assert demos[0].feats.dtype == np.float16 and demos[0].key == f"{SUITE}/{TASKS[0]}/demo_0"
    assert len(load_store(store, tasks=[TASKS[1]])) == 3
    assert len(load_store(store, tasks={5})) == 3
    stats = compute_norm_stats(demos)
    path = save_norm_stats(stats, store)
    assert path == stats_path(store) and path.endswith(f"{SUITE}_stats.json")
    back = load_norm_stats(store)
    allp = np.concatenate([d.proprio for d in demos])
    assert np.allclose(back["proprio"]["mean"], allp.mean(0)) and len(back["actions"]["std"]) == ACTION_DIM
    assert back["n_steps"] == 3 * sum(LENGTHS)


def test_query_window_and_padding(store):
    demos = load_store(store)
    ds = ICLDataset(demos, k_max=2)
    assert len(ds) == 3 * sum(LENGTHS)
    rng = np.random.default_rng(0)
    for idx in range(len(ds)):
        ex = ds.sample(idx, rng)
        d = demos[np.searchsorted(ds.offsets, idx, side="right") - 1]
        t, T = ex["t"], ex["T"]
        assert ex["key"] == d.key and T == len(d.actions)
        assert ex["feats"][0, 0] == t
        n_valid = min(CHUNK, T - t)
        assert ex["action_mask"].sum() == n_valid and ex["action_mask"][:n_valid].all()
        assert np.allclose(ex["actions"][:n_valid, 0], (t + np.arange(n_valid)) / 1000.0)
        assert np.all(ex["actions"][n_valid:] == 0)
        assert all(c["key"] != d.key for c in ex["context"])   # never the query demo itself


def test_bursty_ratio(store):
    demos = load_store(store)
    ds = ICLDataset(demos, k_max=3, p_same=0.9)
    rng = np.random.default_rng(1)
    n_ctx, n_same, ks = 0, 0, []
    for _ in range(4000):
        ex = ds.sample(int(rng.integers(len(ds))), rng)
        ks.append(len(ex["context"]))
        same = [c["same_task"] for c in ex["context"]]
        assert all(same) if ex["bursty"] else not any(same)
        if same:
            n_ctx += 1
            n_same += ex["bursty"]
    assert abs(n_same / n_ctx - 0.9) < 0.03
    assert set(ks) == {0, 1, 2, 3}


def test_time_aligned_windows(store):
    demos = load_store(store)
    W = 4
    ds = ICLDataset(demos, k_max=3, window=W)
    rng = np.random.default_rng(2)
    for _ in range(300):
        ex = ds.sample(int(rng.integers(len(ds))), rng)
        for c in ex["context"]:
            a = aligned_step(ex["t"], reference_length(cc["length"] for cc in ex["context"]), c["length"])
            assert len(c["steps"]) == min(W, c["length"]) and a in c["steps"]
            assert np.array_equal(c["feats"][:, 0, 0], c["steps"])      # window holds those steps' features
    assert aligned_step(0, 10, 20) == 0 and aligned_step(5, 10, 20) == 10 and aligned_step(9, 10, 5) == 4
    ds2 = ICLDataset(demos, k_max=1, window=W, window_align="start")
    for _ in range(100):
        ex = ds2.sample(int(rng.integers(len(ds2))), rng)
        for c in ex["context"]:
            a = aligned_step(ex["t"], reference_length(cc["length"] for cc in ex["context"]), c["length"])
            assert c["steps"][0] == min(a, c["length"] - W)


def test_collate_masks(store):
    demos = load_store(store)
    ds = ICLDataset(demos, k_max=3, stats=compute_norm_stats(demos))
    torch.manual_seed(0)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, collate_fn=icl_collate)
    b = next(iter(loader))
    B, K, L = b["ctx_step_mask"].shape
    assert B == 16 and b["feats"].shape == (16, N_VIEWS, 4) and b["feats"].dtype == torch.float32
    assert b["actions"].shape == (16, CHUNK, ACTION_DIM) and b["action_mask"].dtype == torch.bool
    assert b["ctx_feats"].shape == (B, K, L, N_VIEWS, 4) and b["ctx_actions"].shape == (B, K, L, ACTION_DIM)
    assert L == max(LENGTHS)
    for i in range(B):
        k = len(b["ctx_keys"][i])
        assert b["ctx_demo_mask"][i].sum() == k and b["ctx_demo_mask"][i, :k].all()
        assert not b["ctx_step_mask"][i, k:].any() and (b["ctx_task_index"][i, k:] == -1).all()
        lens = b["ctx_step_mask"][i, :k].sum(-1)
        for j in range(k):
            n = int(lens[j])
            assert (b["ctx_steps"][i, j, :n] == torch.arange(n)).all() and (b["ctx_steps"][i, j, n:] == -1).all()
            assert (b["ctx_feats"][i, j, n:] == 0).all()
    # z-scored actions: padded query steps stay 0, real ones are normalised
    assert torch.isfinite(b["actions"]).all()


def test_image_and_proprio_helpers():
    img = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
    assert np.array_equal(orient(img)[0, 0, 0], img[0, -1, -1]) and orient(img).flags.c_contiguous
    assert np.allclose(quat2axisangle([0, 0, 0, 1]), 0)
    s = np.sqrt(0.5)
    assert np.allclose(quat2axisangle([0, 0, s, s]), [0, 0, np.pi / 2])
    obs = dict(robot0_eef_pos=np.ones(3), robot0_eef_quat=np.array([0, 0, s, s]), robot0_gripper_qpos=np.ones(2))
    p = data.proprio_from_env_obs(obs)
    assert p.dtype == np.float32 and p.shape == (PROPRIO_DIM,)
    single = encode_views(StubEncoder(), np.zeros((32, 32, 3), np.uint8), np.zeros((32, 32, 3), np.uint8))
    assert single.shape == (1, N_VIEWS, 4) and single.dtype == np.float16
