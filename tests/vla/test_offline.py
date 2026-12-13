"""vla_icl.offline on a tiny hand-written feature store (CPU, synthetic data)."""
import json
import os

import h5py
import numpy as np
import pytest
import torch

from vla_icl import offline
from vla_icl.data import LIBERO_TASK_MAP
from vla_icl.policy import ICLPolicy, PolicyConfig
from vla_icl.schema import ACTION_DIM, N_VIEWS, PROPRIO_DIM, SPLIT_SUITE, TRAIN_TASKS, VAL_TASKS

D = 8
VAL_IDS = VAL_TASKS[:2]
TRAIN_ID = TRAIN_TASKS[0]
DEMOS = (0, 1, 2, 20, 21)          # 0-2 retrievable for validation tasks; 20-21 offline queries


def write_store(root):
    path = os.path.join(root, "features", f"{SPLIT_SUITE}.h5")
    os.makedirs(os.path.dirname(path))
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        m = f.create_group("meta")
        m.attrs.update(suite=SPLIT_SUITE, encoder="stub", feat_dim=D, image_size=32)
        for t in VAL_IDS + (TRAIN_ID,):
            name = LIBERO_TASK_MAP[SPLIT_SUITE][t]
            for i in DEMOS:
                T = 12 + i % 5
                g = f.create_group(f"demos/{name}/demo_{i}")
                g["feats"] = rng.normal(size=(T, N_VIEWS, D)).astype(np.float16)
                g["proprio"] = rng.normal(size=(T, PROPRIO_DIM)).astype(np.float32)
                g["actions"] = rng.uniform(-1, 1, (T, ACTION_DIM)).astype(np.float32)
                g.attrs.update(task_name=name, language=name.lower(), suite=SPLIT_SUITE, task_index=t, demo_index=i)
    return path


def save_ckpt(path, mechanism, adherence=0.0, seed=0):
    torch.manual_seed(seed)
    cfg = PolicyConfig(mechanism=mechanism, feat_dim=D, d_model=16, n_layers=2, n_heads=2, ctx_steps=4,
                       k_max=4, n_latents=4, adherence_lambda=adherence)
    model = ICLPolicy(cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(model=model.state_dict(), policy_config=cfg.to_dict(), train_args={"seed": seed}), path)
    return path


@pytest.fixture()
def root(tmp_path):
    write_store(str(tmp_path))
    save_ckpt(str(tmp_path / "runs" / "none_s0" / "best.pt"), "none")
    save_ckpt(str(tmp_path / "runs" / "interleaved_adh_s0" / "best.pt"), "interleaved", adherence=0.1)
    return tmp_path


def test_offline_cli_rows_contexts_and_resume(root):
    out = str(root / "results" / "offline_val.jsonl")
    ckpts = [str(root / "runs" / "none_s0" / "best.pt"), str(root / "runs" / "interleaved_adh_s0" / "best.pt")]
    argv = ["--ckpt", *ckpts, "--retriever", "none", "dino", "oracle", "random", "--data-root", str(root),
            "--k", "2", "--out", out, "--device", "cpu", "--tasks", *map(str, VAL_IDS)]
    rows = offline.main(argv)
    n_q = len(VAL_IDS) * 2                               # demos 20 and 21 of each validation task
    assert len(rows) == 2 * 4 * n_q
    assert {r["demo"] for r in rows} == {20, 21} and {r["task_id"] for r in rows} == set(VAL_IDS)
    assert {(r["arm"], r["retriever"]) for r in rows} == {(a, ret) for a in ("bc", "interleaved_adh")
                                                          for ret in ("none", "dino", "oracle", "random")}
    for r in rows:
        assert np.isfinite(r["loss"]) and r["train_seed"] == 0
        assert r["k"] == (0 if r["retriever"] == "none" else 2) and len(r["retrieved"]) == r["k"]
        # never a held-out demo (20-49 of a validation task) in the context
        val_names = [LIBERO_TASK_MAP[SPLIT_SUITE][t] for t in VAL_IDS]
        assert not any(key.split("/")[1] in val_names and int(key.rsplit("_", 1)[1]) >= 20 for key in r["retrieved"])
        if r["retriever"] == "oracle":
            assert all(f"/{r['task']}/" in key for key in r["retrieved"])
    # BC ignores the context: same loss whatever the retriever
    bc = {}
    for r in rows:
        if r["arm"] == "bc":
            bc.setdefault((r["task_id"], r["demo"]), set()).add(round(r["loss"], 6))
    assert all(len(v) == 1 for v in bc.values())
    # the context mechanism's loss equals a direct loss_contexts call with the logged context
    from vla_icl.data import load_store
    by_key = {d.key: d for d in load_store(os.path.join(root, "features", f"{SPLIT_SUITE}.h5"))}
    pol = ICLPolicy.from_checkpoint(ckpts[1]).eval()
    r = next(r for r in rows if r["arm"] == "interleaved_adh" and r["retriever"] == "oracle")
    q = next(d for d in by_key.values() if d.task_index == r["task_id"] and d.demo_index == r["demo"])
    from vla_icl.schema import Context
    ctx = Context(demos=[by_key[k] for k in r["retrieved"]], keys=r["retrieved"])
    assert np.isclose(pol.loss_contexts(q, [ctx])[0], r["loss"], atol=1e-5)
    # resume: nothing new; the file holds each row once
    assert offline.main(argv) == []
    lines = [json.loads(l) for l in open(out)]
    assert len(lines) == len(rows)


def test_offline_rows_feed_the_pilot_loss_table(root):
    from vla_icl.analysis import offline_loss_table
    out = str(root / "o.jsonl")
    rows = offline.main(["--ckpt", str(root / "runs" / "interleaved_adh_s0" / "best.pt"), "--retriever", "none",
                         "dino", "--data-root", str(root), "--k", "2", "--out", out, "--device", "cpu",
                         "--tasks", *map(str, VAL_IDS)])
    tab = offline_loss_table(rows, k=2)
    assert set(tab) == {("interleaved_adh", "none"), ("interleaved_adh", "dino")}
    want = np.mean([np.mean([r["loss"] for r in rows if r["retriever"] == "dino" and r["task_id"] == t])
                    for t in VAL_IDS])
    assert np.isclose(tab[("interleaved_adh", "dino")], want)
