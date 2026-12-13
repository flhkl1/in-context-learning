"""End-to-end smoke test of vla_icl on a tiny synthetic LIBERO-90 suite (CPU, nothing downloaded):
feature store -> train each mechanism -> utility labels on held-out demos -> loss-trained retriever ->
closed-loop rollouts through the rollout CLI with a fake env, for every policy x retriever."""
import json
import os

import numpy as np
import pytest
import torch

from test_data import StubEncoder, write_raw_task
from test_rollout import FakeBackend

from vla_icl import analysis, data, retrievers, rollout
from vla_icl.data import LIBERO_TASK_MAP, build_feature_store, in_library, load_store, store_path
from vla_icl.policy import MECHANISMS, ICLPolicy
from vla_icl.schema import ACTION_DIM, CHUNK, SPLIT_SUITE, TEST_TASKS, TRAIN_TASKS, VAL_TASKS
from vla_icl.train import parse_args, train

TRAIN_IDS, TEST_ID = (0, 1, 4), 3
N_DEMOS = 4


def test_split_is_disjoint_and_covers_libero90():
    tr, va, te = set(TRAIN_TASKS), set(VAL_TASKS), set(TEST_TASKS)
    assert len(tr) == 60 and len(va) == 10 and len(te) == 20
    assert not (tr & va or tr & te or va & te) and tr | va | te == set(range(90))
    assert data.derive_libero90_split() == (TRAIN_TASKS, VAL_TASKS, TEST_TASKS)   # schema matches the rule
    names = LIBERO_TASK_MAP[SPLIT_SUITE]
    assert sorted(data.scene_of(names[i]) for i in te) == sorted({data.scene_of(n) for n in names})   # one per scene
    assert set(TRAIN_IDS) <= tr and TEST_ID in te


def test_counterfactual_and_seen_tasks_match_their_rules():
    from vla_icl.schema import COUNTERFACTUAL_TASKS, SEEN_TASKS
    names = LIBERO_TASK_MAP[SPLIT_SUITE]
    assert data.derive_counterfactual_map() == COUNTERFACTUAL_TASKS
    assert set(COUNTERFACTUAL_TASKS) == set(TEST_TASKS)
    for a, b in COUNTERFACTUAL_TASKS.items():               # B: a different, training task of A's scene
        assert b in TRAIN_TASKS and b != a and data.scene_of(names[a]) == data.scene_of(names[b])
    assert data.derive_seen_tasks() == SEEN_TASKS
    assert len(SEEN_TASKS) == 10 and set(SEEN_TASKS) <= set(TRAIN_TASKS)
    assert sorted(data.scene_of(names[t]) for t in SEEN_TASKS) == sorted(data.scene_of(names[v]) for v in VAL_TASKS)
    assert len({data.scene_of(names[t]) for t in SEEN_TASKS}) == 10


class NamedBackend(FakeBackend):
    """Fake env, real libero_90 task names (so the oracle can match pool demos)."""

    def task(self, suite, task_id):
        name = LIBERO_TASK_MAP[suite][task_id]
        return name, data.language_from_task_name(name)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    raw = tmp / "raw" / SPLIT_SUITE
    os.makedirs(raw)
    for i in TRAIN_IDS + (TEST_ID,):
        name = LIBERO_TASK_MAP[SPLIT_SUITE][i]
        write_raw_task(raw / f"{name}_demo.hdf5", name, [14 + 3 * j + i for j in range(N_DEMOS)])
    n = build_feature_store(str(tmp / "raw"), SPLIT_SUITE, store_path(str(tmp), SPLIT_SUITE), encoder="stub",
                            device="cpu", image_size=32, encoder_cls=StubEncoder, verbose=False)
    assert n == 4 * N_DEMOS
    return tmp


TINY = ["--feat-dim", "4", "--d-model", "32", "--n-layers", "2", "--n-heads", "4", "--k", "2", "--ctx-steps", "4",
        "--n-latents", "4", "--batch-size", "8", "--warmup", "2", "--steps", "30", "--log-every", "10",
        "--val-every", "30", "--val-batches", "2", "--save-every", "30", "--device", "cpu", "--no-bf16",
        "--num-workers", "0", "--holdout-demos", "1"]


def test_pipeline(root):
    # --- train every mechanism on the training tasks only
    ckpts = {}
    for mech in MECHANISMS:
        out = root / "runs" / mech
        sampling = "window" if mech == "xattn" else "uniform"      # cover both context samplers
        train(parse_args(["--out", str(out), "--mechanism", mech, "--data-root", str(root),
                          "--ctx-sampling", sampling] + TINY))
        ckpts[mech] = str(out / "last.pt")
        held = json.load(open(out / "holdout_demos.json"))["keys"]
        assert len(held) == len(TRAIN_IDS) and all(k.endswith(f"demo_{N_DEMOS - 1}") for k in held)
        log = [json.loads(l) for l in open(out / "log.jsonl")]
        assert any("val_right" in r for r in log) and all(np.isfinite(r.get("loss", 0)) for r in log)
        model = ICLPolicy.from_checkpoint(ckpts[mech])
        assert not torch.allclose(model.action_std, torch.ones(ACTION_DIM))     # stats live in the checkpoint

    # --- offline loss API
    demos = load_store(store_path(str(root), SPLIT_SUITE))
    q, others = demos[0], demos[1:4]
    ctxs = [retrievers._context([]), retrievers._context(others[:1]), retrievers._context(others)]
    for mech in ("interleaved", "xattn"):                         # uniform and window context sampling
        model = ICLPolicy.from_checkpoint(ckpts[mech])
        batched = model.loss_contexts(q, ctxs, batch_size=20)     # several policy calls
        single = [model.loss([q], c)[0] for c in ctxs]
        assert batched.shape == (3,) and np.allclose(batched, single, atol=1e-5)

    # --- labels on held-out demos, then the loss-trained retriever
    labels = root / "labels.jsonl"
    rows = retrievers.main(["label", "--ckpt", ckpts["interleaved"], "--data-root", str(root), "--out", str(labels),
                            "--queries", "holdout", "--M", "4", "--n-similar", "2", "--R", "8", "--device", "cpu"])
    held = set(json.load(open(root / "runs" / "interleaved" / "holdout_demos.json"))["keys"])
    assert len(rows) == 3 and {r["id"] for r in rows} == held
    assert all(len(r["u"]) == 4 and np.isfinite(r["u"]).all() and not set(r["candidates"]) & {r["id"]} for r in rows)
    ret_path = str(root / "retriever.pt")
    retrievers.main(["train", "--labels", str(labels), "--data-root", str(root), "--out", ret_path,
                     "--n-similar", "2", "--epochs", "5", "--val-frac", "0.34"])
    r = rollout.build_retriever(ret_path)
    assert isinstance(r, retrievers.LossTrainedRetriever) and r.M == 4 and r.n_similar == 2

    # --- rollouts through the CLI: every policy x retriever, fake env, stub encoder
    out = str(root / "rollouts.jsonl")
    encode_fn = rollout.make_encode_fn(StubEncoder())
    library = {d.key for d in demos if in_library(d)}
    test_name = LIBERO_TASK_MAP[SPLIT_SUITE][TEST_ID]
    common = ["--pool", store_path(str(root), SPLIT_SUITE), "--task-ids", str(TEST_ID), "--episodes", "2",
              "--n-envs", "2", "--device", "cpu", "--out", out]
    # a copy of the xattn checkpoint that claims adherence training and training seed 1 (only the names are tested)
    ck = torch.load(ckpts["xattn"], map_location="cpu", weights_only=False)
    ck["policy_config"]["adherence_lambda"], ck["train_args"]["seed"] = 0.1, 1
    os.makedirs(root / "runs" / "xattn_adh_s1")
    ckpts_adh = str(root / "runs" / "xattn_adh_s1" / "last.pt")
    torch.save(ck, ckpts_adh)
    arms = [(["--policy", "ckpt", "--ckpt", c], name, analysis.MECHANISM_ARM[name]) for name, c in ckpts.items()]
    arms += [(["--policy", "knn"], "knn", "knn"),
             (["--policy", "blend", "--ckpt", ckpts["interleaved"]], "blend", "blend"),
             (["--policy", "blend", "--ckpt", ckpts_adh, "--blend-lambda", "5"], "blend", "blend_adh"),
             (["--policy", "ckpt", "--ckpt", ckpts_adh], "xattn_adh", "xattn_adh")]
    ret_names = {"none": "none", "random": "random", "similarity": "dino", "oracle": "oracle", ret_path: "loss_banzhaf"}
    n = 0
    for pol, name, arm in arms:
        for ret in ("none", "random", "similarity", "oracle", ret_path):
            if ret == "none" and name in ("knn", "blend"):
                continue
            k = "0" if ret == "none" else "2"
            got = rollout.main(pol + ["--retriever", ret, "--k", k] + common,
                               backend=NamedBackend((5, 30)), encode_fn=encode_fn)
            assert len(got) == 2
            for row in got:
                assert row["task"] == test_name and len(row["retrieved"]) == int(k)
                assert set(row["retrieved"]) <= library
                if ret == "oracle":
                    assert all(f"/{test_name}/" in key for key in row["retrieved"])
                if name in MECHANISMS:
                    assert row["policy"] == f"{name}/last.pt"
                assert (row["arm"], row["retriever"], row["condition"]) == (arm, ret_names[ret], "matched")
                assert row["train_seed"] == (None if name == "knn" else 1 if "adh" in arm else 0)
                assert analysis.policy_label(row["policy"]) == arm    # the raw name maps back to the arm
            # the fake env decides success from its init state (5 or 30 policy steps), whatever the policy does
            assert [(x["success"], x["steps"]) for x in sorted(got, key=lambda x: x["episode"])] == [(True, 5), (True, 30)]
            n += 2
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == n and len({rollout._row_key(r) for r in rows}) == n    # no key collisions across arms
    loaded = analysis.load_episodes(out)                                       # analysis reads the rows as written
    assert {analysis.arm_of(r)[0] for r in loaded} == {a for _, _, a in arms}
    assert analysis.cell_table(loaded)[("blend", "oracle", 2, "matched")]


@pytest.mark.parametrize("window", [None, 5])
def test_train_and_test_pick_the_same_context_steps(root, window):
    """data.ICLDataset (training) and policy.context_indices (rollout, labels) select identical steps."""
    from vla_icl.policy import context_indices
    demos = load_store(store_path(str(root), SPLIT_SUITE))
    ds = data.ICLDataset(demos, k_max=3, window=window, ctx_stride=2, ctx_steps=6, window_align="center")
    rng = np.random.default_rng(0)
    by_key = {d.key: d for d in demos}
    for _ in range(200):
        ex = ds.sample(int(rng.integers(len(ds))), rng)
        ctx = [by_key[c["key"]] for c in ex["context"]]
        mode, M = ("window", window) if window else ("uniform", 6)
        want = context_indices(ctx, M, mode, ex["t"], 2, "center")
        assert all(np.array_equal(c["steps"], w) for c, w in zip(ex["context"], want))
