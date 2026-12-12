"""CPU tests for vla_icl/knn.py and vla_icl/retrievers.py on synthetic demos and a stub policy."""
import json

import numpy as np
import pytest
import torch

from vla_icl.knn import KNNCopy, RICLBlend, next_chunk
from vla_icl.retrievers import (LossTrainedRetriever, OracleRetriever, RandomRetriever, SimilarityRetriever,
                                build_training_set, label_utility, tau_from_labels, train_set_retriever)
from vla_icl.schema import ACTION_DIM, CHUNK, N_VIEWS, PROPRIO_DIM, Context, Demo

D, T = 16, 24


def make_demo(task, idx, rng, centroid, good=True, suite="libero_90", T=T):
    feats = centroid[None, None] + 0.3 * rng.standard_normal((T, N_VIEWS, D))
    feats += np.linspace(0, 0.5, T)[:, None, None]                      # slow drift over the episode
    base = np.tanh(np.sin(np.arange(T)[:, None] / 4 + centroid[:ACTION_DIM]))
    noise = 0.05 if good else 0.8
    actions = np.clip(base + noise * rng.standard_normal((T, ACTION_DIM)), -1, 1)
    return Demo(suite=suite, task_name=f"task{task}", language=f"do task {task}", task_index=task,
                demo_index=idx, feats=feats.astype(np.float16),
                proprio=rng.standard_normal((T, PROPRIO_DIM)).astype(np.float32),
                actions=actions.astype(np.float32))


def make_world(tasks, n_demos=8, seed=0, suite="libero_90"):
    """n_demos per task; the first half good (low action noise), the second half bad."""
    rng = np.random.default_rng(seed)
    demos, quality = [], {}
    for t in tasks:
        c = 3 * _unit(np.random.default_rng(1000 + t).standard_normal(D))
        for i in range(n_demos):
            good = i < n_demos // 2
            d = make_demo(t, i, rng, c, good, suite)
            demos.append(d)
            quality[d.key] = good
    return demos, quality


def _unit(x):
    return x / np.linalg.norm(x)


def content_id(d):
    return hash(d.actions.tobytes())


class StubPolicy:
    """Loss on a query demo = 1 - sum of the value of each DISTINCT context demo (duplicates count once).
    Value: 0.3 for a good same-task demo, 0.05 for a bad same-task demo, 0 otherwise."""

    def __init__(self, quality):
        self.quality = quality
        self.calls = 0

    def value(self, q, c):
        if c.task_name != q.task_name:
            return 0.0
        return 0.3 if self.quality.get(c.key, True) else 0.05

    def loss(self, query_batch, context):
        self.calls += 1
        out = []
        for q in query_batch:
            seen, total = set(), 0.0
            for c in context.demos:
                if content_id(c) not in seen:
                    seen.add(content_id(c))
                    total += self.value(q, c)
            out.append(1.0 - total)
        return np.array(out)


class BatchedStub(StubPolicy):
    def loss_contexts(self, query, contexts):
        return np.array([self.loss([query], c)[0] for c in contexts])


class AdditivePolicy:
    """Planted additive utility per candidate key; duplicates (same actions) share one value."""

    def __init__(self, u_by_content, b0=2.0):
        self.u, self.b0 = u_by_content, b0

    def loss(self, query_batch, context):
        ids = {content_id(c) for c in context.demos}
        return np.full(len(query_batch), self.b0 - sum(self.u.get(i, 0.0) for i in ids))


# ----------------------------------------------------------------------------------------- baselines

def test_random_is_reproducible():
    pool, _ = make_world(range(4))
    q = pool[0]
    r1 = RandomRetriever(seed=3).retrieve(q.feats[0], q.proprio[0], q.language, pool, 5, exclude={q.key})
    r2 = RandomRetriever(seed=3).retrieve(q.feats[0], q.proprio[0], q.language, pool, 5, exclude={q.key})
    r3 = RandomRetriever(seed=4).retrieve(q.feats[0], q.proprio[0], q.language, pool, 5, exclude={q.key})
    assert r1.keys == r2.keys and len(set(r1.keys)) == 5 and q.key not in r1.keys
    assert r1.keys != r3.keys
    assert r1.keys == [d.key for d in r1.demos]


def test_similarity_ranks_planted_nearest_first():
    pool, _ = make_world(range(5))
    rng = np.random.default_rng(1)
    query_feats = rng.standard_normal((N_VIEWS, D)).astype(np.float16)
    planted = make_demo(9, 0, rng, np.zeros(D))
    planted.feats[0, 0] = (2.0 * query_feats[0].astype(np.float32)).astype(np.float16)   # same direction
    pool = pool[:7] + [planted] + pool[7:]
    ctx = SimilarityRetriever().retrieve(query_feats, np.zeros(PROPRIO_DIM), "x", pool, 3)
    assert ctx.keys[0] == planted.key
    # The mean-over-first-frames option still finds it when the planted direction holds for 3 frames.
    planted.feats[:3, 0] = planted.feats[0, 0]
    ctx = SimilarityRetriever(n_frames=3).retrieve(query_feats, np.zeros(PROPRIO_DIM), "x", pool, 3)
    assert ctx.keys[0] == planted.key


def test_oracle_returns_only_same_task():
    pool, _ = make_world(range(5), n_demos=4)
    q = pool[5]
    ctx = OracleRetriever().retrieve(q.feats[0], q.proprio[0], q.language, pool, 10, exclude={q.key})
    assert len(ctx.demos) == 3 and all(d.task_name == q.task_name for d in ctx.demos)
    assert q.key not in ctx.keys


# ----------------------------------------------------------------------------------------- kNN floors

def test_knn_copy_reproduces_demo_actions_exactly():
    pool, _ = make_world(range(3), n_demos=2)
    ctx = Context(pool, [d.key for d in pool])
    knn = KNNCopy(k=1)
    knn.reset(ctx, "any")
    for d, t in [(pool[2], 5), (pool[4], 0), (pool[1], T - 3)]:
        out = knn.act(d.feats[t], d.proprio[t])
        assert out.shape == (CHUNK, ACTION_DIM) and out.dtype == np.float32
        np.testing.assert_array_equal(out, next_chunk(d.actions, t))
    # End of demo: padded by repeating the last action.
    np.testing.assert_array_equal(next_chunk(pool[1].actions, T - 3)[3:], np.repeat(pool[1].actions[-1:], CHUNK - 3, 0))
    # k > 1 returns a convex mix of chunks, still the right shape.
    knn8 = KNNCopy(k=4)
    knn8.reset(ctx, "any")
    assert knn8.act(pool[0].feats[3], pool[0].proprio[3]).shape == (CHUNK, ACTION_DIM)


class ZeroPolicy:
    def reset(self, context, language):
        self.reset_called = True

    def act(self, feats, proprio):
        return np.zeros((CHUNK, ACTION_DIM), np.float32)


def test_blend_weight_goes_to_one_as_distance_goes_to_zero():
    pool, _ = make_world(range(2), n_demos=3)
    ctx = Context(pool, [d.key for d in pool])
    blend = RICLBlend(ZeroPolicy(), lam=10.0)
    blend.reset(ctx, "any")
    assert blend.policy.reset_called and blend.d_scale > 0
    d, t = pool[1], 7
    out = blend.act(d.feats[t], d.proprio[t])
    assert blend.last_weight == pytest.approx(1.0)
    np.testing.assert_allclose(out, next_chunk(d.actions, t), atol=1e-6)
    weights = [blend.weight(x) for x in [0.0, 0.01, 0.05, 0.1, 1.0, 10.0]]
    assert weights[0] == 1.0 and all(a > b for a, b in zip(weights, weights[1:4]))
    assert weights[-1] == pytest.approx(np.exp(-10.0))   # distances past the scale are clipped
    far = d.feats[t].astype(np.float32) + 100.0
    out = blend.act(far, d.proprio[t])
    assert blend.last_weight == pytest.approx(np.exp(-10.0)) and np.abs(out).max() < 1e-3


# ----------------------------------------------------------------------------------------- labels

def test_banzhaf_recovers_planted_additive_utility_and_duplicates(tmp_path):
    pool, _ = make_world(range(2), n_demos=5)
    q, cands = pool[0], pool[1:9]
    rng = np.random.default_rng(0)
    planted = rng.uniform(0, 0.5, len(cands))
    policy = AdditivePolicy({content_id(c): u for c, u in zip(cands, planted)})
    rows = label_utility(policy, [q], pool, R=64, candidates={q.key: cands}, out_path=tmp_path / "l.jsonl")
    np.testing.assert_allclose(rows[0]["u"], planted, atol=1e-8)
    np.testing.assert_allclose(rows[0]["gain"], planted, atol=1e-8)
    assert rows[0]["b0"] == pytest.approx(2.0) and rows[0]["r2"] == pytest.approx(1.0)
    saved = [json.loads(line) for line in open(tmp_path / "l.jsonl")]
    assert saved[0]["candidates"] == [c.key for c in cands] and len(saved[0]["masks"]) == 64
    assert label_utility(policy, [q], pool, R=64, candidates={q.key: cands}, out_path=tmp_path / "l.jsonl") == []

    # Duplicates: c0 and a copy of it (new key, same content) substitute for each other.
    dup = Demo(**{**cands[0].__dict__, "demo_index": 99})
    cands2 = cands[:4] + [dup]
    v = 0.4
    policy = AdditivePolicy({content_id(cands[0]): v, content_id(cands[1]): 0.2})
    row = label_utility(policy, [q], pool, R=2048, candidates={q.key: cands2})[0]
    assert row["gain"][0] == pytest.approx(v) and row["gain"][4] == pytest.approx(v)   # single gain: full credit each
    assert row["u"][0] == pytest.approx(v / 2, abs=0.03) and row["u"][4] == pytest.approx(v / 2, abs=0.03)
    assert row["u"][1] == pytest.approx(0.2, abs=0.03)


def test_label_batching_matches_loop_and_refuses_test_suite():
    pool, quality = make_world(range(3), n_demos=6)
    q = pool[0]
    a = label_utility(StubPolicy(quality), [q], pool, M=8, n_similar=4, R=32, seed=1)[0]
    b = label_utility(BatchedStub(quality), [q], pool, M=8, n_similar=4, R=32, seed=1, batch_size=5)[0]
    assert a["candidates"] == b["candidates"] and q.key not in a["candidates"]
    np.testing.assert_allclose(a["u"], b["u"])
    np.testing.assert_allclose(a["gain"], b["gain"])
    r = label_utility(StubPolicy(quality), [q], pool, M=8, R=0, baseline="random", baseline_size=2)[0]
    assert "u" not in r and len(r["baseline"]) == 2 and not set(r["baseline"]) & set(r["candidates"])
    test_q, _ = make_world([7], n_demos=2, suite="libero_10")
    with pytest.raises(ValueError):
        label_utility(StubPolicy(quality), test_q, pool)


# ----------------------------------------------------------------------------------------- retriever

def mean_loss(retriever, policy, queries, pool, k):
    out = []
    for q in queries:
        ctx = retriever.retrieve(q.feats[0], q.proprio[0], q.language, pool, k, exclude={q.key})
        out.append(policy.loss([q], ctx)[0])
    return float(np.mean(out))


def test_loss_trained_retriever_trains_and_beats_random():
    train_pool, q_train = make_world(range(10), n_demos=8, seed=0)
    test_pool, q_test = make_world(range(10, 16), n_demos=8, seed=1)    # held-out tasks
    quality = q_train | q_test
    policy = StubPolicy(quality)
    rows = label_utility(policy, train_pool, train_pool, M=12, n_similar=4, R=48, seed=0,
                         allow_test_suite=True)   # synthetic task ids, not the registered split
    by_key = {d.key: d for d in train_pool}
    tau = tau_from_labels(rows, "u")
    data = build_training_set(rows, by_key, "u", tau)
    torch.manual_seed(0)
    model, curve = train_set_retriever(data, epochs=150, batch=32, lr=1e-3, d=64, heads=4)
    assert curve[-1]["train_kl"] < curve[0]["train_kl"]
    k = 2
    trained = mean_loss(LossTrainedRetriever(model, M=12, n_similar=4), policy, test_pool, test_pool, k)
    rand = mean_loss(RandomRetriever(0), policy, test_pool, test_pool, k)
    sim = mean_loss(SimilarityRetriever(), policy, test_pool, test_pool, k)
    oracle = mean_loss(OracleRetriever(0), policy, test_pool, test_pool, k)
    print(f"stub loss at k={k}: trained {trained:.3f}  similarity {sim:.3f}  random {rand:.3f}  oracle {oracle:.3f}")
    assert trained < rand - 0.2
    assert trained < sim       # the stub rewards demo quality, which similarity cannot see
