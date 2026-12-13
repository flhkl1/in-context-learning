"""Loop logic of vla_icl.rollout against a fake env with LIBERO's single-env interface (CPU, no LIBERO needed)."""
import importlib.util
import json
import math

import numpy as np
import pytest

from vla_icl import rollout
from vla_icl.rollout import DUMMY_ACTION, NUM_STEPS_WAIT, ChunkExecutor, SerialVecEnv, evaluate
from vla_icl.schema import ACTION_DIM, CHUNK, MAX_STEPS, N_VIEWS, PROPRIO_DIM, Context

D = 4


class FakeEnv:
    """reset / seed / set_init_state / step(action) -> (obs, reward, done, info), like OffScreenRenderEnv.
    The init state is an int: the number of policy steps after settling at which the task succeeds (-1 = never)."""

    def __init__(self):
        self.actions, self.n_steps, self.seed_val = [], 0, None

    def seed(self, s):
        self.seed_val = s

    def reset(self):
        self.n_steps, self.actions = 0, []
        return self._obs()

    def set_init_state(self, s):
        self.succeed_at = int(s)
        return self._obs()

    def _obs(self):
        img = np.full((8, 8, 3), self.n_steps % 255, np.uint8)
        return {"agentview_image": img, "robot0_eye_in_hand_image": img,
                "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0, 0, 0, 1.0]),
                "robot0_gripper_qpos": np.zeros(2), "step": self.n_steps}

    def step(self, a):
        self.actions.append(np.array(a, dtype=np.float32))
        self.n_steps += 1
        done = self.succeed_at >= 0 and self.n_steps >= NUM_STEPS_WAIT + self.succeed_at
        return self._obs(), 0.0, done, {}


class FakeBackend:
    def __init__(self, init_states, n_tasks=2):
        self.inits, self.n = np.asarray(init_states), n_tasks
        self.venvs = []

    def task(self, suite, task_id):
        return f"task{task_id}", f"do task {task_id}"

    def init_states(self, suite, task_id):
        return self.inits

    def make_vec_env(self, suite, task_id, n):
        v = SerialVecEnv([FakeEnv() for _ in range(n)])
        self.venvs.append(v)
        return v


class ChunkPolicy:
    """Returns chunks whose action[:, 0] = call index * 100 + position, so the executed actions reveal the schedule."""
    name = "chunkpol"

    def __init__(self, log):
        self.log, self.calls = log, 0

    def reset(self, context, language):
        self.calls = 0
        self.log.append(("reset", list(context.keys), language))

    def act(self, feats, proprio):
        assert feats.shape == (N_VIEWS, D) and proprio.shape == (PROPRIO_DIM,)
        c = np.zeros((CHUNK, ACTION_DIM), np.float32)
        c[:, 0] = self.calls * 100 + np.arange(CHUNK)
        self.calls += 1
        self.log.append(("act",))
        return c


class FakeRetriever:
    name = "fakeret"

    def __init__(self):
        self.calls = []

    def retrieve(self, query_feats, query_proprio, language, pool, k, exclude=()):
        self.calls.append((query_feats.shape, query_proprio.shape, k))
        return Context(demos=pool[:k], keys=[f"key{i}" for i in range(k)])


class FakeOracle(FakeRetriever):
    def retrieve(self, query_feats, query_proprio, language, pool, k, exclude=(), task_name=None):
        self.calls.append(task_name)
        return Context(demos=[], keys=[task_name])


def encode(images):
    assert images.dtype == np.uint8 and images.shape[1] == N_VIEWS
    encode.batches.append(len(images))
    return np.zeros((len(images), N_VIEWS, D), np.float16)


def run(tmp_path, inits=(3,), episodes=1, n_envs=1, k=0, retriever=None, out="r.jsonl", **kw):
    log, backend = [], FakeBackend(inits)
    encode.batches = []
    rows = evaluate(lambda: ChunkPolicy(log), retriever, ["d0", "d1", "d2"], "libero_10", [0], episodes, k, 7,
                    str(tmp_path / out) if out else None, n_envs=n_envs, encode_fn=encode, backend=backend,
                    verbose=False, **kw)
    return rows, log, backend


def executed(backend):
    return backend.venvs[0].envs[0].actions


def test_settling_then_full_chunks(tmp_path):
    rows, log, b = run(tmp_path, inits=(20,))
    acts = np.array(executed(b))
    assert np.allclose(acts[:NUM_STEPS_WAIT], DUMMY_ACTION)
    pol = acts[NUM_STEPS_WAIT:, 0]
    assert len(pol) == 20 and rows[0]["steps"] == 20 and rows[0]["success"]
    expect = [(t // CHUNK) * 100 + t % CHUNK for t in range(20)]
    assert pol.tolist() == expect
    assert sum(1 for e in log if e[0] == "act") == math.ceil(20 / CHUNK)


def test_replan_every_three(tmp_path):
    rows, log, b = run(tmp_path, inits=(10,), replan=3)
    pol = np.array(executed(b))[NUM_STEPS_WAIT:, 0]
    assert pol.tolist() == [(t // 3) * 100 + t % 3 for t in range(10)]


def test_step_limit_and_failure(tmp_path):
    rows, _, b = run(tmp_path, inits=(-1,))
    assert rows[0]["success"] is False and rows[0]["steps"] == MAX_STEPS["libero_10"]
    assert len(executed(b)) == MAX_STEPS["libero_10"] + NUM_STEPS_WAIT
    rows, _, _ = run(tmp_path, inits=(-1,), max_steps=17, out="r2.jsonl")
    assert rows[0]["steps"] == 17


def test_jsonl_schema_and_retrieval(tmp_path):
    ret = FakeRetriever()
    rows, log, _ = run(tmp_path, inits=(5, 6), episodes=3, k=2, retriever=ret)
    lines = [json.loads(l) for l in open(tmp_path / "r.jsonl")]
    assert lines == rows and len(lines) == 3
    need = {"suite", "task", "task_id", "episode", "init_index", "seed", "env_seed", "k", "retrieved", "success",
            "steps", "wall_s", "policy", "retriever"}
    assert need <= set(lines[0])
    assert [r["init_index"] for r in sorted(lines, key=lambda r: r["episode"])] == [0, 1, 0]   # cycles init states
    assert all(r["retrieved"] == ["key0", "key1"] and r["policy"] == "chunkpol" and r["retriever"] == "fakeret"
               for r in lines)
    assert ret.calls == [((N_VIEWS, D), (PROPRIO_DIM,), 2)] * 3
    assert [e for e in log if e[0] == "reset"][0] == ("reset", ["key0", "key1"], "do task 0")


def test_k0_skips_retriever(tmp_path):
    ret = FakeRetriever()
    rows, _, _ = run(tmp_path, k=0, retriever=ret)
    assert ret.calls == [] and rows[0]["retrieved"] == []


def test_resume_skips_done_episodes(tmp_path):
    run(tmp_path, episodes=3)
    with open(tmp_path / "r.jsonl", "a") as f:
        f.write('{"suite": "libero_10", "trunc')          # a crash mid-write
    rows, _, _ = run(tmp_path, episodes=5)
    assert sorted(r["episode"] for r in rows) == [3, 4]
    rows, _, b = run(tmp_path, episodes=5)
    assert rows == [] and b.venvs == []
    rows, _, _ = run(tmp_path, episodes=5, k=1, retriever=FakeRetriever())   # other config: not skipped
    assert len(rows) == 5


def test_parallel_matches_serial_and_batches(tmp_path):
    inits = (3, 11, 25, 2, -1)
    r1, _, _ = run(tmp_path, inits=inits, episodes=7, n_envs=1, out="a.jsonl", max_steps=40)
    r3, _, b = run(tmp_path, inits=inits, episodes=7, n_envs=3, out="b.jsonl", max_steps=40)
    key = lambda r: (r["episode"], r["success"], r["steps"], r["init_index"], r["env_seed"])
    assert sorted(map(key, r1)) == sorted(map(key, r3))
    assert max(encode.batches) > 1                          # encoder called on several envs at once
    assert b.venvs[0].n == 3


def test_temporal_ensembling():
    ex = ChunkExecutor(replan=1, ensemble=0.5)
    ex.add(np.full((CHUNK, ACTION_DIM), 1.0))
    assert np.allclose(ex.next_action(), 1.0)
    assert ex.needs_chunk()
    ex.add(np.full((CHUNK, ACTION_DIM), 3.0))
    w = np.exp(-0.5 * np.arange(2))                         # oldest chunk weighted most
    assert np.allclose(ex.next_action(), (w * [1.0, 3.0]).sum() / w.sum())
    # chunks expire after CHUNK steps
    ex2 = ChunkExecutor(replan=CHUNK, ensemble=0.1)
    ex2.add(np.zeros((CHUNK, ACTION_DIM)))
    for _ in range(CHUNK):
        assert not ex2.needs_chunk() or ex2.t == 0
        ex2.next_action()
    assert ex2.needs_chunk() and ex2._live() == []


def test_ensemble_in_loop(tmp_path):
    rows, log, b = run(tmp_path, inits=(4,), replan=1, ensemble=0.01)
    pol = np.array(executed(b))[NUM_STEPS_WAIT:, 0]
    assert sum(1 for e in log if e[0] == "act") == 4
    # step t averages chunk j's entry (t - j) * 1 + 100j over j <= t
    for t in range(4):
        vals = np.array([100 * j + (t - j) for j in range(t + 1)])
        w = np.exp(-0.01 * np.arange(t + 1))
        assert np.isclose(pol[t], (w * vals).sum() / w.sum(), atol=1e-3)


def test_oracle_gets_task_name(tmp_path):
    ret = FakeOracle()
    rows, _, _ = run(tmp_path, k=1, retriever=ret)
    assert ret.calls == ["task0"] and rows[0]["retrieved"] == ["task0"]


def test_proprio_matches_dataset_definition():
    s = math.sin(math.pi / 4)   # 90 degrees about z, quat xyzw
    obs = {"robot0_eef_pos": [1, 2, 3], "robot0_eef_quat": [0, 0, s, s], "robot0_gripper_qpos": [0.04, -0.04]}
    p = rollout.obs_to_proprio(obs)
    assert p.shape == (PROPRIO_DIM,) and p.dtype == np.float32
    assert np.allclose(p, [1, 2, 3, 0, 0, math.pi / 2, 0.04, -0.04], atol=1e-6)


class FakeEncoder:
    def encode(self, images):
        return images.reshape(len(images), -1)[:, :D].astype(np.float16)


def test_encode_fn_rotates_like_the_store():
    from vla_icl.data import encode_views
    imgs = np.random.default_rng(0).integers(0, 255, (3, N_VIEWS, 6, 6, 3), dtype=np.uint8)
    f = rollout.make_encode_fn(FakeEncoder())(imgs)
    assert f.shape == (3, N_VIEWS, D)
    assert np.array_equal(f, encode_views(FakeEncoder(), imgs[:, 0], imgs[:, 1]))
    assert np.array_equal(f[:, 0], imgs[:, 0, ::-1, ::-1].reshape(3, -1)[:, :D])   # 180-degree rotation


@pytest.mark.skipif(importlib.util.find_spec("libero") is None, reason="LIBERO not installed")
def test_real_libero_noop_episode(tmp_path):
    rows = evaluate(lambda: rollout.NoopPolicy(), None, [], "libero_10", [0], 2, 0, 7, str(tmp_path / "x.jsonl"),
                    n_envs=2, encode_fn=lambda x: np.zeros((*x.shape[:2], 1), np.float16), max_steps=30)
    assert len(rows) == 2 and all(r["steps"] == 30 and not r["success"] for r in rows)


def test_real_knn_policy_and_random_retriever(tmp_path):
    import copy
    from vla_icl.knn import KNNCopy
    from vla_icl.retrievers import RandomRetriever
    from vla_icl.schema import Demo
    rng = np.random.default_rng(0)
    pool = [Demo("libero_10", "t", "l", 0, i, rng.normal(size=(30, N_VIEWS, D)).astype(np.float16),
                 rng.normal(size=(30, PROPRIO_DIM)).astype(np.float32),
                 rng.uniform(-1, 1, (30, ACTION_DIM)).astype(np.float32)) for i in range(5)]
    base = KNNCopy()
    rows = evaluate(lambda: copy.copy(base), RandomRetriever(0), pool, "libero_10", [0, 1], 3, 2, 7,
                    str(tmp_path / "k.jsonl"), n_envs=2, encode_fn=encode, backend=FakeBackend((-1, 12)),
                    max_steps=20, verbose=False)
    assert len(rows) == 6 and all(len(r["retrieved"]) == 2 and r["policy"] == "KNNCopy" for r in rows)
    assert all(r["retriever"] == "random" and r["retriever_id"] == "RandomRetriever" and r["arm"] == "knn"
               for r in rows)


# ----------------------------------------------------------------------------------------------- RICL blend
def _demos(n=3, T=30, seed=0):
    from vla_icl.schema import Demo
    rng = np.random.default_rng(seed)
    return [Demo("libero_90", "t", "l", 0, i, (10 * rng.normal(size=(T, N_VIEWS, D))).astype(np.float16),
                 rng.normal(size=(T, PROPRIO_DIM)).astype(np.float32),
                 rng.uniform(-1, 1, (T, ACTION_DIM)).astype(np.float32)) for i in range(n)]


class ConstPolicy:
    def __init__(self, value=0.5):
        self.value, self.steps = value, []

    def reset(self, context, language):
        pass

    def set_step(self, t):
        self.steps.append(t)

    def act(self, feats, proprio):
        return np.full((CHUNK, ACTION_DIM), self.value, np.float32)


def test_blend_copies_the_neighbour_on_a_demo_state():
    from vla_icl.knn import RICLBlend, next_chunk
    demos = _demos()
    b = RICLBlend(ConstPolicy())
    b.reset(Context(demos=demos, keys=[]), "")
    d, t = demos[1], 12
    out = b.act(d.feats[t], d.proprio[t])                     # query = a context step: d = 0, w = 1
    assert b.last_weight == 1.0
    assert np.allclose(out, next_chunk(d.actions, t))


def test_blend_returns_the_policy_far_from_the_demos():
    from vla_icl.knn import RICLBlend
    demos = _demos()
    far = np.full((N_VIEWS, D), 1e3, np.float32)
    b = RICLBlend(ConstPolicy(0.5))                          # lambda = 10: d clipped to 1, w = exp(-10)
    b.reset(Context(demos=demos, keys=[]), "")
    out = b.act(far, np.zeros(PROPRIO_DIM))
    assert np.isclose(b.last_weight, np.exp(-10.0)) and np.allclose(out, 0.5, atol=1e-3)
    b = RICLBlend(ConstPolicy(0.5), lam=100.0)               # w -> 0: exactly the policy
    b.reset(Context(demos=demos, keys=[]), "")
    assert np.allclose(b.act(far, np.zeros(PROPRIO_DIM)), 0.5)


def test_blend_weight_in_between_and_set_step():
    from vla_icl.knn import RICLBlend, next_chunk
    demos = _demos()
    inner = ConstPolicy(0.0)
    b = RICLBlend(inner, d_scale=1e6)                        # fixed scale: w = exp(-10 d / 1e6)
    b.reset(Context(demos=demos, keys=[]), "")
    d, t = demos[0], 5
    q = d.feats[t].astype(np.float32).copy()
    q[0, 0] += 3e4                                           # d = 3e4 -> w = exp(-0.3), if still the nearest
    b.set_step(4)
    out = b.act(q, d.proprio[t])
    w = b.last_weight
    assert 0 < w < 1 and inner.steps == [4]
    _, a_nn = b.index.nearest(q[0])
    assert np.allclose(out, w * a_nn)                        # the policy's chunk is 0 here


# ----------------------------------------------------------------------------------------------- counterfactual
class FollowEnv(FakeEnv):
    """FakeEnv whose step info carries "follow" like GoalProbeEnv: the other task's goal holds from policy step
    `follow_at` on (None = it cannot be checked)."""

    def __init__(self, follow_at):
        super().__init__()
        self.follow_at = follow_at

    def step(self, a):
        obs, r, done, info = super().step(a)
        f = None if self.follow_at is None else self.n_steps >= NUM_STEPS_WAIT + self.follow_at
        return obs, r, done, {"follow": f}


class FollowBackend(FakeBackend):
    def __init__(self, init_states, follow_at):
        super().__init__(init_states)
        self.follow_at, self.follow_tasks = follow_at, []

    def make_vec_env(self, suite, task_id, n, follow_task=None):
        self.follow_tasks.append((task_id, follow_task))
        v = SerialVecEnv([FollowEnv(self.follow_at) for _ in range(n)])
        self.venvs.append(v)
        return v


def run_cf(tmp_path, follow_at, inits=(-1, 5), out="cf.jsonl", condition="counterfactual", context_tasks={0: 1}):
    log, backend, ret = [], FollowBackend(inits, follow_at), FakeOracle()
    rows = evaluate(lambda: ChunkPolicy(log), ret, ["d0"], "libero_90", [0], 2, 3, 7, str(tmp_path / out), n_envs=2,
                    encode_fn=encode, backend=backend, verbose=False, max_steps=30, condition=condition,
                    context_tasks=context_tasks)
    return rows, backend, ret, log


def test_counterfactual_uses_the_other_tasks_demos_and_logs_follow(tmp_path):
    rows, backend, ret, log = run_cf(tmp_path, follow_at=3)
    assert backend.follow_tasks == [(0, 1)]                 # A's env, B's goal checked in it
    assert ret.calls == ["task1", "task1"]                  # the oracle is asked for B's demos
    assert all(e[2] == "do task 0" for e in log if e[0] == "reset")
    rows = sorted(rows, key=lambda r: r["episode"])
    assert [(r["success"], r["follow"]) for r in rows] == [(False, True), (True, True)]
    assert all(r["condition"] == "counterfactual" and r["context_task"] == "task1" and r["context_task_id"] == 1
               and r["retrieved"] == ["task1"] and r["task"] == "task0" for r in rows)


def test_follow_is_sticky_false_or_null(tmp_path):
    rows, *_ = run_cf(tmp_path, follow_at=25, inits=(-1, 5))
    rows = sorted(rows, key=lambda r: r["episode"])
    assert [r["follow"] for r in rows] == [True, False]     # reached at step 25 (of 30); A succeeded at 5 first
    rows, *_ = run_cf(tmp_path, follow_at=None, out="n.jsonl")
    assert all(r["follow"] is None for r in rows)


def test_counterfactual_rows_resume_apart_from_matched(tmp_path):
    rows, *_ = run_cf(tmp_path, follow_at=3)
    assert len(rows) == 2
    rows, *_ = run_cf(tmp_path, follow_at=3)
    assert rows == []
    rows, *_ = run_cf(tmp_path, follow_at=3, condition="matched", context_tasks=None)   # same file, other condition
    assert len(rows) == 2 and all("follow" not in r for r in rows)


def test_counterfactual_needs_a_task_aware_retriever(tmp_path):
    with pytest.raises(AssertionError):
        evaluate(lambda: ChunkPolicy([]), FakeRetriever(), ["d0"], "libero_90", [0], 1, 3, 7, None,
                 encode_fn=encode, backend=FollowBackend((5,), 3), verbose=False, condition="counterfactual",
                 context_tasks={0: 1})


class FakeDomain:
    def __init__(self, names, true):
        self.object_states_dict = dict.fromkeys(names)
        self.true = set(true)

    def _eval_predicate(self, pred):
        return tuple(pred) in self.true


class FakeControlEnv(FakeEnv):
    def __init__(self, dom):
        super().__init__()
        self.env = dom


def test_goal_probe_env_checks_the_other_goal():
    goal = [["on", "bowl_1", "plate_1"], ["open", "drawer_1"]]
    dom = FakeDomain(["bowl_1", "plate_1", "drawer_1"], true=[("on", "bowl_1", "plate_1")])
    env = rollout.GoalProbeEnv(FakeControlEnv(dom), goal)
    env.reset()
    env.set_init_state(-1)                                   # passed through to the wrapped env
    assert env.step(np.zeros(ACTION_DIM))[3]["follow"] is False
    dom.true.add(("open", "drawer_1"))
    assert env.step(np.zeros(ACTION_DIM))[3]["follow"] is True
    missing = rollout.GoalProbeEnv(FakeControlEnv(FakeDomain(["bowl_1"], [])), goal)
    missing.reset()
    missing.set_init_state(-1)
    assert missing.step(np.zeros(ACTION_DIM))[3]["follow"] is None


def test_counterfactual_cli(tmp_path):
    """--condition counterfactual through the CLI: the registered A -> B map, oracle only."""
    from vla_icl.schema import COUNTERFACTUAL_TASKS, TEST_TASKS
    a_task = TEST_TASKS[0]

    class B(FollowBackend):
        def task(self, suite, task_id):
            return f"task{task_id}", f"do task {task_id}"

    backend = B((5,), 2)
    rows = rollout.main(["--policy", "none", "--retriever", "oracle", "--k", "3", "--condition", "counterfactual",
                         "--task-ids", str(a_task), "--episodes", "1", "--n-envs", "1", "--device", "cpu",
                         "--out", str(tmp_path / "c.jsonl")], backend=backend, encode_fn=encode)
    assert backend.follow_tasks == [(a_task, COUNTERFACTUAL_TASKS[a_task])]
    assert rows[0]["condition"] == "counterfactual" and rows[0]["retriever"] == "oracle" and rows[0]["follow"]
    with pytest.raises(AssertionError):
        rollout.main(["--policy", "none", "--retriever", "similarity", "--k", "3", "--condition", "counterfactual",
                      "--task-ids", str(a_task), "--episodes", "1", "--device", "cpu"], backend=backend,
                     encode_fn=encode)
