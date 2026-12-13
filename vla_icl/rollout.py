"""Closed-loop evaluation in the LIBERO simulator (bead vla-1ou): policies given k retrieved demos.

    python -m vla_icl.rollout --policy ckpt --ckpt CKPT --retriever NAME --k 3 --pool data/features/libero_90.h5 \
        --episodes 25 --init-start 10 --out results/x.jsonl
    python -m vla_icl.rollout --policy blend --ckpt CKPT --retriever similarity --k 3 --pool ... # REGENT/RICL blend
    python -m vla_icl.rollout --replay-demo --suite libero_10 --task-ids 0 1 --demos 0 1   # env/dataset alignment check
    python -m vla_icl.rollout --policy ckpt --ckpt CKPT --retriever oracle --k 3 --condition counterfactual \
        --episodes 10 --init-start 10 --pool ... --out ...      # A's env, demos of scene-mate B; logs `follow`

Rows name the arm and retriever in vla_icl.analysis's vocabulary (`arm`, `retriever`, `condition`, `init`);
`policy` (checkpoint or class) and `retriever_id` (class or file) keep the raw names, and with `seed`, `k` and
`condition` they are the resume key.

Protocol, matching the LIBERO and openpi eval scripts:
  * init states: benchmark.get_task_init_states(task_id), episode e uses init state (init_start + e) % n_init.
  * defaults follow the registered split (schema.py): suite libero_90, tasks TEST_TASKS, and a pool restricted to the
    retrieval library (data.in_library: training-task demos + demos POOL_DEMOS of validation/test tasks).
  * settling: 10 no-op steps [0,0,0,0,0,0,-1] before the policy acts (openpi examples/libero/main.py,
    num_steps_wait=10; LIBERO's own lifelong/metric.py uses 5 zero actions). Not counted in `steps`.
  * step limit: schema.MAX_STEPS[suite] policy steps. Success = the env's `done` (LIBERO sets done = _check_success()).
  * env.seed(seed + episode) before each episode, so an episode's outcome does not depend on n_envs or scheduling
    (openpi notes the seed moves objects even with a fixed init state; LIBERO's env.seed is np.random.seed).
  * camera resolution 128x128, the resolution LIBERO's official HDF5 datasets were rendered at
    (scripts/create_dataset.py: camera_heights=camera_widths=128). openpi uses 256 because it trains on a re-rendered set.

Observation mapping, env obs key -> official dataset obs key (LIBERO scripts/create_dataset.py):
  agentview_image          -> agentview_rgb      (stored exactly as rendered, OpenGL convention: upside down)
  robot0_eye_in_hand_image -> eye_in_hand_rgb    (stored exactly as rendered)
  robot0_eef_pos           -> ee_pos   (3)
  quat2axisangle(robot0_eef_quat) -> ee_ori (3)  (robosuite transform_utils.quat2axisangle, quat in xyzw)
  robot0_gripper_qpos      -> gripper_states (2)
Env frames thus have the dataset's orientation. Both go through data.encode_views (180-degree rotation, data.orient,
then FrozenEncoder) and data.proprio_from_env_obs, so the rollout cannot drift from the feature store; this module
never flips or resizes by itself. (openpi likewise flips both axes, img[::-1, ::-1].)
Dataset quirk: create_dataset.py appends the obs returned by env.step(a_t) next to a_t, so dataset obs[t] is seen
AFTER actions[t] (one 20 Hz step late), and it drops the first 5 steps of each raw demo. --replay-demo measures it.

Throughput: one vector env (SubprocVectorEnv) per task with n_envs workers; a finished slot is refilled with the next
episode at once. Encoder and policy calls are batched over the slots that need a new chunk this step.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from vla_icl.analysis import policy_arm, policy_label, retriever_label
from vla_icl.schema import ACTION_DIM, CHUNK, MAX_STEPS, SPLIT_SUITE, TEST_TASKS, Context

NUM_STEPS_WAIT = 10
DUMMY_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)
ENV_RESOLUTION = 128
IMAGE_KEYS = ("agentview_image", "robot0_eye_in_hand_image")   # order = schema views (agentview, wrist)


# ----------------------------------------------------------------------------------------------- observations
def obs_to_proprio(obs: dict) -> np.ndarray:
    """ee_pos(3) ee_ori(3, axis-angle) gripper_states(2): data.proprio_from_env_obs, the store's own definition."""
    from vla_icl.data import proprio_from_env_obs
    return proprio_from_env_obs(obs)


def obs_to_views(obs: dict) -> np.ndarray:
    """uint8 [N_VIEWS, H, W, 3], raw as rendered (the orientation of the dataset's agentview_rgb / eye_in_hand_rgb)."""
    return np.stack([obs[k] for k in IMAGE_KEYS])


def make_encode_fn(encoder):
    """encode_fn(raw images uint8 [B, N_VIEWS, H, W, 3]) -> float16 [B, N_VIEWS, D] through data.encode_views,
    the same rotation + encoder path the feature store was built with."""
    from vla_icl.data import encode_views

    def encode_fn(images):
        return encode_views(encoder, images[:, 0], images[:, 1])
    return encode_fn


def default_encode_fn(encoder_name: str | None = None, device: str = "cuda"):
    from vla_icl.data import FrozenEncoder
    kw = {} if encoder_name is None else {"name": encoder_name}
    return make_encode_fn(FrozenEncoder(device=device, **kw))


# ----------------------------------------------------------------------------------------------- envs
class SerialVecEnv:
    """Slot API over a list of single envs (reset/seed/set_init_state/step). Used for tests and n_envs=1."""

    def __init__(self, envs):
        self.envs = list(envs)
        self.n = len(self.envs)

    def start(self, i, init_state, seed):
        env = self.envs[i]
        if hasattr(env, "seed"):
            env.seed(seed)
        env.reset()
        return env.set_init_state(init_state)

    def step(self, actions, ids):
        obs, dones, infos = [], [], []
        for a, i in zip(actions, ids):
            o, _, d, info = self.envs[i].step(np.asarray(a))
            obs.append(o)
            dones.append(bool(d))
            infos.append(info or {})
        return obs, dones, infos

    def close(self):
        for e in self.envs:
            if hasattr(e, "close"):
                e.close()


class GoalProbeEnv:
    """Wraps one env and, after every step, checks another task's goal predicates in it (counterfactual test).
    info["follow"] is True when every predicate of `goal` holds now, or None when the goal names an object that
    is not in this env (then it cannot be checked). `goal` is a BDDL goal_state list such as
    [["on", "akita_black_bowl_1", "plate_1"], ["open", "wooden_cabinet_1_top_region"]], evaluated with the
    env's own BDDL predicate code, the same code LIBERO's _check_success uses for the env's own goal.
    Everything else is passed through to the wrapped env."""

    def __init__(self, env, goal):
        self._env = env
        self._dom = getattr(env, "env", env)        # OffScreenRenderEnv keeps the BDDL domain env in .env
        names = {n for pred in goal for n in pred[1:]}
        self._goal = list(goal) if names <= set(self._dom.object_states_dict) else None

    def goal_holds(self):
        if self._goal is None:
            return None
        return all(bool(self._dom._eval_predicate(pred)) for pred in self._goal)

    def step(self, action):
        obs, rew, done, info = self._env.step(action)
        info = dict(info or {})
        info["follow"] = self.goal_holds()
        return obs, rew, done, info

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_env", "_dom", "_goal"):
            raise AttributeError(name)
        return getattr(self._env, name)


def _make_libero_env(env_args, follow_goal=None):
    from libero.libero.envs import OffScreenRenderEnv
    env = OffScreenRenderEnv(**env_args)
    return env if follow_goal is None else GoalProbeEnv(env, follow_goal)


class LiberoVecEnv:
    """Slot API over libero.libero.envs.SubprocVectorEnv (one worker process per slot). With follow_goal, every
    env is a GoalProbeEnv and step() infos carry "follow"."""

    def __init__(self, env_args: dict, n: int, follow_goal=None):
        from libero.libero.envs import DummyVectorEnv, SubprocVectorEnv
        cls = SubprocVectorEnv if n > 1 else DummyVectorEnv
        self.venv = cls([lambda: _make_libero_env(env_args, follow_goal) for _ in range(n)])
        self.n = n

    def start(self, i, init_state, seed):
        self.venv.workers[i].seed(seed)
        self.venv.reset(id=[i])
        return self.venv.set_init_state(init_state[None], id=[i])[0]

    def step(self, actions, ids):
        obs, _, done, info = self.venv.step(np.asarray(actions), id=list(ids))
        return list(obs), [bool(d) for d in done], [dict(x) if x else {} for x in info]

    def close(self):
        self.venv.close()


class LiberoBackend:
    """Tasks, official init states and vector envs from the installed LIBERO package."""

    def __init__(self, resolution: int = ENV_RESOLUTION):
        from libero.libero import benchmark
        self.resolution = resolution
        self._suites = {}
        self._bench = benchmark.get_benchmark_dict()

    def suite(self, name):
        if name not in self._suites:
            self._suites[name] = self._bench[name]()
        return self._suites[name]

    def task(self, suite, task_id):
        """-> (task_name, language)"""
        t = self.suite(suite).get_task(task_id)
        return t.name, t.language

    def n_tasks(self, suite):
        return self.suite(suite).n_tasks

    def init_states(self, suite, task_id):
        # LIBERO's get_task_init_states calls torch.load with the PyTorch>=2.6 default weights_only=True,
        # which rejects its numpy init files. They ship with the official LIBERO repo, so load them directly.
        import torch
        from libero.libero import get_libero_path
        t = self.suite(suite).get_task(task_id)
        path = os.path.join(get_libero_path("init_states"), t.problem_folder, t.init_states_file)
        return np.asarray(torch.load(path, weights_only=False))

    def env_args(self, suite, task_id):
        from libero.libero import get_libero_path
        t = self.suite(suite).get_task(task_id)
        return {"bddl_file_name": os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
                "camera_heights": self.resolution, "camera_widths": self.resolution}

    def goal_state(self, suite, task_id):
        """The task's BDDL goal predicates, as LIBERO's env parses them (parsed_problem["goal_state"])."""
        from libero.libero.envs import bddl_utils
        return bddl_utils.robosuite_parse_problem(self.env_args(suite, task_id)["bddl_file_name"])["goal_state"]

    def make_vec_env(self, suite, task_id, n, follow_task=None):
        """follow_task: another task of the suite whose goal is checked in this task's envs (info["follow"])."""
        goal = None if follow_task is None else self.goal_state(suite, follow_task)
        return LiberoVecEnv(self.env_args(suite, task_id), n, goal)


# ----------------------------------------------------------------------------------------------- action chunks
class ChunkExecutor:
    """Replan every `replan` steps; act from the newest chunk, or with ACT-style temporal ensembling over all chunks
    covering the current step, weights exp(-m * i) with i = 0 the OLDEST prediction (Zhao et al. 2023)."""

    def __init__(self, replan: int = CHUNK, ensemble: float | None = None):
        assert replan >= 1
        self.replan, self.m = replan, ensemble
        self.t, self.chunks = 0, deque()   # (t0, chunk [L, ACTION_DIM])

    def needs_chunk(self) -> bool:
        return self.t % self.replan == 0 or not self._live()

    def add(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1, ACTION_DIM)
        assert len(chunk) >= min(self.replan, CHUNK) or self.m is not None, \
            f"replan={self.replan} but policy returned {len(chunk)} actions"
        self.chunks.append((self.t, chunk))

    def _live(self):
        while self.chunks and self.chunks[0][0] + len(self.chunks[0][1]) <= self.t:
            self.chunks.popleft()
        return [(t0, c) for t0, c in self.chunks if t0 + len(c) > self.t]

    def next_action(self) -> np.ndarray:
        live = self._live()
        assert live, "no chunk covers this step"
        if self.m is None:
            t0, c = live[-1]
            a = c[self.t - t0]
        else:
            acts = np.stack([c[self.t - t0] for t0, c in live])
            w = np.exp(-self.m * np.arange(len(acts)))
            a = (w[:, None] * acts).sum(0) / w.sum()
        self.t += 1
        return a.astype(np.float32)


# ----------------------------------------------------------------------------------------------- evaluation
def _name(obj, default="none"):
    if obj is None:
        return default
    return getattr(obj, "name", None) or type(obj).__name__


def _row_key(r):
    # rows written before `retriever_id` existed kept the raw retriever name in `retriever`
    return (r["suite"], r["task_id"], r["episode"], r["seed"], r["k"], r["policy"],
            r.get("retriever_id", r["retriever"]), r.get("condition", "matched"))


def read_done(out_jsonl):
    """Keys of episodes already written; tolerates a truncated last line from a crash."""
    done = set()
    if out_jsonl and os.path.exists(out_jsonl):
        with open(out_jsonl) as f:
            for line in f:
                try:
                    done.add(_row_key(json.loads(line)))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


@dataclass
class _Slot:
    episode: int
    init_index: int
    env_seed: int
    policy: object
    ex: ChunkExecutor
    obs: dict
    t0: float
    settle: int = 0
    keys: list = field(default_factory=list)
    started: bool = False
    frames: list | None = None
    follow: bool | None = None     # counterfactual: the context task's goal held at some policy step


def _act_batch(policies, feats, proprio):
    """Batched policy call if the policy class offers act_batch(policies, feats [B,V,D], proprio [B,P]) -> [B,L,A]."""
    fn = getattr(type(policies[0]), "act_batch", None)
    if fn is not None and len(policies) > 1:
        return list(fn(policies, feats, proprio))
    return [p.act(f, q) for p, f, q in zip(policies, feats, proprio)]


def evaluate(policy_factory, retriever, pool, suite, task_ids, episodes_per_task, k, seed, out_jsonl,
             video_dir=None, n_envs=8, *, replan=CHUNK, ensemble=None, encode_fn=None, backend=None,
             num_steps_wait=NUM_STEPS_WAIT, max_steps=None, videos_per_task=2, policy_name=None,
             retriever_name=None, verbose=True, init_start=0, arm=None, condition="matched", train_seed=None,
             context_tasks=None):
    """Run episodes_per_task closed-loop episodes on each task, appending one JSONL row per episode.

    policy_factory() -> a fresh policy (schema interface). One instance per env slot, so per-episode state in
      reset() must not be shared; for a big model return shallow copies sharing the weights.
    retriever: retrievers.py interface retrieve(query_feats [V,D], query_proprio [P], language, pool, k) -> Context,
      or None (then k must be 0). Called once per episode, after settling, on the first policy observation.
      A retriever whose retrieve() takes task_name (OracleRetriever) is given the true task name.
    encode_fn(images uint8 [B,V,H,W,3]) -> float16 [B,V,D]; default data.FrozenEncoder via make_encode_fn.
    backend: LiberoBackend-like (task, init_states, make_vec_env); default LiberoBackend().
    arm: analysis name of the policy (bc, knn, blend, xattn_adh, ...); default from the policy's `arm`
      attribute or its name (analysis.policy_label). The retriever's analysis name comes from its `label`
      attribute or analysis.retriever_label(its name). condition and train_seed are logged as given.
    context_tasks: {task_id A: task_id B} for the counterfactual test. On task A the retriever (it must take
      task_name, i.e. the oracle) is given B's task name, so the context holds B's demos, while the env is A's.
      The backend's make_vec_env(suite, A, n, follow_task=B) must return envs whose step info carries "follow"
      (B's goal holds now, or None if B's goal names objects not in A's scene). Rows get context_task(_id) and
      follow = True if B's goal held at any policy step, False if never, None if it cannot be checked.
    Returns the list of rows written in this call. Episodes already in out_jsonl are skipped.
    """
    backend = backend or LiberoBackend()
    encode_fn = encode_fn or default_encode_fn()
    max_steps = max_steps or MAX_STEPS[suite]
    probe = policy_factory()
    pname, rname = policy_name or _name(probe), retriever_name or _name(retriever)
    arm = arm or getattr(probe, "arm", None) or policy_label(pname)
    rlabel = getattr(retriever, "label", None) or retriever_label(rname)
    if k > 0:
        assert retriever is not None, "k > 0 needs a retriever"
    done_keys = read_done(out_jsonl)
    # OracleRetriever takes task_name: it is told the true task (it is the cheating upper reference)
    ret_kw_task = retriever is not None and "task_name" in inspect.signature(retriever.retrieve).parameters
    if out_jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)), exist_ok=True)
        if os.path.exists(out_jsonl) and os.path.getsize(out_jsonl) > 0:
            with open(out_jsonl, "rb+") as f:          # end a line truncated by a crash, so new rows stay parseable
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
    if video_dir:
        os.makedirs(video_dir, exist_ok=True)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

    rows, timing = [], {"env": 0.0, "encode": 0.0, "policy": 0.0, "retrieve": 0.0}
    t_start = time.time()
    if context_tasks is not None:
        assert ret_kw_task and k > 0, "context_tasks needs a retriever that takes task_name (oracle) and k > 0"
    for task_id in task_ids:
        task_name, language = backend.task(suite, task_id)
        ret_kw = {"task_name": task_name} if ret_kw_task else {}
        ctx_id = ctx_name = None
        if context_tasks is not None:
            ctx_id = context_tasks[task_id]
            ctx_name = backend.task(suite, ctx_id)[0]
            ret_kw = {"task_name": ctx_name}
        inits = backend.init_states(suite, task_id)
        todo = [e for e in range(episodes_per_task)
                if (suite, task_id, e, seed, k, pname, rname, condition) not in done_keys]
        if not todo:
            continue
        n_slots = min(n_envs, len(todo))
        venv = (backend.make_vec_env(suite, task_id, n_slots) if ctx_id is None
                else backend.make_vec_env(suite, task_id, n_slots, follow_task=ctx_id))
        queue, slots, n_videos = deque(todo), [None] * venv.n, 0

        def start(i):
            nonlocal n_videos
            e = queue.popleft()
            env_seed = seed + e
            t = time.time()
            obs = venv.start(i, inits[(init_start + e) % len(inits)], env_seed)
            timing["env"] += time.time() - t
            frames = [] if (video_dir and n_videos < videos_per_task) else None
            n_videos += frames is not None
            slots[i] = _Slot(e, (init_start + e) % len(inits), env_seed, policy_factory(), ChunkExecutor(replan, ensemble),
                             obs, time.time(), frames=frames)

        for i in range(venv.n):
            start(i)
        while any(s is not None for s in slots):
            active = [i for i, s in enumerate(slots) if s is not None]
            actions = {}
            # settling no-ops
            for i in active:
                if slots[i].settle < num_steps_wait:
                    actions[i] = DUMMY_ACTION
                    slots[i].settle += 1
            # new chunks, batched over slots
            need = [i for i in active if i not in actions and slots[i].ex.needs_chunk()]
            if need:
                t = time.time()
                feats = encode_fn(np.stack([obs_to_views(slots[i].obs) for i in need]))
                timing["encode"] += time.time() - t
                proprio = np.stack([obs_to_proprio(slots[i].obs) for i in need])
                for j, i in enumerate(need):
                    s = slots[i]
                    if not s.started:
                        t = time.time()
                        if k > 0:
                            ctx = retriever.retrieve(feats[j], proprio[j], language, pool, k, **ret_kw)
                        else:
                            ctx = Context(demos=[], keys=[])
                        s.keys = list(ctx.keys)
                        s.policy.reset(ctx, language)
                        s.started = True
                        timing["retrieve"] += time.time() - t
                for i in need:                      # act() runs once per chunk; tell it the episode step
                    if hasattr(slots[i].policy, "set_step"):
                        slots[i].policy.set_step(slots[i].ex.t)
                t = time.time()
                chunks = _act_batch([slots[i].policy for i in need], feats, proprio)
                timing["policy"] += time.time() - t
                for i, c in zip(need, chunks):
                    slots[i].ex.add(c)
            for i in active:
                if i not in actions:
                    actions[i] = slots[i].ex.next_action()
            ids = sorted(actions)
            t = time.time()
            out = venv.step(np.stack([actions[i] for i in ids]), ids)
            obs, dones = out[0], out[1]
            infos = out[2] if len(out) > 2 else [{}] * len(ids)
            timing["env"] += time.time() - t
            for i, o, d, info in zip(ids, obs, dones, infos):
                s = slots[i]
                s.obs = o
                if s.frames is not None:
                    s.frames.append(np.ascontiguousarray(o[IMAGE_KEYS[0]][::-1, ::-1]))   # upright for viewing
                in_policy = s.started and s.settle >= num_steps_wait
                success = bool(d) and in_policy
                if in_policy and ctx_id is not None and info.get("follow") is not None:
                    s.follow = bool(s.follow) or bool(info["follow"])
                if in_policy and (success or s.ex.t >= max_steps):
                    row = {"suite": suite, "task": task_name, "task_id": task_id, "episode": s.episode,
                           "init": s.init_index, "init_index": s.init_index, "seed": seed, "env_seed": s.env_seed,
                           "k": k, "retrieved": s.keys, "success": success, "steps": s.ex.t,
                           "wall_s": round(time.time() - s.t0, 3), "arm": arm, "retriever": rlabel,
                           "condition": condition, "policy": pname, "retriever_id": rname, "train_seed": train_seed,
                           "replan": replan, "ensemble": ensemble, "n_envs": venv.n}
                    if ctx_id is not None:
                        row.update(context_task=ctx_name, context_task_id=ctx_id, follow=s.follow)
                    rows.append(row)
                    if out_jsonl:
                        with open(out_jsonl, "a") as f:
                            f.write(json.dumps(row) + "\n")
                    if s.frames is not None:
                        _save_video(s.frames, os.path.join(
                            video_dir, f"{suite}_t{task_id}_e{s.episode}_k{k}_{'ok' if success else 'fail'}.mp4"))
                    slots[i] = None
                    if queue:
                        start(i)
        venv.close()
        if verbose:
            tr = [r for r in rows if r["task_id"] == task_id]
            print(f"[rollout] {suite} task {task_id} {task_name}: {sum(r['success'] for r in tr)}/{len(tr)} "
                  f"| {_timing_str(rows, t_start, timing)}", flush=True)
    return rows


def _timing_str(rows, t_start, timing):
    wall = time.time() - t_start
    n = max(len(rows), 1)
    steps = sum(r["steps"] for r in rows)
    parts = " ".join(f"{k}={v:.0f}s" for k, v in timing.items())
    return f"{len(rows)} eps, {wall:.0f}s wall, {wall / n:.2f} s/episode, {steps / max(wall, 1e-9):.0f} policy steps/s ({parts})"


def _save_video(frames, path, fps=20):
    import imageio
    imageio.mimsave(path, frames, fps=fps)


# ----------------------------------------------------------------------------------------------- replay sanity check
def replay_demo(suite, task_ids, demo_ids, datasets_dir=None, resolution=ENV_RESOLUTION, seed=0):
    """Replay official dataset demos open-loop from their first stored state. Reports success and how well the env's
    observations line up with the dataset's (proprio and images, same-step and one-step-later, raw and 180-flipped)."""
    import h5py
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    backend = LiberoBackend(resolution)
    datasets_dir = datasets_dir or get_libero_path("datasets")
    results = []
    for task_id in task_ids:
        name, _ = backend.task(suite, task_id)
        env = OffScreenRenderEnv(**backend.env_args(suite, task_id))
        path = os.path.join(datasets_dir, suite, name + "_demo.hdf5")
        with h5py.File(path, "r") as h:
            conv = h["data"].attrs.get("macros_image_convention", "?")
            for d in demo_ids:
                g = h[f"data/demo_{d}"]
                acts, states = g["actions"][()], g["states"][()]
                o = g["obs"]
                ds_prop = np.concatenate([o["ee_pos"][()], o["ee_ori"][()], o["gripper_states"][()]], 1)
                ds_img = o["agentview_rgb"][()]
                env.seed(seed)
                env.reset()
                obs = env.set_init_state(states[0])
                env_prop, env_img, success, steps = [obs_to_proprio(obs)], [obs["agentview_image"]], False, 0
                for a in acts:
                    obs, _, done, _ = env.step(a)
                    steps += 1
                    env_prop.append(obs_to_proprio(obs))
                    env_img.append(obs["agentview_image"])
                    if done:
                        success = True
                        break
                n = min(len(env_prop) - 1, len(ds_prop))
                ep, ei = np.array(env_prop), np.array(env_img).astype(np.float32)
                di = ds_img[:n].astype(np.float32)
                r = {"task": name, "demo": d, "success": success, "steps": steps, "demo_len": len(acts),
                     "image_convention": str(conv),
                     # dataset obs[t] vs env obs before action t (t) and after it (t+1)
                     "proprio_err_before": float(np.abs(ep[:n] - ds_prop[:n]).mean()),
                     "proprio_err_after": float(np.abs(ep[1:n + 1] - ds_prop[:n]).mean()),
                     "img_err_after_raw": float(np.abs(ei[1:n + 1] - di).mean()),
                     "img_err_after_flip180": float(np.abs(ei[1:n + 1, ::-1, ::-1] - di).mean()),
                     "img_err_before_raw": float(np.abs(ei[:n] - di).mean())}
                print("[replay]", json.dumps(r), flush=True)
                results.append(r)
        env.close()
    print(f"[replay] success {sum(r['success'] for r in results)}/{len(results)}")
    return results


# ----------------------------------------------------------------------------------------------- CLI
class NoopPolicy:
    """--policy none: holds still with the gripper open. Measures env throughput and the zero-skill floor."""
    name = "none"

    def reset(self, context, language):
        pass

    def act(self, feats, proprio):
        return np.tile(DUMMY_ACTION, (CHUNK, 1))


def load_pool(h5_path, suite=None, library=True):
    """list[Demo] from the cached feature store (data.load_store), optionally one suite only. library=True keeps
    only the registered retrieval library (data.in_library): demos 20-49 of test/val tasks are never retrievable."""
    from vla_icl.data import in_library, load_store
    return [d for d in load_store(h5_path) if (suite is None or d.suite == suite) and (not library or in_library(d))]


def build_retriever(name, seed=0):
    """none | random | similarity | oracle | path/to/retriever.pt (a trained VLASetRetriever)."""
    if name == "none":
        return None
    from vla_icl import retrievers as R
    if name == "random":
        return R.RandomRetriever(seed)
    if name == "similarity":
        return R.SimilarityRetriever()
    if name == "oracle":
        return R.OracleRetriever(seed)
    model, meta = R.load_retriever(name)
    r = R.LossTrainedRetriever(model, M=meta.get("M", 16), n_similar=meta.get("n_similar", 8), seed=seed)
    r.name = "loss_trained:" + os.path.basename(name)
    # the label field the retriever was trained on: u = Banzhaf values, gain = single-demo gain
    r.label = {"u": "loss_banzhaf", "gain": "loss_single"}.get(meta.get("field"), retriever_label(r.name))
    return r


def _store_meta(h5_path):
    import h5py
    with h5py.File(h5_path, "r") as h:
        return str(h["meta"].attrs["encoder"]), int(h["meta"].attrs["image_size"])


def ckpt_name(path):
    """Policy name for result rows: run folder + file, e.g. 'interleaved_s0/best.pt' (file names alone collide)."""
    path = os.path.abspath(path)
    return f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"


def main(argv=None, backend=None, encode_fn=None):
    """CLI. backend / encode_fn can be injected (tests); by default LIBERO and the store's frozen encoder."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["ckpt", "knn", "blend", "none"], default="none",
                   help="blend: the REGENT/RICL blend of the nearest context step's chunk and --ckpt's chunk")
    p.add_argument("--ckpt", help="policy checkpoint (--policy ckpt or blend)")
    p.add_argument("--blend-lambda", type=float, default=10.0, help="--policy blend: w = exp(-lambda d)")
    p.add_argument("--retriever", default="none", help="none | random | similarity | oracle | path to a trained .pt")
    p.add_argument("--pool", help="feature store .h5 holding the demos to retrieve from (schema layout)")
    p.add_argument("--pool-same-suite", action="store_true", help="keep only pool demos of --suite")
    p.add_argument("--pool-all-demos", action="store_true",
                   help="do not restrict the pool to the retrieval library (demos 20-49 of test/val tasks stay out by default)")
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--suite", default=SPLIT_SUITE)
    p.add_argument("--task-ids", type=int, nargs="*",
                   help="default: schema.TEST_TASKS for libero_90, all tasks of any other suite")
    p.add_argument("--episodes", type=int, default=25, help="episodes per task (LIBERO has 50 init states per task)")
    p.add_argument("--init-start", type=int, default=0, help="episode e uses init state init_start + e (test: 10)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--condition", choices=["matched", "counterfactual"], default="matched",
                   help="counterfactual: on test task A, show 3 demos of its scene-mate training task B "
                        "(schema.COUNTERFACTUAL_TASKS) with --retriever oracle, and log whether B's goal is reached")
    p.add_argument("--out", help="JSONL output (appended; existing episodes are skipped)")
    p.add_argument("--video-dir")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--replan", type=int, help=f"steps between policy calls (default {CHUNK}; 1 with --ensemble)")
    p.add_argument("--ensemble", type=float, help="temporal-ensembling coefficient m (ACT uses 0.01); off by default")
    p.add_argument("--resolution", type=int, default=ENV_RESOLUTION)
    p.add_argument("--device", default="cuda")
    p.add_argument("--knn-k", type=int, default=1, help="--policy knn: neighbours averaged")
    p.add_argument("--replay-demo", action="store_true", help="replay dataset demos open-loop instead of evaluating")
    p.add_argument("--demos", type=int, nargs="*", default=[0])
    p.add_argument("--datasets", help="LIBERO HDF5 root (default: libero config 'datasets')")
    a = p.parse_args(argv)

    backend = backend or LiberoBackend(a.resolution)
    if a.task_ids:
        task_ids = a.task_ids
    else:
        task_ids = list(TEST_TASKS) if a.suite == SPLIT_SUITE else list(range(backend.n_tasks(a.suite)))
    if a.replay_demo:
        replay_demo(a.suite, task_ids, a.demos, a.datasets, a.resolution)
        return

    pool = load_pool(a.pool, a.suite if a.pool_same_suite else None, not a.pool_all_demos) if a.pool else []
    train_seed = None
    if a.policy == "none":
        base = NoopPolicy()
        factory, pname, arm = lambda: copy.copy(base), _name(base), "noop"
    elif a.policy in ("ckpt", "blend"):
        from vla_icl.policy import ICLPolicy
        base = ICLPolicy.from_checkpoint(a.ckpt).to(a.device).eval()
        train_seed = base.train_args.get("seed")
        arm = policy_arm(base.cfg.mechanism, base.cfg.adherence_lambda, blend=a.policy == "blend")
        if a.policy == "ckpt":
            factory, pname = lambda: copy.copy(base), ckpt_name(a.ckpt)
        else:
            from vla_icl.knn import RICLBlend
            assert a.k > 0, "the blend copies from retrieved demos: give --k > 0"
            # one wrapper per slot, each around its own shallow copy of the policy (per-episode state lives there)
            factory = lambda: RICLBlend(copy.copy(base), lam=a.blend_lambda)
            pname = f"blend{a.blend_lambda:g}:{ckpt_name(a.ckpt)}"
    else:
        from vla_icl.knn import KNNCopy
        assert a.k > 0, "the knn policy copies from retrieved demos: give --k > 0"
        base = KNNCopy(k=a.knn_k)
        factory, pname, arm = lambda: copy.copy(base), _name(base), "knn"
    retriever = build_retriever(a.retriever, a.seed)
    if encode_fn is None:
        if a.policy == "none" and a.k == 0:
            encode_fn = lambda x: np.zeros((*x.shape[:2], 1), np.float16)
        else:
            from vla_icl.data import FrozenEncoder
            name, size = _store_meta(a.pool) if a.pool else ("dinov2_vits14", 224)
            encode_fn = make_encode_fn(FrozenEncoder(name, device=a.device, image_size=size))
    replan = a.replan or (1 if a.ensemble is not None else CHUNK)
    context_tasks = None
    if a.condition == "counterfactual":
        from vla_icl.schema import COUNTERFACTUAL_TASKS
        assert a.suite == SPLIT_SUITE and a.retriever == "oracle" and a.k > 0, \
            "--condition counterfactual runs libero_90 test tasks with --retriever oracle and --k > 0"
        missing = [t for t in task_ids if t not in COUNTERFACTUAL_TASKS]
        assert not missing, f"no counterfactual task registered for {missing} (schema.COUNTERFACTUAL_TASKS)"
        context_tasks = {t: COUNTERFACTUAL_TASKS[t] for t in task_ids}
    return evaluate(factory, retriever, pool, a.suite, task_ids, a.episodes, a.k, a.seed, a.out,
                    video_dir=a.video_dir, n_envs=a.n_envs, replan=replan, ensemble=a.ensemble, encode_fn=encode_fn,
                    backend=backend, init_start=a.init_start, policy_name=pname, arm=arm, train_seed=train_seed,
                    condition=a.condition, context_tasks=context_tasks)


if __name__ == "__main__":
    main()
