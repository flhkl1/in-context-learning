"""Training-free floors: nearest-neighbour action copying, and the REGENT/RICL blend.

KNNCopy (after "How Much of Your VLA Is kNN", arXiv 2611.13160)
  Memory: every `stride`-th step of the context demos; each entry keeps the CHUNK actions that follow it.
  Key: each camera view standardized with the memory's statistics and unit-normalized (as the paper does
  per camera), plus standardized proprio. Distance: a weighted sum of per-modality l2 distances, each
  divided by its median pairwise distance in the memory (the paper divides by the median within-task
  distance; the context is our stand-in for "the task"). With k = 1 it returns the nearest step's next
  CHUNK actions exactly. With k > 1 it takes at most one entry per demo (as the paper does) and averages
  their chunks with softmax(-d / (temperature * mean neighbour distance)) weights.

RICLBlend (REGENT 2412.04759, RICL 2508.02062)
  out = w * a_nn + (1 - w) * a_policy,  w = exp(-lam * d),  lam = 10 (both papers).
  a_nn is the nearest step's next CHUNK actions; d is the l2 distance between raw agentview DINOv2
  features (RICL retrieves with the top camera only). RICL gives no distance scale, so we use REGENT's:
  d is divided by the 95th percentile of each state's distance to its closest retrieved state, and
  clipped to [0, 1]. By default that percentile is computed from the context at reset (leave-one-demo-out);
  pass d_scale (e.g. from distance_scale(training demos)) to fix it once, as REGENT does per environment.
  The gripper dimension is blended like the others, so it can take values between -1 and 1.
  Why scale d at all: raw DINOv2 ViT-S/14 features have norms in the tens, so with lam = 10 an unscaled
  l2 distance would give w = exp(-10 d) ~ 0 for every state and the blend would never copy. After the
  scaling, d = 1 means "as far as a typical nearest state in another demo, or farther" (w = 4.5e-5), and
  the neighbour gets half the weight at d = 0.07, i.e. only when the robot is almost exactly on a demo state.
  We use the context-based scale (the default) in rollouts: the retrieved demos are the episode's
  retrieval set, which is what REGENT computes the scale from.
"""
from __future__ import annotations

import numpy as np

from .schema import ACTION_DIM, CHUNK, Context


def next_chunk(actions: np.ndarray, t: int, chunk: int = CHUNK) -> np.ndarray:
    """actions[t:t+chunk], padded at the end of the demo by repeating its last action."""
    out = actions[t:t + chunk]
    if len(out) < chunk:
        out = np.concatenate([out, np.repeat(actions[-1:], chunk - len(out), 0)])
    return out.astype(np.float32)


def _median_pair_dist(x: np.ndarray, rng: np.random.Generator, n_pairs: int = 4096) -> float:
    """Median l2 distance between random pairs of rows; 1.0 if degenerate."""
    if len(x) < 2:
        return 1.0
    i, j = rng.integers(0, len(x), n_pairs), rng.integers(0, len(x), n_pairs)
    keep = i != j
    if not keep.any():
        return 1.0
    m = float(np.median(np.linalg.norm(x[i[keep]] - x[j[keep]], axis=-1)))
    return m if m > 1e-8 else 1.0


class KNNCopy:
    """Policy that copies actions from the nearest context step. Follows the schema policy interface."""

    def __init__(self, k: int = 1, stride: int = 1, view_weights=(1.0, 1.0), proprio_weight: float = 1.0,
                 temperature: float = 1.0, one_per_demo: bool = True, chunk: int = CHUNK, seed: int = 0):
        self.k, self.stride, self.chunk = k, stride, chunk
        self.view_weights, self.proprio_weight = tuple(view_weights), proprio_weight
        self.temperature, self.one_per_demo, self.seed = temperature, one_per_demo, seed

    def reset(self, context: Context, language: str) -> None:
        demos = context.demos
        if not demos:
            raise ValueError("KNNCopy needs at least one context demo")
        rng = np.random.default_rng(self.seed)
        feats, prop, chunks, demo_id, step = [], [], [], [], []
        for di, d in enumerate(demos):
            ts = np.arange(0, len(d.actions), self.stride)
            feats.append(d.feats[ts].astype(np.float32))
            prop.append(d.proprio[ts].astype(np.float32))
            chunks.extend(next_chunk(d.actions, t, self.chunk) for t in ts)
            demo_id.append(np.full(len(ts), di))
            step.append(ts)
        feats, prop = np.concatenate(feats), np.concatenate(prop)
        self.chunks = np.stack(chunks)
        self.demo_id, self.step = np.concatenate(demo_id), np.concatenate(step)
        # Per-view standardization + unit norm; proprio standardization. Stats from the memory itself.
        self.f_mean, self.f_std = feats.mean(0), feats.std(0) + 1e-6          # [N_VIEWS, D]
        self.p_mean, self.p_std = prop.mean(0), prop.std(0) + 1e-6
        self.keys_f = self._key_feats(feats)                                  # [N, N_VIEWS, D]
        self.keys_p = (prop - self.p_mean) / self.p_std
        self.scales = [_median_pair_dist(self.keys_f[:, v], rng) for v in range(self.keys_f.shape[1])]
        self.p_scale = _median_pair_dist(self.keys_p, rng)

    def _key_feats(self, f: np.ndarray) -> np.ndarray:
        z = (f - self.f_mean) / self.f_std
        return z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)

    def distances(self, feats: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """Distance from one observation to every memory entry, [N]."""
        qf = self._key_feats(np.asarray(feats, np.float32)[None])[0]
        qp = (np.asarray(proprio, np.float32) - self.p_mean) / self.p_std
        d = np.zeros(len(self.keys_f))
        for v, w in enumerate(self.view_weights):
            if w:
                d += w * np.linalg.norm(self.keys_f[:, v] - qf[v], axis=-1) / self.scales[v]
        if self.proprio_weight:
            d += self.proprio_weight * np.linalg.norm(self.keys_p - qp, axis=-1) / self.p_scale
        return d

    def act(self, feats: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        d = self.distances(feats, proprio)
        if self.k == 1:
            return self.chunks[int(np.argmin(d))].copy()
        order = np.argsort(d, kind="stable")
        if self.one_per_demo:
            _, first = np.unique(self.demo_id[order], return_index=True)
            order = order[np.sort(first)]
        nn = order[:self.k]
        dn = d[nn]
        scale = self.temperature * dn.mean() + 1e-8
        w = np.exp(-(dn - dn.min()) / scale)
        w /= w.sum()
        return np.einsum("k,kca->ca", w, self.chunks[nn]).astype(np.float32)


class _AgentviewIndex:
    """Raw agentview features of every `stride`-th context step, l2 search (RICL's retrieval key)."""

    def __init__(self, demos, stride: int = 1, chunk: int = CHUNK):
        keys, chunks, demo_id = [], [], []
        for di, d in enumerate(demos):
            ts = np.arange(0, len(d.actions), stride)
            keys.append(d.feats[ts, 0].astype(np.float32))
            chunks.extend(next_chunk(d.actions, t, chunk) for t in ts)
            demo_id.append(np.full(len(ts), di))
        self.keys, self.chunks, self.demo_id = np.concatenate(keys), np.stack(chunks), np.concatenate(demo_id)

    def nearest(self, agentview: np.ndarray):
        d = np.linalg.norm(self.keys - np.asarray(agentview, np.float32), axis=-1)
        i = int(np.argmin(d))
        return float(d[i]), self.chunks[i]


def distance_scale(demos, percentile: float = 95.0, stride: int = 1, max_queries: int = 2000,
                   seed: int = 0) -> float:
    """REGENT's normalizer: the given percentile of each state's distance to its closest state in a
    *different* demo (agentview, raw l2). With one demo, the closest state at least CHUNK steps away."""
    rng = np.random.default_rng(seed)
    feats = [d.feats[::stride, 0].astype(np.float32) for d in demos]
    keys = np.concatenate(feats)
    demo_id = np.concatenate([np.full(len(f), i) for i, f in enumerate(feats)])
    step = np.concatenate([np.arange(len(f)) * stride for f in feats])
    idx = rng.permutation(len(keys))[:max_queries]
    out = []
    for i in idx:
        d = np.linalg.norm(keys - keys[i], axis=-1)
        if len(demos) > 1:
            d = d[demo_id != demo_id[i]]
        else:
            d = d[np.abs(step - step[i]) >= CHUNK]
        if len(d):
            out.append(d.min())
    s = float(np.percentile(out, percentile)) if out else 1.0
    return s if s > 1e-8 else 1.0


class RICLBlend:
    """Wraps any schema policy: out = exp(-lam d) a_nn + (1 - exp(-lam d)) a_policy."""

    def __init__(self, policy, lam: float = 10.0, d_scale: float | None = None, percentile: float = 95.0,
                 stride: int = 1, chunk: int = CHUNK):
        self.policy, self.lam, self.fixed_scale = policy, lam, d_scale
        self.percentile, self.stride, self.chunk = percentile, stride, chunk
        self.last_weight = None

    def reset(self, context: Context, language: str) -> None:
        self.policy.reset(context, language)
        self.index = _AgentviewIndex(context.demos, self.stride, self.chunk)
        self.d_scale = self.fixed_scale or distance_scale(context.demos, self.percentile, self.stride)

    def set_step(self, t: int) -> None:
        """Passed on to the wrapped policy (rollout.py calls it before each act())."""
        if hasattr(self.policy, "set_step"):
            self.policy.set_step(t)

    def weight(self, distance: float) -> float:
        return float(np.exp(-self.lam * min(distance / self.d_scale, 1.0)))

    def act(self, feats: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        a_pol = np.asarray(self.policy.act(feats, proprio), np.float32).reshape(self.chunk, ACTION_DIM)
        d, a_nn = self.index.nearest(np.asarray(feats)[0])
        w = self.weight(d)
        self.last_weight = w
        return (w * a_nn + (1.0 - w) * a_pol).astype(np.float32)
