"""Measured utility: how much each memory lowers the learner's loss.

Subset utility (the retriever's training label), following ContextCite: build R random
contexts that keep each memory independently with probability p (default 1/2), record
L(y | S_r, q), and fit

    L(y | S_r, q) ~= b0 - sum_{m in S_r} u_m

by least squares. With p = 1/2, any three memories appear together in about R/8 subsets,
so memories that help only in combination still get credit. Subset sizes vary, so b0
and every u_m are identified (no free shift). The raw subsets and losses are returned
too, so labels can be refit without the GPU.
"""
from __future__ import annotations

import numpy as np

from .learner import Learner
from .tasks import build_prompt, target_text


def sample_masks(n: int, R: int, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    return rng.random((R, n)) < p


def masks_to_ints(masks: np.ndarray) -> list[int]:
    return [int(sum(1 << i for i in np.flatnonzero(row))) for row in masks]


def ints_to_masks(ints: list[int], n: int) -> np.ndarray:
    return np.array([[(v >> i) & 1 for i in range(n)] for v in ints], dtype=bool)


def fit_utility(masks: np.ndarray, losses: np.ndarray):
    """Returns (u, b0, r2)."""
    A = np.hstack([np.ones((len(masks), 1)), -masks.astype(float)])
    coef, *_ = np.linalg.lstsq(A, losses, rcond=None)
    resid = losses - A @ coef
    r2 = 1 - (resid ** 2).sum() / max(((losses - losses.mean()) ** 2).sum(), 1e-12)
    return coef[1:], coef[0], r2


def subset_utility(learner: Learner, q: dict, R: int = 64, p: float = 0.5,
                   rng: np.random.Generator | None = None) -> dict:
    rng = rng or np.random.default_rng()
    mems = q["memories"]
    masks = sample_masks(len(mems), R, rng, p)
    prompts = []
    for mask in masks:
        idx = np.flatnonzero(mask)
        rng.shuffle(idx)  # randomize order so position effects average out
        prompts.append(build_prompt(q, [mems[i] for i in idx]))
    losses = learner.batch_loss(prompts, [target_text(q)] * R).numpy()
    u, b0, r2 = fit_utility(masks, losses)
    return {"u": u.tolist(), "b0": float(b0), "r2": float(r2),
            "masks": masks_to_ints(masks), "losses": losses.tolist()}


def single_gain(learner: Learner, q: dict) -> list[float]:
    """Independent scoring baseline: L(no memory) - L(m alone), for each m."""
    prompts = [build_prompt(q, [])] + [build_prompt(q, [m]) for m in q["memories"]]
    L = learner.batch_loss(prompts, [target_text(q)] * len(prompts))
    return (L[0] - L[1:]).tolist()
