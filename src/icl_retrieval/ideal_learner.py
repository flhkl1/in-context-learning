"""Ideal-observer learners for TableWorld: no weights, no training, no torch.

IdealLearner (`L_ideal`) holds the exact Bayesian posterior over the world's hidden facts
given the demonstrations in its context (uniform priors; mechanisms are a permutation) and
scores each action token of the target by its posterior predictive probability.
  NLL = -sum log p(token);  success probability = prod p(token);
  rollout = one Bernoulli(success probability) draw: the natural 0/1 label for a VLA.

scoring="marginal" (default, the spec's): each token is predicted from the context alone,
  P(token_t | memories, instruction). On fetch, the OPEN token's probability averages over
  where the item might be, so an open-demo alone changes nothing.
scoring="chain": the chain rule, P(token_t | memories, instruction, true earlier tokens):
  what teacher forcing computes for an autoregressive model; the product is the exact joint
  probability of the whole answer. The target's own REACH token then names the container,
  so the right open-demo alone already helps (gain log 4).
The two differ only on fetch (F2).

onehop=True (`L_onehop`, the ablation): reads a fact only if the query names its key. It
reads loc[item], bin[colour], grasp[shape] and a press demo's cam+tool offset, but cannot
chain loc -> mech (its OPEN token stays at 1/4) and cannot add the two calibration shifts.

`batch_loss(prompts, targets)` has the shape of learner.Learner.batch_loss (it parses the
same prompt text tasks.build_prompt writes) and returns an ndarray with a .numpy() method,
so utility.subset_utility / single_gain could call it unchanged. utility.py itself imports
torch through learner.py, so `subset_utility` and `single_gain` below are torch-free copies
that follow utility.py step for step (sample_masks, masks_to_ints and fit_utility are
verbatim); tests/test_tableworld.py compares them with utility.py when torch is installed.

`subset_tables(q)` is the fast path for experiments: the NLL of all 2^16 contexts of a
query at once, from which fact each memory reveals. Tests check it against batch_loss.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .tableworld import (BINS, CONTAINERS, GRASPS, MECHS, PFREE, Z, build_prompt, facts_of,
                         parse_prompt, split_subs, target_text)

_PERMS = [dict(zip(CONTAINERS, p)) for p in itertools.permutations(MECHS)]


class Losses(np.ndarray):
    """An ndarray that also answers .numpy(), like the torch tensor Learner.batch_loss returns."""

    def numpy(self):
        return np.asarray(self)


class IdealLearner:
    def __init__(self, scoring: str = "marginal", onehop: bool = False, reduction: str = "sum"):
        assert scoring in ("marginal", "chain") and reduction in ("sum", "mean")
        self.scoring, self.onehop, self.reduction = scoring, onehop, reduction

    # -- the posterior, by enumeration -------------------------------------------------
    def token_probs(self, prompt: str, target: str) -> np.ndarray:
        """Posterior predictive probability of every token of `target`, in order."""
        demos, instr = parse_prompt(prompt)
        known: dict = {}
        for x, y in demos:
            known.update(facts_of(x, y))
        y = target.split()
        probs, pos = [], 0
        for i, sub in enumerate(split_subs(instr)):
            if i:
                probs.append(float(y[pos] == ";"))
                pos += 1
            p = self._sub_probs(sub, y[pos:], known)
            probs += p
            pos += len(p)
        assert pos == len(y), "target has more tokens than the instruction produces"
        return np.array(probs)

    def _sub_probs(self, sub, y, known) -> list[float]:
        verb = sub[0]
        if verb == "sort":
            g, b = known.get(f"grasp[{sub[2]}]"), known.get(f"bin[{sub[1]}]")
            pg = float(y[1] == g) if g is not None else (y[1] in GRASPS) / len(GRASPS)
            pb = float(y[4] == b) if b is not None else (y[4] in BINS) / len(BINS)
            return [float(y[0] == "GRASP"), pg, float(y[2] == ";"), float(y[3] == "MOVE"), pb,
                    float(y[5] == ";"), float(y[6] == "RELEASE")]
        if verb == "fetch":
            item, c_y, m_y = sub[1], y[1], y[4]
            loc = known.get(f"loc[{item}]")
            # hypotheses (container of the item, full mechanism permutation) consistent with the context
            hyps = [(c, perm) for c in CONTAINERS if loc in (None, c) for perm in _PERMS
                    if all(known.get(f"mech[{cc}]", perm[cc]) == perm[cc] for cc in CONTAINERS)]
            p_reach = sum(c == c_y for c, _ in hyps) / len(hyps)
            if self.onehop:      # the query names the item, not the container: no second hop
                p_open = (m_y in MECHS) / len(MECHS)
            elif self.scoring == "chain":   # given the true REACH token
                given = [perm for c, perm in hyps if c == c_y]
                p_open = sum(perm[c_y] == m_y for perm in given) / len(given) if given else 0.0
            else:                # marginal over where the item might be
                p_open = sum(perm[c] == m_y for c, perm in hyps) / len(hyps)
            return [float(y[0] == "REACH"), p_reach, float(y[2] == ";"), float(y[3] == "OPEN"), p_open,
                    float(y[5] == ";"), float(y[6] == "PICK"), float(y[7] == item), float(y[8] == ";"),
                    float(y[9] == "HOME")]
        if verb == "press":
            cam, tool, both = known.get("cam"), known.get("tool"), known.get("cam+tool")
            if self.onehop:      # cannot add two shifts; a press demo's offset is one direct read
                cam = tool = None
            hyps = [(a, b) for a in range(Z) for b in range(Z)
                    if cam in (None, a) and tool in (None, b) and both in (None, (a + b) % Z)]
            p = sum(str((int(sub[1]) + a + b) % Z) == y[1] for a, b in hyps) / len(hyps)
            return [float(y[0] == "PRESS"), p]
        fixed = PFREE[verb]
        return [float(t == f) for t, f in zip(y, fixed)]

    # -- the Learner-shaped interface --------------------------------------------------
    def batch_loss(self, prompts: list[str], targets: list[str]) -> Losses:
        """Per-example NLL in nats, shape (N,): summed over tokens (reduction="mean" divides
        by the token count, like HFLearner)."""
        out = []
        with np.errstate(divide="ignore"):
            for p, t in zip(prompts, targets):
                lp = -np.log(self.token_probs(p, t))
                out.append(lp.sum() if self.reduction == "sum" else lp.mean())
        return np.array(out, dtype=float).view(Losses)

    def batch_success_prob(self, prompts: list[str], targets: list[str]) -> np.ndarray:
        return np.array([self.token_probs(p, t).prod() for p, t in zip(prompts, targets)])

    def batch_rollout(self, prompts: list[str], targets: list[str], rng: np.random.Generator) -> np.ndarray:
        """One sampled 0/1 success per context."""
        return (rng.random(len(prompts)) < self.batch_success_prob(prompts, targets)).astype(float)


def L_ideal(scoring: str = "marginal") -> IdealLearner:
    return IdealLearner(scoring=scoring)


def L_onehop(scoring: str = "marginal") -> IdealLearner:
    return IdealLearner(scoring=scoring, onehop=True)


# ---------------------------------------------------------------- utility labels (torch-free copy of utility.py)

def sample_masks(n: int, R: int, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    return rng.random((R, n)) < p


def masks_to_ints(masks: np.ndarray) -> list[int]:
    return [int(sum(1 << i for i in np.flatnonzero(row))) for row in masks]


def fit_utility(masks: np.ndarray, losses: np.ndarray):
    """Returns (u, b0, r2)."""
    A = np.hstack([np.ones((len(masks), 1)), -masks.astype(float)])
    coef, *_ = np.linalg.lstsq(A, losses, rcond=None)
    resid = losses - A @ coef
    r2 = 1 - (resid ** 2).sum() / max(((losses - losses.mean()) ** 2).sum(), 1e-12)
    return coef[1:], coef[0], r2


def subset_utility(learner, q: dict, R: int = 64, p: float = 0.5, rng: np.random.Generator | None = None) -> dict:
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


def single_gain(learner, q: dict) -> list[float]:
    """Independent scoring baseline: L(no memory) - L(m alone), for each m."""
    prompts = [build_prompt(q, [])] + [build_prompt(q, [m]) for m in q["memories"]]
    L = learner.batch_loss(prompts, [target_text(q)] * len(prompts))
    return (L[0] - L[1:]).tolist()


# ---------------------------------------------------------------- all 2^n contexts at once

_SUBSETS: dict[int, np.ndarray] = {}
LOG = {n: math.log(n) for n in (1, 2, 3, 4, 5)}


def subset_tables(q: dict) -> dict[str, np.ndarray]:
    """NLL (nats, summed over tokens) of the query's answer for EVERY subset of its pool,
    indexed by bitmask (bit i = memory i in context), for three learners:
    "marginal" and "chain" (L_ideal under the two scorings) and "onehop" (L_onehop).
    Closed forms of the enumeration in IdealLearner; success probability = exp(-NLL)."""
    mems, n = q["memories"], len(q["memories"])
    S = _SUBSETS.setdefault(n, np.arange(1 << n, dtype=np.int64))

    def known(key):
        mask = sum(1 << i for i, m in enumerate(mems) if key in m["skills"][1:])
        return (S & mask) != 0

    out = {name: np.zeros(1 << n) for name in ("marginal", "chain", "onehop")}
    for sub in q["subs"]:
        if sub[0] == "sort":
            add = np.where(known(f"grasp[{sub[2]}]"), 0.0, LOG[3]) + np.where(known(f"bin[{sub[1]}]"), 0.0, LOG[4])
            for t in out.values():
                t += add
        elif sub[0] == "fetch":
            c_star = q["world"]["loc"][sub[1]]
            kl = known(f"loc[{sub[1]}]")
            others = sum(known(f"mech[{c}]").astype(np.int64) for c in CONTAINERS if c != c_star)
            # -log P(mech of the right container): 0 if shown (or the other three are), else log(#left)
            nll_open = np.where(known(f"mech[{c_star}]"), 0.0, np.log(4.0 - others))
            reach = np.where(kl, 0.0, LOG[4])
            out["chain"] += reach + nll_open
            out["marginal"] += reach + np.where(kl, nll_open, LOG[4])
            out["onehop"] += reach + LOG[4]
        elif sub[0] == "press":
            ks = known("cam+tool")
            out["onehop"] += np.where(ks, 0.0, LOG[5])
            add = np.where(ks | (known("cam") & known("tool")), 0.0, LOG[5])
            out["marginal"] += add
            out["chain"] += add
    return out
