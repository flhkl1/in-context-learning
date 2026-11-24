import numpy as np
import torch

from icl_retrieval.learner import Learner
from icl_retrieval.tasks import enumerate_tasks, make_queries, memory_text, split_tasks
from icl_retrieval.utility import (fit_utility, ints_to_masks, masks_to_ints, sample_masks, single_gain,
                                   subset_utility)


class ToyLearner(Learner):
    """Loss = 3 - sum of additive effects - a bonus only when all of `together` are present."""

    def __init__(self, q, effects, together=(), bonus=0.0):
        self.texts = [memory_text(m) for m in q["memories"]]
        self.effects, self.together, self.bonus = effects, together, bonus

    def batch_loss(self, prompts, targets):
        out = []
        for p in prompts:
            present = [t in p for t in self.texts]
            out.append(3 - sum(e for e, h in zip(self.effects, present) if h)
                       - self.bonus * all(present[i] for i in self.together))
        return torch.tensor(out)


def query():
    split = split_tasks(enumerate_tasks())
    return make_queries(1, split["test"], split["learner"], seed=0, prefix="t")[0]


def test_fit_recovers_utilities_and_intercept():
    rng = np.random.default_rng(0)
    true = rng.normal(size=16)
    masks = sample_masks(16, 64, rng)
    u, b0, r2 = fit_utility(masks, 2.0 - masks @ true)
    assert np.allclose(u, true) and np.isclose(b0, 2.0) and r2 > 0.999


def test_masks_round_trip():
    masks = sample_masks(16, 10, np.random.default_rng(0))
    assert (ints_to_masks(masks_to_ints(masks), 16) == masks).all()


def test_memories_that_help_only_together_rank_first():
    q = query()
    toy = ToyLearner(q, [0.0] * 16, together=(0, 1, 2), bonus=1.0)
    rows = [subset_utility(toy, q, R=64, rng=np.random.default_rng(s)) for s in range(20)]
    top3 = [set(np.argsort(r["u"])[-3:]) == {0, 1, 2} for r in rows]
    assert np.mean(top3) >= 0.9
    assert single_gain(toy, q)[:3] == [0.0, 0.0, 0.0]  # one-at-a-time scoring sees nothing
    assert len(rows[0]["masks"]) == len(rows[0]["losses"]) == 64
