import numpy as np
import torch

from icl_retrieval.learner import Learner
from icl_retrieval.tasks import enumerate_tasks, make_queries, memory_text, split_tasks
from icl_retrieval.utility import fit_utility, sample_masks, single_gain, subset_utility


class ToyLearner(Learner):
    """Loss = 3 - sum of additive effects - a bonus when memories 0 and 1 appear together."""

    def __init__(self, q, effects, pair_bonus):
        self.texts = [memory_text(m) for m in q["memories"]]
        self.effects, self.pair_bonus = effects, pair_bonus

    def batch_loss(self, prompts, targets):
        out = []
        for p in prompts:
            present = [t in p for t in self.texts]
            out.append(3 - sum(e for e, h in zip(self.effects, present) if h)
                       - self.pair_bonus * (present[0] and present[1]))
        return torch.tensor(out)


def query():
    split = split_tasks(enumerate_tasks())
    return make_queries(1, split["test"], split["train"], seed=0, prefix="t")[0]


def test_fit_recovers_additive_utilities_up_to_a_shift():
    rng = np.random.default_rng(0)
    true = rng.normal(size=16)
    masks = sample_masks(16, 5, 64, rng)
    losses = 2.0 - masks @ true
    u, b0, r2 = fit_utility(masks, losses)
    assert np.allclose(u, true - true.mean(), atol=1e-8)
    assert abs(u.sum()) < 1e-8 and r2 > 0.999


def test_subset_utility_credits_complementary_pair():
    q = query()
    effects = [0.0] * 16
    effects[2] = 0.5
    toy = ToyLearner(q, effects, pair_bonus=1.0)
    u = np.array(subset_utility(toy, q, R=256, size=5, rng=np.random.default_rng(0))["u"])
    gain = np.array(single_gain(toy, q))
    # Single-memory scoring gives the pair nothing; subset utility ranks both above the rest.
    assert gain[0] == gain[1] == 0
    others = np.delete(u, [0, 1, 2])
    assert u[0] > others.max() and u[1] > others.max()
    assert u[2] > others.max()
