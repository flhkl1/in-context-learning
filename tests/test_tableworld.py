"""TableWorld generator and ideal learners. Needs numpy only (no torch)."""
import json
import math
import random

import numpy as np
import pytest

from icl_retrieval import tableworld as tw
from icl_retrieval.ideal_learner import (IdealLearner, L_ideal, L_onehop, fit_utility, sample_masks,
                                         single_gain, subset_tables, subset_utility)
from icl_retrieval.tasks import build_prompt, memory_text, query_text, target_text

LOG4, LOG5 = math.log(4), math.log(5)


@pytest.fixture(scope="module")
def sets():
    return tw.make_sets(seed=0, n_learner=60, n_retriever=60, n_val=30, n_test=120, n_family=150)


def loss(learner, q, idx):
    return float(learner.batch_loss([build_prompt(q, [q["memories"][i] for i in idx])], [target_text(q)])[0])


def test_deterministic_under_seed():
    a, _ = tw.make_sets(seed=3, n_learner=20, n_retriever=20, n_val=10, n_test=20, n_family=20)
    b, _ = tw.make_sets(seed=3, n_learner=20, n_retriever=20, n_val=10, n_test=20, n_family=20)
    c, _ = tw.make_sets(seed=4, n_learner=20, n_retriever=20, n_val=10, n_test=20, n_family=20)
    assert json.dumps(a) == json.dumps(b) and json.dumps(a) != json.dumps(c)


def test_pool_size_and_labels(sets):
    for name, qs in sets[0].items():
        for q in qs:
            assert len(q["memories"]) == 16 and 1 <= len(q["subs"]) <= 3
            assert q["target"] == tw.run(q["subs"], q["world"])
            revealed = {f for m in q["memories"] for f in m["skills"][1:]}
            assert set(q["needed"]) <= revealed, "every needed fact is in the pool"
            for m in q["memories"]:
                assert set(m) >= {"kind", "skills", "pairs", "relevant", "needed", "family", "fact"}
                assert m["needed"] == bool(set(m["skills"][1:]) & set(q["needed"]))
                assert not m["needed"] or m["relevant"]
                assert m["family"] != "P" or not m["needed"]
                (x, y), = m["pairs"]
                assert y == tw.act(x, q["world"]) and m["fact"] == "+".join(tw.facts_of(x, y))


def test_needed_is_a_minimum_sufficient_set(sets):
    """The needed memories make L_ideal certain; one memory per needed fact is still enough;
    dropping any one of those is not. No smaller set is sufficient (checked on the tables)."""
    ideal = L_ideal()
    for name in ("test_F1", "test_F2", "test_F3", "test"):
        for q in sets[0][name][:40]:
            needed = [i for i, m in enumerate(q["memories"]) if m["needed"]]
            assert loss(ideal, q, needed) == 0.0
            minimal = [next(i for i in needed if f in q["memories"][i]["skills"]) for f in q["needed"]]
            assert len(minimal) == len(set(minimal)) == len(q["needed"])
            assert loss(ideal, q, minimal) == 0.0
            for i in minimal:
                assert loss(ideal, q, [j for j in minimal if j != i]) > 0.5
            T = subset_tables(q)["marginal"]
            sizes = np.array([bin(s).count("1") for s in range(len(T))])
            assert sizes[T < 1e-12].min() == len(q["needed"])
            if not q["substitutes"] and len(needed) == len(q["needed"]):  # no duplicates: each one is necessary
                for i in needed:
                    assert loss(ideal, q, [j for j in needed if j != i]) > 0.5


def test_f2_open_demo_has_zero_single_gain_and_log4_after_stow(sets):
    ideal = L_ideal()
    for q in sets[0]["test_F2"][:60]:
        item = q["subs"][[s[0] for s in q["subs"]].index("fetch")][1]
        gains = single_gain(ideal, q)
        stow = next(i for i, m in enumerate(q["memories"]) if m["skills"] == ["stow", f"loc[{item}]"])
        right = next(i for i, m in enumerate(q["memories"]) if m["skills"] == ["open", f"mech[{q['world']['loc'][item]}]"])
        for i, m in enumerate(q["memories"]):
            if m["skills"][0] == "open":
                assert gains[i] == 0.0          # exactly zero, right container or wrong
        assert gains[stow] == pytest.approx(LOG4)
        assert loss(ideal, q, []) == pytest.approx(2 * LOG4)
        assert loss(ideal, q, [stow]) - loss(ideal, q, [stow, right]) == pytest.approx(LOG4)
        # chain rule (teacher forcing): the same open-demo alone is worth log 4
        assert single_gain(L_ideal("chain"), q)[right] == pytest.approx(LOG4)


def test_f3_calibration_demos_have_zero_single_gain(sets):
    ideal = L_ideal()
    for q in sets[0]["test_F3"][:60]:
        gains = single_gain(ideal, q)
        cam = [i for i, m in enumerate(q["memories"]) if m["skills"][0] == "calib_cam"]
        tool = [i for i, m in enumerate(q["memories"]) if m["skills"][0] == "calib_tool"]
        assert cam and tool
        assert all(gains[i] == 0.0 for i in cam + tool)
        assert loss(ideal, q, []) == pytest.approx(LOG5)
        assert loss(ideal, q, [cam[0], tool[0]]) == 0.0
        for i, m in enumerate(q["memories"]):   # a press demo is a one-memory substitute
            if m["skills"][0] == "press":
                assert gains[i] == pytest.approx(LOG5)


def test_f1_is_additive(sets):
    ideal = L_ideal()
    for q in sets[0]["test_F1"][:60]:
        needed = [i for i, m in enumerate(q["memories"]) if m["needed"]]
        minimal = [next(i for i in needed if f in q["memories"][i]["skills"]) for f in q["needed"]]
        gains = single_gain(ideal, q)
        assert sorted(gains[i] for i in minimal) == pytest.approx([math.log(3), LOG4])
        assert loss(ideal, q, []) - loss(ideal, q, minimal) == pytest.approx(sum(gains[i] for i in minimal))
        assert all(gains[i] == 0.0 for i, m in enumerate(q["memories"]) if not m["needed"])


def test_text_round_trip(sets):
    for q in sets[0]["test"][:50]:
        q2 = json.loads(json.dumps(q))
        prompt = build_prompt(q2, q2["memories"])
        demos, instr = tw.parse_prompt(prompt)
        assert instr == q["input"] and tw.split_subs(instr) == q["subs"]
        assert demos == [tuple(m["pairs"][0]) for m in q["memories"]]
        assert target_text(q2).split() == q["target"]
        assert all(line.startswith(("Example: ", "Task: ", "Input: ")) for line in prompt.split("\n") if line)
        assert query_text(q2) == f"Task: {', '.join(q['task'])}\nInput: {' '.join(q['input'])} ->"
        for m in q["memories"]:
            assert m["skills"][1:] == list(tw.facts_of(*tw.parse_prompt(memory_text(m))[0][0]))


def test_splits_are_disjoint_by_skill_combination(sets):
    data, split = sets
    combos = {name: {frozenset(t) for t in tasks} for name, tasks in split.items()}
    names = list(combos)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not combos[a] & combos[b]
    for name in ("learner", "retriever"):
        assert set().union(*combos[name]) == set(tw.QUERY_SKILLS)
    for name, qs in data.items():
        base = "test" if name.startswith("test") else name
        assert {frozenset(q["skills"]) for q in qs} <= combos[base]
    for fam in tw.FAMILIES:
        assert {q["family"] for q in data[f"test_{fam}"]} == {fam}


def test_onehop(sets):
    one, ideal = L_onehop(), L_ideal()
    for q in sets[0]["test_F2"][:40]:   # reads the stow-demo, never benefits from an open-demo
        needed = [i for i, m in enumerate(q["memories"]) if m["needed"]]
        assert loss(one, q, needed) == pytest.approx(LOG4) and loss(one, q, range(16)) == pytest.approx(LOG4)
        u = subset_utility(one, q, 64, 0.5, np.random.default_rng(0))["u"]
        assert all(abs(u[i]) < 1e-9 for i, m in enumerate(q["memories"]) if m["skills"][0] == "open" and len(needed) == 2)
    for q in sets[0]["test_F3"][:40]:   # cannot add the two shifts; a press demo still works
        calib = [i for i, m in enumerate(q["memories"]) if m["skills"][0].startswith("calib")]
        assert loss(one, q, calib) == pytest.approx(LOG5)
        press = [i for i, m in enumerate(q["memories"]) if m["skills"][0] == "press"]
        assert loss(one, q, range(16)) == pytest.approx(0.0 if press else LOG5)
    for q in sets[0]["test_F1"][:40]:   # direct reads: same as the ideal learner
        idx = random.Random(0).sample(range(16), 6)
        assert loss(one, q, idx) == pytest.approx(loss(ideal, q, idx))


def test_tables_match_the_enumerating_learner(sets):
    learners = {"marginal": L_ideal(), "chain": L_ideal("chain"), "onehop": L_onehop()}
    rng = np.random.default_rng(0)
    for name in ("test", "test_F1", "test_F2", "test_F3"):
        for q in sets[0][name][:25]:
            T = subset_tables(q)
            for s in [0, 2 ** 16 - 1] + [int(v) for v in rng.integers(0, 2 ** 16, 6)]:
                idx = [i for i in range(16) if s >> i & 1]
                for key, learner in learners.items():
                    assert T[key][s] == pytest.approx(loss(learner, q, idx), abs=1e-9)


def test_rollouts_and_success_probability(sets):
    q = sets[0]["test_F2"][0]
    ideal = L_ideal()
    prompts = [build_prompt(q, []), build_prompt(q, [m for m in q["memories"] if m["needed"]])]
    targets = [target_text(q)] * 2
    assert ideal.batch_success_prob(prompts, targets) == pytest.approx([1 / 16, 1.0])
    draws = np.mean([ideal.batch_rollout(prompts, targets, np.random.default_rng(s)) for s in range(400)], 0)
    assert abs(draws[0] - 1 / 16) < 0.05 and draws[1] == 1.0
    assert ideal.batch_loss(prompts, targets).numpy().shape == (2,)


def test_subset_utility_credits_complements(sets):
    """64 random subsets: the F3 calibration pair gets the top two utilities although both
    single gains are zero (pools without a substitute or duplicate)."""
    ideal, hits, n = L_ideal(), 0, 0
    for q in sets[0]["test_F3"][:40]:
        needed = [i for i, m in enumerate(q["memories"]) if m["needed"]]
        if q["substitutes"] or len(needed) != 2:
            continue
        lab = subset_utility(ideal, q, 64, 0.5, np.random.default_rng(n))
        hits += set(np.argsort(lab["u"])[-2:]) == set(needed)
        n += 1
    assert n > 10 and hits / n > 0.9


def test_utility_copy_matches_repo_when_torch_is_installed():
    pytest.importorskip("torch")
    from icl_retrieval import utility
    masks = sample_masks(16, 64, np.random.default_rng(0))
    assert (masks == utility.sample_masks(16, 64, np.random.default_rng(0))).all()
    y = np.random.default_rng(1).random(64)
    assert np.allclose(fit_utility(masks, y)[0], utility.fit_utility(masks, y)[0])
    # utility.py's own labelling loop accepts the ideal learner unchanged
    q = tw.make_sets(seed=0, n_family=3, n_test=1, only=("test_F3",))[0]["test_F3"][0]
    mine = subset_utility(L_ideal(), q, 64, 0.5, np.random.default_rng(5))
    repo = utility.subset_utility(L_ideal(), q, 64, 0.5, np.random.default_rng(5))
    assert mine["masks"] == repo["masks"] and np.allclose(mine["u"], repo["u"])
    assert np.allclose(single_gain(L_ideal(), q), utility.single_gain(L_ideal(), q))
