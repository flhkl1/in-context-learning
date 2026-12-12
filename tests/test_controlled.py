"""Controlled pools (relevant-but-unneeded count) and the duplicate-aware needed target."""
import pytest
import torch

from icl_retrieval.controlled_pools import POOL_SIZE, build_controlled
from icl_retrieval.retriever import make_targets, needed_dedup_target
from icl_retrieval.tasks import SKILL_SETS, enumerate_tasks, make_queries, split_tasks

SKILLS = SKILL_SETS["visible"]


@pytest.fixture(scope="module")
def queries_and_composites():
    split = split_tasks(enumerate_tasks(skills=SKILLS), skills=SKILLS)
    composites = split["learner"] + split["retriever"]
    qs = make_queries(60, split["test"], composites, seed=4, prefix="t", steps=True, skills=SKILLS)
    return qs, composites


def key(m):
    return (tuple(m["skills"]), tuple(map(tuple, m["pairs"])))


def test_levels_vary_only_relevant_unneeded(queries_and_composites):
    qs, composites = queries_and_composites
    levels, dropped = build_controlled(qs, composites, c_max=4)
    assert levels[0] and len(levels[0]) + len(dropped) == len(qs)
    for c, rows in enumerate(levels):
        for q in rows:
            mems = q["memories"]
            assert len(mems) == POOL_SIZE
            assert sum(m["relevant"] and not m["needed"] for m in mems) == c
            # labels follow tasks.py: relevant = shows a task skill, needed = shows a needed skill
            for m in mems:
                assert m["relevant"] == bool(set(m["skills"]) & set(q["task"]))
                assert m["needed"] == bool(set(m["skills"]) & set(q["needed"]))
    orig = {q["id"]: q for q in qs}
    for rows in zip(*levels):  # same query at every level, same needed memories, nested swaps
        assert len({q["id"] for q in rows}) == 1
        o = orig[rows[0]["id"]]
        need = sorted(key(m) for m in o["memories"] if m["needed"])
        sets = [{key(m) for m in q["memories"]} for q in rows]
        for q, s in zip(rows, sets):
            assert sorted(key(m) for m in q["memories"] if m["needed"]) == need
            assert (q["input"], q["target"]) == (o["input"], o["target"])
        for a, b in zip(sets, sets[1:]):
            assert len(a - b) == 1 and len(b - a) == 1
        c0 = rows[0]["c_original"]
        if c0 < len(rows):  # the level with the original count is the original pool
            assert sets[c0] == {key(m) for m in o["memories"]}
    for i in dropped:
        assert set(orig[i]["task"]) <= set(orig[i]["needed"])


def test_needed_dedup_target(queries_and_composites):
    qs, _ = queries_and_composites
    for q in qs:
        t = needed_dedup_target(q)
        assert torch.isclose(t.sum(), torch.tensor(1.0))
        assert ((t > 0) == torch.tensor([m["needed"] for m in q["memories"]])).all()
    target, keep = make_targets("needed_dedup", qs)
    assert len(keep) == len(qs) and torch.allclose(target.sum(-1), torch.ones(len(qs)))


def test_needed_dedup_splits_duplicates():
    q = {"needed": ["append", "wrap"],
         "memories": [{"skills": ["append"]}, {"skills": ["append", "sort"]}, {"skills": ["wrap"]},
                      {"skills": ["reverse"]}]}
    assert torch.allclose(needed_dedup_target(q), torch.tensor([0.25, 0.25, 0.5, 0.0]))
