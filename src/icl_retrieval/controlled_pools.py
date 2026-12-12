"""Controlled pools: vary only the number of relevant-but-unneeded memories (exploratory, Dec 11).

For each test query we keep the query itself, all of its needed memories and the pool size (16), and set the
number c of relevant-but-unneeded memories to 0, 1, ..., c_max; the remaining slots hold irrelevant memories.
`relevant` and `needed` are exactly the labels of tasks.py (`_memory`):
  relevant  the memory shows at least one of the task's skills;
  needed    the memory shows a skill in q["needed"] (a parametric skill whose value changes this answer).

Levels are nested, so neighbouring levels differ by one swap:
  relevant-but-unneeded list  the original pool's ones (step memories first, else pool order), then fresh composites;
  irrelevant list             the original pool's ones (pool order), then fresh composites;
  level c = needed + first c relevant-but-unneeded + first (16 - |needed| - c) irrelevant.
When c equals the original count, the level holds exactly the original pool's memories.
Fresh composites come from the same composite tasks as the test pools (learner + retriever combinations), are
generated in the query's own world with tasks._memory, never share a skill set with the task or with a memory
already in the pool, and skip degenerate ones (as make_query does).

A query can reach c >= 1 only if one of its task skills is not needed (a parameter-free skill, or a parametric
skill whose value does not change this answer). Queries that cannot reach c_max are dropped from every level.
"""
from __future__ import annotations

import random

from .tasks import _memory

POOL_SIZE = 16


def _fresh(rng, q, composite_tasks, used, want, kind):
    """Up to `want` new composite memories of one kind ("ru" or "irrelevant") in q's world."""
    task, needed = set(q["task"]), set(q["needed"])
    unneeded = task - needed
    if kind == "ru":
        options = [t for t in composite_tasks if set(t) & unneeded and not set(t) & needed]
    else:
        options = [t for t in composite_tasks if not set(t) & task]
    options = [t for t in options if frozenset(t) not in used]
    rng.shuffle(options)
    out = []
    for t in options:
        if len(out) == want:
            break
        if frozenset(t) in used:
            continue
        try:
            m = _memory(rng, t, q["world"], q["task"], q["needed"])
        except ValueError:
            continue
        assert m["relevant"] == (kind == "ru") and not m["needed"]
        used.add(frozenset(t))
        out.append(m)
    return out


def controlled_levels(q: dict, composite_tasks, c_max: int = 4, seed: int = 0) -> list[dict] | None:
    """The query at levels c = 0..c_max (list of query dicts), or None if it cannot reach c_max."""
    if not set(q["task"]) - set(q["needed"]):
        return None
    rng = random.Random(f"{seed}|{q['id']}")
    mems = q["memories"]
    needed = [m for m in mems if m["needed"]]
    ru = sorted((m for m in mems if m["relevant"] and not m["needed"]), key=lambda m: m["kind"] != "step")
    irr = [m for m in mems if not m["relevant"]]
    n_irr = POOL_SIZE - len(needed)  # irrelevant memories needed at c = 0
    if n_irr < c_max:
        return None
    used = {frozenset(m["skills"]) for m in mems} | {frozenset(q["task"])}
    ru = ru + _fresh(rng, q, composite_tasks, used, max(0, c_max - len(ru)), "ru")
    irr = irr + _fresh(rng, q, composite_tasks, used, max(0, n_irr - len(irr)), "irrelevant")
    if len(ru) < c_max or len(irr) < n_irr:
        return None
    c_original = sum(m["relevant"] and not m["needed"] for m in mems)
    levels = []
    for c in range(c_max + 1):
        pool = needed + ru[:c] + irr[:n_irr - c]
        random.Random(f"{seed}|{q['id']}|{c}").shuffle(pool)
        levels.append(q | {"memories": [dict(m) for m in pool], "c": c, "c_original": c_original})
    return levels


def build_controlled(queries, composite_tasks, c_max: int = 4, seed: int = 0):
    """Returns (levels, dropped): levels[c] is the list of level-c queries, in input order; dropped lists ids."""
    levels = [[] for _ in range(c_max + 1)]
    dropped = []
    for q in queries:
        ls = controlled_levels(q, composite_tasks, c_max, seed)
        if ls is None:
            dropped.append(q["id"])
            continue
        for c, x in enumerate(ls):
            levels[c].append(x)
    return levels, dropped
