"""Placeholder sanity-check task (to be replaced by the real compositional task).

Hidden string rules. A query uses one rule; the candidate pool mixes demos of every
rule. Sanity check: same-rule demos should get the largest usefulness gains.
"""
from __future__ import annotations

import random

from .frozen_model import Example

RULES = {
    "reverse": lambda w: w[::-1],
    "upper": lambda w: w.upper(),
    "sort": lambda w: "".join(sorted(w)),
    "double": lambda w: w + w,
    "first_last": lambda w: w[0] + w[-1],
}


def random_word(rng: random.Random, n: int = 5) -> str:
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n))


def make_example(rule: str, rng: random.Random) -> Example:
    w = random_word(rng)
    return Example(input=w, output=RULES[rule](w), meta={"rule": rule})


def make_pool(rng: random.Random, per_rule: int = 4) -> list[Example]:
    return [make_example(r, rng) for r in RULES for _ in range(per_rule)]
