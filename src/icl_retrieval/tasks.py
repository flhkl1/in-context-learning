"""Compositional string-transformation testbed.

A skill is a string function. A task is an ordered composition of 2 or 3 skills.
A query shows one demonstration of a task and asks for its output on a new input.

Each query comes with a pool of candidate memories whose relevance is known:
  - step memories demonstrate one skill. They are relevant iff the skill is in the task.
  - composite memories demonstrate other training tasks on the query's own demo input.
    They resemble the query but teach the wrong skills (disjoint skill sets).

Surface similarity is controlled separately from relevance by `sim`:
  - "high": relevant step memories use the query's demo input as their first pair.
  - "low":  relevant step memories use fresh random inputs.
Composites always reuse the demo input, so they always look similar.
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
VOWELS = "aeiou"


def _shift(s: str) -> str:
    return "".join(chr((ord(c) - 97 + 1) % 26 + 97) for c in s)


def _atbash(s: str) -> str:
    return "".join(chr(219 - ord(c)) for c in s)  # ord("a") + ord("z") = 219


def _swap_pairs(s: str) -> str:
    c = list(s)
    for i in range(0, len(c) - 1, 2):
        c[i], c[i + 1] = c[i + 1], c[i]
    return "".join(c)


def _swap_ends(s: str) -> str:
    return s[-1] + s[1:-1] + s[0] if len(s) > 1 else s


def _vowel_cycle(s: str) -> str:
    return "".join(VOWELS[(VOWELS.index(c) + 1) % 5] if c in VOWELS else c for c in s)


SKILLS = {
    "reverse": lambda s: s[::-1],
    "sort": lambda s: "".join(sorted(s)),
    "shift": _shift,
    "atbash": _atbash,
    "swap_pairs": _swap_pairs,
    "rotate_left": lambda s: s[1:] + s[:1],
    "rotate_right": lambda s: s[-1:] + s[:-1],
    "evens_odds": lambda s: s[0::2] + s[1::2],
    "swap_ends": _swap_ends,
    "vowel_cycle": _vowel_cycle,
    "drop_first": lambda s: s[1:],
    "repeat_last": lambda s: s + s[-1:],
}


# ---------------------------------------------------------------- strings and tasks

def random_string(rng: random.Random, lo: int = 6, hi: int = 8) -> str:
    return "".join(rng.sample(ALPHABET, rng.randint(lo, hi)))


def trace(task, s: str) -> list[str]:
    """[input, after step 1, ..., output]."""
    out = [s]
    for name in task:
        out.append(SKILLS[name](out[-1]))
    return out


def apply(task, s: str) -> str:
    return trace(task, s)[-1]


def informative_input(rng: random.Random, task, avoid=()) -> str:
    """An input on which every step of the task changes the string."""
    while True:
        x = random_string(rng)
        tr = trace(task, x)
        if x not in avoid and all(a != b for a, b in zip(tr, tr[1:])):
            return x


def enumerate_tasks(lengths=(2, 3), n_probes: int = 64, seed: int = 0) -> list[tuple[str, ...]]:
    """Ordered skill compositions whose ground-truth skill set is identifiable.

    A task is dropped if, on a fixed probe set, it computes the same function as a
    shorter composition (e.g. sort after reverse = sort), or as a same-length task
    with a different skill set.
    """
    rng = random.Random(seed)
    probes = [random_string(rng) for _ in range(n_probes)]

    def sig(task):
        return tuple(apply(task, p) for p in probes)

    shorter = {sig(())} | {sig((name,)) for name in SKILLS}
    tasks = []
    for n in sorted(lengths):
        by_sig: dict[tuple, list] = {}
        for task in itertools.permutations(SKILLS, n):
            s = sig(task)
            if s not in shorter:
                by_sig.setdefault(s, []).append(task)
        for group in by_sig.values():
            if len({frozenset(t) for t in group}) == 1:
                tasks.extend(group)
        shorter |= set(by_sig)
    return tasks


def split_tasks(tasks, fracs=(0.7, 0.1, 0.2), seed: int = 0) -> dict[str, list]:
    """Split by unordered skill set, so val/test combinations never appear in training."""
    sets = sorted({frozenset(t) for t in tasks}, key=sorted)
    random.Random(seed).shuffle(sets)
    n_train, n_val = int(fracs[0] * len(sets)), int(fracs[1] * len(sets))
    which = {s: "train" for s in sets[:n_train]}
    which |= {s: "val" for s in sets[n_train:n_train + n_val]}
    which |= {s: "test" for s in sets[n_train + n_val:]}
    out = {"train": [], "val": [], "test": []}
    for t in tasks:
        out[which[frozenset(t)]].append(t)
    assert set().union(*out["train"]) == set(SKILLS), "every skill must appear in training"
    return out


# ---------------------------------------------------------------- queries and memories

def _step_memory(rng, name, pairs_per_step, first_input=None, relevant=False) -> dict:
    pairs = []
    for j in range(pairs_per_step):
        x = first_input if j == 0 and first_input else informative_input(rng, (name,))
        pairs.append([x, SKILLS[name](x)])
    return {"kind": "step", "skills": [name], "pairs": pairs,
            "trace": pairs[0], "relevant": relevant}


def make_query(rng: random.Random, qid: str, task, train_tasks, sim: str,
               n_pool: int = 16, n_composite: int = 4, pairs_per_step: int = 2) -> dict:
    x_d = informative_input(rng, task)
    x_q = informative_input(rng, task, avoid={x_d})
    y_d = apply(task, x_d)

    mems = []
    for name in task:
        # In "high" mode the memory shows the skill on the demo input, if that is informative.
        first = x_d if sim == "high" and SKILLS[name](x_d) != x_d else None
        mems.append(_step_memory(rng, name, pairs_per_step, first, relevant=True))

    others = [s for s in SKILLS if s not in task]
    n_distract = n_pool - n_composite - len(task)
    assert n_distract <= len(others), "pool too large for the number of skills"
    for name in rng.sample(others, n_distract):
        mems.append(_step_memory(rng, name, pairs_per_step))

    candidates = [t for t in train_tasks if not set(t) & set(task)]
    rng.shuffle(candidates)
    composites = [t for t in candidates if apply(t, x_d) != y_d][:n_composite]
    for t in composites:
        tr = trace(t, x_d)
        mems.append({"kind": "composite", "skills": list(t), "pairs": [[x_d, tr[-1]]],
                     "trace": tr, "relevant": False})

    rng.shuffle(mems)
    return {"id": qid, "task": list(task), "sim": sim, "demo": [x_d, y_d],
            "input": x_q, "target": apply(task, x_q), "memories": mems}


def make_queries(n: int, tasks, train_tasks, seed: int, prefix: str, **kw) -> list[dict]:
    """Balanced over task length (2 vs 3 steps) and similarity mode."""
    rng = random.Random(seed)
    by_len: dict[int, list] = {}
    for t in tasks:
        by_len.setdefault(len(t), []).append(t)
    lengths = sorted(by_len)
    return [make_query(rng, f"{prefix}-{i}", rng.choice(by_len[lengths[i % len(lengths)]]),
                       train_tasks, ("high", "low")[(i // len(lengths)) % 2], **kw)
            for i in range(n)]


# ---------------------------------------------------------------- text formats

def spaced(s: str) -> str:
    """Space-separate characters so the tokenizer sees one letter per token."""
    return " ".join(s)


def memory_text(m: dict) -> str:
    tag = "Step" if m["kind"] == "step" else "Example"
    return "\n".join(f"{tag}: {spaced(x)} -> {spaced(y)}" for x, y in m["pairs"])


def query_text(q: dict) -> str:
    x, y = q["demo"]
    return f"Example: {spaced(x)} -> {spaced(y)}\nInput: {spaced(q['input'])} ->"


def build_prompt(q: dict, memories: list[dict]) -> str:
    return "\n\n".join([memory_text(m) for m in memories] + [query_text(q)])


def target_text(q: dict) -> str:
    return " " + spaced(q["target"]) + "\n"


# ---------------------------------------------------------------- io

def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
