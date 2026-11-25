"""Compositional string-transformation testbed with hidden per-query parameters.

Skills are string functions, most with a parameter (shift by k, rotate by r, ...).
Every query lives in its own world: one hidden value per parametric skill, drawn
fresh for that query. Fine-tuning teaches the learner what each skill does; only the
query's memories reveal how the skills behave in its world. So memories carry
information the learner cannot get anywhere else.

What the query itself shows (`mode`):
  named  the query names its skills in order: "Task: shift, rotate".
  demo   the query shows one demonstration under default parameters, which identifies
         the skills; the new input then runs under the query's world.

Each query's pool holds 16 memories, all generated in its world:
  - one step memory per skill (11), each with 2 input/output pairs;
  - 5 composites (other training tasks), 2 pairs each.
Every memory uses the same "Example:" format, so its kind shows only in its behavior.

Ground-truth labels per memory (used for evaluation and the documented GT baselines):
  relevant  it demonstrates at least one of the task's skills;
  needed    it demonstrates a skill whose hidden parameter changes this query's answer.
Parameter-free skills (reverse, sort, atbash, swap_ends) give memories that are
relevant but not needed: the learner already knows them exactly.

Step-by-step targets (`steps=True`, set by make_data.py --steps): the learner writes
every intermediate string, "Input: x -> y1 -> y2 -> y", so each output segment is one
skill applied to a visible string. Without them a small learner fits its training
combinations as whole functions and fails on held-out ones. Memories keep the one-step
format; accuracy is scored on the final segment only.

Surface overlap between a query and its memories varies naturally (`sim="natural"`).
A separate stress set forces it: "high" shows needed skills on the query's input,
"low" shows skill-disjoint composites on the query's input.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path

ALPHABET = "abcdefghijklmnopqrstuvwxyz"
VOWELS = "aeiou"


def _shift(s, k):
    return "".join(chr((ord(c) - 97 + k) % 26 + 97) for c in s)


def _rotate(s, r):  # r > 0 rotates left, r < 0 rotates right
    r %= len(s)
    return s[r:] + s[:r]


def _vowel_cycle(s, k):
    return "".join(VOWELS[(VOWELS.index(c) + k) % 5] if c in VOWELS else c for c in s)


def _interleave(s, k):
    return "".join(s[i::k] for i in range(k))


def _reverse_blocks(s, k):
    return "".join(s[i:i + k][::-1] for i in range(0, len(s), k))


def _swap_ends(s, _):
    return s[-1] + s[1:-1] + s[0] if len(s) > 1 else s


# name -> (function(s, p), parameter values; the first value is the default)
SKILLS = {
    "shift": (_shift, (1, 2, 3, 4, 5)),
    "rotate": (_rotate, (1, 2, -1, -2)),
    "drop_front": (lambda s, n: s[n:], (1, 2, 3)),
    "repeat_last": (lambda s, n: s + s[-1] * n, (1, 2, 3)),
    "vowel_cycle": (_vowel_cycle, (1, 2, 3, 4)),
    "interleave": (_interleave, (2, 3)),
    "reverse_blocks": (_reverse_blocks, (2, 3)),
    "reverse": (lambda s, _: s[::-1], (None,)),
    "sort": (lambda s, _: "".join(sorted(s)), (None,)),
    "atbash": (lambda s, _: "".join(chr(219 - ord(c)) for c in s), (None,)),
    "swap_ends": (_swap_ends, (None,)),
}
DEFAULTS = {name: values[0] for name, (_, values) in SKILLS.items()}
PARAMETRIC = [name for name, (_, values) in SKILLS.items() if len(values) > 1]

# The "visible" skill set (make_data.py --skills visible). Every parametric skill writes its
# parameter verbatim into its output, so a learner can copy it from a demonstration instead of
# inferring it. The default set above needs computed parameters (shift amount, drop count, ...),
# which a 0.5B learner did not learn to read from memories; it read only repeat_last's.
VISIBLE_SKILLS = {
    "append": (lambda s, p: s + p, ("xq", "zj", "vk", "wy")),
    "prepend": (lambda s, p: p + s, ("bm", "fh", "gp", "cn")),
    "vowel_to": (lambda s, c: "".join(c if ch in VOWELS else ch for ch in s), ("z", "q", "x", "j")),
    "insert_mid": (lambda s, c: s[:len(s) // 2] + c + s[len(s) // 2:], ("k", "w", "y", "v")),
    "repeat_first": (lambda s, n: s[0] * n + s, (1, 2, 3)),
    "repeat_last": SKILLS["repeat_last"],
    "wrap": (lambda s, c: c + s + c, ("h", "p", "g")),
    "reverse": SKILLS["reverse"],
    "sort": SKILLS["sort"],
    "atbash": SKILLS["atbash"],
    "swap_ends": SKILLS["swap_ends"],
}
REGISTRY = SKILLS | VISIBLE_SKILLS  # every skill by name, for running tasks
SKILL_SETS = {"v2": list(SKILLS), "visible": list(VISIBLE_SKILLS)}
REGISTRY_DEFAULTS = {name: values[0] for name, (_, values) in REGISTRY.items()}


def is_parametric(name: str) -> bool:
    return len(REGISTRY[name][1]) > 1


# ---------------------------------------------------------------- running tasks

def random_string(rng: random.Random, lo: int = 6, hi: int = 8) -> str:
    return "".join(rng.sample(ALPHABET, rng.randint(lo, hi)))


def trace(task, s: str, world: dict) -> list[str]:
    """[input, after step 1, ..., output] under the given parameters."""
    out = [s]
    for name in task:
        out.append(REGISTRY[name][0](out[-1], world[name]))
    return out


def run(task, s: str, world: dict) -> str:
    return trace(task, s, world)[-1]


def draw_world(rng: random.Random, skills=None) -> dict:
    return {name: rng.choice(REGISTRY[name][1]) for name in (skills or SKILLS)}


def informative_input(rng: random.Random, task, world: dict, avoid=(), tries: int = 500) -> str:
    """An input on which every step of the task changes the string. Raises ValueError
    if none is found: some parameter values make a step a no-op on every input
    (repeat_last then rotate right leaves both ends equal, so swap_ends does nothing)."""
    for _ in range(tries):
        x = random_string(rng)
        tr = trace(task, x, world)
        if x not in avoid and all(a != b for a, b in zip(tr, tr[1:])):
            return x
    raise ValueError(f"no informative input for {task} in this world")


def _variants(task, world):
    """All worlds that differ from `world` only on the task's parametric skills."""
    names = [s for s in task if is_parametric(s)]
    for combo in itertools.product(*(REGISTRY[s][1] for s in names)):
        yield world | dict(zip(names, combo))


def needed_skills(task, world: dict, x: str) -> list[str]:
    """Parametric skills whose value changes the answer on x, all else fixed."""
    y = run(task, x, world)
    return [s for s in task if is_parametric(s)
            and any(run(task, x, world | {s: v}) != y for v in REGISTRY[s][1])]


def n_answers(task, world: dict, x: str) -> int:
    """Distinct answers over all parameter values of the task's skills.
    1 / n_answers is the best accuracy possible without memories."""
    return len({run(task, x, w) for w in _variants(task, world)})


def enumerate_tasks(lengths=(2, 3), n_probes: int = 64, seed: int = 0, skills=None) -> list[tuple[str, ...]]:
    """Ordered skill compositions with at least one parametric skill, where every skill
    matters and the skill set is identifiable from behavior under default parameters.

    A task is dropped if, on a fixed probe set, it computes the same function as a
    shorter composition (e.g. sort after reverse = sort), or as a same-length task
    with a different skill set.
    """
    rng = random.Random(seed)
    probes = [random_string(rng) for _ in range(n_probes)]

    names = list(skills or SKILLS)

    def sig(task):
        return tuple(run(task, p, REGISTRY_DEFAULTS) for p in probes)

    shorter = {sig(())} | {sig((name,)) for name in names}
    tasks = []
    for n in sorted(lengths):
        by_sig: dict[tuple, list] = {}
        for task in itertools.permutations(names, n):
            s = sig(task)
            if s not in shorter:
                by_sig.setdefault(s, []).append(task)
        for group in by_sig.values():
            if len({frozenset(t) for t in group}) == 1:
                tasks.extend(t for t in group if any(is_parametric(s) for s in t))
        shorter |= set(by_sig)
    return tasks


SPLITS = ("learner", "retriever", "val", "test")


def split_tasks(tasks, fracs=(0.35, 0.35, 0.1, 0.2), seed: int = 0, skills=None) -> dict[str, list]:
    """Split by unordered skill set. The learner and the retriever train on disjoint
    combinations; val and test combinations appear in neither."""
    sets = sorted({frozenset(t) for t in tasks}, key=sorted)
    random.Random(seed).shuffle(sets)
    bounds = [round(sum(fracs[:i]) * len(sets)) for i in range(len(fracs) + 1)]
    which = {s: SPLITS[i] for i in range(len(SPLITS)) for s in sets[bounds[i]:bounds[i + 1]]}
    out = {name: [] for name in SPLITS}
    for t in tasks:
        out[which[frozenset(t)]].append(t)
    for name in ("learner", "retriever"):
        assert set().union(*out[name]) == set(skills or SKILLS), f"every skill must appear in {name}; try another seed"
    return out


# ---------------------------------------------------------------- queries and memories

def _memory(rng, skills, world, task, needed, first_input=None, pairs_per_memory=2) -> dict:
    pairs = []
    for j in range(pairs_per_memory):
        x = first_input if j == 0 and first_input else informative_input(rng, skills, world)
        pairs.append([x, run(skills, x, world)])
    return {"kind": "step" if len(skills) == 1 else "composite", "skills": list(skills),
            "pairs": pairs, "relevant": bool(set(skills) & set(task)),
            "needed": bool(set(skills) & set(needed))}


def make_query(rng: random.Random, qid: str, task, composite_tasks, mode: str = "named",
               sim: str = "natural", n_composite: int = 5, steps: bool = False, skills=None) -> dict:
    skills = list(skills or SKILLS)
    while True:  # every query needs at least one memory that changes its answer
        world = draw_world(rng, skills)
        try:
            x = informative_input(rng, task, world)
        except ValueError:
            continue
        needed = needed_skills(task, world, x)
        if needed:
            break
    q = {"id": qid, "mode": mode, "task": list(task), "sim": sim, "world": world,
         "input": x, "target": run(task, x, world), "needed": needed, "steps": steps,
         "n_answers": n_answers(task, world, x)}
    if mode == "demo":
        xd = informative_input(rng, task, REGISTRY_DEFAULTS, avoid={x})
        q["demo"] = [xd, run(task, xd, REGISTRY_DEFAULTS)]

    mems = []
    for name in skills:
        tr = trace((name,), x, world)
        first = x if sim == "high" and name in task and tr[0] != tr[1] else None
        mems.append(_memory(rng, (name,), world, task, needed, first))

    if sim == "low":  # bait: composites that share nothing with the task, shown on its input
        options = [t for t in composite_tasks if not set(t) & set(task)]
    else:
        options = [t for t in composite_tasks if frozenset(t) != frozenset(task)]
    rng.shuffle(options)
    composites = []
    for t in options:  # skip composites that are degenerate in this world
        tr = trace(t, x, world)
        first = x if sim == "low" and all(a != b for a, b in zip(tr, tr[1:])) else None
        try:
            composites.append(_memory(rng, t, world, task, needed, first))
        except ValueError:
            continue
        if len(composites) == n_composite:
            break
    mems += composites

    rng.shuffle(mems)
    q["memories"] = mems
    return q


def make_queries(n: int, tasks, composite_tasks, seed: int, prefix: str,
                 mode: str = "named", stress: bool = False, steps: bool = False, skills=None) -> list[dict]:
    """Balanced over task length; a stress set also alternates sim high / low."""
    rng = random.Random(seed)
    by_len: dict[int, list] = {}
    for t in tasks:
        by_len.setdefault(len(t), []).append(t)
    lengths = sorted(by_len)
    out = []
    for i in range(n):
        sim = ("high", "low")[(i // len(lengths)) % 2] if stress else "natural"
        task = rng.choice(by_len[lengths[i % len(lengths)]])
        out.append(make_query(rng, f"{prefix}-{i}", task, composite_tasks, mode, sim, steps=steps, skills=skills))
    return out


# ---------------------------------------------------------------- text formats

def spaced(s: str) -> str:
    """Space-separate characters so the tokenizer sees one letter per token."""
    return " ".join(s)


def memory_text(m: dict) -> str:
    return "\n".join(f"Example: {spaced(x)} -> {spaced(y)}" for x, y in m["pairs"])


def task_text(q: dict) -> str:
    """The part of the query that says what to do. Retrieval reads only this."""
    if q["mode"] == "named":
        return "Task: " + ", ".join(q["task"])
    x, y = q["demo"]
    return f"Task: {spaced(x)} -> {spaced(y)}"


def query_text(q: dict) -> str:
    return f"{task_text(q)}\nInput: {spaced(q['input'])} ->"


def build_prompt(q: dict, memories: list[dict]) -> str:
    return "\n\n".join([memory_text(m) for m in memories] + [query_text(q)])


def target_text(q: dict) -> str:
    """The scored continuation of the prompt. With q["steps"], every intermediate
    string: " y1 -> y2 -> y\n"; otherwise just " y\n"."""
    if q.get("steps"):
        outs = trace(q["task"], q["input"], q["world"])[1:]
        return " " + " -> ".join(spaced(y) for y in outs) + "\n"
    return " " + spaced(q["target"]) + "\n"


def final_answer(pred: str) -> str:
    """The last segment of a generated continuation (the whole string without steps)."""
    return pred.split("->")[-1].strip()


def combo(q: dict) -> str:
    """The query's unordered skill combination: the unit for bootstrap resampling."""
    return "+".join(sorted(q["task"]))


# ---------------------------------------------------------------- io

def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def file_hash(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
