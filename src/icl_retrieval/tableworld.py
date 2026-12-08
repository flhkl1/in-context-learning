"""TableWorld: a VLA-motivated task set where memories can be complements.

A *memory* is one past demonstration from this scene (instruction -> action tokens), the
*world* is the scene's hidden conventions, a *query* is a new instruction of 1-3
sub-instructions joined by "then", and the learner must output the action tokens.
Design and hypotheses: experiments/2026-12-07_tableworld/README.md.

World (drawn fresh for every query)
  loc[item]    where each of 6 items is kept: i.i.d. uniform over 4 containers
  mech[cont]   how each container opens: a uniform random PERMUTATION of 4 mechanisms
  bin[colour]  i.i.d. uniform over 4 bins;  grasp[shape]  i.i.d. uniform over 3 grasps
  cam, tool    two independent calibration shifts in Z_5

Skills (family: instruction -> action tokens)
  F1 additive  sort <colour> <shape> -> GRASP <grasp[shape]> ; MOVE <bin[colour]> ; RELEASE
  F2 chain     fetch <item>          -> REACH <loc[item]> ; OPEN <mech[loc[item]]> ; PICK <item> ; HOME
  F3 joint     press <k>             -> PRESS <(k + cam + tool) mod 5>
  P  no facts  wipe / home / wave    -> fixed tokens
Memory-only skills: stow <item> (reveals loc[item]), open <container> (reveals
mech[container]), calib_cam (cam), calib_tool (tool). Composite memories (a fetch of another
item, a press of another k) are added with a small probability; a press composite reveals
cam + tool in one go, so it is a one-memory substitute for the two calibration demos.

Record schema: the same keys as tasks.py, so tasks.build_prompt / memory_text / query_text /
target_text work UNCHANGED on these records. Fields that differ from the string testbed:
  input, target, pairs[i][j]  LISTS of word tokens, not strings. tasks.spaced() is " ".join,
              so the text comes out word-level ("Example: stow mug -> PICK mug ; MOVE box ;
              RELEASE") with no change to tasks.py. One pair per memory (one demonstration).
  task        sub-instructions WITH their arguments (["fetch mug", "wipe"]), so the part of
              the query that retrieval reads ("Task: fetch mug, wipe") names the item. The
              argument-free verbs are in `skills`; the split unit is `combo` ("fetch+wipe").
  subs        the sub-instructions as token lists ([["fetch", "mug"], ["wipe"]]).
  family      "F1" | "F2" | "F3" or a "+"-joined mix: the families of the parametric skills.
  world       nested dict {loc, mech, bin, grasp, cam, tool} instead of one value per skill.
  needed      the needed FACT keys ("loc[mug]", "mech[box]", "cam+tool", ...), not skill names;
              its length is the size of a minimum sufficient set of memories (the budget "n").
  n_answers   12 per sort, 16 per fetch, 5 per press, multiplied.
  substitutes indices of composite memories in the pool (they split credit).
  memories[i].skills  [verb] + the fact keys the memory reveals, so metrics.skill_hit_rate
              gives the fraction of needed facts covered, unchanged.
  memories[i].family  F1 | F2 | F3 | P;  memories[i].fact  the revealed fact keys, "+"-joined.
  memories[i].relevant  it belongs to the family of one of the query's sub-instructions
              (for P: it shows a parameter-free skill the query contains).
  memories[i].needed    it reveals a needed fact, i.e. it belongs to a minimum-size set of
              memories that makes the ideal learner certain of the answer (duplicates count).
  mode = "named", sim = "natural", steps = False always.
This module must not import torch.
"""
from __future__ import annotations

import itertools
import random

from .tasks import (build_prompt, memory_text, query_text, read_jsonl, target_text,  # noqa: F401
                    task_text, write_jsonl)

ITEMS = ("mug", "key", "tape", "pen", "cup", "book")
CONTAINERS = ("drawer", "cabinet", "box", "locker")
MECHS = ("pull", "slide", "lift", "twist")
COLOURS = ("red", "blue", "green", "yellow")
BINS = ("binA", "binB", "binC", "binD")
SHAPES = ("cube", "ball", "ring")
GRASPS = ("top", "side", "pinch")
Z = 5
PFREE = {"wipe": ("CLOTH", ";", "SWEEP"), "home": ("RETRACT", ";", "PARK"), "wave": ("RAISE", ";", "WAVE")}
FAMILY = {"sort": "F1", "fetch": "F2", "stow": "F2", "open": "F2", "press": "F3",
          "calib_cam": "F3", "calib_tool": "F3"} | {v: "P" for v in PFREE}
QUERY_SKILLS = ("sort", "fetch", "press") + tuple(PFREE)
PARAMETRIC = ("sort", "fetch", "press")
N_ANSWERS = {"sort": len(BINS) * len(GRASPS), "fetch": len(CONTAINERS) * len(MECHS), "press": Z}
SPLITS = ("learner", "retriever", "val", "test")
FAMILIES = ("F1", "F2", "F3")


# ---------------------------------------------------------------- world and skills

def draw_world(rng: random.Random) -> dict:
    mech = list(MECHS)
    rng.shuffle(mech)
    return {"loc": {i: rng.choice(CONTAINERS) for i in ITEMS}, "mech": dict(zip(CONTAINERS, mech)),
            "bin": {c: rng.choice(BINS) for c in COLOURS}, "grasp": {s: rng.choice(GRASPS) for s in SHAPES},
            "cam": rng.randrange(Z), "tool": rng.randrange(Z)}


def act(sub, world: dict) -> list[str]:
    """Action tokens of one (sub-)instruction, given as a token list, in this world."""
    verb, args = sub[0], sub[1:]
    if verb == "sort":
        return ["GRASP", world["grasp"][args[1]], ";", "MOVE", world["bin"][args[0]], ";", "RELEASE"]
    if verb == "fetch":
        c = world["loc"][args[0]]
        return ["REACH", c, ";", "OPEN", world["mech"][c], ";", "PICK", args[0], ";", "HOME"]
    if verb == "press":
        return ["PRESS", str((int(args[0]) + world["cam"] + world["tool"]) % Z)]
    if verb == "stow":
        return ["PICK", args[0], ";", "MOVE", world["loc"][args[0]], ";", "RELEASE"]
    if verb == "open":
        return ["REACH", args[0], ";", "OPEN", world["mech"][args[0]]]
    if verb == "calib_cam":
        return ["LOOK", ";", "SEE", str(world["cam"])]
    if verb == "calib_tool":
        return ["TOUCH", ";", "FEEL", str(world["tool"])]
    return list(PFREE[verb])


def facts_of(x, y) -> dict:
    """The hidden facts one demonstration (instruction tokens x, action tokens y) reveals,
    read from its text alone. Keys: loc[item], mech[container], bin[colour], grasp[shape],
    cam, tool, cam+tool."""
    verb, args = x[0], x[1:]
    if verb == "sort":
        return {f"grasp[{args[1]}]": y[1], f"bin[{args[0]}]": y[4]}
    if verb == "fetch":
        return {f"loc[{args[0]}]": y[1], f"mech[{y[1]}]": y[4]}
    if verb == "press":
        return {"cam+tool": (int(y[1]) - int(args[0])) % Z}
    if verb == "stow":
        return {f"loc[{args[0]}]": y[4]}
    if verb == "open":
        return {f"mech[{args[0]}]": y[4]}
    if verb == "calib_cam":
        return {"cam": int(y[3])}
    if verb == "calib_tool":
        return {"tool": int(y[3])}
    return {}


def split_subs(tokens) -> list[list[str]]:
    """["fetch", "mug", "then", "wipe"] -> [["fetch", "mug"], ["wipe"]]."""
    return [list(g) for k, g in itertools.groupby(tokens, lambda t: t == "then") if not k]


def run(subs, world: dict) -> list[str]:
    out: list[str] = []
    for sub in subs:
        out += ([";"] if out else []) + act(sub, world)
    return out


def needed_facts(subs, world: dict, memories=()) -> list[str]:
    """Fact keys of a minimum-size sufficient set. With a press composite in the pool the
    one-memory route (cam+tool) is the minimum; otherwise press needs cam and tool."""
    out = []
    for sub in subs:
        if sub[0] == "sort":
            out += [f"grasp[{sub[2]}]", f"bin[{sub[1]}]"]
        elif sub[0] == "fetch":
            out += [f"loc[{sub[1]}]", f"mech[{world['loc'][sub[1]]}]"]
        elif sub[0] == "press":
            out += ["cam+tool"] if any("cam+tool" in m["skills"] for m in memories) else ["cam", "tool"]
    return out


# ---------------------------------------------------------------- tasks and splits

def family_of(task) -> str:
    return "+".join(sorted({FAMILY[v] for v in task} - {"P"}))


def enumerate_tasks(lengths=(1, 2, 3)) -> list[tuple[str, ...]]:
    """Ordered lists of distinct skills with at least one parametric skill."""
    return [t for n in lengths for t in itertools.permutations(QUERY_SKILLS, n) if set(t) & set(PARAMETRIC)]


_DEAL = {7: ("learner", "retriever", "test", "test", "val", "learner", "retriever"),
         4: ("learner", "retriever", "test", "val"), 1: ("test",)}


def split_tasks(tasks, seed: int = 0) -> dict[str, list]:
    """Split by unordered skill combination, stratified by family mix so every family has
    held-out single-family combinations in test (the per-family test sets). The learner and
    the retriever train on disjoint combinations; val and test appear in neither. Every
    skill appears in both training splits (the shuffle is redrawn until it does)."""
    groups: dict[str, list] = {}
    for s in sorted({frozenset(t) for t in tasks}, key=sorted):
        groups.setdefault(family_of(s), []).append(s)
    for attempt in range(1000):
        rng = random.Random(seed * 1000 + attempt)
        which = {}
        for fam in sorted(groups):
            sets = list(groups[fam])
            rng.shuffle(sets)
            which.update(zip(sets, _DEAL[len(sets)]))
        cover = {name: set().union(*[s for s, w in which.items() if w == name]) for name in ("learner", "retriever")}
        if all(c == set(QUERY_SKILLS) for c in cover.values()):
            break
    out = {name: [] for name in SPLITS}
    for t in tasks:
        out[which[frozenset(t)]].append(t)
    return out


# ---------------------------------------------------------------- queries and memories

def _memory(instr, world: dict, kind: str = "step") -> dict:
    x = [str(t) for t in instr]
    y = act(x, world)
    facts = facts_of(x, y)
    return {"kind": kind, "skills": [x[0]] + list(facts), "pairs": [[x, y]],
            "family": FAMILY[x[0]], "fact": "+".join(facts), "relevant": False, "needed": False}


def label_pool(q: dict) -> dict:
    """Set q["needed"] and every memory's relevant / needed label from the pool itself."""
    verbs = {s[0] for s in q["subs"]}
    fams = {FAMILY[v] for v in verbs} - {"P"}
    q["needed"] = needed_facts(q["subs"], q["world"], q["memories"])
    for m in q["memories"]:
        m["relevant"] = m["family"] in fams or (m["family"] == "P" and m["skills"][0] in verbs)
        m["needed"] = bool(set(m["skills"][1:]) & set(q["needed"]))
    q["substitutes"] = [i for i, m in enumerate(q["memories"]) if m["kind"] == "composite"]
    return q


def make_query(rng: random.Random, qid: str, task, pool: int = 16, p_dup: float = 0.15,
               p_comp: float = 0.15) -> dict:
    world = draw_world(rng)
    subs, forced, cands = [], [], []
    colour = shape = item = None
    for verb in task:
        if verb == "sort":
            colour, shape = rng.choice(COLOURS), rng.choice(SHAPES)
            subs.append(["sort", colour, shape])
            same_c = [("sort", colour, s) for s in SHAPES if s != shape]     # reveal bin[colour]
            same_s = [("sort", c, shape) for c in COLOURS if c != colour]    # reveal grasp[shape]
            rng.shuffle(same_c), rng.shuffle(same_s)
            forced += [(same_c.pop(), "step"), (same_s.pop(), "step")]
            if rng.random() < p_dup:
                forced.append((rng.choice([same_c, same_s]).pop(), "step"))
        elif verb == "fetch":
            item = rng.choice(ITEMS)
            subs.append(["fetch", item])
            forced += [(("stow", item), "step")] + [(("open", c), "step") for c in CONTAINERS]
            if rng.random() < p_comp:  # a full fetch of another item: reveals that item's container and its mechanism
                forced.append((("fetch", rng.choice([i for i in ITEMS if i != item])), "composite"))
            if rng.random() < p_dup:
                forced.append((rng.choice([("stow", item), ("open", world["loc"][item])]), "step"))
        elif verb == "press":
            k = rng.randrange(Z)
            subs.append(["press", str(k)])
            forced += [(("calib_cam",), "step"), (("calib_tool",), "step")]
            if rng.random() < p_comp:  # reveals cam + tool in one go: a one-memory substitute
                forced.append((("press", rng.choice([j for j in range(Z) if j != k])), "composite"))
            if rng.random() < p_dup:
                forced.append((rng.choice([("calib_cam",), ("calib_tool",)]), "step"))
        else:
            subs.append([verb])
            forced.append(((verb,), "step"))
    # distractors of the same surface kinds; none reveals a needed fact
    cands += [("stow", i) for i in ITEMS if i != item]
    if item is None:
        cands += [("open", c) for c in CONTAINERS]
    cands += [("sort", c, s) for c in COLOURS for s in SHAPES if c != colour and s != shape]
    if "press" not in task:
        cands += [("calib_cam",), ("calib_tool",)]
    cands += [(v,) for v in PFREE if v not in task]
    mems = [_memory(i, world, kind) for i, kind in forced + [(c, "step") for c in rng.sample(cands, pool - len(forced))]]
    rng.shuffle(mems)
    x = [t for i, s in enumerate(subs) for t in (["then"] if i else []) + s]
    q = {"id": qid, "mode": "named", "task": [" ".join(s) for s in subs], "sim": "natural", "world": world,
         "input": x, "target": run(subs, world), "needed": [], "steps": False,
         "n_answers": int(_prod(N_ANSWERS.get(v, 1) for v in task)), "skills": list(task),
         "combo": "+".join(sorted(task)), "family": family_of(task), "subs": subs, "memories": mems}
    return label_pool(q)


def _prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


def make_queries(n: int, tasks, seed: int, prefix: str, **kw) -> list[dict]:
    """Balanced over the number of sub-instructions, as in tasks.make_queries."""
    rng = random.Random(seed)
    by_len: dict[int, list] = {}
    for t in tasks:
        by_len.setdefault(len(t), []).append(t)
    lengths = sorted(by_len)
    return [make_query(rng, f"{prefix}-{i}", rng.choice(by_len[lengths[i % len(lengths)]]), **kw) for i in range(n)]


def make_sets(seed: int = 0, n_learner: int = 6000, n_retriever: int = 3000, n_val: int = 300,
              n_test: int = 2000, n_family: int = 2000, only=None) -> tuple[dict, dict]:
    """All data sets for one seed: learner / retriever / val / test plus one test set per
    family (test_F1, test_F2, test_F3: test combinations whose only parametric skill is from
    that family). Returns (sets, split). `only` restricts which sets are generated."""
    split = split_tasks(enumerate_tasks(), seed)
    plan = {"learner": (n_learner, split["learner"], 1), "retriever": (n_retriever, split["retriever"], 2),
            "val": (n_val, split["val"], 3), "test": (n_test, split["test"], 4)}
    for j, fam in enumerate(FAMILIES):
        plan[f"test_{fam}"] = (n_family, [t for t in split["test"] if family_of(t) == fam], 5 + j)
    sets = {name: make_queries(n, tasks, seed * 100 + off, name) for name, (n, tasks, off) in plan.items()
            if only is None or name in only}
    return sets, split


def combo(q: dict) -> str:
    """The query's unordered skill combination (argument-free): the split unit."""
    return q["combo"]


def parse_prompt(prompt: str):
    """Inverse of tasks.build_prompt for TableWorld text: ([(instruction tokens, action
    tokens), ...] for every Example line, the query's instruction tokens)."""
    demos, instr = [], None
    for line in prompt.split("\n"):
        line = line.strip()
        if line.startswith("Example:"):
            x, y = line[len("Example:"):].split("->")
            demos.append((x.split(), y.split()))
        elif line.startswith("Input:"):
            instr = line[len("Input:"):].rsplit("->", 1)[0].split()
    return demos, instr
