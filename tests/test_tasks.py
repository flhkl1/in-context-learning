import itertools

import pytest

from icl_retrieval.tasks import (DEFAULTS, PARAMETRIC, SKILLS, build_prompt, enumerate_tasks, final_answer,
                                 make_queries, memory_text, n_answers, needed_skills, run, split_tasks,
                                 target_text, task_text)


@pytest.fixture(scope="module")
def split():
    return split_tasks(enumerate_tasks())


def test_parameter_values_are_distinguishable():
    # On a typical input, every value of every parametric skill gives a different output
    x = "qwertyu"
    for name in PARAMETRIC:
        fn, values = SKILLS[name]
        outputs = {fn("aeiqwrt" if name == "vowel_cycle" else x, v) for v in values}
        assert len(outputs) == len(values), name


def test_tasks_are_identifiable_and_parametric(split):
    tasks = enumerate_tasks()
    assert ("reverse", "sort") not in tasks and ("rotate", "sort") not in tasks
    assert all(set(t) & set(PARAMETRIC) for t in tasks)


def test_splits_are_disjoint(split):
    sets = {k: {frozenset(t) for t in v} for k, v in split.items()}
    for a, b in itertools.combinations(sets, 2):
        assert not sets[a] & sets[b], (a, b)


@pytest.mark.parametrize("mode", ["named", "demo"])
def test_query_pool(split, mode):
    for q in make_queries(30, split["test"], split["learner"], seed=0, prefix="t", mode=mode):
        world, mems = q["world"], q["memories"]
        assert len(mems) == 16 and run(q["task"], q["input"], world) == q["target"]
        assert q["needed"] and set(q["needed"]) <= set(q["task"]) & set(PARAMETRIC)
        assert q["needed"] == needed_skills(q["task"], world, q["input"])
        assert 1 <= q["n_answers"] == n_answers(q["task"], world, q["input"])
        for m in mems:  # every memory runs in the query's world
            assert all(run(m["skills"], x, world) == y for x, y in m["pairs"])
            assert m["relevant"] == bool(set(m["skills"]) & set(q["task"]))
            assert m["needed"] == bool(set(m["skills"]) & set(q["needed"]))
        assert sorted(m["skills"][0] for m in mems if m["kind"] == "step") == sorted(SKILLS)
        if mode == "demo":
            assert run(q["task"], q["demo"][0], DEFAULTS) == q["demo"][1]


def test_one_memory_format(split):
    q = make_queries(1, split["test"], split["learner"], seed=0, prefix="t")[0]
    for m in q["memories"]:
        lines = memory_text(m).split("\n")
        assert len(lines) == 2 and all(line.startswith("Example: ") for line in lines)
    assert task_text(q) == "Task: " + ", ".join(q["task"])
    prompt = build_prompt(q, q["memories"][:2])
    assert prompt.endswith("->") and "\nInput: " in prompt
    assert target_text(q) == " " + " ".join(q["target"]) + "\n"


def test_stress_set(split):
    qs = make_queries(8, split["test"], split["learner"], seed=0, prefix="s", stress=True)
    for q in qs:
        on_input = [m for m in q["memories"] if m["pairs"][0][0] == q["input"]]
        if q["sim"] == "high":
            assert on_input and all(m["relevant"] for m in on_input)
        else:
            assert on_input and not any(m["relevant"] for m in on_input)


def test_step_targets(split):
    q = make_queries(1, split["test"], split["learner"], seed=0, prefix="t", steps=True)[0]
    segs = target_text(q).strip().split(" -> ")
    assert target_text(q).startswith(" ") and target_text(q).endswith("\n")
    assert len(segs) == len(q["task"]) and segs[-1] == " ".join(q["target"])
    x = q["input"]
    for name, seg in zip(q["task"], segs):  # each segment is one skill applied to the previous one
        x = run((name,), x, q["world"])
        assert seg == " ".join(x)
    assert final_answer(target_text(q)) == " ".join(q["target"])
    assert final_answer("a b c") == "a b c"  # no steps: the whole continuation
    assert memory_text(q["memories"][0]).count("->") == 2  # memories keep the one-step format


def test_single_skill_queries(split):
    qs = make_queries(20, [(name,) for name in PARAMETRIC], split["learner"], seed=0, prefix="s", steps=True)
    for q in qs:
        assert len(q["task"]) == 1 and q["needed"] == q["task"]
        assert target_text(q) == " " + " ".join(q["target"]) + "\n"


def test_visible_skill_set():
    from icl_retrieval.tasks import SKILL_SETS, is_parametric
    skills = SKILL_SETS["visible"]
    split = split_tasks(enumerate_tasks(skills=skills), skills=skills)
    qs = make_queries(20, split["test"], split["learner"], seed=0, prefix="v", steps=True, skills=skills)
    for q in qs:
        assert set(q["world"]) == set(skills)
        assert sorted(m["skills"][0] for m in q["memories"] if m["kind"] == "step") == sorted(skills)
        assert q["needed"] and all(is_parametric(s) for s in q["needed"])
        x = q["input"]
        for name in q["task"]:  # a visible parameter appears verbatim in that step's output
            y = run((name,), x, q["world"])
            p = q["world"][name]
            if isinstance(p, str):
                assert p in y
            x = y
