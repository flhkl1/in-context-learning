from icl_retrieval.tasks import (SKILLS, apply, build_prompt, enumerate_tasks, make_queries,
                                 split_tasks, target_text)


def test_skills_preserve_letters_or_length_change_by_one():
    for name, f in SKILLS.items():
        out = f("qwerty")
        assert out.isalpha() and abs(len(out) - 6) <= 1, name


def test_tasks_are_identifiable():
    tasks = enumerate_tasks()
    assert ("reverse", "sort") not in tasks  # sort after reverse = sort
    assert ("rotate_left", "rotate_right") not in tasks  # identity
    assert {len(t) for t in tasks} == {2, 3}


def test_split_holds_out_skill_sets():
    split = split_tasks(enumerate_tasks())
    train = {frozenset(t) for t in split["train"]}
    test = {frozenset(t) for t in split["test"]}
    assert train and test and not train & test


def test_query_pool():
    split = split_tasks(enumerate_tasks())
    for q in make_queries(40, split["test"], split["train"], seed=0, prefix="t"):
        mems = q["memories"]
        assert len(mems) == 16
        assert apply(q["task"], q["demo"][0]) == q["demo"][1]
        relevant = [m for m in mems if m["relevant"]]
        assert sorted(s for m in relevant for s in m["skills"]) == sorted(q["task"])
        for m in mems:
            if m["kind"] == "composite":
                assert not set(m["skills"]) & set(q["task"])
                assert m["pairs"][0][0] == q["demo"][0]
        if q["sim"] == "high":
            assert any(m["pairs"][0][0] == q["demo"][0] for m in relevant)
    assert {q["sim"] for q in make_queries(4, split["test"], split["train"], 0, "t")} == {"high", "low"}


def test_prompt_format():
    split = split_tasks(enumerate_tasks())
    q = make_queries(1, split["test"], split["train"], seed=0, prefix="t")[0]
    prompt = build_prompt(q, q["memories"][:2])
    assert prompt.endswith("->") and prompt.count("\n\n") == 2
    assert target_text(q) == " " + " ".join(q["target"]) + "\n"
