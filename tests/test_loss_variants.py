import torch

from icl_retrieval.tasks import (SKILL_SETS, build_prompt, enumerate_tasks, final_answer, make_queries, spaced,
                                 split_tasks, target_text)


def step_queries(n=4):
    skills = SKILL_SETS["visible"]
    split = split_tasks(enumerate_tasks(skills=skills), skills=skills)
    return make_queries(n, split["test"], split["learner"], seed=0, prefix="t", steps=True, skills=skills)


def test_token_nll_mean_matches_losses(learner):
    qs = step_queries()
    prompts = [build_prompt(q, q["memories"][:i + 1]) for i, q in enumerate(qs)]
    targets = [target_text(q) for q in qs]
    per_token = learner.token_nll(prompts, targets)
    lengths = [len(learner.tok(t, add_special_tokens=False)["input_ids"]) for t in targets]
    assert [len(t) for t in per_token] == lengths
    with torch.no_grad():
        ref = learner.losses(prompts, targets)
    assert torch.allclose(torch.stack([t.mean() for t in per_token]), ref.cpu(), atol=1e-5)


def test_answer_span_is_the_final_answer(learner):
    for q in step_queries():
        y = target_text(q)
        assert "->" in y
        span = learner.answer_span(y)
        ids = learner.tok(y, add_special_tokens=False)["input_ids"]
        assert span.stop > span.start
        assert learner.tok.decode(ids[span]).strip() == spaced(q["target"]) == final_answer(y)
        assert learner.tok.decode(ids[span.stop:]).strip() == ""  # only the closing newline follows


def test_answer_span_without_steps(learner):
    y = " " + spaced("abc") + "\n"
    span = learner.answer_span(y)
    ids = learner.tok(y, add_special_tokens=False)["input_ids"]
    assert learner.tok.decode(ids[span]).strip() == spaced("abc")
