import itertools

import numpy as np
import torch

from icl_retrieval.learner import Learner
from icl_retrieval.oracle import (brute_force, by_budget, combinations, compare_with_tables, confirm_hindsight,
                                  decomposed_search, exact_rows, exhaustive_tables, fast_scorer, hindsight,
                                  hindsight_confirmed, missing_rows, needed_indices, open_tables, read_rows,
                                  run_search, set_losses, validate)
from icl_retrieval.tasks import build_prompt, enumerate_tasks, make_queries, memory_text, split_tasks, target_text


def queries(n=3):
    split = split_tasks(enumerate_tasks())
    return make_queries(n, split["test"], split["learner"], seed=0, prefix="t")


def only_needed(q):
    """The same query with a pool that holds its needed memories only."""
    return q | {"memories": [m for m in q["memories"] if m["needed"]]}


class CountingLearner(Learner):
    """Loss = 3 - sum of per-memory effects. Counts the prompts it is asked to score."""

    def __init__(self, qs, seed=0):
        rng = np.random.default_rng(seed)
        self.effect = {memory_text(m): float(rng.uniform(0.1, 1.0)) for q in qs for m in q["memories"]}
        self.calls = 0

    def batch_loss(self, prompts, targets):
        self.calls += len(prompts)
        return torch.tensor([3 - sum(e for t, e in self.effect.items() if t in p) for p in prompts])


def test_decomposed_equals_brute_force_without_irrelevant_memories(learner):
    for q in map(only_needed, queries()):
        n = len(q["memories"])
        sizes = list(range(1, min(n, 4) + 1))
        found = decomposed_search(learner, [q], sizes)[0]
        for k in sizes:
            table = brute_force(learner, [q], k)[0]
            best = min(table, key=lambda s: (table[s], s))
            assert found[k][0] == best
            assert abs(found[k][1] - table[best]) < 1e-5


def test_validate_reports_a_full_match_without_irrelevant_memories(learner):
    qs = [q for q in map(only_needed, queries()) if len(q["memories"]) >= 2]
    report = validate(learner, qs, k=2)
    assert report["n_queries"] == len(qs) and report["match_rate"] == 1.0 and report["failures"] == []


def test_budgets_above_the_needed_set_keep_it_and_add_the_best_memory(learner):
    q = queries(1)[0]
    c = needed_indices(q)
    k = len(c) + 1
    selected, loss = decomposed_search(learner, [q], [k])[0][k]
    assert len(selected) == k and set(c) <= set(selected)
    others = [tuple(sorted(c + [j])) for j in range(len(q["memories"])) if j not in c]
    assert abs(loss - set_losses(learner, [(q, s) for s in others]).min()) < 1e-5


def test_search_picks_the_lowest_loss_set_of_a_known_learner():
    qs = queries(2)
    toy = CountingLearner(qs)
    for q, found in zip(qs, decomposed_search(toy, qs, [1, 2])):
        c = needed_indices(q)
        effect = [toy.effect[memory_text(m)] for m in q["memories"]]
        for k in (1, 2):
            if k <= len(c):  # additive effects: the best k-subset of C holds its k largest effects
                best = max(itertools.combinations(c, k), key=lambda s: sum(effect[i] for i in s))
                assert found[k][0] == best


def test_rows_are_resumable(tmp_path):
    qs = queries(4)
    path = tmp_path / "oracle_sets.jsonl"
    ks = ["1", "2", "n"]
    toy = CountingLearner(qs)
    assert run_search(toy, qs[:2], ks, path, chunk=2) == 6
    first = read_rows(path)
    calls = toy.calls

    with open(path, "a") as f:  # a run killed in the middle of a write leaves a broken last line
        f.write('{"id": "t-broken", "k": "1", "sel')
    assert run_search(toy, qs, ks, path, chunk=2) == 6
    rows = read_rows(path)
    assert rows[:6] == first and len(rows) == 12
    assert {(r["id"], r["k"]) for r in rows} == {(q["id"], k) for q in qs for k in ks}

    again = toy.calls
    assert again > calls
    assert run_search(toy, qs, ks, path, chunk=2) == 0 and toy.calls == again  # nothing left: no model calls
    for q in qs:
        by_k = {r["k"]: r for r in rows if r["id"] == q["id"]}
        assert by_k["n"]["selected"] == by_k[str(len(q["needed"]))]["selected"] if str(len(q["needed"])) in by_k else True
        assert all(len(by_k[k]["selected"]) == int(k) for k in ("1", "2"))


def test_fast_scorer_matches_the_string_path(learner):
    qs = queries(2)
    items = [(q, s) for q in qs for s in [(), (3,), (0, 5), (2, 7, 11), (1, 4, 6, 9, 15)]]
    assert fast_scorer(learner) is not None
    fast = set_losses(learner, items)
    slow = learner.batch_loss([build_prompt(q, [q["memories"][i] for i in s]) for q, s in items],
                              [target_text(q) for q, _ in items]).numpy()
    assert np.allclose(fast, slow, atol=1e-5)


def strings(learner, q, sets):
    return learner.batch_loss([build_prompt(q, [q["memories"][i] for i in c]) for c in sets],
                              [target_text(q)] * len(sets)).numpy()


def test_prefix_sweep_matches_the_string_path(learner):
    q = queries(1)[0]
    tables = fast_scorer(learner).subset_tables(q, 3, batch_size=64)
    assert [len(tables[k][0]) for k in range(4)] == [1, 16, 120, 560]
    assert abs(tables[0][0][0] - strings(learner, q, [()])[0]) < 1e-4
    for k, step in [(1, 1), (2, 1), (3, 7)]:  # every set of sizes 1 and 2, every seventh of size 3
        sets = combinations(16, k)[::step]
        assert np.allclose(tables[k][0][::step], strings(learner, q, sets), atol=1e-4)
        assert tables[k][1].dtype == bool


def test_exact_bit_is_greedy_decoding():
    """target_nll marks a row exact when every target token is the argmax."""
    from icl_retrieval.oracle import target_nll
    head = torch.nn.Linear(4, 5, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.eye(5)[:, :4])
    hidden = torch.eye(4)[[0, 1, 2, 0, 1, 3]].reshape(2, 3, 4) * 9  # argmax tokens: 0 1 2 / 0 1 3
    labels = torch.tensor([[0, 1, 2], [0, 1, 2]])
    nll, ok = target_nll(head, hidden, labels)
    assert ok.tolist() == [True, False] and nll[0] < 0.01 < nll[1]
    nll, ok = target_nll(head, hidden, torch.tensor([[0, 1, 2], [0, 1, -100]]))  # padding is not scored
    assert ok.tolist() == [True, True]


def test_exhaustive_tables_resume_share_shards_and_give_the_brute_force_minimum(tmp_path, learner):
    qs = queries(3)
    exhaustive_tables(learner, qs, 2, tmp_path, shard=(0, 2))
    loss, exact = open_tables(tmp_path, 3, 16, 2)
    assert missing_rows(loss) == [1] and loss[2].shape == (3, 120) and (exact[2][1] == 255).all()
    del loss, exact
    loss, exact = exhaustive_tables(learner, qs, 2, tmp_path, shard=(1, 2))
    assert missing_rows(loss) == [] and (np.asarray(exact[2]) <= 1).all()

    kept = np.array(loss[2][0])
    loss[2][2] = np.nan  # as if the run had stopped before the last query
    loss[2].flush()
    del loss, exact
    loss, exact = exhaustive_tables(learner, qs, 2, tmp_path, reverse=True)
    assert np.array_equal(loss[2][0], kept) and missing_rows(loss) == []

    rows = exact_rows(qs, loss)
    for qi, q in enumerate(qs):
        sets = combinations(16, 2)
        ref = strings(learner, q, sets)
        row = next(r for r in rows if r["id"] == q["id"] and r["k"] == "2")
        assert ref[sets.index(tuple(row["selected"]))] <= ref.min() + 1e-4
        assert any(r["id"] == q["id"] and r["k"] == "n" for r in rows) == (len(q["needed"]) in (1, 2))
        assert not any(r["k"] == "0" for r in rows)
    report = compare_with_tables(qs, loss, 2)
    assert report["n_queries"] == 3 and 0.0 <= report["match_rate"] <= 1.0 and report["mean_gap"] >= -1e-9
    bound = hindsight(exact)
    assert set(bound) == {"0", "1", "2"}
    assert bound["2"]["some_set_up_to_size_k"] >= bound["1"]["some_set_up_to_size_k"] >= bound["0"]["some_set_up_to_size_k"]
    per = by_budget(qs, loss, exact)
    assert set(per) == {"1", "2", "n"} and per["2"]["n_queries"] == 3
    assert per["n"]["n_queries"] == sum(len(q["needed"]) in (1, 2) for q in qs)
    for k, r in per.items():
        assert r["min_loss_set_is_exact"] <= r["some_set_is_exact"]
        if k != "n":
            assert r["some_set_is_exact"] == bound[k]["some_set_of_size_k"]


def test_other_learners_fall_back_to_one_set_at_a_time(tmp_path):
    qs = queries(2)
    toy = CountingLearner(qs)
    loss, exact = exhaustive_tables(toy, qs, 2, tmp_path)
    assert missing_rows(loss) == [] and toy.calls == 2 * (1 + 16 + 120) and (np.asarray(exact[2]) == 255).all()
    effect = [toy.effect[memory_text(m)] for m in qs[0]["memories"]]
    best = max(combinations(16, 2), key=lambda c: effect[c[0]] + effect[c[1]])
    assert tuple(next(r for r in exact_rows(qs, loss) if r["k"] == "2")["selected"]) == best


class WritingLearner:
    """Writes the whole target when the prompt shows the query's first needed memory, else nothing."""

    def __init__(self, qs):
        self.key = {build_prompt(q, []): (memory_text(q["memories"][needed_indices(q)[0]]), target_text(q).strip())
                    for q in qs}
        self.calls = 0

    def tok(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}

    def generate(self, prompts, max_new_tokens=16):
        self.calls += len(prompts)
        return [next((t for bare, (mem, t) in self.key.items() if p.endswith(bare[-40:]) and mem in p), "")
                for p in prompts]


def test_hindsight_is_confirmed_by_generation_and_survives_wrong_flags():
    qs = queries(3)
    toy = WritingLearner(qs)
    sizes = {0: 1, 1: 16, 2: 120}
    rng = np.random.default_rng(0)
    loss = {k: rng.uniform(size=(3, n)).astype(np.float32) for k, n in sizes.items()}
    exact = {k: np.zeros((3, n), dtype=np.uint8) for k, n in sizes.items()}
    first = [needed_indices(q)[0] for q in qs]
    exact[1][0, first[0]] = 1                      # a correct flag
    exact[1][1, (first[1] + 1) % 16] = 1           # a wrong flag: generation does not give the target
    loss[1][2, first[2]] = -1.0                    # no flag, but the lowest-loss set works
    rows = confirm_hindsight(toy, qs, loss, exact, tries=2)
    by = {(r["id"], r["size"]): r for r in rows}
    assert len(rows) == 9 and all(by[(q["id"], 0)]["confirmed"] is None for q in qs)
    assert by[(qs[0]["id"], 1)]["confirmed"] == [first[0]] and by[(qs[0]["id"], 1)]["tried"] == 1
    assert by[(qs[1]["id"], 1)]["flagged"] and by[(qs[1]["id"], 1)]["tried"] == 2
    assert by[(qs[2]["id"], 1)]["confirmed"] == [first[2]] and not by[(qs[2]["id"], 1)]["flagged"]
    report = hindsight_confirmed(qs, rows)
    assert report["generations"] == toy.calls == sum(r["tried"] for r in rows)
    assert report["size"]["1"]["flagged"] == 2 / 3 and report["size"]["0"]["confirmed"] == 0.0
    assert report["size"]["1"]["confirmed"] >= 2 / 3 and report["up_to"]["2"]["confirmed"] >= report["up_to"]["1"]["confirmed"]
