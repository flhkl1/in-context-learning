"""Synthetic checks for vla_icl/analysis.py: a planted difference is found, a null is not."""
import json

import numpy as np
import pytest

from vla_icl import analysis as A


def synth(delta=0.0, n_tasks=20, n_inits=20, seeds=(0, 1), rng_seed=0, pair_noise=0.3,
          a=("xattn", "loss_banzhaf", 3), b=("xattn", "dino", 3)):
    """Episodes for two arms on shared (task, init) cells. Task base rates vary widely, init states
    shift them a little, and arm A's success probability is arm B's plus `delta`. Arms share most of
    their per-episode randomness (as two policies started from the same init state would)."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for t in range(n_tasks):
        base = rng.uniform(0.1, 0.6)
        for i in range(n_inits):
            p = np.clip(base + rng.normal(0, 0.1), 0.02, 0.98)
            for s in seeds:
                u_shared = rng.uniform()
                for (pol, ret, k), d in ((a, delta), (b, 0.0)):
                    u = u_shared if rng.uniform() > pair_noise else rng.uniform()
                    rows.append(dict(suite="libero_90", task=f"task{t}", init=i, seed=s, k=k, policy=pol,
                                     retriever=ret, success=int(u < np.clip(p + d, 0, 1))))
    return rows


ARM_A = ("xattn", "loss_banzhaf", 3, "matched")
ARM_B = ("xattn", "dino", 3, "matched")


def test_planted_difference_is_detected():
    rows = synth(delta=0.12)
    cells = A.cell_table(rows)
    e = A.paired_contrast(cells, ARM_A, ARM_B, n_boot=2000)
    assert e.lo > 0, e
    assert 0.06 < e.mean < 0.18
    assert e.p < 0.01
    assert e.n_tasks == 20 and e.n_cells == 400


def test_null_interval_covers_zero():
    rows = synth(delta=0.0, rng_seed=1)
    e = A.paired_contrast(A.cell_table(rows), ARM_A, ARM_B, n_boot=2000)
    assert e.lo < 0 < e.hi, e
    assert abs(e.mean) < 0.05


def test_null_coverage_is_near_nominal():
    """Across many null datasets the 95% interval should cover 0 most of the time
    (allowing for the slight under-coverage of a bootstrap with 20 clusters)."""
    covered = 0
    n = 60
    for s in range(n):
        rows = synth(delta=0.0, n_tasks=20, n_inits=10, seeds=(0,), rng_seed=100 + s)
        e = A.paired_contrast(A.cell_table(rows), ARM_A, ARM_B, n_boot=400, seed=s)
        covered += e.lo <= 0 <= e.hi
    assert covered / n >= 0.85, covered


def test_task_level_interval_is_valid_and_tasks_weighted_equally():
    rows = synth(delta=0.1, rng_seed=2)
    cells = A.cell_table(rows)
    e_ti = A.paired_contrast(cells, ARM_A, ARM_B, level="task_init")
    e_t = A.paired_contrast(cells, ARM_A, ARM_B, level="task")
    assert e_ti.mean == pytest.approx(e_t.mean)
    assert e_t.lo < e_t.mean < e_t.hi
    # equal task weight: a task with 10x the episodes does not dominate the rate
    rows = [dict(suite="s", task="big", init=i, seed=0, k=0, policy="bc", retriever="none", success=1)
            for i in range(100)]
    rows += [dict(suite="s", task="small", init=i, seed=0, k=0, policy="bc", retriever="none", success=0)
             for i in range(10)]
    est = A.arm_rate(A.cell_table(rows), A.BC)
    assert est.mean == pytest.approx(0.5)


def test_seeds_are_averaged_within_cell_and_pairing_uses_common_cells():
    rows = synth(delta=0.0, n_tasks=3, n_inits=4)
    cells = A.cell_table(rows)
    assert set(cells[ARM_A][("libero_90", "task0")]) == {0, 1, 2, 3}
    # drop one cell from arm B: the contrast uses the 11 common cells
    rows = [r for r in rows if not (r["retriever"] == "dino" and r["task"] == "task0" and r["init"] == 0)]
    e = A.paired_contrast(A.cell_table(rows), ARM_A, ARM_B, n_boot=200)
    assert e.n_cells == 11


def test_holm():
    adj = A.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])


def test_end_to_end_cli(tmp_path, capsys):
    rows = synth(delta=0.15, n_tasks=10, n_inits=10)
    rows += [dict(r, policy="bc", retriever="none", k=0) for r in synth(delta=0.0, n_tasks=10, n_inits=10)
             if r["retriever"] == "dino"]
    path = tmp_path / "eps.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "summary.json"
    A.main([str(path), "--mechanism", "xattn", "--n-boot", "300", "--out", str(out)])
    res = json.loads(out.read_text())
    names = {c["name"] for c in res["contrasts"]}
    assert "primary: loss_banzhaf - dino" in names and "S1: xattn - bc" in names
    prim = next(c for c in res["contrasts"] if c["family"] == "primary")
    assert prim["p_holm"] == prim["p"]
    assert {r["arm"] for r in res["table"]} == {"xattn/loss_banzhaf/k=3", "xattn/dino/k=3", "bc/none/k=0"}
    assert len(res["per_task"]["bc/none/k=0"]) == 10
    assert "| contrast |" in capsys.readouterr().out


def test_missing_field_is_an_error():
    with pytest.raises(ValueError):
        A.check_rows([dict(task="t", success=1)])


def test_small_sample_factor():
    assert A.t_quantile(19) == pytest.approx(2.093, abs=1e-3)
    assert A.t_quantile(9) == pytest.approx(2.262, abs=5e-3)
    assert A.small_sample_factor(20) == pytest.approx(np.sqrt(20 / 19) * 2.093 / 1.96, abs=1e-3)
    assert A.small_sample_factor(1000) == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------- names

def test_policy_arm_names():
    assert A.policy_arm("none") == "bc" and A.policy_arm("none", 0.1) == "bc"     # BC has no adherence twin
    assert A.policy_arm("compressed") == "perceiver" and A.policy_arm("compressed", 0.1) == "perceiver_adh"
    assert A.policy_arm("xattn", 0.1, blend=True) == "blend_adh" and A.policy_arm("interleaved", blend=True) == "blend"
    names = {A.policy_arm(m, lam) for m in A.MECHANISM_ARM for lam in (0, 0.1) if m != "none"}
    assert names | {"bc", "knn", "blend", "blend_adh"} == set(A.MECHANISMS) | {f"{t}_adh" for t in A.TRAINED} | {"bc"}


@pytest.mark.parametrize("raw,arm", [
    ("KNNCopy", "knn"), ("RICLBlend", "blend"), ("none", "noop"), ("knn", "knn"), ("xattn_adh", "xattn_adh"),
    ("none_s0/best.pt", "bc"), ("compressed_adh_s0/best.pt", "perceiver_adh"), ("interleaved_s1/last.pt", "interleaved"),
    ("blend10:interleaved_s0/best.pt", "blend"), ("blend10:xattn_adh_s0/best.pt", "blend_adh"),
    ("somewhere/odd.pt", "somewhere/odd.pt")])
def test_policy_label(raw, arm):
    assert A.policy_label(raw) == arm


@pytest.mark.parametrize("raw,name", [
    ("OracleRetriever", "oracle"), ("SimilarityRetriever", "dino"), ("RandomRetriever", "random"), ("none", "none"),
    ("similarity", "dino"), ("dino", "dino"), ("loss_trained:retriever_banzhaf_s0.pt", "loss_banzhaf"),
    ("loss_trained:retriever_gain_s0.pt", "loss_single"), ("loss_banzhaf", "loss_banzhaf")])
def test_retriever_label(raw, name):
    assert A.retriever_label(raw) == name


def test_legacy_pilot_rows_join_new_rows(tmp_path):
    """Rows of the first pilot (raw class names, init_index, no condition) land in the same arm and cell as
    rows written now, and the raw retriever name is kept as retriever_id."""
    legacy = dict(suite="libero_90", task="t0", task_id=2, episode=0, init_index=3, seed=7, k=3,
                  policy="KNNCopy", retriever="OracleRetriever", success=True)
    new = dict(suite="libero_90", task="t0", task_id=2, episode=1, init=3, init_index=3, seed=7, k=3,
               arm="knn", retriever="oracle", condition="matched", policy="KNNCopy", retriever_id="OracleRetriever",
               train_seed=None, success=False)
    n = A.normalize_row(legacy)
    assert (n["arm"], n["retriever"], n["condition"], n["init"], n["retriever_id"]) == \
        ("knn", "oracle", "matched", 3, "OracleRetriever")
    assert A.normalize_row(new) == new
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in (legacy, new)) + "\n")
    rows = A.load_episodes(str(p))
    cells = A.cell_table(rows)
    assert cells == {("knn", "oracle", 3, "matched"): {("libero_90", "t0"): {3: 0.5}}}
    assert A.cell_table([legacy, new]) == cells                     # arm_of also reads raw rows
    res = A.analyze([legacy, new], mechanism="xattn", n_boot=50)
    assert res["table"][0]["arm"] == "knn/oracle/k=3" and res["table"][0]["n_episodes"] == 2


# ---------------------------------------------------------------- pilot summary (stage 1)
def pilot_rows(rates, tasks=10, inits=10, k=3):
    """Matched pilot rows; rates = {(arm, retriever): success rate}, spread evenly over tasks and inits."""
    rows = []
    for (arm, ret), p in rates.items():
        kk = 0 if ret == "none" else k
        n_succ = int(round(p * tasks * inits))
        for i in range(tasks * inits):
            rows.append(dict(suite="libero_90", task=f"t{i % tasks}", init=i // tasks, seed=0, k=kk, policy=arm,
                             arm=arm, retriever=ret, success=i < n_succ))
    return rows


def offline_rows(losses, k=3):
    return [dict(arm=a, retriever=r, k=0 if r == "none" else k, task_id=t, demo=d, loss=v)
            for (a, r), v in losses.items() for t in range(3) for d in range(2)]


BASE = {("bc", "none"): 0.05, ("knn", "dino"): 0.21, ("knn", "oracle"): 0.55,
        ("blend", "dino"): 0.10, ("blend", "oracle"): 0.20}


def test_pilot_selection_tie_break_and_carry():
    rates = dict(BASE)
    rates.update({("interleaved", "dino"): 0.30, ("interleaved_adh", "dino"): 0.29, ("xattn", "dino"): 0.22,
                  ("xattn_adh", "dino"): 0.21, ("perceiver", "dino"): 0.19, ("perceiver_adh", "dino"): 0.05,
                  ("interleaved", "oracle"): 0.40})
    seen = pilot_rows({("interleaved", "oracle"): 0.6}, tasks=10, inits=5)
    loss = offline_rows({("interleaved", "dino"): 0.40, ("interleaved_adh", "dino"): 0.35,
                         ("xattn", "dino"): 0.30, ("interleaved", "none"): 0.1})
    s = A.pilot_summary(pilot_rows(rates), seen, loss)
    # 30 vs 29 is a tie (within 2 points): the lower offline loss with dino context wins
    assert s["selection"]["tied"] == ["interleaved", "interleaved_adh"]
    assert s["selection"]["selected"] == "interleaved_adh"
    # twin first, then arms within 10 points of 29 (>= 19), at most 4 trained
    assert s["carry"]["trained"] == ["interleaved_adh", "interleaved", "xattn", "xattn_adh"]
    assert s["carry"]["always"] == ["bc", "knn"]
    f = s["floor_gate"]
    assert f["best_oracle_arm"] == "knn" and np.isclose(f["best_oracle_rate"], 0.55)
    assert f["seen_ok"] and f["seen_counts"] == [30, 50] and f["passed"]
    row = next(r for r in s["table"] if r["arm"] == "knn" and r["retriever"] == "oracle")
    assert (row["successes"], row["episodes"], row["tasks"]) == (55, 100, 10)
    assert np.isclose(s["offline_loss"]["interleaved/dino"], 0.40)


def test_pilot_gates_fail_and_no_tie():
    rates = {("bc", "none"): 0.0, ("knn", "oracle"): 0.10, ("interleaved", "dino"): 0.12,
             ("interleaved", "oracle"): 0.14, ("xattn", "dino"): 0.05}
    s = A.pilot_summary(pilot_rows(rates), pilot_rows({("interleaved", "oracle"): 0.4}, inits=5))
    f = s["floor_gate"]
    assert not f["oracle_ok"] and f["best_oracle_arm"] == "interleaved" and not f["seen_ok"] and not f["passed"]
    assert s["selection"]["selected"] == "interleaved" and s["selection"]["tied"] == ["interleaved"]
    assert s["carry"]["trained"] == ["interleaved", "xattn"] and s["carry"]["twin_missing"]   # 5 >= 12 - 10
    # no seen rows at all: the seen gate fails
    s = A.pilot_summary(pilot_rows({("knn", "oracle"): 0.5}))
    assert s["floor_gate"]["oracle_ok"] and not s["floor_gate"]["seen_ok"] and s["selection"]["selected"] is None


def test_pilot_reads_legacy_rows_and_cli(tmp_path, capsys):
    legacy = [dict(suite="libero_90", task=f"t{t}", init_index=i, seed=7, k=3, policy="KNNCopy",
                   retriever="OracleRetriever", success=(t + i) % 2 == 0) for t in range(10) for i in range(10)]
    rows = legacy + pilot_rows({("interleaved", "dino"): 0.2})
    p = tmp_path / "val.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = A.main(["pilot", "--val", str(p), "--out", str(tmp_path / "s.json")])
    assert s["floor_gate"]["best_oracle_arm"] == "knn" and np.isclose(s["floor_gate"]["best_oracle_rate"], 0.5)
    assert json.load(open(tmp_path / "s.json"))["selection"]["selected"] == "interleaved"
    assert "floor gate: FAIL" in capsys.readouterr().out          # no seen-task rows
