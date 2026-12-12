"""Success rates and registered contrasts for closed-loop LIBERO episodes (docs/vla_analysis_plan.md).

Input: JSONL, one row per episode, with at least
    suite, task, init (index of the LIBERO init state), seed (training seed), k,
    policy, retriever, success (0/1 or bool)
and optionally
    condition  ("matched" by default; "counterfactual" for the counterfactual-demo test)
    follow     (0/1: the counterfactual task's goal was reached; counterfactual episodes only)
Counterfactual episodes are logged with retriever="oracle" and condition="counterfactual", and are
paired with the same arm's matched oracle episodes.

An "arm" is one (policy, retriever, k, condition). BC rows use retriever="none", k=0.
A "cell" is one (suite, task, init): every arm is run from the same cells, so arms can be paired.

Statistics. Success is first averaged within a cell (over training seeds and any repeats), then over
the cells of a task, then over tasks, so every task counts equally. For a contrast A - B the per-cell
difference is used (paired: same task, same init state), on the cells both arms have.
Intervals (registered, level="task"): cluster bootstrap over tasks, 2,000 resamples, keeping all of a
drawn task's cells. With only ~20 tasks a plain percentile interval is too narrow (about 7.5% false
positives at a nominal 5% in our simulation), so replicates are stretched around the estimate by
sqrt(T/(T-1)) * t_{T-1, 0.975} / z_{0.975}; this brought the simulated rate to about 5%.
level="task_init" (resample tasks, then init states within each task) is a conservative check: it
counts within-task noise twice. Two-sided bootstrap p-values feed a Holm correction within each family.

Usage:
    python -m vla_icl.analysis runs/episodes/*.jsonl --mechanism xattn --k 3 --out summary.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

REQUIRED = ("suite", "task", "init", "seed", "k", "policy", "retriever", "success")


# ---------------------------------------------------------------- loading

def load_episodes(paths) -> list[dict]:
    rows = []
    for p in [paths] if isinstance(paths, str) else paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    check_rows(rows)
    return rows


def check_rows(rows: list[dict]) -> None:
    for i, r in enumerate(rows):
        missing = [c for c in REQUIRED if c not in r]
        if missing:
            raise ValueError(f"row {i} lacks {missing}")


def arm_of(r: dict) -> tuple:
    return (r["policy"], r["retriever"], int(r["k"]), r.get("condition", "matched"))


def arm_name(arm: tuple) -> str:
    policy, retriever, k, condition = arm
    s = f"{policy}/{retriever}/k={k}"
    return s if condition == "matched" else f"{s}/{condition}"


def cell_table(rows: list[dict], metric: str = "success") -> dict:
    """{arm: {(suite, task): {init: mean metric over seeds and repeats}}}."""
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r.get(metric) is None:
            continue
        acc[arm_of(r)][(r["suite"], r["task"])][int(r["init"])].append(float(r[metric]))
    return {a: {t: {i: float(np.mean(v)) for i, v in inits.items()} for t, inits in tasks.items()}
            for a, tasks in acc.items()}


# ---------------------------------------------------------------- bootstrap

def _point(groups: list[np.ndarray]) -> float:
    return float(np.mean([g.mean() for g in groups]))


def two_stage_bootstrap(groups: list[np.ndarray], n_boot: int = 2000, seed: int = 0,
                        level: str = "task") -> np.ndarray:
    """Bootstrap replicates of the task-weighted mean of `groups` (one array of cell values per task).

    level="task":      resample tasks only, keep all their cells (registered; see the small-sample stretch).
    level="task_init": resample tasks, then cells within each drawn task (conservative check).
    """
    rng = np.random.default_rng(seed)
    T = len(groups)
    if T == 0:
        return np.full(n_boot, np.nan)
    draw = rng.integers(0, T, size=(n_boot, T))
    inner = np.empty((n_boot, T))
    for t, g in enumerate(groups):
        pos = draw == t
        cnt = int(pos.sum())
        if cnt == 0:
            continue
        if level == "task":
            inner[pos] = g.mean()
        elif level == "task_init":
            idx = rng.integers(0, len(g), size=(cnt, len(g)))
            inner[pos] = g[idx].mean(1)
        else:
            raise ValueError(level)
    return inner.mean(1)


@dataclass
class Estimate:
    mean: float
    lo: float
    hi: float
    p: float          # two-sided bootstrap p-value for mean == 0 (contrasts only)
    n_tasks: int
    n_cells: int


def t_quantile(nu: int, z: float = 1.959964) -> float:
    """Student-t quantile from the normal one (Cornish-Fisher; within 0.005 of exact for nu >= 9)."""
    return z + (z**3 + z) / (4 * nu) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * nu**2)


def small_sample_factor(T: int) -> float:
    """Stretch for task-level bootstrap replicates with T clusters (see module docstring)."""
    return float(np.sqrt(T / (T - 1)) * t_quantile(T - 1) / 1.959964) if T > 1 else 1.0


def _summarize(groups, n_boot, seed, level, alpha=0.05) -> Estimate:
    reps = two_stage_bootstrap(groups, n_boot, seed, level)
    m = _point(groups) if groups else float("nan")
    if level == "task" and groups:
        reps = m + (reps - m) * small_sample_factor(len(groups))
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2]) if groups else (np.nan, np.nan)
    # two-sided p: twice the share of replicates on the far side of 0 (floored at 1/n_boot)
    p = float(min(1.0, 2 * max(min((reps <= 0).mean(), (reps >= 0).mean()), 1 / n_boot)))
    return Estimate(m, float(lo), float(hi), p, len(groups), int(sum(len(g) for g in groups)))


def arm_rate(cells: dict, arm: tuple, n_boot: int = 2000, seed: int = 0,
             level: str = "task") -> Estimate:
    groups = [np.array(list(inits.values())) for _, inits in sorted(cells[arm].items())]
    return _summarize(groups, n_boot, seed, level)


def paired_contrast(cells: dict, arm_a: tuple, arm_b: tuple, n_boot: int = 2000, seed: int = 0,
                    level: str = "task") -> Estimate:
    """A - B on the cells both arms have, paired within cell."""
    a, b = cells.get(arm_a, {}), cells.get(arm_b, {})
    groups = []
    for t in sorted(set(a) & set(b)):
        common = sorted(set(a[t]) & set(b[t]))
        if common:
            groups.append(np.array([a[t][i] - b[t][i] for i in common]))
    return _summarize(groups, n_boot, seed, level)


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# ---------------------------------------------------------------- registered contrasts

MECHANISMS = ("knn", "blend", "interleaved", "xattn", "perceiver")   # trained ones get an "_adh" twin
TRAINED = ("blend", "interleaved", "xattn", "perceiver")
BC = ("bc", "none", 0, "matched")


def registered_contrasts(mechanism: str, k: int = 3, k_values=(1, 5)) -> list[dict]:
    """The contrasts of docs/vla_analysis_plan.md. `mechanism` is the trained arm (e.g. "xattn" or
    "xattn_adh") chosen by the pilot rule, fixed before the full runs."""
    m = lambda pol, ret="dino", kk=k, cond="matched": (pol, ret, kk, cond)
    out = [
        # Primary (alone in its family): the team's loss-trained retriever vs DINOv2 similarity.
        dict(name="primary: loss_banzhaf - dino", family="primary",
             a=m(mechanism, "loss_banzhaf"), b=m(mechanism, "dino")),
    ]
    # Secondary family S1: does each mechanism beat no context (BC)? Retriever = DINOv2.
    for mech in MECHANISMS + tuple(f"{t}_adh" for t in TRAINED):
        out.append(dict(name=f"S1: {mech} - bc", family="S1", a=m(mech), b=BC))
    # S2: adherence loss on vs off, per trained mechanism.
    for t in TRAINED:
        out.append(dict(name=f"S2: {t}_adh - {t}", family="S2", a=m(f"{t}_adh"), b=m(t)))
    # S3: the other retrievers under the selected mechanism.
    for a_ret, b_ret in [("loss_single", "dino"), ("loss_banzhaf", "loss_single"),
                         ("dino", "random"), ("oracle", "loss_banzhaf")]:
        out.append(dict(name=f"S3: {a_ret} - {b_ret}", family="S3",
                        a=m(mechanism, a_ret), b=m(mechanism, b_ret)))
    # S4: counterfactual demos (does the policy read the demos?): matched - counterfactual.
    twin = mechanism[:-4] if mechanism.endswith("_adh") else f"{mechanism}_adh"
    for pol in (mechanism, twin, "knn"):
        out.append(dict(name=f"S4: {pol} matched - counterfactual", family="S4",
                        a=m(pol, "oracle"), b=m(pol, "oracle", cond="counterfactual")))
    # Exploratory: the primary contrast at other k.
    for kk in k_values:
        out.append(dict(name=f"E: loss_banzhaf - dino at k={kk}", family="exploratory",
                        a=m(mechanism, "loss_banzhaf", kk), b=m(mechanism, "dino", kk)))
    return out


def run_contrasts(cells: dict, contrasts: list[dict], n_boot: int = 2000, seed: int = 0,
                  level: str = "task") -> list[dict]:
    """Evaluate the contrasts whose two arms are present; Holm within each family
    (the exploratory family is reported unadjusted)."""
    res = []
    for c in contrasts:
        if c["a"] not in cells or c["b"] not in cells:
            continue
        e = paired_contrast(cells, c["a"], c["b"], n_boot, seed, level)
        res.append(dict(name=c["name"], family=c["family"], a=arm_name(c["a"]), b=arm_name(c["b"]),
                        diff=e.mean, lo=e.lo, hi=e.hi, p=e.p, n_tasks=e.n_tasks, n_cells=e.n_cells))
    by_fam = defaultdict(list)
    for i, r in enumerate(res):
        by_fam[r["family"]].append(i)
    for fam, idx in by_fam.items():
        adj = [res[i]["p"] for i in idx] if fam == "exploratory" else holm([res[i]["p"] for i in idx])
        for i, a in zip(idx, adj):
            res[i]["p_holm"] = a
    return res


def success_table(rows: list[dict], metric: str = "success", n_boot: int = 2000, seed: int = 0,
                  level: str = "task") -> list[dict]:
    cells = cell_table(rows, metric)
    n_eps = defaultdict(int)
    seeds = defaultdict(set)
    for r in rows:
        if r.get(metric) is not None:
            n_eps[arm_of(r)] += 1
            seeds[arm_of(r)].add(r["seed"])
    out = []
    for arm in sorted(cells):
        e = arm_rate(cells, arm, n_boot, seed, level)
        out.append(dict(arm=arm_name(arm), rate=e.mean, lo=e.lo, hi=e.hi, n_tasks=e.n_tasks,
                        n_cells=e.n_cells, n_episodes=n_eps[arm], n_seeds=len(seeds[arm])))
    return out


def per_task_table(rows: list[dict], metric: str = "success") -> dict:
    """{arm name: {suite/task: rate}}: the per-task numbers archived with the results."""
    cells = cell_table(rows, metric)
    return {arm_name(a): {f"{s}/{t}": float(np.mean(list(inits.values())))
                          for (s, t), inits in sorted(tasks.items())}
            for a, tasks in sorted(cells.items())}


def analyze(rows: list[dict], mechanism: str, k: int = 3, n_boot: int = 2000, seed: int = 0,
            level: str = "task") -> dict:
    check_rows(rows)
    cells = cell_table(rows)
    out = dict(
        settings=dict(mechanism=mechanism, k=k, n_boot=n_boot, seed=seed, level=level),
        table=success_table(rows, "success", n_boot, seed, level),
        contrasts=run_contrasts(cells, registered_contrasts(mechanism, k), n_boot, seed, level),
        per_task=per_task_table(rows),
    )
    if any(r.get("follow") is not None for r in rows):
        out["follow_table"] = success_table(rows, "follow", n_boot, seed, level)
    return out


def _fmt(x):
    return f"{100 * x:5.1f}"


def print_report(res: dict) -> None:
    print("| arm | success % | 95% CI | tasks | episodes | seeds |\n|---|---|---|---|---|---|")
    for r in res["table"]:
        print(f"| {r['arm']} | {_fmt(r['rate'])} | [{_fmt(r['lo'])}, {_fmt(r['hi'])}] | {r['n_tasks']} "
              f"| {r['n_episodes']} | {r['n_seeds']} |")
    print("\n| contrast | diff (points) | 95% CI | p | p (Holm) | tasks |\n|---|---|---|---|---|---|")
    for c in res["contrasts"]:
        print(f"| {c['name']} | {_fmt(c['diff'])} | [{_fmt(c['lo'])}, {_fmt(c['hi'])}] | {c['p']:.3f} "
              f"| {c['p_holm']:.3f} | {c['n_tasks']} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--mechanism", required=True, help="trained arm picked by the pilot rule, e.g. xattn_adh")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", default="task", choices=["task_init", "task"])
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    res = analyze(load_episodes(args.paths), args.mechanism, args.k, args.n_boot, args.seed, args.level)
    print_report(res)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
