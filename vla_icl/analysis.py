"""Success rates and registered contrasts for closed-loop LIBERO episodes (docs/vla_analysis_plan.md).

Input: JSONL, one row per episode, with at least
    suite, task, init (index of the LIBERO init state), seed (training seed), k,
    policy, retriever, success (0/1 or bool)
and optionally
    condition  ("matched" by default; "counterfactual" for the counterfactual-demo test)
    follow     (0/1: the counterfactual task's goal was reached; counterfactual episodes only)
Counterfactual episodes are logged with retriever="oracle" and condition="counterfactual", and are
paired with the same arm's matched oracle episodes.

Names. Rows from rollout.py carry `arm` (bc, knn, blend, interleaved, xattn, perceiver, the trained ones
with an "_adh" twin; noop for the hold-still policy), `retriever` (none, random, dino, oracle,
loss_banzhaf, loss_single) and `init`. `policy` and `retriever_id` keep the raw names (checkpoint, class
or file) for provenance. Older rows (the first pilot) have only raw names, e.g. policy="KNNCopy",
retriever="OracleRetriever", init_index=3; normalize_row maps them to the names above, and
load_episodes and analyze apply it to every row.

An "arm" is one (policy arm, retriever, k, condition). BC rows use retriever="none", k=0.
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
    python -m vla_icl.analysis pilot --val pilot_val.jsonl --seen pilot_seen.jsonl --offline offline_val.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

REQUIRED = ("suite", "task", "init", "seed", "k", "policy", "retriever", "success")


# ---------------------------------------------------------------- names

# policy.py mechanism -> arm name. "compressed" is the Perceiver-latent mechanism.
MECHANISM_ARM = {"none": "bc", "interleaved": "interleaved", "xattn": "xattn", "compressed": "perceiver"}
RETRIEVERS = ("none", "random", "dino", "oracle", "loss_banzhaf", "loss_single")
# raw names written by older rollouts (class names) and the rollout CLI's own names
RETRIEVER_ALIASES = {"RandomRetriever": "random", "SimilarityRetriever": "dino", "similarity": "dino",
                     "OracleRetriever": "oracle"}
POLICY_ALIASES = {"KNNCopy": "knn", "RICLBlend": "blend", "NoopPolicy": "noop", "none": "noop"}


def policy_arm(mechanism: str, adherence_lambda: float = 0.0, blend: bool = False) -> str:
    """Arm name of a trained checkpoint (optionally wrapped by the RICL blend). Adherence only exists for
    context mechanisms, so BC never gets "_adh"."""
    base = "blend" if blend else MECHANISM_ARM.get(mechanism, mechanism)
    adh = adherence_lambda > 0 and (blend or mechanism != "none")
    return f"{base}_adh" if adh else base


def _arm_from_run(name: str) -> str | None:
    """Arm from a run folder such as 'xattn_adh_s0' or 'compressed_s1'; None if not of that form."""
    parts = name.split("_")
    if len(parts) > 1 and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        parts = parts[:-1]
    adh = parts[-1] == "adh"
    mech = "_".join(parts[:-1] if adh else parts)
    if mech not in MECHANISM_ARM:
        return None
    return policy_arm(mech, 1.0 if adh else 0.0)


def policy_label(policy: str) -> str:
    """Arm name from a row's raw `policy` field: an arm name already, a class name ('KNNCopy'), a checkpoint
    name ('xattn_adh_s0/best.pt'), or a blend over one ('blend10:interleaved_s0/best.pt'). Unknown: unchanged."""
    if policy in POLICY_ALIASES:
        return POLICY_ALIASES[policy]
    if policy.startswith("blend") and ":" in policy:
        inner = _arm_from_run(policy.split(":", 1)[1].split("/")[0])
        return "blend_adh" if inner and inner.endswith("_adh") else "blend"
    if "/" in policy:
        return _arm_from_run(policy.split("/")[0]) or policy
    return policy


def retriever_label(retriever: str) -> str:
    """Analysis name from a raw retriever name. Loss-trained retrievers logged as 'loss_trained:<file>' are
    named from the file (banzhaf -> loss_banzhaf, gain or single -> loss_single). Unknown: unchanged."""
    if retriever in RETRIEVER_ALIASES:
        return RETRIEVER_ALIASES[retriever]
    if retriever.startswith("loss_trained:"):
        f = retriever.split(":", 1)[1].lower()
        if "banzhaf" in f:
            return "loss_banzhaf"
        if "gain" in f or "single" in f:
            return "loss_single"
    return retriever


def normalize_row(r: dict) -> dict:
    """A copy of the row with `arm`, `retriever`, `condition` and `init` in the analysis vocabulary.
    Rows that already have them are returned unchanged in content."""
    r = dict(r)
    if "arm" not in r and "policy" in r:
        r["arm"] = policy_label(r["policy"])
    if "retriever" in r:
        raw = r["retriever"]
        r["retriever"] = retriever_label(raw)
        if raw != r["retriever"]:
            r.setdefault("retriever_id", raw)
    r.setdefault("condition", "matched")
    if "init" not in r and "init_index" in r:
        r["init"] = r["init_index"]
    return r


# ---------------------------------------------------------------- loading

def load_episodes(paths) -> list[dict]:
    rows = []
    for p in [paths] if isinstance(paths, str) else paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    rows.append(normalize_row(json.loads(line)))
    check_rows(rows)
    return rows


def check_rows(rows: list[dict]) -> None:
    for i, r in enumerate(rows):
        missing = [c for c in REQUIRED if c not in r]
        if missing:
            raise ValueError(f"row {i} lacks {missing}")


def arm_of(r: dict) -> tuple:
    arm = r.get("arm") or policy_label(r["policy"])
    return (arm, retriever_label(r["retriever"]), int(r["k"]), r.get("condition", "matched"))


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
        acc[arm_of(r)][(r["suite"], r["task"])][int(r["init"] if "init" in r else r["init_index"])].append(float(r[metric]))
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
            # rollout rows log the env seed as `seed` and the policy's training seed as `train_seed`
            seeds[arm_of(r)].add(r["train_seed"] if r.get("train_seed") is not None else r["seed"])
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
    rows = [normalize_row(r) for r in rows]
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


# ---------------------------------------------------------------- pilot (stage 1) gates and selection

CHECKPOINT_ARMS = ("interleaved", "xattn", "perceiver")   # trained context arms with their own checkpoint


def adherence_twin(arm: str) -> str:
    return arm[:-4] if arm.endswith("_adh") else f"{arm}_adh"


def _rate_and_counts(rows: list[dict]) -> dict:
    """{arm tuple: (task-weighted success rate, successes, episodes, tasks)}."""
    cells = cell_table(rows)
    n, s = defaultdict(int), defaultdict(int)
    for r in rows:
        n[arm_of(r)] += 1
        s[arm_of(r)] += int(bool(r["success"]))
    out = {}
    for arm, tasks in cells.items():
        rate = float(np.mean([np.mean(list(inits.values())) for inits in tasks.values()]))
        out[arm] = (rate, s[arm], n[arm], len(tasks))
    return out


def offline_loss_table(rows: list[dict], k: int = 3) -> dict:
    """{(arm, retriever): task-weighted mean offline loss} from vla_icl.offline rows (retriever none: k = 0)."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ret = retriever_label(r["retriever"])
        if int(r["k"]) != (0 if ret == "none" else k):
            continue
        acc[(r["arm"], ret)][r["task_id"]].append(float(r["loss"]))
    return {a: float(np.mean([np.mean(v) for v in tasks.values()])) for a, tasks in acc.items()}


def pilot_summary(val_rows: list[dict], seen_rows: list[dict] = (), offline_rows: list[dict] = (), k: int = 3,
                  floor: float = 0.15, seen_gate: float = 0.50, tie: float = 0.02, carry: float = 0.10,
                  max_trained: int = 4, candidates=None, seen_arm: str = "interleaved",
                  loss_retriever: str = "dino") -> dict:
    """The registered stage-1 decisions (docs/vla_analysis_plan.md, "Pilot gates"), from pilot rows.

    table: success per (arm, retriever, k) on the validation tasks, matched condition, with counts.
    Floor gate: the best context arm (any arm but bc / noop) with oracle demos at k reaches `floor`, and
      `seen_arm` with oracle demos reaches `seen_gate` on the seen (training) tasks (Amendment 1).
    Selection: among the trained arms (`candidates`; default every interleaved / xattn / perceiver / blend arm,
      with or without "_adh", present with dino at k), the highest success with dino demos at k. Arms within `tie`
      of the best are tied; the tie goes to the lowest offline validation loss with `loss_retriever` context at k
      (an arm without offline rows, e.g. blend, ranks after those with one), then to higher success, then name.
    Carry: the selected arm, its adherence twin, then other trained arms within `carry` of the selected arm by
      success (highest first), at most `max_trained` trained arms in all; BC and kNN are always carried.
    Rates are task-weighted (mean over a task's init states, then over tasks), as everywhere in this module.
    """
    val = [r for r in (normalize_row(x) for x in val_rows) if r["condition"] == "matched"]
    seen = [r for r in (normalize_row(x) for x in seen_rows) if r["condition"] == "matched"]
    stats = _rate_and_counts(val)
    table = [dict(arm=a[0], retriever=a[1], k=a[2], rate=v[0], successes=v[1], episodes=v[2], tasks=v[3])
             for a, v in sorted(stats.items(), key=lambda kv: (kv[0][0], kv[0][1]))]
    losses = offline_loss_table([dict(r) for r in offline_rows], k)

    oracle = {a[0]: v[0] for a, v in stats.items() if a[1] == "oracle" and a[2] == k and a[0] not in ("bc", "noop")}
    best_oracle = max(oracle.items(), key=lambda kv: kv[1]) if oracle else (None, float("nan"))
    seen_stats = _rate_and_counts(seen)
    seen_v = seen_stats.get((seen_arm, "oracle", k, "matched"))
    floor_ok = bool(oracle) and best_oracle[1] >= floor
    seen_ok = seen_v is not None and seen_v[0] >= seen_gate

    dino = {a[0]: v[0] for a, v in stats.items() if a[1] == "dino" and a[2] == k}
    if candidates is None:
        bases = CHECKPOINT_ARMS + ("blend",)
        candidates = [a for a in dino if a in bases or (a.endswith("_adh") and a[:-4] in bases)]
    cand = {a: dino[a] for a in candidates if a in dino}
    selected, tied = None, []
    if cand:
        top = max(cand.values())
        tied = sorted(a for a, v in cand.items() if v >= top - tie - 1e-12)
        loss_of = lambda a: losses.get((a, loss_retriever), float("inf"))
        selected = min(tied, key=lambda a: (loss_of(a), -cand[a], a))
    carried = []
    if selected is not None:
        carried = [selected]
        twin = adherence_twin(selected)
        if twin in cand:
            carried.append(twin)
        for a in sorted(cand, key=lambda a: (-cand[a], a)):
            if len(carried) >= max_trained:
                break
            if a not in carried and cand[a] >= cand[selected] - carry - 1e-12:
                carried.append(a)
    return dict(
        k=k, table=table, offline_loss={f"{a}/{r}": v for (a, r), v in sorted(losses.items())},
        floor_gate=dict(passed=floor_ok and seen_ok, threshold=floor, best_oracle_arm=best_oracle[0],
                        best_oracle_rate=best_oracle[1], oracle_ok=floor_ok, seen_arm=seen_arm,
                        seen_rate=None if seen_v is None else seen_v[0],
                        seen_counts=None if seen_v is None else [seen_v[1], seen_v[2]],
                        seen_threshold=seen_gate, seen_ok=seen_ok),
        selection=dict(selected=selected, tied=tied, dino_rates=cand,
                       losses={a: losses.get((a, loss_retriever)) for a in cand}),
        carry=dict(trained=carried, always=["bc", "knn"],
                   twin_missing=selected is not None and adherence_twin(selected) not in cand),
    )


def print_pilot_summary(s: dict) -> None:
    print("| arm | retriever | k | success % | successes / episodes | tasks |\n|---|---|---|---|---|---|")
    for r in s["table"]:
        print(f"| {r['arm']} | {r['retriever']} | {r['k']} | {_fmt(r['rate'])} | {r['successes']} / {r['episodes']} "
              f"| {r['tasks']} |")
    if s["offline_loss"]:
        print("\noffline val loss (task-weighted):")
        for name, v in s["offline_loss"].items():
            print(f"  {name}: {v:.4f}")
    f = s["floor_gate"]
    seen = "missing" if f["seen_rate"] is None else f"{_fmt(f['seen_rate'])}% ({f['seen_counts'][0]}/{f['seen_counts'][1]})"
    best = "none" if f["best_oracle_arm"] is None else f"{f['best_oracle_arm']} {_fmt(f['best_oracle_rate'])}%"
    print(f"\nfloor gate: {'PASS' if f['passed'] else 'FAIL'}")
    print(f"  best context arm with oracle k={s['k']}: {best} (needs >= {100 * f['threshold']:.0f}%): "
          f"{'ok' if f['oracle_ok'] else 'fail'}")
    print(f"  seen tasks, {f['seen_arm']} with oracle: {seen} (needs >= {100 * f['seen_threshold']:.0f}%): "
          f"{'ok' if f['seen_ok'] else 'fail'}")
    sel = s["selection"]
    print(f"\nselection (dino k={s['k']}): {sel['selected']}; tied within 2 points: {sel['tied']}")
    for a, v in sorted(sel["dino_rates"].items(), key=lambda kv: -kv[1]):
        loss = sel["losses"].get(a)
        print(f"  {a}: {_fmt(v)}%  offline loss {'n/a' if loss is None else f'{loss:.4f}'}")
    c = s["carry"]
    print(f"carry: {c['always'] + c['trained']}" + ("  (adherence twin of the selected arm not in the pilot)"
                                                  if c["twin_missing"] else ""))


def pilot_main(argv=None):
    ap = argparse.ArgumentParser(description="Stage-1 pilot summary: gates, selection and carry rule.")
    ap.add_argument("--val", nargs="+", required=True, help="pilot JSONL on the validation tasks")
    ap.add_argument("--seen", nargs="*", default=[], help="seen-task sanity-check JSONL")
    ap.add_argument("--offline", nargs="*", default=[], help="vla_icl.offline JSONL")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", help="write the summary as JSON")
    a = ap.parse_args(argv)

    def read(paths):
        rows = []
        for p in paths:
            with open(p) as f:
                rows += [json.loads(l) for l in f if l.strip()]
        return rows
    s = pilot_summary(read(a.val), read(a.seen), read(a.offline), k=a.k)
    print_pilot_summary(s)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(s, f, indent=1)
    return s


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
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "pilot":            # python -m vla_icl.analysis pilot --val ... --seen ... --offline ...
        return pilot_main(argv[1:])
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
