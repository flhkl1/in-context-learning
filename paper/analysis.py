"""Model-free analyses for the report: no GPU, no language model.

    python paper/analysis.py            # writes paper/results/*.json and paper/figures/*.pdf

1. testbed   statistics of the generated testbed (splits, needed skills, no-memory ceiling,
             and whether a step memory's two pairs identify its skill and parameter).
2. coverage  how often non-learned retrievers put every needed skill in the top k, on
             natural pools (named and demo modes) and on the forced-overlap stress set.
3. estimator simulated learners with known memory interactions, comparing utility
             estimators: Bernoulli(1/2) subsets + linear fit (ours), fixed-size-5 subsets +
             linear fit (our first version), single-memory gain, and leave-one-out.
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from icl_retrieval import baselines  # noqa: E402
from icl_retrieval.metrics import bootstrap_ci, skill_hit_rate, top_k  # noqa: E402
from icl_retrieval.tasks import (PARAMETRIC, SKILLS, combo, enumerate_tasks, make_queries,  # noqa: E402
                                 run, split_tasks)
from icl_retrieval.utility import fit_utility  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42})
C = {"ours": "#2a6fbb", "fixed": "#d9822b", "single": "#7a7a7a", "loo": "#3a9e5f",
     "random": "#9a9a9a", "bm25": "#d9822b", "alignment": "#8e5bb5", "oracle": "#2a6fbb"}


def splits(seed=0):
    return split_tasks(enumerate_tasks(seed=seed), seed=seed)


# ---------------------------------------------------------------- 1. testbed

def testbed(n=1000, seed=0):
    sp = splits(seed)
    composites = sp["learner"] + sp["retriever"]
    out = {"tasks": {k: len(v) for k, v in sp.items()},
           "combinations": {k: len({frozenset(t) for t in v}) for k, v in sp.items()},
           "total_tasks": sum(len(v) for v in sp.values())}
    qs = make_queries(n, sp["test"], composites, seed + 4, "test", mode="named")
    na = np.array([q["n_answers"] for q in qs])
    out["test_queries"] = n
    out["n_needed"] = dict(sorted(Counter(len(q["needed"]) for q in qs).items()))
    out["n_skills"] = dict(sorted(Counter(len(q["task"]) for q in qs).items()))
    out["ceiling_mean"] = float(np.mean(1 / na))
    out["ceiling_ci"] = bootstrap_ci([{"c": 1 / q["n_answers"], "combo": combo(q)} for q in qs], "c")
    out["n_answers_hist"] = dict(sorted(Counter(int(x) for x in na).items()))
    # Bayes-optimal guess without memories: under the uniform prior over the task's parameters,
    # answer with the most probable output. Its expected accuracy is P(most probable answer).
    best = []
    for q in qs:
        names = [s for s in q["task"] if s in PARAMETRIC]
        answers = Counter(run(q["task"], q["input"], q["world"] | dict(zip(names, vals)))
                          for vals in itertools.product(*(SKILLS[s][1] for s in names)))
        best.append({"b": max(answers.values()) / sum(answers.values()), "combo": combo(q)})
    out["bayes_guess_mean"] = float(np.mean([b["b"] for b in best]))
    out["bayes_guess_ci"] = bootstrap_ci(best, "b")
    out["relevant_per_pool"] = float(np.mean([sum(m["relevant"] for m in q["memories"]) for q in qs]))
    out["needed_per_pool"] = float(np.mean([sum(m["needed"] for m in q["memories"]) for q in qs]))

    # Does a step memory's pair set pin down its (skill, parameter)? Check every alternative.
    ambiguous, total = 0, 0
    for q in qs[:200]:
        for m in q["memories"]:
            if m["kind"] != "step":
                continue
            total += 1
            fits = [(s, v) for s, (_, vals) in SKILLS.items() for v in vals
                    if all(run((s,), x, {s: v}) == y for x, y in m["pairs"])]
            ambiguous += len(fits) != 1
    out["step_memories_checked"] = total
    out["step_memories_ambiguous"] = ambiguous
    (RES / "testbed.json").write_text(json.dumps(out, indent=2))

    bins = [(2, 2), (3, 3), (4, 4), (5, 8), (9, 16), (17, 80)]
    frac = [sum(v for k, v in out["n_answers_hist"].items() if a <= k <= b) / n for a, b in bins]
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    ax.bar(["2", "3", "4", "5-8", "9-16", "17+"], frac, color=C["ours"])
    ax.set_xlabel("$n_{ans}$ (answers without memories)")
    ax.set_ylabel("fraction of test queries")
    fig.savefig(FIG / "n_answers.pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 2. coverage

def coverage(n=600, seed=0):
    sp = splits(seed)
    composites = sp["learner"] + sp["retriever"]
    settings = {
        "named": make_queries(n, sp["test"], composites, seed + 4, "t", mode="named"),
        "demo": make_queries(n, sp["test"], composites, seed + 4, "t", mode="demo"),
        "demo, stress": make_queries(n, sp["test"], composites, seed + 5, "s", mode="demo", stress=True),
    }
    rng = np.random.default_rng(seed)
    out = {}
    for setting, qs in settings.items():
        groups = {"natural": qs} if setting != "demo, stress" else \
                 {"stress high": [q for q in qs if q["sim"] == "high"],
                  "stress low": [q for q in qs if q["sim"] == "low"]}
        for g, gq in groups.items():
            key = setting.split(",")[0] + " / " + g
            out[key] = {}
            for name in ["random", "bm25", "alignment", "oracle"]:
                if name == "alignment" and gq[0]["mode"] != "demo":
                    continue
                rows = []
                for q in gq:
                    s = {"random": lambda: baselines.random_scores(q, rng), "bm25": lambda: baselines.bm25_scores(q),
                         "alignment": lambda: baselines.alignment_scores(q),
                         "oracle": lambda: baselines.oracle_scores(q)}[name]()
                    for k in ("n", 3):
                        kk = len(q["needed"]) if k == "n" else k
                        rows.append({"k": str(k), "hit": skill_hit_rate(q, top_k(s, kk)),
                                     "all": float(skill_hit_rate(q, top_k(s, kk)) == 1.0),
                                     "n_needed": len(q["needed"]), "combo": combo(q)})
                res = {}
                for k in ("n", "3"):
                    r = [x for x in rows if x["k"] == k]
                    res[f"hit@{k}"] = [float(np.mean([x["hit"] for x in r])), *bootstrap_ci(r, "hit")]
                    res[f"all@{k}"] = [float(np.mean([x["all"] for x in r])), *bootstrap_ci(r, "all")]
                    for c in (1, 2, 3):
                        rc = [x for x in r if x["n_needed"] == c]
                        if rc:
                            res[f"all@{k}|n_needed={c}"] = float(np.mean([x["all"] for x in rc]))
                out[key][name] = res
    (RES / "coverage.json").write_text(json.dumps(out, indent=2))

    keys = list(out)
    names = ["random", "bm25", "alignment", "oracle"]
    fig, ax = plt.subplots(figsize=(5.5, 2.2))
    w = 0.2
    for j, name in enumerate(names):
        xs, ys, lo, hi = [], [], [], []
        for i, key in enumerate(keys):
            if name in out[key]:
                m, a, b = out[key][name]["hit@n"]
                xs.append(i + (j - 1.5) * w)
                ys.append(m)
                lo.append(m - a)
                hi.append(b - m)
        ax.bar(xs, ys, w, yerr=[lo, hi], capsize=1.5, color=C[name], label=name, error_kw={"lw": 0.7})
    ax.set_xticks(range(len(keys)), [k.replace(" / ", "\n") for k in keys])
    ax.set_ylabel("needed-skill hit rate\n@ k = |needed|")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.savefig(FIG / "coverage.pdf")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 3. estimators

N_MEM = 16


def make_learner(kind, rng):
    """A simulated loss L(S) for subsets S of 16 memories, and the set of truly helpful ones.
      additive    three memories each lower the loss on their own
      complement  three needed memories lower the loss only when all three are present
      substitute  two memories each carry the same information; either one suffices
    Every learner also has small additive effects on all memories and Gaussian noise."""
    small = rng.normal(0, 0.03, N_MEM)
    helpful = rng.choice(N_MEM, 3 if kind != "substitute" else 2, replace=False)

    def loss(mask, noise=0.1):
        S = set(np.flatnonzero(mask))
        L = 3.0 - small[mask].sum()
        if kind == "additive":
            L -= 0.4 * len(S & set(helpful))
        elif kind == "complement":
            L -= 1.2 * (set(helpful) <= S)
        else:
            L -= 1.0 * bool(S & set(helpful))
        return L + rng.normal(0, noise)
    return loss, set(int(h) for h in helpful)


def estimate(method, loss, R, rng):
    """Every method gets the same budget of about R loss evaluations. Single gain and
    leave-one-out need 17 distinct contexts, so each is evaluated R // 17 times and averaged."""
    eye = np.eye(N_MEM, dtype=bool)
    reps = max(1, R // (N_MEM + 1))
    if method == "ours":
        masks = rng.random((R, N_MEM)) < 0.5
    elif method == "fixed":
        masks = np.zeros((R, N_MEM), bool)
        for r in range(R):
            masks[r, rng.choice(N_MEM, 5, replace=False)] = True
    elif method == "single":  # L(empty) - L({m})
        avg = lambda m: np.mean([loss(m) for _ in range(reps)])
        L0 = avg(np.zeros(N_MEM, bool))
        return np.array([L0 - avg(eye[i]) for i in range(N_MEM)])
    elif method == "loo":     # L(all but m) - L(all)
        avg = lambda m: np.mean([loss(m) for _ in range(reps)])
        full = np.ones(N_MEM, bool)
        Lf = avg(full)
        return np.array([avg(full & ~eye[i]) - Lf for i in range(N_MEM)])
    losses = np.array([loss(m) for m in masks])
    return fit_utility(masks, losses)[0]


def recovered(u, helpful):
    return float(set(top_k(u, len(helpful))) == helpful)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def estimators(trials=400, seed=0):
    """Recovery rate for every (interaction, estimator, budget R), with Wilson 95% intervals
    over the `trials` independent simulated learners. The R=64 bars and the curves are the
    same runs."""
    rng = np.random.default_rng(seed)
    methods, kinds, budgets = ["ours", "fixed", "single", "loo"], ["additive", "complement", "substitute"], \
        [17, 34, 64, 128, 256]
    out = {"trials": trials, "noise_sd": 0.1, "grid": {}}
    for kind in kinds:
        out["grid"][kind] = {}
        for m in methods:
            out["grid"][kind][m] = {}
            for R in budgets:
                hits = 0
                for _ in range(trials):
                    loss, helpful = make_learner(kind, rng)
                    hits += recovered(estimate(m, loss, R, rng), helpful)
                out["grid"][kind][m][R] = {"rate": hits / trials, "ci": wilson(hits, trials)}
    (RES / "estimators.json").write_text(json.dumps(out, indent=2))

    label = {"ours": "Bernoulli(1/2) + fit (ours)", "fixed": "fixed size 5 + fit (first version)",
             "single": "single-memory gain", "loo": "leave-one-out"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    ax = axes[0]
    w = 0.2
    for j, m in enumerate(methods):
        v = [out["grid"][k][m][64] for k in kinds]
        ys = [x["rate"] for x in v]
        err = [[y - x["ci"][0] for y, x in zip(ys, v)], [x["ci"][1] - y for y, x in zip(ys, v)]]
        ax.bar(np.arange(3) + (j - 1.5) * w, ys, w, yerr=err, capsize=1.2, color=C[m], label=label[m],
               error_kw={"lw": 0.6})
    ax.set_xticks(range(3), ["additive", "complements", "substitutes"])
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylabel("P(helpful set = top-c)")
    ax.set_ylim(0, 1.05)
    ax.set_title("all interactions, R = 64", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.13), ncol=4)
    for ax, kind in zip(axes[1:], ["complement", "substitute"]):
        for m in methods:
            ys = [out["grid"][kind][m][R]["rate"] for R in budgets]
            lo = [out["grid"][kind][m][R]["ci"][0] for R in budgets]
            hi = [out["grid"][kind][m][R]["ci"][1] for R in budgets]
            ax.plot(budgets, ys, "o-", ms=2.5, lw=1, color=C[m])
            ax.fill_between(budgets, lo, hi, color=C[m], alpha=0.15, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.set_xlabel("R (log scale)")
        ax.set_ylim(0, 1.05)
        ax.set_title(kind + "s vs. budget", fontsize=8)
    axes[1].set_ylabel("recovery rate")
    fig.tight_layout()
    fig.savefig(FIG / "estimators.pdf")
    plt.close(fig)
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["testbed", "coverage", "estimator"]
    random.seed(0)
    if "testbed" in which:
        print(json.dumps(testbed(), indent=1)[:1500])
    if "coverage" in which:
        print(json.dumps(coverage(), indent=1)[:3000])
    if "estimator" in which:
        print(json.dumps(estimators(), indent=1))
