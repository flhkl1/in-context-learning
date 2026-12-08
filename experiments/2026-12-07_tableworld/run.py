"""TableWorld ideal-observer experiment: regenerates every number and figure.

    python experiments/2026-12-07_tableworld/run.py --seeds 0 1 2

Needs numpy, pandas and matplotlib only (no torch). For every test query it builds the
exact loss of the ideal learner on all 2^16 contexts (ideal_learner.subset_tables), then
scores the labels and retrieval rules of the spec. Outputs: results/*.json, figures/*.png.
This analyses labels and retrieval rules under an ideal observer. No retriever and no
neural learner is trained or run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from icl_retrieval import tableworld as tw  # noqa: E402
from icl_retrieval.ideal_learner import fit_utility, sample_masks, subset_tables  # noqa: E402
from icl_retrieval.metrics import auroc  # noqa: E402

N = 16
BITS = 1 << np.arange(N, dtype=np.int64)
POP = np.array([bin(s).count("1") for s in range(1 << N)])
BY_SIZE = {k: np.flatnonzero(POP == k) for k in range(1, 7)}
BITMAT = ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1).astype(float)
K_LABELS = ("1", "2", "3", "4", "5", "n")
RULES = ("single_gain", "utility", "greedy", "best_subset", "needed", "relevant", "similarity", "random")
BUDGETS = (16, 64, 256)
SETS = {"F1": "test_F1", "F2": "test_F2", "F3": "test_F3", "mixed": "test"}


def rank(score, rng) -> np.ndarray:
    """Indices by descending score; exact ties (after rounding) in random order."""
    return np.lexsort((rng.random(len(score)), -np.round(score, 9)))


def mask(idx) -> int:
    return int(BITS[idx].sum())


def similarity(q) -> np.ndarray:
    """IDF-weighted token overlap between the instruction and each memory's text."""
    docs = [set(m["pairs"][0][0]) | set(m["pairs"][0][1]) for m in q["memories"]]
    qt = set(q["input"]) - {"then"}
    df = {t: sum(t in d for d in docs) for t in qt}
    return np.array([sum(math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5)) for t in qt if t in d) for d in docs])


def needed_scores(q) -> np.ndarray:
    """Ground truth, like baselines.oracle_scores: one memory per needed fact first (so
    top-k at k = |needed| covers every fact), then duplicates, then other relevant ones."""
    seen, out = set(), []
    for m in q["memories"]:
        fs = set(m["skills"][1:]) & set(q["needed"])
        out.append(2.0 * m["needed"] + bool(fs - seen) + m["relevant"])
        seen |= fs
    return np.array(out)


def banzhaf(T) -> np.ndarray:
    """The R -> infinity limit of the subset-utility fit at p = 1/2: each memory's loss
    reduction averaged over all contexts of the other 15 (mean without it - mean with it)."""
    with_m = T @ BITMAT
    return (T.sum() - 2 * with_m) / (1 << (N - 1))


def greedy(T, k, rng) -> list[int]:
    """Sequential greedy on conditional gain; ties broken at random."""
    S, order = 0, []
    for _ in range(k):
        cand = np.array([i for i in range(N) if not S >> i & 1])
        vals = T[S | BITS[cand]]
        ties = cand[vals <= vals.min() + 1e-9]
        i = int(ties[rng.integers(len(ties))])
        order.append(i)
        S |= 1 << i
    return order


def role(q, m) -> str:
    verb = m["skills"][0]
    if not m["relevant"] or m["family"] == "P":
        return "other"
    if verb == "sort":
        return "f1_needed" if m["needed"] else "f1_other"
    if verb == "stow":
        return "f2_stow" if m["needed"] else "f2_stow_other"
    if verb == "open":
        return "f2_open_right" if m["needed"] else "f2_open_wrong"
    if verb == "fetch":
        return "f2_composite"
    if verb.startswith("calib"):
        return "f3_calib"
    return "f3_press_demo"


def pool_type(roles) -> str:
    """What kind of redundancy the pool holds (single-family test sets)."""
    if (roles == "f2_stow").sum() > 1:
        return "F2 stow-demo duplicated"
    if (roles == "f2_open_right").sum() > 1:
        return "F2 right open-demo duplicated"
    if (roles == "f2_composite").any():
        return "F2 fetch demo of another item in the pool"
    if (roles == "f3_press_demo").any():
        return "F3 press demo (one-memory substitute)"
    if (roles == "f3_calib").sum() > 2:
        return "F3 calibration demo duplicated"
    if (roles == "f1_needed").sum() > 2:
        return "F1 needed fact shown twice"
    return "clean"


def analyse(q, rng) -> dict:
    mems = q["memories"]
    tabs = subset_tables(q)
    T, Tc, To = tabs["marginal"], tabs["chain"], tabs["onehop"]
    P, Pc, Po = np.exp(-T), np.exp(-Tc), np.exp(-To)
    needed = np.array([m["needed"] for m in mems])
    relevant = np.array([m["relevant"] for m in mems])
    kn = len(q["needed"])
    fmasks = np.array([sum(1 << i for i, m in enumerate(mems) if f in m["skills"][1:]) for f in q["needed"]])

    def hit(S):
        return float(((S & fmasks) != 0).mean())

    out = {"kn": kn, "n_needed_memories": int(needed.sum()), "n_relevant": int(relevant.sum()),
           "has_substitute": float(bool(q["substitutes"])), "has_duplicate": float(needed.sum() > kn),
           "acc_empty": P[0], "acc_all": P[-1], "nll_empty": T[0]}
    masks = sample_masks(N, 64, rng)
    ints = masks @ BITS
    fit = fit_utility(masks, T[ints])
    out["r2"] = fit[2]
    sig = {"random": rng.random(N), "similarity": similarity(q), "relevant": relevant.astype(float),
           "needed": needed_scores(q), "single_gain": T[0] - T[BITS], "utility": fit[0],
           "utility_exact": banzhaf(T), "single_gain_sp": P[BITS] - P[0],
           "utility_sp": fit_utility(masks, 1 - P[ints])[0]}
    for name, s in sig.items():
        if name != "needed":
            out[f"auroc/{name}"] = auroc(np.round(s, 9), needed)
    roles = np.array([role(q, m) for m in mems])
    out["pool_type"] = pool_type(roles)
    for r in set(roles) - {"other"}:
        for name in ("single_gain", "utility", "utility_exact"):
            out[f"{name}@{r}"] = float(sig[name][roles == r].mean())

    # retrieval at budget k, scored by the ideal learner (marginal scoring)
    ks = [1, 2, 3, 4, 5, kn]
    orders = {name: rank(s, rng) for name, s in sig.items()}
    orders["greedy"] = np.array(greedy(T, max(5, kn), rng))
    out["greedy_first_is_needed"] = float(needed[orders["greedy"][0]])
    for name, order in orders.items():
        cum = np.cumsum(BITS[order])
        for k, lab in zip(ks, K_LABELS):
            S = int(cum[k - 1])
            out[f"acc/{name}/{lab}"], out[f"nll/{name}/{lab}"], out[f"hit/{name}/{lab}"] = P[S], T[S], hit(S)
    for k, lab in zip(ks, K_LABELS):
        S = int(BY_SIZE[k][np.argmin(T[BY_SIZE[k]])])
        out[f"acc/best_subset/{lab}"], out[f"nll/best_subset/{lab}"], out[f"hit/best_subset/{lab}"] = P[S], T[S], hit(S)

    # sensitivity: the same labels and rules under chain-rule (teacher-forced) scoring
    gc, uc = Tc[0] - Tc[BITS], fit_utility(masks, Tc[ints])[0]
    for name, s in (("single_gain", gc), ("utility", uc)):
        out[f"chain/auroc/{name}"] = auroc(np.round(s, 9), needed)
        out[f"chain/acc/{name}/n"] = Pc[mask(rank(s, rng)[:kn])]
        for r in set(roles) - {"other"}:
            out[f"chain/{name}@{r}"] = float(s[roles == r].mean())
    out["chain/acc/greedy/n"] = Pc[mask(greedy(Tc, kn, rng))]
    out["chain/acc/best_subset/n"] = Pc[BY_SIZE[kn]].max()

    # H5: the one-hop learner
    uo = fit_utility(masks, To[ints])[0]
    hop2 = relevant & np.isin(roles, ("f2_open_right", "f2_open_wrong", "f2_composite", "f3_calib"))
    out["onehop/acc_all"], out["onehop/acc_needed"] = Po[-1], Po[mask(np.flatnonzero(needed))]
    out["onehop/min_context"] = int(POP[To <= To.min() + 1e-9].min())
    out["onehop/n_useful"], out["ideal/n_useful"] = float((uo > 0.05).sum()), float((sig["utility"] > 0.05).sum())
    out["onehop/auroc_utility_vs_needed"] = auroc(np.round(uo, 9), needed)
    if hop2.any():
        out["onehop/u_hop2"], out["ideal/u_hop2"] = float(uo[hop2].mean()), float(sig["utility"][hop2].mean())
        out["onehop/max_abs_u_hop2"] = float(np.abs(uo[hop2]).max())
        out["onehop/gain_hop2"] = float((To[0] - To[BITS])[hop2].mean())
        h2n = hop2 & needed
        if h2n.any():
            out["onehop/u_hop2_needed"], out["ideal/u_hop2_needed"] = float(uo[h2n].mean()), float(sig["utility"][h2n].mean())
        for name, order in (("utility_onehop", rank(uo, rng)), ("utility_ideal", orders["utility"]),
                            ("relevant", orders["relevant"]), ("needed", orders["needed"])):
            sel = order[:kn]
            out[f"onehop/share_hop2/{name}"] = float(hop2[sel].mean())
            out[f"onehop/acc/{name}"] = Po[mask(sel)]
        out["onehop/share_hop2/threshold"] = float(hop2[uo > 0.05].mean()) if (uo > 0.05).any() else 0.0

    # H4: labels from sampled 0/1 success, at a fixed rollout budget per query
    for tag, Pt in (("h4", P), ("h4chain", Pc)):
        for B in BUDGETS:
            r = B // N
            mB = sample_masks(N, B, rng)
            y = (rng.random(B) < Pt[mB @ BITS]).astype(float)
            designs = {"single": rng.binomial(r, Pt[BITS]) / r, "subset": fit_utility(mB, 1.0 - y)[0]}
            for name, s in designs.items():
                S = mask(rank(s, rng)[:kn])
                out[f"{tag}/auroc/{name}/{B}"] = auroc(np.round(s, 9), needed)
                out[f"{tag}/acc/{name}/{B}"], out[f"{tag}/hit/{name}/{B}"] = Pt[S], hit(S)
        exact = {"single": Pt[BITS] - Pt[0], "subset": fit_utility(masks, 1 - Pt[ints])[0]}
        for name, s in exact.items():  # noise-free references: expected success probability
            out[f"{tag}/auroc/{name}/exact"] = auroc(np.round(s, 9), needed)
            out[f"{tag}/acc/{name}/exact"] = Pt[mask(rank(s, rng)[:kn])]
    return out


def run_seed(args) -> pd.DataFrame:
    seed, n_family, n_mixed = args
    sets, _ = tw.make_sets(seed=seed, n_test=n_mixed, n_family=n_family, only=tuple(SETS.values()))
    rng = np.random.default_rng(seed)
    rows = []
    for group, name in SETS.items():
        for q in sets[name]:
            rows.append({"seed": seed, "set": group, "family": q["family"]} | analyse(q, rng))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean, 95% bootstrap interval over queries (1,000 resamples, fixed seed) and per-seed
    means of every column. NaN = not applicable to that query; skipped."""
    cols = [c for c in df.columns if c not in ("seed", "set", "family", "pool_type")]
    X = df[cols].to_numpy(float)
    valid = ~np.isnan(X)
    X0 = np.where(valid, X, 0.0)
    W = np.random.default_rng(seed).multinomial(len(df), np.full(len(df), 1 / len(df)), size=n_boot).astype(np.float64)
    boot = (W @ X0) / np.maximum(W @ valid.astype(float), 1e-9)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    mean = X0.sum(0) / np.maximum(valid.sum(0), 1)
    by_seed = df.groupby("seed")[cols].mean()
    return {c: {"mean": float(mean[j]), "lo": float(lo[j]), "hi": float(hi[j]), "n": int(valid[:, j].sum()),
                "by_seed": [float(v) for v in by_seed[c]]} for j, c in enumerate(cols)}


def hand_checks() -> dict:
    """A few values against closed forms, on the first clean F2 / F3 / F1 query of seed 0."""
    sets, _ = tw.make_sets(seed=0, n_family=50, n_test=1, only=("test_F1", "test_F2", "test_F3"))
    out = {}
    clean = lambda q: not q["substitutes"] and sum(m["needed"] for m in q["memories"]) == len(q["needed"])  # noqa: E731
    q = next(q for q in sets["test_F2"] if clean(q))
    t = subset_tables(q)
    r = [role(q, m) for m in q["memories"]]
    s, o, w = r.index("f2_stow"), r.index("f2_open_right"), [i for i, x in enumerate(r) if x == "f2_open_wrong"]
    T, Tc = t["marginal"], t["chain"]
    bz = banzhaf(T)
    e_open = (math.log(4) + 3 * math.log(3) + 3 * math.log(2)) / 8
    out["F2"] = {
        "loss(empty) [log 16]": [T[0], math.log(16)],
        "gain(stow) [log 4]": [T[0] - T[1 << s], math.log(4)],
        "gain(right open-demo), marginal scoring [0]": [T[0] - T[1 << o], 0.0],
        "gain(wrong open-demo), marginal scoring [0]": [T[0] - T[1 << w[0]], 0.0],
        "gain(right open-demo | stow) [log 4]": [T[1 << s] - T[1 << s | 1 << o], math.log(4)],
        "gain(wrong open-demo | stow) [log 4/3]": [T[1 << s] - T[1 << s | 1 << w[0]], math.log(4 / 3)],
        "loss(stow + 3 wrong open-demos) [0, elimination]": [T[mask([s] + w)], 0.0],
        "gain(right open-demo), chain scoring [log 4]": [Tc[0] - Tc[1 << o], math.log(4)],
        "gain(wrong open-demo), chain scoring [log 4/3]": [Tc[0] - Tc[1 << w[0]], math.log(4 / 3)],
        "exact utility(right open-demo) [E log(4-j)/2, j~Bin(3,1/2)]": [bz[o], e_open / 2],
        "exact utility(stow) [log 4 + log 4 - E log(4-j)/2]": [bz[s], 2 * math.log(4) - e_open / 2],
        "exact utility(wrong open-demo) [(log(4/3) + 2 log(3/2) + log 2)/16]": [
            bz[w[0]], (math.log(4 / 3) + 2 * math.log(3 / 2) + math.log(2)) / 16],
    }
    q = next(q for q in sets["test_F3"] if clean(q))
    T = subset_tables(q)["marginal"]
    cal = [i for i, m in enumerate(q["memories"]) if role(q, m) == "f3_calib"]
    bz = banzhaf(T)
    out["F3"] = {"loss(empty) [log 5]": [T[0], math.log(5)],
                 "gain(calib_cam) [0]": [T[0] - T[1 << cal[0]], 0.0], "gain(calib_tool) [0]": [T[0] - T[1 << cal[1]], 0.0],
                 "gain(both) [log 5]": [T[0] - T[mask(cal)], math.log(5)],
                 "exact utility(each calibration demo) [log 5 / 2]": [bz[cal[0]], math.log(5) / 2]}
    q = next(q for q in sets["test_F1"] if clean(q))
    T = subset_tables(q)["marginal"]
    nd = [i for i, m in enumerate(q["memories"]) if m["needed"]]
    g = sorted(T[0] - T[1 << i] for i in nd)
    out["F1"] = {"loss(empty) [log 12]": [T[0], math.log(12)], "smaller gain [log 3]": [g[0], math.log(3)],
                 "larger gain [log 4]": [g[1], math.log(4)], "gain(both) [log 12]": [T[0] - T[mask(nd)], math.log(12)]}
    for fam in out.values():
        for k, (got, want) in fam.items():
            assert abs(got - want) < 1e-9, (k, got, want)
            fam[k] = {"computed": float(got), "closed_form": float(want)}
    return out


# ---------------------------------------------------------------- figures

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
RULE_STYLE = {r: (PALETTE[i], m) for i, (r, m) in enumerate(zip(RULES, "os^Dv<>x"))}
RULE_NAME = {"single_gain": "top-k single gain", "utility": "top-k subset utility (R=64)", "greedy": "sequential greedy",
             "best_subset": "best-subset oracle", "needed": "top-k needed (ground truth)", "relevant": "top-k relevant",
             "similarity": "top-k token overlap", "random": "random"}


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def figures(summary: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=True)
    groups = list(SETS)
    n = {g: summary[g]["kn"]["n"] for g in groups}

    # 1. accuracy versus budget
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for ax, g in zip(axes, groups):
        for r in RULES:
            c, mk = RULE_STYLE[r]
            s = [summary[g][f"acc/{r}/{k}"] for k in "12345"]
            y = np.array([v["mean"] for v in s])
            err = [y - [v["lo"] for v in s], [v["hi"] for v in s] - y]
            ax.errorbar(range(1, 6), y, yerr=err, color=c, marker=mk, markersize=5, linewidth=2 if r in RULES[:4] else 1.2,
                        linestyle="-" if r in RULES[:4] else "--", elinewidth=0.8, label=RULE_NAME[r])
        _style(ax, f"{g}  (n = {n[g]:,} queries)", "budget k (memories in context)", "expected exact-match accuracy" if g == "F1" else "")
        ax.set_xticks(range(1, 6))
        ax.set_ylim(0, 1.03)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="lower center", ncol=8, labelcolor=INK2)
    fig.suptitle("TableWorld, ideal learner (marginal scoring): accuracy by retrieval rule. Bars: 95% bootstrap interval over queries.",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "acc_vs_k.png", dpi=150)
    plt.close(fig)

    # 2. AUROC against needed
    sigs = [("single_gain", "single gain"), ("utility", "subset utility (R=64)"), ("utility_exact", "subset utility (all subsets)"),
            ("relevant", "relevant"), ("similarity", "token overlap"), ("random", "random")]
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.13
    for j, (key, name) in enumerate(sigs):
        s = [summary[g][f"auroc/{key}"] for g in groups]
        y = np.array([v["mean"] for v in s])
        x = np.arange(len(groups)) + (j - 2.5) * (w + 0.01)
        ax.bar(x, y, w, color=PALETTE[j], label=name, yerr=[y - [v["lo"] for v in s], [v["hi"] for v in s] - y],
               error_kw={"elinewidth": 0.8, "ecolor": INK2})
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.012, f"{yi:.2f}", ha="center", fontsize=6.5, color=INK2)
    ax.axhline(0.5, color=AXIS, linewidth=1)
    ax.set_xticks(range(len(groups)), [f"{g}\n(n = {n[g]:,})" for g in groups])
    ax.set_ylim(0, 1.12)
    _style(ax, "AUROC of each signal against `needed` (mean over queries; ideal learner, marginal scoring; chance = 0.5)", "", "AUROC")
    ax.legend(fontsize=7.5, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out / "auroc_needed.png", dpi=150)
    plt.close(fig)

    # 3. H4: labels from rollouts
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey="row")
    for col, g in enumerate(("F1", "F2", "F3")):
        for row, (metric, ylabel) in enumerate((("auroc", "AUROC against needed"), ("acc", "accuracy of top-|needed|"))):
            ax = axes[row, col]
            for j, (tag, design, name) in enumerate((("h4", "single", "single-memory rollouts"), ("h4", "subset", "random-subset rollouts"),
                                                      ("h4chain", "single", "single, chain-rule success"),
                                                      ("h4chain", "subset", "subset, chain-rule success"))):
                s = [summary[g][f"{tag}/{metric}/{design}/{B}"] for B in BUDGETS]
                y = np.array([v["mean"] for v in s])
                ax.errorbar(range(3), y, yerr=[y - [v["lo"] for v in s], [v["hi"] for v in s] - y], color=PALETTE[j % 2],
                            marker="os"[j % 2], markersize=5, linewidth=2, linestyle="-" if j < 2 else ":", elinewidth=0.8, label=name)
            _style(ax, f"{g}  (n = {n[g]:,})" if row == 0 else "", "rollouts per query" if row else "", ylabel if col == 0 else "")
            ax.set_xticks(range(3), [str(B) for B in BUDGETS])
            ax.set_ylim(0, 1.03)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="lower center", ncol=4, labelcolor=INK2)
    fig.suptitle("H4 (exploratory): labels from sampled 0/1 success at a fixed rollout budget. Solid: marginal scoring; dotted: chain rule.",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "h4_rollout_budget.png", dpi=150)
    plt.close(fig)

    # 4. H5: L_ideal versus L_onehop
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fams = ("F2", "F3")
    panels = ((("ideal/u_hop2_needed", "L_ideal"), ("onehop/u_hop2_needed", "L_onehop")),
              (("onehop/share_hop2/utility_onehop", "utility (L_onehop labels)"), ("onehop/share_hop2/relevant", "relevant"),
               ("onehop/share_hop2/needed", "needed")),
              (("onehop/acc/utility_onehop", "utility (L_onehop labels)"), ("onehop/acc/relevant", "relevant"),
               ("onehop/acc/needed", "needed")))
    titles = ("Subset utility of the needed second-hop memories (nats)", "Share of the top-|needed| budget spent on\nsecond-hop memories (open-demos, calibration demos)",
              "L_onehop accuracy at k = |needed|")
    for ax, series, title in zip(axes, panels, titles):
        w = 0.8 / len(series)
        for j, (key, name) in enumerate(series):
            s = [summary[g][key] for g in fams]
            y = np.array([v["mean"] for v in s])
            x = np.arange(2) + (j - (len(series) - 1) / 2) * w
            ax.bar(x, y, w - 0.03, color=PALETTE[j], label=name, yerr=[y - [v["lo"] for v in s], [v["hi"] for v in s] - y],
                   error_kw={"elinewidth": 0.8, "ecolor": INK2})
            for xi, yi in zip(x, y):
                ax.text(xi, yi + 0.01, f"{yi:.2f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(range(2), [f"{g}  (n = {summary[g][series[0][0]]['n']:,})" for g in fams])
        _style(ax, title, "", "")
        ax.legend(fontsize=7.5, frameon=False, labelcolor=INK2)
    fig.suptitle("H5: utility is learner-specific. L_onehop cannot chain loc -> mech or add the two calibration shifts.",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "h5_ideal_vs_onehop.png", dpi=150)
    plt.close(fig)


def tables(out: Path) -> str:
    """results/tables.md: every table of the README, from the JSON summaries."""
    S = json.loads((out / "results" / "summary.json").read_text())
    C = json.loads((out / "results" / "summary_no_duplicates.json").read_text())
    meta = json.loads((out / "results" / "meta.json").read_text())

    def cell(d, key, ci=True, digits=3):
        v = d.get(key)
        if v is None or v["n"] == 0:
            return "–"
        return f"{v['mean']:.{digits}f} [{v['lo']:.{digits}f}, {v['hi']:.{digits}f}]" if ci else f"{v['mean']:.{digits}f}"

    def table(title, groups, rows, src=S, ci=True, digits=3):
        ns = meta["n_queries" if src is S else "n_queries_clean"]
        lines = [f"**{title}**", "", "| | " + " | ".join(f"{g} (n = {ns[g]:,})" for g in groups) + " |", "|---|" + "---|" * len(groups)]
        lines += [f"| {name} | " + " | ".join(cell(src[g], key, ci, digits) for g in groups) + " |" for name, key in rows]
        return "\n".join(lines) + "\n"

    fam, allg = ["F1", "F2", "F3"], ["F1", "F2", "F3", "mixed", "pooled"]
    rules = [("top-k single gain", "single_gain"), ("top-k subset utility, R = 64", "utility"),
             ("top-k subset utility, all 2^16 subsets", "utility_exact"), ("sequential greedy", "greedy"),
             ("best-subset oracle", "best_subset"), ("top-k needed (ground truth)", "needed"), ("top-k relevant", "relevant"),
             ("top-k token overlap", "similarity"), ("random", "random")]
    parts = [f"Generated by `{meta['command']}` ({meta['seconds']} s). Cells: mean [95% bootstrap interval over queries], seeds pooled.\n"]
    parts.append(table("T1. Expected exact-match accuracy at k = |needed| (ideal learner, marginal scoring)", allg,
                       [(n, f"acc/{k}/n") for n, k in rules] + [("no memories", "acc_empty"), ("all 16 memories", "acc_all")]))
    parts.append(table("T2. Same, pools without duplicates or substitutes only", ["F1", "F2", "F3", "mixed"],
                       [(n, f"acc/{k}/n") for n, k in rules[:5]], src=C))
    parts.append(table("T3. AUROC of each signal against `needed`", allg,
                       [("single gain (NLL)", "auroc/single_gain"), ("subset utility (NLL), R = 64", "auroc/utility"),
                        ("subset utility, all subsets", "auroc/utility_exact"), ("single gain (success probability)", "auroc/single_gain_sp"),
                        ("subset utility (success probability), R = 64", "auroc/utility_sp"), ("relevant", "auroc/relevant"),
                        ("token overlap", "auroc/similarity"), ("random", "auroc/random")]))
    parts.append(table("T4. Needed-hit-rate and NLL (nats) at k = |needed|", allg,
                       [(f"hit: {n}", f"hit/{k}/n") for n, k in rules[:5]] + [(f"NLL: {n}", f"nll/{k}/n") for n, k in rules[:5]]))
    roles = [("F1 needed sort-demo", "f1_needed"), ("F2 stow-demo of the item", "f2_stow"), ("F2 right open-demo", "f2_open_right"),
             ("F2 wrong-container open-demo", "f2_open_wrong"), ("F3 calibration demo", "f3_calib"), ("F3 press demo (substitute)", "f3_press_demo")]
    parts.append(table("T5. Mean label value by memory role, nats (pools without duplicates or substitutes, except the press-demo row)", fam,
                       [(f"single gain: {n}", f"single_gain@{r}") for n, r in roles[:5]] + [(f"utility R = 64: {n}", f"utility@{r}") for n, r in roles[:5]]
                       + [(f"utility all subsets: {n}", f"utility_exact@{r}") for n, r in roles[:5]], src=C, ci=False))
    parts.append(table("T5b. Same on all pools (press demos exist only here)", fam,
                       [(f"single gain: {n}", f"single_gain@{r}") for n, r in roles] + [(f"utility R = 64: {n}", f"utility@{r}") for n, r in roles], ci=False))
    parts.append(table("T6. Greedy and fit diagnostics", allg, [("greedy's first pick is a needed memory", "greedy_first_is_needed"),
                                                              ("R^2 of the linear utility fit", "r2"), ("|needed| (budget n)", "kn"),
                                                              ("needed memories in the pool", "n_needed_memories"),
                                                              ("relevant memories in the pool", "n_relevant"),
                                                              ("pools with a composite (substitute) memory", "has_substitute"),
                                                              ("pools with more needed memories than needed facts", "has_duplicate")], ci=False))
    parts.append(table("T7. Sensitivity: chain-rule (teacher-forced) scoring, k = |needed|", allg,
                       [("AUROC single gain", "chain/auroc/single_gain"), ("AUROC subset utility", "chain/auroc/utility"),
                        ("accuracy: top-k single gain", "chain/acc/single_gain/n"), ("accuracy: top-k subset utility", "chain/acc/utility/n"),
                        ("accuracy: sequential greedy", "chain/acc/greedy/n"), ("accuracy: best subset", "chain/acc/best_subset/n")]))
    parts.append(table("T7b. Chain-rule scoring: mean label by role, nats (all pools)", fam,
                       [(f"single gain: {n}", f"chain/single_gain@{r}") for n, r in roles[1:4]]
                       + [(f"utility R = 64: {n}", f"chain/utility@{r}") for n, r in roles[1:4]], ci=False))
    for tag, name in (("h4", "marginal scoring"), ("h4chain", "chain-rule success")):
        rows = []
        for metric, label in (("auroc", "AUROC"), ("acc", "accuracy at |needed|")):
            for design in ("single", "subset"):
                rows += [(f"{label}: {design}, {B} rollouts", f"{tag}/{metric}/{design}/{B}") for B in BUDGETS]
                rows.append((f"{label}: {design}, exact success probability", f"{tag}/{metric}/{design}/exact"))
        parts.append(table(f"T8 ({name}). H4: labels from sampled 0/1 success", allg, rows))
    parts.append(table("T9. H5: L_onehop", ["F1", "F2", "F3", "mixed"],
                       [("utility of needed second-hop memories, L_ideal (nats)", "ideal/u_hop2_needed"),
                        ("utility of needed second-hop memories, L_onehop (nats)", "onehop/u_hop2_needed"),
                        ("largest |utility| of any second-hop memory, L_onehop", "onehop/max_abs_u_hop2"),
                        ("single gain of second-hop memories, L_onehop", "onehop/gain_hop2"),
                        ("budget share on second-hop memories: top-n utility (L_onehop labels)", "onehop/share_hop2/utility_onehop"),
                        ("budget share: memories with L_onehop utility > 0.05", "onehop/share_hop2/threshold"),
                        ("budget share: top-n utility (L_ideal labels)", "onehop/share_hop2/utility_ideal"),
                        ("budget share: top-n relevant", "onehop/share_hop2/relevant"), ("budget share: top-n needed", "onehop/share_hop2/needed"),
                        ("L_onehop accuracy: top-n utility (L_onehop labels)", "onehop/acc/utility_onehop"),
                        ("L_onehop accuracy: top-n relevant", "onehop/acc/relevant"), ("L_onehop accuracy: top-n needed", "onehop/acc/needed"),
                        ("L_onehop accuracy: all 16 memories", "onehop/acc_all"),
                        ("memories with utility > 0.05, L_onehop labels", "onehop/n_useful"),
                        ("memories with utility > 0.05, L_ideal labels", "ideal/n_useful"),
                        ("smallest context reaching L_onehop's best loss", "onehop/min_context")]))
    ks = "12345"
    for g in ("F1", "F2", "F3", "mixed"):
        lines = [f"**T10 ({g}, n = {meta['n_queries'][g]:,}). Accuracy by budget k**", "", "| rule | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|" + "---|" * 5]
        lines += [f"| {n} | " + " | ".join(cell(S[g], f"acc/{k}/{kk}", digits=2) for kk in ks) + " |" for n, k in rules]
        parts.append("\n".join(lines) + "\n")
    seeds = [("acc/single_gain/n", "top-k single gain"), ("acc/utility/n", "top-k subset utility"), ("acc/greedy/n", "sequential greedy")]
    lines = ["**T11. Per-seed means of accuracy at k = |needed|**", "", "| | " + " | ".join(fam) + " |", "|---|---|---|---|"]
    lines += [f"| {n} | " + " | ".join(" / ".join(f"{v:.3f}" for v in S[g][k]["by_seed"]) for g in fam) + " |" for k, n in seeds]
    parts.append("\n".join(lines) + "\n")
    bt_path = out / "results" / "by_pool_type.json"
    if bt_path.exists():
        lines = ["**T12. Accuracy at k = |needed| by what the pool holds (means; seeds pooled)**", "",
                 "| set | pool | n | top-k single gain | top-k utility, R = 64 | top-k utility, all subsets | greedy |", "|---|---|---|---|---|---|---|"]
        for g, types in json.loads(bt_path.read_text()).items():
            lines += [f"| {g} | {t} | {v['n']:,} | {v['single_gain']:.3f} | {v['utility']:.3f} | {v['utility_exact']:.3f} | {v['greedy']:.3f} |"
                      for t, v in sorted(types.items(), key=lambda kv: -kv[1]["n"])]
        parts.append("\n".join(lines) + "\n")
    text = "\n".join(parts)
    (out / "results" / "tables.md").write_text(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n_family", type=int, default=2000, help="test queries per family and seed")
    p.add_argument("--n_mixed", type=int, default=2000, help="mixed-family test queries per seed")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=str(HERE))
    p.add_argument("--figures_only", action="store_true", help="redraw the figures from results/summary.json")
    args = p.parse_args()
    out = Path(args.out)
    if args.figures_only:
        tables(out)
        return figures(json.loads((out / "results" / "summary.json").read_text()), out / "figures")
    (out / "results").mkdir(parents=True, exist_ok=True)
    start = time.time()
    checks = hand_checks()
    (out / "results" / "hand_checks.json").write_text(json.dumps(checks, indent=2))
    jobs = [(s, args.n_family, args.n_mixed) for s in args.seeds]
    with ProcessPoolExecutor(max_workers=max(1, min(2, args.workers, len(jobs)))) as ex:
        df = pd.concat(list(ex.map(run_seed, jobs)), ignore_index=True)
    print(f"analysed {len(df):,} queries in {time.time() - start:.0f} s", flush=True)
    summary = {g: summarise(df[df["set"] == g]) for g in SETS}
    summary["pooled"] = summarise(df[df["set"] != "mixed"])
    clean = df[(df["has_substitute"] == 0) & (df["has_duplicate"] == 0)]
    summary_clean = {g: summarise(clean[clean["set"] == g]) for g in SETS}
    meta = {"seeds": args.seeds, "n_family": args.n_family, "n_mixed": args.n_mixed, "pool": N, "R": 64, "p": 0.5,
            "rollout_budgets": BUDGETS, "bootstrap": "1000 resamples over queries, seed 0, seeds pooled",
            "n_queries": {g: int((df["set"] == g).sum()) for g in SETS} | {"pooled": int((df["set"] != "mixed").sum())},
            "n_queries_clean": {g: int((clean["set"] == g).sum()) for g in SETS},
            "seconds": round(time.time() - start), "command": "python experiments/2026-12-07_tableworld/run.py --seeds "
            + " ".join(map(str, args.seeds))}
    by_type = {g: {t: {"n": len(x)} | {r: float(x[f"acc/{r}/n"].mean()) for r in ("single_gain", "utility", "utility_exact", "greedy")}
                   for t, x in df[df["set"] == g].groupby("pool_type")} for g in ("F1", "F2", "F3")}
    (out / "results" / "by_pool_type.json").write_text(json.dumps(by_type, indent=1))
    (out / "results" / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "results" / "summary_no_duplicates.json").write_text(json.dumps(summary_clean, indent=1))
    (out / "results" / "meta.json").write_text(json.dumps(meta, indent=2))
    tables(out)
    figures(summary, out / "figures")
    print(f"done in {time.time() - start:.0f} s -> {out / 'results'}, {out / 'figures'}")


if __name__ == "__main__":
    main()
