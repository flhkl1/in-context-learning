"""Controlled pools (exploratory, Dec 11): accuracy at k=|N| against the number c of relevant-but-unneeded memories.

The same 604 test queries at every level; each pool keeps the query's needed memories and size 16 and swaps c
irrelevant memories for relevant-but-unneeded ones (src/icl_retrieval/controlled_pools.py). Learner 1, the existing
matched retrievers. Per query, accuracy is averaged over the available retriever seeds (the same seeds at every
level). Intervals: 95% paired cluster bootstrap over skill combinations (2,000 resamples, paper/matched_table.boot).

Reads experiments/2026-12-11_controlled_pools/c{c}_s{S}/per_query.jsonl.gz if archived, else
runs/local/visible/controlled/c{c}_s{S}/per_query.jsonl.

  PYTHONPATH=src:paper python paper/plot_controlled_pools.py
  # writes paper/v2/figures/controlled_pools.{png,pdf} and paper/results/controlled_pools.json
"""
import collections
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matched_table import boot
from pooled import ROOT, read_jsonl

ARCHIVE = ROOT / "experiments/2026-12-11_controlled_pools"
LOCAL = ROOT / "runs/local/visible/controlled"
MATCHED = ROOT / "experiments/2026-12-03_matched/learner0"
LEVELS = range(5)
SERIES = [("utility", "utility (ours)", "#257de0", "o"), ("single", "single gain", "#f47230", "s"),
          ("relevant", "relevance", "#00b894", "^"), ("needed", "needed", "#6a4ce2", "v"),
          ("similarity", "similarity", "#f2a600", "D")]
PANEL_A = ("utility", "relevant", "similarity")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load():
    """acc[c][retriever][qid] = mean over retriever seeds; seeds[c][retriever] = the seeds found."""
    raw = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    seeds = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in LEVELS:
        for s in range(5):
            gz = ARCHIVE / f"c{c}_s{s}/per_query.jsonl.gz"
            f = gz if gz.exists() else LOCAL / f"c{c}_s{s}/per_query.jsonl"
            if not f.exists():
                continue
            for r in read_jsonl(f):
                raw[c][r["retriever"]][r["id"]].append(r["acc"])
            for name in sorted({r["retriever"] for r in read_jsonl(f)}):
                seeds[c][name].append(s)
    acc = {c: {n: {i: float(np.mean(v)) for i, v in d.items()} for n, d in raw[c].items()} for c in raw}
    if 0 in acc and "none" in acc[0]:  # no memories: the same prompt at every level, run once
        for c in acc:
            acc[c].setdefault("none", acc[0]["none"])
    return acc, seeds


def original_pools(ids, seeds):
    """The same queries in their original pools (matched runs, same retriever seeds), for reference."""
    out = {}
    for name in ["utility", "single", "relevant", "needed"]:
        per = collections.defaultdict(list)
        for s in seeds:
            for r in read_jsonl(MATCHED / f"results_kn_s{s}/per_query.jsonl.gz"):
                if r["retriever"] == name and r["id"] in ids:
                    per[r["id"]].append(r["acc"])
        if per:
            m, lo, hi = boot({i: np.mean(v) for i, v in per.items()}, sorted(per))
            out[name] = {"acc": 100 * m, "lo": 100 * lo, "hi": 100 * hi, "n": len(per)}
    return out


def main():
    acc, seeds = load()
    levels = [c for c in LEVELS if c in acc and "utility" in acc[c]]
    ids = sorted(acc[levels[0]]["utility"])
    res = {"n_queries": len(ids), "levels": levels,
           "seeds": {f"c{c}": {n: v for n, v in seeds[c].items()} for c in levels},
           "accuracy": {}, "contrasts": {}, "trend": {}}
    names = [n for n in ["utility", "single", "relevant", "needed", "similarity", "oracle", "none"]
             if all(n in acc[c] for c in levels)]
    print(f"{len(ids)} queries; levels {levels}; seeds at c={levels[0]}: {dict(seeds[levels[0]])}")
    for n in names:
        row = {}
        for c in levels:
            assert sorted(acc[c][n]) == ids, (n, c)
            m, lo, hi = boot(acc[c][n], ids)
            row[str(c)] = {"acc": 100 * m, "lo": 100 * lo, "hi": 100 * hi}
        res["accuracy"][n] = row
        print(f"{n:>11} " + "  ".join(f"c={c} {row[str(c)]['acc']:5.1f} [{row[str(c)]['lo']:4.1f},{row[str(c)]['hi']:5.1f}]"
                                       for c in levels))
    for other in ["relevant", "needed", "single", "similarity"]:
        if other not in names:
            continue
        row = {}
        diffs = {}
        for c in levels:
            diffs[c] = {i: acc[c]["utility"][i] - acc[c][other][i] for i in ids}
            m, lo, hi = boot(diffs[c], ids)
            row[str(c)] = {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi}
        res["contrasts"][f"utility-{other}"] = row
        print(f"utility − {other:<10} " + "  ".join(f"c={c} {row[str(c)]['diff']:+5.1f} [{row[str(c)]['lo']:+5.1f},"
                                                     f"{row[str(c)]['hi']:+5.1f}]" for c in levels))
        lo_c, hi_c = levels[0], levels[-1]  # change of the contrast from the fewest to the most such memories
        m, lo, hi = boot({i: diffs[hi_c][i] - diffs[lo_c][i] for i in ids}, ids)
        res["trend"][f"utility-{other}:c{hi_c}-c{lo_c}"] = {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi}
        print(f"   change c={lo_c}->{hi_c}: {100 * m:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]")
    for n in ["utility", "relevant", "needed", "single"]:  # each retriever's own change from c=0 to c=4
        if n in names:
            m, lo, hi = boot({i: acc[levels[-1]][n][i] - acc[levels[0]][n][i] for i in ids}, ids)
            res["trend"][f"{n}:c{levels[-1]}-c{levels[0]}"] = {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi}
            print(f"{n:>11} change c={levels[0]}->{levels[-1]}: {100 * m:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]")
    res["original_pools_same_queries"] = original_pools(set(ids), sorted(set(seeds[levels[0]]["utility"])))
    out = ROOT / "paper/results/controlled_pools.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")
    plot(res, levels)


def plot(res, levels):
    # Printed at about the full text width (5.5 in); drawn at 7.0 in with 14-15 pt text, so text is >= 11 pt in print.
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 14, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.5})
    x0 = np.array(levels, dtype=float)
    A = res["accuracy"]
    if "oracle" in A:
        a.plot(x0, [A["oracle"][str(c)]["acc"] for c in levels], color=INK2, lw=1.5, ls=(0, (4, 3)), zorder=1,
               label="gold-needed rule")
    if "none" in A:
        a.plot(x0, [A["none"][str(c)]["acc"] for c in levels], color=INK2, lw=1.2, ls=(0, (1, 2)), zorder=1,
               label="no memories")
    # Single gain and needed stay within 3 points of utility at every level, so drawing them hides the utility
    # line; the caption gives their range and panel (b) shows utility - needed.
    shown = [s for s in SERIES if s[0] in A and s[0] in PANEL_A]
    for j, (name, label, color, marker) in enumerate(shown):
        m, lo, hi = (np.array([A[name][str(c)][f] for c in levels]) for f in ("acc", "lo", "hi"))
        x = x0 + (j - (len(shown) - 1) / 2) * 0.07
        a.vlines(x, lo, hi, color=color, lw=1.3, zorder=2)
        a.plot(x, m, color=color, lw=2, marker=marker, ms=6.5, mec="white", mew=1.2, label=label, zorder=3)
    a.set_xticks(levels)
    a.set_ylim(0, 100)
    a.set_axisbelow(True)
    a.set_xlabel("relevant-but-unneeded memories $c$")
    a.set_ylabel("test accuracy (%)")
    a.set_title("(a) Accuracy at $k=|N|$", loc="left", fontsize=15, color=INK)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    h, l = a.get_legend_handles_labels()
    refs = sum(n in A for n in ("oracle", "none"))
    a.legend(h[refs:] + h[:refs], l[refs:] + l[:refs], loc="upper left", frameon=False, bbox_to_anchor=(-0.22, -0.22),
             ncol=2, handlelength=1.6, handletextpad=0.4, columnspacing=1.0)

    C = res["contrasts"]
    pairs = [(o, lab, col, mk) for o, lab, col, mk in [("relevant", "utility − relevance", "#00b894", "^"),
                                                       ("needed", "utility − needed", "#6a4ce2", "v")]
             if f"utility-{o}" in C]
    for j, (o, label, color, marker) in enumerate(pairs):
        row = C[f"utility-{o}"]
        m, lo, hi = (np.array([row[str(c)][f] for c in levels]) for f in ("diff", "lo", "hi"))
        x = x0 + (j - (len(pairs) - 1) / 2) * 0.08
        b.vlines(x, lo, hi, color=color, lw=1.3, zorder=2)
        b.plot(x, m, color=color, lw=2, marker=marker, ms=6.5, mec="white", mew=1.2, label=label, zorder=3)
    b.axhline(0, color=INK2, lw=1)
    b.set_axisbelow(True)
    b.set_xticks(levels)
    b.set_xlabel("relevant-but-unneeded $c$")
    b.set_ylabel("difference (points)")
    b.set_title("(b) Gain of utility", loc="left", fontsize=15, color=INK)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.spines[["top", "right"]].set_visible(False)
    b.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.02, -0.22), handlelength=1.6, handletextpad=0.4)

    out = ROOT / "paper/v2/figures/controlled_pools"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out}.png/.pdf")


if __name__ == "__main__":
    main()
