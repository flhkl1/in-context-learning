"""Main figure: test accuracy against context budget k for matched retrievers, pooled over learners.

(a) Accuracy at k = 1..5 for utility, single gain, relevance and similarity. Two references that read
    the answer: the best-subset oracle (lowest-loss k memories, scripts/oracle_search.py) and the gold-needed rule.
(b) Utility minus relevance at each k, for tasks with and without a parameter-free skill.
Points: mean over retriever seeds, then over learners. Bars: 95% cluster bootstrap over the 40 held-out skill
combinations (2,000 resamples) of the seed-averaged per-query accuracy. Missing k values are
plotted as they land.

  python paper/plot_budget.py   # writes paper/figures/budget_curve.{pdf,png}
"""
import collections
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from icl_retrieval.tasks import is_parametric, read_jsonl
from pooled import learners, pooled

ROOT = Path(__file__).resolve().parent.parent
TEST = {q["id"]: q for q in read_jsonl(ROOT / "data/visible_steps/test.jsonl")}
KS = ["1", "2", "3", "4", "5"]
SERIES = [("utility", "utility (ours)", "#257de0", "o"), ("single", "single gain", "#f47230", "s"),
          ("needed", "needed-trained", "#b0397f", "v"), ("relevant", "relevance", "#00b894", "^"), ("similarity", "similarity", "#f2a600", "D")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load():
    """Pooled over learners (paper/pooled.py): per-query accuracy averaged over retriever seeds, then learners."""
    acc, _ = pooled(learners())
    return acc


def boot(values, n=2000):
    """values: {qid: x}. Mean and 95% cluster-bootstrap interval over skill combinations."""
    cl = collections.defaultdict(list)
    for i, x in values.items():
        cl["+".join(sorted(TEST[i]["task"]))].append(x)
    keys = list(cl)
    rng = np.random.default_rng(0)
    stats = [np.mean(np.concatenate([cl[keys[j]] for j in rng.choice(len(keys), len(keys))])) for _ in range(n)]
    return 100 * np.mean(list(values.values())), 100 * np.percentile(stats, 2.5), 100 * np.percentile(stats, 97.5)


def has_free(i):
    return any(not is_parametric(s) for s in TEST[i]["task"])


def main():
    acc = load()
    # The paper prints this figure at the full text width (5.5 in). Drawing it at 7.2 in with 12-13 pt text
    # keeps every label at about 9 pt or more once scaled down.
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                                gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.4})

    # (a) accuracy vs k
    ks = [k for k in KS if k in acc]
    xs = [int(k) for k in ks]
    orc = [boot(acc[k]["oracle"])[0] for k in ks if "oracle" in acc[k]]
    best = [boot(acc[k]["best_subset"])[0] for k in ks if "best_subset" in acc[k]]
    if best:  # the upper reference; the gold-needed rule then drops to a thin dotted line
        a.plot([int(k) for k in ks if "best_subset" in acc[k]], best, color=INK2, lw=1.5, ls=(0, (4, 3)), zorder=1,
               label="best-subset oracle")
        a.plot([int(k) for k in ks if "oracle" in acc[k]], orc, color=INK2, lw=1, ls=(0, (1, 2)), zorder=1,
               label="gold-needed rule")
    else:
        a.plot([int(k) for k in ks if "oracle" in acc[k]], orc, color=INK2, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ends = [[orc[-1], "oracle"]]
    for j, (name, label, color, marker) in enumerate(SERIES):
        pts = [(int(k), *boot(acc[k][name])) for k in ks if name in acc[k]]
        x, m, lo, hi = map(np.array, zip(*pts))
        x = x + (j - (len(SERIES) - 1) / 2) * 0.07  # dodge so overlapping intervals stay readable
        a.vlines(x, lo, hi, color=color, lw=1.3, zorder=2)
        a.plot(x, m, color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.2, label=label, zorder=3)
        ends.append([m[-1], label])
    # The legend carries identity. With one reference it is labeled on the plot; two go to the legend, last.
    if not best:
        a.text(4.35, orc[-1] + 2.5, "gold-needed rule", color=INK2, va="center")
    a.set_xticks(range(1, 6))
    a.set_xlim(0.7, 5.3)
    a.set_axisbelow(True)
    a.set_ylim(0, 100)
    a.set_xlabel("context budget $k$ (memories)")
    a.set_ylabel("test accuracy (%)")
    a.set_title("(a) Accuracy", loc="left", fontsize=13, color=INK)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    handles, labels = a.get_legend_handles_labels()
    refs = 2 if best else 0
    a.legend(handles[refs:] + handles[:refs], labels[refs:] + labels[:refs], loc="upper left", frameon=False,
             bbox_to_anchor=(-0.2, -0.2), ncol=2, handlelength=1.6, handletextpad=0.4, columnspacing=1.0)

    # (b) utility - relevance, split by whether the task has a parameter-free skill
    for part, label, color, marker, sel in [("with", "has a parameter-free skill", "#257de0", "o", has_free),
                                            ("without", "no parameter-free skill", "#6a4ce2", "s",
                                             lambda i: not has_free(i))]:
        dodge = -0.04 if part == "with" else 0.04
        pts = []
        for k in ks:
            if "utility" in acc[k] and "relevant" in acc[k]:
                ids = [i for i in acc[k]["utility"] if i in acc[k]["relevant"] and sel(i)]
                pts.append((int(k), *boot({i: acc[k]["utility"][i] - acc[k]["relevant"][i] for i in ids})))
        x, m, lo, hi = map(np.array, zip(*pts))
        x = x + dodge
        b.vlines(x, lo, hi, color=color, lw=1.3, zorder=2)
        b.plot(x, m, color=color, lw=2, marker=marker, ms=6, mec="white", mew=1.2, label=label, zorder=3)
    b.axhline(0, color=INK2, lw=1)
    b.set_axisbelow(True)
    b.set_xticks(range(1, 6))
    b.set_xlabel("context budget $k$")
    b.set_ylabel("accuracy difference (points)")
    b.set_title("(b) Utility minus relevance", loc="left", fontsize=13, color=INK)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.spines[["top", "right"]].set_visible(False)
    b.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.0, -0.2), handlelength=1.6, handletextpad=0.4)

    out = ROOT / "paper/figures/budget_curve"
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png  (k plotted: {ks})")


if __name__ == "__main__":
    main()
