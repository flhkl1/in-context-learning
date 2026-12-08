"""Robustness figure (Dec 7 runs).

(a) Label efficiency, learner 1, k=|N|: test accuracy against the number of labeled training queries for
    utility, single gain and relevance (retriever seeds 0-2), with relevance trained on all 3,000 queries
    (its labels are free) as a dashed line.
(b) Dose-response, pooled over learners 1-3: utility minus relevance at k=|N|, 3 and 5, against the number of
    relevant-but-not-needed memories in the test pool (counts with >= 30 queries).
Bars: 95% cluster bootstrap over the 40 held-out skill combinations.

  PYTHONPATH=src:paper python paper/plot_robustness.py   # writes paper/figures/robustness.{pdf,png}
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matched_table import boot
from overnight_analysis import L1, O, load
from pooled import ROOT

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COL = {"utility": "#257de0", "single": "#f47230", "relevant": "#00b894"}
LAB = {"utility": "utility", "single": "single gain", "relevant": "relevance"}


def ci(d):
    m, lo, hi = boot(d, sorted(d))
    return 100 * m, 100 * lo, 100 * hi


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"wspace": 0.28})

    base = load([L1 / f"results_kn_s{s}" for s in (0, 1, 2)])
    Ns = [100, 200, 400, 600]
    for t, dx in (("utility", -8), ("single", 8), ("relevant", 0)):
        pts = []
        for n in Ns:
            if n == 600:
                d = base[(t, "n")]
            else:
                pre = "labeleff_utility" if t == "utility" else "labeleff"
                d = load([O / f"{pre}_n{n}_s{s}" for s in (0, 1, 2)])[(t, "n")]
            pts.append(ci(d))
        m, lo, hi = map(np.array, zip(*pts))
        a.errorbar(np.array(Ns) + dx, m, yerr=[m - lo, hi - m], color=COL[t], lw=2, marker="o", ms=6, mec="white", mew=1,
                   capsize=0, elinewidth=1.2, label=LAB[t])
    r3 = load([O / f"relevant3000_s{s}" for s in (0, 1, 2)], rename={"gt": "rel3000"})[("rel3000", "n")]
    m3 = ci(r3)[0]
    a.axhline(m3, color=COL["relevant"], lw=1.2, ls=(0, (4, 3)))
    a.text(245, m3 - 3.6, f"relevance, 3,000 queries ({m3:.1f})", color=INK2, fontsize=8)
    a.set(xlabel="labeled training queries", ylabel="test accuracy at $k=|N|$ (%)", xticks=Ns, ylim=(25, 90))
    a.set_title("(a) Label efficiency (learner 1)", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8, loc="lower right")

    rows = json.loads((ROOT / "paper/results/dose_response.json").read_text())["rows"]
    for k, col, lab, dx in (("n", "#257de0", "$k=|N|$", -0.06), ("3", "#6a4ce2", "$k=3$", 0), ("5", INK2, "$k=5$", 0.06)):
        r = [x for x in rows if x["retriever"] == "utility" and x["k"] == k]
        c = np.array([x["rnn"] for x in r]); m = np.array([x["diff"] for x in r])
        lo = np.array([x["lo"] for x in r]); hi = np.array([x["hi"] for x in r])
        b.errorbar(c + dx, m, yerr=[m - lo, hi - m], color=col, lw=2, marker="o", ms=6, mec="white", mew=1,
                   elinewidth=1.2, label=lab)
    b.axhline(0, color=INK2, lw=0.8)
    b.set(xlabel="relevant-but-not-needed memories in the pool", ylabel="utility − relevance (points)",
          xticks=[0, 1, 2, 3, 4])
    b.set_title("(b) Gain grows with unneeded relevant memories", loc="left", fontsize=10, color=INK)
    b.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    out = ROOT / "paper/figures/robustness"
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png  (relevance@3000 = {m3:.1f})")


if __name__ == "__main__":
    main()
