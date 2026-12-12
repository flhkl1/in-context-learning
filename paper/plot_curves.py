"""Training and validation curves behind the main results (learners 1-3 and their matched retrievers).

(a) Learner training NLL (mean over a 50-step window) and validation NLL on random contexts, per learner.
(b) Validation NLL with no memories and with the needed step memories, mean over learners: the learner
    learns to use memories.
(c) Retriever KL on training (dashed) and validation (solid) queries, per target, mean over learners and
    retriever seeds. Targets have different entropies, so compare curves within a target only.

  python paper/plot_curves.py      # writes paper/figures/curves.{pdf,png}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/2026-12-03_matched"
LEARNERS = [("learner 1", ROOT / "models/visible_learner_seed0/curve.json", "#257de0"),
            ("learner 2", ROOT / "models/visible_learner_seed2/curve.json", "#f47230"),
            ("learner 3", ROOT / "models/visible_learner_seed3/curve.json", "#00b894")]
TARGETS = [("utility", "utility", "#257de0"), ("single", "single gain", "#f47230"),
           ("relevant", "relevance", "#00b894"), ("needed", "needed", "#6a4ce2")]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def smooth(y, w=50):
    return np.convolve(y, np.ones(w) / w, mode="valid")


def main():
    # The paper prints this figure at the full text width (5.5 in). Drawing it at 7.6 in with 12-13 pt text
    # keeps every label at about 9 pt or more once scaled down (scripts check: PDF width / 5.5 in).
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12.5, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.5})
    vals = []
    for name, path, color in LEARNERS:
        d = json.loads(path.read_text())
        nll = np.array([r["nll"] for r in d["curve"]])
        a.plot(np.arange(len(smooth(nll))) + 50, smooth(nll), color=color, lw=1.2, alpha=0.8)
        v = d["val_curve"]
        a.plot([r["step"] for r in v], [r["val_nll"] for r in v], color=color, lw=0, marker="o", ms=5,
               mec="white", mew=1, label=name)
        vals.append(v)
    a.set_yscale("log")
    a.set(xlabel="training step", ylabel="NLL (nats / token)")
    a.set_title("(a) Learner", loc="left", fontsize=13, color=INK)
    a.plot([], [], color=INK2, lw=1.2, label="training (50-step mean)")
    a.plot([], [], color=INK2, lw=0, marker="o", ms=5, label="validation")
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.3, -0.22), ncol=2, handlelength=1.2,
             columnspacing=0.8, handletextpad=0.4)

    steps = [r["step"] for r in vals[0]]
    for key, label, color in [("val_nll_none", "no memories", INK2), ("val_nll_oracle", "needed memories", "#257de0")]:
        m = np.mean([[r[key] for r in v] for v in vals], axis=0)
        b.plot(steps, m, color=color, lw=2, marker="o", ms=5, mec="white", mew=1, label=label)
    b.set_yscale("log")
    b.set(xlabel="training step", ylabel="NLL (nats / token)")
    b.set_title("(b) Validation", loc="left", fontsize=13, color=INK)
    # Direct labels instead of a legend: there is no free corner in this panel.
    b.text(steps[-1], 0.26, "no memories", ha="right", va="bottom", color=INK)
    b.text(steps[0], 0.004, "needed\nmemories", ha="left", va="center", color=INK)

    for target, label, color in TARGETS:
        curves = [json.loads(f.read_text())["curve"] for f in sorted(EXP.glob(f"learner*/retriever_{target}_s*_curve.json"))]
        tr = np.mean([[r["train_kl"] for r in cv] for cv in curves], axis=0)
        va = np.mean([[r["val_kl"] for r in cv] for cv in curves], axis=0)
        ep = np.arange(1, len(tr) + 1)
        c.plot(ep, tr, color=color, lw=1.2, ls=(0, (3, 2)))
        c.plot(ep, va, color=color, lw=2, label=label)
    c.set_yscale("log")
    c.set(xlabel="epoch", ylabel="KL to target")
    c.set_title("(c) Retrievers", loc="left", fontsize=13, color=INK)
    c.plot([], [], color=INK2, lw=1.2, ls=(0, (3, 2)), label="training")
    c.plot([], [], color=INK2, lw=2, label="validation")
    c.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.15, -0.22), ncol=2, handlelength=1.2,
             columnspacing=0.8, handletextpad=0.4)
    a.set_xticks([0, 1000, 2000]); b.set_xticks([0, 1000, 2000]); c.set_xticks([0, 50, 100])
    for ax in (a, b, c):
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    out = ROOT / "paper/figures/curves"
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
