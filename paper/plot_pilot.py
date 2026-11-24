"""Figure and numbers for the base-learner pilot (paper Section 5.4).

    python paper/plot_pilot.py RUN_DIR DATA_DIR

Reads what the pipeline scripts wrote into RUN_DIR (labels_*.jsonl, signal_recovery_*.json,
retriever_*_curve.json, results_test/) and writes paper/results/pilot.json and
paper/figures/pilot.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))
from icl_retrieval.metrics import auroc, bootstrap_ci  # noqa: E402
from icl_retrieval.tasks import combo, read_jsonl  # noqa: E402

run, data = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
out = {}

# ---- labels: fit quality and how utility relates to ground truth
rows = []
for split in ("retriever", "val"):
    path = run / f"labels_{split}.jsonl"
    if not path.exists():
        continue
    qs = {q["id"]: q for q in read_jsonl(data / f"{split}.jsonl")}
    for lab in read_jsonl(path):
        q = qs[lab["id"]]
        u = np.array(lab["u"])
        needed = np.array([m["needed"] for m in q["memories"]])
        step_needed = np.array([m["needed"] and m["kind"] == "step" for m in q["memories"]])
        L = np.array(lab["losses"])
        rows.append({"split": split, "combo": combo(q), "r2": lab["r2"],
                     "u_needed": u[needed].mean(), "u_other": u[~needed].mean(),
                     "u_step_needed": u[step_needed].mean() if step_needed.any() else np.nan,
                     "top_is_needed": float(needed[int(np.argmax(u))]),
                     "auroc_needed": auroc(u, needed),
                     "loss_mean": L.mean(), "loss_sd": L.std(), "b0": lab["b0"]})
out["labels"] = {
    "n": len(rows),
    **{k: float(np.nanmean([r[k] for r in rows]))
       for k in ["r2", "u_needed", "u_other", "u_step_needed", "top_is_needed", "auroc_needed",
                 "loss_mean", "loss_sd", "b0"]},
    "auroc_needed_ci": bootstrap_ci(rows, "auroc_needed"),
    "top_is_needed_ci": bootstrap_ci(rows, "top_is_needed"),
    "base_rate_needed": None,
}

# ---- H1 signal recovery
sig = {}
for split in ("retriever", "val"):
    p = run / f"signal_recovery_{split}.json"
    if p.exists():
        sig[split] = json.loads(p.read_text())
out["signal_recovery"] = {s: {n: {"auroc_needed": v["all"]["auroc_needed"], "auroc_needed_ci": v["all"]["auroc_needed_ci"],
                                  "auroc_relevant": v["all"]["auroc_relevant"], "hit": v["all"]["hit"],
                                  "n": v["all"]["n"]} for n, v in d.items()} for s, d in sig.items()}

# ---- retriever curves and gate
curves = {}
for t, f in (("needed", "retriever_needed_curve.json"), ("relevant", "retriever_relevant_curve.json"),
             ("utility", "retriever_utility_curve.json"), ("utility_tau0.01", "tau/retriever_utility_tau0.01_curve.json"),
             ("utility_tau0.03", "tau/retriever_utility_tau0.03_curve.json"),
             ("utility_tau0.003", "tau/retriever_utility_tau0.003_curve.json")):
    p = run / f
    if p.exists():
        curves[t] = json.loads(p.read_text())
out["gate"] = {t: c["gate"] for t, c in curves.items()}
out["best_val_kl"] = {t: min(e["val_kl"] for e in c["curve"]) for t, c in curves.items()}

# ---- test evaluation
RENAME = {"learned": "utility", "gt": "relevant"}
EXTRA = {"learned": "utility_tau0.01", "gt": "needed"}
p = run / "results_test" / "summary.json"
if p.exists():
    summ = json.loads(p.read_text())["summary"]
    per = read_jsonl(run / "results_test" / "per_query.jsonl")
    for r in per:
        r["retriever"] = RENAME.get(r["retriever"], r["retriever"])
    extra = run / "results_test_extra" / "per_query.jsonl"
    if extra.exists():
        for r in read_jsonl(extra):
            r["retriever"] = EXTRA[r["retriever"]]
            per.append(r)
    out["test"] = {}
    for name, kk in dict.fromkeys((r["retriever"], r["k"]) for r in per):
        rs = [r for r in per if r["retriever"] == name and r["k"] == kk]
        out["test"][f"{name}@k={kk}"] = {m: float(np.mean([r[m] for r in rs])) for m in ("acc", "loss", "sensitivity", "hit", "ceiling")} | {
            "n": len(rs), "sensitivity_ci": bootstrap_ci(rs, "sensitivity"), "hit_ci": bootstrap_ci(rs, "hit")}
(ROOT / "results" / "pilot.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))

# ---- figure: (a) H1 AUROC, (b) retriever validation KL curves, (c) test sensitivity
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [0.9, 1, 1.4]})
ax = axes[0]
split = "retriever" if "retriever" in sig else next(iter(sig), None)
if split:
    names = [n for n in ["utility", "single_gain", "similarity", "bm25", "random"] if n in sig[split]]
    m = [sig[split][n]["all"]["auroc_needed"] for n in names]
    ci = [sig[split][n]["all"]["auroc_needed_ci"] for n in names]
    ax.bar(range(len(names)), m, yerr=[[a - c[0] for a, c in zip(m, ci)], [c[1] - a for a, c in zip(m, ci)]],
           color=["#2a6fbb", "#3a9e5f", "#8e5bb5", "#d9822b", "#9a9a9a"][:len(names)], capsize=2,
           error_kw={"lw": 0.7})
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names], rotation=35, ha="right")
    ax.set_ylabel("AUROC, needed vs. not")
    ax.set_ylim(0.3, 1.0)
    ax.set_title("(a) H1 signals, base learner", fontsize=8)
ax = axes[1]
colors = {"utility": "#9cc3ea", "utility_tau0.01": "#2a6fbb", "relevant": "#d9822b", "needed": "#3a9e5f"}
for t, c in curves.items():
    if t not in colors:
        continue
    ep = [e["epoch"] for e in c["curve"]]
    ax.plot(ep, [e["train_kl"] for e in c["curve"]], color=colors[t], lw=0.8, ls="--")
    ax.plot(ep, [e["val_kl"] for e in c["curve"]], color=colors[t], lw=1.2,
            label={"utility": "utility, tau=0.1", "utility_tau0.01": "utility, tau=0.01"}.get(t, t))
ax.set_xlabel("epoch")
ax.set_ylabel("KL (solid: val, dashed: train)")
ax.set_yscale("log")
ax.legend(frameon=False, fontsize=6.5)
ax.set_title("(b) retriever training", fontsize=8)
ax = axes[2]
if "test" in out:
    order = ["none", "random", "bm25", "similarity", "utility", "utility_tau0.01", "relevant", "needed", "oracle"]
    keys = [f"{n}@k=3" if n != "none" else "none@k=0" for n in order if (f"{n}@k=3" in out["test"] or n == "none")]
    m = [out["test"][k]["sensitivity"] for k in keys]
    ci = [out["test"][k]["sensitivity_ci"] for k in keys]
    ax.bar(range(len(keys)), m, yerr=[[a - c[0] for a, c in zip(m, ci)], [c[1] - a for a, c in zip(m, ci)]],
           color="#2a6fbb", capsize=2, error_kw={"lw": 0.7})
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(keys)), [k.split("@")[0].replace("utility_tau0.01", "utility (tau .01)") for k in keys],
                  rotation=40, ha="right")
    ax.set_ylabel(r"$L(\emptyset)-L(S)$, nats/token")
    ax.set_title("(c) test, k = 3", fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "pilot.pdf")
