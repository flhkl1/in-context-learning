"""Collect one run's headline numbers into {run}/collected.json and print it compactly.

    python paper/collect_run.py /content/drive/MyDrive/icl-retrieval-draft/runs/named_steps_seed0

Reads whatever exists (learner curve, sanity eval, feature gate, label stability, tau,
signal recovery, retriever gates, test / stress summaries) and skips the rest, so it
can run mid-pipeline.
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
out = {}


def load(p):
    p = run / p
    return json.loads(p.read_text()) if p.exists() else None


def r3(x):
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, list):
        return [r3(v) for v in x]
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    return x


c = load("learner/curve.json")
if c:
    out["learner_val_curve"] = [(v["step"], round(v["val_nll"], 3)) for v in c["val_curve"]]
    out["learner_train_nll_last100"] = round(sum(r["nll"] for r in c["curve"][-100:]) / 100, 3)

keep = ("acc", "acc_ci", "steps_acc", "hit", "sensitivity", "loss", "ceiling", "n")
for name in ("results_val_sanity", "results_test", "results_test_needed", "results_stress",
             "results_single_check"):
    s = load(f"{name}/summary.json")
    if s:
        out[name] = {key: {g: {m: v[m] for m in keep if m in v} for g, v in groups.items()}
                     for key, groups in s["summary"].items()}

for f in ("learner", "cross"):
    g = load(f"gate_{f}/retriever_needed_curve.json")
    if g:
        out[f"feature_gate_{f}"] = g["gate"]
for t in ("utility", "relevant", "needed"):
    g = load(f"retriever_{t}_curve.json")
    if g:
        out[f"retriever_{t}"] = g["gate"] | {"best_val_kl": min(e["val_kl"] for e in g["curve"])
                                             if g["curve"] and "val_kl" in g["curve"][0] else None}
for split in ("retriever", "val"):
    s = load(f"signal_recovery_{split}.json")
    if s:
        out[f"signal_recovery_{split}"] = {n: v.get("all") for n, v in s.items() if isinstance(v, dict)}
for txt in ("features.txt", "tau.txt", "label_stability.txt"):
    p = run / txt
    if p.exists():
        out[txt] = p.read_text().strip()

out = r3(out)
(run / "collected.json").write_text(json.dumps(out, indent=1))
print("COLLECTED_BEGIN")
print(json.dumps(out, separators=(",", ":")))
print("COLLECTED_END")
