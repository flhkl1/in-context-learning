"""Test accuracy of retrievers trained on full-NLL (A) vs answer-only-NLL (B) utility labels
(paper/loss_variant_retriever.sh), learner 1, k=|N|, all 1,000 test queries. The main utility retriever
(saved labels, shuffled memory order) is shown for reference. Per-query accuracy is averaged over retriever
seeds; B - A is a paired 95% cluster bootstrap over skill combinations (2,000 resamples). Also how often each
retriever selects the step memory of a needed skill, split by whether that skill is the task's last step,
and accuracy by which steps need a memory (needs data/visible_steps/test.jsonl from scripts/make_data.py).

  python paper/loss_variant_retriever.py                   # reads the archive experiments/2026-12-04_loss_variants/
  python paper/loss_variant_retriever.py runs/loss_variant_A runs/loss_variant_B   # after a rerun
Writes paper/results/loss_variant_retriever.json.
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/2026-12-04_loss_variants"
dir_a, dir_b = map(Path, sys.argv[1:3]) if len(sys.argv) > 2 else (EXP / "retriever_A", EXP / "retriever_B")
MAIN = ROOT / "experiments/2026-12-03_matched/learner0"


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


TEST = {q["id"]: q for q in read(ROOT / "data/visible_steps/test.jsonl")}


def per_query(folders, retriever="utility"):
    """{id: mean accuracy over the seeds}, {id: combo}, per-seed accuracies."""
    acc, combo, seeds = collections.defaultdict(list), {}, []
    for d in folders:
        f = next(iter(sorted(d.glob("per_query.jsonl*"))))
        rows = [r for r in read(f) if r["retriever"] == retriever and r["k"] == "n"]
        seeds.append(float(np.mean([r["acc"] for r in rows])))
        for r in rows:
            acc[r["id"]].append(r["acc"])
            combo[r["id"]] = r["combo"]
    return {i: float(np.mean(v)) for i, v in acc.items()}, combo, seeds


def step_coverage(folders, retriever="utility"):
    """% of (query, seed) where the needed skill's step memory is selected: [last step, earlier steps]."""
    last, early = [], []
    for d in folders:
        f = next(iter(sorted(d.glob("per_query.jsonl*"))))
        for r in read(f):
            if r["retriever"] != retriever or r["k"] != "n":
                continue
            q = TEST[r["id"]]
            step = {m["skills"][0]: j for j, m in enumerate(q["memories"]) if m["kind"] == "step"}
            for s in q["needed"]:
                if s in step:
                    (last if s == q["task"][-1] else early).append(step[s] in r["selected"])
    return [100 * float(np.mean(last)), 100 * float(np.mean(early))]


def boot(diff, combo, n=2000, seed=0):
    groups = collections.defaultdict(list)
    for i, d in diff.items():
        groups[combo[i]].append(d)
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(n, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


out = {}
runs = {"A full NLL": sorted(dir_a.glob("results_kn_s*")),
        "B answer-only NLL": sorted(dir_b.glob("results_kn_s*")),
        "main utility retriever (saved labels, shuffled order)": sorted(MAIN.glob("results_kn_s*"))}
pq = {}
print("| retriever trained on | test accuracy, k=\\|N\\| | seeds | step memory selected: last step | earlier steps |")
print("|---|---|---|---|---|")
for name, folders in runs.items():
    if not folders:
        continue
    acc, combo, seeds = per_query(folders)
    pq[name] = acc
    last, early = step_coverage(folders)
    out[name] = {"acc": 100 * float(np.mean(list(acc.values()))), "seeds": [100 * s for s in seeds],
                 "n_queries": len(acc), "selects_last_step_memory": last, "selects_earlier_step_memory": early}
    print(f"| {name} | {out[name]['acc']:.1f}% | {', '.join(f'{s:.1f}' for s in out[name]['seeds'])} "
          f"| {last:.1f}% | {early:.1f}% |")
a, b = pq.get("A full NLL"), pq.get("B answer-only NLL")
if a and b:
    ids = sorted(set(a) & set(b))
    diff = {i: 100 * (b[i] - a[i]) for i in ids}
    out["B - A"] = {"diff": float(np.mean(list(diff.values()))), "ci": boot(diff, combo), "n_queries": len(ids)}
    print(f"\nB - A: {out['B - A']['diff']:+.1f} points, 95% paired cluster bootstrap "
          f"[{out['B - A']['ci'][0]:+.1f}, {out['B - A']['ci'][1]:+.1f}], {len(ids)} test queries")
GROUPS = ["only the last step", "only earlier steps", "both"]


def group(q):
    need, last = set(q["needed"]), q["task"][-1]
    return GROUPS[0] if need == {last} else GROUPS[1] if last not in need else GROUPS[2]


print("\n| steps that need a memory | test queries | " + " | ".join(pq) + " |")
print("|---|---|" + "---|" * len(pq))
out["accuracy_by_steps_needing_a_memory"] = {}
for g in GROUPS:
    ids = [i for i in TEST if group(TEST[i]) == g]
    accs = {name: 100 * float(np.mean([acc[i] for i in ids])) for name, acc in pq.items()}
    out["accuracy_by_steps_needing_a_memory"][g] = {"n_queries": len(ids), **accs}
    print(f"| {g} | {len(ids)} | " + " | ".join(f"{a:.1f}%" for a in accs.values()) + " |")
ref = json.loads((ROOT / "paper/results/matched.json").read_text())["per_learner"]["learner 1"]
out["learner 1 reference"] = {r: ref[r] for r in ["relevant", "needed", "random"]}
print("\nFor scale, learner 1 at k=|N| (paper/results/matched.json): "
      + ", ".join(f"{r} {ref[r]:.1f}%" for r in ["relevant", "needed", "random"]))
path = ROOT / "paper/results/loss_variant_retriever.json"
path.write_text(json.dumps(out, indent=2))
print(f"wrote {path}")
