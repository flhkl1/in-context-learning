"""Duplicate-aware needed baseline (secondary, Dec 11): utility − needed_dedup on all 1,000 test queries, learner 1.

needed_dedup: equal mass per needed skill, split equally among the pool memories that show it
(train_retriever.py --target needed_dedup), retriever seeds 0-2, matched settings. Utility and the uniform needed
target use the same retriever seeds 0-2 from the matched runs. Per query, accuracy is averaged over seeds;
95% paired cluster bootstrap over skill combinations (2,000 resamples), overall and split by whether the task has
a parameter-free skill. Also reports coverage (`hit`: fraction of needed skills shown by the picks).

Reads experiments/2026-12-11_needed_dedup/results_k{K}_s{S}/per_query.jsonl.gz if archived, else
runs/local/visible/needed_dedup/...

  PYTHONPATH=src:paper python paper/needed_dedup_table.py     # writes paper/results/needed_dedup.json
"""
import collections
import json

import numpy as np

from matched_table import boot, has_free
from pooled import ROOT, read_jsonl

ARCHIVE = ROOT / "experiments/2026-12-11_needed_dedup"
LOCAL = ROOT / "runs/local/visible/needed_dedup"
MATCHED = ROOT / "experiments/2026-12-03_matched/learner0"
SEEDS = [0, 1, 2]


def load(k):
    """acc[name][qid], hit[name][qid]: means over the seeds that exist (needed_dedup seeds define the set)."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    hit = collections.defaultdict(lambda: collections.defaultdict(list))
    seeds = []
    for s in SEEDS:
        gz = ARCHIVE / f"results_k{k}_s{s}/per_query.jsonl.gz"
        f = gz if gz.exists() else LOCAL / f"results_k{k}_s{s}/per_query.jsonl"
        if not f.exists():
            continue
        seeds.append(s)
        rows = read_jsonl(f) + [r for r in read_jsonl(MATCHED / f"results_k{k}_s{s}/per_query.jsonl.gz")
                                if r["retriever"] in ("utility", "needed", "relevant", "single")]
        for r in rows:
            acc[r["retriever"]][r["id"]].append(r["acc"])
            hit[r["retriever"]][r["id"]].append(r["hit"])
    mean = lambda d: {n: {i: float(np.mean(v)) for i, v in x.items()} for n, x in d.items()}
    return mean(acc), mean(hit), seeds


def main():
    res = {"seeds": {}, "accuracy": {}, "coverage": {}, "contrasts": {}}
    for k in ["n", "3", "5"]:
        acc, hit, seeds = load(k)
        if not seeds:
            continue
        res["seeds"][k] = seeds
        ids = sorted(acc["needed_dedup"])
        print(f"k={k}: seeds {seeds}, {len(ids)} queries")
        for n in ["utility", "single", "needed", "needed_dedup", "relevant"]:
            m, lo, hi = boot(acc[n], ids)
            res["accuracy"][f"{n}@{k}"] = {"acc": 100 * m, "lo": 100 * lo, "hi": 100 * hi}
            res["coverage"][f"{n}@{k}"] = 100 * float(np.mean([hit[n][i] for i in ids]))
            print(f"  {n:>13} {100 * m:5.1f} [{100 * lo:5.1f}, {100 * hi:5.1f}]   coverage {res['coverage'][f'{n}@{k}']:5.1f}")
        for a, b in [("utility", "needed_dedup"), ("needed_dedup", "needed"), ("utility", "needed")]:
            diff = {i: acc[a][i] - acc[b][i] for i in ids}
            for part, sub in [("all", ids), ("with param-free skill", [i for i in ids if has_free(i)]),
                              ("no param-free skill", [i for i in ids if not has_free(i)])]:
                m, lo, hi = boot(diff, sub)
                res["contrasts"][f"{a}-{b}@{k}|{part}"] = {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi,
                                                          "n": len(sub)}
                print(f"  {a} − {b:<13} {part:<22} {100 * m:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]  n={len(sub)}")
    out = ROOT / "paper/results/needed_dedup.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
