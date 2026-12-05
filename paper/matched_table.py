"""Main table for the matched retriever comparison (docs/analysis_plan_v2.md), pooled over learners.

Reads the archived per-query results in experiments/2026-12-03_matched/learner*/ (see paper/pooled.py).
Accuracy per query is averaged over each learner's retriever seeds, then over learners. Contrasts are the
pooled per-query difference, with a 95% paired cluster bootstrap over the 40 held-out skill combinations
(2,000 resamples), overall and split by whether the task has a parameter-free skill.

  python paper/matched_table.py      # prints the tables, writes paper/results/matched.json
"""
import collections
import json

import numpy as np

from icl_retrieval.tasks import is_parametric
from pooled import ROOT, learners, pooled, read_jsonl

TEST = {q["id"]: q for q in read_jsonl(ROOT / "data/visible_steps/test.jsonl")}
KS = ["n", "1", "2", "3", "4", "5"]
ORDER = ["utility", "single", "relevant", "needed", "skillrule", "similarity", "bm25", "random", "oracle",
         "best_subset", "none"]


def has_free(i):
    return any(not is_parametric(s) for s in TEST[i]["task"])


def boot(diff, ids, n=2000):
    cl = collections.defaultdict(list)
    for i in ids:
        cl["+".join(sorted(TEST[i]["task"]))].append(diff[i])
    keys = list(cl)
    rng = np.random.default_rng(0)
    stats = [np.mean(np.concatenate([cl[keys[j]] for j in rng.choice(len(keys), len(keys))])) for _ in range(n)]
    return float(np.mean([diff[i] for i in ids])), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    by_learner = learners()
    acc, count = pooled(by_learner)
    names = sorted({n for k in acc for n in acc[k]}, key=lambda n: ORDER.index(n) if n in ORDER else 99)
    ks = [k for k in KS if k in acc] + (["0"] if "0" in acc else [])
    result = {"learners": list(by_learner), "accuracy": {}, "per_learner": {}, "contrasts": {}}

    print(f"Accuracy (%), pooled over {len(by_learner)} learners: {', '.join(by_learner)}  [learners per cell]")
    print(f"{'retriever':>11} " + " ".join(f"{'k=' + k:>12}" for k in ks))
    for n in names:
        cells = []
        for k in ks:
            if n in acc.get(k, {}):
                m = 100 * np.mean(list(acc[k][n].values()))
                result["accuracy"][f"{n}@{k}"] = {"acc": m, "learners": count[(k, n)]}
                cells.append(f"{m:6.1f} [{count[(k, n)]}]")
            else:
                cells.append("")
        print(f"{n:>11} " + " ".join(f"{c:>12}" for c in cells))

    print("\nPer learner, k=|N|:")
    for name, a in by_learner.items():
        row = {n: 100 * np.mean(list(a["n"][n].values())) for n in names if "n" in a and n in a["n"]}
        result["per_learner"][name] = row
        print(f"  {name}: " + ", ".join(f"{n} {v:.1f}" for n, v in row.items()))

    print("\nContrasts (points), pooled; 95% paired cluster bootstrap over skill combinations")
    for k in ks:
        if "utility" not in acc.get(k, {}):
            continue
        u = acc[k]["utility"]
        for other in ["single", "relevant", "needed", "skillrule", "similarity", "oracle", "best_subset"]:
            if other not in acc[k]:
                continue
            o = acc[k][other]
            ids = sorted(set(u) & set(o))
            diff = {i: u[i] - o[i] for i in ids}
            for part, sub in [("all", ids), ("with param-free skill", [i for i in ids if has_free(i)]),
                              ("no param-free skill", [i for i in ids if not has_free(i)])]:
                m, lo, hi = boot(diff, sub)
                result["contrasts"][f"utility-{other}@{k}|{part}"] = {"diff": 100 * m, "lo": 100 * lo,
                                                                     "hi": 100 * hi, "n": len(sub)}
                print(f"  k={k:>2} utility − {other:<11} {part:<22} {100 * m:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]")
    out = ROOT / "paper/results/matched.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
