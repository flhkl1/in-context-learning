"""Robustness runs of Dec 7 (learner 1; ablations and exploratory). Reads runs/local/visible/overnight and the
archived matched results (experiments/2026-12-03_matched/learner0; overnight results archived in experiments/2026-12-07_overnight, retriever seeds 0-2 for comparability).
Accuracy per query is averaged over retriever seeds; contrasts use the paired cluster bootstrap over skill
combinations from paper/matched_table.py.

  PYTHONPATH=src:paper python paper/overnight_analysis.py    # prints, writes paper/results/overnight.json
"""
import collections
import json

import numpy as np

from matched_table import boot
from pooled import EXP, ROOT, read_jsonl

O = ROOT / "experiments/2026-12-07_overnight"
L1 = EXP / "learner0"


def load(paths, rename=None):
    """acc[(retriever, k)][qid] = mean over the given result folders (retriever seeds)."""
    raw = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in paths:
        f = p / "per_query.jsonl"
        rows = read_jsonl(f if f.exists() else p / "per_query.jsonl.gz")
        for r in rows:
            name = (rename or {}).get(r["retriever"], r["retriever"])
            raw[(name, r["k"])][r["id"]].append(r["acc"])
    return {key: {i: np.mean(v) for i, v in d.items()} for key, d in raw.items()}


def pct(d):
    return 100 * np.mean(list(d.values()))


def contrast(a, b):
    ids = sorted(set(a) & set(b))
    m, lo, hi = boot({i: a[i] - b[i] for i in ids}, ids)
    return {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi}


def fmt(c):
    return f"{c['diff']:+5.1f} [{c['lo']:+5.1f}, {c['hi']:+5.1f}]"


def main():
    out = {}
    base = load([L1 / f"results_k{k}_s{s}" for k in ("n", "3", "5") for s in (0, 1, 2)])

    print("1. Relevance trained on 3,000 queries (free labels) vs 600, and vs utility (seeds 0-2)")
    rel3000 = load([O / "relevant3000_s1", O / "relevant3000_s2", O / "relevant3000_s0"],
                   rename={"gt": "rel3000"})
    out["relevant3000"] = {}
    for k in ("n", "3", "5"):
        r3 = rel3000[("rel3000", k)]
        row = {"rel3000": pct(r3), "rel600": pct(base[("relevant", k)]), "utility": pct(base[("utility", k)]),
               "utility-rel3000": contrast(base[("utility", k)], r3)}
        out["relevant3000"][k] = row
        print(f"  k={k}: relevance@3000 {row['rel3000']:.1f}  relevance@600 {row['rel600']:.1f}  utility@600 "
              f"{row['utility']:.1f}   utility - relevance@3000 {fmt(row['utility-rel3000'])}")

    print("\n2. Label efficiency: accuracy by number of labeled training queries (mean of 3 seeds)")
    out["label_efficiency"] = {}
    for k in ("n", "3"):
        for t in ("utility", "single", "relevant"):
            accs = {}
            for n in (100, 200, 400):
                pre = "labeleff_utility" if t == "utility" else "labeleff"
                d = load([O / f"{pre}_n{n}_s{s}" for s in (0, 1, 2)])
                accs[n] = d[(t, k)]
            accs[600] = base[(t, k)]
            out["label_efficiency"][f"{t}@{k}"] = {n: pct(a) for n, a in accs.items()}
            out["label_efficiency"][f"{t}@{k}|data"] = accs
            print(f"  k={k} {t:<8} " + "  ".join(f"N={n}: {pct(a):5.1f}" for n, a in accs.items()))
        for n in (100, 200, 400, 600):
            for t in ("utility", "single"):
                c = contrast(out["label_efficiency"][f"{t}@{k}|data"][n], out["label_efficiency"][f"relevant@{k}|data"][n])
                out["label_efficiency"][f"{t}-relevant@{k}|N={n}"] = c
            c600 = contrast(out["label_efficiency"][f"single@{k}|data"][n], out["label_efficiency"][f"relevant@{k}|data"][600])
            out["label_efficiency"][f"single(N)-relevant(600)@{k}|N={n}"] = c600
            print(f"    N={n}: single - relevant (same N) {fmt(out['label_efficiency'][f'single-relevant@{k}|N={n}'])}"
                  f"   single(N) - relevant(600) {fmt(c600)}")
    for key in [k for k in out["label_efficiency"] if k.endswith("|data")]:
        del out["label_efficiency"][key]

    print("\n3. Transfer: learner-1 retrievers pick, another learner answers (k=|N|, seeds 0-2)")
    out["transfer"] = {}
    for L, folder in ((2, "learner2"), (3, "learner3")):
        tr = load([O / f"transfer_learner{L}/results_kn_s{s}" for s in (0, 1, 2)])
        own = load([EXP / folder / f"results_kn_s{s}" for s in (0, 1, 2)])
        row = {}
        for t in ("utility", "single", "relevant"):
            row[t] = {"transferred": pct(tr[(t, "n")]), "own": pct(own[(t, "n")])}
        row["utility-relevant transferred"] = contrast(tr[("utility", "n")], tr[("relevant", "n")])
        row["utility transferred-own"] = contrast(tr[("utility", "n")], own[("utility", "n")])
        out["transfer"][f"learner {L}"] = row
        print(f"  learner {L}: " + "  ".join(f"{t} {row[t]['transferred']:.1f} (own {row[t]['own']:.1f})"
                                           for t in ("utility", "single", "relevant"))
              + f"   utility - relevant {fmt(row['utility-relevant transferred'])}"
              + f"   utility transferred - own {fmt(row['utility transferred-own'])}")

    print("\n4. De-duplicated selection vs top-k (exploratory, seeds 0-2)")
    dd = load([O / f"dedup_s{s}" for s in (0, 1, 2)])
    out["dedup"] = {}
    for k in ("n", "3"):
        for t in ("utility", "single", "relevant"):
            c = contrast(dd[(f"{t}_dedup", k)], base[(t, k)])
            out["dedup"][f"{t}@{k}"] = {"dedup": pct(dd[(f"{t}_dedup", k)]), "topk": pct(base[(t, k)]), "diff": c}
            print(f"  k={k} {t:<8} top-k {pct(base[(t, k)]):5.1f}  dedup {pct(dd[(f'{t}_dedup', k)]):5.1f}  {fmt(c)}")
    (ROOT / "paper/results/overnight.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
