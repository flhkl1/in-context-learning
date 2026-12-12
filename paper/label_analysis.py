"""What the saved utility labels can and cannot see (visible skill set; CPU only, no new forward passes).

Uses the 128 saved (mask, loss) pairs per labeled query of learner 1, archived in
experiments/2026-12-03_matched/learner0/labels/labels_{split}.jsonl.gz (the same file label_utility.py wrote to
runs/local/visible/labels_{split}.jsonl). The queries come from data/visible_steps/, which is not in git:
generate it with  python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0
1. Complements: do two needed skills lower the loss more together than the sum of each alone?
   Fit loss ~ b0 - sum_s g_s c_s - sum_{s<t} h_st c_s c_t, where c_s = 1 if any memory showing needed
   skill s is in the context. h > 0 would mean complements.
2. Substitutes: how many memories in the pool show each needed parameter, and how utility credit
   splits across those copies.
3. Coverage: fraction of queries whose selected memories show every needed skill, at k = |N| and 3:
   top-k by single-memory gain, top-k by subset utility, and greedy conditional selection (refit the
   utility model on the saved contexts that contain the memories already picked). Greedy reads each
   query's own answer loss, so it is a label-level upper bound, not a retriever. Exploratory
   (docs/analysis_plan_v2.md).

  python paper/label_analysis.py      # prints, writes paper/results/label_analysis.json
"""
import collections
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "experiments/2026-12-03_matched/learner0/labels"
DATA = ROOT / "data/visible_steps"
MAKE_DATA = "python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0"


def read_jsonl(path):
    if not path.exists():
        hint = f"Generate the queries first (CPU, a few seconds):\n  {MAKE_DATA}" if path.parent == DATA else \
            "The labels are archived in git; check out the full repository."
        raise SystemExit(f"missing {path.relative_to(ROOT)}. {hint}")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(split):
    qs = {q["id"]: q for q in read_jsonl(DATA / f"{split}.jsonl")}
    return [(qs[r["id"]], r) for r in read_jsonl(LABELS / f"labels_{split}.jsonl.gz")]


def masks(lab, n=16):
    return np.array([[(v >> i) & 1 for i in range(n)] for v in lab["masks"]], dtype=float)


def lstsq(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def top_k(s, k):
    return [int(i) for i in np.argsort(-np.asarray(s), kind="stable")[:k]]


def full_cover(q, sel):
    return set(q["needed"]) <= {s for i in sel for s in q["memories"][i]["skills"]}


def greedy(Z, y, k):
    sel, rows = [], np.ones(len(Z), bool)
    for _ in range(k):
        rest = [j for j in range(Z.shape[1]) if j not in sel]
        A = np.hstack([np.ones((rows.sum(), 1)), -Z[rows][:, rest]])
        u = lstsq(A, y[rows])[1:]
        j = rest[int(np.argmax(u))]
        sel.append(j)
        rows &= Z[:, j] == 1
    return sel


def complements(data):
    inter, main = [], []
    for q, l in data:
        need = q["needed"]
        if len(need) < 2:
            continue
        Z, y = masks(l), np.array(l["losses"])
        C = np.stack([(Z[:, [i for i, m in enumerate(q["memories"]) if s in m["skills"]]].sum(1) > 0)
                      .astype(float) for s in need], 1)
        pairs = list(itertools.combinations(range(len(need)), 2))
        X = np.hstack([np.ones((len(Z), 1)), -C, -np.stack([C[:, a] * C[:, b] for a, b in pairs], 1)])
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        coef = lstsq(X, y)
        g, h = coef[1:1 + len(need)], coef[1 + len(need):]
        inter += list(h)
        main += [(g[a] + g[b]) / 2 for a, b in pairs]
    inter, main = np.array(inter), np.array(main)
    se = inter.std(ddof=1) / np.sqrt(len(inter))
    return {"interaction_mean": float(inter.mean()), "ci": [float(inter.mean() - 1.96 * se), float(inter.mean() + 1.96 * se)],
            "main_effect_mean": float(main.mean()), "n_pairs": int(len(inter))}


def substitutes(data):
    copies = collections.Counter()
    credit = collections.defaultdict(list)
    for q, l in data:
        for s in q["needed"]:
            idx = [i for i, m in enumerate(q["memories"]) if s in m["skills"]]
            copies[len(idx)] += 1
            for i in idx:
                credit[len(idx)].append(l["u"][i])
    tot = sum(copies.values())
    return {"copies_per_needed_parameter": {str(c): n / tot for c, n in sorted(copies.items())},
            "share_with_more_than_one_copy": 1 - copies[1] / tot,
            "mean_utility_per_copy_by_copies": {str(c): float(np.mean(v)) for c, v in sorted(credit.items())}}


def coverage(data):
    out = {}
    for kname in ["n", "3"]:
        res = collections.defaultdict(list)
        for q, l in data:
            k = len(q["needed"]) if kname == "n" else 3
            Z, y = masks(l), np.array(l["losses"])
            for name, sel in [("single gain, top-k", top_k(l["gain"], k)),
                              ("subset utility, top-k", top_k(l["u"], k)),
                              ("subset utility, greedy", greedy(Z, y, k))]:
                res[name].append(full_cover(q, sel))
        out[f"k={kname}"] = {name: float(np.mean(v)) for name, v in res.items()}
    return out


def main():
    result = {}
    for split in ["retriever", "val"]:
        data = load(split)
        result[split] = {"n_queries": len(data), "complements": complements(data),
                         "substitutes": substitutes(data), "full_coverage": coverage(data)}
    print(json.dumps(result, indent=2))
    out = ROOT / "paper/results/label_analysis.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
