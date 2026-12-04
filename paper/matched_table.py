"""Main table for the matched retriever comparison (docs/analysis_plan_v2.md).

Reads runs/local/visible/matched/results_k{K}_s{SEED}/per_query.jsonl and the sanity lines in
runs/local/visible/results_test_full. For each retriever and k: accuracy averaged over retriever seeds,
the seed range, coverage (fraction of needed skills shown) and duplicate rate (a needed parameter
shown twice). Contrasts: seed-averaged per-query difference, 95% paired cluster bootstrap over skill
combinations (2,000 resamples), overall and split by whether the task has a parameter-free skill.

  python paper/matched_table.py            # prints the table, writes paper/results/matched.json
"""
import collections
import json
from pathlib import Path

import numpy as np

from icl_retrieval.tasks import is_parametric, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs/local/visible"
TEST = {q["id"]: q for q in read_jsonl(ROOT / "data/visible_steps/test.jsonl")}
TRAINED = ["utility", "single", "relevant", "needed"]
SANITY = {"none": "none", "random": "random", "bm25": "BM25", "similarity": "similarity", "oracle": "oracle"}


def combo(q):
    return "+".join(sorted(q["task"]))


def has_free(q):
    return any(not is_parametric(s) for s in q["task"])


def duplicate(q, sel):
    """True if two selected memories show the same needed skill."""
    seen = collections.Counter(s for i in sel for s in q["memories"][i]["skills"] if s in q["needed"])
    return any(c > 1 for c in seen.values())


def load():
    """acc[(retriever, k)][seed][qid] = row"""
    out = collections.defaultdict(dict)
    for f in sorted((RUN / "matched").glob("results_k*_s[0-9]*/per_query.jsonl")):
        seed = int(f.parent.name.rsplit("_s", 1)[1])
        for r in read_jsonl(f):
            out[(r["retriever"], r["k"])].setdefault(seed, {})[r["id"]] = r
    full = RUN / "results_test_full/per_query.jsonl"
    if full.exists():
        for r in read_jsonl(full):
            if r["retriever"] in SANITY:
                out[(r["retriever"], r["k"])].setdefault(0, {})[r["id"]] = r
    for f in sorted((RUN / "matched").glob("results_k*_sanity/per_query.jsonl")):
        for r in read_jsonl(f):
            out[(r["retriever"], r["k"])].setdefault(0, {})[r["id"]] = r
    return out


def seed_mean(runs, key="acc"):
    ids = set.intersection(*(set(v) for v in runs.values()))
    return {i: np.mean([runs[s][i][key] for s in runs]) for i in ids}


def boot(diff, ids, n=2000):
    cl = collections.defaultdict(list)
    for i in ids:
        cl[combo(TEST[i])].append(diff[i])
    keys = list(cl)
    rng = np.random.default_rng(0)
    stats = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        stats.append(np.mean(np.concatenate([cl[keys[j]] for j in pick])))
    return float(np.mean([diff[i] for i in ids])), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    data = load()
    result = {"rows": {}, "contrasts": {}}
    print(f"{'retriever':>12} {'k':>2} {'seeds':>5} {'acc':>6} {'range':>13} {'cover':>6} {'dup':>5}")
    for (name, k), runs in sorted(data.items(), key=lambda x: (x[0][1], x[0][0])):
        accs = [np.mean([r["acc"] for r in v.values()]) for v in runs.values()]
        rows = [r for v in runs.values() for r in v.values()]
        cover = np.mean([r["hit"] for r in rows])
        dup = np.mean([duplicate(TEST[r["id"]], r["selected"]) for r in rows])
        result["rows"][f"{name}@{k}"] = {"acc": float(np.mean(accs)), "min": float(min(accs)),
                                        "max": float(max(accs)), "seeds": len(runs),
                                        "coverage": float(cover), "duplicate_rate": float(dup)}
        print(f"{name:>12} {k:>2} {len(runs):>5} {np.mean(accs)*100:6.1f} "
              f"[{min(accs)*100:5.1f},{max(accs)*100:5.1f}] {cover:6.3f} {dup:5.3f}")
    print()
    for k in ["n", "1", "2", "3", "4", "5"]:
        if ("utility", k) not in data:
            continue
        u = seed_mean(data[("utility", k)])
        for other in ["single", "relevant", "needed", "skillrule", "similarity"]:
            if (other, k) not in data:
                continue
            o = seed_mean(data[(other, k)])
            ids = sorted(set(u) & set(o))
            diff = {i: u[i] - o[i] for i in ids}
            for part, sub in [("all", ids), ("with parameter-free skill", [i for i in ids if has_free(TEST[i])]),
                              ("no parameter-free skill", [i for i in ids if not has_free(TEST[i])])]:
                m, lo, hi = boot(diff, sub)
                result["contrasts"][f"utility-{other}@{k}|{part}"] = {"diff": m, "lo": lo, "hi": hi, "n": len(sub)}
                print(f"k={k:>2} utility - {other:<10} {part:<26} {m*100:+6.1f} [{lo*100:+6.1f}, {hi*100:+6.1f}]  n={len(sub)}")
    out = ROOT / "paper/results/matched.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
