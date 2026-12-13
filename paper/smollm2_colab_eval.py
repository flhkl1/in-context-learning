"""Self-contained version of paper/smollm2_table.py, to run on the machine that ran the SmolLM2 pipeline
(paper/colab_seed.sh), where the per-query results are; it imports nothing from the repository.

Reads RUN/matched/results_*/per_query.jsonl (uncompressed, as evaluate.py writes them) and DATA/test.jsonl,
averages accuracy per query over retriever seeds, and prints accuracy per retriever and the registered
contrasts with 95% cluster-bootstrap intervals over the test skill combinations (same procedure and seed as
paper/matched_table.boot). Also writes a gzipped compact copy of the per-query rows (id, retriever, k, acc,
hit, selected) to OUT for archiving.

  python smollm2_colab_eval.py RUN DATA OUT_JSON_GZ
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

PARAMETRIC = {"append", "prepend", "vowel_to", "insert_mid", "repeat_first", "repeat_last", "wrap"}
CONTRASTS = [("utility", "relevant"), ("utility", "needed"), ("utility", "single"), ("single", "relevant"),
             ("single", "needed"), ("utility", "similarity")]


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def boot(diff, ids, test, n=2000):
    cl = collections.defaultdict(list)
    for i in ids:
        cl["+".join(sorted(test[i]["task"]))].append(diff[i])
    keys = list(cl)
    rng = np.random.default_rng(0)
    stats = [np.mean(np.concatenate([cl[keys[j]] for j in rng.choice(len(keys), len(keys))])) for _ in range(n)]
    return float(np.mean([diff[i] for i in ids])), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main(run, data, out):
    test = {q["id"]: q for q in read(Path(data) / "test.jsonl")}
    raw = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    compact = []
    for f in sorted(Path(run).glob("matched/results_*/per_query.jsonl")):
        for r in read(f):
            raw[r["k"]][r["retriever"]][r["id"]].append(r["acc"])
            compact.append([f.parent.name] + [r.get(k) for k in ("id", "retriever", "k", "acc", "hit", "selected")])
    with gzip.open(out, "wt") as g:
        json.dump(compact, g, separators=(",", ":"))
    acc = {k: {n: {i: float(np.mean(v)) for i, v in d.items()} for n, d in byk.items()} for k, byk in raw.items()}
    res = {"accuracy": {}, "contrasts": []}
    for k in sorted(acc, key=lambda x: (x != "n", x)):
        res["accuracy"][k] = {n: 100 * float(np.mean(list(v.values()))) for n, v in sorted(acc[k].items())}
        print(f"k={k}: " + "  ".join(f"{n} {a:.1f}" for n, a in res["accuracy"][k].items()))
        for a, b in CONTRASTS:
            if a in acc[k] and b in acc[k]:
                ids = sorted(set(acc[k][a]) & set(acc[k][b]))
                diff = {i: 100 * (acc[k][a][i] - acc[k][b][i]) for i in ids}
                m, lo, hi = boot(diff, ids, test)
                row = {"k": k, "a": a, "b": b, "diff": m, "lo": lo, "hi": hi, "n": len(ids)}
                if (a, b) in (("utility", "relevant"), ("utility", "needed")):
                    for name, sel in (("with_free", True), ("without_free", False)):
                        sub = [i for i in ids if any(s not in PARAMETRIC for s in test[i]["task"]) == sel]
                        row[name] = dict(zip(("diff", "lo", "hi"), boot(diff, sub, test)), n=len(sub))
                        print(f"     {name}: {row[name]['diff']:+.1f} [{row[name]['lo']:+.1f}, {row[name]['hi']:+.1f}] n={len(sub)}")
                res["contrasts"].append(row)
                print(f"   {a} - {b}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("JSON " + json.dumps(res, separators=(",", ":")))


if __name__ == "__main__":
    main(*sys.argv[1:4])
