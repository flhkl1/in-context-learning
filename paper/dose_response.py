"""Gain over relevance against how many relevant-but-not-needed memories a test pool holds (exploratory, Dec 7).

CPU only, from the archived per-query files: utility - relevance (and single - relevance) per pool count, pooled
over retriever seeds then learners, 95% paired cluster bootstrap over skill combinations. Counts with < 30 queries
are dropped. Caveat: the count is not randomized; pools with more such memories are tasks with parameter-free skills.

  PYTHONPATH=src:paper python paper/dose_response.py     # prints, writes paper/results/dose_response.json
"""
import collections
import json

import numpy as np

from matched_table import TEST, boot
from pooled import ROOT, learners, pooled


def rnn(q):
    return sum(m["relevant"] and not m["needed"] for m in q["memories"])


def main():
    acc, _ = pooled(learners())
    count = collections.Counter(rnn(q) for q in TEST.values())
    out = {"pools": dict(sorted(count.items())), "rows": []}
    for k in ["n", "1", "2", "3", "4", "5"]:
        for name in ["utility", "single"]:
            if name not in acc.get(k, {}) or "relevant" not in acc[k]:
                continue
            a, r = acc[k][name], acc[k]["relevant"]
            for c in sorted(count):
                ids = [i for i in a if i in r and rnn(TEST[i]) == c]
                if len(ids) < 30:
                    continue
                m, lo, hi = boot({i: a[i] - r[i] for i in ids}, ids)
                row = {"k": k, "retriever": name, "rnn": c, "n": len(ids), "acc": 100 * np.mean([a[i] for i in ids]),
                       "relevant": 100 * np.mean([r[i] for i in ids]), "diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi}
                out["rows"].append(row)
                print(f"k={k:>2} {name:<8} {c} such memories  n={len(ids):4d}  {row['acc']:5.1f} vs {row['relevant']:5.1f}"
                      f"  {row['diff']:+5.1f} [{row['lo']:+5.1f}, {row['hi']:+5.1f}]")
    (ROOT / "paper/results/dose_response.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
