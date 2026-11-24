"""Pool evaluation results across seeds with cluster-bootstrap intervals.

    python scripts/aggregate.py runs/seed*/results_test/per_query.jsonl

Rows from all seeds are pooled and resampled by skill combination, so the interval
reflects both seed variation and the limited number of held-out combinations.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from icl_retrieval.metrics import bootstrap_ci
from icl_retrieval.tasks import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--metrics", nargs="+", default=["acc", "hit"])
p.add_argument("--out", default=None, help="optional JSON output path")
args = p.parse_args()

groups = defaultdict(list)
for path in args.files:
    for r in read_jsonl(path):
        groups[f"{r['retriever']}@k={r['k']}"].append(r)

result = {}
print(f"{len(args.files)} runs\n{'':>16}" + "".join(f"{m:>26}" for m in args.metrics))
for key, rows in groups.items():
    result[key] = {}
    line = f"{key:>16}"
    for m in args.metrics:
        mean, (lo, hi) = float(np.mean([r[m] for r in rows])), bootstrap_ci(rows, m)
        result[key][m] = {"mean": mean, "ci": [lo, hi]}
        line += f"{mean:>10.3f} [{lo:.3f}, {hi:.3f}]"
    print(line)
if args.out:
    open(args.out, "w").write(json.dumps(result, indent=2))
