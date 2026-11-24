"""Are utility labels stable? Compare two labelings of the same queries made with
different seeds (label_utility.py --seed 1 --name labels_seed1 --limit 50).

Reports the mean per-query Spearman correlation of u and the mean R^2 of the fits.
Low correlation means R is too small for this learner.
"""
import argparse

import numpy as np

from icl_retrieval.tasks import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("a")
p.add_argument("b")
args = p.parse_args()


def ranks(x):
    return np.argsort(np.argsort(x))


a = {r["id"]: r for r in read_jsonl(args.a)}
b = {r["id"]: r for r in read_jsonl(args.b)}
common = sorted(a.keys() & b.keys())
rho = [np.corrcoef(ranks(a[i]["u"]), ranks(b[i]["u"]))[0, 1] for i in common]
r2 = [a[i]["r2"] for i in common] + [b[i]["r2"] for i in common]
print(f"{len(common)} queries  mean Spearman {np.mean(rho):.3f}  "
      f"(10th pct {np.percentile(rho, 10):.3f})  mean R^2 {np.mean(r2):.3f}")
