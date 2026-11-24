"""H1: how well does each signal recover the memories a query needs?

Scores every candidate in the labeled pools with each signal and reports
  auroc_needed    P(a needed memory outscores a non-needed one)
  auroc_relevant  P(a relevant memory outscores an irrelevant one)
  hit             fraction of needed skills shown by the signal's top-k
Utility and single gain use the target, so they are labels, not deployable retrievers.
Needed vs relevant matters: parameter-free skills give relevant memories that carry
no new information, and a good utility signal should rank them low.
Run label_utility.py with --single_gain to include the single-memory baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from icl_retrieval import baselines
from icl_retrieval.learner import HFLearner
from icl_retrieval.metrics import auroc, skill_hit_rate, summarize, top_k
from icl_retrieval.retriever import cached_features
from icl_retrieval.tasks import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--split", default="retriever")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--k", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

run = Path(args.run)
data = Path(args.data_dir) / f"{args.split}.jsonl"
queries = read_jsonl(data)
labels = {r["id"]: r for r in read_jsonl(run / f"labels_{args.split}.jsonl")}
q_emb, m_emb = cached_features(run, data, "base", -1, args.model, None, lambda: HFLearner.load(args.model))
rng = np.random.default_rng(args.seed)

rows = []
for i, q in enumerate(queries):
    if q["id"] not in labels:
        continue
    lab = labels[q["id"]]
    signals = {"utility": lab["u"], "random": baselines.random_scores(q, rng),
               "bm25": baselines.bm25_scores(q), "similarity": baselines.similarity_scores(q_emb[i], m_emb[i])}
    if q["mode"] == "demo":
        signals["alignment"] = baselines.alignment_scores(q)
    if "gain" in lab:
        signals["single_gain"] = lab["gain"]
    needed = [m["needed"] for m in q["memories"]]
    relevant = [m["relevant"] for m in q["memories"]]
    for name, s in signals.items():
        rows.append({"signal": name, "n_skills": len(q["task"]), "n_needed": len(q["needed"]),
                     "auroc_needed": auroc(s, needed), "auroc_relevant": auroc(s, relevant),
                     "hit": skill_hit_rate(q, top_k(s, args.k)), "r2": lab["r2"], "combo": "+".join(sorted(q["task"]))})

names = sorted({r["signal"] for r in rows})
metrics = ["auroc_needed", "auroc_relevant", "hit"]
summary = {n: summarize([r for r in rows if r["signal"] == n], metrics, ["n_skills", "n_needed"]) for n in names}
(run / f"signal_recovery_{args.split}.json").write_text(json.dumps(summary, indent=2))

print(f"{len(rows) // len(names)} queries, mean R^2 of the utility fit "
      f"{np.mean([r['r2'] for r in rows if r['signal'] == 'utility']):.3f}")
groups = ["all", "n_needed=1", "n_needed=2", "n_needed=3"]
for metric in metrics:
    print(f"\n{metric}\n{'':>12}" + "".join(f"{g:>12}" for g in groups))
    for n in names:
        print(f"{n:>12}" + "".join(f"{summary[n].get(g, {}).get(metric, float('nan')):>12.3f}" for g in groups))
