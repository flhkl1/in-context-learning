"""H1: how well does each signal recover the skills a task needs?

Scores every candidate in the labeled pools with each signal and reports
  auroc  P(a relevant memory outscores an irrelevant one)
  hit    fraction of the task's skills covered by the signal's top-k
Utility and single gain use the target, so they are labels, not deployable retrievers.
Run label_utility.py with --single_gain to include the single-memory baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from icl_retrieval import baselines
from icl_retrieval.metrics import auroc, skill_hit_rate, summarize, top_k
from icl_retrieval.tasks import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--split", default="retriever")
p.add_argument("--k", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

run = Path(args.run)
queries = read_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")
labels = {r["id"]: r for r in read_jsonl(run / f"labels_{args.split}.jsonl")}
emb_path = run / f"emb_{args.split}.pt"
q_emb, m_emb = torch.load(emb_path) if emb_path.exists() else (None, None)
rng = np.random.default_rng(args.seed)

rows = []
for i, q in enumerate(queries):
    if q["id"] not in labels:
        continue
    lab = labels[q["id"]]
    signals = {"utility": lab["u"], "random": baselines.random_scores(q, rng),
               "bm25": baselines.bm25_scores(q), "alignment": baselines.alignment_scores(q)}
    if "gain" in lab:
        signals["single_gain"] = lab["gain"]
    if q_emb is not None:
        signals["similarity"] = baselines.similarity_scores(q_emb[i], m_emb[i])
    relevant = [m["relevant"] for m in q["memories"]]
    for name, s in signals.items():
        rows.append({"signal": name, "sim": q["sim"], "n_skills": len(q["task"]),
                     "auroc": auroc(s, relevant), "hit": skill_hit_rate(q, top_k(s, args.k)),
                     "r2": lab["r2"]})

names = sorted({r["signal"] for r in rows})
summary = {n: summarize([r for r in rows if r["signal"] == n], ["auroc", "hit"], ["sim", "n_skills"])
           for n in names}
(run / f"signal_recovery_{args.split}.json").write_text(json.dumps(summary, indent=2))

r2 = np.mean([r["r2"] for r in rows if r["signal"] == "utility"])
print(f"{len(rows) // len(names)} queries, mean R^2 of the utility fit {r2:.3f}")
groups = ["all", "n_skills=2", "n_skills=3", "sim=high", "sim=low"]
for metric in ["auroc", "hit"]:
    print(f"\n{metric}\n{'':>12}" + "".join(f"{g:>12}" for g in groups))
    for n in names:
        print(f"{n:>12}" + "".join(f"{summary[n][g][metric]:>12.3f}" for g in groups))
