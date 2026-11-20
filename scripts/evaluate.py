"""Compare retrievers on held-out skill combinations (H2, H3, H4).

Each retriever picks the top-k memories from each query's pool; the learner then
answers. "none" gives the learner only the query's own demonstration (H4).
For H3, run this on a run whose learner was trained with --adherence 0.

Use --split val for tuning and keep test for final results.
Writes {out}/per_query.jsonl and {out}/summary.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from icl_retrieval import baselines
from icl_retrieval.learner import HFLearner
from icl_retrieval.metrics import skill_hit_rate, summarize, top_k
from icl_retrieval.retriever import embed_queries, load_retriever
from icl_retrieval.tasks import build_prompt, read_jsonl, spaced, target_text, write_jsonl

ALL = ["none", "random", "bm25", "similarity", "alignment", "oracle", "learned"]

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--split", default="test", choices=["val", "test"])
p.add_argument("--retrievers", nargs="+", default=None, choices=ALL,
               help="default: all ('learned' only if a checkpoint exists)")
p.add_argument("--retriever", default=None, help="checkpoint; default: {run}/retriever.pt")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", default=None, help="default: {run}/learner; pass 'none' for the base model")
p.add_argument("--k", type=int, default=5)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None, help="default: {run}/results (test) or {run}/results_val")
args = p.parse_args()

run = Path(args.run)
out = Path(args.out or run / ("results" if args.split == "test" else f"results_{args.split}"))
ckpt = Path(args.retriever or run / "retriever.pt")
names = args.retrievers or [n for n in ALL if n != "learned" or ckpt.exists()]

adapter = None if args.adapter == "none" else (args.adapter or str(run / "learner"))
learner = HFLearner.load(args.model, adapter=adapter, batch_size=args.batch_size)
queries = read_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")

if {"similarity", "learned"} & set(names):
    emb_path = run / f"emb_{args.split}.pt"
    if not emb_path.exists():
        torch.save(embed_queries(learner, queries), emb_path)
    q_emb, m_emb = (e[:args.limit] for e in torch.load(emb_path))
queries = queries[:args.limit]

rng = np.random.default_rng(args.seed)
scorers = {
    "random": lambda: [baselines.random_scores(q, rng) for q in queries],
    "bm25": lambda: [baselines.bm25_scores(q) for q in queries],
    "similarity": lambda: [baselines.similarity_scores(q_emb[i], m_emb[i]) for i in range(len(queries))],
    "alignment": lambda: [baselines.alignment_scores(q) for q in queries],
    "oracle": lambda: [baselines.oracle_scores(q) for q in queries],
    "learned": lambda: load_retriever(ckpt)(q_emb, m_emb).detach().numpy(),
}

targets = [target_text(q) for q in queries]
loss_none = learner.batch_loss([build_prompt(q, []) for q in queries], targets).numpy()
rows = []
for name in names:
    sel = [[] for _ in queries] if name == "none" else [top_k(s, args.k) for s in scorers[name]()]
    prompts = [build_prompt(q, [q["memories"][i] for i in idx]) for q, idx in zip(queries, sel)]
    loss = loss_none if name == "none" else learner.batch_loss(prompts, targets).numpy()
    preds = learner.generate(prompts)
    for q, idx, l, l0, pred in zip(queries, sel, loss, loss_none, preds):
        rows.append({"retriever": name, "id": q["id"], "sim": q["sim"], "n_skills": len(q["task"]),
                     "acc": float(pred == spaced(q["target"])), "loss": float(l),
                     "sensitivity": float(l0 - l), "hit": skill_hit_rate(q, idx), "pred": pred,
                     "selected": idx})
    print(f"{name:>10}  acc {np.mean([r['acc'] for r in rows[-len(queries):]]):.3f}", flush=True)

metrics = ["acc", "loss", "sensitivity", "hit"]
summary = {name: summarize([r for r in rows if r["retriever"] == name], metrics, ["sim", "n_skills"])
           for name in names}
out.mkdir(parents=True, exist_ok=True)
write_jsonl(out / "per_query.jsonl", rows)
(out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=2))

groups = ["all", "sim=high", "sim=low", "n_skills=2", "n_skills=3"]
print(f"\n{args.split} accuracy (k={args.k})\n{'':>10}" + "".join(f"{g:>12}" for g in groups))
for name, s in summary.items():
    print(f"{name:>10}" + "".join(f"{s[g]['acc']:>12.3f}" for g in groups))
