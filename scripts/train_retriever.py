"""Train the set retriever.

  --target utility    the method: match softmax(u / tau) from the learner's loss.
  --target relevant   the GT baseline: same architecture trained on relevance.
  --target needed     the feature check (see below).
  --target needed_dedup  duplicate-aware needed (Dec 11): equal mass per needed skill, split
                      equally among the memories that show it.
  --target single     baseline: match softmax(gain / tau), where gain is each memory's
                      loss drop when shown alone (EPR-style; saved by label_utility.py).
  --matched           train every target on only the retriever-split queries that have
                      utility labels, so all targets see the same training queries.

Model selection uses validation KL against the same kind of target, so the utility
retriever never sees ground truth.

At the end it reports, on val, the needed-skill hit rate at k and the same hit rate
with every query's features swapped for another query's. That is the feature gate:
train with --target needed first. Good features give a high hit rate that collapses
when queries are swapped. If the swap barely changes it, the retriever is not reading
the query, and utility training will not work either. (With --features cross the
memory features already contain their own query, so the swap only replaces the
query token; read that number with care.)
"""
import argparse
import json
from pathlib import Path

import torch

from icl_retrieval.learner import HFLearner
from icl_retrieval.metrics import skill_hit_rate, top_k
from icl_retrieval.retriever import (FEATURES, SetRetriever, cached_features, kl_loss, make_targets,
                                     save_retriever)
from icl_retrieval.tasks import file_hash, read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--target", default="utility", choices=["utility", "single", "relevant", "needed", "needed_dedup"])
p.add_argument("--matched", action="store_true", help="train on the labeled retriever queries only")
p.add_argument("--features", default="learner", choices=FEATURES)
p.add_argument("--layer", type=int, default=-1, help="hidden layer to read features from")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", default=None, help="default: {run}/learner")
p.add_argument("--tau", type=float, default=0.1)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--k", type=int, default=3, help="k for the final hit-rate report")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n_labeled", type=int, default=None,
               help="with --matched: train on only this many labeled queries, the first N of one fixed shuffle "
                    "(so smaller sets are nested in larger ones); epochs scale by 600/N to keep the step count")
p.add_argument("--out", default=None, help="checkpoint; default: {run}/retriever_{target}.pt")
args = p.parse_args()
if args.n_labeled:
    assert args.matched, "--n_labeled needs --matched"
    args.epochs = round(args.epochs * 600 / args.n_labeled)
torch.manual_seed(args.seed)
run = Path(args.run)
adapter = args.adapter or str(run / "learner")
ckpt = Path(args.out or run / f"retriever_{args.target}.pt")
ckpt.parent.mkdir(parents=True, exist_ok=True)
_learner = []


def load_learner():
    if not _learner:
        _learner.append(HFLearner.load(args.model, adapter=adapter if args.features != "base" else None))
    return _learner[0]


def load_split(split):
    data = Path(args.data_dir) / f"{split}.jsonl"
    queries = read_jsonl(data)
    labels = None
    if args.target in ("utility", "single") or (args.matched and split == "retriever"):
        meta = json.loads((run / f"labels_{split}.meta.json").read_text())
        if meta["data_hash"] != file_hash(data):
            raise SystemExit(f"labels_{split} were made from different data; relabel")
        field = "gain" if args.target == "single" else "u"
        labels = {r["id"]: r.get(field) for r in read_jsonl(run / f"labels_{split}.jsonl")}
        if args.n_labeled and split == "retriever":
            ids = sorted(labels)
            order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(12345)).tolist()
            labels = {ids[j]: labels[ids[j]] for j in order[:args.n_labeled]}
    q_emb, m_emb = cached_features(run, data, args.features, args.layer, args.model, adapter, load_learner)
    target, keep = make_targets(args.target, queries, labels, args.tau)
    if args.matched and split == "retriever":
        keep_set = set(labels)
        sub = [j for j, i in enumerate(keep) if queries[i]["id"] in keep_set]
        target, keep = target[sub], [keep[j] for j in sub]
    return q_emb[keep], m_emb[keep], target, [queries[i] for i in keep]


train, val = load_split("retriever"), load_split("val")
model = SetRetriever(train[0].shape[-1])
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
meta = {"features": args.features, "layer": args.layer, "target": args.target, "adapter": adapter}

best, curve = float("inf"), []
for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(train[0]))
    total = 0.0
    for i in range(0, len(perm), args.batch):
        idx = perm[i:i + args.batch]
        loss = kl_loss(model(train[0][idx], train[1][idx]), train[2][idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    model.eval()
    with torch.no_grad():
        val_kl = kl_loss(model(val[0], val[1]), val[2]).item()
    curve.append({"epoch": epoch, "train_kl": total / len(perm), "val_kl": val_kl})
    if val_kl < best:
        best = val_kl
        save_retriever(model, ckpt, meta)
    if epoch % 10 == 0:
        print(f"epoch {epoch}  train_kl {total / len(perm):.4f}  val_kl {val_kl:.4f}", flush=True)

# Feature gate: hit rate with each query's own features vs. another query's
model.load_state_dict(torch.load(ckpt)["state"])
with torch.no_grad():
    own = model(val[0], val[1]).numpy()
    swapped = model(val[0].roll(1, 0), val[1]).numpy()
hit = sum(skill_hit_rate(q, top_k(s, args.k)) for q, s in zip(val[3], own)) / len(own)
hit_swapped = sum(skill_hit_rate(q, top_k(s, args.k)) for q, s in zip(val[3], swapped)) / len(own)
gate = {"k": args.k, "val_hit": hit, "val_hit_swapped_query": hit_swapped}
ckpt.with_name(ckpt.stem + "_curve.json").write_text(json.dumps({"args": vars(args), "curve": curve, "gate": gate}))
print(f"best val_kl {best:.4f}, saved {ckpt}")
print(f"val needed-skill hit@{args.k}: {hit:.3f}   with swapped queries: {hit_swapped:.3f}")
