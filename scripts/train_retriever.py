"""Train the set retriever on utility labels: minimize KL(p* || p_phi).

Model selection uses validation KL against the learner's own utility labels,
so no ground-truth relevance is used anywhere in training.
"""
import argparse
import json
from pathlib import Path

import torch

from icl_retrieval.learner import HFLearner
from icl_retrieval.retriever import SetRetriever, embed_queries, kl_loss, save_retriever
from icl_retrieval.tasks import read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--tau", type=float, default=0.1)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None, help="checkpoint path; default: {run}/retriever.pt")
args = p.parse_args()
torch.manual_seed(args.seed)
run = Path(args.run)
ckpt = Path(args.out or run / "retriever.pt")
ckpt.parent.mkdir(parents=True, exist_ok=True)


missing = [s for s in ("retriever", "val") if not (run / f"emb_{s}.pt").exists()]
if missing:  # base-model embeddings of query and memory texts, computed once per run
    lm = HFLearner.load(args.model)
    for s in missing:
        torch.save(embed_queries(lm, read_jsonl(Path(args.data_dir) / f"{s}.jsonl")), run / f"emb_{s}.pt")
    del lm


def load_split(split):
    queries = read_jsonl(Path(args.data_dir) / f"{split}.jsonl")
    labels = {r["id"]: r["u"] for r in read_jsonl(run / f"labels_{split}.jsonl")}
    q_emb, m_emb = torch.load(run / f"emb_{split}.pt")
    keep = [i for i, q in enumerate(queries) if q["id"] in labels]
    u = torch.tensor([labels[queries[i]["id"]] for i in keep])
    return q_emb[keep], m_emb[keep], u


train, val = load_split("retriever"), load_split("val")
model = SetRetriever(train[0].shape[-1])
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

best, curve = float("inf"), []
for epoch in range(1, args.epochs + 1):
    model.train()
    perm = torch.randperm(len(train[0]))
    total = 0.0
    for i in range(0, len(perm), args.batch):
        idx = perm[i:i + args.batch]
        loss = kl_loss(model(train[0][idx], train[1][idx]), train[2][idx], args.tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    model.eval()
    with torch.no_grad():
        val_kl = kl_loss(model(val[0], val[1]), val[2], args.tau).item()
    curve.append({"epoch": epoch, "train_kl": total / len(perm), "val_kl": val_kl})
    if val_kl < best:
        best = val_kl
        save_retriever(model, ckpt)
    if epoch % 10 == 0:
        print(f"epoch {epoch}  train_kl {total / len(perm):.4f}  val_kl {val_kl:.4f}", flush=True)

ckpt.with_name(ckpt.stem + "_curve.json").write_text(json.dumps({"args": vars(args), "curve": curve}))
print(f"best val_kl {best:.4f}, saved {ckpt}")
