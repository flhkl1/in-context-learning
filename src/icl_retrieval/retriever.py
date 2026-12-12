"""Retriever: features, set-Transformer scorer, training targets.

Features (the retriever reads only the query's task part, never its new input):
  base     base-model hidden states (adapter off), mean-pooled; also used by the
           similarity baseline.
  learner  the fine-tuned learner's hidden states (adapter on), mean-pooled.
  cross    the fine-tuned learner run on [task part + one memory]; the last token's
           hidden state, so query and memory interact inside the LM.

A 2-layer Transformer reads the query feature and all candidate features as one set
and scores each candidate. Training matches a target distribution via KL(p* || p_phi):
  utility    p* = softmax(u / tau), from the learner's loss (the method).
  relevant   p* uniform over ground-truth relevant memories (the GT baseline).
  needed     p* uniform over needed memories (the feature check).
  needed_dedup  duplicate-aware needed: mass 1/|needed skills| per needed skill (parameter),
             split equally among the pool memories that show that skill (Dec 11 baseline).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .learner import HFLearner
from .tasks import file_hash, memory_text, read_jsonl, task_text

FEATURES = ("base", "learner", "cross")


class SetRetriever(nn.Module):
    def __init__(self, emb_dim: int, d: int = 256, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(emb_dim=emb_dim, d=d, layers=layers, heads=heads, dropout=dropout)
        self.proj = nn.Linear(emb_dim, d)
        self.role = nn.Embedding(2, d)  # 0 = query, 1 = memory; no positions, so order-free
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 1)

    def forward(self, q_emb: torch.Tensor, m_emb: torch.Tensor) -> torch.Tensor:
        """q_emb (B, E), m_emb (B, M, E) -> logits (B, M)."""
        x = self.proj(torch.cat([q_emb.unsqueeze(1), m_emb], 1))
        roles = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        roles[:, 0] = 0
        h = self.encoder(x + self.role(roles))
        return self.head(h[:, 1:]).squeeze(-1)


def kl_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """KL(p* || p_phi) for target distributions p*, averaged over queries."""
    return F.kl_div(F.log_softmax(logits, -1), target, reduction="batchmean")


def needed_dedup_target(q: dict) -> torch.Tensor:
    """Equal mass per needed skill, split equally among the memories that show it. A memory that shows
    two needed skills gets a share of both. Every query has >= 1 needed skill, and every needed skill
    has its step memory in the pool, so the row sums to 1."""
    target = torch.zeros(len(q["memories"]))
    for s in q["needed"]:
        show = [j for j, m in enumerate(q["memories"]) if s in m["skills"]]
        for j in show:
            target[j] += 1.0 / (len(q["needed"]) * len(show))
    return target


def make_targets(kind: str, queries: list[dict], labels: dict | None = None, tau: float = 0.1):
    """Target distributions (N, M) and the indices of queries that have one."""
    rows, keep = [], []
    for i, q in enumerate(queries):
        if kind in ("utility", "single"):
            if q["id"] in labels:
                rows.append(F.softmax(torch.tensor(labels[q["id"]]) / tau, -1))
                keep.append(i)
        elif kind == "needed_dedup":
            rows.append(needed_dedup_target(q))
            keep.append(i)
        else:
            mask = torch.tensor([float(m[kind]) for m in q["memories"]])
            if mask.sum() > 0:
                rows.append(mask / mask.sum())
                keep.append(i)
    return torch.stack(rows), keep


def compute_features(learner: HFLearner, queries: list[dict], kind: str, layer: int = -1):
    """Returns q_emb (N, E) and m_emb (N, M, E)."""
    use_adapter = kind != "base"
    q = learner.embed([task_text(x) for x in queries], layer, use_adapter)
    if kind == "cross":
        texts = [f"{task_text(x)}\n\n{memory_text(m)}" for x in queries for m in x["memories"]]
        m = learner.embed(texts, layer, use_adapter, pool="last")
    else:
        m = learner.embed([memory_text(m) for x in queries for m in x["memories"]], layer, use_adapter)
    return q, m.view(len(queries), -1, q.shape[-1])


def cached_features(run, data_path, kind: str, layer: int, model: str, adapter, load_learner):
    """Features cached under a key of (data contents, model, adapter, kind, layer).
    load_learner() is called only on a cache miss."""
    key = hashlib.sha1(f"{file_hash(data_path)}|{model}|{adapter if kind != 'base' else ''}|{kind}|{layer}"
                       .encode()).hexdigest()[:12]
    path = Path(run) / "cache" / f"{Path(data_path).stem}_{kind}_{key}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(compute_features(load_learner(), read_jsonl(data_path), kind, layer), path)
    return torch.load(path)


def save_retriever(model: SetRetriever, path, meta: dict) -> None:
    torch.save({"config": model.config, "state": model.state_dict(), "meta": meta}, path)


def load_retriever(path):
    """Returns (model, meta); meta records the features it was trained on."""
    ckpt = torch.load(path, map_location="cpu")
    model = SetRetriever(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt["meta"]
