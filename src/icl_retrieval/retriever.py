"""Utility-supervised retriever.

A 2-layer Transformer reads the query embedding and all candidate embeddings as one
set and scores each candidate. Candidates attend to each other, so a score can depend
on what else is in the pool. Trained to match p*(m | q) ∝ exp(u_m / tau) via KL(p* || p_phi).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .learner import HFLearner
from .tasks import memory_text, query_text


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


def kl_loss(logits: torch.Tensor, u: torch.Tensor, tau: float) -> torch.Tensor:
    """KL(p* || p_phi) with p* = softmax(u / tau), averaged over queries."""
    return F.kl_div(F.log_softmax(logits, -1), F.softmax(u / tau, -1), reduction="batchmean")


def embed_queries(learner: HFLearner, queries: list[dict]):
    """Returns q_emb (N, E) and m_emb (N, M, E)."""
    q = learner.embed([query_text(x) for x in queries])
    m = learner.embed([memory_text(m) for x in queries for m in x["memories"]])
    return q, m.view(len(queries), -1, q.shape[-1])


def save_retriever(model: SetRetriever, path) -> None:
    torch.save({"config": model.config, "state": model.state_dict()}, path)


def load_retriever(path) -> SetRetriever:
    ckpt = torch.load(path, map_location="cpu")
    model = SetRetriever(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    return model.eval()
