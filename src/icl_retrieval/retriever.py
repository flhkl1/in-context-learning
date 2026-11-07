"""Learned retriever: a small dual encoder trained with InfoNCE on usefulness labels.

Not wired into a training loop yet: the task decides what queries and items look like.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class DualEncoder(nn.Module):
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2", tau: float = 0.05):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.q_enc = AutoModel.from_pretrained(name)  # reads the query (instruction + state)
        self.k_enc = AutoModel.from_pretrained(name)  # reads memory items
        self.tau = tau

    def _embed(self, enc: nn.Module, texts: list[str]) -> torch.Tensor:
        dev = next(enc.parameters()).device
        b = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
        h = enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        return F.normalize((h * m).sum(1) / m.sum(1), dim=-1)  # mean pool

    def scores(self, queries: list[str], items: list[str]) -> torch.Tensor:
        """[n_queries, n_items] similarity logits."""
        return self._embed(self.q_enc, queries) @ self._embed(self.k_enc, items).T / self.tau


def infonce(scores: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
    """scores: [B, N] over N candidates per query; pos_idx: [B] index of the most useful one."""
    return F.cross_entropy(scores, pos_idx)
