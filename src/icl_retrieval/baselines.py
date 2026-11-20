"""Baseline retrieval scores. Each returns one score per candidate; higher is better."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from .tasks import memory_text, query_text


def random_scores(q: dict, rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(q["memories"]))


def oracle_scores(q: dict) -> np.ndarray:
    """Ground truth: 1 for step memories of a required skill, else 0."""
    return np.array([float(m["relevant"]) for m in q["memories"]])


def _tokens(text: str) -> list[str]:
    toks = text.split()
    return toks + [a + b for a, b in zip(toks, toks[1:])]  # letters plus letter bigrams


def bm25_scores(q: dict, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25 of the query text against each memory, with IDF over the candidate pool."""
    docs = [Counter(_tokens(memory_text(m))) for m in q["memories"]]
    lens = np.array([sum(d.values()) for d in docs])
    avg = lens.mean()
    N = len(docs)
    scores = np.zeros(N)
    for t in set(_tokens(query_text(q))):
        df = sum(t in d for d in docs)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            f = d[t]
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lens[i] / avg))
    return scores


def similarity_scores(q_emb: torch.Tensor, m_emb: torch.Tensor) -> np.ndarray:
    """Cosine similarity of LM embeddings. q_emb (E,), m_emb (M, E)."""
    return F.cosine_similarity(q_emb.unsqueeze(0), m_emb, dim=-1).numpy()


def _edit_distance(a: str, b: str) -> float:
    """Levenshtein distance normalized to [0, 1]."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(len(a), len(b), 1)


def _dtw(xs: list[str], ys: list[str]) -> float:
    n, m = len(xs), len(ys)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = _edit_distance(xs[i - 1], ys[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m] / (n + m)


def alignment_scores(q: dict) -> np.ndarray:
    """RA-VLA-style alignment: DTW between the query's demo trajectory [x, y] and each
    memory's trajectory of strings (input, intermediates, output). Edit distance plays
    the role of the action distance."""
    return np.array([-_dtw(q["demo"], m["trace"]) for m in q["memories"]])
