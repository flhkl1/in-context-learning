"""Baseline retrieval scores. Each returns one score per candidate; higher is better.
Every baseline sees only what the learner sees: the query text and the memory text."""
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
    """Ground truth: the step memory of each needed skill first (so top-k with k = the
    number of needed skills covers all of them), then needed composites, then other
    relevant memories."""
    return np.array([2.0 * m["needed"] + (m["needed"] and m["kind"] == "step") + m["relevant"]
                     for m in q["memories"]])


def _tokens(text: str) -> list[str]:
    toks = text.split()
    return toks + [a + b for a, b in zip(toks, toks[1:])]  # symbols plus adjacent pairs


def bm25_scores(q: dict, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25 of the query text against each memory, with IDF over the candidate pool."""
    docs = [Counter(_tokens(memory_text(m))) for m in q["memories"]]
    lens = np.array([sum(d.values()) for d in docs])
    avg, N = lens.mean(), len(docs)
    scores = np.zeros(N)
    for t in set(_tokens(query_text(q))):
        df = sum(t in d for d in docs)
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            f = d[t]
            scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lens[i] / avg))
    return scores


def similarity_scores(q_emb: torch.Tensor, m_emb: torch.Tensor) -> np.ndarray:
    """Cosine similarity of base-model embeddings. q_emb (E,), m_emb (M, E)."""
    return F.cosine_similarity(q_emb.unsqueeze(0), m_emb, dim=-1).numpy()


def behavior(x: str, y: str) -> np.ndarray:
    """What a transformation does, independent of the letters involved:
    the length change, how far letters moved in the alphabet at each position,
    and how far each surviving letter moved in position."""
    f = np.zeros(1 + 26 + 17)
    f[0] = len(y) - len(x)
    for a, b in zip(x, y):
        f[1 + (ord(b) - ord(a)) % 26] += 1 / len(x)
    pos = {c: i for i, c in enumerate(x)}
    for j, c in enumerate(y):
        if c in pos:
            f[27 + 8 + min(max(j - pos[c], -8), 8)] += 1 / len(y)
    return f


def alignment_scores(q: dict) -> np.ndarray:
    """Behavior-based alignment (demo mode only): how closely each memory's pairs
    transform strings the way the query's demonstration does. The analog of RA-VLA
    aligning actions rather than observations."""
    d = behavior(*q["demo"])
    return np.array([-min(np.abs(behavior(x, y) - d).sum() for x, y in m["pairs"])
                     for m in q["memories"]])
