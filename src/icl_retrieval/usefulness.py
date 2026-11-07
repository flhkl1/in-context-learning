"""Usefulness label for a memory m: how much it lowers the frozen model's loss.

    gain(m) = L(no memory) - L(m)

This is the retriever's training target (the most useful candidate becomes the
InfoNCE positive). It is also the first thing to study by hand: if gains are flat
across candidates, there is nothing for a retriever to learn on that task.
"""
from __future__ import annotations

from typing import Sequence

from .frozen_model import Example, FrozenModel


def usefulness(model: FrozenModel, query: str, target: str,
               candidates: Sequence[Example], batch_size: int = 16) -> tuple[float, list[float]]:
    base = model.loss([], query, target)
    gains: list[float] = []
    for i in range(0, len(candidates), batch_size):
        chunk = candidates[i : i + batch_size]
        losses = model.batch_loss([[c] for c in chunk], query, target)
        gains.extend(base - l for l in losses)
    return base, gains
