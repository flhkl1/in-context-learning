from __future__ import annotations

from collections import defaultdict

import numpy as np


def top_k(scores, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:k]]


def skill_hit_rate(q: dict, selected: list[int]) -> float:
    """Fraction of the task's skills covered by relevant memories among the selected."""
    covered = {s for i in selected if q["memories"][i]["relevant"] for s in q["memories"][i]["skills"]}
    return len(covered & set(q["task"])) / len(q["task"])


def auroc(scores, labels) -> float:
    """Probability that a random relevant memory outscores a random irrelevant one."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def summarize(rows: list[dict], metrics: list[str], by: list[str]) -> dict:
    """Means of `metrics` overall and within each value of each key in `by`."""
    def mean(rs):
        return {m: float(np.nanmean([r[m] for r in rs])) for m in metrics} | {"n": len(rs)}

    out = {"all": mean(rows)}
    for key in by:
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        for v, rs in sorted(groups.items()):
            out[f"{key}={v}"] = mean(rs)
    return out
