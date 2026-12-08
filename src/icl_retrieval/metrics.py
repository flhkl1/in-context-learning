from __future__ import annotations

from collections import defaultdict

import numpy as np


def top_k(scores, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:k]]


def skill_hit_rate(q: dict, selected: list[int]) -> float:
    """Fraction of the query's needed skills shown by at least one selected memory."""
    covered = {s for i in selected for s in q["memories"][i]["skills"]}
    return len(covered & set(q["needed"])) / len(q["needed"])


def overlap(q: dict) -> float:
    """Surface overlap: Jaccard similarity between the letters of the query's input
    and the letters in its needed memories (word tokens for TableWorld records)."""
    a = set(q["input"])
    b = {c for m in q["memories"] if m["needed"] for pair in m["pairs"] for side in pair for c in side}
    return len(a & b) / len(a | b)


def auroc(scores, labels) -> float:
    """Probability that a random positive outscores a random negative."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


def bootstrap_ci(rows: list[dict], metric: str, cluster: str = "combo", n: int = 1000,
                 seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Cluster bootstrap: resample clusters (skill combinations) with replacement and
    keep all their rows, so queries sharing a combination are not counted as independent."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[cluster]].append(r[metric])
    sums = np.array([np.sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def summarize(rows: list[dict], metrics: list[str], by: list[str]) -> dict:
    """Means of `metrics` overall and within each value of each key in `by`,
    plus a cluster-bootstrap interval for the first metric overall."""
    def mean(rs):
        return {m: float(np.nanmean([r[m] for r in rs])) for m in metrics} | {"n": len(rs)}

    out = {"all": mean(rows) | {f"{metrics[0]}_ci": bootstrap_ci(rows, metrics[0])}}
    for key in by:
        groups = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        for v, rs in sorted(groups.items()):
            out[f"{key}={v}"] = mean(rs)
    return out
