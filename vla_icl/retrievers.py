"""Which demos go into the context: random, similarity, same-task oracle, and a loss-trained retriever.

Every retriever has
    retrieve(query_feats, query_proprio, language, pool, k, exclude=()) -> Context
query_feats is the first observation, [N_VIEWS, D] (or [n, N_VIEWS, D] for the first n frames, which are
averaged); exclude is a set of demo keys never to return (e.g. the query's own demo).

Loss-trained retriever (port of src/icl_retrieval/retriever.py and scripts/label_utility.py):
  Labels. For each query (a held-out demo of a TRAINING task) we fix M candidate demos and measure the
  policy's action loss on the query demo under different contexts:
    single gain   g_i = L(baseline) - L(baseline + {i}); baseline is the empty context, or a fixed random
                  context from outside the candidates for policies that always expect demos.
    utility       Banzhaf value: R random subsets keep each candidate with prob p = 1/2, and
                  L(S_r) ~= b0 - sum_{i in S_r} u_i is fit by least squares (as in ContextCite and the paper).
  Targets p* = softmax(label / tau); tau = median within-pool std of the labels (the paper's rule).
  Model. A 2-layer set Transformer without positions reads the query and the M candidates as one set
  and scores each candidate; trained by KL(p* || softmax(s)), AdamW 3e-4, model selection by val KL.
  Because query and candidate features differ here, each gets its own input projection.
  Features. Query: first-frame agentview and wrist features (unit-normalized) and proprio. Candidate:
  pooled (mean over time) and first/last-frame features, proprio and action statistics, log length, plus
  four query-candidate interaction terms (first-frame cosines, best per-step cosine, proprio distance),
  the analogue of the paper's "cross" features. All dims are standardized with training statistics.
  Candidates. candidate_set() takes the n_similar most similar demos plus random others, the same rule at
  labeling and at test time, so the retriever is scored on the kind of candidate set it was trained on.

The policy used for labels only needs
    policy.loss(query_batch: list[Demo], context: Context) -> per-example loss, shape [len(query_batch)]
and, optionally, for batching across contexts,
    policy.loss_contexts(query: Demo, contexts: list[Context]) -> loss per context, shape [len(contexts)].
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import SPLIT_SUITE, TEST_TASKS, Context, Demo


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def _query_frame(query_feats) -> np.ndarray:
    """[N_VIEWS, D] from [N_VIEWS, D] or [n, N_VIEWS, D] (mean over frames)."""
    q = np.asarray(query_feats, np.float32)
    return q.mean(0) if q.ndim == 3 else q


def _context(demos: list) -> Context:
    return Context(demos=list(demos), keys=[d.key for d in demos])


def _available(pool, exclude) -> list:
    exclude = set(exclude or ())
    return [d for d in pool if d.key not in exclude]


def _seed_from(seed: int, language: str, query_feats) -> np.random.Generator:
    q = np.ascontiguousarray(np.asarray(query_feats, np.float16))
    return np.random.default_rng([seed, zlib.crc32(language.encode()), zlib.crc32(q.tobytes())])


# --------------------------------------------------------------------------------------------- baselines

class RandomRetriever:
    """k demos uniformly at random. Deterministic given (seed, query, language), whatever the call order."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def retrieve(self, query_feats, query_proprio, language, pool, k, exclude=()) -> Context:
        avail = _available(pool, exclude)
        rng = _seed_from(self.seed, language, query_feats)
        idx = rng.choice(len(avail), size=min(k, len(avail)), replace=False)
        return _context([avail[i] for i in idx])


class SimilarityRetriever:
    """RICL-style: cosine between the query's agentview DINOv2 feature and each demo's first-frame
    agentview feature (or the mean of its first n_frames). Ranked, most similar first."""

    def __init__(self, n_frames: int = 1, view: int = 0):
        self.n_frames, self.view = n_frames, view

    def demo_key(self, d: Demo) -> np.ndarray:
        return d.feats[:self.n_frames, self.view].astype(np.float32).mean(0)

    def scores(self, query_feats, demos) -> np.ndarray:
        q = _unit(_query_frame(query_feats)[self.view])
        return _unit(np.stack([self.demo_key(d) for d in demos])) @ q

    def retrieve(self, query_feats, query_proprio, language, pool, k, exclude=()) -> Context:
        avail = _available(pool, exclude)
        order = np.argsort(-self.scores(query_feats, avail), kind="stable")[:k]
        return _context([avail[i] for i in order])


class OracleRetriever:
    """Upper reference (cheats): k random demos of the true task, matched by task_name if given, else by
    language. Returns fewer than k if the task has fewer demos; never pads with other tasks."""

    def __init__(self, seed: int = 0, task_name: str | None = None):
        self.seed, self.task_name = seed, task_name

    def retrieve(self, query_feats, query_proprio, language, pool, k, exclude=(), task_name=None) -> Context:
        task = task_name or self.task_name
        same = [d for d in _available(pool, exclude)
                if (d.task_name == task if task else d.language == language)]
        rng = _seed_from(self.seed, language, query_feats)
        idx = rng.choice(len(same), size=min(k, len(same)), replace=False) if same else []
        return _context([same[i] for i in idx])


# --------------------------------------------------------------------------------------------- candidates

def candidate_set(query_feats, pool, M: int, n_similar: int, rng: np.random.Generator,
                  exclude=(), similarity: SimilarityRetriever | None = None) -> list:
    """The n_similar most similar demos plus M - n_similar random others, in random order."""
    avail = _available(pool, exclude)
    if len(avail) <= M:
        return [avail[i] for i in rng.permutation(len(avail))]
    sim = similarity or SimilarityRetriever()
    order = np.argsort(-sim.scores(query_feats, avail), kind="stable")
    top = list(order[:n_similar])
    rest = order[n_similar:]
    top += list(rng.choice(rest, size=M - len(top), replace=False))
    return [avail[i] for i in rng.permutation(top)]


# --------------------------------------------------------------------------------------------- features

def query_features(query_feats, query_proprio) -> np.ndarray:
    q = _unit(_query_frame(query_feats))
    return np.concatenate([q.reshape(-1), np.asarray(query_proprio, np.float32)]).astype(np.float32)


def candidate_features(query_feats, query_proprio, demos) -> np.ndarray:
    """[M, F] per-candidate features: own summary plus query-candidate interaction terms."""
    q = _unit(_query_frame(query_feats))
    qp = np.asarray(query_proprio, np.float32)
    rows = []
    for d in demos:
        f = _unit(d.feats.astype(np.float32))                   # [T, V, D]
        mean = _unit(f.mean(0))                                  # [V, D]
        own = [mean.reshape(-1), f[0, 0], f[-1, 0],
               d.proprio.mean(0), d.proprio.std(0), d.actions.mean(0), d.actions.std(0),
               [np.log(len(d.actions))]]
        cross = [float(f[0, 0] @ q[0]), float(f[0, 1] @ q[1]) if f.shape[1] > 1 else 0.0,
                 float((f[:, 0] @ q[0]).max()), float(np.linalg.norm(d.proprio[0] - qp))]
        rows.append(np.concatenate([np.ravel(np.asarray(x, np.float32)) for x in own] +
                                   [np.asarray(cross, np.float32)]))
    return np.stack(rows)


# --------------------------------------------------------------------------------------------- model

class VLASetRetriever(nn.Module):
    """SetRetriever from src/icl_retrieval/retriever.py, with separate query/candidate input projections
    and stored feature standardization."""

    def __init__(self, q_dim: int, m_dim: int, d: int = 256, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(q_dim=q_dim, m_dim=m_dim, d=d, layers=layers, heads=heads, dropout=dropout)
        self.q_proj, self.m_proj = nn.Linear(q_dim, d), nn.Linear(m_dim, d)
        self.role = nn.Embedding(2, d)  # 0 = query, 1 = candidate; no positions, so order-free
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 1)
        for name, dim in (("q", q_dim), ("m", m_dim)):
            self.register_buffer(f"{name}_mean", torch.zeros(dim))
            self.register_buffer(f"{name}_std", torch.ones(dim))

    def fit_normalizer(self, q: torch.Tensor, m: torch.Tensor) -> None:
        mf = m.reshape(-1, m.shape[-1])
        for x, mean, std in ((q, self.q_mean, self.q_std), (mf, self.m_mean, self.m_std)):
            mean.copy_(x.mean(0))
            if len(x) > 1:
                std.copy_(x.std(0).clamp_min(1e-4))

    def forward(self, q: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """q (B, Fq), m (B, M, Fm) -> logits (B, M)."""
        q = self.q_proj((q - self.q_mean) / self.q_std).unsqueeze(1)
        m = self.m_proj((m - self.m_mean) / self.m_std)
        x = torch.cat([q + self.role.weight[0], m + self.role.weight[1]], 1)
        return self.head(self.encoder(x)[:, 1:]).squeeze(-1)


def kl_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """KL(p* || p_phi), averaged over queries (as in the paper)."""
    return F.kl_div(F.log_softmax(logits, -1), target, reduction="batchmean")


def tau_from_labels(rows: list[dict], field: str = "u") -> float:
    """The paper's rule: median within-pool standard deviation of the labels (use validation rows)."""
    return float(np.median([np.std(r[field]) for r in rows if r.get(field) is not None]))


def make_target(values, tau: float) -> torch.Tensor:
    return F.softmax(torch.as_tensor(values, dtype=torch.float32) / tau, -1)


def build_training_set(rows: list[dict], demos_by_key: dict, field: str = "u", tau: float | None = None):
    """Label rows (from label_utility) -> (Q [N, Fq], Mf [N, M, Fm], target [N, M]).
    demos_by_key must hold every query and candidate demo. All rows must have the same M."""
    tau = tau or tau_from_labels(rows, field)
    Q, Mf, T = [], [], []
    for r in rows:
        if r.get(field) is None:
            continue
        qd = demos_by_key[r["id"]]
        cands = [demos_by_key[k] for k in r["candidates"]]
        Q.append(query_features(qd.feats[0], qd.proprio[0]))
        Mf.append(candidate_features(qd.feats[0], qd.proprio[0], cands))
        T.append(make_target(r[field], tau))
    return torch.tensor(np.stack(Q)), torch.tensor(np.stack(Mf)), torch.stack(T)


def train_set_retriever(train, val=None, epochs: int = 100, batch: int = 64, lr: float = 3e-4,
                        seed: int = 0, **model_kw):
    """Same loop as scripts/train_retriever.py. train/val = (Q, Mf, target). Returns (model, curve);
    the model is the epoch with the lowest val KL (train KL if no val)."""
    torch.manual_seed(seed)
    Q, Mf, T = train
    model = VLASetRetriever(Q.shape[-1], Mf.shape[-1], **model_kw)
    model.fit_normalizer(Q, Mf)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best, best_state, curve = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        perm, total = torch.randperm(len(Q)), 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = kl_loss(model(Q[idx], Mf[idx]), T[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            sel = kl_loss(model(*val[:2]), val[2]).item() if val is not None else total / len(perm)
        curve.append({"epoch": epoch, "train_kl": total / len(perm), "val_kl": sel})
        if sel < best:
            best, best_state = sel, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), curve


def save_retriever(model: VLASetRetriever, path, meta: dict | None = None) -> None:
    torch.save({"config": model.config, "state": model.state_dict(), "meta": meta or {}}, path)


def load_retriever(path):
    ckpt = torch.load(path, map_location="cpu")
    model = VLASetRetriever(**ckpt["config"])
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt["meta"]


class LossTrainedRetriever:
    """Scores a candidate set with a trained VLASetRetriever and returns the top k, highest first.
    If the pool is larger than M, candidates come from candidate_set(M, n_similar), the labeling rule;
    M=None scores the whole pool."""

    def __init__(self, model: VLASetRetriever, M: int | None = 16, n_similar: int = 8, seed: int = 0):
        self.model, self.M, self.n_similar, self.seed = model.eval(), M, n_similar, seed

    def scores(self, query_feats, query_proprio, demos) -> np.ndarray:
        q = torch.tensor(query_features(query_feats, query_proprio))[None]
        m = torch.tensor(candidate_features(query_feats, query_proprio, demos))[None]
        with torch.no_grad():
            return self.model(q, m)[0].numpy()

    def retrieve(self, query_feats, query_proprio, language, pool, k, exclude=()) -> Context:
        if self.M is not None and len(_available(pool, exclude)) > self.M:
            rng = _seed_from(self.seed, language, query_feats)
            cands = candidate_set(query_feats, pool, self.M, self.n_similar, rng, exclude)
        else:
            cands = _available(pool, exclude)
        order = np.argsort(-self.scores(query_feats, query_proprio, cands), kind="stable")[:k]
        return _context([cands[i] for i in order])


# --------------------------------------------------------------------------------------------- labels
# sample_masks / masks_to_ints / fit_utility are copied from src/icl_retrieval/utility.py so vla_icl
# does not import the text package (and transformers).

def sample_masks(n: int, R: int, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    return rng.random((R, n)) < p


def masks_to_ints(masks: np.ndarray) -> list[int]:
    return [int(sum(1 << int(i) for i in np.flatnonzero(row))) for row in masks]


def fit_utility(masks: np.ndarray, losses: np.ndarray):
    """L(S_r) ~= b0 - sum_i u_i z_ri by least squares. Returns (u, b0, r2)."""
    A = np.hstack([np.ones((len(masks), 1)), -masks.astype(float)])
    coef, *_ = np.linalg.lstsq(A, losses, rcond=None)
    resid = losses - A @ coef
    r2 = 1 - (resid ** 2).sum() / max(((losses - losses.mean()) ** 2).sum(), 1e-12)
    return coef[1:], coef[0], r2


def context_losses(policy, query: Demo, contexts: list[Context], batch_size: int = 32) -> np.ndarray:
    """Policy loss on the query demo under each context, batched if the policy supports it."""
    out = []
    if hasattr(policy, "loss_contexts"):
        for i in range(0, len(contexts), batch_size):
            out.append(np.asarray(policy.loss_contexts(query, contexts[i:i + batch_size]), np.float64))
        return np.concatenate(out)
    for ctx in contexts:
        out.append(float(np.mean(np.asarray(policy.loss([query], ctx), np.float64))))
    return np.asarray(out)


def is_test_demo(d: Demo) -> bool:
    """A demo of a registered test task (schema.TEST_TASKS) or of any suite other than libero_90."""
    return d.suite != SPLIT_SUITE or d.task_index in TEST_TASKS


def label_utility(policy, queries: list[Demo], pool: list[Demo], M: int = 16, n_similar: int = 8,
                  R: int = 128, p: float = 0.5, single_gain: bool = True, baseline: str = "empty",
                  baseline_size: int = 0, batch_size: int = 32, seed: int = 0, out_path=None,
                  candidates: dict | None = None, allow_test_suite: bool = False) -> list[dict]:
    """Utility labels for each query's M candidates. Returns the rows; with out_path, appends them to a
    JSONL file and skips queries already in it (resumable, like scripts/label_utility.py).

    Row: id (query key), candidates (keys), u, b0, r2, masks (bitmask ints), losses (the raw subset data,
    so labels can be refit), and with single_gain: gain, base_loss, baseline (keys).
    candidates: optional {query key: [candidate Demo]} to fix the sets instead of candidate_set().
    R = 0 skips the Banzhaf labels."""
    if not allow_test_suite:
        bad = [q.key for q in queries if is_test_demo(q)]
        if bad:
            raise ValueError(f"label queries must not come from test tasks (or LIBERO-10), got {bad[:3]}")
    rng = np.random.default_rng(seed)
    done = set()
    if out_path is not None and Path(out_path).exists():
        done = {json.loads(line)["id"] for line in open(out_path)}
    f = open(out_path, "a") if out_path is not None else None
    rows = []
    try:
        for q in queries:
            if q.key in done:
                continue
            exclude = {q.key}
            cands = (candidates or {}).get(q.key) or candidate_set(q.feats[0], pool, M, n_similar, rng, exclude)
            row = {"id": q.key, "candidates": [c.key for c in cands]}
            if R:
                masks = sample_masks(len(cands), R, rng, p)
                ctxs = []
                for mask in masks:
                    idx = np.flatnonzero(mask)
                    rng.shuffle(idx)  # random order so position effects average out
                    ctxs.append(_context([cands[i] for i in idx]))
                losses = context_losses(policy, q, ctxs, batch_size)
                u, b0, r2 = fit_utility(masks, losses)
                row |= {"u": u.tolist(), "b0": float(b0), "r2": float(r2),
                        "masks": masks_to_ints(masks), "losses": losses.tolist()}
            if single_gain:
                base = []
                if baseline == "random" and baseline_size:
                    others = _available(pool, exclude | {c.key for c in cands})
                    base = [others[i] for i in rng.choice(len(others), baseline_size, replace=False)]
                elif baseline != "empty":
                    raise ValueError(f"baseline must be 'empty' or 'random', got {baseline}")
                ctxs = [_context(base)] + [_context(base + [c]) for c in cands]
                L = context_losses(policy, q, ctxs, batch_size)
                row |= {"gain": (L[0] - L[1:]).tolist(), "base_loss": float(L[0]),
                        "baseline": [b.key for b in base]}
            rows.append(row)
            if f is not None:
                f.write(json.dumps(row) + "\n")
                f.flush()
    finally:
        if f is not None:
            f.close()
    return rows


def read_labels(path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


# --------------------------------------------------------------------------------------------- CLI
# python -m vla_icl.retrievers label --ckpt runs/interleaved_s0/best.pt --data-root data --out labels/x.jsonl
# python -m vla_icl.retrievers train --labels labels/x.jsonl --data-root data --out runs/retriever_x.pt

def _label_demos(a):
    """-> (queries, pool) for labelling, from the libero_90 store.
    queries 'val': demos OFFLINE_DEMOS (20-49) of the validation tasks (never trained on, never retrievable).
    queries 'holdout': the demos train.py held out ({ckpt dir}/holdout_demos.json).
    pool: the retrieval library without test tasks (training-task demos + POOL_DEMOS of validation tasks)."""
    import os
    from .data import in_library, load_store, store_path
    from .schema import OFFLINE_DEMOS, VAL_TASKS
    demos = load_store(store_path(a.data_root, SPLIT_SUITE))
    if a.queries == "val":
        queries = [d for d in demos if d.task_index in VAL_TASKS and d.demo_index in OFFLINE_DEMOS]
    else:
        path = a.holdout or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "holdout_demos.json")
        keys = set(json.load(open(path))["keys"])
        queries = [d for d in demos if d.key in keys]
    if a.max_queries:
        queries = [queries[i] for i in np.random.default_rng(a.seed).permutation(len(queries))[:a.max_queries]]
    pool = [d for d in demos if in_library(d) and not is_test_demo(d)]
    return queries, pool, demos


def label_main(a):
    from .policy import ICLPolicy
    policy = ICLPolicy.from_checkpoint(a.ckpt).to(a.device).eval()
    queries, pool, _ = _label_demos(a)
    if not queries:
        raise ValueError("no label queries found")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    rows = label_utility(policy, queries, pool, M=a.M, n_similar=a.n_similar, R=a.R, single_gain=True,
                         batch_size=a.batch_size, seed=a.seed, out_path=a.out)
    print(f"[label] {len(rows)} new rows -> {a.out} ({len(queries)} queries, pool {len(pool)})")
    return rows


def train_main(a):
    from .data import load_store, store_path
    rows = [r for r in read_labels(a.labels) if r.get(a.field) is not None]
    by_key = {d.key: d for d in load_store(store_path(a.data_root, SPLIT_SUITE))}
    order = np.random.default_rng(a.seed).permutation(len(rows))
    n_val = int(round(a.val_frac * len(rows))) if len(rows) > 1 else 0
    val_rows, train_rows = [rows[i] for i in order[:n_val]], [rows[i] for i in order[n_val:]]
    tau = tau_from_labels(val_rows or train_rows, a.field)          # the paper's rule, on validation rows
    tau = tau if tau > 0 else 1.0
    tr = build_training_set(train_rows, by_key, a.field, tau)
    va = build_training_set(val_rows, by_key, a.field, tau) if val_rows else None
    model, curve = train_set_retriever(tr, va, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {"M": len(rows[0]["candidates"]), "n_similar": a.n_similar, "tau": tau, "field": a.field,
            "labels": str(a.labels), "n_train": len(train_rows), "n_val": len(val_rows), "final": curve[-1]}
    save_retriever(model, a.out, meta)
    print(f"[retriever] {json.dumps(meta)} -> {a.out}")
    return model, curve


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Utility labels and loss-trained retriever for vla_icl.")
    sub = p.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("label", help="utility labels from a trained policy checkpoint")
    lb.add_argument("--ckpt", required=True)
    lb.add_argument("--data-root", default="data")
    lb.add_argument("--out", required=True, help="labels JSONL (appended; queries already in it are skipped)")
    lb.add_argument("--queries", choices=("val", "holdout"), default="val")
    lb.add_argument("--holdout", help="holdout_demos.json (default: next to --ckpt)")
    lb.add_argument("--max-queries", type=int, default=0, help="0 = all")
    lb.add_argument("--M", type=int, default=8, help="candidates per query (keep <= the policy's k_max)")
    lb.add_argument("--n-similar", type=int, default=4)
    lb.add_argument("--R", type=int, default=64, help="random subsets for the Banzhaf fit (0 = single gain only)")
    lb.add_argument("--batch-size", type=int, default=32, help="contexts per policy call")
    lb.add_argument("--seed", type=int, default=0)
    lb.add_argument("--device", default="cuda")
    tr = sub.add_parser("train", help="train a VLASetRetriever on labels")
    tr.add_argument("--labels", required=True)
    tr.add_argument("--data-root", default="data")
    tr.add_argument("--out", required=True, help="retriever .pt (pass this path as rollout --retriever)")
    tr.add_argument("--field", choices=("u", "gain"), default="u", help="u = Banzhaf, gain = single-demo gain")
    tr.add_argument("--n-similar", type=int, default=4, help="must match labelling")
    tr.add_argument("--val-frac", type=float, default=0.1)
    tr.add_argument("--epochs", type=int, default=100)
    tr.add_argument("--batch", type=int, default=64)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    return label_main(a) if a.cmd == "label" else train_main(a)


if __name__ == "__main__":
    main()
