"""Train an ICLPolicy (vla_icl/policy.py) on cached LIBERO features.

  python -m vla_icl.train --mechanism interleaved --out runs/interleaved_s0 --seed 0 --data-root data --holdout-demos 2
  python -m vla_icl.train --synthetic --steps 300 --out /tmp/smoke      # no data needed

Colab-safe: a checkpoint (model, optimiser, scheduler, step, RNG states, configs) is written atomically to
{out}/last.pt every --save-every steps and on exit; rerunning the same command resumes from it.
Real data: {data-root}/features/libero_90.h5, training tasks schema.TRAIN_TASKS only. --holdout-demos N leaves out
the last N demos of every training task (keys in {out}/holdout_demos.json); they form the validation set and may be
used as label queries. Normalisation stats are computed from the training demos and stored in the policy
(checkpoint), never applied in the dataset. Logs go to stdout and {out}/log.jsonl. The validation log includes the loss with the right context, with
another example's context ("random") and with no context; gap = random - right is the cheap signal for
"does the policy read its context".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from typing import Iterable, Optional, TypedDict

import numpy as np
import torch

from vla_icl.policy import MECHANISMS, CtxTensors, ICLPolicy, PolicyConfig
from vla_icl.schema import ACTION_DIM, CHUNK, N_VIEWS, PROPRIO_DIM, SPLIT_SUITE, TRAIN_TASKS


# ----------------------------------------------------------------------------------------------------
# Batch format
# ----------------------------------------------------------------------------------------------------
class Batch(TypedDict, total=False):
    obs_feats: torch.Tensor     # [B, N_VIEWS, D]          query observation features
    proprio: torch.Tensor       # [B, P]
    actions: torch.Tensor       # [B, CHUNK, A]            target chunk, raw units
    action_mask: torch.Tensor   # [B, CHUNK] bool          False past the end of the demo
    ctx_feats: torch.Tensor     # [B, K, M, N_VIEWS, D]
    ctx_proprio: torch.Tensor   # [B, K, M, P]
    ctx_actions: torch.Tensor   # [B, K, M, A]             raw units
    ctx_mask: torch.Tensor      # [B, K, M] bool           False = padded step / padded demo
    lang_emb: torch.Tensor      # [B, lang_dim]            optional (language='embedding')
    task_index: torch.Tensor    # [B] long                 optional; lets the val "random context" avoid same-task
    # optional explicit wrong-task context for the adherence loss (same shapes as ctx_*)
    neg_ctx_feats: torch.Tensor
    neg_ctx_proprio: torch.Tensor
    neg_ctx_actions: torch.Tensor
    neg_ctx_mask: torch.Tensor


# source key -> Batch key: data.icl_collate's names, plus the Batch names themselves (synthetic loader).
DATA_KEY_MAP = {k: k for k in Batch.__annotations__}
DATA_KEY_MAP.update(feats="obs_feats", ctx_step_mask="ctx_mask")   # icl_collate: ctx_step_mask is False at padded demos too


def adapt_batch(raw: dict, device="cpu") -> Batch:
    """Convert whatever data.py yields (dict of arrays/tensors) into a Batch on `device`."""
    out = {}
    for src, dst in DATA_KEY_MAP.items():
        if src not in raw or raw[src] is None:
            continue
        v = raw[src]
        v = torch.from_numpy(np.asarray(v)) if not torch.is_tensor(v) else v
        if dst.endswith("mask"):
            v = v.bool()
        elif dst == "task_index":
            v = v.long()
        else:
            v = v.float()
        out[dst] = v.to(device, non_blocking=True)
    return Batch(**out)


def batch_ctx(b: Batch, prefix="ctx_") -> Optional[CtxTensors]:
    if prefix + "feats" not in b:
        return None
    return CtxTensors(b[prefix + "feats"], b[prefix + "proprio"], b[prefix + "actions"], b[prefix + "mask"])


def wrong_ctx(b: Batch) -> CtxTensors:
    """Another example's context, preferring one from a different task when task_index is known."""
    ctx = batch_ctx(b)
    B = ctx.mask.shape[0]
    if "task_index" not in b or B < 2:
        return ctx.roll(1)
    t = b["task_index"]
    perm = torch.roll(torch.arange(B, device=t.device), 1)
    for i in range(B):                       # small B; fix same-task pairs greedily
        if t[perm[i]] == t[i]:
            other = (t != t[i]).nonzero().flatten()
            if len(other):
                perm[i] = other[torch.randint(len(other), (1,)).item()]
    return ctx.index(perm)


# ----------------------------------------------------------------------------------------------------
# Synthetic data: target chunk = actions of the context demo (only the context reveals the task)
# ----------------------------------------------------------------------------------------------------
def synthetic_copy_batch(B, K=2, M=8, feat_dim=32, gen: Optional[torch.Generator] = None, n_tasks=None) -> Batch:
    """Each example draws a task = one constant action vector a in [-1,1]^A. Context demos carry a
    (plus small noise) as their actions; the target chunk is a. Query observations are pure noise, so
    without reading the context the best constant prediction is the mean. Context feats/proprio are noise."""
    g = gen
    A = ACTION_DIM
    if n_tasks is None:
        a = torch.rand(B, A, generator=g) * 2 - 1
        task = torch.arange(B)
    else:
        bank = torch.rand(n_tasks, A, generator=torch.Generator().manual_seed(1234)) * 2 - 1
        task = torch.randint(n_tasks, (B,), generator=g)
        a = bank[task]
    lengths = torch.randint(M // 2, M + 1, (B, K), generator=g)
    ctx_mask = torch.arange(M)[None, None] < lengths[..., None]
    return Batch(
        obs_feats=torch.randn(B, N_VIEWS, feat_dim, generator=g),
        proprio=torch.randn(B, PROPRIO_DIM, generator=g) * 0.1,
        actions=a[:, None].expand(B, CHUNK, A).clone(),
        action_mask=torch.ones(B, CHUNK, dtype=torch.bool),
        ctx_feats=torch.randn(B, K, M, N_VIEWS, feat_dim, generator=g),
        ctx_proprio=torch.randn(B, K, M, PROPRIO_DIM, generator=g) * 0.1,
        ctx_actions=(a[:, None, None] + 0.02 * torch.randn(B, K, M, A, generator=g)).clamp(-1, 1),
        ctx_mask=ctx_mask,
        task_index=task,
    )


class SyntheticLoader:
    def __init__(self, batch_size, k, m, feat_dim, seed, n_batches=None, n_tasks=32):
        self.args = (batch_size, k, m, feat_dim)
        self.seed, self.n_batches, self.n_tasks = seed, n_batches, n_tasks

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        i = 0
        while self.n_batches is None or i < self.n_batches:
            B, K, M, D = self.args
            yield synthetic_copy_batch(B, K, M, D, g, self.n_tasks)
            i += 1


# ----------------------------------------------------------------------------------------------------
# Data wiring
# ----------------------------------------------------------------------------------------------------
def split_holdout(demos, n):
    """-> (train, held): the last n demos (by demo_index) of every task are held out."""
    if n <= 0:
        return list(demos), []
    by_task = {}
    for d in demos:
        by_task.setdefault((d.suite, d.task_name), []).append(d)
    train, held = [], []
    for key, ds in by_task.items():
        ds = sorted(ds, key=lambda d: d.demo_index)
        if len(ds) <= n:
            raise ValueError(f"task {key} has {len(ds)} demos, cannot hold out {n}")
        train += ds[:-n]
        held += ds[-n:]
    return train, held


class FixedBatches:
    """n_batches batches drawn with a fixed seed: the same validation examples every time it is iterated."""

    def __init__(self, ds, batch_size, n_batches, seed):
        self.ds, self.B, self.n, self.seed = ds, batch_size, n_batches, seed

    def __iter__(self):
        from vla_icl.data import icl_collate
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n):
            idx = rng.integers(0, len(self.ds), self.B)
            yield icl_collate([self.ds.sample(int(i), rng) for i in idx])


def build_data(args, cfg: PolicyConfig):
    """-> (train_iterable, val_iterable) yielding raw dicts that adapt_batch understands.
    The real train loader carries .norm_stats (from the training demos) for the policy."""
    if args.synthetic:
        return (SyntheticLoader(args.batch_size, args.k, cfg.ctx_steps, cfg.feat_dim, args.seed),
                SyntheticLoader(args.batch_size, args.k, cfg.ctx_steps, cfg.feat_dim, 10_000 + args.seed,
                                n_batches=args.val_batches))
    from vla_icl import data
    demos = data.load_store(data.store_path(args.data_root, SPLIT_SUITE), tasks=set(TRAIN_TASKS))
    if not demos:
        raise ValueError(f"no training-task demos in {data.store_path(args.data_root, SPLIT_SUITE)}")
    if demos[0].feats.shape[-1] != cfg.feat_dim:
        raise ValueError(f"store feat_dim {demos[0].feats.shape[-1]} != --feat-dim {cfg.feat_dim}")
    train_demos, held = split_holdout(demos, args.holdout_demos)
    with open(os.path.join(args.out, "holdout_demos.json"), "w") as f:
        json.dump({"holdout_demos": args.holdout_demos, "keys": [d.key for d in held]}, f, indent=1)
    window = cfg.ctx_steps if cfg.ctx_sampling == "window" else None
    kw = dict(k_max=args.k if cfg.mechanism != "none" else 0, p_same=args.p_same, window=window,
              window_align=cfg.ctx_window_align, ctx_stride=cfg.ctx_window_stride, chunk=cfg.chunk,
              stats=None, ctx_steps=cfg.ctx_steps)    # stats=None: the policy normalises, not the dataset
    train_ds = data.ICLDataset(train_demos, **kw)
    val_ds = data.ICLDataset(held or train_demos, **kw)
    if not held:
        print("warning: no --holdout-demos, validation uses training demos")
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                           num_workers=args.num_workers, collate_fn=data.icl_collate,
                                           persistent_workers=args.num_workers > 0)
    st = data.compute_norm_stats(train_demos)
    train_dl.norm_stats = dict(action_mean=st["actions"]["mean"], action_std=st["actions"]["std"],
                               proprio_mean=st["proprio"]["mean"], proprio_std=st["proprio"]["std"])
    return train_dl, FixedBatches(val_ds, args.batch_size, args.val_batches, 10_000 + args.seed)


def estimate_norm_stats(loader: Iterable, n_batches=50):
    acts, props = [], []
    for i, raw in enumerate(loader):
        b = adapt_batch(raw)
        acts.append(b["actions"][b["action_mask"]].reshape(-1, b["actions"].shape[-1]))
        props.append(b["proprio"])
        if i + 1 >= n_batches:
            break
    a, p = torch.cat(acts), torch.cat(props)
    return dict(action_mean=a.mean(0), action_std=a.std(0), proprio_mean=p.mean(0), proprio_std=p.std(0))


def infinite(loader):
    while True:
        yielded = False
        for x in loader:
            yielded = True
            yield x
        if not yielded:
            raise RuntimeError("empty loader")


# ----------------------------------------------------------------------------------------------------
# Train / eval
# ----------------------------------------------------------------------------------------------------
def cosine_lambda(warmup, total, min_ratio=0.05):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return f


def _losses(model, b, ctx):
    return model.sample_loss(b["obs_feats"], b["proprio"], b["actions"], b["action_mask"], ctx, b.get("lang_emb"))


@torch.no_grad()
def evaluate(model: ICLPolicy, loader, device, amp_dtype=None, max_batches=None):
    """Mean val loss with the right context, a wrong (other-example, other-task when known) context, and none."""
    model.eval()
    sums, n = {"val_right": 0.0, "val_random": 0.0, "val_noctx": 0.0}, 0
    for i, raw in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        b = adapt_batch(raw, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            ctx = batch_ctx(b)
            B = b["actions"].shape[0]
            sums["val_right"] += _losses(model, b, ctx).float().sum().item()
            sums["val_random"] += _losses(model, b, wrong_ctx(b) if ctx is not None else None).float().sum().item()
            sums["val_noctx"] += _losses(model, b, None).float().sum().item()
        n += B
    model.train()
    out = {k: v / max(n, 1) for k, v in sums.items()}
    out["val_gap"] = out["val_random"] - out["val_right"]
    return out


def save_checkpoint(path, model, opt, sched, step, args, best):
    ck = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
              policy_config=model.cfg.to_dict(), train_args=vars(args), best_val=best,
              rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                       cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def policy_config_from_args(args) -> PolicyConfig:
    return PolicyConfig(mechanism=args.mechanism, feat_dim=args.feat_dim, d_model=args.d_model,
                        n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout, head=args.head,
                        language=args.language, lang_dim=args.lang_dim, k_max=max(args.k, args.k_max),
                        ctx_steps=args.ctx_steps, ctx_max_steps=max(args.ctx_steps, 64), ctx_sampling=args.ctx_sampling,
                        ctx_window_stride=args.ctx_window_stride, ctx_window_align=args.ctx_window_align,
                        ctx_encoder_layers=args.ctx_encoder_layers, n_latents=args.n_latents,
                        adherence_lambda=args.adherence_lambda, adherence_margin=args.adherence_margin)


def train(args):
    os.makedirs(args.out, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = torch.bfloat16 if (args.bf16 and device.type == "cuda") else None
    ckpt_path = os.path.join(args.out, "last.pt")
    resume = os.path.exists(ckpt_path) and not args.no_resume

    if resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = PolicyConfig.from_dict(ck["policy_config"])
    else:
        cfg = policy_config_from_args(args)
    model = ICLPolicy(cfg).to(device)
    train_dl, val_dl = build_data(args, cfg)

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "emb" not in n and "queries" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "emb" not in n and "queries" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(args.warmup, args.steps))
    step, best = 0, float("inf")

    if resume:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best = ck["step"], ck.get("best_val", best)
        r = ck["rng"]
        torch.set_rng_state(r["torch"]); np.random.set_state(r["numpy"]); random.setstate(r["python"])
        if r.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["cuda"])
        print(f"resumed from {ckpt_path} at step {step}")
    else:
        stats = getattr(train_dl, "norm_stats", None) or estimate_norm_stats(train_dl, args.norm_batches)
        model.set_norm_stats(**{k: stats[k] for k in ("action_mean", "action_std", "proprio_mean", "proprio_std")})

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"policy_config": cfg.to_dict(), "train_args": vars(args),
                   "params": model.param_breakdown()}, f, indent=2)
    print(f"mechanism={cfg.mechanism} params={model.param_breakdown()} device={device} amp={amp_dtype}")

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    it = infinite(train_dl)
    model.train()
    t0 = time.time()
    try:
        while step < args.steps:
            b = adapt_batch(next(it), device)
            ctx = batch_ctx(b) if cfg.mechanism != "none" else None
            neg = batch_ctx(b, "neg_ctx_")
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model.compute_loss(b["obs_feats"], b["proprio"], b["actions"], b["action_mask"], ctx,
                                         b.get("lang_emb"), neg_ctx=neg)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            step += 1

            if step % args.log_every == 0:
                rec = {"step": step, "lr": sched.get_last_lr()[0], "grad_norm": gnorm.item(),
                       "sec_per_step": (time.time() - t0) / args.log_every,
                       **{k: v.item() for k, v in out.items()}}
                if cfg.mechanism == "xattn":
                    rec["xattn_gate_mean"] = float(np.mean([m.gate_value().item() for m in model.xattn.values()]))
                print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
                t0 = time.time()
            if step % args.val_every == 0 or step == args.steps:
                v = evaluate(model, val_dl, device, amp_dtype, args.val_batches)
                rec = {"step": step, **v}
                print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
                if v["val_right"] < best:
                    best = v["val_right"]
                    save_checkpoint(os.path.join(args.out, "best.pt"), model, opt, sched, step, args, best)
            if step % args.save_every == 0:
                save_checkpoint(ckpt_path, model, opt, sched, step, args, best)
    finally:
        save_checkpoint(ckpt_path, model, opt, sched, step, args, best)
        log.close()
    return model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--mechanism", choices=MECHANISMS, default="none")
    p.add_argument("--data-root", default="data")
    p.add_argument("--synthetic", action="store_true", help="context-copy toy task, no data needed")
    p.add_argument("--holdout-demos", "--holdout_demos", dest="holdout_demos", type=int, default=0,
                   help="leave out the last N demos of every training task (validation / label queries)")
    p.add_argument("--p-same", type=float, default=0.9, help="share of contexts drawn from the query's own task")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=2)
    # model
    p.add_argument("--feat-dim", type=int, default=384)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--head", default="l1")
    p.add_argument("--language", choices=("off", "placeholder", "embedding"), default="off")
    p.add_argument("--lang-dim", type=int, default=384)
    p.add_argument("--k", type=int, default=4, help="demos per context")
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--ctx-steps", type=int, default=16)
    p.add_argument("--ctx-sampling", choices=("uniform", "window"), default="uniform")
    p.add_argument("--ctx-window-stride", type=int, default=1)
    p.add_argument("--ctx-window-align", choices=("center", "start"), default="center")
    p.add_argument("--ctx-encoder-layers", type=int, default=None)
    p.add_argument("--n-latents", type=int, default=16)
    p.add_argument("--adherence-lambda", type=float, default=0.0)
    p.add_argument("--adherence-margin", type=float, default=0.01)
    # optimisation
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--norm-batches", type=int, default=50)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-batches", type=int, default=50)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
