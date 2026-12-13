"""One policy class, four ways for retrieved demos to enter it (vla_icl epic vla-1ou).

Everything except the context pathway is shared across mechanisms: the same input projections, the same
12-layer transformer backbone, the same action-query tokens and the same L1 head on normalised actions.

  none        behaviour cloning; the context is ignored.
  interleaved context step tokens (obs views + proprio + action per step) are prepended to the backbone
              sequence. Block mask: the query tokens attend to the context, the context never attends to
              the query.
  xattn       context step tokens become a memory; every `xattn_every`-th backbone layer is preceded by a
              tanh-gated cross-attention to it (gate starts at 0, as in Flamingo).
  compressed  a Perceiver resampler turns each demo into `n_latents` tokens, which are prepended as in
              interleaved.

All context mechanisms first run the context step tokens through a small per-demo transformer encoder.
Its depth defaults per mechanism (see CTX_ENCODER_LAYERS_DEFAULT) so the total parameter count is close
across the three context mechanisms.

Inputs to the model are in raw units (features as cached, proprio and actions as in LIBERO); the policy
normalises internally with stats stored as buffers, so a checkpoint carries its own normalisation.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vla_icl.schema import ACTION_DIM, CHUNK, N_VIEWS, PROPRIO_DIM, Context

MECHANISMS = ("none", "interleaved", "xattn", "compressed")
# Per-mechanism default depth of the context encoder, chosen so the context pathway costs about the
# same number of parameters (~7M at d=384) in every context mechanism:
#   interleaved: 4 encoder layers
#   xattn:       2 encoder layers + 6 gated cross-attention blocks
#   compressed:  2 encoder layers + 2 resampler layers
CTX_ENCODER_LAYERS_DEFAULT = {"none": 0, "interleaved": 4, "xattn": 2, "compressed": 2}


@dataclass
class PolicyConfig:
    mechanism: str = "none"
    feat_dim: int = 384              # frozen encoder feature size (dinov2_vits14 -> 384)
    d_model: int = 384
    n_layers: int = 12
    n_heads: int = 6
    ff_mult: int = 4
    dropout: float = 0.1
    head: str = "l1"                 # key into HEADS
    language: str = "off"            # off | placeholder | embedding
    lang_dim: int = 384              # size of the frozen sentence embedding when language == "embedding"
    # context
    k_max: int = 8                   # max demos in context (size of the demo-index table)
    ctx_steps: int = 16              # M: steps kept per demo
    ctx_max_steps: int = 64          # size of the step-position table (>= ctx_steps)
    ctx_sampling: str = "uniform"    # uniform (whole demo, M evenly spaced steps) | window (time-aligned)
    ctx_window_stride: int = 1       # stride inside the time-aligned window
    ctx_window_align: str = "center" # center: window centred on the aligned step | start: window begins there
    ctx_encoder_layers: Optional[int] = None   # None -> CTX_ENCODER_LAYERS_DEFAULT[mechanism]
    demo_index_embedding: bool = True
    xattn_every: int = 2
    xattn_gate_scale: float = 10.0   # gate = tanh(scale * g), g init 0; scale speeds the gate's opening under Adam
    n_latents: int = 16
    resampler_layers: int = 2
    # adherence loss (RA-VLA 2608.25585): L = L_rel + lambda * max(0, m - (L_irrel - L_rel))
    adherence_lambda: float = 0.0
    adherence_margin: float = 0.01
    # fixed by schema.py
    n_views: int = N_VIEWS
    proprio_dim: int = PROPRIO_DIM
    action_dim: int = ACTION_DIM
    chunk: int = CHUNK

    def __post_init__(self):
        assert self.mechanism in MECHANISMS, self.mechanism
        assert self.language in ("off", "placeholder", "embedding"), self.language
        assert self.ctx_sampling in ("uniform", "window"), self.ctx_sampling
        assert self.ctx_window_align in ("center", "start"), self.ctx_window_align
        assert self.ctx_max_steps >= self.ctx_steps
        if self.ctx_encoder_layers is None:
            self.ctx_encoder_layers = CTX_ENCODER_LAYERS_DEFAULT[self.mechanism]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in names})


# ----------------------------------------------------------------------------------------------------
# Context tensors and subsampling (shared with data.py so training and test time pick the same steps)
# ----------------------------------------------------------------------------------------------------
@dataclass
class CtxTensors:
    feats: torch.Tensor      # [B, K, M, N_VIEWS, D]
    proprio: torch.Tensor    # [B, K, M, P]
    actions: torch.Tensor    # [B, K, M, A]
    mask: torch.Tensor       # [B, K, M] bool, True = real step

    def to(self, device):
        return CtxTensors(self.feats.to(device), self.proprio.to(device), self.actions.to(device),
                          self.mask.to(device))

    def roll(self, shifts=1):
        """Context of another batch element: the cheap 'wrong context' for the adherence loss and val gap."""
        return CtxTensors(*(t.roll(shifts, dims=0) for t in (self.feats, self.proprio, self.actions, self.mask)))

    def index(self, idx):
        return CtxTensors(self.feats[idx], self.proprio[idx], self.actions[idx], self.mask[idx])


def aligned_step(t: int, T_ref: int, T_ctx: int) -> int:
    """Step of a context demo at the same progress t / T_ref as the query."""
    return int(min(T_ctx - 1, round(t / max(T_ref, 1) * T_ctx)))


def reference_length(lengths) -> int:
    """Expected query length used for time alignment: the mean length of the context demos. The true query
    length is unknown at test time, so training uses this same estimate."""
    lengths = list(lengths)
    return int(round(float(np.mean(lengths)))) if lengths else 1


def subsample_indices(T: int, M: Optional[int], mode: str = "uniform", t: int = 0, stride: int = 1,
                      T_ref: Optional[int] = None, align: str = "center") -> np.ndarray:
    """Which steps of a length-T context demo go into the context. The ONE rule used both by data.ICLDataset
    (training) and by context_to_tensors (test time and labelling).
    uniform: M evenly spaced steps over the whole demo (all T if T <= M); M=None: every stride-th step.
    window:  up to M steps with the given stride around the aligned step aligned_step(t, T_ref, T)
             (T_ref=None aligns by raw step index); align='center' centres the window on it, 'start' begins there.
             The window is shifted to stay inside the demo."""
    if T <= 0:
        return np.zeros(0, dtype=np.int64)
    if mode == "uniform":
        if M is None:
            return np.arange(0, T, stride)
        if T <= M:
            return np.arange(T)
        return np.unique(np.linspace(0, T - 1, M).round().astype(np.int64))
    if mode == "window":
        c = aligned_step(t, T_ref, T) if T_ref is not None else int(min(t, T - 1))
        span = (M - 1) * stride + 1
        start = c - span // 2 if align == "center" else c
        start = int(np.clip(start, 0, max(T - span, 0)))
        return np.arange(start, min(start + span, T), stride)[:M]
    raise ValueError(mode)


def context_indices(demos, M: int, mode: str = "uniform", t: int = 0, stride: int = 1,
                    align: str = "center") -> list:
    """subsample_indices for every demo of a context, with T_ref = reference_length of the context."""
    T_ref = reference_length(len(d.actions) for d in demos)
    return [subsample_indices(len(d.actions), M, mode, t, stride, T_ref, align) for d in demos]


def context_to_tensors(context: Optional[Context], M: int, k_max: int, feat_dim: int,
                       mode: str = "uniform", t: int = 0, stride: int = 1, align: str = "center",
                       indices: Optional[list] = None) -> CtxTensors:
    """Pack a schema.Context into padded [1, K, M, ...] tensors (K = min(len(demos), k_max), at least 1).
    Raw units: the policy normalises proprio and actions itself."""
    demos = list(context.demos)[:k_max] if context is not None else []
    if indices is None:
        indices = context_indices(demos, M, mode, t, stride, align)
    K = max(len(demos), 1)
    feats = np.zeros((1, K, M, N_VIEWS, feat_dim), np.float32)
    prop = np.zeros((1, K, M, PROPRIO_DIM), np.float32)
    act = np.zeros((1, K, M, ACTION_DIM), np.float32)
    mask = np.zeros((1, K, M), bool)
    for k, (d, idx) in enumerate(zip(demos, indices)):
        n = len(idx)
        feats[0, k, :n] = d.feats[idx].astype(np.float32)
        prop[0, k, :n] = d.proprio[idx]
        act[0, k, :n] = d.actions[idx]
        mask[0, k, :n] = True
    return CtxTensors(torch.from_numpy(feats), torch.from_numpy(prop), torch.from_numpy(act),
                      torch.from_numpy(mask))


def cat_ctx(ctxs: list) -> CtxTensors:
    """Concatenate CtxTensors along the batch, zero-padding the demo dimension K to the largest."""
    K = max(c.mask.shape[1] for c in ctxs)

    def pad(x):
        if x.shape[1] == K:
            return x
        return torch.cat([x, x.new_zeros((x.shape[0], K - x.shape[1], *x.shape[2:]))], 1)
    return CtxTensors(*(torch.cat([pad(getattr(c, n)) for c in ctxs], 0)
                        for n in ("feats", "proprio", "actions", "mask")))


# ----------------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.h, self.dropout = n_heads, dropout
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, mem=None, mask=None):
        """x [N,S,d], mem [N,T,d] (defaults to x), mask bool broadcastable to [N,h,S,T], True = may attend."""
        mem = x if mem is None else mem
        N, S, d = x.shape
        q = self.q(x).view(N, S, self.h, -1).transpose(1, 2)
        k, v = self.kv(mem).view(N, mem.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(N, S, d))


class FeedForward(nn.Sequential):
    def __init__(self, d, mult, dropout):
        super().__init__(nn.Linear(d, mult * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(mult * d, d))


class Block(nn.Module):
    """Pre-LN transformer block."""

    def __init__(self, d, n_heads, ff_mult, dropout):
        super().__init__()
        self.n1, self.attn = nn.LayerNorm(d), Attention(d, n_heads, dropout)
        self.n2, self.ff = nn.LayerNorm(d), FeedForward(d, ff_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.n1(x), mask=mask))
        return x + self.drop(self.ff(self.n2(x)))


class GatedCrossAttention(nn.Module):
    """Flamingo-style: x + tanh(s*g) * XAttn(LN(x), memory), g initialised at 0 so training starts as BC.
    With Adam, the scale s acts like an s-times learning rate on the gate alone; at s=1 the gate opens so
    slowly (about lr per step) that short runs barely use the context."""

    def __init__(self, d, n_heads, dropout, gate_scale=1.0):
        super().__init__()
        self.nx, self.nm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, n_heads, dropout)
        self.gate = nn.Parameter(torch.zeros(1))
        self.gate_scale = gate_scale

    def gate_value(self):
        return torch.tanh(self.gate_scale * self.gate)

    def forward(self, x, mem, mem_mask):
        return x + self.gate_value() * self.attn(self.nx(x), self.nm(mem), mask=mem_mask[:, None, None, :])


class PerceiverResampler(nn.Module):
    """L learned latents cross-attend to one demo's tokens (keys = demo tokens + latents, as in Flamingo)."""

    def __init__(self, d, n_heads, ff_mult, dropout, n_latents, n_layers):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(n_latents, d) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleList([nn.LayerNorm(d), nn.LayerNorm(d), Attention(d, n_heads, dropout),
                                               nn.LayerNorm(d), FeedForward(d, ff_mult, dropout)]))
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        """x [N,S,d], mask [N,S] -> [N,L,d]"""
        N = x.shape[0]
        lat = self.latents.expand(N, -1, -1)
        kv_mask = torch.cat([mask, torch.ones(N, lat.shape[1], dtype=torch.bool, device=x.device)], 1)
        for nx, nl, attn, nf, ff in self.layers:
            q = nl(lat)
            lat = lat + attn(q, torch.cat([nx(x), q], 1), mask=kv_mask[:, None, None, :])
            lat = lat + ff(nf(lat))
        return self.out_norm(lat)


# ----------------------------------------------------------------------------------------------------
# Heads (swappable; diffusion / flow heads can be added later with the same two methods)
# ----------------------------------------------------------------------------------------------------
class L1Head(nn.Module):
    """Direct regression of the normalised action chunk, L1 loss (ACT, OpenVLA-OFT)."""
    p = 1

    def __init__(self, d, action_dim):
        super().__init__()
        self.proj = nn.Linear(d, action_dim)

    def predict(self, h):                      # h [B, CHUNK, d] -> [B, CHUNK, A] normalised
        return self.proj(h)

    def loss(self, h, target, mask):           # per-sample loss [B]; mask [B, CHUNK] bool
        err = (self.predict(h) - target).abs().pow(self.p).mean(-1)
        m = mask.float()
        return (err * m).sum(-1) / m.sum(-1).clamp(min=1.0)


class MSEHead(L1Head):
    p = 2


HEADS = {"l1": L1Head, "mse": MSEHead}


# ----------------------------------------------------------------------------------------------------
# Policy
# ----------------------------------------------------------------------------------------------------
class ICLPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        d, A, P, V = cfg.d_model, cfg.action_dim, cfg.proprio_dim, cfg.n_views
        drop = cfg.dropout

        # normalisation stats (raw -> normalised); set with set_norm_stats before training
        self.register_buffer("action_mean", torch.zeros(A))
        self.register_buffer("action_std", torch.ones(A))
        self.register_buffer("proprio_mean", torch.zeros(P))
        self.register_buffer("proprio_std", torch.ones(P))

        # shared input projections (used for both query and context observations)
        self.feat_in = nn.Sequential(nn.LayerNorm(cfg.feat_dim), nn.Linear(cfg.feat_dim, d))
        self.proprio_in = nn.Linear(P, d)
        self.view_emb = nn.Parameter(torch.randn(V, d) * 0.02)
        self.proprio_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(cfg.chunk, d) * 0.02)
        if cfg.language == "placeholder":
            self.lang_token = nn.Parameter(torch.randn(d) * 0.02)
        elif cfg.language == "embedding":
            self.lang_in = nn.Linear(cfg.lang_dim, d)

        self.blocks = nn.ModuleList([Block(d, cfg.n_heads, cfg.ff_mult, drop) for _ in range(cfg.n_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.head = HEADS[cfg.head](d, A)

        mech = cfg.mechanism
        if mech != "none":
            self.action_in = nn.Linear(A, d)
            self.ctx_type_emb = nn.Parameter(torch.randn(3, d) * 0.02)   # obs-view / proprio / action slot
            self.ctx_step_emb = nn.Parameter(torch.randn(cfg.ctx_max_steps, d) * 0.02)
            if cfg.demo_index_embedding:
                self.ctx_demo_emb = nn.Parameter(torch.randn(cfg.k_max, d) * 0.02)
            self.ctx_encoder = nn.ModuleList([Block(d, cfg.n_heads, cfg.ff_mult, drop)
                                              for _ in range(cfg.ctx_encoder_layers)])
            self.ctx_norm = nn.LayerNorm(d)
            self.ctx_marker = nn.Parameter(torch.randn(d) * 0.02)          # "this token is context"
        if mech == "xattn":
            self.xattn = nn.ModuleDict({str(i): GatedCrossAttention(d, cfg.n_heads, drop, cfg.xattn_gate_scale)
                                        for i in range(cfg.n_layers) if i % cfg.xattn_every == 0})
            self.null_mem = nn.Parameter(torch.randn(1, d) * 0.02)          # always-valid memory slot
        if mech == "compressed":
            self.resampler = PerceiverResampler(d, cfg.n_heads, cfg.ff_mult, drop, cfg.n_latents,
                                                cfg.resampler_layers)
        self.apply(self._init)

        # runtime state (reset/act)
        self._mem = None
        self._mem_key = None
        self._lang = None
        self._ctx_context = None
        self._t = 0
        self.lang_encoder: Optional[Callable[[str], np.ndarray]] = None   # needed when language == "embedding"

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ normalisation
    def set_norm_stats(self, action_mean, action_std, proprio_mean, proprio_std, min_std=1e-2):
        for name, v in (("action_mean", action_mean), ("action_std", action_std),
                        ("proprio_mean", proprio_mean), ("proprio_std", proprio_std)):
            v = torch.as_tensor(np.asarray(v), dtype=torch.float32)
            if name.endswith("std"):
                v = v.clamp(min=min_std)
            getattr(self, name).copy_(v)

    def norm_actions(self, a):
        return (a - self.action_mean) / self.action_std

    def denorm_actions(self, a):
        return a * self.action_std + self.action_mean

    def norm_proprio(self, p):
        return (p - self.proprio_mean) / self.proprio_std

    # ------------------------------------------------------------------ context
    def encode_context(self, ctx: Optional[CtxTensors]):
        """-> (tokens [B,S,d], mask [B,S] bool) or None. Depends only on the context, so it can be cached."""
        cfg = self.cfg
        if cfg.mechanism == "none" or ctx is None:
            return None
        B, K, M = ctx.mask.shape
        assert K <= cfg.k_max and M <= cfg.ctx_max_steps, (K, M)
        d = cfg.d_model
        view = self.feat_in(ctx.feats.float()) + self.view_emb + self.ctx_type_emb[0]           # [B,K,M,V,d]
        prop = self.proprio_in(self.norm_proprio(ctx.proprio.float())) + self.ctx_type_emb[1]   # [B,K,M,d]
        act = self.action_in(self.norm_actions(ctx.actions.float())) + self.ctx_type_emb[2]     # [B,K,M,d]
        tok = torch.cat([view, prop[:, :, :, None], act[:, :, :, None]], 3)                     # [B,K,M,Ts,d]
        tok = tok + self.ctx_step_emb[:M, None] + self.ctx_marker
        if cfg.demo_index_embedding:
            tok = tok + self.ctx_demo_emb[:K, None, None]
        Ts = tok.shape[3]
        x = tok.reshape(B * K, M * Ts, d)
        m = ctx.mask.bool()[..., None].expand(B, K, M, Ts).reshape(B * K, M * Ts)
        enc_mask = _self_mask(m)
        for blk in self.ctx_encoder:
            x = blk(x, mask=enc_mask)
        x = self.ctx_norm(x)
        if cfg.mechanism == "compressed":
            lat = self.resampler(x, m).view(B, K, cfg.n_latents, d)
            if cfg.demo_index_embedding:
                lat = lat + self.ctx_demo_emb[:K, None]
            demo_valid = ctx.mask.bool().any(-1)                                               # [B,K]
            return lat.reshape(B, K * cfg.n_latents, d), demo_valid[..., None].expand(B, K, cfg.n_latents).reshape(B, -1)
        return x.reshape(B, K * M * Ts, d), m.reshape(B, K * M * Ts)

    # ------------------------------------------------------------------ forward
    def _query_tokens(self, obs_feats, proprio, lang_emb=None):
        B = obs_feats.shape[0]
        parts = []
        if self.cfg.language == "placeholder":
            parts.append(self.lang_token.expand(B, 1, -1))
        elif self.cfg.language == "embedding":
            assert lang_emb is not None, "language='embedding' needs lang_emb"
            parts.append(self.lang_in(lang_emb.float())[:, None])
        parts.append(self.feat_in(obs_feats.float()) + self.view_emb)
        parts.append((self.proprio_in(self.norm_proprio(proprio.float())) + self.proprio_emb)[:, None])
        parts.append(self.action_queries.expand(B, -1, -1))
        return torch.cat(parts, 1)

    def forward_hidden(self, obs_feats, proprio, memory=None, lang_emb=None):
        """-> hidden states of the action queries [B, CHUNK, d]."""
        cfg = self.cfg
        q = self._query_tokens(obs_feats, proprio, lang_emb)
        B, Sq, d = q.shape
        mask, mem, mem_mask = None, None, None
        if memory is not None and cfg.mechanism in ("interleaved", "compressed"):
            c, cm = memory
            Sc = c.shape[1]
            x = torch.cat([c, q], 1)
            keys = torch.cat([cm, torch.ones(B, Sq, dtype=torch.bool, device=q.device)], 1)   # [B,S]
            S = Sc + Sq
            is_ctx_key = torch.arange(S, device=q.device) < Sc
            # query rows: every valid key; context rows: valid context keys only (never the query)
            row_ok = torch.where(is_ctx_key[:, None], is_ctx_key[None, :], torch.ones(S, S, dtype=torch.bool, device=q.device))
            mask = (row_ok[None] & keys[:, None, :]) | torch.eye(S, dtype=torch.bool, device=q.device)[None]
            mask = mask[:, None]
        else:
            x = q
        if cfg.mechanism == "xattn":
            null = self.null_mem.expand(B, -1, -1)
            ones = torch.ones(B, 1, dtype=torch.bool, device=q.device)
            if memory is None:
                mem, mem_mask = null, ones
            else:
                mem, mem_mask = torch.cat([null, memory[0]], 1), torch.cat([ones, memory[1]], 1)
        for i, blk in enumerate(self.blocks):
            if mem is not None and str(i) in self.xattn:
                x = self.xattn[str(i)](x, mem, mem_mask)
            x = blk(x, mask=mask)
        return self.out_norm(x[:, -cfg.chunk:])

    def forward(self, obs_feats, proprio, ctx: Optional[CtxTensors] = None, lang_emb=None):
        """Normalised action chunk [B, CHUNK, A]."""
        return self.head.predict(self.forward_hidden(obs_feats, proprio, self.encode_context(ctx), lang_emb))

    @torch.no_grad()
    def predict(self, obs_feats, proprio, ctx=None, lang_emb=None):
        """De-normalised action chunk [B, CHUNK, A]."""
        return self.denorm_actions(self.forward(obs_feats, proprio, ctx, lang_emb)).clamp(-1, 1)

    def sample_loss(self, obs_feats, proprio, target, target_mask, ctx=None, lang_emb=None):
        """Per-sample head loss [B]; target in raw units."""
        h = self.forward_hidden(obs_feats, proprio, self.encode_context(ctx), lang_emb)
        return self.head.loss(h, self.norm_actions(target.float()), target_mask.bool())

    def compute_loss(self, obs_feats, proprio, target, target_mask, ctx=None, lang_emb=None, neg_ctx=None):
        """Training objective. With adherence_lambda > 0 (and a context mechanism), adds the RA-VLA hinge
        max(0, margin - (L_irrel - L_rel)); the wrong context defaults to another batch element's context."""
        cfg = self.cfg
        l_rel = self.sample_loss(obs_feats, proprio, target, target_mask, ctx, lang_emb)
        out = {"l_rel": l_rel.mean().detach()}
        loss = l_rel.mean()
        if cfg.adherence_lambda > 0 and cfg.mechanism != "none" and ctx is not None:
            neg = neg_ctx if neg_ctx is not None else ctx.roll(1)
            l_irrel = self.sample_loss(obs_feats, proprio, target, target_mask, neg, lang_emb)
            adhere = F.relu(cfg.adherence_margin - (l_irrel - l_rel)).mean()
            loss = loss + cfg.adherence_lambda * adhere
            out.update(l_irrel=l_irrel.mean().detach(), adhere=adhere.detach())
        out["loss"] = loss
        return out

    # ------------------------------------------------------------------ runtime interface (schema.py)
    def _device(self):
        return self.action_mean.device

    def reset(self, context: Optional[Context], language: str) -> None:
        """Called once per episode. Caches the language and the encoded context (re-encoded in act() only when
        ctx_sampling='window' and a window moved)."""
        cfg = self.cfg
        self.eval()
        self._t = 0
        self._ctx_context = context if (context is not None and len(context.demos) > 0) else None
        self._lang = None
        if cfg.language == "embedding":
            assert self.lang_encoder is not None, "set policy.lang_encoder (str -> np.ndarray[lang_dim])"
            self._lang = torch.as_tensor(np.asarray(self.lang_encoder(language)), dtype=torch.float32,
                                         device=self._device())[None]
        self._mem, self._mem_key = None, None
        self._memory(0)

    def set_step(self, t: int) -> None:
        """Tell the policy the episode step of the next act() call (rollout.py does this, since act() is called
        once per chunk, not once per step). Only ctx_sampling='window' uses it."""
        self._t = int(t)

    @torch.no_grad()
    def _memory(self, t):
        """Encoded context for step t, re-encoded only when the selected steps change (never, for uniform)."""
        cfg = self.cfg
        if cfg.mechanism == "none" or self._ctx_context is None:
            return None
        demos = list(self._ctx_context.demos)[:cfg.k_max]
        idx = context_indices(demos, cfg.ctx_steps, cfg.ctx_sampling, t, cfg.ctx_window_stride, cfg.ctx_window_align)
        key = tuple(tuple(i.tolist()) for i in idx)
        if key != self._mem_key:
            ctx = context_to_tensors(Context(demos, []), cfg.ctx_steps, cfg.k_max, cfg.feat_dim, indices=idx)
            self._mem, self._mem_key = self.encode_context(ctx.to(self._device())), key
        return self._mem

    def _ctx(self, context, t):
        cfg = self.cfg
        return context_to_tensors(context, cfg.ctx_steps, cfg.k_max, cfg.feat_dim, cfg.ctx_sampling, t,
                                  cfg.ctx_window_stride, cfg.ctx_window_align)

    @torch.no_grad()
    def act(self, feats: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        """feats [N_VIEWS, D], proprio [PROPRIO_DIM] -> raw actions [CHUNK, ACTION_DIM] float32.
        The step counter advances by one per call unless set_step() is used."""
        dev = self._device()
        f = torch.as_tensor(np.asarray(feats, dtype=np.float32), device=dev)[None]
        p = torch.as_tensor(np.asarray(proprio, dtype=np.float32), device=dev)[None]
        mem = self._memory(self._t)
        a = self.denorm_actions(self.head.predict(self.forward_hidden(f, p, mem, self._lang))).clamp(-1, 1)
        self._t += 1
        return a[0].float().cpu().numpy().astype(np.float32)

    # ------------------------------------------------------------------ offline loss (retrievers.label_utility)
    @torch.no_grad()
    def loss_contexts(self, query, contexts, n_steps: int = 16, batch_size: int = 256) -> np.ndarray:
        """Action loss on one query Demo under each Context, -> [len(contexts)]. The loss is the head loss
        averaged over a fixed set of n_steps evenly spaced query steps (target = the next CHUNK actions, masked
        past the demo end); the context steps are chosen exactly as at test time for each query step."""
        assert self.cfg.language != "embedding", "offline loss with language embeddings is not wired"
        cfg, dev = self.cfg, self._device()
        self.eval()
        T = len(query.actions)
        steps = subsample_indices(T, n_steps, "uniform")
        S = len(steps)
        tgt = np.zeros((S, cfg.chunk, cfg.action_dim), np.float32)
        tmask = np.zeros((S, cfg.chunk), bool)
        for j, t in enumerate(steps):
            n = min(cfg.chunk, T - t)
            tgt[j, :n], tmask[j, :n] = query.actions[t:t + n], True
        obs = torch.as_tensor(query.feats[steps].astype(np.float32), device=dev)
        prop = torch.as_tensor(query.proprio[steps], device=dev)
        tgt, tmask = torch.as_tensor(tgt, device=dev), torch.as_tensor(tmask, device=dev)
        per_ctx = []
        for c in contexts:
            if cfg.mechanism == "none":
                per_ctx.append(None)
            elif cfg.ctx_sampling == "uniform":
                per_ctx.append(cat_ctx([self._ctx(c, 0)] * S))
            else:
                per_ctx.append(cat_ctx([self._ctx(c, int(t)) for t in steps]))
        losses = []
        rows_per = max(1, batch_size // S)
        for i in range(0, len(contexts), rows_per):
            group = per_ctx[i:i + rows_per]
            n = len(group)
            ctx = None if group[0] is None else cat_ctx(group).to(dev)
            rep = lambda x: x.repeat(n, *([1] * (x.dim() - 1)))
            l = self.sample_loss(rep(obs), rep(prop), rep(tgt), rep(tmask), ctx)
            losses.append(l.view(n, S).mean(1).float().cpu())
        return torch.cat(losses).numpy()

    def loss(self, query_batch, context, n_steps: int = 16) -> np.ndarray:
        """Per-example action loss [len(query_batch)] of query Demos under one Context (see loss_contexts)."""
        return np.array([self.loss_contexts(q, [context], n_steps)[0] for q in query_batch])

    # ------------------------------------------------------------------ io
    def num_params(self, trainable_only=True):
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def param_breakdown(self):
        groups = {}
        for n, p in self.named_parameters():
            top = n.split(".")[0]
            key = "backbone" if top in ("blocks", "out_norm") else (
                "context" if top.startswith(("ctx", "xattn", "null_mem", "resampler", "action_in")) else "io")
            groups[key] = groups.get(key, 0) + p.numel()
        groups["total"] = sum(groups.values())
        return groups

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(PolicyConfig.from_dict(ck["policy_config"]))
        model.load_state_dict(ck["model"])
        model.train_args = ck.get("train_args", {})     # rollout.py logs the training seed from here
        return model


def _self_mask(m):
    """Key-padding mask [N,S] -> [N,1,S,S]; every token may also attend to itself (no empty rows -> no NaN)."""
    S = m.shape[1]
    return (m[:, None, :] | torch.eye(S, dtype=torch.bool, device=m.device)[None])[:, None]


if __name__ == "__main__":
    for mech in MECHANISMS:
        p = ICLPolicy(PolicyConfig(mechanism=mech))
        print(mech, json.dumps({k: f"{v / 1e6:.2f}M" for k, v in p.param_breakdown().items()}))
