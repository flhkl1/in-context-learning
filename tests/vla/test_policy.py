"""CPU tests for vla_icl/policy.py and vla_icl/train.py with a tiny config."""
import numpy as np
import pytest
import torch

from vla_icl.policy import MECHANISMS, CtxTensors, ICLPolicy, PolicyConfig, subsample_indices
from vla_icl.schema import ACTION_DIM, CHUNK, N_VIEWS, PROPRIO_DIM, Context, Demo
from vla_icl.train import adapt_batch, batch_ctx, evaluate, parse_args, synthetic_copy_batch, train

D = 16
CTX_MECHS = [m for m in MECHANISMS if m != "none"]


def tiny(mech, **kw):
    torch.manual_seed(0)
    cfg = PolicyConfig(mechanism=mech, feat_dim=D, d_model=32, n_layers=4, n_heads=4, ff_mult=2, dropout=0.0,
                       k_max=4, ctx_steps=6, ctx_max_steps=8, n_latents=4, **kw)
    model = ICLPolicy(cfg)
    if mech == "xattn":   # gates start at 0 (context has no effect at init); open them for these tests
        for m in model.xattn.values():
            m.gate.data.fill_(0.05)
    return model.eval()


def batch(B=3, K=2, M=6, seed=0):
    return synthetic_copy_batch(B, K, M, D, torch.Generator().manual_seed(seed))


def run(model, b, ctx="default"):
    ctx = batch_ctx(b) if ctx == "default" else ctx
    return model(b["obs_feats"], b["proprio"], ctx)


@pytest.mark.parametrize("mech", MECHANISMS)
def test_forward_backward(mech):
    model = tiny(mech).train()
    b = batch()
    out = model.compute_loss(b["obs_feats"], b["proprio"], b["actions"], b["action_mask"], batch_ctx(b))
    assert run(model, b).shape == (3, CHUNK, ACTION_DIM)
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("mech", CTX_MECHS)
def test_adherence_loss(mech):
    model = tiny(mech, adherence_lambda=0.1).train()
    b = batch()
    out = model.compute_loss(b["obs_feats"], b["proprio"], b["actions"], b["action_mask"], batch_ctx(b))
    assert {"l_rel", "l_irrel", "adhere"} <= out.keys()
    out["loss"].backward()


def test_none_ignores_context():
    model = tiny("none")
    b, b2 = batch(seed=0), batch(seed=1)
    torch.testing.assert_close(run(model, b), run(model, b, batch_ctx(b2)))
    torch.testing.assert_close(run(model, b), run(model, b, None))


@pytest.mark.parametrize("mech", CTX_MECHS)
def test_context_changes_output(mech):
    model = tiny(mech)
    b, b2 = batch(seed=0), batch(seed=1)
    assert not torch.allclose(run(model, b), run(model, b, batch_ctx(b2)), atol=1e-5)


def test_xattn_gate_zero_at_init_is_bc():
    torch.manual_seed(0)
    model = ICLPolicy(PolicyConfig(mechanism="xattn", feat_dim=D, d_model=32, n_layers=4, n_heads=4,
                                   dropout=0.0, k_max=4, ctx_steps=6, ctx_max_steps=8)).eval()
    b, b2 = batch(seed=0), batch(seed=1)
    torch.testing.assert_close(run(model, b), run(model, b, batch_ctx(b2)))


@pytest.mark.parametrize("mech", CTX_MECHS)
def test_padded_steps_do_not_matter(mech):
    model = tiny(mech)
    b = batch(K=3)
    ctx = batch_ctx(b)
    ctx.mask[:, :, 4:] = False          # last steps padded
    ctx.mask[0, 2] = False              # a whole padded demo
    y = model(b["obs_feats"], b["proprio"], ctx)
    pad = ~ctx.mask
    junk = CtxTensors(ctx.feats.clone(), ctx.proprio.clone(), ctx.actions.clone(), ctx.mask)
    junk.feats[pad] = torch.randn_like(junk.feats[pad]) * 10
    junk.proprio[pad] = 5.0
    junk.actions[pad] = -1.0
    torch.testing.assert_close(y, model(b["obs_feats"], b["proprio"], junk), atol=1e-5, rtol=1e-5)
    # for example 0, demo 2 is fully padded: dropping it (K=3 -> K=2) gives the same output
    short = CtxTensors(ctx.feats[:1, :2], ctx.proprio[:1, :2], ctx.actions[:1, :2], ctx.mask[:1, :2])
    torch.testing.assert_close(y[:1], model(b["obs_feats"][:1], b["proprio"][:1], short), atol=1e-5, rtol=1e-5)


def test_all_context_padded_is_finite():
    for mech in CTX_MECHS:
        model = tiny(mech)
        b = batch()
        ctx = batch_ctx(b)
        ctx.mask[:] = False
        assert torch.isfinite(model(b["obs_feats"], b["proprio"], ctx)).all()


def make_demo(T, seed, task="t0"):
    r = np.random.default_rng(seed)
    return Demo("libero_10", task, "do it", 0, seed, r.standard_normal((T, N_VIEWS, D)).astype(np.float16),
                r.standard_normal((T, PROPRIO_DIM)).astype(np.float32),
                r.uniform(-1, 1, (T, ACTION_DIM)).astype(np.float32))


@pytest.mark.parametrize("mech", MECHANISMS)
@pytest.mark.parametrize("sampling", ["uniform", "window"])
def test_reset_act_roundtrip(mech, sampling):
    model = tiny(mech, ctx_sampling=sampling)
    demos = [make_demo(30, 1), make_demo(4, 2)]
    model.reset(Context(demos, [d.key for d in demos]), "put the bowl on the plate")
    feats = np.random.randn(N_VIEWS, D).astype(np.float16)
    prop = np.random.randn(PROPRIO_DIM).astype(np.float32)
    for _ in range(3):
        a = model.act(feats, prop)
        assert a.shape == (CHUNK, ACTION_DIM) and a.dtype == np.float32
        assert np.all(np.abs(a) <= 1)
    if mech != "none":   # act uses the context
        model.reset(Context([make_demo(30, 7)], ["x"]), "")
        assert not np.allclose(a, model.act(feats, prop))
    model.reset(Context([], []), "")          # empty context works
    assert model.act(feats, prop).shape == (CHUNK, ACTION_DIM)
    model.reset(None, "")
    assert model.act(feats, prop).shape == (CHUNK, ACTION_DIM)


def test_reset_caches_and_matches_batch_forward():
    model = tiny("interleaved")
    demos = [make_demo(20, 3)]
    model.reset(Context(demos, ["k"]), "")
    assert model._mem is not None
    feats = np.random.randn(N_VIEWS, D).astype(np.float16)
    prop = np.zeros(PROPRIO_DIM, np.float32)
    a = model.act(feats, prop)
    from vla_icl.policy import context_to_tensors
    ctx = context_to_tensors(Context(demos, ["k"]), 6, 4, D)
    ref = model.predict(torch.tensor(feats, dtype=torch.float32)[None], torch.tensor(prop)[None], ctx)[0].numpy()
    np.testing.assert_allclose(a, ref, atol=1e-5)


def test_subsample_indices():
    assert list(subsample_indices(5, 16)) == list(range(5))
    idx = subsample_indices(100, 16)
    assert len(idx) == 16 and idx[0] == 0 and idx[-1] == 99
    w = subsample_indices(100, 8, "window", t=50, stride=2)
    assert len(w) == 8 and w[0] <= 50 <= w[-1]
    assert len(subsample_indices(100, 8, "window", t=99)) == 8


def overfit(mech, steps=200, seed=0):
    torch.manual_seed(seed)
    cfg = PolicyConfig(mechanism=mech, feat_dim=D, d_model=64, n_layers=2, n_heads=4, ff_mult=2, dropout=0.0,
                       k_max=2, ctx_steps=4, ctx_max_steps=4, n_latents=4, xattn_every=1)
    model = ICLPolicy(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = synthetic_copy_batch(64, 1, 4, D, g)
        out = model.compute_loss(b["obs_feats"], b["proprio"], b["actions"], b["action_mask"], batch_ctx(b))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    model.eval()
    b = synthetic_copy_batch(256, 1, 4, D, torch.Generator().manual_seed(999))
    with torch.no_grad():
        return model.sample_loss(b["obs_feats"], b["proprio"], b["actions"], b["action_mask"], batch_ctx(b)).mean().item()


def test_overfit_context_copy():
    """Target = the context demo's action, query obs are noise: only a policy that reads context can learn it.
    Uniform actions in [-1,1] have mean |a - 0| = 0.5 for the best constant guess."""
    losses = {m: overfit(m) for m in MECHANISMS}
    print(losses)    # seeds 0-2 gave none ~0.52, interleaved 0.08-0.16, xattn ~0.155, compressed 0.16-0.22
    assert losses["none"] > 0.45
    assert losses["interleaved"] < 0.25
    assert losses["xattn"] < 0.25
    assert losses["compressed"] < 0.3


def test_train_cli_smoke_and_resume(tmp_path):
    common = ["--out", str(tmp_path), "--synthetic", "--mechanism", "xattn", "--feat-dim", str(D), "--d-model", "32",
              "--n-layers", "2", "--n-heads", "4", "--k", "2", "--ctx-steps", "4", "--n-latents", "4",
              "--batch-size", "8", "--warmup", "2", "--log-every", "5", "--val-every", "10", "--val-batches", "2",
              "--save-every", "5", "--norm-batches", "2", "--device", "cpu", "--adherence-lambda", "0.1"]
    train(parse_args(common + ["--steps", "10"]))
    ck = torch.load(tmp_path / "last.pt", weights_only=False)
    assert ck["step"] == 10 and ck["policy_config"]["mechanism"] == "xattn"
    assert (tmp_path / "config.json").exists() and (tmp_path / "best.pt").exists()
    train(parse_args(common + ["--steps", "15"]))
    assert torch.load(tmp_path / "last.pt", weights_only=False)["step"] == 15
    model = ICLPolicy.from_checkpoint(str(tmp_path / "last.pt"))
    raw = {k: v.numpy() for k, v in synthetic_copy_batch(4, 2, 4, D).items()}
    v = evaluate(model, [raw], torch.device("cpu"))
    assert {"val_right", "val_random", "val_noctx", "val_gap"} <= v.keys()
    assert adapt_batch(raw)["ctx_mask"].dtype == torch.bool
