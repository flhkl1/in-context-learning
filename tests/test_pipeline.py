import numpy as np
import pytest
import torch
from peft import LoraConfig

from conftest import tiny_learner
from icl_retrieval import baselines
from icl_retrieval.metrics import auroc, bootstrap_ci, overlap, skill_hit_rate, top_k
from icl_retrieval.retriever import FEATURES, SetRetriever, cached_features, compute_features, kl_loss, make_targets
from icl_retrieval.tasks import (build_prompt, enumerate_tasks, make_queries, split_tasks, target_text,
                                 write_jsonl)
from icl_retrieval.utility import subset_utility


def queries(n=4, mode="named"):
    split = split_tasks(enumerate_tasks())
    return make_queries(n, split["test"], split["learner"], seed=0, prefix="t", mode=mode)


def test_batched_loss_matches_single(learner):
    qs = queries()
    prompts = [build_prompt(q, q["memories"][:i]) for i, q in enumerate(qs)]  # different lengths
    targets = [target_text(q) for q in qs]
    batched = learner.batch_loss(prompts, targets)
    single = torch.cat([learner.batch_loss([p], [t]) for p, t in zip(prompts, targets)])
    assert torch.allclose(batched, single, atol=1e-5)


@pytest.mark.parametrize("kind", FEATURES)
def test_features(kind):
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    learner = tiny_learner(lora)
    q_emb, m_emb = compute_features(learner, queries(), kind)
    assert q_emb.shape == (4, 32) and m_emb.shape == (4, 16, 32)


def test_feature_cache_tracks_data(tmp_path, learner):
    path = tmp_path / "val.jsonl"
    write_jsonl(path, queries(2))
    calls = []

    def load():
        calls.append(1)
        return learner

    a = cached_features(tmp_path, path, "base", -1, "m", None, load)
    cached_features(tmp_path, path, "base", -1, "m", None, load)
    assert len(calls) == 1  # second call hits the cache
    write_jsonl(path, queries(3))  # data changed: must recompute
    b = cached_features(tmp_path, path, "base", -1, "m", None, load)
    assert len(calls) == 2 and b[0].shape[0] == 3 and a[0].shape[0] == 2


def test_lora_step_lowers_loss():
    lora = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    learner = tiny_learner(lora)
    learner.model.train()
    qs = queries()
    prompts, targets = [build_prompt(q, q["memories"][:5]) for q in qs], [target_text(q) for q in qs]
    opt = torch.optim.AdamW([w for w in learner.model.parameters() if w.requires_grad], lr=1e-2)
    before = learner.losses(prompts, targets).mean()
    for _ in range(5):
        loss = learner.losses(prompts, targets).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert learner.losses(prompts, targets).mean() < before


@pytest.mark.parametrize("target", ["utility", "relevant", "needed"])
def test_retriever_fits_targets(learner, target):
    qs = queries(8)
    labels = {q["id"]: subset_utility(learner, q, R=24, rng=np.random.default_rng(0))["u"] for q in qs}
    p_star, keep = make_targets(target, qs, labels, tau=0.01)
    assert torch.allclose(p_star.sum(1), torch.ones(len(keep)))
    q_emb, m_emb = compute_features(learner, qs, "base")
    model = SetRetriever(32, d=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = kl_loss(model(q_emb[keep], m_emb[keep]), p_star).item()
    for _ in range(100):
        loss = kl_loss(model(q_emb[keep], m_emb[keep]), p_star)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first


def test_baselines_and_metrics():
    rng = np.random.default_rng(0)
    for q in queries(mode="demo"):
        needed = [m["needed"] for m in q["memories"]]
        oracle = baselines.oracle_scores(q)
        assert auroc(oracle, needed) == 1.0
        assert skill_hit_rate(q, top_k(oracle, len(q["needed"]))) == 1.0
        assert 0 <= overlap(q) <= 1
        for s in (baselines.bm25_scores(q), baselines.alignment_scores(q), baselines.random_scores(q, rng)):
            assert s.shape == (16,) and np.isfinite(s).all()


def test_cluster_bootstrap_is_wider_for_clustered_data():
    # 10 clusters of 50 identical outcomes: effectively 10 observations, not 500
    rows = [{"acc": float(c % 2), "combo": c} for c in range(10) for _ in range(50)]
    lo, hi = bootstrap_ci(rows, "acc")
    assert hi - lo > 0.3
