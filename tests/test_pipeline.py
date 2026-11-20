import numpy as np
import torch
from peft import LoraConfig

from conftest import tiny_learner
from icl_retrieval import baselines
from icl_retrieval.metrics import auroc, skill_hit_rate, top_k
from icl_retrieval.retriever import SetRetriever, embed_queries, kl_loss
from icl_retrieval.tasks import build_prompt, enumerate_tasks, make_queries, split_tasks, target_text
from icl_retrieval.utility import subset_utility


def queries(n=4):
    split = split_tasks(enumerate_tasks())
    return make_queries(n, split["test"], split["train"], seed=0, prefix="t")


def test_batched_loss_matches_single(learner):
    qs = queries()
    prompts = [build_prompt(q, q["memories"][:i]) for i, q in enumerate(qs)]  # different lengths
    targets = [target_text(q) for q in qs]
    batched = learner.batch_loss(prompts, targets)
    single = torch.cat([learner.batch_loss([p], [t]) for p, t in zip(prompts, targets)])
    assert torch.allclose(batched, single, atol=1e-5)


def test_generate_and_embed(learner):
    qs = queries()
    assert len(learner.generate([build_prompt(q, []) for q in qs], max_new_tokens=4)) == len(qs)
    q_emb, m_emb = embed_queries(learner, qs)
    assert q_emb.shape == (4, 32) and m_emb.shape == (4, 16, 32)


def test_lora_step_changes_loss():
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


def test_retriever_fits_utilities(learner):
    qs = queries(8)
    u = torch.tensor([subset_utility(learner, q, R=24, rng=np.random.default_rng(0))["u"] for q in qs])
    q_emb, m_emb = embed_queries(learner, qs)
    model = SetRetriever(32, d=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(100):
        loss = kl_loss(model(q_emb, m_emb), u, tau=0.01)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first


def test_baselines_and_metrics():
    rng = np.random.default_rng(0)
    for q in queries():
        relevant = [m["relevant"] for m in q["memories"]]
        oracle = baselines.oracle_scores(q)
        assert auroc(oracle, relevant) == 1.0
        assert skill_hit_rate(q, top_k(oracle, 5)) == 1.0
        for s in (baselines.bm25_scores(q), baselines.alignment_scores(q), baselines.random_scores(q, rng)):
            assert s.shape == (16,) and np.isfinite(s).all()
