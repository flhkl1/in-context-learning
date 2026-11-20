"""Fine-tune the learner with LoRA and RA-VLA's adherence loss.

Each step, a query gets a random k-subset of its own pool (matched) and a random
k-subset of another query's pool (mismatched). The loss is

    NLL(y | matched) + lambda * relu(NLL(y | matched) - NLL(y | mismatched) + margin)

so the learner is pushed to rely on its context. No ground-truth relevance is used.
A fraction p_empty of examples get no memories, so the learner can also be evaluated
with the demonstration alone (H4). Use --adherence 0 for the H3 ablation.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import get_linear_schedule_with_warmup

from icl_retrieval.learner import HFLearner
from icl_retrieval.tasks import build_prompt, read_jsonl, target_text

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/learner.jsonl")
p.add_argument("--out", default="runs/seed0/learner")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--k", type=int, default=5)
p.add_argument("--adherence", type=float, default=1.0)
p.add_argument("--margin", type=float, default=0.1)
p.add_argument("--p_empty", type=float, default=0.1)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
queries = read_jsonl(args.data)
lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
learner = HFLearner.load(args.model, lora_config=lora)
learner.model.train()
params = [w for w in learner.model.parameters() if w.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr)
sched = get_linear_schedule_with_warmup(opt, args.steps // 20, args.steps)

curve = []
for step in range(1, args.steps + 1):
    batch = random.sample(queries, args.batch)
    targets = [target_text(q) for q in batch]
    empty = torch.tensor([random.random() < args.p_empty for _ in batch], device=learner.device)
    own = [[] if e else random.sample(q["memories"], args.k) for q, e in zip(batch, empty)]
    loss_own = learner.losses([build_prompt(q, s) for q, s in zip(batch, own)], targets)
    loss = loss_own.mean()
    hinge = torch.zeros(())
    if args.adherence > 0:
        other = [random.sample(batch[(i + 1) % len(batch)]["memories"], args.k) for i in range(len(batch))]
        loss_other = learner.losses([build_prompt(q, s) for q, s in zip(batch, other)], targets)
        hinge = (torch.relu(loss_own - loss_other + args.margin) * ~empty).sum() / (~empty).sum().clamp(min=1)
        loss = loss + args.adherence * hinge
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    curve.append({"step": step, "nll": loss_own.mean().item(), "hinge": hinge.item()})
    if step % 50 == 0:
        recent = curve[-50:]
        print(f"step {step}  nll {sum(r['nll'] for r in recent) / 50:.4f}  "
              f"hinge {sum(r['hinge'] for r in recent) / 50:.4f}", flush=True)

out = Path(args.out)
learner.model.save_pretrained(out)
(out / "curve.json").write_text(json.dumps({"args": vars(args), "curve": curve}))
print("saved", out)
