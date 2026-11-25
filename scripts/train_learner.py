"""Fine-tune the learner with LoRA.

Main objective (--hinge none): plain NLL on random contexts. Each memory of the query's
pool is kept with probability p_keep, so context sizes match what utility labeling
shows the learner later. A fraction p_empty of examples get no memories (the H4
condition). No ground truth is used.

H3 ablations add an adherence hinge on top. Both hinge contexts come from the query's
own pool and have the same size n, so they differ only in which memories they contain:

    loss = NLL(random context) + lambda * relu(NLL(S+) - NLL(S-) + margin)

  --hinge oracle      S+ = the needed memories plus random fill, S- = n non-needed
                      memories. Uses ground truth in the learner (say so in the report).
  --hinge best_of_m   S+ = the lowest-NLL of M random size-n subsets (no grad),
                      S- = another random size-n subset. Label-free.

Every --val_every steps, the NLL on a fixed set of validation queries and contexts is
added to the curve.
"""
import argparse
import json
import os
import random
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import get_linear_schedule_with_warmup

from icl_retrieval.learner import HFLearner
from icl_retrieval.tasks import build_prompt, read_jsonl, target_text

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/learner.jsonl")
p.add_argument("--val_data", default="data/val.jsonl")
p.add_argument("--out", default="runs/seed0/learner")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--p_keep", type=float, default=0.5)
p.add_argument("--p_empty", type=float, default=0.1)
p.add_argument("--hinge", default="none", choices=["none", "oracle", "best_of_m"])
p.add_argument("--adherence", type=float, default=0.1, help="hinge weight lambda")
p.add_argument("--margin", type=float, default=0.1)
p.add_argument("--m", type=int, default=4, help="candidates for best_of_m")
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--val_every", type=int, default=100)
p.add_argument("--n_val", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
queries = read_jsonl(args.data)


def random_context(q, rng=random):
    if rng.random() < args.p_empty:
        return []
    mems = [m for m in q["memories"] if rng.random() < args.p_keep]
    rng.shuffle(mems)
    return mems


def hinge_contexts(q, learner):
    """S+ and S- from the query's own pool, with the same size."""
    n = max(1, sum(random.random() < args.p_keep for _ in q["memories"]))
    if args.hinge == "oracle":
        needed = [m for m in q["memories"] if m["needed"]]
        rest = [m for m in q["memories"] if not m["needed"]]
        n = min(max(n, len(needed)), len(rest))
        pos, neg = needed + random.sample(rest, n - len(needed)), random.sample(rest, n)
    else:
        cands = [random.sample(q["memories"], n) for _ in range(args.m + 1)]
        with torch.no_grad():
            L = learner.losses([build_prompt(q, c) for c in cands[:-1]], [target_text(q)] * args.m)
        pos, neg = cands[int(L.argmin())], cands[-1]
    random.shuffle(pos)
    random.shuffle(neg)
    return pos, neg


val_rng = random.Random(1234)
val = read_jsonl(args.val_data)[:args.n_val]
val_prompts = [build_prompt(q, random_context(q, val_rng)) for q in val]
val_targets = [target_text(q) for q in val]

lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
learner = HFLearner.load(args.model, lora_config=lora)
params = [w for w in learner.model.parameters() if w.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr)
sched = get_linear_schedule_with_warmup(opt, args.steps // 20, args.steps)

curve, val_curve = [], []
for step in range(1, args.steps + 1):
    learner.model.train()
    batch = random.sample(queries, args.batch)
    targets = [target_text(q) for q in batch]
    nll = learner.losses([build_prompt(q, random_context(q)) for q in batch], targets).mean()
    loss, hinge = nll, torch.zeros(())
    if args.hinge != "none":
        pos, neg = zip(*(hinge_contexts(q, learner) for q in batch))
        l_pos = learner.losses([build_prompt(q, s) for q, s in zip(batch, pos)], targets)
        l_neg = learner.losses([build_prompt(q, s) for q, s in zip(batch, neg)], targets)
        hinge = torch.relu(l_pos - l_neg + args.margin).mean()
        loss = loss + args.adherence * hinge
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    curve.append({"step": step, "nll": nll.item(), "hinge": hinge.item()})

    if step % args.val_every == 0 or step == args.steps:
        learner.model.eval()
        val_nll = learner.batch_loss(val_prompts, val_targets).mean().item()
        val_curve.append({"step": step, "val_nll": val_nll})
        recent = curve[-args.val_every:]
        print(f"step {step}  train_nll {sum(r['nll'] for r in recent) / len(recent):.4f}  "
              f"hinge {sum(r['hinge'] for r in recent) / len(recent):.4f}  val_nll {val_nll:.4f}", flush=True)
    if str(step) in os.environ.get("ICL_SAVE_AT", "").split(","):  # experiment: extra checkpoints
        learner.model.save_pretrained(Path(args.out + f"_step{step}"))
        print("saved", args.out + f"_step{step}", flush=True)

out = Path(args.out)
learner.model.save_pretrained(out)
(out / "curve.json").write_text(json.dumps({"args": vars(args), "curve": curve, "val_curve": val_curve}))
print("saved", out)
