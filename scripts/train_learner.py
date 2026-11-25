"""Fine-tune the learner with LoRA.

--p_oracle P: a fraction P of training contexts are built around the needed step memories
(plus a few random others). This uses ground-truth labels in the learner, and the report
says so; the retriever's labels still come only from the learner's losses.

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
added to the curve. With --val_oracle it also logs the validation NLL with only the
needed step memories and with no memories; their gap shows whether the learner reads
parameters from context. Ground truth is used for this monitor only, never for training.

--init_adapter continues training an existing adapter (fresh optimizer and schedule).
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
p.add_argument("--val_data", default="data/val.jsonl")
p.add_argument("--out", default="runs/seed0/learner")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch", type=int, default=4, help="micro-batch size (peak memory)")
p.add_argument("--grad_accum", type=int, default=2,
               help="micro-batches per optimizer step; effective batch = batch * grad_accum")
p.add_argument("--eval_batch", type=int, default=8, help="batch size of the validation NLL passes")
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
p.add_argument("--p_oracle", type=float, default=0.0,
               help="fraction of training contexts built around the needed step memories (uses labels)")
p.add_argument("--init_adapter", default=None, help="continue training this LoRA adapter")
p.add_argument("--val_oracle", action="store_true", help="also log val NLL with needed memories / none")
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


def train_context(q, rng=random):
    """With probability p_oracle: the needed step memories plus a few random others
    (each kept with p_keep / 2), so the learner sees clean evidence for the hidden
    parameters. This puts ground-truth labels into the learner; default 0."""
    if args.p_oracle and rng.random() < args.p_oracle:
        needed = [m for m in q["memories"] if m["needed"] and m["kind"] == "step"]
        mems = needed + [m for m in q["memories"] if m not in needed and rng.random() < args.p_keep / 2]
        rng.shuffle(mems)
        return mems
    return random_context(q, rng)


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


def oracle_context(q, rng):
    """The needed step memories in random order (monitoring only)."""
    mems = [m for m in q["memories"] if m["needed"] and m["kind"] == "step"]
    rng.shuffle(mems)
    return mems


val_mon = val[:100]  # the oracle monitor uses the first 100 validation queries
val_oracle_prompts = [build_prompt(q, oracle_context(q, val_rng)) for q in val_mon]
val_none_prompts = [build_prompt(q, []) for q in val_mon]
val_mon_targets = val_targets[:len(val_mon)]

lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
learner = (HFLearner.load(args.model, adapter=args.init_adapter, trainable=True) if args.init_adapter
           else HFLearner.load(args.model, lora_config=lora))
params = [w for w in learner.model.parameters() if w.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr)
sched = get_linear_schedule_with_warmup(opt, args.steps // 20, args.steps)

learner.batch_size = args.eval_batch  # batch size of the no-grad validation passes


def free_cuda():
    """Release cached accelerator memory. On MPS the allocator keeps blocks for every
    sequence length it has seen; on a 16 GB Mac that grows into swap within ~100 steps."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


curve, val_curve = [], []
for step in range(1, args.steps + 1):
    learner.model.train()
    opt.zero_grad()
    step_nll, step_hinge = 0.0, 0.0
    # Gradient accumulation: grad_accum micro-batches of size `batch` per optimizer step,
    # so the effective batch is batch * grad_accum while peak memory follows `batch`.
    for _ in range(args.grad_accum):
        batch = random.sample(queries, args.batch)
        targets = [target_text(q) for q in batch]
        nll = learner.losses([build_prompt(q, train_context(q)) for q in batch], targets).mean()
        loss, hinge = nll, torch.zeros(())
        if args.hinge != "none":
            pos, neg = zip(*(hinge_contexts(q, learner) for q in batch))
            l_pos = learner.losses([build_prompt(q, s) for q, s in zip(batch, pos)], targets)
            l_neg = learner.losses([build_prompt(q, s) for q, s in zip(batch, neg)], targets)
            hinge = torch.relu(l_pos - l_neg + args.margin).mean()
            loss = loss + args.adherence * hinge
        (loss / args.grad_accum).backward()
        step_nll += nll.item() / args.grad_accum
        step_hinge += hinge.item() / args.grad_accum
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    if torch.backends.mps.is_available() and not torch.cuda.is_available():
        free_cuda()
    curve.append({"step": step, "nll": step_nll, "hinge": step_hinge})

    if step % args.val_every == 0 or step == args.steps:
        learner.model.eval()
        free_cuda()
        val_nll = learner.batch_loss(val_prompts, val_targets).mean().item()
        entry, extra = {"step": step, "val_nll": val_nll}, ""
        if args.val_oracle:
            entry["val_nll_oracle"] = learner.batch_loss(val_oracle_prompts, val_mon_targets).mean().item()
            entry["val_nll_none"] = learner.batch_loss(val_none_prompts, val_mon_targets).mean().item()
            extra = (f"  oracle {entry['val_nll_oracle']:.4f}  none {entry['val_nll_none']:.4f}  "
                     f"gap {entry['val_nll_none'] - entry['val_nll_oracle']:.4f}")
        free_cuda()
        val_curve.append(entry)
        learner.model.save_pretrained(Path(args.out))  # checkpoint: resume with --init_adapter
        Path(args.out, "curve_partial.json").write_text(json.dumps({"args": vars(args), "curve": curve,
                                                                    "val_curve": val_curve}))
        recent = curve[-args.val_every:]
        print(f"step {step}  train_nll {sum(r['nll'] for r in recent) / len(recent):.4f}  "
              f"hinge {sum(r['hinge'] for r in recent) / len(recent):.4f}  val_nll {val_nll:.4f}{extra}",
              flush=True)

out = Path(args.out)
learner.model.save_pretrained(out)
(out / "curve.json").write_text(json.dumps({"args": vars(args), "curve": curve, "val_curve": val_curve}))
print("saved", out)
