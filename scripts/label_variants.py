"""Utility labels under three losses, on the same learner, memories and subsets (docs/loss_variants_spec.md
on the research-log branch).

  A  full NLL:    mean token NLL over the whole step trace y (the current label, recomputed)
  B  answer NLL:  mean token NLL over the final-answer tokens only, earlier steps teacher-forced
  C  success:     1 - [final answer of the greedy completion is correct]

The subsets are the saved Bernoulli(1/2) masks of the main labels, so the variants are paired.
A and B use all R masks and share one forward pass per subset; C uses the first --R_success.
Memories go into the prompt in ascending index order for every variant.

Writes {out}/labels_{A,B,C}.jsonl with rows {"id", "u", "b0", "r2", "masks", "losses"}.
Resumable: ids already in a file are skipped. A and B run for every query before C starts.

  python scripts/label_variants.py --adapter models/visible_learner_seed0 \
      --data_dir data/visible_steps \
      --labels_in experiments/2026-12-03_matched/learner0/labels/labels_retriever.jsonl.gz \
      --limit 200 --out runs/loss_variants
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from icl_retrieval.learner import HFLearner
from icl_retrieval.tasks import build_prompt, final_answer, read_jsonl, spaced, target_text
from icl_retrieval.utility import fit_utility, ints_to_masks, masks_to_ints

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", required=True)
p.add_argument("--data_dir", default="data/visible_steps")
p.add_argument("--split", default="retriever")
p.add_argument("--labels_in", required=True, help="saved labels with the masks (.jsonl or .jsonl.gz)")
p.add_argument("--limit", type=int, default=200)
p.add_argument("--R_success", type=int, default=64, help="masks used for variant C")
p.add_argument("--variants", default="ABC")
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--out", default="runs/loss_variants")
args = p.parse_args()


def read_labels(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def done_ids(path):
    return {json.loads(line)["id"] for line in open(path)} if path.exists() else set()


def row(q, masks, losses):
    u, b0, r2 = fit_utility(masks, np.asarray(losses, dtype=float))
    return {"id": q["id"], "u": u.tolist(), "b0": float(b0), "r2": float(r2),
            "masks": masks_to_ints(masks),
            "losses": [float(x) for x in losses]}


def prompts_for(q, masks):
    return [build_prompt(q, [q["memories"][i] for i in np.flatnonzero(m)]) for m in masks]


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
saved = read_labels(args.labels_in)
queries = read_jsonl(Path(args.data_dir) / f"{args.split}.jsonl")[:args.limit]
missing = [q["id"] for q in queries if q["id"] not in saved]
if missing:
    raise SystemExit(f"{len(missing)} queries have no saved masks, e.g. {missing[:3]}")
(out / "meta.json").write_text(json.dumps(vars(args), indent=1))

learner = HFLearner.load(args.model, adapter=args.adapter, batch_size=args.batch_size)
n_mem = len(queries[0]["memories"])
# Same rule as scripts/evaluate.py: room for the longest target plus a few tokens.
max_new = max(len(t) for t in learner.tok([target_text(q) for q in queries], add_special_tokens=False)["input_ids"]) + 4


def label_ab(q):
    masks = ints_to_masks(saved[q["id"]]["masks"], n_mem)
    y = target_text(q)
    nll = learner.token_nll(prompts_for(q, masks), [y] * len(masks))
    span = learner.answer_span(y)
    return {"A": row(q, masks, [float(t.mean()) for t in nll]),
            "B": row(q, masks, [float(t[span].mean()) for t in nll])}


def label_c(q):
    masks = ints_to_masks(saved[q["id"]]["masks"][:args.R_success], n_mem)
    preds = learner.generate(prompts_for(q, masks), max_new_tokens=max_new)
    return {"C": row(q, masks, [1.0 - float(final_answer(pr) == spaced(q["target"])) for pr in preds])}


def run(tags, label_one):
    """Label every query missing from any of the tags' files; write each tag's row."""
    done = {t: done_ids(out / f"labels_{t}.jsonl") for t in tags}
    todo = [q for q in queries if any(q["id"] not in done[t] for t in tags)]
    print(f"{'+'.join(tags)}: {len(queries) - len(todo)} done, {len(todo)} to label", flush=True)
    files = {t: open(out / f"labels_{t}.jsonl", "a") for t in tags}
    start = time.time()
    for i, q in enumerate(todo, 1):
        for t, r in label_one(q).items():
            if q["id"] not in done[t]:
                files[t].write(json.dumps(r) + "\n")
                files[t].flush()
        if i % 10 == 0 or i == len(todo):
            rate = i / (time.time() - start)
            print(f"  {i}/{len(todo)}  {rate:.2f} q/s  eta {(len(todo) - i) / rate / 60:.1f} min", flush=True)
    for f in files.values():
        f.close()


ab = [t for t in "AB" if t in args.variants]
if ab:
    run(ab, label_ab)
if "C" in args.variants:
    run(["C"], label_c)
