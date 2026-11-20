"""Label each query's candidates with measured utility under the trained learner.

Writes {run}/labels_{split}.jsonl. Resumable: queries already labeled are skipped,
so a disconnected Colab session can just rerun the cell.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from icl_retrieval.learner import HFLearner
from icl_retrieval.tasks import read_jsonl
from icl_retrieval.utility import single_gain, subset_utility

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--splits", nargs="+", default=["retriever", "val"])
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", default=None, help="default: {run}/learner; pass 'none' for the base model")
p.add_argument("--R", type=int, default=64)
p.add_argument("--size", type=int, default=5)
p.add_argument("--single_gain", action="store_true", help="also record L(no memory) - L(m alone)")
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

run = Path(args.run)
adapter = None if args.adapter == "none" else (args.adapter or str(run / "learner"))
learner = HFLearner.load(args.model, adapter=adapter, batch_size=args.batch_size)
rng = np.random.default_rng(args.seed)

for split in args.splits:
    queries = read_jsonl(Path(args.data_dir) / f"{split}.jsonl")[:args.limit]
    path = run / f"labels_{split}.jsonl"
    done = {json.loads(line)["id"] for line in open(path)} if path.exists() else set()
    todo = [q for q in queries if q["id"] not in done]
    print(f"{split}: {len(done)} done, {len(todo)} to label", flush=True)
    start = time.time()
    with open(path, "a") as f:
        for i, q in enumerate(todo, 1):
            row = {"id": q["id"]} | subset_utility(learner, q, args.R, args.size, rng)
            if args.single_gain:
                row["gain"] = single_gain(learner, q)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 100 == 0:
                rate = i / (time.time() - start)
                print(f"  {i}/{len(todo)}  {rate:.2f} q/s  eta {(len(todo) - i) / rate / 60:.0f} min", flush=True)
