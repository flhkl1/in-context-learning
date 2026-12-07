"""Label each query's candidates with measured utility under the trained learner.

Writes {run}/labels_{split}.jsonl with u, b0, r2 and the raw subsets (bitmasks) and
losses, so labels can be refit without the GPU. Resumable: labeled ids are skipped.
{run}/labels_{split}.meta.json records the data file hash and settings; a mismatch
stops the script instead of mixing labels from different data.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from icl_retrieval.learner import HFLearner
from icl_retrieval.tasks import file_hash, read_jsonl
from icl_retrieval.utility import single_gain, subset_utility

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--splits", nargs="+", default=["retriever", "val"])
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", default=None, help="default: {run}/learner; pass 'none' for the base model")
p.add_argument("--R", type=int, default=64, help="0 with --single_gain: skip the subset labels")
p.add_argument("--p", type=float, default=0.5, help="probability of keeping each memory")
p.add_argument("--single_gain", action="store_true", help="also record L(no memory) - L(m alone)")
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default="labels", help="output prefix, e.g. labels_seed1 for a stability check")
args = p.parse_args()

run = Path(args.run)
run.mkdir(parents=True, exist_ok=True)
adapter = None if args.adapter == "none" else (args.adapter or str(run / "learner"))
learner = HFLearner.load(args.model, adapter=adapter, batch_size=args.batch_size)
rng = np.random.default_rng(args.seed)

for split in args.splits:
    data = Path(args.data_dir) / f"{split}.jsonl"
    meta = {"data_hash": file_hash(data), "model": args.model, "adapter": adapter, "R": args.R, "p": args.p}
    meta_path = run / f"{args.name}_{split}.meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise SystemExit(f"{meta_path} was made with different data or settings; delete it and its labels first")
    meta_path.write_text(json.dumps(meta))

    queries = read_jsonl(data)[:args.limit]
    path = run / f"{args.name}_{split}.jsonl"
    done = {json.loads(line)["id"] for line in open(path)} if path.exists() else set()
    todo = [q for q in queries if q["id"] not in done]
    print(f"{split}: {len(done)} done, {len(todo)} to label", flush=True)
    start = time.time()
    with open(path, "a") as f:
        for i, q in enumerate(todo, 1):
            # --R 0: single gain only (17 passes per query instead of R + 17); "u" is then absent.
            row = {"id": q["id"]} | (subset_utility(learner, q, args.R, args.p, rng) if args.R else {})
            if args.single_gain:
                row["gain"] = single_gain(learner, q)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 100 == 0:
                rate = i / (time.time() - start)
                print(f"  {i}/{len(todo)}  {rate:.2f} q/s  eta {(len(todo) - i) / rate / 60:.0f} min", flush=True)
