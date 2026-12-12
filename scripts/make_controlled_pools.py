"""Write test pools with a controlled number c of relevant-but-unneeded memories (exploratory, Dec 11).

See src/icl_retrieval/controlled_pools.py for the design. Writes {out}/c{c}/test.jsonl for c = 0..c_max and
{out}/meta.json (query count, dropped ids, original-count distribution).

  python scripts/make_controlled_pools.py --data_dir data/visible_steps --out data/controlled_pools
"""
import argparse
import collections
import json
from pathlib import Path

from icl_retrieval.controlled_pools import build_controlled
from icl_retrieval.tasks import file_hash, read_jsonl, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data/visible_steps")
p.add_argument("--out", default="data/controlled_pools")
p.add_argument("--c_max", type=int, default=4)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

data = Path(args.data_dir)
tasks = json.loads((data / "tasks.json").read_text())
composites = [tuple(t) for t in tasks["learner"] + tasks["retriever"]]  # as make_data.py does for test pools
queries = read_jsonl(data / "test.jsonl")
levels, dropped = build_controlled(queries, composites, args.c_max, args.seed)
out = Path(args.out)
for c, rows in enumerate(levels):
    write_jsonl(out / f"c{c}" / "test.jsonl", rows)
kept = levels[0]
meta = {"source": str(data / "test.jsonl"), "source_hash": file_hash(data / "test.jsonl"), "c_max": args.c_max,
        "seed": args.seed, "n_queries": len(kept), "n_dropped": len(dropped),
        "n_combos": len({"+".join(sorted(q["task"])) for q in kept}),
        "c_original": dict(sorted(collections.Counter(q["c_original"] for q in kept).items())),
        "dropped": dropped}
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print({k: v for k, v in meta.items() if k != "dropped"})
