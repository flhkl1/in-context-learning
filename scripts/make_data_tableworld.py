"""Generate the TableWorld testbed (see src/icl_retrieval/tableworld.py).

learner.jsonl    learner combinations: fine-tune the learner
retriever.jsonl  retriever combinations (disjoint from the learner's): utility labels
val.jsonl        held-out combinations: tuning
test.jsonl       held-out combinations, all family mixes: final results
test_F1.jsonl    held-out combinations whose only parametric skill is sort  (additive control)
test_F2.jsonl    ... fetch (chain)        test_F3.jsonl    ... press (joint)

The records keep tasks.py's schema (token lists where the string testbed has strings), so
tasks.build_prompt / target_text and the scripts built on them read these files as they are.
"""
import argparse
import json
from pathlib import Path

from icl_retrieval.tableworld import make_sets, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/tableworld")
p.add_argument("--n_learner", type=int, default=6000)
p.add_argument("--n_retriever", type=int, default=3000)
p.add_argument("--n_val", type=int, default=300)
p.add_argument("--n_test", type=int, default=2000)
p.add_argument("--n_family", type=int, default=2000, help="queries in each per-family test set")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

sets, split = make_sets(args.seed, args.n_learner, args.n_retriever, args.n_val, args.n_test, args.n_family)
out = Path(args.out)
for name, rows in sets.items():
    write_jsonl(out / f"{name}.jsonl", rows)
(out / "tasks.json").write_text(json.dumps({"testbed": "tableworld", "mode": "named", "steps": False, "seed": args.seed}
                                           | {k: [list(t) for t in v] for k, v in split.items()}))
print({k: len({frozenset(t) for t in v}) for k, v in split.items()}, "skill combinations;",
      {k: len(v) for k, v in sets.items()}, "queries")
