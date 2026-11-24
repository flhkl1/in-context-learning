"""Generate the testbed.

learner.jsonl    learner combinations: fine-tune the learner
retriever.jsonl  retriever combinations (disjoint from the learner's): utility labels
val.jsonl        held-out combinations: tuning and the feature gate
test.jsonl       held-out combinations: final results
stress.jsonl     test combinations with forced high / low surface overlap

--mode named: the query names its skills. --mode demo: the query shows one
demonstration under default parameters. Learner and retriever composites come from
their own combinations only; val, test and stress composites come from both, never
from held-out combinations.
"""
import argparse
import json
from pathlib import Path

from icl_retrieval.tasks import enumerate_tasks, make_queries, split_tasks, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--out", default="data")
p.add_argument("--mode", default="named", choices=["named", "demo"])
p.add_argument("--n_learner", type=int, default=6000)
p.add_argument("--n_retriever", type=int, default=3000)
p.add_argument("--n_val", type=int, default=300)
p.add_argument("--n_test", type=int, default=1000)
p.add_argument("--n_stress", type=int, default=400)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

split = split_tasks(enumerate_tasks(seed=args.seed), seed=args.seed)
composites = split["learner"] + split["retriever"]
kw = dict(mode=args.mode)
sets = {
    "learner": make_queries(args.n_learner, split["learner"], split["learner"], args.seed + 1, "learner", **kw),
    "retriever": make_queries(args.n_retriever, split["retriever"], split["retriever"], args.seed + 2, "retriever", **kw),
    "val": make_queries(args.n_val, split["val"], composites, args.seed + 3, "val", **kw),
    "test": make_queries(args.n_test, split["test"], composites, args.seed + 4, "test", **kw),
    "stress": make_queries(args.n_stress, split["test"], composites, args.seed + 5, "stress", stress=True, **kw),
}
out = Path(args.out)
for name, rows in sets.items():
    write_jsonl(out / f"{name}.jsonl", rows)
(out / "tasks.json").write_text(json.dumps({"mode": args.mode} | {k: [list(t) for t in v] for k, v in split.items()}))
print({k: len(v) for k, v in split.items()}, "tasks;", {k: len(v) for k, v in sets.items()}, "queries")
