"""Generate the testbed.

learner.jsonl    training combinations, used to fine-tune the learner
retriever.jsonl  training combinations, fresh queries, labeled with utility
val.jsonl        held-out combinations, for retriever model selection
test.jsonl       held-out combinations, for all reported results
"""
import argparse
import json
from pathlib import Path

from icl_retrieval.tasks import enumerate_tasks, make_queries, split_tasks, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--out", default="data")
p.add_argument("--n_learner", type=int, default=6000)
p.add_argument("--n_retriever", type=int, default=3000)
p.add_argument("--n_val", type=int, default=300)
p.add_argument("--n_test", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

tasks = enumerate_tasks(seed=args.seed)
split = split_tasks(tasks, seed=args.seed)
train = split["train"]
sets = {
    "learner": make_queries(args.n_learner, train, train, args.seed + 1, "learner"),
    "retriever": make_queries(args.n_retriever, train, train, args.seed + 2, "retriever"),
    "val": make_queries(args.n_val, split["val"], train, args.seed + 3, "val"),
    "test": make_queries(args.n_test, split["test"], train, args.seed + 4, "test"),
}
out = Path(args.out)
for name, rows in sets.items():
    write_jsonl(out / f"{name}.jsonl", rows)
(out / "tasks.json").write_text(json.dumps({k: [list(t) for t in v] for k, v in split.items()}))
print({k: len(v) for k, v in split.items()}, "tasks;", {k: len(v) for k, v in sets.items()}, "queries")
