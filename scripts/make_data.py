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

--steps: targets list every intermediate string ("x -> y1 -> y2 -> y"), and the learner
split also gets --n_single single-skill queries (parametric skills, drawn uniformly), so
each skill has its own loss. Held-out splits keep their 2-3 skill tasks.
"""
import argparse
import json
from pathlib import Path

from icl_retrieval.tasks import SKILL_SETS, enumerate_tasks, is_parametric, make_queries, split_tasks, write_jsonl

p = argparse.ArgumentParser()
p.add_argument("--out", default="data")
p.add_argument("--mode", default="named", choices=["named", "demo"])
p.add_argument("--n_learner", type=int, default=6000)
p.add_argument("--n_retriever", type=int, default=3000)
p.add_argument("--n_val", type=int, default=300)
p.add_argument("--n_test", type=int, default=1000)
p.add_argument("--n_stress", type=int, default=400)
p.add_argument("--steps", action="store_true", help="step-by-step targets + single-skill learner queries")
p.add_argument("--n_single", type=int, default=1000, help="with --steps: extra single-skill learner queries")
p.add_argument("--skills", default="v2", choices=sorted(SKILL_SETS),
               help="v2: the original skills; visible: every parameter appears verbatim in the output")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

skills = SKILL_SETS[args.skills]
split = split_tasks(enumerate_tasks(seed=args.seed, skills=skills), seed=args.seed, skills=skills)
composites = split["learner"] + split["retriever"]
kw = dict(mode=args.mode, steps=args.steps, skills=skills)
sets = {
    "learner": make_queries(args.n_learner, split["learner"], split["learner"], args.seed + 1, "learner", **kw),
    "retriever": make_queries(args.n_retriever, split["retriever"], split["retriever"], args.seed + 2, "retriever", **kw),
    "val": make_queries(args.n_val, split["val"], composites, args.seed + 3, "val", **kw),
    "test": make_queries(args.n_test, split["test"], composites, args.seed + 4, "test", **kw),
    "stress": make_queries(args.n_stress, split["test"], composites, args.seed + 5, "stress", stress=True, **kw),
}
if args.steps and args.n_single:  # appended, so the multi-skill learner queries are unchanged
    singles = [(name,) for name in skills if is_parametric(name)]
    sets["learner"] += make_queries(args.n_single, singles, split["learner"], args.seed + 6, "learner-single", **kw)
out = Path(args.out)
for name, rows in sets.items():
    write_jsonl(out / f"{name}.jsonl", rows)
(out / "tasks.json").write_text(json.dumps({"mode": args.mode, "steps": args.steps, "skills": args.skills} | {k: [list(t) for t in v] for k, v in split.items()}))
print({k: len(v) for k, v in split.items()}, "tasks;", {k: len(v) for k, v in sets.items()}, "queries")
