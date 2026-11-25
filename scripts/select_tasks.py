"""Pick the tasks that current retrievers fail on for this learner, and the subset where
skill-based retrieval is hypothesized to help.

Run on a *selection* query set: fresh queries of the val/test tasks drawn with a new
--query_seed, so the final numbers are reported on queries that did not choose the tasks:

    python scripts/make_data.py --out data_select --query_seed 100 --n_val 3600 --n_test 6000
    python scripts/evaluate.py --data_dir data_select --split test --out runs/seed0/select_test \
        --retrievers none random bm25 similarity alignment oracle
    python scripts/select_tasks.py --per_query runs/seed0/select_test/per_query.jsonl \
        [--skill_recognition runs/seed0/skill_recognition.json]

Every task gets one label, applied in this order:
  memory_free       none acc >= --none_max: memories are not needed
  capacity_limited  oracle acc < --oracle_min: the learner fails even with the right memories
  solved            best baseline acc > oracle acc - --gap_min: some baseline already works
  hard              everything else: the set H that current retrievers fail on
Within H, the hypothesis subset S keeps tasks where
  (a) the failure is in retrieval, not use: given all needed memories in context, the
      learner is right at least --oracle_min of the time (pooled over every retriever)
  (b) every skill of the task is recognized by the trained skill model with accuracy
      >= --skill_min (needs --skill_recognition; skipped if not given)
  (c) n_needed >= --min_needed (default 1; use 2 for the complementary-skill subset)
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from icl_retrieval.tasks import read_jsonl

BASELINES = ["random", "bm25", "similarity", "alignment"]

p = argparse.ArgumentParser()
p.add_argument("--per_query", required=True)
p.add_argument("--skill_recognition", default=None, help="json {skill: accuracy} on val pools")
p.add_argument("--oracle_min", type=float, default=0.6)
p.add_argument("--gap_min", type=float, default=0.3)
p.add_argument("--none_max", type=float, default=0.2)
p.add_argument("--skill_min", type=float, default=0.9)
p.add_argument("--min_needed", type=int, default=1)
p.add_argument("--min_n", type=int, default=20, help="tasks with fewer oracle queries are reported, not labeled")
p.add_argument("--out", default=None, help="default: next to --per_query")
args = p.parse_args()


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


rows = read_jsonl(args.per_query)
acc = defaultdict(lambda: defaultdict(list))   # task -> retriever -> [acc]
given_hit = defaultdict(list)                  # task -> [acc] where every needed memory was in context
n_needed = {}
for r in rows:
    acc[r["task"]][r["retriever"]].append(r["acc"])
    n_needed[r["task"]] = r["n_needed"]
    if r["retriever"] != "none" and r["needed_hit"] == 1.0:
        given_hit[r["task"]].append(r["acc"])
present = {r["retriever"] for r in rows}
missing = {"none", "oracle"} - present
assert not missing, f"per_query needs {missing}"
baselines = [b for b in BASELINES if b in present]

recog = json.loads(Path(args.skill_recognition).read_text()) if args.skill_recognition else None

table = []
for task, d in sorted(acc.items()):
    m = {k: sum(v) / len(v) for k, v in d.items()}
    best = max(baselines, key=lambda b: m[b])
    n_or = len(d["oracle"])
    gh = given_hit[task]
    row = {"task": task, "n": n_or, "n_needed": n_needed[task], "none": m["none"], "oracle": m["oracle"],
           "oracle_lo": wilson(sum(d["oracle"]), n_or)[0], "best_baseline": best, "best_acc": m[best],
           "gap": m["oracle"] - m[best], "acc_given_needed": sum(gh) / len(gh) if gh else float("nan"),
           **{b: m[b] for b in baselines}}
    if n_or < args.min_n:
        row["label"] = "too_few"
    elif m["none"] >= args.none_max:
        row["label"] = "memory_free"
    elif m["oracle"] < args.oracle_min:
        row["label"] = "capacity_limited"
    elif row["gap"] < args.gap_min:
        row["label"] = "solved"
    else:
        row["label"] = "hard"
    reasons = []
    if row["label"] == "hard":
        if not (row["acc_given_needed"] >= args.oracle_min):
            reasons.append("use_failure")
        if recog is not None:
            weak = [s for s in task.split("+") if recog.get(s, 0.0) < args.skill_min]
            if weak:
                reasons.append("unrecognized:" + ",".join(weak))
        if row["n_needed"] < args.min_needed:
            reasons.append("few_needed")
    row["in_S"] = row["label"] == "hard" and not reasons
    row["S_excluded_by"] = ";".join(reasons)
    table.append(row)

out = Path(args.out or Path(args.per_query).parent)
out.mkdir(parents=True, exist_ok=True)
with open(out / "task_selection.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)

H = [r["task"] for r in table if r["label"] == "hard"]
S = [r["task"] for r in table if r["in_S"]]
counts = defaultdict(int)
for r in table:
    counts[r["label"]] += 1
(out / "task_selection.json").write_text(json.dumps(
    {"args": vars(args), "counts": counts, "H": H, "S": S,
     "S_by_n_needed": {k: sum(n_needed[t] == k for t in S) for k in (1, 2, 3)}}, indent=2))

print(dict(counts), f"| H = {len(H)} tasks, S = {len(S)} tasks")
for k in (1, 2, 3):
    rs = [r for r in table if r["n_needed"] == k and r["label"] != "too_few"]
    if rs:
        print(f"n_needed={k}: {len(rs)} tasks, hard {sum(r['label'] == 'hard' for r in rs)}, "
              f"in S {sum(r['in_S'] for r in rs)}")
