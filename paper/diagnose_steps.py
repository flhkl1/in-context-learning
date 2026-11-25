"""Where does a step-by-step learner go wrong? Reads an evaluate.py per_query.jsonl.

    python paper/diagnose_steps.py DATA_DIR/val.jsonl RUN/results_val_sanity/per_query.jsonl

For every prediction, walk the true trace segment by segment and classify the first
wrong segment:
  right_skill_other_param  the step applied the right skill with another parameter value
                           (which one: default / other) -> the learner ignored the memory
  wrong                    anything else (garbled, wrong skill, wrong length)
Also prints mean loss and loss reduction (sensitivity) per retriever, and accuracy by
whether the needed step memories were in context.
"""
import collections
import json
import sys

from icl_retrieval.tasks import REGISTRY, read_jsonl, spaced, trace

queries = {q["id"]: q for q in read_jsonl(sys.argv[1])}
rows = [json.loads(line) for line in open(sys.argv[2])]

stats = collections.defaultdict(collections.Counter)
loss = collections.defaultdict(list)
for r in rows:
    key = f"{r['retriever']}@k={r['k']}"
    q = queries[r["id"]]
    loss[key].append((r["loss"], r["sensitivity"]))
    segs = [s.strip() for s in r["pred"].split("->")]
    tr = trace(q["task"], q["input"], q["world"])
    c = stats[key]
    c["n"] += 1
    if r["acc"]:
        c["correct"] += 1
        continue
    for i, name in enumerate(q["task"]):
        got = segs[i] if i < len(segs) else ""
        if got == spaced(tr[i + 1]):
            continue
        fn, values = REGISTRY[name]
        alt = {v: spaced(fn(tr[i], v)) for v in values if v != q["world"][name]}
        hit = [v for v, s in alt.items() if s == got]
        if hit:
            kind = "default" if hit[0] == values[0] else "other"
            c[f"step{i + 1}_right_skill_{kind}_param"] += 1
            c[f"param_err:{name}"] += 1
        else:
            c[f"step{i + 1}_wrong"] += 1
        break
    else:
        c["extra_or_format"] += 1

for key, c in stats.items():
    L = loss[key]
    print(f"\n{key}: acc {c['correct'] / c['n']:.3f}  mean loss {sum(a for a, _ in L) / len(L):.4f}  "
          f"sensitivity {sum(b for _, b in L) / len(L):+.4f}")
    for k, v in sorted(c.items()):
        if k not in ("n", "correct"):
            print(f"   {k:<36} {v:>4}  ({v / c['n']:.2f})")
