"""Live status of a matched run: what has finished, accuracy so far, and the running contrasts.

Reads whatever per_query.jsonl files exist under RUN/matched (and RUN/results_val_sanity, the learner
curve and labels, when present), so it can be run at any time while a queue is going.

  python paper/status.py                                    # M5 run (runs/local/visible)
  python paper/status.py --run /content/drive/MyDrive/icl-retrieval-draft/runs/visible_learner1 \
      --data /content/drive/MyDrive/icl-retrieval-draft/data_visible_steps   # a Colab seed
  python paper/status.py --out runs/local/STATUS.md         # also write a markdown copy
"""
import argparse
import collections
import datetime
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/local/visible")
p.add_argument("--data", default="data/visible_steps")
p.add_argument("--out", default=None)
args = p.parse_args()
run, data = Path(args.run), Path(args.data)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


lines = [f"# Status of {run}  ({datetime.datetime.now():%Y-%m-%d %H:%M})", ""]

# Learner and gate
curve = run / "learner/curve.json"
partial = run / "learner/curve_partial.json"
if curve.exists() or partial.exists():
    c = json.loads((curve if curve.exists() else partial).read_text())
    pts = c.get("curve", c.get("val", []))
    last = pts[-1] if isinstance(pts, list) and pts else {}
    lines.append(f"**Learner:** {'done' if curve.exists() else 'training'}; last validation point: "
                 + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in last.items()))
gate = run / "results_val_sanity/summary.json"
if gate.exists():
    s = json.loads(gate.read_text())["summary"]
    lines.append("**Sanity gate (val):** " + ", ".join(f"{k} {v['all']['acc']:.3f}" for k, v in s.items()))
for split in ["val", "retriever"]:
    f = run / f"labels_{split}.jsonl"
    if f.exists():
        lines.append(f"**Labels {split}:** {sum(1 for _ in open(f))} queries")
lines.append("")

# Test results so far
files = sorted((run / "matched").glob("results_*/per_query.jsonl")) if (run / "matched").exists() else []
if not files:
    lines.append("No test results yet.")
else:
    test = {q["id"]: q for q in read_jsonl(data / "test.jsonl")}
    acc = collections.defaultdict(lambda: collections.defaultdict(dict))  # (name,k) -> seed -> id -> acc
    for f in files:
        tag = f.parent.name.rsplit("_", 1)[1]
        seed = tag[1:] if tag.startswith("s") else tag
        for r in read_jsonl(f):
            acc[(r["retriever"], r["k"])][seed][r["id"]] = r["acc"]
    ks = sorted({k for _, k in acc}, key=lambda k: (k != "n", k))
    names = sorted({n for n, _ in acc}, key=lambda n: ["utility", "single", "relevant", "needed", "skillrule",
                                                       "similarity", "oracle", "none"].index(n)
                   if n in ["utility", "single", "relevant", "needed", "skillrule", "similarity", "oracle", "none"] else 99)
    lines.append(f"**Test accuracy so far** ({len(files)} result files; mean over finished retriever seeds, seed count in brackets)")
    lines.append("")
    lines.append("| retriever | " + " | ".join(f"k={k}" for k in ks) + " |")
    lines.append("|---|" + "---|" * len(ks))
    for n in names:
        cells = []
        for k in ks:
            runs = acc.get((n, k))
            cells.append(f"{100 * np.mean([np.mean(list(v.values())) for v in runs.values()]):.1f} [{len(runs)}]"
                         if runs else "")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines.append("")
    # Running contrasts (point estimates only; intervals come from paper/matched_table.py)
    lines.append("**Running contrasts** (utility minus other, seed-averaged, all / with parameter-free skill / without)")
    lines.append("")
    from_free = lambda i: any(s in {"reverse", "sort", "atbash", "swap_ends"} for s in test[i]["task"])
    for k in ks:
        if ("utility", k) not in acc:
            continue
        u = acc[("utility", k)]
        for other in ["single", "relevant", "needed", "skillrule"]:
            if (other, k) not in acc:
                continue
            o = acc[(other, k)]
            ids = set.intersection(*(set(v) for v in u.values()), *(set(v) for v in o.values()))
            if not ids:
                continue
            d = {i: np.mean([v[i] for v in u.values()]) - np.mean([v[i] for v in o.values()]) for i in ids}
            parts = [np.mean([d[i] for i in ids if f(i)]) if any(f(i) for i in ids) else float("nan")
                     for f in (lambda i: True, from_free, lambda i: not from_free(i))]
            lines.append(f"- k={k}, utility − {other}: " + " / ".join(f"{100 * x:+.1f}" for x in parts)
                         + f"  (n={len(ids)})")

text = "\n".join(lines)
print(text)
if args.out:
    Path(args.out).write_text(text + "\n")
