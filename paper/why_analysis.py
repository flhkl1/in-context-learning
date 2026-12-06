"""Why loss-trained retrievers beat relevance-trained ones (CPU only, from archived files).

1. Labels, per learner: mean utility u and single gain g of three kinds of memory in the training pools:
   needed (shows a parameter the query needs), relevant but not needed (shows a skill of the task whose
   parameter the model does not need, e.g. reverse), and irrelevant (no skill of the task).
2. Slots, per retriever and budget: of the memories each retriever puts in the prompt on the test set,
   the share that are needed, relevant but not needed, and irrelevant; the share of queries whose
   selection shows every needed parameter (full coverage); and the share of picks that are composite
   memories. Averaged over retriever seeds, then learners.

  PYTHONPATH=src:paper python paper/why_analysis.py     # prints, writes paper/results/why.json
"""
import collections
import json

import numpy as np

from pooled import EXP, NAMES, ROOT, read_jsonl

KINDS = ["needed", "relevant, not needed", "irrelevant"]
RETRIEVERS = ["utility", "single", "relevant", "needed", "similarity", "simlearner", "best_subset", "oracle"]
KS = ["1", "2", "n", "3", "4", "5"]


def kind(m):
    return "needed" if m["needed"] else "relevant, not needed" if m["relevant"] else "irrelevant"


def labels():
    train = {q["id"]: q for q in read_jsonl(ROOT / "data/visible_steps/retriever.jsonl")}
    out = {}
    for folder in sorted(EXP.glob("learner*")):
        f = folder / "labels/labels_retriever.jsonl.gz"
        if not f.exists():
            continue
        vals = {lab: collections.defaultdict(list) for lab in ("u", "gain")}
        for r in read_jsonl(f):
            for m, u, g in zip(train[r["id"]]["memories"], r["u"], r["gain"]):
                vals["u"][kind(m)].append(u)
                vals["gain"][kind(m)].append(g)
        out[NAMES.get(folder.name, folder.name)] = {
            lab: {kd: {"mean": float(np.mean(v[kd])), "n": len(v[kd])} for kd in KINDS} for lab, v in vals.items()}
    return out


def slots():
    test = {q["id"]: q for q in read_jsonl(ROOT / "data/visible_steps/test.jsonl")}
    # stats[(retriever, k)][learner] -> list of per-run dicts
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    for folder in sorted(EXP.glob("learner*")):
        learner = NAMES.get(folder.name, folder.name)
        for f in sorted(folder.glob("results_*/per_query.jsonl.gz")):
            runs = collections.defaultdict(list)
            for r in read_jsonl(f):
                if r["retriever"] in RETRIEVERS and r["k"] in KS:
                    runs[(r["retriever"], r["k"])].append(r)
            for key, rows in runs.items():
                picks = collections.Counter()
                cover, composite, total = [], 0, 0
                for r in rows:
                    q = test[r["id"]]
                    mems = [q["memories"][i] for i in r["selected"]]
                    picks.update(kind(m) for m in mems)
                    composite += sum(m["kind"] == "composite" for m in mems)
                    total += len(mems)
                    shown = {s for m in mems if m["needed"] for s in m["skills"]}
                    cover.append(set(q["needed"]) <= shown)
                row = {kd: picks[kd] / total for kd in KINDS}
                row.update({"full coverage": float(np.mean(cover)), "composite": composite / total})
                stats[key][learner].append(row)
    out = {}
    for (name, k), by_learner in stats.items():
        per = [{c: np.mean([run[c] for run in runs]) for c in runs[0]} for runs in by_learner.values()]
        out[f"{name}@{k}"] = {c: float(np.mean([p[c] for p in per])) for c in per[0]} | {"learners": len(per)}
    return out


def main():
    result = {"labels": labels(), "slots": slots()}
    print("Mean label of each kind of memory (training pools)")
    for learner, d in result["labels"].items():
        for lab, v in d.items():
            print(f"  {learner:<10} {lab:<5} " + "  ".join(f"{kd} {v[kd]['mean']:+.4f}" for kd in KINDS))
    print("\nShare of prompt slots (test), averaged over seeds then learners")
    cols = KINDS + ["full coverage", "composite"]
    print(f"{'':>18}" + "".join(f"{c:>22}" for c in cols))
    for k in KS:
        for name in RETRIEVERS:
            s = result["slots"].get(f"{name}@{k}")
            if s:
                print(f"{name + '@' + k:>18}" + "".join(f"{s[c]:>22.3f}" for c in cols) + f"  [{s['learners']}]")
    out = ROOT / "paper/results/why.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
