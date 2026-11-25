"""H1 and H2 for learner C from the full Colab run (results_pipe.tgz unpacked into RUN).

    python final_h1_h2.py RUN_DIR

RUN_DIR holds labels_retriever.jsonl (all 3,000 retriever-split queries), retriever_*_curve.json and
results_test_learned_gt/per_query.jsonl (learned = utility-trained, gt = relevance-trained; k = |N|).
Baselines (none, random, BM25, similarity, oracle) come from results/C_cot_9k/results_test_baselines.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
from subset_and_labels import SUBSETS, auroc  # noqa: E402

run = Path(sys.argv[1])
data = A.data_dir(2)
retr = {q["id"]: q for q in A.T.read_jsonl(data / "retriever.jsonl")}
test = {q["id"]: q for q in A.T.read_jsonl(data / "test.jsonl")}

labels = [json.loads(line) for line in open(run / "labels_retriever.jsonl") if line.strip().endswith("}")]
print(f"H1: utility labels for {len(labels)} retriever-split queries (learner C, R=64)")
for name, cond in SUBSETS[1:]:
    out = defaultdict(list)
    for r in labels:
        q = retr[r["id"]]
        if not cond(q):
            continue
        need = np.array([m["needed"] for m in q["memories"]])
        for key in ("u", "gain"):
            if key in r:
                s = np.asarray(r[key])
                out[key + "_auroc"].append(auroc(s[need], s[~need]))
                out[key + "_top1"].append(bool(need[int(s.argmax())]))
        out["r2"].append(r["r2"])
    print(f"  {name:26} n={len(out['r2']):4}  utility AUROC {np.nanmean(out['u_auroc']):.3f} top-1 {np.mean(out['u_top1']):.2f}"
          f" | gain AUROC {np.nanmean(out['gain_auroc']):.3f} top-1 {np.mean(out['gain_top1']):.2f} | R2 {np.mean(out['r2']):.2f}")

for f in sorted(run.glob("retriever_*_curve.json")):
    g = json.loads(f.read_text()).get("gate")
    print(f"gate/hit {f.stem}: {g}")

rows = [json.loads(line) for line in open(run / "results_test_learned_gt/per_query.jsonl")]
rows += [json.loads(line) for line in open(HERE / "results/C_cot_9k/results_test_baselines/per_query.jsonl")
         if json.loads(line)["retriever"] in ("none", "random", "bm25", "similarity", "oracle")]
print("\nH2: test, k = |N| (accuracy, needed-skill hit rate)")
order = ["none", "random", "bm25", "similarity", "gt", "learned", "oracle"]
for name, cond in SUBSETS:
    acc, hit = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["k"] in ("n", "0") and cond(test[r["id"]]):
            acc[r["retriever"]].append(r["acc"])
            hit[r["retriever"]].append(r["hit"])
    print(f"  {name:26} n={len(acc['none']):4}  " + "  ".join(
        f"{k} {np.mean(acc[k]):.3f} (hit {np.mean(hit[k]):.2f})" for k in order if acc[k]))
