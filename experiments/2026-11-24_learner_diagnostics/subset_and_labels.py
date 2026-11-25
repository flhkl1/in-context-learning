"""Where memories matter for the CoT learner (run C), and what interim utility labels find there.

    python experiments/2026-11-24_learner_diagnostics/subset_and_labels.py

1. Test accuracy and needed-skill hit rate of none / random / BM25 / similarity / oracle (k = |N|, all
   1,000 test queries, results/C_cot_9k/results_test_baselines), split by whether repeat_last is a
   needed skill. repeat_last is the only parameter this learner reads from its memories.
2. Interim utility labels (R = 64, Bernoulli(1/2), learner C) for the retriever-split queries labeled on
   the home GPU so far (results/C_cot_9k/labels_partial): AUROC of utility and of single-memory gain
   for needed vs. other memories, and how often the top-scoring memory is a needed one.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

SUBSETS = [("only repeat_last needed", lambda q: q["needed"] == ["repeat_last"]),
           ("repeat_last among needed", lambda q: "repeat_last" in q["needed"]),
           ("repeat_last not needed", lambda q: "repeat_last" not in q["needed"]),
           ("all", lambda q: True)]


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    data = A.data_dir(2)
    test = {q["id"]: q for q in A.T.read_jsonl(data / "test.jsonl")}
    rows = [json.loads(line) for line in open(HERE / "results/C_cot_9k/results_test_baselines/per_query.jsonl")]
    print("1. Test, learner C, k = |N| (accuracy, needed-skill hit rate)")
    for name, cond in SUBSETS:
        acc, hit = defaultdict(list), defaultdict(list)
        for r in rows:
            if cond(test[r["id"]]):
                acc[r["retriever"]].append(r["acc"])
                hit[r["retriever"]].append(r["hit"])
        print(f"  {name:26} n={len(acc['none']):4}  " + "  ".join(
            f"{k} {np.mean(v):.3f} (hit {np.mean(hit[k]):.2f})" for k, v in acc.items()))

    retr = {q["id"]: q for q in A.T.read_jsonl(data / "retriever.jsonl")}
    labels = [json.loads(line) for f in sorted((HERE / "results/C_cot_9k/labels_partial").glob("*.jsonl"))
              for line in open(f) if line.strip().endswith("}")]
    print(f"\n2. Interim utility labels, learner C: {len(labels)} retriever-split queries")
    for name, cond in SUBSETS[1:]:
        out = defaultdict(list)
        for r in labels:
            q = retr[r["id"]]
            if not cond(q):
                continue
            need = np.array([m["needed"] for m in q["memories"]])
            for key in ("u", "gain"):
                s = np.asarray(r[key])
                out[key + "_auroc"].append(auroc(s[need], s[~need]))
                out[key + "_top1"].append(bool(need[int(s.argmax())]))
            out["r2"].append(r["r2"])
            out["base"].append(need.mean())
        print(f"  {name:26} n={len(out['r2']):4}  utility AUROC {np.nanmean(out['u_auroc']):.3f}, top-1 needed "
              f"{np.mean(out['u_top1']):.2f} | single gain AUROC {np.nanmean(out['gain_auroc']):.3f}, top-1 "
              f"{np.mean(out['gain_top1']):.2f} | R2 {np.mean(out['r2']):.2f} | needed share {np.mean(out['base']):.2f}")


if __name__ == "__main__":
    main()
