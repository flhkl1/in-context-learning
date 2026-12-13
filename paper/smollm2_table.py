"""SmolLM2-1.7B learner: test accuracy per retriever and the registered contrasts, as for learners 1-3.

Reads experiments/2026-12-11_smollm2/matched/results_*/per_query.jsonl.gz (unpacked with
compact_results.py). These per-query files are not in git; without them the script stops and leaves the
committed paper/results/smollm2.json as it is (smollm2_colab_eval.py computes the same table on the
machine that ran the SmolLM2 pipeline). Accuracy per query is averaged over retriever seeds; intervals are 95% cluster
bootstraps over the 40 test skill combinations (matched_table.boot). Writes paper/results/smollm2.json.

  PYTHONPATH=src:paper python paper/smollm2_table.py
"""
import json
import sys

from matched_table import boot, has_free
from pooled import ROOT, load_learner

FOLDER = ROOT / "experiments/2026-12-11_smollm2/matched"
CONTRASTS = [("utility", "relevant"), ("utility", "needed"), ("utility", "single"), ("single", "relevant"),
             ("utility", "similarity")]


def main():
    if not any(FOLDER.glob("results_*/per_query.jsonl.gz")):
        sys.exit(f"No SmolLM2 per-query results in {FOLDER} (they are not in git). Unpack them there with "
                 "paper/compact_results.py first; paper/results/smollm2.json was left unchanged.")
    acc = load_learner(FOLDER)
    out = {"accuracy": {}, "contrasts": []}
    for k in sorted(acc, key=lambda x: (x != "n", x)):
        out["accuracy"][k] = {n: 100 * sum(v.values()) / len(v) for n, v in sorted(acc[k].items())}
        print(f"k={k}: " + "  ".join(f"{n} {a:.1f}" for n, a in out["accuracy"][k].items()))
        for a, b in CONTRASTS:
            if a in acc[k] and b in acc[k]:
                ids = sorted(set(acc[k][a]) & set(acc[k][b]))
                diff = {i: 100 * (acc[k][a][i] - acc[k][b][i]) for i in ids}
                m, lo, hi = boot(diff, ids)
                row = {"k": k, "a": a, "b": b, "diff": m, "lo": lo, "hi": hi, "n": len(ids)}
                if (a, b) == ("utility", "relevant"):
                    for name, sel in (("with_free", True), ("without_free", False)):
                        sub = [i for i in ids if has_free(i) == sel]
                        row[name] = dict(zip(("diff", "lo", "hi"), boot(diff, sub)), n=len(sub))
                out["contrasts"].append(row)
                print(f"   {a} - {b}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    (ROOT / "paper/results/smollm2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
