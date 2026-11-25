"""Step 0: does WHICH example is in context matter to a frozen LLM?

For each query, score every candidate memory by gain = L(none) - L(m), then report
mean gain for same-rule vs other-rule candidates. Writes results/usefulness.json.

    python scripts/measure_usefulness.py --model Qwen/Qwen2.5-0.5B --n-queries 50
"""
import argparse
import json
import random
import statistics as st
from pathlib import Path

from icl_retrieval import HFCausalLM, usefulness
from icl_retrieval.toy_task import RULES, make_example, make_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--n-queries", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/usefulness.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    model = HFCausalLM(args.model)
    rows = []
    for qi in range(args.n_queries):
        rule = rng.choice(list(RULES))
        q = make_example(rule, rng)
        pool = make_pool(rng)
        base, gains = usefulness(model, q.input, q.output, pool)
        for c, g in zip(pool, gains):
            rows.append({"q": qi, "rule": rule, "cand_rule": c.meta["rule"], "base": base, "gain": g})

    same = [r["gain"] for r in rows if r["rule"] == r["cand_rule"]]
    other = [r["gain"] for r in rows if r["rule"] != r["cand_rule"]]
    print(f"mean gain, same-rule  memory: {st.mean(same):+.3f}  (n={len(same)})")
    print(f"mean gain, other-rule memory: {st.mean(other):+.3f}  (n={len(other)})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
the 