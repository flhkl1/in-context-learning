"""Tables for the 2026-11-24 learner diagnostics, from the saved per_query.jsonl files.

    python experiments/2026-11-24_learner_diagnostics/analyze.py

Regenerates the testbeds it needs (make_data.py defaults are seeded and deterministic) into
experiments/2026-11-24_learner_diagnostics/data*/ (git-ignored size, ~25 MB), then prints:
  1. accuracy with 95% cluster-bootstrap intervals (from summary.json),
  2. error types: correct / right skills but wrong parameters / execution error
     (the output is not the answer under ANY parameter values of the task's skills),
  3. per skill: how often each parametric step uses the query's true parameter,
     given the learner's own previous step (CoT runs only).
"""
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icl_retrieval import tasks as T  # noqa: E402

RUNS = {  # name: (results dir, trace targets?, examples per memory, label)
    "A": ("A_final_answer", False, 2, "final answer only"),
    "B": ("B_final_answer_all_combos", False, 2, "final answer, learner sees all combos"),
    "C": ("C_cot_9k", True, 2, "CoT (intermediate steps), 9k steps"),
    "D": ("D_cot_15k", True, 2, "CoT, 15k steps"),
    "E": ("E_cot_4examples", True, 4, "CoT, 4 examples per memory"),
}


def data_dir(pairs):
    d = HERE / f"data_pairs{pairs}"
    if not (d / "test.jsonl").exists():
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), ICL_PAIRS=str(pairs))
        subprocess.run([sys.executable, str(ROOT / "scripts/make_data.py"), "--out", str(d), "--mode", "named"],
                       check=True, env=env, capture_output=True)
    return d


def final(pred, trace):
    return pred.split("|")[-1].split(":")[-1].strip() if trace else pred


def classify(q, pred):
    pred = pred.replace(" ", "")
    sk = [s for s in q["task"] if len(T.SKILLS[s][1]) > 1]
    answers = {T.run(tuple(q["task"]), q["input"], {**q["world"], **dict(zip(sk, c))})
               for c in itertools.product(*[T.SKILLS[s][1] for s in sk])}
    if pred == q["target"]:
        return "correct"
    return "wrong parameters" if pred in answers else "execution error"


def main():
    for key, (d, trace, pairs, label) in RUNS.items():
        print(f"\n=== {key}: {label}")
        for res in sorted((HERE / "results" / d).glob("results_*")):
            s = json.loads((res / "summary.json").read_text())["summary"]
            row = "  ".join(f"{k.split('@')[0]} {v['all']['acc']:.3f} [{v['all']['acc_ci'][0]:.2f},{v['all']['acc_ci'][1]:.2f}]"
                            for k, v in s.items())
            print(f"  {res.name:<22} {row}   ceiling {next(iter(s.values()))['all']['ceiling']:.3f}")
        split_file = {"results_val": "val", "results_val_step3000": "val", "results_val_step6000": "val",
                      "results_test": "test", "results_trainchk": None}
        for res in sorted((HERE / "results" / d).glob("results_*")):
            split = split_file.get(res.name)
            if split is None:
                continue
            qs = {q["id"]: q for q in T.read_jsonl(data_dir(pairs) / f"{split}.jsonl")}
            rows = [json.loads(line) for line in open(res / "per_query.jsonl")]
            for name in ("none", "oracle"):
                rr = [r for r in rows if r["retriever"] == name]
                c = Counter(classify(qs[r["id"]], final(r["pred"], trace)) for r in rr)
                print(f"  {res.name:<22} {name:>6} errors: " +
                      ", ".join(f"{k} {c[k] / len(rr):.0%}" for k in ("correct", "wrong parameters", "execution error")))
                if trace:
                    ok, n = Counter(), Counter()
                    for r in rr:
                        q = qs[r["id"]]
                        parts = [p.split(":")[-1].replace(" ", "").strip() for p in r["pred"].split("|")]
                        prev = q["input"]
                        for i, s in enumerate(q["task"][:len(parts)]):
                            if len(T.SKILLS[s][1]) > 1:
                                n[s] += 1
                                ok[s] += parts[i] == T.SKILLS[s][0](prev, q["world"][s])
                            prev = parts[i]
                    print(f"  {'':<22} {name:>6} true param per step: " +
                          ", ".join(f"{s} {ok[s]}/{n[s]}" for s in sorted(n)))


if __name__ == "__main__":
    main()
