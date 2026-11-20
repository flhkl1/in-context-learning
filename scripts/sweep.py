"""Grid sweep, scored on the validation split. Test is never touched.

Learner stage: train one LoRA learner per config, then evaluate it on val with the
none / random / oracle retrievers. A good learner has high oracle accuracy and a
large gap over none (it uses its context).

    python scripts/sweep.py learner --out sweeps/learner \
        --grid lr=1e-4,2e-4 steps=1000,2000 adherence=0.5,1.0

Retriever stage: with one fixed run (trained learner, labels, embeddings), train one
retriever per config and evaluate the learned retriever on val. Compare configs by
val accuracy or loss, not by val KL: KL targets change with tau.

    python scripts/sweep.py retriever --run runs/seed0 --out sweeps/retriever \
        --grid tau=0.03,0.1,0.3 lr=1e-4,3e-4

--grid names are the training script's own flags. Any other unknown flags (e.g.
--seed 1) are passed to the training script unchanged. Finished configs are skipped,
so an interrupted sweep resumes. Results: {out}/sweep.csv.
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("stage", choices=["learner", "retriever"])
p.add_argument("--grid", nargs="+", required=True, help="flag=v1,v2,... per training flag")
p.add_argument("--out", required=True, help="sweep directory")
p.add_argument("--run", help="retriever stage: run with the trained learner, labels and embeddings")
p.add_argument("--data_dir", default="data")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--eval_limit", type=int, default=None, help="evaluate on the first N val queries")
args, extra = p.parse_known_args()
if args.stage == "retriever" and not args.run:
    p.error("the retriever stage needs --run")

keys, values = zip(*(g.split("=", 1) for g in args.grid))
grid = [dict(zip(keys, combo)) for combo in itertools.product(*(v.split(",") for v in values))]
out = Path(args.out)
scripts = Path(__file__).parent
limit = ["--limit", str(args.eval_limit)] if args.eval_limit else []


def call(script, *a):
    subprocess.run([sys.executable, str(scripts / script), *map(str, a)], check=True)


rows = []
for i, cfg in enumerate(grid, 1):
    name = "_".join(f"{k}={v}" for k, v in cfg.items())
    d = out / name
    flags = [x for k, v in cfg.items() for x in (f"--{k}", v)]
    result = d / "val" / "summary.json"
    print(f"[{i}/{len(grid)}] {name}", flush=True)
    if not result.exists():
        if args.stage == "learner":
            call("train_learner.py", "--data", f"{args.data_dir}/learner.jsonl", "--out", d / "learner",
                 "--model", args.model, *flags, *extra)
            call("evaluate.py", "--data_dir", args.data_dir, "--run", d, "--split", "val",
                 "--retrievers", "none", "random", "oracle", "--model", args.model, "--out", d / "val", *limit)
        else:
            call("train_retriever.py", "--data_dir", args.data_dir, "--run", args.run,
                 "--out", d / "retriever.pt", "--model", args.model, *flags, *extra)
            call("evaluate.py", "--data_dir", args.data_dir, "--run", args.run, "--split", "val",
                 "--retrievers", "learned", "--retriever", d / "retriever.pt", "--model", args.model,
                 "--out", d / "val", *limit)
    summary = json.loads(result.read_text())["summary"]
    rows.append(cfg | {f"{r}_{m}": round(s["all"][m], 4) for r, s in summary.items() for m in ("acc", "loss")})

with open(out / "sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

cols = list(rows[0])
print("\n" + "".join(f"{c:>14}" for c in cols))
for r in rows:
    print("".join(f"{r[c]!s:>14}" for c in cols))
print(f"\nsaved {out / 'sweep.csv'}")
