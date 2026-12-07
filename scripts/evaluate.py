"""Compare retrievers on held-out skill combinations (H2, H3, H4).

Each retriever picks the top-k memories from each query's pool; the selected memories
are shuffled (as in training and labeling) and the learner answers.
  none        demonstration / task only (H4); its accuracy is compared with the
              no-memory ceiling 1 / n_answers.
  random, bm25, similarity (base-model features), simlearner (same cosine on the learner's features), alignment (demo mode), oracle
  learned     the utility-trained retriever ({run}/retriever_utility.pt)
  gt          the same architecture trained on relevance ({run}/retriever_relevant.pt)
  skillrule   no query context: each memory scores the mean utility label, over the
              labeled retriever queries, of memories showing the same set of task skills
  --ckpt NAME=PATH (repeatable) adds any trained retriever under its own name
  best_subset the lowest-loss k-memory set per query, read from --oracle_sets
              (scripts/oracle_search.py). It reads the answer: an upper reference, not a method.

--k takes several values; "n" means each query's number of needed skills.
Results are grouped by surface-overlap tertile, task length and number of needed
skills, with cluster-bootstrap intervals over skill combinations.
With step-by-step data (make_data.py --steps), the learner writes every intermediate
string; acc scores only the final segment, steps_acc the whole continuation.
Use --split val for tuning, test for final results, stress for the forced
high / low similarity stress test.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from icl_retrieval import baselines
from icl_retrieval.learner import HFLearner
from icl_retrieval.metrics import overlap, skill_hit_rate, summarize, top_k
from icl_retrieval.retriever import cached_features, load_retriever
from icl_retrieval.tasks import build_prompt, combo, final_answer, read_jsonl, spaced, target_text, write_jsonl

ALL = ["none", "random", "bm25", "similarity", "simlearner", "alignment", "oracle", "learned", "gt", "skillrule"]

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data")
p.add_argument("--run", default="runs/seed0")
p.add_argument("--split", default="test", choices=["val", "test", "stress"])
p.add_argument("--ckpt", action="append", default=[], help="NAME=PATH of an extra trained retriever")
p.add_argument("--retrievers", nargs="+", default=None,
               help="default: all that apply (learned / gt only if their checkpoints exist)")
p.add_argument("--learned", default=None, help="default: {run}/retriever_utility.pt")
p.add_argument("--gt", default=None, help="default: {run}/retriever_relevant.pt")
p.add_argument("--oracle_sets", default=None,
               help="oracle_sets.jsonl from scripts/oracle_search.py; enables the retriever best_subset")
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", default=None, help="default: {run}/learner; pass 'none' for the base model")
p.add_argument("--k", nargs="+", default=["n", "3", "5"])
p.add_argument("--limit", type=int, default=None)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--select", default="topk", choices=["topk", "dedup"],
               help="dedup (exploratory): greedy in score order, skipping a memory if every skill it shows is already "
                    "shown by a picked one (refilled from the skipped ones if fewer than k remain). Rows are named <name>_dedup")
p.add_argument("--out", default=None, help="default: {run}/results_{split}")
args = p.parse_args()

run = Path(args.run)
out = Path(args.out or run / f"results_{args.split}")
ckpts = {"learned": Path(args.learned or run / "retriever_utility.pt"),
         "gt": Path(args.gt or run / "retriever_relevant.pt")}
ckpts.update({c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in args.ckpt})
data = Path(args.data_dir) / f"{args.split}.jsonl"
queries = read_jsonl(data)
mode = queries[0]["mode"]
best_sets = ({(r["id"], str(r["k"])): r["selected"] for r in read_jsonl(args.oracle_sets)}
             if args.oracle_sets else {})
names = args.retrievers or ([n for n in ALL if (n not in ckpts or ckpts[n].exists())
                             and (n != "alignment" or mode == "demo") and n not in ("skillrule", "simlearner")]
                            + (["best_subset"] if best_sets else []))

adapter = None if args.adapter == "none" else (args.adapter or str(run / "learner"))
learner = HFLearner.load(args.model, adapter=adapter, batch_size=args.batch_size)


def features(kind, layer, feat_adapter):
    q, m = cached_features(run, data, kind, layer, args.model, feat_adapter, lambda: learner)
    return q[:args.limit], m[:args.limit]


queries = queries[:args.limit]
rng = np.random.default_rng(args.seed)
scorers = {
    "random": lambda: [baselines.random_scores(q, rng) for q in queries],
    "bm25": lambda: [baselines.bm25_scores(q) for q in queries],
    "similarity": lambda: [baselines.similarity_scores(qe, me) for qe, me in zip(*features("base", -1, None))],
    # Same cosine rule on the fine-tuned learner's features, the ones the trained retrievers read.
    "simlearner": lambda: [baselines.similarity_scores(qe, me) for qe, me in zip(*features("learner", -1, adapter))],
    "alignment": lambda: [baselines.alignment_scores(q) for q in queries],
    "oracle": lambda: [baselines.oracle_scores(q) for q in queries],
}
def dedup_top_k(q, scores, k):
    picked, skipped, shown = [], [], set()
    for i in top_k(scores, len(scores)):
        skills = set(q["memories"][i]["skills"])
        if skills <= shown:
            skipped.append(i)
            continue
        picked.append(i)
        shown |= skills
        if len(picked) == k:
            return picked
    return picked + skipped[:k - len(picked)]


def skill_key(q, m):
    return tuple(sorted(set(m["skills"]) & set(q["task"])))


def skillrule():
    train = {q["id"]: q for q in read_jsonl(Path(args.data_dir) / "retriever.jsonl")}
    sums, counts = {}, {}
    for r in read_jsonl(run / "labels_retriever.jsonl"):
        q = train[r["id"]]
        for m, u in zip(q["memories"], r["u"]):
            key = skill_key(q, m)
            sums[key] = sums.get(key, 0.0) + u
            counts[key] = counts.get(key, 0) + 1
    table = {key: sums[key] / counts[key] for key in sums}
    return [np.array([table.get(skill_key(q, m), 0.0) for m in q["memories"]]) for q in queries]


scorers["skillrule"] = skillrule
for name, path in ckpts.items():
    def score(path=path):
        model, meta = load_retriever(path)
        q, m = features(meta["features"], meta["layer"], meta["adapter"])
        return model(q, m).detach().numpy()
    scorers[name] = score

ov = np.array([overlap(q) for q in queries])
cuts = np.quantile(ov, [1 / 3, 2 / 3])
level = ["low" if o <= cuts[0] else "mid" if o <= cuts[1] else "high" for o in ov]
targets = [target_text(q) for q in queries]
# Room for the longest target (step-by-step targets are ~3x longer than final answers).
max_new = max(len(t) for t in learner.tok(targets, add_special_tokens=False)["input_ids"]) + 4
loss_none = learner.batch_loss([build_prompt(q, []) for q in queries], targets).numpy()

rows = []
for name in names:
    scores = None if name in ("none", "best_subset") else scorers[name]()
    for k in (["0"] if name == "none" else args.k):
        rng = np.random.default_rng([args.seed, sum(map(ord, name)), len(k), ord(k[0])])  # order-independent shuffles
        sel = []
        for i, q in enumerate(queries):
            kk = len(q["needed"]) if k == "n" else int(k)
            if name == "best_subset":  # fixed sets from the oracle search, same k labels as --k
                idx = list(best_sets[(q["id"], k)])
            else:
                idx = [] if scores is None else (dedup_top_k(q, scores[i], kk) if args.select == "dedup"
                                                 else top_k(scores[i], kk))
            rng.shuffle(idx)  # same order statistics as training and labeling
            sel.append(idx)
        prompts = [build_prompt(q, [q["memories"][i] for i in idx]) for q, idx in zip(queries, sel)]
        loss = loss_none if name == "none" else learner.batch_loss(prompts, targets).numpy()
        preds = learner.generate(prompts, max_new_tokens=max_new)
        for i, (q, idx, pred) in enumerate(zip(queries, sel, preds)):
            rows.append({"retriever": name + ("_dedup" if args.select == "dedup" else ""), "k": k, "id": q["id"], "combo": combo(q), "sim": q["sim"],
                         "overlap": level[i], "n_skills": len(q["task"]), "n_needed": len(q["needed"]),
                         "acc": float(final_answer(pred) == spaced(q["target"])),
                         "steps_acc": float(pred == targets[i].strip()), "loss": float(loss[i]),
                         "sensitivity": float(loss_none[i] - loss[i]),
                         "hit": skill_hit_rate(q, idx) if idx else 0.0,
                         "ceiling": 1 / q["n_answers"], "pred": pred, "selected": idx})
        print(f"{name:>10}  {args.select}  k={k:<2} acc {np.mean([r['acc'] for r in rows[-len(queries):]]):.3f}", flush=True)

metrics = ["acc", "steps_acc", "loss", "sensitivity", "hit", "ceiling"]
by = ["sim", "n_skills", "n_needed"] if args.split == "stress" else ["overlap", "n_skills", "n_needed"]
summary = {f"{name}@k={k}": summarize([r for r in rows if r["retriever"] == name and r["k"] == k], metrics, by)
           for name, k in dict.fromkeys((r["retriever"], r["k"]) for r in rows)}
out.mkdir(parents=True, exist_ok=True)
write_jsonl(out / "per_query.jsonl", rows)
(out / "summary.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=2))

groups = ["all"] + [g for g in next(iter(summary.values())) if g.split("=")[0] == by[0]]
print(f"\n{args.split} accuracy (95% cluster-bootstrap interval)   "
      f"no-memory ceiling {np.mean([1 / q['n_answers'] for q in queries]):.3f}")
print(f"{'':>16}{'all':>22}" + "".join(f"{g:>14}" for g in groups[1:]) + f"{'hit':>8}")
for key, s in summary.items():
    lo, hi = s["all"]["acc_ci"]
    print(f"{key:>16}{s['all']['acc']:>9.3f} [{lo:.3f}, {hi:.3f}]"
          + "".join(f"{s[g]['acc']:>14.3f}" for g in groups[1:]) + f"{s['all']['hit']:>8.3f}")
