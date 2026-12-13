"""Do utility labels depend on the loss? Compares the labels of scripts/label_variants.py
(docs/loss_variants_spec.md on the research-log branch).

  A  full NLL    B  answer-only NLL    C  0/1 failure (greedy generation)

Per variant: AUROC of u for needed vs other memories, full coverage of the top-|N| memories by u,
mean u of needed / relevant-but-not-needed / irrelevant memories, fit R^2, and the mean u of the step
memories of needed skills split by whether the skill is the task's last step.
B and C against A: per-query Spearman of u, top-1 agreement and top-3 overlap.
Means over queries with 95% cluster-bootstrap intervals over skill combinations.
Under C a query whose 64 subsets all succeed (or all fail) gets u = 0: it carries no ranking, so
C's rows use only the queries where C varies, and A and B are also reported on that subset.

Also a worked example (--example): every memory's u under A, B and C, and the mean loss of the subsets
with and without the step memory of each skill of the task.

  python paper/loss_variants.py      # CPU, seconds; prints, writes paper/results/loss_variants.json
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from icl_retrieval.metrics import auroc, bootstrap_ci, top_k
from icl_retrieval.tasks import combo, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--run", default=str(ROOT / "experiments/2026-12-04_loss_variants"),
               help="labels_{A,B,C}.jsonl[.gz] from scripts/label_variants.py")
p.add_argument("--data", default=str(ROOT / "data/visible_steps/retriever.jsonl"))
p.add_argument("--saved", default=str(ROOT / "experiments/2026-12-03_matched/learner0/labels/labels_retriever.jsonl.gz"),
               help="the main labels (shuffled memory order), for a sanity check of A")
p.add_argument("--example", default="retriever-12", help="query id of the worked example")
p.add_argument("--out", default=str(ROOT / "paper/results/loss_variants.json"))
args = p.parse_args()

VARIANTS = {"A": "full NLL", "B": "answer NLL", "C": "0/1 success"}


def load(path):
    path = Path(path)
    if not path.exists() and Path(f"{path}.gz").exists():
        path = Path(f"{path}.gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def ranks(v):
    """Ranks with ties averaged."""
    v = np.asarray(v)
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inv]


def spearman(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def per_variant(q, lab):
    u = np.asarray(lab["u"])
    need = np.array([m["needed"] for m in q["memories"]])
    rel = np.array([m["relevant"] for m in q["memories"]])
    sel = top_k(u, len(q["needed"]))
    # Step memories of needed skills, split by whether the skill is the task's last step. With the earlier
    # steps teacher-forced, an answer-only loss can only see the last step's parameter.
    step = {q["memories"][j]["skills"][0]: j for j, m in enumerate(q["memories"]) if m["kind"] == "step"}
    last = [step[s] for s in q["needed"] if s == q["task"][-1] and s in step]
    early = [step[s] for s in q["needed"] if s != q["task"][-1] and s in step]
    return {"auroc_needed": auroc(u, need),
            "full_coverage": float(set(q["needed"]) <= {s for i in sel for s in q["memories"][i]["skills"]}),
            "u_needed": float(u[need].mean()),
            "u_relevant_not_needed": float(u[rel & ~need].mean()) if (rel & ~need).any() else float("nan"),
            "u_irrelevant": float(u[~rel].mean()) if (~rel).any() else float("nan"),
            "u_needed_last_step": float(u[last].mean()) if last else float("nan"),
            "u_needed_earlier_step": float(u[early].mean()) if early else float("nan"),
            "r2": float(lab["r2"])}


def agreement(u, ref):
    t3, r3 = set(top_k(u, 3)), set(top_k(ref, 3))
    return {"spearman": spearman(u, ref), "top1_agree": float(top_k(u, 1) == top_k(ref, 1)),
            "top3_overlap": len(t3 & r3) / 3}


def summarize(rows, metrics):
    out = {"n": len(rows)}
    for m in metrics:
        ok = [r for r in rows if not np.isnan(r[m])]
        out[m] = float(np.mean([r[m] for r in ok])) if ok else float("nan")
        out[f"{m}_ci"] = list(bootstrap_ci(ok, m)) if ok else None
        if len(ok) < len(rows):
            out[f"{m}_n"] = len(ok)
    return out


labels = {v: load(Path(args.run) / f"labels_{v}.jsonl") for v in VARIANTS}
qs = {q["id"]: q for q in read_jsonl(args.data)}
ids = [i for i in labels["A"] if all(i in labels[v] for v in VARIANTS)]
c_varies = [i for i in ids if np.ptp(labels["C"][i]["losses"]) > 0]

result = {"n_queries": len(ids), "n_queries_C_varies": len(c_varies),
          "mean_failure_rate_C": float(np.mean([np.mean(labels["C"][i]["losses"]) for i in ids])),
          "variants": VARIANTS, "per_variant": {}, "vs_A": {}}
VMETRICS = ["auroc_needed", "full_coverage", "u_needed", "u_relevant_not_needed", "u_irrelevant", "r2",
            "u_needed_last_step", "u_needed_earlier_step"]
AMETRICS = ["spearman", "top1_agree", "top3_overlap"]
for subset, sid in [("all", ids), ("C_varies", c_varies)]:
    for v in VARIANTS:
        if v == "C" and subset == "all":
            continue
        rows = [per_variant(qs[i], labels[v][i]) | {"combo": combo(qs[i])} for i in sid]
        result["per_variant"][f"{v}|{subset}"] = summarize(rows, VMETRICS)
    for v in ["B", "C"]:
        if v == "C" and subset == "all":
            continue
        rows = [agreement(labels[v][i]["u"], labels["A"][i]["u"]) | {"combo": combo(qs[i])} for i in sid]
        result["vs_A"][f"{v}|{subset}"] = summarize(rows, AMETRICS)
rows = [agreement(labels["C"][i]["u"], labels["B"][i]["u"]) | {"combo": combo(qs[i])} for i in c_varies]
result["vs_A"]["C_vs_B|C_varies"] = summarize(rows, AMETRICS)

if Path(args.saved).exists():
    saved = load(args.saved)
    rows = [{"spearman": spearman(labels["A"][i]["u"], saved[i]["u"]),
             "loss_pearson": float(np.corrcoef(labels["A"][i]["losses"], saved[i]["losses"])[0, 1]),
             "combo": combo(qs[i])} for i in ids if i in saved]
    result["sanity_A_vs_saved_labels"] = summarize(rows, ["spearman", "loss_pearson"])


def masks(lab):
    return np.array([[(v >> i) & 1 for i in range(len(lab["u"]))] for v in lab["masks"]], dtype=bool)


if args.example in c_varies:
    q = qs[args.example]
    step = {m["skills"][0]: j for j, m in enumerate(q["memories"]) if m["kind"] == "step"}
    mems = [{"kind": m["kind"], "skills": m["skills"], "needed": m["needed"], "relevant": m["relevant"],
             **{v: labels[v][q["id"]]["u"][j] for v in VARIANTS}} for j, m in enumerate(q["memories"])]
    with_without = {}
    for s_ in q["task"]:
        if s_ in step:
            j = step[s_]
            with_without[s_] = {v: [float(np.mean(np.asarray(labels[v][q["id"]]["losses"])[mk[:, j]])),
                                    float(np.mean(np.asarray(labels[v][q["id"]]["losses"])[~mk[:, j]]))]
                                for v in VARIANTS for mk in [masks(labels[v][q["id"]])]}
    result["example"] = {"id": q["id"], "task": q["task"], "input": q["input"], "target": q["target"],
                         "memories": mems, "step_memory_with_without": with_without}


def fmt(s, m):
    if s.get(m) is None or np.isnan(s[m]):
        return "–"
    ci = s.get(f"{m}_ci")
    small = abs(s[m]) < 0.01
    f = (lambda x: f"{x:+.4f}") if small or m.startswith("u_") else (lambda x: f"{x:.2f}")
    return f"{f(s[m])} [{f(ci[0])}, {f(ci[1])}]" if ci else f(s[m])


print(f"{len(ids)} queries; C varies on {len(c_varies)}; mean failure rate under C {result['mean_failure_rate_C']:.2f}\n")
print("| labels | queries | AUROC needed | full coverage | u needed | u relevant, not needed | u irrelevant | R² "
      "| u needed, last step | u needed, earlier step |")
print("|---|---|---|---|---|---|---|---|---|---|")
for key, s in result["per_variant"].items():
    v, subset = key.split("|")
    print(f"| {v} {VARIANTS[v]} | {subset} ({s['n']}) | " + " | ".join(fmt(s, m) for m in VMETRICS) + " |")
print("\n| comparison | queries | Spearman of u | top-1 agreement | top-3 overlap |")
print("|---|---|---|---|---|")
for key, s in result["vs_A"].items():
    name, subset = key.split("|")
    name = name if "_vs_" in name else f"{name}_vs_A"
    print(f"| {name.replace('_vs_', ' vs ')} | {subset} ({s['n']}) | " + " | ".join(fmt(s, m) for m in AMETRICS) + " |")
if "sanity_A_vs_saved_labels" in result:
    s = result["sanity_A_vs_saved_labels"]
    print(f"\nSanity: A vs the saved labels (same masks, shuffled order): Spearman of u {fmt(s, 'spearman')}, "
          f"Pearson of losses {fmt(s, 'loss_pearson')}")
if "example" in result:
    e = result["example"]
    print(f"\nWorked example {e['id']}: task {', '.join(e['task'])}, {e['input']} -> {e['target']}")
    print("\n| memory | kind | skills | needed | u under A | u under B | u under C |")
    print("|---|---|---|---|---|---|---|")
    for j, m in enumerate(e["memories"]):
        print(f"| {j} | {m['kind']} | {'+'.join(m['skills'])} | {'yes' if m['needed'] else ''} | "
              f"{m['A']:+.3f} | {m['B']:+.3f} | {m['C']:+.2f} |")
    print("\n| step memory | A: mean loss with / without | B: with / without | C: failure rate with / without |")
    print("|---|---|---|---|")
    for s_, ww in e["step_memory_with_without"].items():
        print(f"| {s_} | {ww['A'][0]:.3f} / {ww['A'][1]:.3f} | {ww['B'][0]:.3f} / {ww['B'][1]:.3f} | "
              f"{ww['C'][0]:.2f} / {ww['C'][1]:.2f} |")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(result, indent=2))
print(f"\nwrote {args.out}")
