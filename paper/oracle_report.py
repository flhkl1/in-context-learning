"""Tables for docs/oracle_report.md, from the archived oracle results of every learner.

Reads experiments/2026-12-03_matched/learner*/oracle/:
  validation.json      decomposed search against brute force on the first 200 / 200 / 50 queries (the spec's check)
  exact_report.json    the same comparison on all 1,000 queries and the hindsight bound, from the full loss tables;
                       the bound again, confirmed by generation
  eval_bruteforce/     scripts/evaluate.py on the brute-force sets (best_subset) and the gold-needed rule (oracle)
  eval_decomposed/     the same on the decomposed-search sets
Accuracy is the usual path (memories shuffled); the hindsight numbers use ascending pool order and exact match
of the whole step-by-step target. Intervals: 95% paired cluster bootstrap over skill combinations, 2,000 resamples.

  python paper/oracle_report.py      # prints Markdown
"""
import collections
import json

import numpy as np

from pooled import EXP, NAMES, read_jsonl

KS = ["n", "1", "2", "3", "4", "5"]
HEAD = ["k=\\|N\\|"] + [f"k={k}" for k in KS[1:]]


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "|".join(["---"] * len(head)) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def load(folder, name, metric="acc"):
    """{retriever: {k: {qid: metric}}} and {qid: skill combination}."""
    out, combo = collections.defaultdict(lambda: collections.defaultdict(dict)), {}
    for r in read_jsonl(folder / "oracle" / name / "per_query.jsonl.gz"):
        out[r["retriever"]][r["k"]][r["id"]] = r[metric]
        combo[r["id"]] = r["combo"]
    return out, combo


def boot(diff, combo, n=2000):
    cl = collections.defaultdict(list)
    for i, d in diff.items():
        cl[combo[i]].append(d)
    keys = list(cl)
    rng = np.random.default_rng(0)
    stats = [np.mean(np.concatenate([cl[keys[j]] for j in rng.choice(len(keys), len(keys))])) for _ in range(n)]
    return 100 * np.mean(list(diff.values())), 100 * np.percentile(stats, 2.5), 100 * np.percentile(stats, 97.5)


def main():
    folders = {NAMES.get(p.name, p.name): p for p in sorted(EXP.glob("learner*")) if (p / "oracle").is_dir()}
    val = {n: json.loads((p / "oracle/validation.json").read_text()) for n, p in folders.items()}
    rep = {n: json.loads((p / "oracle/exact_report.json").read_text()) for n, p in folders.items()}

    print("### Validation as specified: decomposed search against brute force\n")
    table(["learner", "k", "queries", "match rate", "same set", "mean gap", "max gap"],
          [[n, k, v[f"k={k}"]["n_queries"], f"{100 * v[f'k={k}']['match_rate']:.1f}%",
            f"{100 * v[f'k={k}']['same_set_rate']:.1f}%", f"{v[f'k={k}']['mean_gap']:.1e}",
            f"{v[f'k={k}']['max_gap']:.1e}"] for n, v in val.items() for k in (1, 2, 3)])

    print("### The same comparison on all 1,000 queries, from the full loss tables\n")
    table(["learner", "k", "match rate", "same set", "median gap of misses", "max gap"],
          [[n, k, f"{100 * r[f'k={k}']['match_rate']:.1f}%", f"{100 * r[f'k={k}']['same_set_rate']:.1f}%",
            f"{r[f'k={k}']['median_gap_of_mismatches']:.1e}", f"{r[f'k={k}']['max_gap']:.1e}"]
           for n, r in rep.items() for k in range(1, r["kmax"] + 1)])

    bf, dec, combo = {}, {}, {}
    for n, p in folders.items():
        bf[n], combo = load(p, "eval_bruteforce")
        dec[n], _ = load(p, "eval_decomposed")
    series = [("gold-needed rule", {n: bf[n]["oracle"] for n in bf}),
              ("decomposed search", {n: dec[n]["best_subset"] for n in dec}),
              ("brute force (best-subset oracle)", {n: bf[n]["best_subset"] for n in bf})]
    print("### Test accuracy (%) of the selected sets, memories shuffled as in every other evaluation\n")
    rows = []
    for label, by in series:
        for n in list(by) + ["pooled"]:
            use = by if n == "pooled" else {n: by[n]}
            rows.append([label, n] + [f"{100 * np.mean([np.mean(list(a[k].values())) for a in use.values()]):.1f}"
                                      for k in KS])
    table(["sets", "learner"] + HEAD, rows)

    print("### Pooled contrasts (points)\n")
    pool = {label: {k: {i: np.mean([a[k][i] for a in by.values()]) for i in combo} for k in KS} for label, by in series}
    rows = []
    for a, b in [(2, 0), (2, 1), (1, 0)]:
        cells = []
        for k in KS:
            m, lo, hi = boot({i: pool[series[a][0]][k][i] - pool[series[b][0]][k][i] for i in combo}, combo)
            cells.append(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        rows.append([f"{series[a][0]} − {series[b][0]}"] + cells)
    table(["contrast"] + HEAD, rows)

    print("### Hindsight bound (%): some set of the budget makes the learner right, memories in ascending pool order\n")
    steps = {n: load(p, "eval_bruteforce", "steps_acc")[0]["best_subset"] for n, p in folders.items()}
    conf = {n: r["hindsight_confirmed"] for n, r in rep.items()}
    rows = []
    for label, get in [("some set writes the whole target (tables)", lambda n, k: rep[n]["by_budget"][k]["some_set_is_exact"]),
                       ("some set writes the whole target (generated)", lambda n, k: conf[n]["size"][k]["confirmed"]),
                       ("some set gives the right final answer (generated)", lambda n, k: conf[n]["size"][k]["answer"]),
                       ("the lowest-loss set writes the whole target (tables)",
                        lambda n, k: rep[n]["by_budget"][k]["min_loss_set_is_exact"]),
                       ("the lowest-loss set writes the whole target, memories shuffled (generated)",
                        lambda n, k: np.mean(list(steps[n][k].values())))]:
        for n in list(folders) + ["pooled"]:
            rows.append([label, n] + [f"{100 * np.mean([get(m, k) for m in (folders if n == 'pooled' else [n])]):.1f}"
                                      for k in KS])
    table(["quantity", "learner"] + HEAD, rows)
    print("With up to k memories (fewer allowed, down to none), right final answer, generated:\n")
    table(["learner"] + [f"up to {k}" for k in range(0, 6)],
          [[n] + [f"{100 * c['up_to'][str(k)]['answer']:.1f}" for k in range(0, 6)] for n, c in conf.items()]
          + [["pooled"] + [f"{100 * np.mean([c['up_to'][str(k)]['answer'] for c in conf.values()]):.1f}"
                           for k in range(0, 6)]])
    print("Generations used: " + ", ".join(f"{n} {c['generations']:,}" for n, c in conf.items()) + "\n")

    print("### Table values against the string path\n")
    table(["learner", "sets checked", "loss difference, median", "max", "exact bit agrees with generation"],
          [[n, c["n_sets"], f"{c['loss_abs_diff_median']:.1e}", f"{c['loss_abs_diff_max']:.1e}",
            f"{100 * c['exact_agrees_with_generation']:.1f}%"]
           for n, c in ((n, r["string_path_check"]) for n, r in rep.items())])


if __name__ == "__main__":
    main()
