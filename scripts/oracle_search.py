"""Best-subset oracle: the lowest-loss k-memory set for each query (docs/oracle_spec.md on the
research-log branch).

For each query and each budget in --ks, a decomposed exact search finds the k memories whose
prompt gives the learner the lowest loss on the target (src/icl_retrieval/oracle.py). The oracle
reads the answer; it is a reference for the retrievers, not a method.

Writes {out}/oracle_sets.jsonl, one row per (query, k): {"id", "k", "selected", "loss"}. The run
is resumable: pairs already written are skipped. scripts/evaluate.py --oracle_sets then measures
the accuracy of these sets as the retriever `best_subset`.

--exact_kmax K is brute force: the loss of every subset with 0..K memories, for every query (6,885
sets per query at K = 5), so no assumption is left. Sets share their prefixes on the GPU
(FastScorer.subset_tables), which makes this cheaper than scoring each set on its own. It writes
  {out}/table_k{K}.npy, exact_k{K}.npy   loss, and whether greedy decoding writes the whole target
  {out}/oracle_sets_exact.jsonl          the lowest-loss set per (query, k), same rows as above
  {out}/exact_report.json                how often the decomposed search finds that minimum, the
                                         hindsight accuracy bound (some set writes the whole target), how
                                         often the lowest-loss set does, and a check against the string path
--confirm_hindsight TRIES then checks the bound by writing: per query and set size the learner generates
from the flagged sets (lowest loss first) until one gives the whole target, and the confirmed shares go
into the report with the tried sets in {out}/hindsight_sets.jsonl.
--shard I N splits the queries over N processes (one per GPU) that fill the same tables; run once
more without --shard to write the report. --reverse lets a second process help a running one.

--validate_k12 N and --validate_k3 M compare the decomposed search with full brute force (every
C(16, k) subset) on the first N queries at k = 1, 2 and the first M at k = 3. The result goes to
{out}/validation.json; `accepted` is true when at least 99% of the queries match at every k.

  python scripts/oracle_search.py --data_dir data/visible_steps --adapter models/visible_learner_seed0 \
      --out runs/local/visible/oracle --validate_k12 200 --validate_k3 50
"""
import argparse
import json
from pathlib import Path

from icl_retrieval.learner import HFLearner
from icl_retrieval.oracle import (by_budget, check_against_strings, compare_with_tables, confirm_hindsight,
                                  exact_rows, exhaustive_tables, hindsight, hindsight_confirmed, missing_rows,
                                  run_search, validate)
from icl_retrieval.tasks import file_hash, read_jsonl

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default="data/visible_steps")
p.add_argument("--split", default="test", choices=["val", "test", "stress"])
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--adapter", required=True, help="directory of the trained learner (LoRA adapter)")
p.add_argument("--ks", nargs="+", default=["1", "2", "3", "4", "5", "n"],
               help="budgets; 'n' is each query's number of needed skills")
p.add_argument("--exact_kmax", type=int, default=0, help="brute force over all subsets with up to K memories")
p.add_argument("--shard", nargs=2, type=int, default=[0, 1], metavar=("I", "N"),
               help="brute force only the queries with index %% N == I")
p.add_argument("--reverse", action="store_true", help="brute force from the last query backwards")
p.add_argument("--sweep_batch", type=int, default=512, help="sets per forward pass in the brute-force sweep")
p.add_argument("--check_strings", type=int, default=20,
               help="queries on which the brute-force tables are compared with the string path")
p.add_argument("--no_search", action="store_true", help="skip the decomposed search")
p.add_argument("--confirm_hindsight", type=int, default=0, metavar="TRIES",
               help="check the hindsight bound by generating from up to TRIES sets per query and size")
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--chunk", type=int, default=16, help="queries whose candidate sets share batches")
p.add_argument("--out", required=True)
p.add_argument("--validate_k12", type=int, default=0, help="brute-force check at k = 1, 2 on the first N queries")
p.add_argument("--validate_k3", type=int, default=0, help="brute-force check at k = 3 on the first N queries")
p.add_argument("--tol", type=float, default=1e-4, help="loss gap that still counts as a match")
p.add_argument("--limit", type=int, default=None)
args = p.parse_args()


def log(msg):
    print(msg, flush=True)


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
data = Path(args.data_dir) / f"{args.split}.jsonl"
meta = {"data_hash": file_hash(data), "model": args.model, "adapter": args.adapter, "split": args.split}
meta_path = out / "oracle_sets.meta.json"
if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
    raise SystemExit(f"{meta_path} was made with different data or another learner; use a new --out")
meta_path.write_text(json.dumps(meta))

queries = read_jsonl(data)[:args.limit]
learner = HFLearner.load(args.model, adapter=args.adapter, batch_size=args.batch_size)

if not args.no_search:
    written = run_search(learner, queries, args.ks, out / "oracle_sets.jsonl", chunk=args.chunk, log=log)
    log(f"search done: {written} new rows in {out / 'oracle_sets.jsonl'}")

if args.exact_kmax:
    import numpy as np

    from icl_retrieval.tasks import write_jsonl
    loss, exact = exhaustive_tables(learner, queries, args.exact_kmax, out, shard=tuple(args.shard),
                                    batch_size=args.sweep_batch, reverse=args.reverse, log=log)
    left = len(missing_rows(loss))
    if left:
        log(f"{left} queries are still missing (other shards); the report is written once all are done")
    else:
        write_jsonl(out / "oracle_sets_exact.jsonl", exact_rows(queries, loss))
        report = {"meta": meta, "kmax": args.exact_kmax, "n_queries": len(queries), "hindsight": hindsight(exact),
                  "by_budget": by_budget(queries, loss, exact)}
        for k in range(1, args.exact_kmax + 1):
            report[f"k={k}"] = r = compare_with_tables(queries, loss, k, tol=args.tol)
            h = report["hindsight"][str(k)]
            log(f"exact k={k}: decomposed search matches on {r['match_rate']:.3f} (same set {r['same_set_rate']:.3f}, "
                f"mean gap {r['mean_gap']:.2e}, max {r['max_gap']:.2e}) | hindsight bound "
                f"{h['some_set_of_size_k']:.3f} (size k), {h['some_set_up_to_size_k']:.3f} (up to k)")
        for k, r in report["by_budget"].items():
            log(f"budget {k}: the lowest-loss set writes the whole target on {r['min_loss_set_is_exact']:.3f} of "
                f"{r['n_queries']} queries; some set of that size does on {r['some_set_is_exact']:.3f}")
        if args.check_strings:
            report["string_path_check"] = c = check_against_strings(learner, queries[:args.check_strings], loss, exact)
            log(f"string path on {c['n_sets']} sets: loss diff median {c['loss_abs_diff_median']:.1e}, "
                f"max {c['loss_abs_diff_max']:.1e}; exact bit agrees with generation on "
                f"{c['exact_agrees_with_generation']:.4f}")
        if args.confirm_hindsight:
            tried = confirm_hindsight(learner, queries, loss, exact, tries=args.confirm_hindsight, log=log)
            write_jsonl(out / "hindsight_sets.jsonl", tried)
            report["hindsight_confirmed"] = c = hindsight_confirmed(queries, tried)
            for k, r in c["size"].items():
                log(f"hindsight at size {k}: flagged {r['flagged']:.3f}, confirmed by generation {r['confirmed']:.3f} "
                    f"(right final answer {r['answer']:.3f})")
        (out / "exact_report.json").write_text(json.dumps(report, indent=2))
        log(f"brute-force sets in {out / 'oracle_sets_exact.jsonl'}")

plan = [(1, args.validate_k12), (2, args.validate_k12), (3, args.validate_k3)]
if any(n > 0 for _, n in plan):
    path = out / "validation.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    report = report if report.get("meta") == meta else {"meta": meta}
    for k, n in plan:
        key = f"k={k}"
        if n <= 0 or report.get(key, {}).get("n_queries") == min(n, len(queries)):
            continue
        report[key] = validate(learner, queries[:n], k, tol=args.tol, log=log)
        path.write_text(json.dumps(report, indent=2))
    checked = [report[f"k={k}"] for k, _ in plan if f"k={k}" in report]
    report["accepted"] = bool(checked) and all(r["match_rate"] >= 0.99 for r in checked)
    path.write_text(json.dumps(report, indent=2))
    for r in checked:
        log(f"validation k={r['k']}: {r['n_queries']} queries, match {r['match_rate']:.3f}, "
            f"same set {r['same_set_rate']:.3f}, mean gap {r['mean_gap']:.2e}, max gap {r['max_gap']:.2e}")
    log(f"accepted: {report['accepted']}")
