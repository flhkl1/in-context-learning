"""Offline action loss of trained policies on held-out demos, with each retriever's context (plan sections
"Staged plan", stage 0, and "Offline loss vs closed-loop success").

    python -m vla_icl.offline --ckpt runs/none_s0/best.pt runs/interleaved_s0/best.pt ... \
        --retriever none dino oracle --data-root ROOT --tasks val --k 3 --out results/offline_val.jsonl

For every checkpoint, retriever and query demo (demos 20-49, schema.OFFLINE_DEMOS, of the given tasks; never
retrievable), the context is retrieved as in a rollout: from the retrieval library (data.in_library), with the
query demo's first frame as the query observation and, for the oracle, the query's own task name. The loss is
ICLPolicy.loss_contexts: the training head's loss averaged over 16 evenly spaced steps of the query demo.
retriever "none" means k = 0 (empty context). BC checkpoints ignore any context.

One JSONL row per (checkpoint, retriever, query demo):
    {arm, retriever, retriever_id, k, policy, train_seed, suite, task, task_id, demo, loss, retrieved}
Rows already in --out (same policy, retriever_id, k, task_id, demo) are skipped, so a rerun resumes.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from vla_icl.analysis import policy_arm, retriever_label
from vla_icl.schema import OFFLINE_DEMOS, SPLIT_SUITE, TEST_TASKS, VAL_TASKS, Context

RETRIEVER_NAMES = {"dino": "similarity"}      # analysis names accepted on the command line


def _key(r):
    return (r["policy"], r["retriever_id"], r["k"], r["task_id"], r["demo"])


def read_done(path):
    done = set()
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(_key(json.loads(line)))
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def offline_losses(policy, retriever, queries, pool, k, *, policy_name, arm, retriever_name, train_seed=None,
                   out=None, done=frozenset()):
    """Loss of `policy` on each query Demo under the context `retriever` picks from `pool` (k = 0: no context).
    Returns the new rows; appends them to `out` if given and skips queries whose key is in `done`."""
    import inspect
    rlabel = getattr(retriever, "label", None) or retriever_label(retriever_name)
    takes_task = retriever is not None and "task_name" in inspect.signature(retriever.retrieve).parameters
    rows = []
    for q in queries:
        key = (policy_name, retriever_name, k, q.task_index, q.demo_index)
        if key in done:
            continue
        if k > 0:
            kw = {"task_name": q.task_name} if takes_task else {}
            ctx = retriever.retrieve(q.feats[0], q.proprio[0], q.language, pool, k, exclude={q.key}, **kw)
        else:
            ctx = Context(demos=[], keys=[])
        loss = float(policy.loss_contexts(q, [ctx])[0])
        row = {"arm": arm, "retriever": rlabel, "retriever_id": retriever_name, "k": k, "policy": policy_name,
               "train_seed": train_seed, "suite": q.suite, "task": q.task_name, "task_id": q.task_index,
               "demo": q.demo_index, "loss": loss, "retrieved": list(ctx.keys)}
        rows.append(row)
        if out:
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
    return rows


def _task_ids(spec):
    if spec == ["val"]:
        return list(VAL_TASKS)
    if spec == ["test"]:
        return list(TEST_TASKS)
    return [int(t) for t in spec]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", nargs="+", required=True, help="policy checkpoints (the store is loaded once for all)")
    p.add_argument("--retriever", nargs="+", default=["none", "dino", "oracle"],
                   help="none | random | dino (= similarity) | oracle | path to a trained retriever .pt")
    p.add_argument("--data-root", required=True, help="holds features/libero_90.h5")
    p.add_argument("--tasks", nargs="+", default=["val"], help="val | test | libero_90 task indices")
    p.add_argument("--k", type=int, default=3, help="demos per context (retriever none always uses 0)")
    p.add_argument("--seed", type=int, default=0, help="seed of the random and oracle retrievers")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)

    from vla_icl.data import in_library, load_store, store_path
    from vla_icl.policy import ICLPolicy
    from vla_icl.rollout import build_retriever, ckpt_name

    tasks = set(_task_ids(a.tasks))
    demos = load_store(store_path(a.data_root, SPLIT_SUITE))
    queries = [d for d in demos if d.task_index in tasks and d.demo_index in OFFLINE_DEMOS]
    queries.sort(key=lambda d: (d.task_index, d.demo_index))
    pool = [d for d in demos if in_library(d)]
    if not queries:
        raise ValueError(f"no demos {OFFLINE_DEMOS.start}-{OFFLINE_DEMOS.stop - 1} of tasks {sorted(tasks)} in the store")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = read_done(a.out)
    rows = []
    for ck in a.ckpt:
        policy = ICLPolicy.from_checkpoint(ck).to(a.device).eval()
        arm = policy_arm(policy.cfg.mechanism, policy.cfg.adherence_lambda)
        for rname in a.retriever:
            raw = RETRIEVER_NAMES.get(rname, rname)
            retriever = build_retriever(raw, a.seed)
            rid = "none" if retriever is None else (getattr(retriever, "name", None) or type(retriever).__name__)
            k = 0 if retriever is None else a.k
            new = offline_losses(policy, retriever, queries, pool, k, policy_name=ckpt_name(ck), arm=arm,
                                 retriever_name=rid, train_seed=policy.train_args.get("seed"), out=a.out, done=done)
            rows += new
            if new:
                print(f"[offline] {ckpt_name(ck)} {rid} k={k}: mean loss {np.mean([r['loss'] for r in new]):.4f} "
                      f"over {len(new)} demos", flush=True)
    return rows


if __name__ == "__main__":
    main()
