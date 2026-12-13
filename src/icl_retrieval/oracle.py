"""Best-subset oracle: for each query and budget k, the k memories with the lowest learner loss.

The loss is the one behind the utility labels: the mean per-token NLL of the target continuation,
`learner.batch_loss(build_prompt(q, S), target_text(q))`. Inside the prompt the memories of a set
appear in ascending pool-index order, so the loss depends only on the set. The oracle reads the
answer. It is a reference for the retrievers, not a method (docs/oracle_spec.md on the research-log branch).

Decomposed search. Let C be the memories labeled `needed`.
  k <= |C|  every k-subset of C is evaluated, and the lowest loss wins.
  k >  |C|  start from all of C and add one memory at a time, each time the one that lowers the
            loss most. Budget k + 1 is built from budget k.
This costs about 2^|C| + 5 * 16 loss evaluations per query instead of all C(16, k) subsets. It
assumes the best set never trades a needed memory for another one while k <= |C|. `brute_force`
evaluates every subset, and `validate` uses its loss tables to check that assumption.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import DynamicCache

from .learner import HFLearner, Learner
from .tasks import build_prompt, final_answer, memory_text, query_text, spaced, target_text

Set = tuple[int, ...]


def needed_indices(q: dict) -> list[int]:
    return [i for i, m in enumerate(q["memories"]) if m["needed"]]


def budget(q: dict, k) -> int:
    """'n' is the query's number of needed skills, as in scripts/evaluate.py."""
    return len(q["needed"]) if str(k) == "n" else int(k)


def target_nll(head, hidden: torch.Tensor, labels: torch.Tensor, rows: int = 2048):
    """Mean NLL of each row's target, and whether every target token is the argmax.

    hidden (R, Tt, H): the states that predict the target tokens; labels (R, Tt), -100 for padding.
    The vocabulary projection runs on `rows` positions at a time, so the logits never fill the GPU.
    A row whose tokens are all argmax is one that greedy decoding reproduces: each decoded token
    equals the target token, so the next step sees the same context as here."""
    valid = labels != -100
    h, y = hidden[valid], labels[valid]
    nll = torch.empty(len(y), dtype=torch.float32, device=h.device)
    miss = torch.empty(len(y), dtype=torch.float32, device=h.device)
    for i in range(0, len(y), rows):
        logits = head(h[i:i + rows]).float()
        nll[i:i + rows] = F.cross_entropy(logits, y[i:i + rows], reduction="none")
        miss[i:i + rows] = logits.argmax(-1) != y[i:i + rows]
    row = valid.nonzero()[:, 0]
    zeros = torch.zeros(len(labels), dtype=torch.float32, device=h.device)
    return zeros.index_add(0, row, nll) / valid.sum(1), zeros.index_add(0, row, miss) == 0


class FastScorer:
    """Loss of (query, set) pairs for an HFLearner, without building or tokenizing prompt strings.

    Each query's memories, query text and target are tokenized once. The input of a set is the
    concatenation of those pieces, which is checked against the tokenizer on the full prompt of
    every query. The loss is the one of `HFLearner.losses`: left padding, positions counted from
    the first real token, mean token NLL of the target."""

    def __init__(self, learner: HFLearner, batch_size: int = 128):
        self.learner, self.batch_size = learner, batch_size
        causal = learner.model.get_base_model() if isinstance(learner.model, PeftModel) else learner.model
        self.body, self.head = causal.base_model, causal.get_output_embeddings()
        self.sep = self._ids(["\n\n"])[0]
        self.cache: dict[int, tuple] = {}

    def _ids(self, texts):
        enc = self.learner.tok(texts, add_special_tokens=False)["input_ids"]
        return [np.asarray(e, dtype=np.int64) for e in enc]

    def pieces(self, q: dict):
        """(memory ids, query ids, target ids). Raises ValueError if the pieces do not tile the prompt."""
        hit = self.cache.get(id(q))
        if hit is None:
            ids = self._ids([memory_text(m) for m in q["memories"]] + [query_text(q), target_text(q)])
            mem, query, target = ids[:-2], ids[-2], ids[-1]
            whole = self._ids([build_prompt(q, q["memories"])])[0]
            if not np.array_equal(self.join(mem, range(len(mem)), query), whole):
                raise ValueError("the tokenizer merges tokens across memory boundaries")
            if len(self.cache) > 4096:
                self.cache.clear()
            hit = self.cache[id(q)] = (mem, query, target, q)  # keeping q alive keeps id(q) unique
        return hit[:3]

    def join(self, mem, indices, query):
        parts = []
        for i in indices:
            parts += [mem[i], self.sep]
        return np.concatenate(parts + [query])

    @torch.no_grad()
    def scores(self, items: list[tuple[dict, Set]]) -> tuple[np.ndarray, np.ndarray]:
        """(loss, exact) of each (query, set); exact as in `target_nll`."""
        seqs, targets = [], []
        for q, s in items:
            mem, query, target = self.pieces(q)
            seqs.append(np.concatenate([self.join(mem, sorted(s), query), target]))
            targets.append(target)
        order = np.argsort([len(x) for x in seqs], kind="stable")
        loss, exact = np.empty(len(items)), np.empty(len(items), dtype=bool)
        pad, dev = self.learner.tok.pad_token_id, self.learner.device
        for start in range(0, len(items), self.batch_size):
            idx = order[start:start + self.batch_size]
            T, Tt = max(len(seqs[j]) for j in idx), max(len(targets[j]) for j in idx)
            ids = np.full((len(idx), T), pad, dtype=np.int64)
            mask = np.zeros((len(idx), T), dtype=np.int64)
            labels = np.full((len(idx), Tt), -100, dtype=np.int64)
            for r, j in enumerate(idx):
                ids[r, T - len(seqs[j]):] = seqs[j]
                mask[r, T - len(seqs[j]):] = 1
                labels[r, Tt - len(targets[j]):] = targets[j]
            ids, mask, labels = (torch.from_numpy(a).to(dev) for a in (ids, mask, labels))
            pos = (mask.cumsum(1) - 1).clamp(min=0)
            hidden = self.body(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
            nll, ok = target_nll(self.head, hidden[:, -(Tt + 1):-1], labels)
            loss[idx], exact[idx] = nll.cpu().numpy(), ok.cpu().numpy()
        return loss, exact

    def losses(self, items: list[tuple[dict, Set]]) -> np.ndarray:
        return self.scores(items)[0]

    @torch.no_grad()
    def subset_tables(self, q: dict, kmax: int, batch_size: int = 512) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """(loss, exact) of every subset of q's pool with 0..kmax memories: {size: two arrays over
        `combinations(pool, size)`}.

        Memories stand in ascending pool order, so the prompt of {a, b, c} starts with the prompt
        of {a, b}. The sweep goes by set size. A set reuses the attention keys and values that its
        prefix sets left behind, and the model runs only on the set's last memory, the query and
        the target: about 85 tokens per set instead of 240 at five memories. The result is the
        same forward pass, cut where causal attention allows it."""
        mem, query, target = self.pieces(q)
        dev, pad = self.learner.device, self.learner.tok.pad_token_id
        m = len(mem)
        segs = [np.concatenate([x, self.sep]) for x in mem]
        lens = np.array([len(x) for x in segs])
        W, Lt = int(lens.max()), len(target)
        tail = np.concatenate([query, target])
        ids = np.full((m, W + len(tail)), pad, dtype=np.int64)  # one row per memory: [pad | memory | query | target]
        mask = np.zeros((m, W + len(tail)), dtype=np.int64)
        for e, seg in enumerate(segs):
            ids[e, W - len(seg):W], ids[e, W:] = seg, tail
            mask[e, W - len(seg):] = 1
        ids, mask = torch.from_numpy(ids).to(dev), torch.from_numpy(mask).to(dev)
        labels = torch.from_numpy(target).to(dev)

        loss0, exact0 = self.scores([(q, ())])
        out = {0: (loss0.astype(np.float32), exact0)}
        index: dict[int, dict[Set, int]] = {}
        store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # size -> keys, values of each set's last memory
        for size in range(1, min(kmax, m) + 1):
            combos = combinations(m, size)
            keep = size < min(kmax, m)
            if keep:
                index[size] = {c: i for i, c in enumerate(combos)}
            last = np.array([c[-1] for c in combos])
            # The prefix of (a, b, c, d) is the chain (a), (a, b), (a, b, c): one stored segment each.
            chain = [(torch.as_tensor([index[j][c[:j]] for c in combos], device=dev),
                      torch.as_tensor([c[j - 1] for c in combos], device=dev)) for j in range(1, size)]
            before = torch.as_tensor([int(lens[list(c[:-1])].sum()) for c in combos], device=dev)
            loss, exact = np.empty(len(combos), dtype=np.float32), np.empty(len(combos), dtype=bool)
            keys = values = None
            order = np.argsort(lens[last], kind="stable")  # memories of similar length share a batch
            for start in range(0, len(combos), batch_size):
                rows = order[start:start + batch_size]
                r = torch.as_tensor(rows, device=dev)
                e = torch.as_tensor(last[rows], device=dev)
                w = int(lens[last[rows]].max())
                x, xm = ids[e, W - w:], mask[e, W - w:]
                pos = (before[r, None] + xm.cumsum(1) - 1).clamp(min=0)
                past, full = None, xm
                if chain:
                    k = torch.cat([store[j + 1][0][node[r]] for j, (node, _) in enumerate(chain)], dim=3)
                    v = torch.cat([store[j + 1][1][node[r]] for j, (node, _) in enumerate(chain)], dim=3)
                    past = DynamicCache(ddp_cache_data=list(zip(k.unbind(1), v.unbind(1))))
                    full = torch.cat([mask[memory[r], :W] for _, memory in chain] + [xm], dim=1)
                res = self.body(input_ids=x, attention_mask=full, position_ids=pos, past_key_values=past,
                                use_cache=keep or past is not None)
                nll, ok = target_nll(self.head, res.last_hidden_state[:, -(Lt + 1):-1], labels.expand(len(rows), Lt))
                loss[rows], exact[rows] = nll.cpu().numpy(), ok.cpu().numpy()
                if keep:
                    layers, at = res.past_key_values.layers, (size - 1) * W
                    if keys is None:
                        shape = (len(combos), len(layers), layers[0].keys.shape[1], W, layers[0].keys.shape[3])
                        keys = torch.zeros(shape, dtype=layers[0].keys.dtype, device=dev)
                        values = torch.zeros_like(keys)
                    keys[r, :, :, W - w:] = torch.stack([layer.keys[:, :, at:at + w] for layer in layers], dim=1)
                    values[r, :, :, W - w:] = torch.stack([layer.values[:, :, at:at + w] for layer in layers], dim=1)
                del res, past
            if keep:
                store[size] = (keys, values)
            out[size] = (loss, exact)
        return out


def fast_scorer(learner: Learner, batch_size: int | None = None) -> FastScorer | None:
    """The learner's FastScorer, made on first use. None for learners that are not an HFLearner
    or that switched it off (learner.fast_sets = False)."""
    if not isinstance(learner, HFLearner) or getattr(learner, "fast_sets", True) is False:
        return None
    scorer = getattr(learner, "_set_scorer", None)
    if scorer is None:
        scorer = learner._set_scorer = FastScorer(learner, batch_size or max(learner.batch_size, 1))
    return scorer


def set_losses(learner: Learner, items: list[tuple[dict, Set]]) -> np.ndarray:
    """Loss of each (query, set), memories in ascending pool order. Sets are sorted by length so
    batches pad little. An HFLearner goes through FastScorer; anything else through batch_loss."""
    scorer = fast_scorer(learner)
    if scorer is not None and items:
        try:
            return scorer.losses(items)
        except ValueError:
            learner.fast_sets = False  # this tokenizer needs the string path
    prompts = [build_prompt(q, [q["memories"][i] for i in sorted(s)]) for q, s in items]
    targets = [target_text(q) for q, _ in items]
    order = sorted(range(len(items)), key=lambda j: len(prompts[j]))
    out = np.empty(len(items))
    if items:
        loss = learner.batch_loss([prompts[j] for j in order], [targets[j] for j in order])
        out[order] = np.asarray(loss, dtype=float)
    return out


def _argmin(candidates: list[Set], losses) -> tuple[Set, float]:
    """Lowest loss; ties go to the lexicographically smallest set, so results are deterministic."""
    j = min(range(len(candidates)), key=lambda i: (float(losses[i]), candidates[i]))
    return candidates[j], float(losses[j])


def decomposed_search(learner: Learner, queries: list[dict], ks=(1, 2, 3, 4, 5)) -> list[dict]:
    """Returns one dict per query: {size: (set, loss)} for every size in `ks`.

    Candidate sets of all the given queries share batches, one batch_loss call per stage."""
    sizes = sorted({int(k) for k in ks})
    if not sizes:
        return [{} for _ in queries]
    kmax = sizes[-1]
    needed = [needed_indices(q) for q in queries]
    best: list[dict[int, tuple[Set, float]]] = [{} for _ in queries]

    # Stage 1: every subset of the needed memories, sizes 1 .. min(kmax, |C|).
    items, owner = [], []
    for qi, (q, c) in enumerate(zip(queries, needed)):
        for size in range(1, min(kmax, len(c)) + 1):
            for s in itertools.combinations(c, size):
                items.append((q, s))
                owner.append(qi)
    losses = set_losses(learner, items)
    by_size: list[dict[int, list[int]]] = [{} for _ in queries]
    for j, qi in enumerate(owner):
        by_size[qi].setdefault(len(items[j][1]), []).append(j)
    for qi, groups in enumerate(by_size):
        for size, js in groups.items():
            best[qi][size] = _argmin([items[j][1] for j in js], [losses[j] for j in js])

    # Stage 2: budgets above |C|. Grow from all of C, one memory at a time.
    for size in range(1, kmax + 1):
        grow = [qi for qi, c in enumerate(needed) if size > len(c) and size <= len(queries[qi]["memories"])]
        items, owner = [], []
        for qi in grow:
            base = best[qi][size - 1][0] if size - 1 in best[qi] else ()
            for j in range(len(queries[qi]["memories"])):
                if j not in base:
                    items.append((queries[qi], tuple(sorted(base + (j,)))))
                    owner.append(qi)
        losses = set_losses(learner, items)
        cands: dict[int, list[int]] = {}
        for j, qi in enumerate(owner):
            cands.setdefault(qi, []).append(j)
        for qi, js in cands.items():
            best[qi][size] = _argmin([items[j][1] for j in js], [losses[j] for j in js])

    return [{size: b[size] for size in sizes if size in b} for b in best]


def brute_force(learner: Learner, queries: list[dict], k: int) -> list[dict[Set, float]]:
    """Loss of every k-subset of each query's pool: one {set: loss} table per query."""
    items, owner = [], []
    for qi, q in enumerate(queries):
        for s in itertools.combinations(range(len(q["memories"])), k):
            items.append((q, s))
            owner.append(qi)
    losses = set_losses(learner, items)
    tables: list[dict[Set, float]] = [{} for _ in queries]
    for (_, s), qi, loss in zip(items, owner, losses):
        tables[qi][s] = float(loss)
    return tables


def decomposed_from_tables(q: dict, tables: dict[int, dict[Set, float]], k: int) -> tuple[Set, float]:
    """The set the decomposed search picks at budget k, read from brute-force tables for sizes
    1..k. Both searches then use the same loss values, so their comparison has no batch noise."""
    c = needed_indices(q)
    if k <= len(c):
        cands = list(itertools.combinations(c, k))
        return _argmin(cands, [tables[k][s] for s in cands])
    base: Set = tuple(c)
    for size in range(len(c) + 1, k + 1):
        cands = [tuple(sorted(base + (j,))) for j in range(len(q["memories"])) if j not in base]
        base, loss = _argmin(cands, [tables[size][s] for s in cands])
    return base, loss


def validate(learner: Learner, queries: list[dict], k: int, tol: float = 1e-4, chunk: int = 8,
             log=None) -> dict:
    """Compare the decomposed search with brute force at budget k on the given queries.

    A query matches when the decomposed minimum is within `tol` of the brute-force minimum."""
    rows = []
    for start in range(0, len(queries), chunk):
        part = queries[start:start + chunk]
        tables = {size: brute_force(learner, part, size) for size in range(1, k + 1)}
        for qi, q in enumerate(part):
            mine = {size: tables[size][qi] for size in tables}
            dec_set, dec_loss = decomposed_from_tables(q, mine, k)
            cands = list(mine[k])
            bf_set, bf_loss = _argmin(cands, [mine[k][s] for s in cands])
            rows.append({"id": q["id"], "decomposed": list(dec_set), "brute_force": list(bf_set),
                         "decomposed_loss": dec_loss, "brute_force_loss": bf_loss,
                         "gap": dec_loss - bf_loss, "n_needed_memories": len(needed_indices(q)),
                         "brute_force_kinds": [("needed" if q["memories"][i]["needed"] else
                                                "relevant" if q["memories"][i]["relevant"] else "irrelevant")
                                               for i in bf_set]})
        if log:
            log(f"  validate k={k}: {min(start + chunk, len(queries))}/{len(queries)}")
    gaps = np.array([r["gap"] for r in rows]) if rows else np.zeros(0)
    return {"k": k, "n_queries": len(rows), "tol": tol,
            "match_rate": float((gaps <= tol).mean()) if rows else None,
            "same_set_rate": float(np.mean([r["decomposed"] == r["brute_force"] for r in rows])) if rows else None,
            "mean_gap": float(gaps.mean()) if rows else None, "max_gap": float(gaps.max()) if rows else None,
            "failures": [r for r in rows if r["gap"] > tol]}


def read_rows(path) -> list[dict]:
    """Rows of a jsonl file written by `run_search`. A run killed in the middle of a write leaves
    a broken last line; it is cut off, so the next append starts on a clean line."""
    path = Path(path)
    if not path.exists():
        return []
    rows, good = [], 0
    with open(path, "rb") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                break
            if not line.endswith(b"\n"):
                break
            rows.append(row)
            good += len(line)
    if good < path.stat().st_size:
        with open(path, "rb+") as f:
            f.truncate(good)
    return rows


def run_search(learner: Learner, queries: list[dict], ks, path, chunk: int = 16, log=None) -> int:
    """Append one row per (query, k) to `path`: {"id", "k", "selected", "loss"}.

    k is a string, "1".."5" or "n", as in scripts/evaluate.py. (id, k) pairs already in the file
    are skipped, so an interrupted run resumes where it stopped. Returns the number of rows written."""
    ks = [str(k) for k in ks]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], str(r["k"])) for r in read_rows(path)}
    todo = [q for q in queries if any((q["id"], k) not in done for k in ks)]
    if log:
        log(f"search: {len(queries) - len(todo)} queries done, {len(todo)} to do")
    written, start = 0, time.time()
    with open(path, "a") as f:
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            sizes = sorted({budget(q, k) for q in part for k in ks})
            for q, best in zip(part, decomposed_search(learner, part, sizes)):
                for k in ks:
                    if (q["id"], k) in done or budget(q, k) not in best:
                        continue
                    selected, loss = best[budget(q, k)]
                    f.write(json.dumps({"id": q["id"], "k": k, "selected": list(selected), "loss": loss}) + "\n")
                    written += 1
            f.flush()
            if log:
                n = min(s + chunk, len(todo))
                rate = n / (time.time() - start)
                log(f"  {n}/{len(todo)}  {rate:.2f} q/s  eta {(len(todo) - n) / rate / 60:.0f} min")
    return written


def combinations(n: int, k: int) -> list[Set]:
    """All k-subsets of range(n), in the order the columns of an exhaustive table use."""
    return list(itertools.combinations(range(n), k))


def _open(path: Path, shape: tuple, dtype, fill) -> np.ndarray:
    """A .npy table opened for writing. Several processes may share it: the file is created once
    (os.link fails for the later ones), and each process fills its own rows."""
    if not path.exists():
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        table = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
        table[:] = fill
        table.flush()
        del table
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        tmp.unlink()
    table = np.load(path, mmap_mode="r+")
    if table.shape != shape or table.dtype != dtype:
        raise SystemExit(f"{path} has shape {table.shape}, expected {shape}; delete it first")
    return table


def subset_tables(learner: Learner, q: dict, kmax: int, batch_size: int = 512) -> dict:
    """{size: (loss, exact)} for every subset of q's pool with 0..kmax memories. An HFLearner
    takes the prefix-sharing sweep; any other learner scores each set on its own (exact = None)."""
    scorer = fast_scorer(learner)
    if scorer is not None:
        try:
            return scorer.subset_tables(q, kmax, batch_size)
        except ValueError:
            learner.fast_sets = False
    m = len(q["memories"])
    return {k: (set_losses(learner, [(q, c) for c in combinations(m, k)]).astype(np.float32), None)
            for k in range(0, min(kmax, m) + 1)}


def open_tables(out_dir, n: int, m: int, kmax: int) -> tuple[dict, dict]:
    """The loss tables table_k{K}.npy (float32, NaN = not computed) and the exact-match tables
    exact_k{K}.npy (uint8: 1 if greedy decoding writes the whole target, 255 = not computed),
    K = 0..kmax, each of shape (queries, C(m, K))."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loss = {k: _open(out_dir / f"table_k{k}.npy", (n, math.comb(m, k)), np.dtype(np.float32), np.nan)
            for k in range(kmax + 1)}
    exact = {k: _open(out_dir / f"exact_k{k}.npy", (n, math.comb(m, k)), np.dtype(np.uint8), 255)
             for k in range(kmax + 1)}
    return loss, exact


def missing_rows(loss: dict) -> list[int]:
    last = loss[max(loss)]
    return [i for i in range(last.shape[0]) if np.isnan(last[i]).any()]


def exhaustive_tables(learner: Learner, queries: list[dict], kmax: int, out_dir, shard: tuple[int, int] = (0, 1),
                      batch_size: int = 512, reverse: bool = False, log=None) -> tuple[dict, dict]:
    """Brute force: the loss of every subset with 0..kmax memories, for every query.

    Fills the tables of `open_tables`. A query is done when its row of the largest table is
    complete, so an interrupted run resumes. `shard` = (i, n) takes the queries with index % n == i;
    n processes on n GPUs fill the same files. `reverse` starts from the last query, so a second
    process can join a running one from the other end; each skips what the other has finished."""
    m = len(queries[0]["memories"])
    assert all(len(q["memories"]) == m for q in queries), "pools must have one size"
    loss, exact = open_tables(out_dir, len(queries), m, kmax)
    todo = [i for i in missing_rows(loss) if i % shard[1] == shard[0]][::-1 if reverse else 1]
    per_query = sum(math.comb(m, k) for k in range(kmax + 1))
    if log:
        log(f"brute force up to k={kmax}, shard {shard[0]}/{shard[1]}: {len(todo)} queries to do, {per_query} sets each")
    start = time.time()
    for n_done, i in enumerate(todo, 1):
        if not np.isnan(loss[kmax][i]).any():  # another process got there first
            continue
        tables = subset_tables(learner, queries[i], kmax, batch_size)
        for k in range(kmax + 1):  # the largest table last: its row marks the query as done
            if tables[k][1] is not None:
                exact[k][i] = tables[k][1]
            loss[k][i] = tables[k][0]
        if n_done % 8 == 0 or n_done == len(todo):
            for table in list(loss.values()) + list(exact.values()):
                table.flush()
        if log and (n_done % 20 == 0 or n_done == len(todo)):
            rate = n_done / (time.time() - start)
            log(f"  {n_done}/{len(todo)}  {rate * per_query:.0f} sets/s  eta {(len(todo) - n_done) / rate / 60:.0f} min")
    return loss, exact


def exact_rows(queries: list[dict], tables: dict[int, np.ndarray]) -> list[dict]:
    """The lowest-loss set per query and size, read from exhaustive tables. Same rows as
    `run_search`, including k = "n" when the table of that size exists. Ties go to the
    lexicographically smallest set (np.argmin takes the first column)."""
    m = len(queries[0]["memories"])
    rows = []
    for qi, q in enumerate(queries):
        best = {}
        for size, table in tables.items():
            if size == 0:
                continue
            j = int(np.argmin(table[qi]))
            best[size] = (list(combinations(m, size)[j]), float(table[qi, j]))
        for k in [str(size) for size in sorted(best)] + ["n"]:
            if budget(q, k) in best:
                selected, loss = best[budget(q, k)]
                rows.append({"id": q["id"], "k": k, "selected": selected, "loss": loss, "method": "brute_force"})
    return rows


def compare_with_tables(queries: list[dict], tables: dict[int, np.ndarray], k: int, tol: float = 1e-4) -> dict:
    """How often the decomposed search finds the brute-force minimum at budget k, over all the
    queries. Needs the tables of sizes 1..k. Both searches read the same loss values."""
    m = len(queries[0]["memories"])
    combos = {size: combinations(m, size) for size in range(1, k + 1)}
    gaps, same, kinds = [], [], []
    for qi, q in enumerate(queries):
        mine = {size: dict(zip(combos[size], tables[size][qi].tolist())) for size in combos}
        dec_set, dec_loss = decomposed_from_tables(q, mine, k)
        j = int(np.argmin(tables[k][qi]))
        bf_set = combos[k][j]
        gaps.append(dec_loss - float(tables[k][qi, j]))
        same.append(dec_set == bf_set)
        kinds.append(sum(not q["memories"][i]["needed"] for i in bf_set))
    gaps = np.array(gaps)
    return {"k": k, "n_queries": len(queries), "tol": tol, "match_rate": float((gaps <= tol).mean()),
            "same_set_rate": float(np.mean(same)), "mean_gap": float(gaps.mean()),
            "median_gap_of_mismatches": float(np.median(gaps[gaps > tol])) if (gaps > tol).any() else 0.0,
            "max_gap": float(gaps.max()),
            "best_set_has_a_memory_not_needed": float(np.mean([x > 0 for x in kinds]))}


def hindsight(exact: dict[int, np.ndarray]) -> dict:
    """The accuracy no selection rule can beat: the share of queries for which at least one set
    makes the learner write the whole target. Memories in ascending pool order, greedy decoding.
    `some_set_of_size_k` uses exactly k memories; `some_set_up_to_size_k` allows fewer, down to none."""
    upto = np.zeros(exact[0].shape[0], dtype=bool)
    out = {}
    for k in sorted(exact):
        has = (np.asarray(exact[k]) == 1).any(1)
        upto = upto | has
        out[str(k)] = {"some_set_of_size_k": float(has.mean()), "some_set_up_to_size_k": float(upto.mean())}
    return out


def by_budget(queries: list[dict], loss: dict[int, np.ndarray], exact: dict[int, np.ndarray]) -> dict:
    """Per budget, 1..kmax and "n": the share of queries whose lowest-loss set makes the learner
    write the whole target, next to the share for which some set of that size does (the hindsight
    bound). The gap is what a lowest-loss rule gives up against choosing by the outcome."""
    out = {}
    for label in [str(k) for k in sorted(loss) if k > 0] + ["n"]:
        best, some = [], []
        for qi, q in enumerate(queries):
            k = budget(q, label)
            if k in loss and k > 0:
                right = np.asarray(exact[k][qi]) == 1
                best.append(bool(right[int(np.argmin(loss[k][qi]))]))
                some.append(bool(right.any()))
        if best:
            out[label] = {"n_queries": len(best), "min_loss_set_is_exact": float(np.mean(best)),
                          "some_set_is_exact": float(np.mean(some))}
    return out


def confirm_hindsight(learner, queries: list[dict], loss: dict[int, np.ndarray], exact: dict[int, np.ndarray],
                      tries: int = 4, log=None) -> list[dict]:
    """The hindsight bound checked by writing. The exact bit comes from one teacher-forced pass, and
    half precision can flip a near tie, which matters when one flagged set among thousands is enough.
    Here, for every query and set size, the learner generates from the most promising sets until
    one gives the whole target, at most `tries` sets: flagged sets first, lowest loss first, then
    the other lowest-loss sets. Every success is a real greedy generation, so the confirmed share
    is a lower bound on the true hindsight accuracy.

    One row per (query, size): {"id", "size", "flagged", "confirmed", "answer", "tried"}.
    `confirmed` is the first set that wrote the whole target, `answer` the first whose final
    answer was right (both None when no tried set did)."""
    m = len(queries[0]["memories"])
    targets = [target_text(q) for q in queries]
    max_new = max(len(t) for t in learner.tok(targets, add_special_tokens=False)["input_ids"]) + 4
    rows, plans = [], []
    for qi, q in enumerate(queries):
        for size in sorted(loss):
            right = np.asarray(exact[size][qi]) == 1
            order = np.lexsort((np.asarray(loss[size][qi]), ~right))[:tries]  # flagged first, then by loss
            combos = combinations(m, size)
            plans.append((qi, [combos[int(j)] for j in order]))
            rows.append({"id": q["id"], "size": size, "flagged": bool(right.any()), "confirmed": None,
                         "answer": None, "tried": 0})
    for r in range(tries):
        live = sorted((i for i, (_, sets) in enumerate(plans) if rows[i]["confirmed"] is None and r < len(sets)),
                      key=lambda i: rows[i]["size"])
        if not live:
            break
        prompts = [build_prompt(queries[plans[i][0]], [queries[plans[i][0]]["memories"][j] for j in plans[i][1][r]])
                   for i in live]
        for i, pred in zip(live, learner.generate(prompts, max_new_tokens=max_new)):
            qi, sets = plans[i]
            rows[i]["tried"] += 1
            if rows[i]["answer"] is None and final_answer(pred) == spaced(queries[qi]["target"]):
                rows[i]["answer"] = list(sets[r])
            if pred == targets[qi].strip():
                rows[i]["confirmed"] = list(sets[r])
        if log:
            log(f"hindsight check, try {r + 1}: {len(live)} generations, "
                f"{sum(row['confirmed'] is not None for row in rows)}/{len(rows)} confirmed")
    return rows


def hindsight_confirmed(queries: list[dict], rows: list[dict]) -> dict:
    """Shares of queries from `confirm_hindsight` rows, per budget (sizes, then "n") and for
    "up to k" memories: `flagged` (the tables mark some set), `confirmed` (a generated set wrote
    the whole target) and `answer` (a generated set gave the right final answer)."""
    by = {(r["id"], r["size"]): r for r in rows}
    sizes = sorted({r["size"] for r in rows})
    keys = {"flagged": lambda r: r["flagged"], "confirmed": lambda r: r["confirmed"] is not None,
            "answer": lambda r: r["answer"] is not None}
    out = {"generations": sum(r["tried"] for r in rows), "size": {}, "up_to": {}}
    for label in [str(s) for s in sizes] + ["n"]:
        picked = [by[(q["id"], budget(q, label))] for q in queries if (q["id"], budget(q, label)) in by]
        if picked:
            out["size"][label] = {"n_queries": len(picked)} | {k: float(np.mean([f(r) for r in picked]))
                                                              for k, f in keys.items()}
    for top in sizes:
        out["up_to"][str(top)] = {k: float(np.mean([any(f(by[(q["id"], s)]) for s in sizes if s <= top)
                                                    for q in queries])) for k, f in keys.items()}
    return out


def check_against_strings(learner: HFLearner, queries: list[dict], loss: dict, exact: dict, sizes=(1, 2, 3),
                          per_size: int = 16, seed: int = 0) -> dict:
    """The tables against the plain path, on `per_size` random sets per query and size: prompts
    built as strings, `learner.batch_loss` for the loss and `learner.generate` for exact match."""
    rng = np.random.default_rng(seed)
    picks = []
    for qi, q in enumerate(queries):
        for k in sizes:
            combos = combinations(len(q["memories"]), k)
            picks += [(qi, k, int(j), combos[int(j)])
                      for j in rng.choice(len(combos), size=min(per_size, len(combos)), replace=False)]
    prompts = [build_prompt(queries[qi], [queries[qi]["memories"][i] for i in s]) for qi, _, _, s in picks]
    targets = [target_text(queries[qi]) for qi, *_ in picks]
    diff = np.abs(learner.batch_loss(prompts, targets).numpy() - np.array([loss[k][qi, j] for qi, k, j, _ in picks]))
    max_new = max(len(t) for t in learner.tok(targets, add_special_tokens=False)["input_ids"]) + 4
    generated = np.array([p == t.strip() for p, t in zip(learner.generate(prompts, max_new_tokens=max_new), targets)])
    table = np.array([exact[k][qi, j] == 1 for qi, k, j, _ in picks])
    return {"n_sets": len(picks), "loss_abs_diff_median": float(np.median(diff)),
            "loss_abs_diff_p99": float(np.quantile(diff, 0.99)), "loss_abs_diff_max": float(diff.max()),
            "generation_exact_rate": float(generated.mean()), "table_exact_rate": float(table.mean()),
            "exact_agrees_with_generation": float((generated == table).mean())}
