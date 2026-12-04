# Spec: does the utility label depend on the choice of loss? (owner: Arda)

Hand this file to Claude Code. Priority: **after** the README and appendix drafts. Branch: `v2-loss-variants`. Due Sun Dec 6.

## Question
The method needs only "a loss", which is the argument for VLAs, since they train on different losses. Do utility labels computed from **different losses** pick the same memories? Report one table and one Discussion paragraph, either way.

## Variants (same learner, same memories, same subsets)
For query q, subset S, prompt P = `build_prompt(q, S)` and target y = `target_text(q)`. y is the step trace " y1 -> y2 -> … -> y_final\n"; its final segment is the answer.

| id | loss on subset S | note |
|---|---|---|
| **A** full NLL | mean token NLL over **all** tokens of y | the current label, recomputed here so all variants are paired |
| **B** answer NLL | mean token NLL over the **final-answer tokens only**, with the earlier steps teacher-forced in context | closest to a "task outcome" loss |
| **C** success | 1 − 1[`final_answer(generate(P)) == spaced(q["target"])`] (greedy, `max_new_tokens` as in `evaluate.py`) | 0/1, mirrors robot rollout success |

Utility for each variant: the same least-squares fit as `utility.fit_utility(masks, losses)`. u_i > 0 means memory i lowers that loss.

## Fixed setup
- Learner: base `Qwen/Qwen2.5-0.5B` + adapter `models/visible_learner_seed0`.
- Data: `python scripts/make_data.py --out data/visible_steps --mode named --steps --skills visible --seed 0`.
- Queries: the first **200** of `retriever.jsonl`.
- Subsets: reuse the saved Bernoulli(½) masks so variants are paired. Read `experiments/2026-12-03_matched/learner0/labels/labels_retriever.jsonl.gz` (gunzip first) and use `utility.ints_to_masks(row["masks"], 16)`. Variants A and B use all R = 128 masks. Variant C uses the **first 64** (generation is slow).
- Memory order in the prompt: **ascending index** for every variant (deterministic, identical across variants).

## Implementation
1. `HFLearner.token_nll(prompts, targets) -> list[Tensor]`: per-token NLL of each target. Copy `losses()`, but return the unreduced `nll` rows masked by `labels != -100`.
2. `scripts/label_variants.py --adapter … --data_dir … --labels_in <labels_retriever.jsonl> --limit 200 --out runs/loss_variants`:
   - A and B come from **one** forward pass per (q, S). Tokenize y, find the token span of the final answer, which is the tokens after the last "->" (use the offsets mapping). Average over all tokens for A and over that span for B.
   - C: `HFLearner.generate` on the first 64 masks.
   - Fit u per variant. Write `runs/loss_variants/labels_{A,B,C}.jsonl` with rows `{"id", "u", "r2", "masks", "losses"}`.
   - Resumable: skip ids already written.
3. `paper/loss_variants.py` → `paper/results/loss_variants.json` and a printed table. For B and C against A, report:
   - mean per-query **Spearman** correlation of u, **top-1 agreement**, and **top-3 overlap**;
   - **AUROC** of u for needed vs the other memories;
   - **full coverage**: the share of queries whose top-|N| memories by u show every needed skill;
   - **mean u of relevant-but-not-needed memories** (≈ 0 means the loss still ignores skills the model knows);
   - mean fit **R²**.
4. `tests/test_loss_variants.py`, on the tiny Qwen2 fixture. Check that the span-averaged NLL over the whole target equals `losses()`. Check that B's span is non-empty and ends at the final answer.

## Optional (only if time remains)
Label all 600 retriever queries with variant B. Train `train_retriever.py --matched --target utility` on those labels; pass the path through `--run` with the labels copied in, and set τ by the registered rule. Test at k=|N| on the 1,000 test queries, and compare with the main utility retriever (79.5%).

## Compute (M-series Mac ≈ 12 loss passes/s; Colab T4 ≈ 6)
| step | work | Mac | T4 |
|---|---|---|---|
| A + B, 200 queries × 128 | 25.6k passes | ~35 min | ~70 min |
| C, 200 queries × 64 | 12.8k generations | ~2–3 h | ~4–5 h |
| optional B on 600 + retriever + test | ~77k passes + 1 test | ~3 h | ~6 h |

## Deliverables
1. The code above, with `pytest -q tests` passing.
2. `paper/results/loss_variants.json` and `docs/loss_variants_report.md`: the metric table plus 3–5 sentences of interpretation.
3. Raw labels in `experiments/2026-12-04_loss_variants/` (gzipped jsonl).
4. A PR into `paper-first-draft`.

## How to read the outcome
- **High agreement** (Spearman ≳ 0.5, similar coverage, redundant memories ≈ 0 under B and C): utility does not hinge on the exact loss. That supports carrying it to VLA losses.
- **Low agreement**, especially for C: the label depends on the loss. Report which memories differ. The Discussion then names the loss choice as an open problem for VLAs.
