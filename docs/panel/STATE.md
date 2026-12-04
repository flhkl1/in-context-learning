# Paused Dec 3 (evening) — where we are and what's next

## Done
- Memo: docs/v2_memo.tex/.pdf (2 pages; section 1 in Jack's words).
- Expert panel (7 Fable reviewers, max effort): Round 0 reports r0_*.md, one debate round d1_*.md, digest DIGEST.md. Peer reviews: peer_reviews_v1.md.
- Writers' panel draft of the plan: v2_plan_writers_draft.tex/.pdf (2 pages). A Sonnet style pass (Jack's plain style) was in progress when paused; the scratchpad copy may have its edits.

## Panel consensus
- Headline "Relevant but redundant": the learner's loss finds which relevant memories it still needs. Redundancy with the weights (parameter-free skills) and with other memories (duplicates).
- +35.9 vs +1.8 split = designed control (mechanism predicted in docs/shape.md / a2ba233; split computed post hoc; say both).
- Current comparison unmatched: utility trains on 600 queries, relevance/needed on 3,000 (make_targets in src/icl_retrieval/retriever.py).
- Greedy selection on saved masks: 0.99 full coverage vs 0.81 top-k vs 0.69 single gain (label level, exploratory).
- 8 body pages, 2 related work with comparison table; cite SCARLet, Li et al. (read PDFs first); fix CEIL.
- ICML: natural task (MuSiQue) gate ~Dec 20; robotics reviewer dissents (RICL).

## Next (approved by Jack: headline = utility vs fair baselines; run autonomously, log decisions)
1. Commit an analysis plan before any new results.
2. Code: train_retriever.py — add target `single` (softmax(gain/tau); `gain` is already in labels_*.jsonl) and restrict every target to the same 600 labeled retriever queries; skill-rule baseline (per-skill mean utility). evaluate.py — accept arbitrary named checkpoints.
3. Run on M5: 5 targets x 5 seeds, accuracy on 1,000 test queries at k=n,3,5 (~3-4 h). Saved-data analyses (split, interactions, duplicates, greedy) on CPU.
4. Fix colab_full.sh hardcoded seed/steps; learner seed 1 on Colab (Yuan, or Claude via Chrome).
5. Rewrite results section around the matched table.
- Sonnet style pass saved as v2_plan_sonnet_styled_3pages.tex: wording done, but 3 pages; trim ~1 page to reach 2.

## Update Dec 3, 17:30
- Title and direction: Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely (context is a budget; the main figure is accuracy vs k).
- Running: paper/matched_visible.sh (log runs/local/matched.log), then paper/budget_curve.sh (k=1,2,4; log runs/local/budget.log) starts automatically.
- Morning: .venv/bin/python paper/matched_table.py -> main table + budget curve; rewrite results.
- Plan (docs/v2_plan.pdf) and memo updated to the new direction.
