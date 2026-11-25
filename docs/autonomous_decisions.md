# Autonomous run: decisions and assumptions

From 2026-11-24 (evening, PST) Claude ran the experiment end to end without check-ins, at the
user's request. Every decision the user would ordinarily have been asked about is logged here,
with the assumption behind it. Newest at the bottom.

| # | When (PST) | Decision | Assumption / reason | How to undo |
|---|------------|----------|---------------------|-------------|
| 1 | 11-24 18:45 | Drive Colab directly from Claude's own Chrome tab (notebook `Untitled1.ipynb`), instead of relaying through the other Claude-in-Chrome agent. | User chose this option; the other agent is stopped. The two sessions cannot message each other. | — |
| 2 | 11-24 18:50 | Ship code to Colab as a tarball uploaded to the Berkeley Drive and shared **read-only with the user's own Gmail account** (the account Colab is logged into), downloaded in Colab by file ID. | Same mechanism the earlier agent used (`icl-code-draft2.tar.gz` was shared the same way). The branch is not on GitHub and Colab's Drive mount is the Gmail account. | Unshare / trash `icl-code-steps.tar.gz`, `icl_single_check.sh` in the Berkeley Drive. |
| 3 | 11-24 18:50 | Ran a direct memorization test of the old learner on 300 single-skill queries (T4). | Needed to back the paper's claim that the direct-answer learner memorized compositions. Result: none 0.123 vs uniform 0.350; oracle 0.190; shift and vowel-cycle 0.00 even with oracle. Written into Section "Lessons from the first fine-tuned run". | — |
| 4 | 11-24 18:53 | Launched the full T4 pipeline with the step-by-step learner **before** the local M5 check finished. | The pipeline's sanity gate (none ≥ ½·ceiling and oracle@k=n ≥ none + 0.10 on val) stops it if the learner fails, so the T4 run is itself the verification; waiting would idle the GPU ~1.5 h. Commit and push only after the gate passes, as the user asked. | — |
| 5 | 11-24 18:53 | `BS=16` (labeling / eval batch) instead of 32 on the T4. | The earlier T4 run hit OOM at batch 16 in training-time validation; step-by-step targets are longer. Slower but safer. | Set `BS=32`. |
| 6 | 11-24 (design) | Step-by-step targets list every intermediate string; memories keep the one-step format; accuracy scores the final segment only; `steps_acc` reports the whole continuation. | Keeps the memory format identical to before (so retrieval baselines are unaffected) and keeps accuracy comparable to the old metric. | `make_data.py` without `--steps`. |
| 7 | 11-24 (design) | 1,000 extra single-skill learner queries, parametric skills only. | Parameter-free single skills would need no memory and can never satisfy `needed ≠ ∅`. 1,000 ≈ 14% of learner data. | `--n_single 0`. |
| 8 | 11-24 (design) | Sanity-gate thresholds: none ≥ 0.5 × no-memory ceiling, oracle@k=n ≥ none + 0.10. `FORCE=1` overrides. | "Learner knows the skills" and "memories clearly help" — loose enough not to block a decent learner. | Edit `paper/colab_full.sh`. |
| 9 | 11-24 | Commit excludes the user's untracked `docs/task_selection.md`, `scripts/measure_usefulness.py`, `scripts/select_tasks.py`. | They are the user's in-progress work, not part of this change. | Commit them separately. |
