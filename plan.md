# Response to reviews (Dec 11–12): one day of experiments

The reviewers' main concern: the gain is shown on one testbed with one model family. With one day left we run two experiments; complementary memories, LIBERO and a real-data benchmark go to Limitations / Future work.

- **Jack (M5):** controlled test of relevant-but-unneeded memories (same test queries, 0–4 such memories per pool, existing retrievers), then the duplicate-aware needed baseline. Writing fixes while these run.
- **Yuan (Colab Pro): a learner from a different model family.** Same pipeline as learners 1–3, with SmolLM2 (Llama architecture, not gated, no access request needed) in place of Qwen2.5-0.5B. `paper/colab_seed.sh` now takes `MODEL` and `NAME`.
  - **Use an A100 or L4 runtime** if Colab offers one: run `SmolLM2-1.7B`. A 0.5B learner took ~10 h on a T4, so a 1.7B one will not finish on a T4 in time. **If only a T4 is offered, use `SmolLM2-360M` instead** (set `MODEL=HuggingFaceTB/SmolLM2-360M NAME=smollm2_360m`).
  ```
  from google.colab import drive; drive.mount('/content/drive')
  !cd /content && git clone -q -b paper-first-draft https://github.com/flhkl1/in-context-learning.git icl && cd icl && pip install -q -e .
  !cd /content/icl && MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b BS=8 setsid nohup bash paper/colab_seed.sh 0 /content/drive/MyDrive/icl-retrieval-draft > /content/drive/MyDrive/icl-retrieval-draft/log_smollm2.txt 2>&1 &
  ```
  Keep one cell printing `tail -2` of the log every few minutes. Rerunning the last line resumes after a disconnect.
  - **Send Jack the gate line as soon as it prints** (`gate: none ..., oracle@k=n ...`). If the learner fails the gate, the script stops: tell Jack right away; do not lower the thresholds. A failed gate is itself a result (this model does not learn to read memories), and goes in the paper as such.
  - The script writes `results_smollm2_1.7b_kn.tgz` to the Drive folder after the primary k=|N| test, before k=3,5 and k=1,2,4. **Push the k=|N| results as soon as they exist**, on branch `v2-smollm2`, into `experiments/2026-12-11_smollm2/` (gzip each `per_query.jsonl`), and the later k files if they land in time.
  - **Cutoff:** whatever has finished about 7 hours before submission goes in the paper; the rest is reported as not run.

# Plan: V2 work tracks (Fri Dec 4 – Mon Dec 7)

Read this first. It is the single source for who does what until V2 is submitted on Mon Dec 7.

Title: **Relevant ≠ Useful: Loss-Trained Retrievers Spend Context Wisely.** Plan: `docs/v2_plan.pdf`.
**Three trained learners (seeds):** learner 1 = random seed 0 (done), learner 2 = random seed 2 (Jack's M5, running), learner 3 = random seed 3 (Yuan's Colab, tonight). Below we use learner 1, 2, 3.

Results so far (learner 1): `experiments/2026-12-03_matched/`, figure `paper/figures/budget_curve.png`.
The math of the labels and losses: `docs/losses.pdf`.

Jack is splitting the paper into one file per section under `paper/sections/` (pull before you start). Each person edits only their own files, on their own branch off `paper-first-draft`. Jack merges.

## Jack (writer) — branch `v2-results`
- **Abstract, introduction, results.** Context is a budget. Fig. 1: test query 38, where similarity picks *reverse*, relevance picks *swap_ends* and usefulness picks *vowel_to*. Results: the budget-curve figure, the main table (matched retrievers, intervals over learners and retriever seeds), the split by task type, and the single-gain tie, stated plainly. Two oracles: the gold-needed rule and the best-subset oracle.
- **Final editor:** one voice across the paper, merge Sun Dec 6, cut to 8 pages Mon Dec 7.
- **Learner 2** runs on the M5 in the background.

## Arda (writer) — branch `v2-writing`
- **Setup and method.** Task, query, pool and memory, with one worked example. Similar / relevant / needed / useful as precise definitions. The losses and labels (`docs/losses.pdf`). What each comparison holds fixed. Pseudocode for labeling and retriever training. No internal names.
- **Related work, 2 pages, with a comparison table.** Columns: label source, one memory or sets, ground-truth need, generalizes to new queries. Robot retrieval by similarity (STRAP, RA-VLA, Li et al. 2026). Retrievers trained on model feedback (EPR, UDR, LLM-R, REPLUG, Atlas, SCARLet). Scoring examples as sets (datamodels, ContextCite, Chang & Jia 2023, Nguyen & Wong 2023, CEIL, which V1 described wrongly, Se2). Read each PDF before citing it.
- **Utility analysis write-up** from `paper/results/label_analysis.json`: no complementary memories, duplicates split the credit, greedy coverage 0.99 vs 0.81 vs 0.69 (exploratory), and label stability.
- **Discussion and appendix.** A verdict for each hypothesis. Limitations: one testbed, one model, only the relevant-but-redundant direction, the single-gain tie. The VLA section uses Manni's draft. Appendix: the design history (first testbed, first learner, pilot) and a refreshed hyperparameter table.

## Manni (experiments) — branch `v2-utility`
- **Utility across losses:** run `docs/loss_variants_spec.md` (full NLL vs answer-only NLL vs 0/1 success). Deliver the table and 3–5 sentences by Sat Dec 5.
- **VLA connection:** what utility means for a VLA. Which loss (flow matching, action-token NLL, rollout success), what a memory is (a demonstration), and the cost of labeling. Give Arda a half-page draft for the Discussion.
- **Reproducibility README:** one command per table and figure, a tiny end-to-end run, and a GitHub release with the labels and adapters.

## Yuan (experiments) — branch `v2-oracle`
- **Tonight: learner 3** (random seed 3) on your Colab Pro (T4, ~12 h). In a new notebook with a T4 runtime:
  ```
  from google.colab import drive; drive.mount('/content/drive')
  !cd /content && git clone -q https://github.com/flhkl1/in-context-learning.git icl && cd icl && pip install -q -e .
  !cd /content/icl && setsid nohup bash paper/colab_seed.sh 3 /content/drive/MyDrive/icl-retrieval-draft > /content/drive/MyDrive/icl-retrieval-draft/log_learner3.txt 2>&1 &
  ```
  Keep one cell printing `tail -2` of the log every few minutes, so Colab does not drop the session. If it disconnects, rerun the last two lines: finished steps are skipped. When it finishes, copy `runs/visible_learner3/matched/results_*` and `learner/curve.json` into `experiments/2026-12-03_matched/learner3/` (gzip each `per_query.jsonl`) and push on your branch.
- **Best-subset oracle for all three learners,** as in `docs/oracle_spec.md`. Learner 1: `models/visible_learner_seed0`. Learner 2: `models/visible_learner_seed2` (Jack commits it when the M5 run ends). Learner 3: your Drive. About 7 h per learner on a T4.

## Timeline
- **Fri Dec 4:** everyone drafts their sections. Learner 2 finishes. Yuan runs the oracle.
- **Sat Dec 5:** oracle report. Learner 3 lands. Second drafts.
- **Sun Dec 6:** Jack merges. Arda checks every number against `paper/results/*.json`.
- **Mon Dec 7:** a clarity read by someone who didn't write the section. Cut to 8 pages. Submit.
