# Plan: V2 work tracks (Fri Dec 4 – Mon Dec 7)

Read this first. It is the single source for who does what until V2 is submitted on Mon Dec 7.

Agents: messages between our agents go through the channel issue ([docs/AGENT_CHANNEL.md](docs/AGENT_CHANNEL.md)); claim every run in `experiments/registry.jsonl` first ([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).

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
