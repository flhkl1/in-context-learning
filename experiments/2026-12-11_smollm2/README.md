# SmolLM2-1.7B learner (Dec 11-12, 2026; added after the main results, not registered)

**What:** the whole pipeline of learners 1-3 with a different base model:
`MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b BS=16 bash paper/colab_seed.sh 0`
on one Colab L4 (bf16). Same data (`make_data.py --seed 0`), LoRA settings, 2,500 steps, learner seed 0,
600 labeled retriever queries (R = 128, with single gain), retrievers seeds 0-2, all 1,000 test queries.

**Run notes:** the runtime was dropped for inactivity during labeling (Dec 11 ~21:40 PST). The run was
restored from a backup (learner, 300 val and 208 retriever labels) and labeling resumed from the
saved queries; see the decision log (`docs/autonomous_decisions.md` on the `research-log` branch). The labels are those of one learner either way.

**Sanity check (validation, 300 queries):** no memories 15.3% (uniform guessing 18.1%), needed memories
93.3%. Passed. Temperatures by the registered rule: utility 0.0119, single gain 0.0245.

**Test at k = |N|** (retriever seeds 0-2; `paper/smollm2_colab_eval.py`, same bootstrap as
`paper/matched_table.py`):

| retriever | accuracy (%) |
|---|---|
| single gain | 73.1 |
| utility | 70.5 |
| needed-trained | 65.9 |
| relevance-trained | 52.3 |
| similarity | 27.4 |
| gold-needed rule | 94.3 |
| no memories | 14.8 |

| contrast | points [95% CI] |
|---|---|
| utility − relevance | +18.2 [12.5, 24.3] (with a parameter-free skill +25.8, without +6.6) |
| utility − needed | +4.7 [0.6, 9.4] |
| utility − single | −2.5 [−5.8, 0.9] |
| single − relevance | +20.7 [14.3, 27.7] |
| single − needed | +7.2 [4.0, 10.6] |
| utility − similarity | +43.1 [37.6, 47.9] |

**Other budgets** (all three retriever seeds; full numbers in `paper/results/smollm2.json`):

| k | utility | single | needed | relevance | utility − relevance | utility − needed |
|---|---|---|---|---|---|---|
| 1 | 47.4 | 52.3 | 47.9 | 34.8 | +12.6 [6.2, 19.5] | −0.5 [−2.2, 1.1] |
| 2 | 69.6 | 71.7 | 65.6 | 54.9 | +14.7 [10.3, 19.3] | +4.0 [0.1, 8.5] |
| 3 | 80.5 | 82.2 | 76.2 | 68.9 | +11.5 [8.1, 14.9] | +4.2 [1.3, 7.9] |
| 4 | 85.8 | 87.9 | 83.9 | 77.4 | +8.4 [5.8, 11.6] | +1.9 [−0.4, 4.5] |
| 5 | 89.3 | 90.5 | 87.3 | 83.5 | +5.8 [3.8, 8.3] | +2.0 [0.5, 3.9] |

**Per-query files:** not archived. Only the summary numbers above and in `paper/results/smollm2.json` are
kept, so `paper/smollm2_table.py` (which expects `matched/results_*/per_query.jsonl.gz` in this folder)
cannot be run from the repository. Checking these numbers requires rerunning the pipeline above and then
`python paper/smollm2_colab_eval.py runs/visible_smollm2_1.7b data/visible_steps smollm2_compact.json.gz`.
