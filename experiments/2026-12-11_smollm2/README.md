# SmolLM2-1.7B learner (Dec 11-12, 2026; added after the main results, not registered)

**What:** the whole pipeline of learners 1-3 with a different base model:
`MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b BS=16 bash paper/colab_seed.sh 0 /content/out`
on one Colab L4 (bf16). Same data (`make_data.py --seed 0`), LoRA settings, 2,500 steps, learner seed 0,
600 labeled retriever queries (R = 128, with single gain), retrievers seeds 0-2, all 1,000 test queries.

**Run notes:** the runtime was dropped for inactivity during labeling (Dec 11 ~21:40 PST). The run was
restored from a Drive backup (learner, 300 val and 208 retriever labels) and labeling resumed from the
saved queries; see docs/autonomous_decisions.md. The labels are those of one learner either way.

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

**Per-query files:** on the Colab runtime and its Drive backup
(`MyDrive/icl-retrieval-vla/smollm2_backup/`, Jack's Gmail Drive): `runs/visible_smollm2_1.7b/matched/results_*/`
and a compact copy `smollm2_compact.json.gz`. To be copied here.
