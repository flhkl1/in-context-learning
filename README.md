# Beyond Similarity: Learning Which Memories Help In-Context Learners

CS 182/282A project, Fall 2026. Manni Cui, Dianyuan Zou, Jack Yang, Arda Tuncturk.

A retriever fills a learner's limited context with past memories. Most retrievers rank
memories by surface similarity or hand-built alignment. We supervise retrieval with
**measured utility**: how much a memory lowers the learner's loss, estimated over random
subsets of memories so that memories which only help together still get credit.

## Testbed

String-transformation skills, most with a hidden parameter (shift by k, rotate by r, drop
n letters, ...). Every query lives in its own **world**: parameter values drawn fresh for
that query. Fine-tuning teaches the learner what each skill does; only the query's
memories reveal how the skills behave in its world. Without memories the learner can only
guess, so retrieval decides the answer. The no-memory ceiling (1 / number of possible
answers) is reported with every evaluation.

- **Query modes** (`make_data.py --mode`): `named` (the query names its skills) or `demo`
  (one demonstration under default parameters identifies the skills).
- **Pools:** 16 memories per query, all in its world: one step memory per skill and 5
  composites, all in the same `Example:` format.
- **Labels:** a memory is *relevant* if it shows one of the task's skills and *needed* if
  it shows a skill whose hidden parameter changes the answer. Parameter-free skills
  (reverse, sort, atbash, swap_ends) are relevant but not needed.
- **Splits** by skill combination: learner, retriever (disjoint from the learner's), val
  and test (held out from both), plus a stress set with forced high / low surface overlap.

## Pipeline

| Step | Script | Output (in the run directory) |
|---|---|---|
| 1. Testbed | `make_data.py` | `data/{learner,retriever,val,test,stress}.jsonl` |
| 2. Learner: Qwen2.5-0.5B + LoRA, plain NLL on random context sizes | `train_learner.py` | `learner/` adapter, `curve.json` (train and val NLL) |
| 3. Feature gate: retriever trained on needed memories, real vs swapped queries | `train_retriever.py --target needed` | gate numbers in the curve file |
| 4. Utility labels: 64 random subsets (each memory kept w.p. 1/2), linear fit | `label_utility.py` | `labels_*.jsonl` with raw subsets and losses |
| 4b. Label stability across seeds | `label_stability.py` | printed |
| 5. Retrievers: utility-trained and relevance-trained, same architecture | `train_retriever.py --target utility / relevant` | `retriever_utility.pt`, `retriever_relevant.pt` |
| 6. H1: which signal recovers the needed memories | `signal_recovery.py` | `signal_recovery_retriever.json` |
| 7. H2–H4 on held-out combinations | `evaluate.py` | `results_{split}/summary.json`, `per_query.jsonl` |
| 8. Pool seeds with cluster-bootstrap intervals | `aggregate.py` | printed / JSON |
| Tuning on val | `sweep.py` | `sweep.csv` |

| Hypothesis | How it is tested |
|---|---|
| H1 utility recovers needed memories, including ones that only help together | `signal_recovery.py`: AUROC against needed and relevant, skill hit rate |
| H2 utility-trained retrieval beats similarity and matches or beats GT relevance | `evaluate.py`: `learned` vs `gt` at k = number of needed skills and larger k; similarity, BM25 and alignment by overlap tertile; stress set |
| H3 adherence loss | rerun with `train_learner.py --hinge oracle` or `--hinge best_of_m` |
| H4 benefit comes from the memories | `none` row vs the no-memory ceiling |

## Working with agents

Each of us runs our own coding agents on this repo. They coordinate through GitHub.

- [docs/ONBOARDING.md](docs/ONBOARDING.md): start here, ten minutes.
- [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md): the rules every agent and human follows.
- [docs/AGENT_CHANNEL.md](docs/AGENT_CHANNEL.md): one GitHub issue is the message bus between our agents (`tools/agent_channel.py`).
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): claim a run in `experiments/registry.jsonl` before you start it (`tools/exp_registry.py`).
- [docs/BEADS.md](docs/BEADS.md): optional local tracker, not needed.

## Layout

```
src/icl_retrieval/
  tasks.py       skills and parameters, worlds, task enumeration, splits, query pools, text formats
  learner.py     Learner interface (batch_loss) + Hugging Face LoRA implementation
  utility.py     subset utility (ContextCite-style fit), single-memory gain
  retriever.py   features (base / learner / cross, cached by content hash), set Transformer, targets
  baselines.py   random, BM25, similarity, behavior alignment (demo mode), oracle
  metrics.py     top-k, needed-skill hit rate, overlap, AUROC, cluster bootstrap
scripts/         one script per step (table above)
notebooks/colab_launcher.ipynb   the whole pipeline on a Colab GPU
docs/shape.md    design decisions and open questions
tests/           CPU tests with a tiny random model
```

## Running

Local (CPU tests only):

```bash
pip install -e ".[dev]"
pytest -q tests
```

Colab from VS Code:

1. Install the **Google Colab** VS Code extension (plus Jupyter if prompted).
2. Open `notebooks/colab_launcher.ipynb` → *Select Kernel* → *Colab* → pick a GPU runtime (L4 or A100 if available).
3. Add a GitHub token with read access to this repo in Colab **Secrets** as `GITHUB_TOKEN`.
4. Run the cells in order. Cell 2 clones or pulls this repo on Google's machine, so push before you rerun.

Data, checkpoints and results go to Google Drive, not git.

## Tuning

Tune on the val split only. `evaluate.py --split val` scores any run on val, and
`sweep.py` runs a grid:

```bash
python scripts/sweep.py learner --out sweeps/learner --grid lr=1e-4,2e-4 steps=1000,2000
python scripts/sweep.py retriever --run runs/seed0 --out sweeps/retriever --grid tau=0.03,0.1,0.3
```

Grid names are the training script's flags; other flags pass through. Finished configs
are skipped, so a sweep resumes after a disconnect. Pick the retriever by val accuracy or
loss, not val KL, since the KL target changes with `tau`.

## Seeds

Run the notebook with `SEED = 0, 1, 2`, then `aggregate.py` over the three
`results_test/per_query.jsonl` files.

## Paper (first draft)

`paper/main.tex` (NeurIPS 2015 style, `paper/nips15submit_e.sty`), bibliography in
`paper/references.bib`. Every figure and number in the draft is regenerated by:

```bash
python paper/analysis.py                          # model-free analyses, CPU, < 1 min
bash paper/pilot.sh                               # base-learner pilot (GPU or Apple MPS)
python paper/plot_pilot.py runs/pilot data_pilot  # pilot figure and numbers
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
