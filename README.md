# Beyond Similarity: Learning Which Memories Help In-Context Learners

CS 182/282A project, Fall 2026. Manni Cui, Dianyuan Zou, Jack Yang, Arda Tuncturk.

A retriever fills a learner's limited context with past memories. Most retrievers rank
memories by surface similarity or hand-built alignment. We supervise retrieval with
**measured utility**: how much a memory lowers the learner's loss. Utility is estimated
over random subsets of memories, so memories that only help together still get credit.

The testbed composes string-transformation skills into tasks. Ground-truth relevance is
known and decoupled from surface similarity. Because utility only needs a loss, the same
recipe extends to VLA policies through the flow-matching loss (stretch goal: pi0.5).

## Pipeline

| Step | Script | Output (in the run directory) |
|---|---|---|
| 1. Testbed | `make_data.py` | `data/{learner,retriever,val,test}.jsonl` |
| 2. Learner: Qwen2.5-0.5B + LoRA, adherence loss | `train_learner.py` | `learner/` adapter, `curve.json` |
| 3. Utility labels: 64 random 5-subsets of 16 candidates, linear fit | `label_utility.py` | `labels_{retriever,val}.jsonl` |
| 4. Retriever: 2-layer set Transformer, KL(p* ‖ p_φ) | `train_retriever.py` | `retriever.pt`, `retriever_curve.json` |
| 5. H1: which signal recovers the needed skills | `signal_recovery.py` | `signal_recovery_retriever.json` |
| 6. H2–H4: retrievers on held-out combinations | `evaluate.py` | `results/summary.json`, `results/per_query.jsonl` |
| Tuning: grid sweep of learner or retriever flags, scored on val | `sweep.py` | `sweeps/.../sweep.csv` |

Baselines: random, BM25, LM-embedding similarity, RA-VLA-style DTW alignment over
intermediate strings, a ground-truth oracle, and no memory at all.

| Hypothesis | How it is tested |
|---|---|
| H1 utility recovers needed skills, including complementary ones | `signal_recovery.py`: AUROC and skill hit rate per signal, split by 2- vs 3-skill tasks |
| H2 learned retriever wins most when useful memories look dissimilar | `evaluate.py`: accuracy for `sim=low` vs `sim=high` |
| H3 without the adherence loss, retrievers perform alike | rerun steps 2–6 with `--adherence 0` |
| H4 benefit comes from cross-task transfer | `evaluate.py`: the `none` row (demonstration only) |

## Layout

```
src/icl_retrieval/
  tasks.py       skills, task enumeration, held-out split, query pools, prompt format
  learner.py     Learner interface (batch_loss) + Hugging Face LoRA implementation
  utility.py     subset utility (ContextCite-style fit) and single-memory gain
  retriever.py   set-Transformer retriever and KL loss
  baselines.py   random, BM25, similarity, DTW alignment, oracle
  metrics.py     top-k, skill hit rate, AUROC, grouped summaries
scripts/         one script per pipeline step (table above)
notebooks/colab_launcher.ipynb   runs everything on a Colab GPU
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
3. Set `REPO` in cell 2, then run the cells. The kernel runs on Google's machine and
   can't see local files, so cell 2 clones or pulls this repo there. Push before you rerun.

Data, checkpoints and results go to Google Drive, not git.

## Tuning

Tune on the val split only. `evaluate.py --split val` scores any run on val, and
`sweep.py` runs a grid:

```bash
# learner: one LoRA run per config, scored with none / random / oracle on val
python scripts/sweep.py learner --out sweeps/learner --grid lr=1e-4,2e-4 steps=1000,2000

# retriever: one retriever per config on a fixed run's labels, scored on val
python scripts/sweep.py retriever --run runs/seed0 --out sweeps/retriever --grid tau=0.03,0.1,0.3
```

Grid names are the training script's flags; other flags (e.g. `--seed 1`) pass through.
Finished configs are skipped, so a sweep resumes after a disconnect.
Pick the learner with high oracle accuracy and a large gap over `none`. Pick the
retriever by val accuracy or loss, not val KL, since the KL target changes with `tau`.

## Seeds

Three seeds: run the notebook with `SEED = 0, 1, 2`. For H3, also with `ADHERENCE = 0.0`.
