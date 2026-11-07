# in-context-learning

**Learning what to retrieve for a frozen in-context learner.**
CS 182 project. A small retriever is trained to pick which memories go into a frozen model's
limited context, ranked by how much each one *lowers the model's loss*, not by how similar it looks.

Roadmap: **LLM** (this course project) → **VLM** → **VLA** (robot skills libraries).
The frozen model sits behind one interface (`FrozenModel.batch_loss`), so each step up is a new
subclass, not a rewrite.

## Layout
```
src/icl_retrieval/
  frozen_model.py   # FrozenModel interface + Hugging Face causal-LM implementation
  usefulness.py     # gain(m) = L(no memory) - L(m): the retriever's training label
  retriever.py      # dual encoder + InfoNCE
  toy_task.py       # placeholder sanity-check task (hidden string rules)
scripts/
  measure_usefulness.py   # step 0: does WHICH example is in context matter?
notebooks/
  colab_launcher.ipynb    # pull repo + run scripts on a Colab GPU
docs/
  shape.md          # project decisions and open questions
```

## Running on Colab from VS Code
1. Install the **Google Colab** VS Code extension (plus Jupyter if prompted).
2. Open `notebooks/colab_launcher.ipynb` → *Select Kernel* → *Colab* → pick a GPU runtime.
3. Run the cells. The kernel runs on Google's machine and can't see local files, so cell 2
   clones/pulls this repo there. Push before you rerun.

Checkpoints and results go to Google Drive / Hugging Face Hub, not git.

## Team
TODO
