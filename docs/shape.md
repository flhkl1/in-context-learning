# Project shape (living doc)

## North star
Learn to deploy robots well. This project builds the retrieval layer: when a robot meets a new
task with few demos, choose which past skills/demos to show its frozen policy.

## Constraints
- CS 182 (ICL direction): must train something and show train/val curves with error bars.
  Fits the spec's "what does an agent learn from the context its harness builds" direction;
  the retriever is the trained harness module.
- GSI (Matteo): start with LLMs, not VLAs.
- Done > ambitious. Report V1 Nov 23, final Dec 12.

## Decided
- Training label: gain(m) = L(no memory) - L(m) under a frozen model; best m = InfoNCE positive.
- Model-agnostic interface so LLM -> VLM -> VLA is a swap.
- Prior work to position against: EPR (Rubin et al. 2022), REPLUG LM-supervised retrieval
  (Shi et al. 2023), LLM-R (Wang et al. 2023). Novelty must come from the question/setting.

## Open
- **The task.** Needs: (a) unsolvable with no context, (b) solvable with the right context,
  (c) the useful memory is NOT the most similar-looking one. Ideally compositional:
  new tasks built from sub-skills seen in other tasks (mirrors LIBERO-Long).
- Headline claim we want by Dec 12.

## Step 0
`scripts/measure_usefulness.py` on the toy task: is the usefulness signal sharp or flat?
