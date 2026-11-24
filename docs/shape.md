# Design decisions and open questions

This version addresses the issues in the team's design review (pipeline issues 1–6).

## 1. Memories must be necessary (review issue 2)

In the first version a single demo determined the answer for 85% of test queries, so
memories carried nothing the fine-tuned learner did not already know.

Now most skills have a hidden parameter, and every query draws its own values (its
**world**). Fine-tuning teaches what each skill does; only the query's memories show its
parameters. Each query's whole pool is generated in its world. A shift memory from
another world would make relevance undefined.

| Skill | Parameter values (first = default) |
|---|---|
| shift | 1, 2, 3, 4, 5 |
| rotate (positive = left) | 1, 2, −1, −2 |
| drop_front | 1, 2, 3 |
| repeat_last | 1, 2, 3 |
| vowel_cycle | 1, 2, 3, 4 |
| interleave | 2, 3 |
| reverse_blocks | 2, 3 |
| reverse, sort, atbash, swap_ends | none |

Every query has at least one **needed** skill: one whose parameter changes its answer.
`n_answers` counts the distinct answers over all parameter values of the task's skills;
1 / n_answers is the best possible accuracy without memories (mean about 0.2).

**Query modes.** `named` (default, V1): the query names its skills. `demo`: the query
shows one demonstration under default parameters, which identifies the skills; the new
input runs under the query's world. Memories never name skills in either mode.

## 2. Learner training (review issue 1)

Main objective: plain NLL on random contexts (each memory kept with probability 1/2,
10% empty). No ground truth anywhere in the main pipeline.

The adherence hinge is now only the H3 ablation, and both of its contexts come from the
query's own pool with the same size, so they differ only in which memories they hold:
- `--hinge oracle`: S+ = needed memories plus random fill; S− = non-needed memories.
  Ground truth shapes the learner; the report must say so.
- `--hinge best_of_m`: S+ = lowest-NLL of M random subsets; S− = another random subset.
  Label-free but noisier.

Default hinge weight 0.1. Validation NLL is logged every 100 steps.

## 3. Fair comparisons (review issue 3)

- One memory format (`Example: x -> y`, 2 pairs) for steps and composites.
- Baselines see only the visible text. The old DTW over hidden intermediates is gone.
  Alignment is now behavior-based (length change, letter offsets, position moves) and
  needs a demo, so it runs in `demo` mode only.
- Surface overlap varies naturally. Results are reported by overlap tertile (letter
  Jaccard between the query input and its needed memories). The forced high / low split
  is a separate `stress.jsonl`.
- Main H2 comparison: the utility-trained retriever vs the same architecture trained on
  ground-truth relevance (`--target relevant`), at k = number of needed skills and
  larger k. Relevance counts parameter-free memories; utility can learn to skip them.

## 4. Retriever features (review issue 4)

- The retriever reads only the query's task part, never its new input.
- Features: `base` (base model, adapter off), `learner` (fine-tuned learner hidden
  states, any `--layer`), `cross` (learner run on task part + memory, last token).
- **Gate:** `train_retriever.py --target needed` reports val hit@k with real and with
  swapped queries. Utility training should start only once features give a high hit rate
  that collapses when queries are swapped. With synthetic skill-encoding features the
  gate reads 0.95 vs 0.52, so it can tell good features from bad.

## 5. Utility labels (review issue 5)

- Each memory kept independently with probability 1/2 (ContextCite-style). Any three
  memories appear together in about R/8 subsets. In a simulated learner whose loss drops
  only when all three needed memories are present, the fit ranks them top in at least
  90% of draws (tested).
- Subset sizes vary, so b0 and each u_m are identified; no centering.
- Raw subsets (bitmasks) and losses are saved in each label row, so labels can be refit.
- `label_stability.py` compares two labelings by per-query Spearman correlation.

## 6. Smaller fixes (review issue 6)

- Learner and retriever train on disjoint skill combinations; val and test are held out
  from both. Composites for the learner and retriever come from their own combinations.
- Feature caches are keyed by a hash of (data contents, model, adapter, features, layer).
  Labels carry a meta file with the data hash; a mismatch stops the script.
- Evaluation shuffles the selected memories before building the prompt, as training and
  labeling do.
- Error bars: cluster bootstrap over skill combinations (`metrics.bootstrap_ci`);
  `aggregate.py` pools seeds inside the bootstrap.

## Implementation notes

- Some composites are degenerate for some parameter values (repeat_last then rotating
  right makes both ends equal, so swap_ends does nothing). The generator skips them.
- The oracle ranks each needed skill's step memory first, so top-k with k = number of
  needed skills covers every needed skill.
- Precision: bf16 when the GPU supports it, else fp32 (Qwen2.5 can overflow in fp16).

## Open questions

- Ground-truth labels for composites are coarse: a composite is "needed" if it contains a
  needed skill, though its parameter is entangled with the other skills it shows.
- Which feature option passes the gate, and at which layer.
- `tau` for the utility target; tune on val accuracy.
- V2: query mode `demo` as the main setting, and the RA-VLA loop (retrain the learner on
  retrieved vs random context).
- Stretch: implement `Learner.batch_loss` for pi0.5 with the flow-matching loss.
