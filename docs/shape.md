# Design decisions and open questions

## Decisions

**Candidate pools are built, not prefiltered.** Each query carries exactly 16 candidates:
one relevant step memory per required skill (2–3), 4 composite distractors, and step
memories for other skills. No similarity prefilter, so dissimilar useful memories are
always in the pool.

**How similarity is controlled.** `sim=high`: relevant step memories show their skill on the
query's demo input. `sim=low`: on fresh random inputs. Composites always reuse the demo
input, so they look similar but teach disjoint skills. Queries are balanced 50/50 over
`sim` and over 2- vs 3-skill tasks.

**Held-out split.** Tasks are split by unordered skill set (70/10/20). Val and test skill
combinations never appear in training. Composites always come from training tasks.

**Identifiable tasks.** Compositions equal to a shorter one on 64 probe strings are dropped
(e.g. sort after reverse = sort). So are same-length tasks with conflicting skill sets.

**Format.** Letters are space-separated so the tokenizer sees one letter per token.
Step memories are tagged `Step:`; composites and the query use `Example:`.

**Learner training without ground truth.** RA-VLA's adherence loss compares retrieved to
random context. We have no retriever at learner-training time. So "retrieved" is a random
5-subset of the query's own pool, and "random" is a 5-subset of another query's pool.
Hinge margin 0.1 nats, weight 1. 10% of examples get no memories, so the H4 condition
(demonstration only) is in-distribution.

**Utility labels come from one fixed learner.** Labels are computed once, after learner
training, with the adapter frozen. The retriever is trained on those labels.

**Utility is identified only up to a shift.** All subsets have size 5, so adding c to every
u_m and 5c to b0 leaves the fit unchanged. We center u to mean zero over the pool. The
softmax target, AUROC and top-k are all invariant to the shift.

**R must exceed 17.** The fit has 17 parameters (16 utilities and an intercept, with one
direction unidentified). With R = 64 the R² is a real diagnostic of how additive the
learner's loss is. With R ≤ 16 it is trivially 1.

**Retriever.** Base-model (adapter off) mean-pooled embeddings of the query text and each
memory text, fed as one set to a 2-layer Transformer with no positional encoding.
Candidates attend to each other. Model selection by validation KL on utility labels,
so no ground truth is used in training.

**Alignment baseline.** RA-VLA's DTW over action trajectories becomes DTW over string
trajectories: the query's [demo input, demo output] against each memory's
[input, intermediates..., output], with normalized edit distance as the step cost.

**Metrics.** Accuracy is exact match of greedy decoding. Contextual sensitivity is
L(demonstration only) − L(retrieved context). Hit rate is the fraction of required skills
covered by relevant memories in the top k.

**Precision.** bf16 when the GPU supports it, else fp32. Qwen2.5 can overflow in fp16.

## Open questions

- The linear fit averages over subsets. A memory that helps only with a partner gets
  partial credit: in simulation, each member of a pure pair scores about 0.29 of the
  pair's joint effect above the other candidates (size 5 of 16, R = 64). There is no
  interaction term. Worth an ablation: add pairwise terms, or vary subset size.
- The retriever scores candidates jointly but we still take an independent top-k.
  Greedy set selection is a possible extension.
- Relabel with the retriever in the loop (learner trained on retrieved context)?
- `tau` sets how peaked p* is. Utilities are in nats per token. Tune on val KL or report
  sensitivity.
- Stretch: implement `Learner.batch_loss` for pi0.5 with the flow-matching loss.
