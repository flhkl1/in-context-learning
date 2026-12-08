# TableWorld: a VLA-motivated task set where memories can be complements (spec v1, 2026-12-07)

## Why this task set
The paper's string testbed has **no complementary memories**, so subset-based utility (its most original part)
only ties single-memory gain. Reviewers asked for (a) a testbed where memories only help together and (b) something
closer to robot learning. TableWorld is the smallest task set that gives both and still drops into the same pipeline.

VLA reading: a **memory** is one past demonstration episode from this scene (instruction → action tokens);
the **world** is this scene's hidden conventions (where things are kept, how containers open, calibration);
a **query** is a new instruction; the **learner** must output the action-token sequence. Nothing is learned in
weights about a particular world: only the retrieved demonstrations reveal it, exactly as in the string testbed.

## World (hidden, drawn fresh for every query)
- `loc[item] ∈ CONTAINERS`: where each of 6 items is kept. i.i.d. uniform over 4 containers.
- `mech[container] ∈ MECHS`: how each container opens. **A permutation**: 4 containers, 4 distinct mechanisms
  (`pull`, `slide`, `lift`, `twist`). (Permutation matters: it makes the single-memory gain of every open-demo
  exactly zero for an ideal learner; see "Why complements arise".)
- `bin[colour] ∈ {binA..binD}` for 4 colours, i.i.d. uniform. `grasp[shape] ∈ {top, side, pinch}` for 3 shapes, i.i.d.
- `cam ∈ Z_5`, `tool ∈ Z_5`: two independent calibration shifts, uniform.

## Skills (instruction → action tokens)
| Family | Instruction | Action tokens | Facts needed |
|---|---|---|---|
| F1 additive | `sort <colour> <shape>` | `GRASP <grasp[shape]> ; MOVE <bin[colour]> ; RELEASE` | `bin[colour]`, `grasp[shape]` (independent tokens) |
| F2 chain | `fetch <item>` | `REACH <loc[item]> ; OPEN <mech[loc[item]]> ; PICK <item> ; HOME` | `loc[item]` and then `mech[` that container `]` |
| F3 joint | `press <k>` (k ∈ Z_5) | `PRESS <(k + cam + tool) mod 5>` | `cam` and `tool`, jointly |
| P parameter-free | `wipe`, `home`, `wave` | fixed tokens | none |

Queries are 1–3 sub-instructions joined by `then` (e.g. `fetch mug then wipe`). Splits are by skill combination,
as in the string testbed (learner / retriever / val / test, plus the per-family test sets below).

## Memories (one demonstration each, same `Example:` text format as the string testbed)
- `stow <item>` → `PICK <item> ; MOVE <loc[item]> ; RELEASE` (container already open): reveals `loc[item]` only.
- `open <container>` → `REACH <container> ; OPEN <mech[container]>`: reveals `mech[container]` only.
- `sort <colour> <shape>` demos: reveal `bin[colour]` and `grasp[shape]`. The needed ones share exactly one
  attribute with the query (same colour, other shape; or same shape, other colour).
- `calib_cam` → `LOOK ; SEE <cam>` and `calib_tool` → `TOUCH ; FEEL <tool>`: reveal one shift each.
- Parameter-free skill demos (relevant when the query contains that skill, never needed).
- Composite demos (a full `fetch` of a different item; a `press` of another k, which reveals `cam + tool` in one go
  and so is a one-memory **substitute** for the two calibration demos): include with a small probability and
  record them, because substitutes split credit.
- Pool: **16 memories per query**, all from the query's world: every needed fact appears at least once (sometimes
  twice = duplicate/substitute), the rest are distractors of the same surface kinds (open-demos for all 4 containers,
  stow-demos for other items, sort demos of other colours/shapes, parameter-free demos).

Labels stored per memory: `relevant` (shows a skill that appears in the query), `needed` (belongs to the
minimum-size set of memories that makes an ideal learner certain of the answer; duplicates both count),
`family`, `fact` (which hidden fact it reveals).

## Why complements arise (ideal Bayesian learner, uniform priors)
- F2: with only the right open-demo in context, P(correct OPEN token) stays 1/4 (the item might be in any
  container, and mechanisms are a permutation), so its **single-memory gain is exactly 0**, the same as each
  wrong-container open-demo. With the stow-demo already in context its gain is log 4. Asymmetric complement.
- F3: either calibration demo alone leaves the answer uniform over Z_5 (gain 0); both together determine it. Symmetric
  (XOR-like) complement.
- F1: each needed memory fixes its own token regardless of the other. Additive: the control that should
  reproduce the paper's tie.

## Learners
- `L_ideal`: exact Bayesian posterior over the world's facts given the memories in context; per-token predictive
  probabilities; NLL = −Σ log p(token); success probability = Π p(token). Computable in closed form or by
  enumeration; no training.
- `L_onehop` (ablation): can read a fact only if the query names its key directly; cannot chain `loc → mech` and
  cannot combine the two calibration shifts. Models a learner that has not learned to compose memories.
- Real learner (not run tonight, needs a GPU): Qwen2.5-0.5B + LoRA through the repo's existing pipeline.

## Signals and retrieval rules compared
Per memory: similarity (BM25 / token overlap with the query), `relevant`, `needed`, **single gain**
g(m) = loss(∅) − loss({m}), **subset utility** (the repo's definition: 64 random subsets, each memory kept with
probability 1/2, linear fit), optional pairwise-interaction fit.
Retrieval at budget k: top-k by each signal; sequential greedy on conditional gain (k adaptive learner calls);
best-subset oracle (brute force over C(16, k)); random.
Losses used to make labels: full NLL; success probability; sampled 0/1 success (one Bernoulli "rollout" per
context, the natural VLA label) at rollout budgets 16 / 64 / 256 per query.

## Hypotheses (fixed before running)
- **H1 (control, F1):** single gain and subset utility both recover the needed memories; top-k accuracy is equal.
- **H2 (chain, F2):** single gain gives the needed open-demo no credit; subset utility does. At k = |needed|,
  top-k by utility beats top-k by single gain on exact-match accuracy; sequential greedy matches utility.
- **H3 (joint, F3):** single gain is 0 for both calibration demos and sequential greedy fails at its first step;
  subset utility recovers both; top-k utility ≈ best-subset oracle.
- **H4 (labels from rollouts, exploratory, no direction claimed):** with 0/1 success labels at a fixed rollout
  budget, how well do single-gain and random-subset designs recover the needed memories, by family?
- **H5 (utility is learner-specific):** for `L_onehop`, the F2 open-demos and F3 calibration demos have zero
  utility; utility-ranked retrieval stops spending budget on them while relevance- and needed-ranked retrieval still do.

## Metrics
AUROC of each signal against `needed`; needed-hit-rate@k; expected exact-match accuracy and NLL at
k ∈ {1, 2, 3, 4, 5, |needed|}; 95% cluster-bootstrap intervals over queries; everything by family and pooled;
≥ 2,000 test queries per family; 3 seeds.
