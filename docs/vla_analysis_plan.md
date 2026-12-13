# Analysis plan: in-context learning on held-out LIBERO tasks (epic vla-1ou)

Written Dec 12, 2026, before any training or rollouts. Anything not listed here is exploratory and will
be labeled so. Code: `vla_icl/analysis.py` (tests: `tests/vla/test_analysis.py`).

## The question
One small policy (frozen DINOv2 image features, ~12-layer transformer, predicts chunks of 8 actions)
is shown k demonstrations of a task it was never trained on. We compare how the demos enter the policy
(the *mechanism*) and how they are chosen (the *retriever*), measured by closed-loop success: the
robot runs the task in the simulator and either finishes it or not.

## What the literature says about the floor (checked Dec 12)
"Floor" means success so close to 0% that no two methods can be told apart. It is the biggest risk.

| Source (arXiv) | Setup | Held-out success |
|---|---|---|
| RA-VLA 2608.25585, Table 1 | train on 3 of Spatial/Object/Goal/Long, test on the 4th; 3 demos per test task; 50 trials | Long suite: no-context 0.0%, best RICL variant 9.2%, RA-VLA 13.0%. Average over 4 suites 38.5% (RA-VLA) vs 20.9% (RICL) |
| ContextFlow 2609.06852, Table S3 / Sec. 5.2 | 2 held-out tasks per suite, 1 demo, 50 trials | LIBERO-10: 0% for pi0, ICRT and ContextFlow; 3% when LIBERO-90 is added to training |
| RoboSSM 2509.19658, Table I | trained on LIBERO-90 living-room tasks, 2 LIBERO-Long tasks, 2-4 demos | ICRT 0%, RoboSSM 16-17% (with half credit for half the task) |
| Li et al. 2611.22295, Table 1 | pi0-FAST RICL port, 12 unseen LIBERO-90 tasks, pool of 5 demos | 37.5-60% depending on the retriever |
| 2610.05492, Table 1a | pi0-FAST RICL, 25 unseen tasks (IDs 20-69), 20-demo pool | 26% (random demos) to 40% (DINO); tasks with 0/10 baseline successes were dropped |

So: **held-out LIBERO-10 is at the floor** even for 3B-parameter models (0-13%). A small policy trained
from scratch will almost surely score near 0% there, and the study would show nothing. Held-out
single tasks from LIBERO-90 are off the floor for large models (26-60%), because each test task's scene,
objects and motions are shared with training tasks. That is the split we register.

## Split (replaces Option A in `vla_icl/schema.py`; needs the epic owner's agreement)
LIBERO-90 has 90 tasks in 20 scenes (kitchen 1-10, living room 1-6, study 1-4); every scene has 2-7
tasks.
- **Test: 20 tasks, one per scene.** Every test task's scene and objects appear in training, but the
  task itself (the goal) does not.
- **Validation: 10 tasks, one more from each scene with at least 5 tasks** (K1, K2, K4, K5, K9, K10,
  LR2, LR3, LR4, S3). Used for the pilot, model selection, and the loss-trained retriever's labels, so
  test tasks are touched only in the full runs.
- **Training: the other 60 tasks.** Demos 0-47 train the policy; demos 48-49 give a seen-task
  validation loss.
- Tasks are drawn with `numpy.random.default_rng(0)` within each scene, and the list is committed
  before any training.
- The drawn lists (libero_90 task indices; stored in `vla_icl/schema.py`, recomputed by
  `vla_icl.data.derive_libero90_split()`: scenes in LIBERO task-map order, one permutation per scene from a
  single `default_rng(0)`, first task to test, second to validation):
  - Test (20): 3, 10, 14, 21, 25, 30, 34, 36, 38, 44, 46, 51, 56, 62, 67, 70, 74, 79, 85, 87
  - Validation (10): 2 (K10), 7 (K1), 13 (K2), 22 (K4), 31 (K5), 45 (K9), 50 (LR2), 57 (LR3), 60 (LR4), 81 (S3)
  - Training (60): all other indices 0-89.
- **LIBERO-10** (10 long tasks, scenes shared with LIBERO-90) is a secondary, "hard" readout with the
  same trained policies. We expect it near 0%.

## Demos available at test time
LIBERO has 50 demos per task.
- Each test and validation task: **demos 0-19 can be retrieved** (20, as in 2610.05492). Demos 20-49
  are never shown to the policy. They serve only as queries for the offline loss diagnostic.
- The retrieval library holds all 2,880 training demos plus the 20 retrievable demos of each test
  and validation task (3,480 demos). A retriever must find the right task among many.
- **k = 3** for the registered comparisons (RA-VLA also uses 3). k = 1 and 5 are secondary.
  Mechanisms are meta-trained with k drawn uniformly from 1-5, using demos of the same training task
  that exclude the query's own demo.

## Arms
- **Mechanisms** (10 policy arms): BC (no context); kNN action copy (no training); REGENT/RICL blend;
  interleaved prompt tokens; gated cross-attention memory; Perceiver latents. The four trained
  context mechanisms each come with and without the RA-VLA adherence loss. The adherence loss
  (RA-VLA Eq. 5-7) is a hinge that asks the loss with retrieved demos to be lower than with random
  demos by a margin: `L = L_rel + λ·max(0, m − (L_rand − L_rel))`, where m = 0.01 and λ = 0.1 in
  RA-VLA (for flow matching). We keep λ = 0.1 and set m to 1% of BC's validation loss, because our
  loss scale differs.
- **Retrievers**: random (from the whole library); DINOv2 similarity (first frame, both views);
  loss-trained, with labels from single-demo gain; loss-trained, with Banzhaf labels (each demo's
  average effect over random subsets); same-task oracle (3 random demos of the true task).
  The label queries and candidates come from validation tasks, and labels use the frozen policy of
  the same training seed.
- BC rows are logged with `retriever="none", k=0`; counterfactual rows with `retriever="oracle", condition="counterfactual"`. Trained-with-adherence arms are named `<mech>_adh`.

## Seeds and episodes
- **2 training seeds** per trained arm that reaches the full runs. kNN needs none.
- **Episodes: each test task × LIBERO init states 10-34 (25 init states) × each training seed.**
  That is 500 episodes per arm per seed. Init states 0-9 are reserved for the pilot. Every arm runs
  from the same init states, so arms are compared on matched pairs (same task, same init state).

### Power calculation (how many episodes are enough to see a 10-point difference)
The difference between two arms is averaged over tasks. Its variance has two parts: how much the true
difference varies between tasks (τ², divided by the number of tasks T) and episode noise (σ²,
divided by T × E episodes):

    SE² = τ²/T + σ²/(T·E)

- σ²: for paired episodes at 35% vs 25% success with correlation 0.3 between the two arms' outcomes,
  σ² = 0.35·0.65 + 0.25·0.75 − 2·0.3·√(0.2275·0.1875) = 0.415 − 0.124 = 0.29.
- τ = 0.08 (assumed; the pilot will report it).
- With T = 20 and E = 25: SE² = 0.0064/20 + 0.29/500 = 0.00032 + 0.00058 = 0.00090, so SE = 3.0 points.
- With only 20 tasks the interval is widened by a small-sample factor of 1.096 (see Statistics),
  giving 3.3 points. Power at 10 points = Φ(10/3.3 − 1.96) = Φ(1.07) = **0.86**.
- With two training seeds (E = 50, with seeds sharing init states): the noise term halves at best,
  SE ≈ 2.5 points, power 0.96. If τ is 0.12 instead of 0.08, power is still about 0.82.
- A simulation that runs the actual analysis code (`two_stage_bootstrap`, 600 datasets, τ = 0.08,
  E = 25, one seed) gave power 0.89 and a false-positive rate of 5.3% at nominal 5%.
- Adding tasks helps more than adding episodes, because τ²/T does not shrink with E. T is capped at 20
  by one test task per scene.

## Statistics
- Success is averaged within each (task, init) cell over seeds, then over a task's cells, then over
  tasks, so every task counts equally.
- **Paired cluster bootstrap**: resample the 20 test tasks with replacement (2,000 times), keeping
  every cell of a drawn task. For A − B, use the per-cell difference on cells both arms have.
- With 20 clusters a plain percentile interval is too narrow (7.5% false positives in simulation), so
  replicates are stretched around the estimate by √(T/(T−1))·t₁₉/1.96 = 1.096. This brought false
  positives to 5.3% (T = 20) and 4.7% (T = 10).
- A conservative check that also resamples init states within each task is reported next to it.
- Per-task and per-episode results are archived (all JSONL, plus `per_task` in the summary JSON).

## Registered comparisons
**Primary (one contrast, α = 0.05 two-sided):** success of the selected mechanism with the
**Banzhaf loss-trained retriever minus DINOv2 similarity**, at k = 3, on the 20 test tasks, both seeds.
The mechanism is chosen by the pilot rule below, before any test-task rollout.
This primary result only means something if in-context demos help at all. We say so if the selected
mechanism does not beat BC (S1).

**Secondary families (Holm-corrected within each family):**
- S1: each mechanism with full runs minus BC (DINOv2, k = 3).
- S2: adherence loss on minus off, for each trained mechanism with full runs of both versions.
- S3 (selected mechanism, k = 3): single-gain minus DINOv2; Banzhaf minus single-gain; DINOv2 minus
  random; oracle minus Banzhaf (how much a retriever could still gain).
- S4: counterfactual test (below), matched minus counterfactual, for the selected mechanism and kNN.

**Exploratory (unadjusted, labeled):** the primary contrast at k = 1 and 5; arms that ran only in the
pilot; LIBERO-10 results; offline loss vs success.

Every registered contrast is reported whatever its sign. No retriever, mechanism or hyperparameter is
changed after seeing test-task results.

## Counterfactual-demo test (does the policy read the demos?)
- For each test task A, fix (seed 0) one **scene-mate training task B**, a different task in the same
  scene. Every scene has one.
- Run A's environment and A's instruction, but give **3 demos of B**.
- Pair these episodes with the same arm's oracle-context episodes on init states 10-19:
  20 tasks × 10 = 200 episodes per arm.
- Arms: the selected mechanism, its adherence twin, and kNN. BC ignores context, so it needs no run;
  it would be identical.
- Outcomes:
  - **drop** = success on A with matched demos minus with B's demos. A policy that ignores demos
    shows no drop.
  - **follow rate** = the share of episodes where B's goal is reached. `rollout.py` checks B's goal
    predicates in A's environment, which works when they name objects that exist in A's scene;
    otherwise `follow` is null.
- A policy that copies the demo shows a large drop and a high follow rate. One that reads only the
  instruction shows neither.

## Offline loss vs closed-loop success (diagnostic)
For every arm, the action loss on test-task demos 20-49 given the arm's retrieved context. Report the
rank correlation, across arms and across tasks, between offline loss and success, with a bootstrap
interval over tasks. This tells us whether cheap offline screens can stand in for rollouts.

## Staged plan (cheap first)
| Stage | What | Episodes | L4 hours |
|---|---|---|---|
| 0 | Cache DINOv2 features (all of LIBERO-90 + LIBERO-10); train BC + 8 trained arms, seed 0; offline val-task losses (none / DINOv2 / oracle context) | 0 | ~2 + ~11 |
| 1 | **Pilot on the 10 validation tasks**, init states 0-9, seed 0: all 10 arms with DINOv2 k = 3, the 9 context arms also with oracle. Plus a seen-task sanity check (the interleaved arm with oracle demos on 10 training tasks × 5; see Amendment 1). | ~1,950 | ~7 |
| 2 | Full mechanism runs on test tasks for the carried arms, 2 seeds (seed-1 training for those arms) | ≤5,500 | ~19 + ~6 training |
| 3 | Retriever runs: selected mechanism × random / single / Banzhaf / oracle × 2 seeds; labels + retriever training per seed; k = 1, 5 for DINOv2 and Banzhaf (seed 0) | ~6,000 | ~21 + ~3 |
| 4 | Counterfactual test | ~1,000 | ~3.5 |
| 5 | LIBERO-10 readout: BC, selected (DINOv2, oracle), kNN (oracle); 10 tasks × 20 inits; ~25 s episodes | 800 | ~5.5 |

**Pilot gates (registered):**
- *Floor gate:* go on only if the best context arm with oracle demos reaches **≥ 15%** on the
  validation tasks, and the interleaved arm with oracle demos reaches ≥ 50% on seen tasks (Amendment 1). Otherwise use the fallbacks below.
- *Selection:* the primary mechanism is the trained arm (either adherence setting) with the highest
  pilot success under DINOv2 k = 3. Ties within 2 points go to the lower offline validation loss.
- *Carry rule:* stages 2-3 run BC, kNN, the selected arm, its adherence twin, and any other trained
  arm within 10 points of the selected one (at most 4 trained arms). The rest are reported from the
  pilot only, as exploratory.

**Fallbacks if the floor gate fails** (in order, each re-piloted on validation tasks):
1. Easier context: k = 5 and allow per-timestep retrieval (kNN-style chunks) for every mechanism.
2. Shrink the gap between training and test: hold out 10 tasks instead of 30 (more training tasks per
   scene).
3. RA-VLA-style suite rotation, restricted to held-out LIBERO-Object and LIBERO-Spatial (RA-VLA's best
   held-out suites: 32-56%). Fewer tasks (10 per fold) means lower power; we would report it as such.

**Estimated total: ~80 L4-hours of compute, ~110 with a 40% allowance** for Colab disconnects, reruns
and debugging. Rollouts are about 55 h of that at 12.5 s per episode. At ~8 useful GPU hours a day,
that is 2-3 weeks. Running several simulator processes at once on the L4 could cut rollout time, but
the plan does not count on it.

## What counts as a failed run
- **Training run:** crashes, NaN loss, or a seen-task validation loss above 1.5× BC's (taken as a bug).
  Rerun once with the next seed number; both runs are reported. If the seen-task sanity check fails, everything stops until the pipeline is fixed.
- **Episode:** a simulator or rendering exception is retried on the same cell up to twice. If it
  still fails, it is logged as missing, not as failure, and the count is reported. Running out of steps
  (`MAX_STEPS`) is a normal failure. If more than 2% of an arm's cells are missing, we investigate
  before analysis.
- **Interrupted grid:** episodes are appended to JSONL one at a time and resumed by cell. An arm
  enters a contrast only when all 20 test tasks are present.

## Facts checked and where (Dec 12)
Read in the arXiv HTML full text through a summarizing web fetch. Spot-check the tables before citing.
- RA-VLA 2608.25585 (full text):
  - train on 3 of 4 suites, test on the 4th; 3 demos per held-out task; 50 trials; seeds not stated.
  - 38.5% is the 4-suite average of Table 1, against RICL-R with the action-aware retriever (20.9%).
  - Adherence loss as above.
  - The text's "10.2% → 53.2% on Goal" is not in any table.
- RICL 2508.02062 (full text):
  - 4 retrieved neighbors, each a single timestep (images, state, action chunk) from other demos.
  - Blend: `e^(−λd)·onehot(a′) + (1 − e^(−λd))·softmax(π)`, λ = 10, d = DINOv2 ℓ2 distance to the
    nearest neighbour.
  - Recipe: pi0-FAST-DROID with the LLM fully fine-tuned and the image encoder frozen; 20 tasks ×
    20 demos; 3 epochs; batch 16; peak learning rate 2.5e-5; neighbours retrieved from the other 19
    demos; 10 rollouts per task.
- kNN study 2611.13160 (full text):
  - 91.7% is the mean of Spatial/Object/Goal/Long (88.0/99.8/97.6/81.4) for a training-free
    multimodal kNN (k = 13); 50 episodes per task.
  - Tasks are seen (same tasks in memory). No held-out-task results.
- Li et al. 2611.22295 (full text):
  - 40 paired episodes per cell per task (init states 10-49); 280 episodes per cell on the 7 study
    tasks, 480 on the 12 unseen LIBERO-90 tasks.
  - Exact McNemar test plus a task-level paired t-test.
- 2610.05492 (full text):
  - 25 tasks × 10 init states = 250 episodes per arm (derived; not stated as a total).
  - 20-demo buffer; task-level bootstrap.
  - The suite is not named. It excluded tasks with no baseline success.
- ContextFlow 2609.06852 and RoboSSM 2509.19658: full text, numbers in the floor table above.
- Abstract-only, not verified: nothing used above. The related-work map's "(abs)" entries for
  ICI-VLA, VICTR and RoboKata are still unchecked.

## Amendment 1 (Dec 12, before any training run): no language input
Every policy gets the scene (images, proprio) and the demos, but **no language instruction**
(`--language off`, the default; the data loader does not pass instruction embeddings). The demos are
then the only thing that says which of a scene's 2-7 tasks to do, which is what in-context learning
is meant to test, and a held-out task cannot be solved from a nearby training instruction instead.
Consequence: BC cannot tell tasks of the same scene apart, so it is reported as the scene-prior
floor, not as the pipeline check. The seen-task sanity check (≥ 50%) moves to the interleaved arm
with oracle (same-task) demos on 10 training tasks. The counterfactual test runs A's environment
with B's demos and no instruction. Nothing else changes.
