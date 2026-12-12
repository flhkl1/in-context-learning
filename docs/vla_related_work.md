# In-context learning for VLAs: related work map (Dec 12, 2026)

Compiled from four research agents (VLA/robot ICL, VLM ICL, ICL mechanisms and in-context RL, demo
selection). Many late-2026 entries were checked against abstracts only; numbers marked (abs) are from
abstracts. Verify before citing.

## How demos enter the policy
| Mechanism | Examples | Best evidence |
|---|---|---|
| Interleaved prompt tokens, meta-trained | ICRT 2408.15980, RICL 2508.02062, ICI-VLA 2609.07581, VICTR 2611.08698 | ICRT 79% on unseen real tasks; RICL 2.5 -> 31% on new DROID tasks |
| Cross-attention memory | Vid2Robot 2403.12943, RA-VLA 2608.25585, RoboKata 2612.11911 | RA-VLA 38.5% vs RICL 20.9% on a held-out LIBERO suite (abs) |
| Nearest-neighbour action copying / blending | REGENT 2412.04759, RICL blend, kNN study 2611.13160 | training-free kNN 91.7% on LIBERO (abs) |
| Structured / geometric demos | Instant Policy 2411.12633, KAT 2403.19578 | 1-2 shot from pseudo-demos, 1 consumer GPU |
| Compressed demos (vectors, latent tokens) | MTV 2406.15334, M2IV 2504.04633, MimIC 2504.08851 (VLMs) | keeps most of the ICL gain at a fraction of the context |
| Weights change at test time | RICL+FT (61.7%), TTT on neighbours 2305.18466, TT-VLA 2601.06748 | ICL and few-shot fine-tuning roughly tie; hybrids add |

## What makes ICL work at all
- The model must be trained in ICL format (bursty same-task contexts, many tasks past a diversity
  threshold): Chan 2205.05055, Raventos 2306.15063, Raparthy 2312.03801, MetaICL, RICL. Imitation-trained
  VLAs and single-image-tuned VLMs do not learn from context on their own.
- ICL can be transient (Singh 2311.08360): track it over training.
- Policies and VLMs copy instead of reading: VLMs ignore demo images (2404.15736, 2507.15807);
  policies ignore demos (RoboKata); fixes include adherence losses (RA-VLA), target masking (ICI-VLA).

## Which demos to retrieve
- Similar != useful on RICL/LIBERO: Li et al. 2611.22295 (utility pools 66.4% vs similar 55.7% vs random
  55.5%, rollout-based labels). Already cited in our paper.
- No retriever dominates; random is competitive; retrieval metrics do not predict success: 2610.05492.
- Retriever matters about as much as the mechanism (RA-VLA ablation).
- Loss-based selection precedent for training data, not context: DataMIL 2505.09603; rollout-based: CUPID 2506.19121.
- Our open niche: a per-query retriever trained on the frozen policy's own action loss (no rollouts),
  validated against closed-loop success.

## Benchmark caution
Standard LIBERO is saturated (>95%; kNN alone 91.7%). Use a held-out suite (train on 3, test on the 4th;
best reported 38.5%) or LIBERO-Plus perturbations.

## Gaps a small team can fill
1. Controlled mechanism comparison: same backbone, data and retriever; vary only how demos enter
   (kNN, blend, interleaved, cross-attention, compressed), with/without an adherence loss. Nobody has done this.
2. Loss-trained retriever for VLA context, checked against closed-loop utility.
3. Does the policy read the demo? Counterfactual-demo test on LIBERO.
4. Cheap proxies for closed-loop utility (offline loss, LAC from 2611.13160).
