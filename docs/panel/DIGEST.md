# Debate round digest (from the facilitator)
All 7 Round-0 reports are in this folder: r0_editor.md, r0_robotics.md, r0_icl_retrieval.md, r0_stats.md, r0_cs182.md, r0_attribution.md, r0_icml_ac.md. Read all of them.

## Points of consensus (4+ reviewers, independently)
- The utility-vs-relevance gain is driven by queries with a parameter-free skill (+35.9 vs +1.8); needed = relevant ∩ parametric by construction.
- The learner's loss is additive across skills: no complements; "help only together" claims must go.
- Single-memory gain likely ties subset utility under top-k; labels already saved, so the baseline is cheap.
- Similarity/BM25 fail by design: a sanity check, not a finding.
- Robots should not lead; we have no robot evidence.

## Open disagreements you must take a position on
1. Headline claim. (a) "Relevant but redundant: the loss learns what the model already knows" (editor); (b) "utility recovers ~90% of the needed-label gain without labels" (ICL, grader); (c) "relevance is not usefulness" analysis paper (AC). Which, and how to present the +35.9/+1.8 split: designed control or confession?
2. Subset estimator's role. Attribution reviewer: substitutes (81% of parameters duplicated) are the real interaction; greedy conditional selection from saved masks reaches 0.99 coverage vs 0.81 top-k vs 0.69 single gain. Is greedy/redundancy-aware selection THE method contribution, and does it belong in V2 (Dec 7) or later?
3. What makes "needed" itself wrong (so utility can beat even needed-trained)? Options: skewed parameter prior (ICL), mixed known/readable/unreadable skills (stats), queries that state some parameters (editor), redundancy dial (attribution).
4. Novelty: SCARLet (EMNLP 2025), Li et al. arXiv 2611.22295 (VLA, "similar is not useful" via rollouts), CEIL, Atlas, Chang & Jia, Nguyen & Wong. What is the defensible delta?
5. ICML path: natural-language task (HotpotQA/MuSiQue, AC) vs RICL pi0-FAST LIBERO loss-utility (robotics) vs neither. Pick one; go/no-go date.
6. Course vs ICML: page budget (6 vs 8 body pages), what V2 must contain by Dec 7 (no new GPU runs? seeds?), and whether Yuan's two learner seeds should instead go to a redesigned testbed.
7. Owners: Jack (lead, wants most responsibility; labels/learner on his M5), Manni (original experiment design), Yuan (Colab Pro, learner diagnostics), Arda (pipeline author, statistics). Make the split fair.
