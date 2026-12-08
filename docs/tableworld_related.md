# TableWorld: related work and positioning

Draft, 2026-12-07, for `TABLEWORLD_SPEC.md` (spec v1).

## Verification status (read first)

**Nothing was searched or opened for this note.** The session's shared web-search budget was already spent
(all 13 queries refused), so no page could be fetched either. Source tags:

- **[V]** `docs/vla_utility.bib` and `.tex`; their headers say entries and claims were checked against the
  papers on Dec 5.
- **[P]** `paper/references.bib` (header: verified Nov 23) and `paper/v2/main.tex`.
- **[N]** named in panel notes (`docs/panel/`), unconfirmed.
- **[U]** the writer's recollection: not a reference; search before citing.

## 1. In-context imitation and retrieval-augmented robot policies

| Work | In context | Selected by | Set or single |
|---|---|---|---|
| ICRT, Instant Policy [V] | test-time demonstrations | the user [U] | n/a |
| VINN, DINOBot, REGENT [V] | nearest demonstrations or states | embedding similarity (REGENT: [U]) | single |
| RICL [V] | four states with images and action chunks | DINOv2 similarity, top camera | per-item top-4 |
| RA-VLA [V] | one segment by default | retriever trained toward behavioural (DTW) similarity | single |
| VICTR [V] | one chunk | closest estimated task progress | single |
| Behavior Retrieval, FlowRetrieval, STRAP [V] | training data, not context | latent, or DINOv2 with DTW, similarity | per-item |
| DataMIL, CUPID [V] | training data, not context | policy feedback (datamodels on an offline loss; influence on returns) | per-item scores |
| Li et al. 2026 [V] | five demonstrations, frozen RICL, LIBERO | policy feedback: rollout utility, 600 rollouts per task; also pool search | per-item and pools |

Li et al. report 66.4% success for the top-utility pool against 55.7% (most similar) and 55.5% (random);
Liu et al. 2026 find offline retrieval scores do not track RICL's success [V]. No [V] description mentions
complementary demonstrations; whether Li et al.'s pool search found interactions is unchecked.

Gaps: **SynthICL** is in no team file and was not searchable: no entry. Memory-augmented VLAs (MemoryVLA,
MemER, CronusVLA) are [U], recalled as keeping frames of the *current* episode, not retrieving other
demonstrations.

## 2. Benchmarks that need several memories

Only LIBERO is in the team's sources [V]; a panel note says it has no ground truth for which demonstration
is needed [N]. The rest is [U]: MemoryBench (SAM2Act), MIKASA-Robo, RoboCerebra and RoboMME are recalled as
testing memory *within* an episode, and LIBERO's long-horizon suite as longer task sequences without hidden
facts; none is recalled as requiring separately retrieved demonstrations to be combined. Nearest recalled
relatives: MIKASA-Robo tasks holding a shape and a colour together, and household benchmarks with objects in
closed containers. **Whether any 2025–2026 benchmark has the chain or joint-calibration structure is not
established**: the note's largest gap.

## 3. Retrieval for in-context learning when examples interact

- *Per-example.* Liu et al. (KATE) retrieve nearest neighbours; EPR scores each candidate alone (our single
  gain); UDR and LLM-R add list-wise losses and iteration; REPLUG and Atlas train the retriever on the
  reader's signal [P]. Atlas also has a leave-one-out objective [N].
- *Sets and sequences.* CEIL selects subsets with a determinantal point process [P], LM-scored [N]; Se2
  selects sequentially on conditional LM feedback [N].
- *Attribution.* Datamodels and ContextCite fit a linear surrogate in subset membership; at keep-probability
  1/2 its coefficients are Banzhaf values [P]. Chang & Jia and Nguyen & Wong score ICL examples from random
  prompts [N]. SCARLet (EMNLP 2025) trains a utility retriever from random-drop attribution, reportedly on
  HotpotQA [N]. Interaction indices (Faith-Shap, SHAP-IQ, SPEX) are [U].

Does anything already show single scoring failing where set scoring succeeds? No [V] or [P] text says so.
To check [U]: multi-hop QA (HotpotQA, MuSiQue), where the second-hop paragraph does not resemble the
question and step-wise retrievers (MDR, IRCoT) fetch it after the first; Ye et al.'s complementary
explanations. By algebra, two memories that lower the loss by c only together each get c/2 from the linear
fit and 0 from single gain.

## 4. Theory

Xie et al. model ICL as implicit Bayesian inference over a latent concept [P]; `L_ideal` is that
idealization, with the world as the latent. In the paper's bib, described from recollection [U]: Olsson
(induction heads: one-hop copying); Dziri, Nye (multi-step composition is fragile; written intermediate
steps help). In-context two-hop results are [U]: Guo et al. 2025 (small transformers stay at chance, then switch abruptly
to sequential lookup); Sanford, Hsu & Telgarsky 2024 (k hops need depth about log k). So whether
Qwen2.5-0.5B chains two memories must be measured. F2 emits its intermediate fact (`REACH <container>`)
before `OPEN`, like a scratchpad; F3 has none and should be harder (our inference).

## Positioning

TableWorld is a synthetic text-token testbed where complementary memories exist by construction (chain,
joint) beside an additive control, with exact needed sets and a closed-form ideal learner, so single gain,
random-subset utility, greedy selection and a best-subset oracle can be compared. It is VLA-flavoured in
vocabulary only: no images, continuous actions or rollouts, and tonight's learners are analytic. Close work
exists. Li et al. 2026 already show on a real VLA that utility beats similarity, and they search over
pools [V]. SCARLet already trains a utility retriever from random-drop attribution [N]; CEIL and Se2 already
select sets with model feedback [P, N]; multi-hop QA already has F2's chain in language [U]. We do not claim
that set-level selection is new, that real demonstrations are complements, or that results transfer to
robots. Spec caveat: `mech` is a permutation, so with the stow-demo in context, wrong-container open-demos
help by elimination (P(correct `OPEN`) = 1/3, 1/2, 1 with one, two, three): partial substitutes, not pure
distractors.

## From TableWorld to a real VLA

A memory is one demonstration episode or segment. The label is the policy's loss on the expert's actions:
token NLL for π0-FAST or OpenVLA, flow-matching loss with fixed noise for π0 or GR00T N1 [V].

- **F1 (sort).** LIBERO-style pick-and-place; bin per colour and grasp per shape are scene conventions;
  memories share one attribute with the query; loss over grasp and place chunks.
- **F2 (fetch).** Object in one of several closed containers; memories: a stow demonstration (where) and an
  open demonstration (how); loss over the whole trace, since scoring only the last step zeroes earlier-step
  memories [V], or rollout success.
- **F3 (press).** Camera shift and tool offset on a low-cost arm; memories: a look and a touch
  demonstration; loss on the contact chunk, or success within tolerance.

First check that the policy reads its context and that offline loss tracks closed-loop success [V].

## References

Every entry is **not opened** (URL opened: none) and none was found by search tonight, because search was
unavailable. They are listed only because the team's bib files record them as checked; title, authors and
venue are copied from those files, which hold the arXiv ids (none is retyped here). Bib key in backticks.

From `docs/vla_utility.bib` [V]:

1. `fu2024icrt` ICRT: In-Context Imitation Learning via Next-Token Prediction. Fu, Huang, Datta, Chen, Panitch, Liu, Li, Goldberg. ICRA 2025. Not opened.
2. `vosylius2025instant` Instant Policy: In-Context Imitation Learning via Graph Diffusion. Vosylius, Johns. ICLR 2025. Not opened.
3. `sridhar2025regent` REGENT: A Retrieval-Augmented Generalist Agent That Can Act In-Context in New Environments. Sridhar, Dutta, Jayaraman, Lee. ICLR 2025. Not opened.
4. `ricl` RICL: Adding In-Context Adaptability to Pre-Trained Vision-Language-Action Models. Sridhar, Dutta, Jayaraman, Lee. CoRL 2025. Not opened.
5. `raVLA` RA-VLA: Retrieval-Augmented VLA for Test-Time Adaptation. Jang, Jeon, Kim, Choi, Kim, Yu. ICML 2026. Not opened.
6. `macesanu2026victr` VICTR: Value-Informed In-Context Learning for Vision-Language-Action Models. Macesanu, Zhang, Patil, Sharma, Angers, Clark, Feng, Zhang. arXiv preprint, 2026. Not opened.
7. `pari2022vinn` The Surprising Effectiveness of Representation Learning for Visual Imitation (VINN). Pari, Shafiullah, Arunachalam, Pinto. RSS 2022. Not opened.
8. `dipalo2024dinobot` DINOBot: Robot Manipulation via Retrieval and Alignment with Vision Foundation Models. Di Palo, Johns. ICRA 2024. Not opened.
9. `du2023behavior` Behavior Retrieval: Few-Shot Imitation Learning by Querying Unlabeled Datasets. Du, Nair, Sadigh, Finn. RSS 2023. Not opened.
10. `lin2024flowretrieval` FlowRetrieval: Flow-Guided Data Retrieval for Few-Shot Imitation Learning. Lin, Cui, Xie, Hua, Sadigh. CoRL 2024. Not opened.
11. `strap` STRAP: Robot Sub-Trajectory Retrieval for Augmented Policy Learning. Memmel, Berg, Chen, Gupta, Francis. ICLR 2025. Not opened.
12. `dass2026datamil` DataMIL: Selecting Data for Robot Imitation Learning with Datamodels. Dass, Khaddaj, Engstrom, Madry, Ilyas, Martín-Martín. ICLR 2026. Not opened.
13. `agia2025cupid` CUPID: Curating Data your Robot Loves with Influence Functions. Agia, Sinha, Yang, Antonova, Pavone, Nishimura, Itkina, Bohg. CoRL 2025. Not opened.
14. `li2026similar` Similar Is Not Useful: Selecting In-Context Demonstrations by Closed-Loop Utility. Li, Zhao, Li, Chen, Chen, Xu. arXiv preprint, 2026. Not opened.
15. `liu2026when` When Does Retrieval Help? A Study of In-Context Adaptation in Vision-Language-Action Models. Liu, Köster, Zheng, Khajavi. arXiv preprint, 2026. Not opened.
16. `liu2023libero` LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. Liu, Zhu, Gao, Feng, Liu, Zhu, Stone. NeurIPS 2023, Datasets and Benchmarks. Not opened.
17. `kim2024openvla` OpenVLA: An Open-Source Vision-Language-Action Model. Kim, Pertsch, Karamcheti, et al. CoRL 2024. Not opened.
18. `black2024pi0` π0: A Vision-Language-Action Flow Model for General Robot Control. Black, Brown, Driess, et al. RSS 2025. Not opened.
19. `pertsch2025fast` FAST: Efficient Action Tokenization for Vision-Language-Action Models. Pertsch, Stachowicz, Ichter, Driess, Nair, Vuong, Mees, Finn, Levine. RSS 2025. Not opened.
20. `bjorck2025groot` GR00T N1: An Open Foundation Model for Generalist Humanoid Robots. NVIDIA, Bjorck, Castañeda, et al. arXiv preprint, 2025. Not opened.
21. `datamodels` Datamodels: Understanding Predictions with Data and Data with Predictions. Ilyas, Park, Engstrom, Leclerc, Madry. ICML 2022. Not opened.
22. `contextcite` ContextCite: Attributing Model Generation to Context. Cohen-Wang, Shah, Georgiev, Madry. NeurIPS 2024. Not opened.
23. `rubin2022` Learning To Retrieve Prompts for In-Context Learning (EPR). Rubin, Herzig, Berant. NAACL 2022. Not opened.
24. `shi2024replug` REPLUG: Retrieval-Augmented Black-Box Language Models. Shi, Min, Yasunaga, Seo, James, Lewis, Zettlemoyer, Yih. NAACL 2024. Not opened.
25. `wang2024llmr` Learning to Retrieve In-Context Examples for Large Language Models (LLM-R). Wang, Yang, Wei. EACL 2024. Not opened.

From `paper/references.bib` [P]:

26. `liu2022` What Makes Good In-Context Examples for GPT-3? (KATE). Liu, Shen, Zhang, Dolan, Carin, Chen. DeeLIO workshop 2022. Not opened.
27. `li2023udr` Unified Demonstration Retriever for In-Context Learning. Li, Lv, Yan, Lin, Zhu, Ni, Xie, Wang, Qiu. ACL 2023. Not opened.
28. `ye2023ceil` Compositional Exemplars for In-context Learning. Ye, Wu, Feng, Yu, Kong. ICML 2023. Not opened.
29. `izacard2023atlas` Atlas: Few-shot Learning with Retrieval Augmented Language Models. Izacard, Lewis, Lomeli, Hosseini, Petroni, Schick, Dwivedi-Yu, Joulin, Riedel, Grave. JMLR 2023. Not opened.
30. `hammer1992` Approximations of Pseudo-Boolean Functions; Applications to Game Theory. Hammer, Holzman. Zeitschrift für Operations Research, 1992. Not opened.
31. `wang2023banzhaf` Data Banzhaf: A Robust Data Valuation Framework for Machine Learning. Wang, Jia. AISTATS 2023. Not opened.
32. `xie2022` An Explanation of In-context Learning as Implicit Bayesian Inference. Xie, Raghunathan, Liang, Ma. ICLR 2022. Not opened.
33. `olsson2022` In-context Learning and Induction Heads. Olsson, Elhage, Nanda, et al. Transformer Circuits Thread, 2022. Not opened.
34. `dziri2023faith` Faith and Fate: Limits of Transformers on Compositionality. Dziri, Lu, Sclar, et al. NeurIPS 2023. Not opened.
35. `nye2021scratchpad` Show Your Work: Scratchpads for Intermediate Computation with Language Models. Nye, Andreassen, Gur-Ari, et al. arXiv preprint, 2021. Not opened.

## Leads to verify (not references; no ids on purpose)

Named in panel notes [N]: SCARLet (EMNLP 2025); Se2 (sequential example selection); Chang & Jia; Nguyen &
Wong; Atlas's leave-one-out objective; HotpotQA; MuSiQue; DemoShapley.

Recalled only [U], names and years possibly inexact: Ye et al., complementary explanations for in-context
learning (2023); MDR (multi-hop dense retrieval); IRCoT; Faith-Shap, SHAP-IQ, SPEX;
MemoryVLA, MemER, CronusVLA; SAM2Act with MemoryBench, MIKASA-Robo, RoboCerebra, RoboMME; Guo et al. on
two-hop reasoning in context (2025); Sanford, Hsu & Telgarsky on transformers and logarithmic depth (2024).

## Gaps at the deadline

1. No source was searched or opened tonight; every tag above is second-hand or recollection.
2. Section 2 has no checked source beyond LIBERO; its central question is unanswered.
3. SynthICL: nothing found. Work after the team's November bib entries: not surveyed.
4. Whether Li et al. or SCARLet already report complementary items: read both PDFs before claiming a delta.
5. Section 3's candidates for "single fails, set succeeds" are unverified.
