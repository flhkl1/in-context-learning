# TableWorld: related work and positioning

Draft, 2026-12-07, for `TABLEWORLD_SPEC.md` (spec v1); web check added the same evening.

## Verification status (read first)

The draft had no web access. A later pass (2026-12-07, 19:05 to 19:19 PST) ran 39 searches and opened 29
pages. Marks under References:

- **Opened**: fetched through a tool that returns a model's answer about the page, not its raw text (long
  pages: first 100,000 characters). Title and authors compared with the entry; nothing read line by line.
- **Found by search**: a result carried the title at the linked URL; authors unchecked.
- **Not found**: no result with that title; the paper may still exist.

Checked: the closest prior work, seven robot memory benchmarks, four memory VLAs, every lead, 34 of 35
references. Not checked: task lists of RMBench, MIKASA-Robo-VLA and RoboMME-Interference; the multi-hop QA
papers; anything tagged [V], [P], [N] or [U] without [W].

Tags: **[W]** web, tonight. **[V]** `docs/vla_utility.bib`, `.tex`. **[P]** `paper/references.bib`,
`paper/v2/main.tex`. **[N]** panel notes, unconfirmed. **[U]** recollection.

## 1. In-context imitation and retrieval-augmented robot policies

| Work | In context | Selected by | Set or single |
|---|---|---|---|
| ICRT, Instant Policy [V] | test-time demonstrations | the user [U] | n/a |
| VINN, DINOBot, REGENT [V] | nearest demonstrations or states | embedding similarity (REGENT: [U]) | single |
| RICL [V] | four states with images and action chunks | DINOv2 similarity, top camera | per-item top-4 |
| RA-VLA [V] | one segment by default | retriever trained toward behavioural (DTW) similarity | single |
| VICTR [V, W] | one chunk | closest estimated task progress | single |
| Behavior Retrieval, FlowRetrieval, STRAP [V] | training data | latent, or DINOv2 with DTW, similarity | per-item |
| DataMIL, CUPID [V] | training data | policy feedback (datamodels; influence) | per-item scores |
| Li et al. 2026 [W] | five of 20 demonstrations; frozen RICL port; LIBERO | ridge fit of rollout success on membership in 60 random pools; also best-of-ten pool search | per-item scores fitted from pools; pools |

Li et al. report 66.4% for the top-utility pool against 55.7% (most similar) and 55.5% (random) over 19
tasks, at 600 rollouts per task. Their utility model is linear in pool membership; the text read has no
interaction term, no test for complementary demonstrations, and no case where per-item scoring fails and
pool scoring succeeds [W]. Liu et al. 2026 report that standard retrieval-quality diagnostics do not reliably
reflect RICL's downstream performance [W].

Memory VLAs [W]: MemER keeps keyframes of the current episode; MAP-VLA retrieves one stage prompt per step;
HiMEM pools several retrieved past-demonstration records into one action prior, by similarity. MemoryVLA's
abstract does not say whose frames it stores. CronusVLA: found, not opened. SynthICL: not found.

## 2. Benchmarks that need several memories

Read [W]: MemoryBench (in SAM2Act; three tasks), MIKASA-Robo (32), RoboMME (16), RoboMemArena (26); abstract
pages only for RMBench (9), MIKASA-Robo-VLA (90) and RoboMME-Interference. The first six test memory of
earlier observations in the *same* episode. RoboMME-Interference is cross-episode: each query's history holds
its one relevant prior demonstration among unrelated sessions. That is retrieval among distractors with a
needed set of size one.

**No benchmark was found with the chain or the joint-calibration structure**, and none asks for separately
retrieved demonstrations to be combined. Nearest relatives rest on one remembered fact: MemoryBench's
`reopen_drawer` (which drawer); RoboMemArena's drawer and microwave tasks (which drawer already holds an
object); MIKASA-Robo's ShellGame and RememberShapeAndColor (two attributes of one cube, seen at once).

Limits: "nothing close in seven benchmarks", not "nothing exists"; RoboCerebra and household benchmarks were
not read. LIBERO [V] has no ground truth for which demonstration is needed [N].

## 3. Retrieval for in-context learning when examples interact

- *Per-example.* KATE retrieves nearest neighbours; EPR scores each candidate alone (our single gain); UDR
  and LLM-R add list-wise losses and iteration; REPLUG and Atlas train the retriever on the reader's signal
  [P]. Atlas's leave-one-out objective: [N].
- *Sets and sequences* [W]. CEIL scores whole candidate subsets with the frozen LM and trains a
  determinantal-point-process kernel contrastively on those scores. Se2 scores each candidate given the
  examples already chosen, with beam search. Ye et al. 2023 build exemplar sets that each show one part of
  the reasoning and find a mixture does best (LetCat: 16.0 and 49.5 alone, 56.5 mixed).
- *Attribution.* Datamodels and ContextCite fit a linear surrogate in subset membership; at keep-probability
  1/2 its coefficients are Banzhaf values [P]. Chang & Jia score an example by the average accuracy of random
  prompts containing it; DemoShapley averages marginal contributions over permutations [W]. SCARLet (EMNLP
  2025) randomly keeps or drops passages of a shared context, fits a ridge surrogate, and gives each passage
  one score; its authors say this captures "synergy between passages"; HotpotQA is a training set [W].
  Nguyen & Wong, Faith-Shap, SHAP-IQ, SPEX: found, not opened.

Does anything already show single scoring failing where set scoring succeeds? Partly [W]. CEIL reports
aggregate gains over per-example EPR (for example +6.4 on SMCalFlow), though training and inference change
together; Ye et al. show mixed sets beating single-kind sets, but single-kind exemplars still help alone.
No opened source has a constructed case of strict complements: Li et al. and SCARLet never score items
alone, and Se2 has no ablation against independent scoring. Multi-hop QA (HotpotQA, MuSiQue, IRCoT, MDR:
found, not opened) is the likeliest remaining place [U]. By algebra, two memories that lower the loss by c
only together each get c/2 from the linear fit and 0 from single gain.

## 4. Theory

Xie et al. model ICL as implicit Bayesian inference over a latent concept [P]; `L_ideal` is that
idealization, with the world as the latent. Recalled [U]: induction heads copy one hop (Olsson); multi-step
composition is fragile and written intermediate steps help (Dziri, Nye). Guo et al. 2025 [W]: a three-layer
transformer trained on two-hop tasks guesses at random, then switches abruptly to a sequential lookup;
pretrained LLMs often guess when distractors are present. Sanford, Hsu & Telgarsky's "k hops need depth
about log k" stays [U]: neither abstract page opened states it. So whether Qwen2.5-0.5B chains two memories
must be measured. F2 emits its intermediate fact (`REACH <container>`) before `OPEN`, like a scratchpad; F3
has none and should be harder (our inference).

## Positioning

TableWorld is a synthetic text-token testbed where complementary memories exist by construction (chain,
joint) beside an additive control, with exact needed sets and a closed-form ideal learner, so single gain,
random-subset utility, greedy selection and a best-subset oracle can be compared. It is VLA-flavoured in
vocabulary only: no images, continuous actions or rollouts, and tonight's learners are analytic.

Close work exists, and the check narrows the claim [W]:

- Li et al. 2026 already show on a real VLA that utility beats similarity, using a linear fit on random
  pools and a direct pool search: our random-subset utility, with rollouts. They do not test whether
  demonstrations interact.
- SCARLet already trains a utility retriever from the same kind of random-drop linear attribution and names
  passage synergy as a motivation.
- Ye et al. already show, in a controlled experiment, that mixed exemplar sets beat single-kind sets in
  language ICL; CEIL already trains on whole-subset LM scores and beats per-example EPR in aggregate; Se2
  already scores candidates given those chosen.
- Multi-hop QA already has F2's chain in language [U].
- No robot memory benchmark found has F2's or F3's structure.

We do not claim that set-level selection, utility from random subsets, or complementary demonstrations are
new, that real robot demonstrations are complements, or that results transfer to robots. What the opened
sources lack is a controlled comparison, with known needed sets, in which scoring items alone gets no signal
by construction while subset scoring does: strict complements, whereas Ye et al.'s single-kind exemplars
still help alone. That is the claim, and it is a narrow one.

Spec caveat: `mech` is a permutation, so with the stow-demo in context, wrong-container open-demos help by
elimination (P(correct `OPEN`) = 1/3, 1/2, 1 with one, two, three): partial substitutes, not pure
distractors.

## From TableWorld to a real VLA

A memory is one demonstration episode or segment; the label is the policy's loss on the expert's actions
(token NLL for π0-FAST or OpenVLA; flow-matching loss with fixed noise for π0 or GR00T N1) [V]. F1 (sort):
pick-and-place with scene conventions for bin and grasp. F2 (fetch): object in a closed container, with a
stow demonstration (where) and an open demonstration (how); score the whole trace, since scoring only the
last step zeroes earlier-step memories [V]. F3 (press): camera shift and tool offset, with a look and a
touch demonstration. First check that the policy reads its context and that offline loss tracks closed-loop
success [V]; Li et al. report three other checkpoints failing their context-necessity check [W].

## References

Marks are defined in the verification notice. Title, authors and venue of entries 1 to 35 are copied from the
team's bib files; arXiv ids appear only inside links returned by tonight's searches. Bib key in backticks.

From `docs/vla_utility.bib` [V]:

1. `fu2024icrt` ICRT: In-Context Imitation Learning via Next-Token Prediction. Fu, Huang, Datta, Chen, Panitch, Liu, Li, Goldberg. ICRA 2025. Found by search (title without the "ICRT:" prefix; venue not seen): https://arxiv.org/pdf/2408.15980
2. `vosylius2025instant` Instant Policy: In-Context Imitation Learning via Graph Diffusion. Vosylius, Johns. ICLR 2025. Found by search (ICLR 2025 poster page): https://iclr.cc/virtual/2025/poster/28628
3. `sridhar2025regent` REGENT: A Retrieval-Augmented Generalist Agent That Can Act In-Context in New Environments. Sridhar, Dutta, Jayaraman, Lee. ICLR 2025. Found by search (ICLR 2025 poster page): https://iclr.cc/virtual/2025/poster/29847
4. `ricl` RICL: Adding In-Context Adaptability to Pre-Trained Vision-Language-Action Models. Sridhar, Dutta, Jayaraman, Lee. CoRL 2025. Opened (title, authors, venue match; retrieval details not on this page): https://proceedings.mlr.press/v305/sridhar25a.html
5. `raVLA` RA-VLA: Retrieval-Augmented VLA for Test-Time Adaptation. Jang, Jeon, Kim, Choi, Kim, Yu. ICML 2026. Opened (title, authors, venue match; segment and DTW details not on this page): https://icml.cc/virtual/2026/poster/60980
6. `macesanu2026victr` VICTR: Value-Informed In-Context Learning for Vision-Language-Action Models. Macesanu, Zhang, Patil, Sharma, Angers, Clark, Feng, Zhang. arXiv preprint, 2026. Opened (title, authors match; no date on the page): https://arxiv.org/pdf/2611.08698
7. `pari2022vinn` The Surprising Effectiveness of Representation Learning for Visual Imitation (VINN). Pari, Shafiullah, Arunachalam, Pinto. RSS 2022. Found by search (title truncated in the result; venue not seen): https://arxiv.org/abs/2112.01511
8. `dipalo2024dinobot` DINOBot: Robot Manipulation via Retrieval and Alignment with Vision Foundation Models. Di Palo, Johns. ICRA 2024. Found by search (venue not seen): https://arxiv.org/pdf/2402.13181
9. `du2023behavior` Behavior Retrieval: Few-Shot Imitation Learning by Querying Unlabeled Datasets. Du, Nair, Sadigh, Finn. RSS 2023. Found by search (venue not seen): https://arxiv.org/pdf/2304.08742
10. `lin2024flowretrieval` FlowRetrieval: Flow-Guided Data Retrieval for Few-Shot Imitation Learning. Lin, Cui, Xie, Hua, Sadigh. CoRL 2024. Found by search (PMLR volume 270 page): https://proceedings.mlr.press/v270/lin25a.html
11. `strap` STRAP: Robot Sub-Trajectory Retrieval for Augmented Policy Learning. Memmel, Berg, Chen, Gupta, Francis. ICLR 2025. Found by search (ICLR 2025 poster page): https://iclr.cc/virtual/2025/poster/31008
12. `dass2026datamil` DataMIL: Selecting Data for Robot Imitation Learning with Datamodels. Dass, Khaddaj, Engstrom, Madry, Ilyas, Martín-Martín. ICLR 2026. Found by search (ICLR 2026 poster page): https://iclr.cc/virtual/2026/poster/10011019
13. `agia2025cupid` CUPID: Curating Data your Robot Loves with Influence Functions. Agia, Sinha, Yang, Antonova, Pavone, Nishimura, Itkina, Bohg. CoRL 2025. Found by search (venue not seen): https://arxiv.org/pdf/2506.19121
14. `li2026similar` Similar Is Not Useful: Selecting In-Context Demonstrations by Closed-Loop Utility. Li, Zhao, Li, Chen, Chen, Xu. arXiv preprint, 2026. Opened (title, authors match; no date or venue on the page): https://arxiv.org/pdf/2611.22295
15. `liu2026when` When Does Retrieval Help? A Study of In-Context Adaptation in Vision-Language-Action Models. Liu, Köster, Zheng, Khajavi. NeurIPS 2026 workshop poster (the bib says arXiv preprint; an arXiv copy was also found). Opened (title, authors match): https://neurips.cc/virtual/2026/161951 ; https://arxiv.org/pdf/2610.05492
16. `liu2023libero` LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. Liu, Zhu, Gao, Feng, Liu, Zhu, Stone. NeurIPS 2023, Datasets and Benchmarks. Found by search (NeurIPS 2023 poster page; track not seen): https://neurips.cc/virtual/2023/poster/73415
17. `kim2024openvla` OpenVLA: An Open-Source Vision-Language-Action Model. Kim, Pertsch, Karamcheti, et al. CoRL 2024. Found by search (venue not seen): https://arxiv.org/pdf/2406.09246
18. `black2024pi0` π0: A Vision-Language-Action Flow Model for General Robot Control. Black, Brown, Driess, et al. RSS 2025. Found by search (venue not seen): https://arxiv.org/pdf/2410.24164
19. `pertsch2025fast` FAST: Efficient Action Tokenization for Vision-Language-Action Models. Pertsch, Stachowicz, Ichter, Driess, Nair, Vuong, Mees, Finn, Levine. RSS 2025. Found by search (venue not seen): https://arxiv.org/pdf/2501.09747
20. `bjorck2025groot` GR00T N1: An Open Foundation Model for Generalist Humanoid Robots. NVIDIA, Bjorck, Castañeda, et al. arXiv preprint, 2025. Found by search: https://arxiv.org/abs/2503.14734
21. `datamodels` Datamodels: Understanding Predictions with Data and Data with Predictions. Ilyas, Park, Engstrom, Leclerc, Madry. ICML 2022. Found by search (PMLR volume 162 page; an ICML 2022 page has the same title): https://proceedings.mlr.press/v162/ilyas22a.html
22. `contextcite` ContextCite: Attributing Model Generation to Context. Cohen-Wang, Shah, Georgiev, Madry. NeurIPS 2024. Found by search (venue not seen): https://arxiv.org/pdf/2409.00729
23. `rubin2022` Learning To Retrieve Prompts for In-Context Learning (EPR). Rubin, Herzig, Berant. NAACL 2022. Found by search (venue not seen): https://arxiv.org/pdf/2112.08633
24. `shi2024replug` REPLUG: Retrieval-Augmented Black-Box Language Models. Shi, Min, Yasunaga, Seo, James, Lewis, Zettlemoyer, Yih. NAACL 2024. Found by search (venue not seen): https://arxiv.org/pdf/2301.12652
25. `wang2024llmr` Learning to Retrieve In-Context Examples for Large Language Models (LLM-R). Wang, Yang, Wei. EACL 2024. Found by search (venue not seen): https://arxiv.org/pdf/2307.07164

From `paper/references.bib` [P]:

26. `liu2022` What Makes Good In-Context Examples for GPT-3? (KATE). Liu, Shen, Zhang, Dolan, Carin, Chen. DeeLIO workshop 2022. Found by search (venue not seen): https://arxiv.org/pdf/2101.06804
27. `li2023udr` Unified Demonstration Retriever for In-Context Learning. Li, Lv, Yan, Lin, Zhu, Ni, Xie, Wang, Qiu. ACL 2023. Found by search (venue not seen): https://arxiv.org/pdf/2305.04320
28. `ye2023ceil` Compositional Exemplars for In-context Learning. Ye, Wu, Feng, Yu, Kong. ICML 2023. Opened (arXiv abstract and full-text HTML; title, authors match); an ICML 2023 poster page with the same title was found by search: https://arxiv.org/abs/2302.05698v3 ; https://arxiv.org/html/2302.05698v3 ; https://icml.cc/virtual/2023/poster/24017
29. `izacard2023atlas` Atlas: Few-shot Learning with Retrieval Augmented Language Models. Izacard, Lewis, Lomeli, Hosseini, Petroni, Schick, Dwivedi-Yu, Joulin, Riedel, Grave. JMLR 2023. Found by search (JMLR volume 24 page): https://JMLR.org/papers/v24/23-0037.html
30. `hammer1992` Approximations of Pseudo-Boolean Functions; Applications to Game Theory. Hammer, Holzman. Zeitschrift für Operations Research, 1992. Not found (two queries).
31. `wang2023banzhaf` Data Banzhaf: A Robust Data Valuation Framework for Machine Learning. Wang, Jia. AISTATS 2023. Found by search (AISTATS not seen): https://arxiv.org/pdf/2205.15466
32. `xie2022` An Explanation of In-context Learning as Implicit Bayesian Inference. Xie, Raghunathan, Liang, Ma. ICLR 2022. Found by search (ICLR 2022 poster page): https://iclr.cc/virtual/2022/poster/6893
33. `olsson2022` In-context Learning and Induction Heads. Olsson, Elhage, Nanda, et al. Transformer Circuits Thread, 2022. Found by search (the link's path carries the title; the result itself is headed with the thread's name): https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
34. `dziri2023faith` Faith and Fate: Limits of Transformers on Compositionality. Dziri, Lu, Sclar, et al. NeurIPS 2023. Found by search (NeurIPS 2023 proceedings page): https://proceedings.neurips.cc/paper_files/paper/2023/hash/deb3c28192f979302c157cb653c15e90-Abstract.html
35. `nye2021scratchpad` Show Your Work: Scratchpads for Intermediate Computation with Language Models. Nye, Andreassen, Gur-Ari, et al. arXiv preprint, 2021. Found by search: https://arxiv.org/abs/2112.00114v1

Moved from the leads list, or first found, tonight (in no team bib file yet; authors are given only where a page was opened):

36. Training a Utility-based Retriever Through Shared Context Attribution for Retrieval-Augmented Language Models (SCARLet). Xu, Gao, Yu, Xue, Bi, Shen, Cheng. EMNLP 2025, pages 629 to 648. Opened (anthology page and arXiv HTML): https://aclanthology.org/2025.emnlp-main.33/ ; https://arxiv.org/html/2504.00573v2
37. Se2: Sequential Example Selection for In-Context Learning. Liu, Liu, Huang, Zhan, Sun, Deng, Wei, Zhang. arXiv, 2024 (an ACL 2024 Findings anthology link was returned, not opened). Opened (arXiv abstract and full-text HTML): https://arxiv.org/abs/2402.13874v2 ; https://arxiv.org/html/2402.13874v1
38. Complementary Explanations for Effective In-Context Learning. Ye, Iyer, Celikyilmaz, Stoyanov, Durrett, Pasunuru. arXiv, 2022 (an ACL 2023 Findings anthology link was returned, not opened). Opened (arXiv abstract and ar5iv full text): https://arxiv.org/abs/2211.13892v2 ; https://ar5iv.labs.arxiv.org/html/2211.13892
39. Data Curation Alone Can Stabilize In-context Learning. Chang, Jia. Venue not on the page. Opened (arXiv PDF): https://arxiv.org/pdf/2212.10378
40. In-context Example Selection with Influences (the panel's "Nguyen & Wong"). Found by search (authors not checked): https://arxiv.org/abs/2302.11042v2
41. DemoShapley: Valuation of Demonstrations for In-Context Learning. Xie, Luo, Stern, Du, Lu. arXiv. Opened: https://arxiv.org/html/2410.07523v2
42. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. Found by search: https://arxiv.org/pdf/1809.09600
43. MuSiQue: Multihop Questions via Single-hop Question Composition. Found by search: https://arxiv.org/abs/2108.00573
44. Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions (IRCoT). Found by search (ACL 2023 anthology link also returned): https://arxiv.org/pdf/2212.10509
45. Faith-Shap: The Faithful Shapley Interaction Index. Found by search: https://arxiv.org/pdf/2203.00870v3.pdf
46. SHAP-IQ: Unified Approximation of any-order Shapley Interactions. Found by search: https://arxiv.org/pdf/2303.01179
47. SPEX: Scaling Feature Interaction Explanations for LLMs. Found by search (ICLR 2025 virtual site): https://iclr.cc/virtual/2025/33337
48. MemoryVLA: Perceptual-Cognitive Memory in Vision-Language-Action Models for Robotic Manipulation. Shi, Xie, Liu, Sun, Liu, Wang, Zhou, Fan, Zhang, Huang. arXiv, 2025 (an ICLR 2026 poster page was returned, not opened). Opened (arXiv abstract): https://arxiv.org/abs/2508.19236
49. MemER: Scaling Up Memory for Robot Control via Experience Retrieval. Sridhar, Pan, Sharma, Finn. arXiv (no date on the page). Opened: https://arxiv.org/html/2510.20328v1
50. CronusVLA: Towards Efficient and Robust Manipulation (title as shown in the result, possibly truncated). Found by search: https://arxiv.org/html/2506.19816v2
51. SAM2Act: Integrating Visual Foundation Model with A Memory Architecture for Robotic Manipulation (introduces MemoryBench). Fang, Grotz, Pumacay, Wang, Fox, Krishna, Duan. arXiv, 2025 (an ICML 2025 poster page was returned, not opened). Opened: https://arxiv.org/html/2501.18564v4
52. Memory, Benchmark & Robots: A Benchmark for Solving Complex Tasks with Reinforcement Learning (MIKASA-Robo). Cherepanov, Kachaev, Kovalev, Panov. arXiv, 2025 (an ICLR 2026 poster page was returned, not opened). Opened: https://arxiv.org/html/2502.10550v2
53. MIKASA-Robo-VLA: Benchmarking Memory in VLA Models for Long-Horizon Manipulation. Cherepanov, Kachaev, Panov, Kovalev. NeurIPS 2026 workshop poster. Opened (abstract page only): https://neurips.cc/virtual/2026/162916
54. RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies. Dai, Fu, Lee, Liu, Zhang, Yang, Finn, Fazeli, Chai. arXiv, 2026 (an ICML 2026 poster page was returned, not opened). Opened: https://arxiv.org/html/2603.04639
55. RoboMemArena: A Comprehensive and Challenging Robotic Memory Benchmark. Lei, Song, et al. arXiv, May 2026. Opened: https://arxiv.org/pdf/2605.10921
56. RMBench: Memory-Dependent Robotic Manipulation Benchmark with Insights into Policy Design. Chen, Wang, Li, et al. arXiv, March 2026. Opened (abstract page only): https://arxiv.org/abs/2603.01229
57. RoboCerebra: A Large-scale Benchmark for Long-horizon Robotic Manipulation Evaluation. Found by search (NeurIPS 2025 poster page): https://nips.cc/virtual/2025/poster/121871
58. How Do LLMs Perform Two-Hop Reasoning in Context? Guo, Zhu, Zhang, Jiao, Mei, Jordan, Russell. arXiv, February 2025. Opened (arXiv abstract): https://arxiv.org/abs/2502.13913
59. Transformers, parallel computation, and logarithmic depth. Sanford, Hsu, Telgarsky. ICML 2024. Opened (PMLR volume 235 page and arXiv abstract): https://proceedings.mlr.press/v235/sanford24a.html ; https://arxiv.org/abs/2402.09268v1
60. Answering Complex Open-Domain Questions with Multi-Hop Dense Retrieval (MDR). Found by search (ICLR 2021 poster page): https://iclr.cc/virtual/2021/poster/2806
61. RoboMME-Interference: Benchmarking Robot Memory Under Interference. Rathi. NeurIPS 2026 workshop poster. Opened (abstract page only): https://neurips.cc/virtual/2026/loc/atlanta/165631
62. MAP-VLA: Memory-Augmented Prompting for Vision-Language-Action Model in Robotic Manipulation. Li, Guo, Wu, Wang, Deng, Weng, Tan, Wang. arXiv (no date on the page). Opened: https://arxiv.org/pdf/2511.09516
63. HiMEM: Hippocampus-Inspired Memory Consolidation, Pruning, and Composition for Vision-Language-Action Models in 3D Scenes. Zhao, Hu, Ye, Hu, Zhai, Cui, Ren. arXiv (no date on the page). Opened: https://arxiv.org/pdf/2611.09355

## Leads still open (not references)

- SynthICL: not found.
- Atlas's leave-one-out objective [N]: not checked; the Atlas paper was found but not opened.

## Gaps at the deadline

1. "Opened" means read through a summarizing fetch tool; before any of this is cited in the paper, the PDFs
   of Li et al. and SCARLet should be read directly.
2. CEIL, Se2 and Ye et al. were opened in full, but only through the fetch tool's answers; CEIL's gains over
   EPR and Ye et al.'s Section 4.1 numbers should be read in the papers before they are quoted.
3. Section 2: the task lists of RMBench, MIKASA-Robo-VLA and RoboMME-Interference, RoboCerebra, and
   household benchmarks were not read.
4. Multi-hop QA retrievers (MDR, IRCoT) were not read; the claim that they already contain F2's chain is [U].
5. Hammer & Holzman (entry 30) and SynthICL were not found; author lists of "Found by search" entries
   are unchecked.
