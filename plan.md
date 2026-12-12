# Plan: final revision (Fri Dec 11 evening – Sat Dec 12 night)

Read this first. It replaces the Dec 4–7 plan (still in git history).

**Deadline:** Sat Dec 12, ~23:00. **Experiment cutoff: Sat 16:00.** Anything that has not finished by then is reported as not run. After that, only writing and checking.

The reviews (scores 4, 5, 5, 5, 4) agree the experiments are careful. The main complaint is scope: one synthetic testbed, one model family, and a 23-point headline gain whose size depends on how many relevant-but-unneeded memories the pools contain. This revision answers that with two experiments and with a narrower claim.

## Experiments

1. **Controlled test of relevant-but-unneeded memories (Jack, M5, tonight, ~5 h).** Same test queries; pools rebuilt with 0, 1, 2, 3, 4 relevant-but-unneeded memories; the existing trained retrievers, no new labels. This turns Fig. 4b from a correlation into an experiment.
2. **A learner from another model family (running on Jack's Colab Pro since Fri 20:00, L4, SmolLM2-1.7B).** Yuan: no action needed; the instructions below are kept in case the run has to be restarted on another account.
3. **Duplicate-aware needed baseline (Jack, M5, after 1, <1 h).** The needed label splits credit between memories that show the same parameter (R4's point that the uniform needed label is an unfair comparison).

**Not run; go to Limitations / Future work, one sentence each on how to test them:** complementary memories, LIBERO / a retrieval-augmented VLA, a natural-language in-context-learning benchmark, sequential retrieval.

## Non-Qwen learner (fallback instructions)

Same pipeline as learners 1–3, with SmolLM2 (Llama architecture, not gated, no access request needed) in place of Qwen2.5-0.5B. `paper/colab_seed.sh` now takes `MODEL` and `NAME`.
- **Use an A100 or L4 runtime** if Colab offers one: run `SmolLM2-1.7B`. A 0.5B learner took ~10 h on a T4, so a 1.7B one will not finish on a T4 in time. **If only a T4 is offered, use `SmolLM2-360M` instead** (set `MODEL=HuggingFaceTB/SmolLM2-360M NAME=smollm2_360m`).
```
from google.colab import drive; drive.mount('/content/drive')
!cd /content && git clone -q -b paper-first-draft https://github.com/flhkl1/in-context-learning.git icl && cd icl && pip install -q -e .
!cd /content/icl && MODEL=HuggingFaceTB/SmolLM2-1.7B NAME=smollm2_1.7b BS=8 setsid nohup bash paper/colab_seed.sh 0 /content/drive/MyDrive/icl-retrieval-draft > /content/drive/MyDrive/icl-retrieval-draft/log_smollm2.txt 2>&1 &
```
Keep one cell printing `tail -2` of the log every few minutes. Rerunning the last line resumes after a disconnect.
- **Send Jack the gate line as soon as it prints** (`gate: none ..., oracle@k=n ...`). If the learner fails the gate, the script stops: tell Jack right away; do not lower the thresholds. A failed gate is itself a result (this model does not learn to read memories), and goes in the paper as such.
- The script writes `results_smollm2_1.7b_kn.tgz` to the Drive folder after the primary k=|N| test, before k=3,5 and k=1,2,4. **Push the k=|N| results as soon as they exist**, on branch `v2-smollm2`, into `experiments/2026-12-11_smollm2/` (gzip each `per_query.jsonl`), and the later k files if they land in time.
- **Cutoff: Sat 16:00.** Whatever has finished then goes in the paper; the rest is reported as not run.

## Writing (everyone, in `paper/v2/main.tex`)

**Status (Fri night):** Claude drafted every item below in `paper/v2/main.tex` (one commit per change; see
`git log`). An independent read of the draft found two factual errors and several overclaims, which are
fixed. What is left for people: check your sections below against the draft, write the generative-AI
disclosure and the self-review checklist (appendix placeholders), and add the SmolLM2 result once it lands.
Same split as V2. Each person reviews and edits only their own sections.

- **Jack: abstract, introduction, results, final edit.**
  - Lead with the gain over the needed-trained retriever. State that the gap over relevance depends on how the pools were built, and add the new controlled experiment and the non-Qwen learner.
  - Cut the abstract to 3–4 numbers, and thin out the numbers in Section 5.
  - Put the VLA motivation in the first paragraph of the introduction.
- **Arda: method, discussion, appendix.**
  - Before Eqs. 3–4, give one paragraph of intuition for Harsanyi dividends and semivalues, with a small example.
  - Move utility estimation from Appendix I into Section 4, and define the relevance and needed target distributions in Eq. 5.
  - Limit the discussion's conclusion to the tested setting. Fold the economics framing into Section 4 or cut it.
  - Table 8: add weight decay and gradient clipping, with a reason for each value.
- **Manni: reproducibility, VLA appendix, figures.**
  - Update the README to the current pipeline, and document how to generate `data/visible_steps/test.jsonl`.
  - Fix `label_analysis.py`, which fails because a labels file is missing.
  - Shorten the VLA appendix and mark it as speculative.
  - Enlarge the axis and legend text in Figs. 2–3, and explain the log axes in the Fig. 2 caption.

## Timeline

- **Fri 20:00:** Jack launches experiment 1, Yuan launches the learner. Everyone starts writing.
- **Sat ~01:00:** experiment 1 results are in the paper; Jack runs experiment 3.
- **Sat morning:** Yuan reports the gate result. Second drafts of all sections.
- **Sat 16:00:** experiment cutoff. Yuan pushes whatever has finished.
- **Sat 16:00–21:00:** Jack merges and adds the last results. Arda checks every number against `paper/results/*.json` and `experiments/`.
- **Sat 21:00–23:00:** a clarity read by someone who didn't write the section, then submit.
