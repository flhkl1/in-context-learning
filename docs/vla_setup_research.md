# VLA replication: setup research (Dec 11, 2026)

Read-only web research for bead P0a/P0b (epic `vla-hdv`). Facts below come from the linked sources; estimates are marked.

## Policy and checkpoints
- Official RICL code: https://github.com/ricl-vla/ricl_openpi (Apache-2.0), **DROID only**, no LIBERO.
- Official checkpoint: `ricl-vla/pi0_fast_droid_ricl_checkpoint` (MIT, 9.95 GB, real-Franka DROID) — not usable on LIBERO as is.
- Li et al. (arXiv 2611.22295, App. S1) used step 10,000 of a **third-party** LIBERO port by HF user `ryanhoangt`, config `pi0_fast_libero_ricl`, 20 processed demos per task as the pool. Likely repo (inferred, not stated in the paper): `ryanhoangt/pi0_fast_libero_icl_priming_ckpt_10000_norm_image_key_fixed` (9.96 GB, **no licence, no model card**).
  - Context check in Li et al.: own-task pool vs other-task pool 26.2% vs 0.6% (held-out tasks), 87.9% vs 1.7% (primed tasks). No true no-context arm.
  - The three failed ports: LoRA step 9000 (1/40 both arms), LoRA step 4500 (0/40 matched), pre-priming step 14999 (4/40 both arms).
  - Processed pools: `ryanhoangt/ricl-libero-test-processed` (16.9 GB), `ryanhoangt/ricl-libero-training-processed` (28.5 GB), no licence.
- Other ports: https://github.com/project-SeRVe/ricl_openpi_libero (Apache-2.0, config + LIBERO eval script, no checkpoint); https://github.com/kugelblytz/ricl-libero-retrieval-audit (LIBERO-90 checkpoints `kugelblytz/pi0-fast-libero90-ricl-finetuned`, `...-normal-finetuned`; DINO retrieval 40.0% vs random context 26.0% on 25 held-out tasks; likely Liu et al. 2026).

## Software
- openpi (https://github.com/Physical-Intelligence/openpi): pi0-FAST is JAX-only; `jax[cuda12]==0.5.3`, flax 0.10.2, Python ≥ 3.11, uv. Inference > 8 GB GPU memory. JAX preallocates 75% by default. Gemma terms apply to weights.
- LIBERO client: Python 3.8, robosuite 1.4.1, mujoco 3.2.3 (openpi `examples/libero/requirements.txt`); `MUJOCO_GL=egl`, OSMesa fallback. Server/client split.
- Raw LIBERO HDF5 (`yifengzhu-hf/LIBERO-datasets`, CC-BY-4.0): ~94 GiB total; libero_10 12.8 GiB. Not needed if the processed pools are used.
- Episode step limits: spatial 220, object 280, goal 300, long 520 (+10 settle). Li et al.: 840 episodes in 3.4 h on one GPU (~15 s/episode).
- No public Colab notebook for openpi/RICL/LIBERO found.

## Risks
- Colab CUDA version vs `jax[cuda12]` (JAX moving to cuda13); Colab Python 3.12 vs openpi 3.11 / LIBERO 3.8 (use uv-managed interpreters).
- Third-party checkpoints and pools have no licence and could disappear.
- Normalisation statistics / image keys must match (Li et al. had to fix them).

## Estimates (not from sources)
- pi0-FAST ~2.9B params, ~6 GB bf16; teacher-forced NLL of an action chunk < 12 GB → fits an L4. ~0.2–0.5 s per NLL forward pass on an L4; 30–90 s per LIBERO episode.
- Disk ~40 GB (checkpoint 10 + test pools 17 + envs ~10).

## Plan (pending Jack's OK on third-party downloads)
1. uv env for openpi (SeRVe port for the LIBERO config), check `nvidia-smi` / CUDA.
2. Download the step-10000 checkpoint + test pools to the runtime disk.
3. Python 3.8 uv env for LIBERO, EGL.
4. Reproduce Li et al.'s matched vs mismatched pool check on 1–2 tasks, then add a no-context arm.
