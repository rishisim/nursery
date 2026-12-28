# Bookmark: H-Net (Dynamic Chunking for End-to-End Hierarchical Sequence Modeling)

**Status:** Deferred / bookmarked for Phase 3+ (do not integrate during Phase 2 Steps U1–U6).
**Date reviewed:** 2026-11-23
**Related Nursery docs:** [Phase 2 Context](../unified/CONTEXT.md) · [planning.md](../planning.md)

## Sources

- Paper: [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling (arXiv:2507.07955v2)](https://arxiv.org/html/2507.07955v2) — Sukjun Hwang, Brandon Wang, Albert Gu (2025)
- Scaling & vision preview: [From Tokens to Bytes I: Scaling Hierarchical Networks](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1) — Cartesia Research (Oct 2026)
- Loss-to-loss & pretokenization analysis: [From Tokens to Bytes II: Learning from Raw Data](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2) — Cartesia Research (Oct 2026)

## Architecture Summary

H-Net is a recursive autoregressive U-Net that replaces static tokenization with end-to-end **Dynamic Chunking (DC)**:

- **Outer encoder/decoder (`Mamba-2`)**: Processes raw fine-grained inputs (bytes, DNA nucleotides) in linear time and compresses local context. Pure Transformer outer layers perform poorly in ablations.
- **Chunking layer**: A routing module computes cosine similarity between adjacent projected encoder states ($q_t, k_{t-1}$) to predict boundary probabilities $p_t \in [0, 1]$, retaining boundary positions ($b_t = \mathbb{1}_{p_t \ge 0.5}$) for the inner backbone.
- **Inner main network**: Standard Transformer (or hybrid) running on the compressed chunks (~4.5–8 bytes/chunk across 1–2 stages), concentrating ~85% of parameters where sequences are short.
- **Dechunking & ratio loss**: An exponential moving average (EMA) smoothing module + Straight-Through Estimator (STE) upsampler enables differentiable training through discrete boundaries, regularized by an MoE-style ratio loss targeting a compression factor $N$ (plus RMSNorm balance and higher outer-stage learning rates).

### Key Empirical Results

- **1-stage byte H-Net vs. BPE Transformer**: Matches BPE compression efficiency (1.28× compute multiplier on validation BPB) while recovering pure byte-level downstream transfer (1.61× loss-to-loss multiplier vs. BPE), compounding to **2.06×** on OLMES, **2–5×** on code and out-of-distribution programming languages, and **6–7×** on DNA ([Part I](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1), [Part II](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2)).
- **2-stage H-Net at scale**: A 3.67B-parameter 2-stage byte H-Net (~7.6× compression) reaches SmolLM3-3B's 11T-token average benchmark score in ~1T tokens (>10× compute and data efficiency) ([Part I](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)).
- **Vision (preview only)**: Cartesia previews an unreleased, non-causal multi-dimensional H-Net inside a pixel-space flow-matching diffusion model (JiT) that dynamically reallocates compute spatially, across denoising steps, and across samples—grouping even non-contiguous background regions without supervision ([Part I](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)).

## Why It Is Deferred for Phase 2 (`U1–U6`)

1. **Data scale mismatch on text**: Byte-level H-Net starts worse than BPE and crosses over only after **30B–100B bytes** ([arXiv:2507.07955v2](https://arxiv.org/html/2507.07955v2)); DNA chunking emerges late across 274B nucleotides ([Part I](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)). Nursery trains from scratch on **63–630 clips** with short utterances (`max_words=16` in [language.py](../../nursery/unified/language.py)) and a small closed vocabulary.
2. **No BPE bottleneck**: Nursery uses whole-word IDs (`nn.Embedding(vocab_size + 2, 256)`), so BPE regex pretokenization and prompt-boundary errors do not apply.
3. **Conflicts with Per-Word Unified Soft-MIL**: [model.py](../../nursery/unified/model.py) binds each content word independently to `(Static Vision+Gaze, Temporal Video, Body)` to log the **3D Sensory Routing Simplex**. Merging multi-word spans into variable latent chunks breaks that 1-to-1 word-to-modality interpretability.
4. **Fairness contract & overhead**: [planning.md](../planning.md) locks an identical 2-layer, 4-head, 256-d Causal Transformer across `V`, `V+G`, `V+G+B`, `CLIP-Global`, and `BabyLLaVA-Nursery` to isolate embodiment. H-Net also requires Mamba-2 outer layers and variable-length sequence kernels (~2× training slowdown in [arXiv:2507.07955v2](https://arxiv.org/html/2507.07955v2)).
5. **Static vision is already frozen + gaze-steered**: Phase 2 locks one shared frozen eye (`dinov2-base`, then `mcxfrank/babyview-dino-vitb16` in Step U5) and already uses `StaticVisionGaze` Soft-MIL + 2D Gaussian gaze prior + foveal close-up ([sensory.py](../../nursery/unified/sensory.py)). Cartesia's 2D vision H-Net is also not yet published or released.

## Potential Phase 3+ Applications

- **Temporal event / motor-primitive chunking (highest fit)**: Replace the single center readout (`states[:, 5]`) in `TemporalVideoStream` and `BodyStream` ([sensory.py](../../nursery/unified/sensory.py)) with a lightweight 1D Dynamic Chunking layer (cosine-similarity boundary router + ratio loss) over frozen frame and body trajectories. Continuous egocentric video and proprioception have variable information rates (idle frames vs. grasp/contact/lift transitions), so dynamic chunking could yield variable-length event tokens—ideally pretrained self-supervised on unlabeled BabyView video before grounding with caregiver speech.
- **Raw speech / phoneme modeling**: If Nursery later moves from word IDs to raw audio waveforms or character/phoneme streams at much larger (e.g., full BabyView) scale, 1D H-Net becomes directly relevant for discovering word/phoneme boundaries end-to-end.
