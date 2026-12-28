# Bookmark: JEPA & Anti-Collapse for Cross-Modal Shaping

**Status:** Deferred / bookmarked for Phase 3+ (do not add during Phase 2 Steps U1–U6).
**Date reviewed:** 2026-12-12
**Related Nursery docs:** [Phase 2 Context](../unified/CONTEXT.md) · [planning.md](../planning.md)

## Sources

- **SADL (Supply And Demand Loss):** Junhan Sun & Junzhe He — addresses encoder `H` collapsing before target `Z` in single-/multi-task JEPA training.
- **SIGReg / StepJEPA vs. Stop-Gradient / EMA LR:** Ahmed Elshabrawy ([StepJEPA](https://x.com/ashabrawy201/status/2131033941901779447)) and Marc Schmidt (`@MarcJSchmidt`) on anti-collapse regularizers vs. asymmetric stop-gradient/EMA schedules.
- **Universal Brain Model:** Jean-Rémi King et al. — unified encoder across heterogeneous modalities trained via masked cross-modal prediction.

## Why It Is Deferred for Phase 2 (`U1–U6`)

1. **No representation collapse in U1–U4:** Nursery's `UnifiedEmbodiedLearner` trains with contrastive `InfoNCE` (in-batch negatives already prevent collapse) plus supervised `L_LM` cross-entropy.
2. **Simplicity & fairness contract:** Adding SIGReg or SADL to U1–U6 would complicate the minimal Per-Word Soft-MIL + 2-layer Transformer design and break the U1–U5 architectural lock.

## Potential Phase 3+ Application

- **Lasting visual shaping from body:** Step U4 showed that removing body at test time drops `V+G+B` back to `V+G` on actions and properties (body acts as an online sense rather than permanently reshaping visual representations). If Phase 3 tests whether **self-supervised cross-modal prediction** (predicting future visual or body latents across modalities on unlabeled video) lets body experience permanently reshape vision, non-contrastive JEPA anti-collapse (SIGReg / SADL) becomes directly relevant.
