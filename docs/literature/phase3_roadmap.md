# Phase 3+ Roadmap: Emergent Predictive Architecture, Hybrid Infant Simulator & BabyView Scaling

**Status:** Deferred / parked for Phase 3+ (do not integrate until Phase 2 Steps U5–U6 complete and lock).
**Date reviewed:** 2026-12-13
**Related Nursery docs:** [Phase 2 Context](../unified/CONTEXT.md) · [PLAN.md](../../PLAN.md) · [JEPA & Anti-Collapse](jepa_anticollapse_crossmodal.md) · [H-Net Dynamic Chunking](hnet_dynamic_chunking.md) · [Archived Modular Motion Report](../../archive/NURSERY_REPORT.md)

---

## Core Scientific Decomposition & Anti-Fragility Design Law

### 1. The Two-Axis Question: Sensory Data Richness vs. Cognitive Architecture
Why do human infants acquire generalizable grounded language from orders of magnitude less experience than LLMs and passive VLMs? Answering that cleanly requires separating two distinct bottlenecks:

1. **Sensory Data Richness (What enters the learner):** Passive head-cam video + audio (`V`) leaves referential intent and physical forces underdetermined, whereas active gaze (`G`) and bodily cues (`B` — touch, hand pose, arm motion, wrist load) resolve referential ambiguity and physical observability. Comparing `U3` (web-pretrained `dinov2-base`) against `U5` (zero-web `mcxfrank/babyview-dino-vitb16`) directly tests how much internet-vision priors mask that embodiment gap.
2. **Cognitive Architecture (How the mind processes experience):** Even with identical inputs, different architectures extract different generalization slopes. Benchmarking on identical data—including the `EgoBabyVLM` / `Machine-DevBench` leaderboard—and comparing learning-rate dynamics against human infant Wordbank curves isolates what architectural mechanisms turn sparse, weakly aligned experience into durable concepts.

### 2. No Macro-Scale Fragile Fixes (Emergence & Scaling Laws)
Just as Phase 2 eliminated Phase 1's micro-crutches (`temporal_weight[vocab]`, `T[:, :128]`, post-hoc `body_weight` sweeps), Phase 3 must **not** hard-code infant-specific or word-category-specific pathways (no separate hand-wired heads for nouns vs. verbs vs. physical properties).

An architecture does not need novelty for novelty's sake; its value comes from a **general, domain-agnostic predictive substrate and objective** from which:
- modality routing,
- lasting cross-modal internalization (no runtime free-riding),
- compositional out-of-distribution generalization, and
- a steeper data-scaling exponent ($L(D) \propto D^{-\alpha}$)

**emerge naturally**. The data-scarce infant regime (`63 → 630 → 10k+` experiences) serves as a controlled microscope where brute-force memorization cannot fake generalization—testing principles capable of scaling continuously from early infant grounding toward adaptive adult-level intelligence.

---

## Four Parked Phase 3 Pillars

### Pillar 1 — General Predictive World-Language Architecture (Solving U4 Free-Riding Emergent-First)
- **Diagnostic motivation:** Step U4 showed that pure contrastive fusion lets vision "free-ride" on body as an online runtime sense (`86.1% → 66.4%` on `Property + Object` when body is unplugged at test time, and slightly lower visual action silhouette than `V`).
- **Mechanism:** Test a compact, homogeneous **cross-modal latent predictive world model** (`LeWorldModel` / `LeJEPA` / `VL-JEPA` family with non-contrastive anti-collapse such as `SIGReg` or `SADL`, plus optional self-supervised [H-Net](hnet_dynamic_chunking.md) surprise/boundary chunking over continuous streams) that predicts future and cross-modal sensory latents in representation space without pixel reconstruction or hand-coded lexical branches.
- **Falsifiable targets:**
  1. **Emergent internalization:** Unplugging body/gaze at test time (`vision-only` and `sensory=None` text-only physical semantics / `VP-Swap`) retains the embodied gain because predicting physical transitions forced visual and language representations to internalize dynamics.
  2. **Emergent functional specialization:** Distinct word classes (objects, transitions/actions, force/property residuals) organize cleanly in latent space without hard-coded category heads.
  3. **Leaderboard scaling slope:** Beats `CLIP+` and `BabyLLaVA` on **identical video-only data** on `EgoBabyVLM` / `Machine-DevBench`.

### Pillar 2 — Staged Embodied Simulator & Physical/Lexical Breadth Upgrade
Current Phase 1–2 data (`76` nouns, `5` hand verbs, `heavy`/`light` analytical load on replayed `GRAB` + `EmbodiedGen` rooms) intentionally froze simulator changes after the Sept 2026 monolithic `EmbodiedGen → HOIDiNi → InterMimic` canary hit adult floor penetration (`-0.112 m`) and dropped right-hand contact at step `32/149` ([NURSERY_REPORT.md](../../archive/NURSERY_REPORT.md), [motion_pipeline.md](../../archive/motion_pipeline.md); local conversation index in ignored `outputs/exports/simulator-architecture-conversations.md`).

Upgrade in two clean stages:
- **Stage 3A — Fast Multi-Property & Relational Expansion:** Expand verb coverage, spatial relations (`in, on, under, put, give`), bimanual vs. unimanual interactions, compliance/thermal/size contrasts, and multi-object scenes (`Tier B` + broader motion banks such as `OMOMO`) so `VP-Swap` and Wordbank `AoA` have strong statistical power across word classes. Also replace the current near-oracle referent-targeting gaze with realistic **imperfect infant gaze** (stochastic spatial jitter, off-target/distractor fixations, exploratory glances, and attention lapses) so `V+G` / `V+G+B` cannot treat gaze as a clean answer key.
- **Stage 3B — Hybrid Infant Body + Dexterous Hand + Causal Physics Pipeline:**
  1. *Complete Scene Bundle (`EmbodiedGen V2`):* Retain full room meshes, furniture, collisions, distractors, and supports for body planning and physics while passing only the active target/support package to the hand planner.
  2. *Infant Scene-Aware Body Layer (`InfAGenC` developmental posture/locomotion prior + `HOSIG` / `InfBaGel` room grounding):* Replace adult standing priors with infant crawling, sitting, rolling, balancing, and reaching that own floor grounding and obstacle avoidance.
  3. *Dexterous Manipulation Layer (`HOIDiNi` / `LIGHT`):* Own articulated finger poses, wrist trajectories, object-surface contact targets, and object motion.
  4. *Motion Fusion → Physics Execution (`InterMimic` / `MIMo` in Isaac Lab / MuJoCo):* Reconcile infant body + hand targets before physics execution so mass, friction, compliance, and support **causally alter kinematics and RGB**, rather than sitting as post-hoc analytical channels.

### Pillar 3 — Real Baby Datasets, `EgoBabyVLM` Leaderboard & "Phantom Body" Sim-to-Real Bridge
- **Direct Leaderboard Comparison:** Train and evaluate the general architecture directly on real **BabyView** (`Databrary Project 15815`, following controlled-data governance in [AGENTS.md](../../AGENTS.md)) and **`EgoBabyVLM` / `Machine-DevBench`** (`facebookresearch/egobabyvlm`) against `CLIP+` and `BabyLLaVA` on identical naturalistic inputs.
- **"Phantom Body" Cross-Modal Imputation:** Apply the Nursery-trained `Vision → Latent Gaze/Body/Force` world-model predictor zero-shot to real head-cam video (`BabyView` / `SAYCam`) to test whether imputed embodied latents accelerate real-world infant transcript grounding.

### Pillar 4 — Human Developmental Learning-Rate, Imperfection & Scaling Laws (Extending U6)
Move beyond point accuracy to compare **normalized learning-rate slopes, scaling exponents, and error profiles** against real children:
- **`aoapred`-style incremental variance:** Test whether embodied learnability predicts human Wordbank English CDI Age-of-Acquisition (AoA) beyond word frequency, length, and concreteness.
- **Vocabulary acceleration & error symmetries:** Compare early vocabulary spurt curvature and shared model–child error patterns (`DevBench` / `THINGS`).
- **Developmental motor-maturation & gaze-realism schedule:** Test whether staging sensory-motor availability (`V → V+G → V+G+B`, mirroring infant gaze stabilization before dexterous manipulation) reproduces human-like noun-before-predicate acquisition trajectories, and sweep gaze reliability (oracle vs. noisy/intermittent infant gaze) to verify robustness when gaze is imperfect or random at times.
