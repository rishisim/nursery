# Nursery — Embodied Predictive World Modeling for Language Acquisition

Active working branch: **`research/embodied-predictive-plan`**.  
*(For the completed Phase 1–2 synthetic double-dissociation and `U1–U6` unified-learner checkpoint, see **`main`**.)*

## Core Thesis

$$\text{Sensory Change} \;=\; \text{Self-Action} \;+\; \text{World Response}$$

Extra embodied streams beyond passive 1-fps frames and text transcripts—such as `200 Hz` head `IMU`, raw acoustic events/prosody, and physical touch/force—provide the self-action and interaction frame needed to carve continuous noisy experience into stable 3D objects and events, permanently upgrading visual and linguistic representations even **after extra sensors are unplugged at test time**.

## Research & Architecture Docs

- **[docs/motivation.md](docs/motivation.md)** — First-principles investigation across `Q1` (Senses), `Q2` (Measurement), `Q3` (Architecture), `Q4` (Experimental Controls), and `Q5` (Causal Mechanism).
- **[docs/design.md](docs/design.md)** — Research positioning, Dec 2026 literature map (`BabyZWM`, `EgoBabyVLM`), and locked Factorized Predictive architecture.
- **[docs/planning.md](docs/planning.md)** — Regime A (`BabyView 2025.1` + `200 Hz` GoPro `IMU` + raw audio) operational plan, open Regime B options, 5-arm `Q4` control matrix, 5-rung verification ladder, and UTD Juno / Databrary `#15815` DMSP workflow.

## Codebase Structure

```text
nursery/
├── data/          # BabyView/Redivis/Databrary indexing, authenticated downloads, transcripts, media probes
├── models/        # Causal 3D-RoPE Vision, Pure Causal LM, 4L Action Predictor, baselines
├── losses/        # LeJEPA + SIGReg + SADL world carving & Causal Norton selective alignment
├── training/      # Developmental joint training loop & checkpointing
├── eval/          # Zero-shot vision dynamics, Machine-DevBench, grammar safety, model stitching
├── analysis/      # Non-wrapping linear lag signal checks & talking-face audits
└── common.py      # Shared paths & git-ignored output safety guard
configs/           # Experiment configurations
scripts/           # Plotting utilities & Juno Slurm launchers (scripts/juno/)
tests/             # Mirrored unit & regression tests (pytest)
```
