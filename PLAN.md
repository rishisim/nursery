# Nursery — Active Research Plan (`research/embodied-predictive-plan`)

Start here for the active embodied predictive world-modeling & language-acquisition build:

1. **[docs/motivation.md](docs/motivation.md)** — First-principles evidence chain (`Q1–Q5`: senses, measurement, architecture, anti-shortcut controls, and causal mechanism verification).
2. **[docs/design.md](docs/design.md)** — Positioning, literature precedence, and the locked Factorized Predictive architecture (`Causal K-Frame 3D-RoPE ViT` + `Pure Causal LM` + 4-layer `IMU` World Predictor + `LeJEPA + SIGReg + SADL` + `Causal Norton`).
3. **[docs/planning.md](docs/planning.md)** — Operational experimental plan: **Regime A** (`BabyView 2025.1` + `200 Hz` head `IMU` + raw audio, executed first), open **Regime B** options, external baselines, `Q4` control matrix, 5-rung verification ladder, and UTD Juno / Databrary `#15815` DMSP staging rules.

*(Completed earlier synthetic checkpoints—Phase 1 and Phase 2 `U1–U6`—are preserved intact on `main` and `research/unified-architecture`.)*

## Repository Layout

```text
nursery/
├── data/          # Redivis + Databrary connectors, video/IMU/audio loading, child-disjoint splits
├── models/        # Vision encoder, causal language model, motion predictor, baselines
├── losses/        # Asymmetric world-prediction loss, Causal Norton matcher, regularizers
├── training/      # Training loop, checkpointing, distributed/Slurm helpers
├── eval/          # 3D vision dynamics probes, Machine-DevBench grounding, grammar, model stitching
├── analysis/      # Raw signal lag audits and diagnostic plotting
└── common.py      # Repo root and git-ignored output directory guard
configs/           # Declarative experiment configurations
scripts/           # Thin CLI launchers & Slurm .sbatch scripts
tests/             # Mirrored pytest suites (tests/data/, tests/analysis/, ...)
```

## Current Execution Status

- **Rung 0 (Raw Data Signal Reality Check — Complete):** Verified across `389` `BabyView 2025.1` recordings (`~75 h`, `24` children, `0` errors): `0.000 s` Redivis–Databrary timing sync, `30.5%` median optical-flow variance explained by head `IMU` rotation alone (`R² = 0.305`), higher leftover scene motion during concrete naming (`5.57` vs. `5.06 px/s` at onset), and `63–66%` low-world-motion rate during still-head speech (confirming learned `Causal Norton` filtering over hand-coded stillness rules).
- **Data Staging:** Child-balanced nested prefixes (`10% -> 25% -> 50% -> 100%` across `24` English-majority households, strictly child-disjoint `20 train / 2 val / 2 test`) staged in owner-private `/scratch/juno/dal503972/stage0_regime_a/`.
- **Next Step (Stage 1 / Pilot Checks 1–3):** Implement `nursery/models/`, `nursery/losses/`, and `nursery/training/` and run the 3 pre-registered architecture smoke checks on the `10%–25%` slice.
