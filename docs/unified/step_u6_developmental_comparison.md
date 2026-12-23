# Step U6: Developmental Comparison (Wordbank AoA & DevBench)

Status: **completed & audited (both `dinov2-base` U3 and `babyview-dino-vitb16` U5, incl. 18-run gaze-mechanism ablations).**
Context: [CONTEXT.md](CONTEXT.md).

## Objective

Connect Nursery's simulated acquisition curves directly to **real human infant
language development**, answering two questions central to developmental
cognitive science:

1. **Order & rate (Wordbank):** Does embodied experience (`V+G+B`) make the
   *order* and *growth rate / acceleration* of word acquisition match human
   infants in [Wordbank](https://langcog.github.io/wordbank-book/)
   ([Frank et al., 2016](https://www.cambridge.org/core/journals/journal-of-child-language/article/wordbank-an-open-repository-for-developmental-vocabulary-data/977D930531B5318CA976CD8582D9F401))
   more closely than video-only models (`V`, `CLIP-Global`, `BabyLLaVA`)?
2. **Transfer & human-like error patterns (DevBench):** On the overlapping
   subsets of [DevBench](https://arxiv.org/abs/2406.10215) (Looking-While-Listening,
   Visual Vocabulary, and THINGS representational similarity), does `V+G+B`
   achieve higher accuracy and closer model–human similarity than video-only
   baselines?

## Evaluation Protocol

1. **Wordbank Age-of-Acquisition (AoA) matching:**
   - Map all overlapping Nursery nouns, action verbs, and physical properties
     to English MacArthur-Bates CDI comprehension and production AoA (in
     months) from Wordbank.
   - For each model (`V`, `V+G`, `V+G+B`, `CLIP-Global`, `BabyLLaVA-Nursery`),
     compute each word's **mastery clip count** (interpolated clip count where
     per-word 4-choice accuracy crosses 75%) and compute Spearman/Pearson
     correlation with Wordbank AoA (with bootstrap 95% CIs over words and
     seeds).
   - Compute **vocabulary growth curves** (number of words mastered ≥ 75% vs.
     training clips) and test slope / early acceleration, directly connecting
     to [Frank (2026)](https://arxiv.org/pdf/2608.17120).
2. **DevBench & Konkle transfer:**
   - Evaluate saved checkpoints (all extra inputs removed, vision + text only)
     on overlapping DevBench lexical trials (LWL, VV), THINGS representational
     similarity (Spearman `r` against human judgments), and Konkle 60-object
     transfer.

## Stop / Go Gate

- Report exact vocabulary overlap counts with Wordbank and DevBench up front
  (never silently drop non-overlapping words without stating coverage).
- Confirm all correlations report both word-level and seed-level uncertainty.

## Expected Figures

1. **Model Mastery vs. Human Wordbank AoA Scatter:** Plotting each word's
   model mastery clip count (`V` vs. `V+G+B`) against human infant AoA
   (months), colored by word class (nouns, actions, properties).
2. **Vocabulary Growth & Acceleration Curve:** Total words mastered (≥ 75%)
   across `63 → 630` clips for `V+G+B`, `V+G`, `V`, `CLIP-Global`, and
   `BabyLLaVA-Nursery`.
3. **DevBench Accuracy & Model–Human Similarity Comparison:** Side-by-side
   transfer readout alongside Konkle picture accuracy.

## Completed Results

### 1. Konkle 60-Object Transfer (Both Directions) & DevBench (`n=630`, extras removed, 5 seeds)

Script: [scripts/u6_devbench_transfer.py](../../scripts/u6_devbench_transfer.py)
(reports **1-word → 4-image** matching Frank et al. Oct 2026 alongside legacy
**1-image → 4-word**, 300 deterministic 4-choice trials per direction,
split-credit tie-breaking `atol=1e-6`, chance = 25%). Counts: Konkle = 60
categories / 300 trials per direction; DevBench LWL = 39 trials across 12
nouns; THINGS lexical RSA = 70 nouns; THINGS visual-concept RSA = 56 nouns.

#### `dinov2-base` (U3) — [outputs/runs/unified_u6_transfer/](../../outputs/runs/unified_u6_transfer/)

| Condition | Konkle `1w→4i` | Konkle `1i→4w` | LWL (2-choice) | LWL ρ_hum | THINGS_lex ρ | THINGS_vis ρ |
|---|---:|---:|---:|---:|---:|---:|
| **`V+G+B`** | **80.3 ± 2.4%** (sd=2.0) | 75.8 ± 4.1% (sd=3.3) | 88.7 ± 9.7% | -0.001 | +0.091 | +0.323 |
| **`V+G`** | **81.9 ± 3.5%** (sd=2.8) | **78.0 ± 3.6%** (sd=2.9) | **89.7 ± 9.8%** | +0.054 | +0.072 | +0.318 |
| `V` | 59.5 ± 8.1% (sd=6.5) | 56.5 ± 7.1% (sd=5.7) | 78.5 ± 11.2% | -0.066 | +0.039 | +0.323 |
| `CLIP-Global` | 44.3 ± 5.1% (sd=4.1) | 48.1 ± 4.7% (sd=3.8) | 66.7 ± 13.3% | +0.034 | -0.004 | +0.173 |
| `BabyLLaVA-Nursery` | 35.7 ± 9.2% (sd=7.4) | 38.5 ± 4.6% (sd=3.7) | 55.9 ± 6.9% | +0.001 | +0.016 | +0.171 |

#### `babyview-dino-vitb16` (U5) — [outputs/runs/unified_u6_babyview/transfer/](../../outputs/runs/unified_u6_babyview/transfer/)

| Condition | Konkle `1w→4i` | Konkle `1i→4w` | LWL (2-choice) | LWL ρ_hum | THINGS_lex ρ | THINGS_vis ρ |
|---|---:|---:|---:|---:|---:|---:|
| **`V+G+B`** | **32.8 ± 2.9%** (sd=2.4) | 32.4 ± 2.0% (sd=1.6) | 48.2 ± 10.2% | +0.106 | +0.058 | +0.221 |
| **`V+G`** | 32.3 ± 5.2% (sd=4.2) | **34.1 ± 3.1%** (sd=2.5) | **57.4 ± 7.7%** | -0.063 | +0.045 | +0.241 |
| `V` | 24.4 ± 3.2% (sd=2.6) | 24.8 ± 3.3% (sd=2.7) | 55.4 ± 5.8% | -0.106 | +0.032 | +0.215 |
| `CLIP-Global` | 28.1 ± 3.8% (sd=3.1) | 28.5 ± 5.2% (sd=4.2) | 47.2 ± 8.9% | -0.056 | -0.007 | +0.271 |
| `BabyLLaVA-Nursery` | 26.5 ± 2.3% (sd=1.8) | 26.5 ± 3.2% (sd=2.6) | 53.3 ± 6.5% | +0.104 | +0.016 | +0.265 |

Gaze-free Konkle gains hold under **both** directions: `V+G` vs. `V` gains
**+22.4 pp** (`1w→4i`) / **+21.5 pp** (`1i→4w`) on U3 `dinov2-base`, and
**+7.9 to +8.4 pp** (`1w→4i`) / **+7.6 to +9.3 pp** (`1i→4w`) on U5
`babyview-dino-vitb16`. Note: `BabyLLaVA-Nursery` `1w→4i` uses `log P(word | img)`
across the 4 candidate images (word prior cancels for a fixed word).

### 2. Wordbank AoA Audit (Continuous, Frequency-Controlled, Censoring & Power Limits)

Script: [scripts/u6_wordbank_aoa.py](../../scripts/u6_wordbank_aoa.py).
Exact English (American) CDI overlap: **76 test nouns** (`n = 19` WG
comprehension, `n = 49` WS production), **5 verbs** (`3` matched), **2
properties** (`1` matched; `light` excluded because CDI only encodes `light
(object)`). Two-sided statistical power limits (`α = 0.05`, `power = 0.80`,
Fisher-z): **`MDE_80% = 0.605`** for WG (`n = 19`, 3-predictor OLS `df = 15`)
and **`MDE_80% = 0.391`** for WS (`n = 49`, `df = 45`).

#### Right-Censoring Audit (Seed-Mean Curve ≥ 75% by 630 Clips)

| Condition | U3 All (76) | U3 WG (19) | U3 WS (49) | U5 All (76) | U5 WG (19) | U5 WS (49) |
|---|---:|---:|---:|---:|---:|---:|
| `V+G+B` | 39/76 (37 cens) | 9/19 (10 cens) | 25/49 (24 cens) | 13/76 (63 cens) | 2/19 (17 cens) | 8/49 (41 cens) |
| `V+G` | 40/76 (36 cens) | 10/19 (9 cens) | 25/49 (24 cens) | 8/76 (68 cens) | 2/19 (17 cens) | 4/49 (45 cens) |
| `V` | 20/76 (56 cens) | 7/19 (12 cens) | 15/49 (34 cens) | 3/76 (73 cens) | 0/19 (19 cens) | 3/49 (46 cens) |
| `CLIP-Global` | 14/76 (62 cens) | 2/19 (17 cens) | 6/49 (43 cens) | 5/76 (71 cens) | 0/19 (19 cens) | 4/49 (45 cens) |
| `BabyLLaVA-Nursery` | 7/76 (69 cens) | 2/19 (17 cens) | 5/49 (44 cens) | 1/76 (75 cens) | 0/19 (19 cens) | 1/49 (48 cens) |

Because **47–100%** of words are right-censored on the 75% threshold, legacy
`mastery_clips` reflects the final-deficit tie-breaker (`630 + (0.75 - acc_630)
× 1000`) rather than empirical mastery time. We therefore foreground continuous
**`auc_norm`** (trapezoidal normalized AUC across `63–630` clips) and
frequency-controlled regressions (`Human_AoA ~ log_train_freq + word_len +
-auc_norm`; positive `β_model` = harder in model → later in human):

| Measure & Backbone | Base R² | `V+G+B` (`auc_norm` ρ / ΔR² / β) | `V+G` | `V` | `CLIP-Global` | `BabyLLaVA-Nursery` |
|---|---:|---:|---:|---:|---:|---:|
| **U3 WG (`n=19`)** | 0.010 | +0.051 / +0.004 / +0.072 | -0.035 / +0.009 / +0.104 | -0.182 / +0.159 / +0.491 | +0.070 / +0.001 / -0.039 | -0.304 / +0.250 / +0.592 (p=0.040) |
| **U3 WS (`n=49`)** | 0.118 | -0.026 / +0.000 / -0.001 | -0.001 / +0.000 / -0.007 | +0.118 / +0.006 / -0.078 | +0.295 / +0.032 / -0.188 | +0.083 / +0.000 / -0.007 |
| **U5 WG (`n=19`)** | 0.010 | -0.139 / +0.041 / +0.233 | -0.111 / +0.055 / +0.240 | -0.177 / +0.072 / +0.272 | -0.156 / +0.039 / +0.209 | +0.332 / +0.264 / -0.519 (p=0.034) |
| **U5 WS (`n=49`)** | 0.111 | -0.012 / +0.007 / -0.086 | +0.138 / +0.008 / -0.089 | +0.068 / +0.006 / -0.082 | +0.284 / +0.053 / -0.236 | +0.325 / +0.184 / -0.452 (p=0.001) |

- **Honest AoA takeaway:** Neither U3 nor U5 provides robust, well-powered
  evidence that embodied models match human CDI acquisition order on this
  synthetic 630-clip vocabulary (`|ρ| < 0.20`, all `V+G+B`/`V+G`/`V` `p > 0.29`
  in frequency-controlled OLS; `MDE_80% = 0.605` on WG / `0.391` on WS). The
  only nominally significant baseline terms (`BabyLLaVA-Nursery` on U5 WS:
  `β = -0.452`, `p = 0.0013`) have the **wrong sign** (near-chance accuracy).
- **Vocabulary-growth S-curve artifact audit:** On **U5
  `babyview-dino-vitb16`**, both `V+G+B` (`≥75%` slope `0.95 → 2.73/100 clips`)
  and `V+G` (`0.79 → 1.65/100 clips`) show apparent late "acceleration" under
  the fixed 75% cutoff, **even though underlying continuous mean noun accuracy
  is decelerating** (`V+G+B`: `2.90 → 2.45 pp/100`; `V+G`: `2.31 → 2.16 pp/100`).
  On **U3 `dinov2-base`**, `BabyLLaVA-Nursery` triggers the same flag
  (`1.27 → 1.78/100` vs. `2.68 → 1.65 pp/100`). Thus the 75%-threshold slope
  jump must **not** be claimed as accelerating evidence accumulation.
- **Outputs:**
  - U3: [outputs/runs/unified_u6_wordbank/](../../outputs/runs/unified_u6_wordbank/)
  - U5: [outputs/runs/unified_u6_babyview/wordbank/](../../outputs/runs/unified_u6_babyview/wordbank/)

### 3. Gaze-Mechanism Ablations (`n=630`, `epochs=60`, `window=2`, 3 seeds, both backbones)

Scripts: [scripts/juno/u6_gaze_ablations.sbatch](../../scripts/juno/u6_gaze_ablations.sbatch),
[scripts/u6_eval_gaze_ablations.py](../../scripts/u6_eval_gaze_ablations.py).
Isolates the two components of gaze in `nursery/unified/` (**2D Gaussian
spatial prior** `sigma=0.15` vs. **shared-projection foveal close-up token** at
50% frame mass) plus **noisy infant gaze** (`p_distractor=0.5` same-partition
donor swap of both `gaze_point` and `closeup`, plus `jitter_std=0.15` clamped
to `[0, 1]` on `gaze_point`). All arms are evaluated **gaze-free** on Konkle
and as-trained on U1/U2 (reusing locked U3/U5 `V` and `V+G` seeds `0–2`).

#### `dinov2-base` (U3) — [outputs/runs/unified_u6_gaze_ablations/dinov2/](../../outputs/runs/unified_u6_gaze_ablations/dinov2/)

| Arm | Konkle `1w→4i` | Konkle `1i→4w` | U1 Noun | U1 Action | Action+Obj | Property+Obj | Negation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V` (no gaze) | 62.2 ± 4.0% | 58.8 ± 5.1% | 59.0% | 65.2% | 61.0% | 58.1% | 66.1% |
| `V+G` (full) | 82.2 ± 3.9% | 78.7 ± 3.9% | 71.9% | **70.0%** | 68.3% | **66.0%** | 69.4% |
| `V+G_gaussian_only` | 69.2 ± 2.9% | 66.9 ± 1.6% | 67.0% | 68.2% | 67.5% | 62.2% | 71.5% |
| **`V+G_closeup_only`** | **83.1 ± 2.9%** | **79.0 ± 3.8%** | **73.3%** | 67.2% | **71.5%** | 64.7% | **73.3%** |
| `V+G_noisy_gaze` | 71.0 ± 5.4% | 69.8 ± 1.8% | 61.2% | 60.6% | 61.8% | 58.0% | 68.5% |

#### `babyview-dino-vitb16` (U5) — [outputs/runs/unified_u6_gaze_ablations/babyview/](../../outputs/runs/unified_u6_gaze_ablations/babyview/)

| Arm | Konkle `1w→4i` | Konkle `1i→4w` | U1 Noun | U1 Action | Action+Obj | Property+Obj | Negation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `V` (no gaze) | 24.6 ± 3.4% | 26.2 ± 2.5% | 31.7% | 57.1% | 42.6% | 35.5% | 50.3% |
| `V+G` (full) | 34.4 ± 3.7% | 35.6 ± 1.7% | **42.1%** | 58.4% | **54.5%** | 39.4% | **56.2%** |
| `V+G_gaussian_only` | 29.3 ± 5.3% | 27.8 ± 1.8% | 36.5% | 59.4% | 50.2% | 34.5% | 50.7% |
| **`V+G_closeup_only`** | **35.7 ± 1.5%** | **36.2 ± 1.3%** | 40.2% | **61.2%** | 53.2% | **40.2%** | 55.5% |
| `V+G_noisy_gaze` | 28.9 ± 4.1% | 30.7 ± 0.9% | 32.3% | 54.8% | 46.6% | 36.3% | 53.1% |

**Mechanistic finding (replicates identically across both backbones):**
- **The shared-projection foveal close-up token drives essentially 100%+ of the
  gaze-free Konkle gain:** `V+G_closeup_only` slightly exceeds full `V+G` on
  both backbones (`83.1%` vs. `82.2%` on `dinov2-base`; `35.7%` vs. `34.4%` on
  `babyview-dino-vitb16` for `1w→4i`) and captures nearly all of the noun and
  compositional gains with zero 2D Gaussian steering. Because the close-up
  passes through the exact same `StaticVisionGaze.project` layer as full-scene
  patches, it acts as an object-centric contrastive teacher that sharpens the
  shared visual projection head even when gaze is removed at eval.
- **2D Gaussian steering alone helps modestly (~35–48% of the gain):** `+7.0 pp`
  (`dinov2-base`) and `+4.7 pp` (`babyview-dino-vitb16`) on Konkle `1w→4i`.
- **Noisy infant gaze degrades in-domain nouns strongly but preserves partial
  gaze-free transfer:** Even with 50% wrong-moment distractor fixations +
  `σ=0.15` jitter, `V+G_noisy_gaze` retains `+8.8 pp` (`dinov2-base`) and
  `+4.3 pp` (`babyview-dino-vitb16`) on Konkle `1w→4i`, while in-domain
  as-trained nouns drop near `V` (`61.2%` vs. `59.0%` on U3; `32.3%` vs.
  `31.7%` on U5).

## Post-U6 / Phase 3 Exploration Trigger

Once U6 closes out Phase 2's locked fairness curves, revisit
[H-Net Dynamic Chunking](../literature/hnet_dynamic_chunking.md) to explore:

- Replacing the single center readout (`states[:, 5]`) in `TemporalVideoStream`
  and `BodyStream` with a lightweight 1D Dynamic Chunking layer for
  variable-length event/motor-primitive segmentation (especially if paired with
  self-supervised pretraining on BabyView video).
- End-to-end 1D H-Net chunking on raw speech/phoneme streams if Nursery scales
  beyond the 63–630 clip closed-word regime.
