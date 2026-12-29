# Nursery — Operational Research Plan, Controls, Infrastructure & Code Audit

> **Living Companion to [`motivation.md`](motivation.md) and [`design.md`](design.md):**  
> - [`motivation.md`](motivation.md) establishes **why** (the Q1–Q5 first-principles evidence chain and failure modes).  
> - [`design.md`](design.md) locks **what** we are building (the Factorized Predictive architecture in Section 4) and states our **positioning and goals** (Sections 1–3).  
> - **This document (`planning.md`)** operationalizes Sections 5–7 of [`design.md`](design.md): why this experimental plan tests our hypothesis without shortcuts, why **Regime A (`BabyView 2025.1` + `200 Hz IMU` + raw audio)** executes first while **Regime B** remains deliberately **open**, the exact **baselines, `Q4` controls, and 5-rung verification ladder**, the verified **Redivis + UTD Juno + Databrary `#15815` DMSP** staging audit, and the **module-by-module code reuse & git branch audit**.

---

## 1. Why This Plan Exists & How It Tests the Hypothesis

### The Core Learning Problem (Intuition Before Formalism)
Imagine watching a shaky head-camera video recorded by a 14-month-old toddler. The toddler turns her head sharply to the left; every single pixel in the room sweeps to the right. Half a second later, her mother says, *"Ooh, look at your toes!"*—even though a toy truck is sitting on the rug and the toddler's hands aren't touching anything near the word *"toes."*

If we feed a standard vision–language model (`CLIP+` or `LLaVA`) 1-frame-per-second snapshots paired with Whisper transcripts of what the parent said, two failures happen immediately:
1. **The frame-level correspondence illusion (~88% unaligned speech):** In real `BabyView 2025.1` home recordings, only **~12%** (~1 in 8) of caregiver utterances match what is visibly happening on screen at that moment (`A_ViT-B/16 = 0.012` JSD in `EgoBabyVLM`, vs. `0.916` on curated `COCO-MC+`). Training a standard contrastive or captioning loss to pull every utterance toward its surrounding frame forces vision and language to memorize accidental co-occurrences.
2. **Self-motion vs. world-motion confusion:** Sampling at 1 fps throws away continuous motion completely. Even at 30 fps, pure video cannot tell by itself whether the whole room moved because *the child's head rotated* or because *an object in the world moved*.

The child solves this differently. Her inner ear (`vestibular IMU`), her hand actions, and the physical surfaces she touches supply the missing **self-action and interaction frame**:

$$\text{Sensory Change} \;=\; \text{Self-Action} \;+\; \text{World Response}$$

Once you separate *what my own body just did* (`Self-Action`: `200 Hz` head `IMU`, or active hand commands) from *how the world responded* (`World Response`: future visual frames, impact acoustics, tactile resistance), noisy continuous video splits cleanly into stable 3D objects, boundaries, and events. And when you pair that carved world model with speech through a selective **abstaining** matcher (`Causal Norton`) rather than forcing every word onto every frame, words only bind during genuinely alignable moments while unaligned chatter is safely routed to a dustbin.

### Why Naive Alternatives Fail—and How the Locked Architecture Solves Them
Earlier experiments and the 2026 literature exposed three concrete failure traps that our locked architecture ([`design.md` Section 4](design.md#4-architecture-locked--factorized-predictive-v1--v2--regime-b)) is specifically built to eliminate:

| Naive / Prior Approach | Exact Failure Mechanism Observed | How Locked Architecture Fixes It |
|---|---|---|
| **1-fps VLM (`EgoBabyVLM` `CLIP+`, `LLaVA`)** | Collapses near `50%` chance on `BabyView` (`53.6%` / `50.5%`); captioning loss degrades unimodal vision (`45.1% → 36.7%`) and language (`58.8% → 54.6%`). | Separates encoders completely (`Pure Causal LM` Track 2 runs unimodally from Step 0 → End with zero noisy-video gradient bleed) + replaces flat matching with `Causal Norton` dustbin OT. |
| **Symmetric `V-JEPA2` / EMA World Models** | Symmetric masking (`45%–45%` / `90%–90%`) lets predictors interpolate across nearby frames without learning directional dynamics (`Baby V-JEPA2-L` falls to `21.5%` flow, `37%` physics). | **Asymmetric temporal factorization:** `Causal K-Frame 3D-RoPE ViT` keeps past frames `f_1…f_{K-1}` 100% visible and masks `90–100%` of `f_K`; `LeJEPA + SIGReg + SADL` prevents hidden encoder collapse without EMA heuristics. |
| **Phase 2 Joint Fusion (`Soft-MIL` + `±5s BiGRU` + `24°` Telephoto Gaze)** | Body stream acted as a test-time crutch (unplugging body dropped `Property+Object` from `86.1% → 66.4%`); `±5s BiGRU` leaks post-word reactive gaze; `24°` close-up injected privileged telephoto pixels `V` never received. | **Predictor-only `Δa` (`1D-Conv` on `200 Hz IMU`):** never enters Vision Encoder (zero distribution shift when deleted at test time). **Strictly causal mask (`S[clip > word_time] = -∞`)** blocks post-word leakage. |

### How This Plan Occupies the Open Literature Gap & Tests All 6 Goals
Looking across verified literature through December 2026 ([`design.md` Section 3](design.md#3-literature--precedence-map-verified-through-dec-2026)), two strong lines of work sit right next to each other without ever meeting:
- **`BabyZWM` (`arXiv:2604.10333v3`):** Proves asymmetric 2-frame prediction on continuous `BabyView` video achieves `65.0%–70.1%` optical flow, `94.2%` depth, and `94%–99%` intuitive physics—**but uses zero `IMU` (pinning border patches to fake head motion), zero audio, zero language, and explicitly notes (p. 7) that passive video cannot test mass or touch.**
- **`EgoBabyVLM` (`arXiv:2605.19130v1`):** Standardizes zero-web-data `BabyView 2025.1` language evaluation (`Machine-DevBench`)—**but uses static 1-fps frames, zero `IMU`, zero raw audio, and zero continuous world modeling, stalling at `~50%` chance.**

This operational plan bridges those two silos cleanly and tests every one of the six expectations in [`design.md` Section 2](design.md#2-expectations--goals):
1. **Steeper early learning curves:** Measure `Machine-DevBench` and `DevBench` slopes across matched unique hours (`10% → 25% → 50% → 100%`), not just final endpoints.
2. **Noise survival:** Test whether `Causal Norton` (~12% dustbin-filtered alignment) + world-carved vision breaks `EgoBabyVLM`'s `~50%` grounding wall on real `BabyView` recordings.
3. **Permanent cue-removed transfer:** Unplug `IMU` (and raw audio / touch) at test time and verify that both dense vision (`TAP-Vid`, `UniQA-3D`, `SpelkeBench`) and language grounding beat a matched-FLOPs/token `Video-only` learner.
4. **Non-visual physical grounding:** Test physical properties (mass, hardness, contact) in an explicitly separate **Regime B** where touch/force actually exists—staying honest that silent motionless frames cannot reveal hidden mass.
5. **Grammar safety:** Protect unimodal text syntax (`Zorro`, `LongTail-Swap`) via `Pure Causal LM` (Track 2) and optional `Norton`-gated captioning.
6. **Causal mechanistic proof (`Q5`):** Verify *where* and *when* internal representations change via **model stitching**, **checkpoint emergence order**, **clustered confidence intervals**, **pre-checked MDE**, and **`TOST` + Bayes Factors** on null controls.

---

## 2. Regime A (`BabyView 2025.1` + `200 Hz IMU` + Raw Audio — Executed First)

### What Regime A Is
Regime A pairs **real infant egocentric video and speech** from **`BabyView 2025.1`** (`BV-main`) with **synchronized `~200 Hz` head `IMU`** (`BabyView IMU v1.0`, Redivis `10.57761/vgr3-4g59`) and **raw audio** from the Databrary MP4s:
- **Verified corpus scale (`EgoBabyVLM`, DMSP `#15815`, Redivis `v1.0`):**
  - **`BabyView 2025.1`:** `965 h` total video across `32` children (`863 h` English in `EgoBabyVLM` with `673 h` speech, `237K` utterances, `1.12M` words, `468K` clip–utterance pairs, `78%` speech coverage; `4,610` recordings / `~868 h` in the Databrary `#15815` DMSP inventory). *(By comparison, `BabyView 2026.1` expands to `2,701.3 h` across `51` children / `2,441 h` English across `48` children, with `2,506.4 h` [`92.8%`] paired with `200 Hz` IMU across `14,487` Redivis `v1.2` files.)*
  - **`BabyView IMU v1.0` (Redivis `e7we-asyc0tmc7?v=1.0`):** **`4,685` GoPro GPMF telemetry files across `32` subjects**, providing merged `~200 Hz` `imu_combined.csv` (`ACCL`, `GYRO`, `GRAV`) plus orientation quaternions (`CORI`/`IORI`) in camera-body axes, with **zero GPS** and **zero video/audio**.
  - **Real noise profile:** Only **~12%** of utterances are referentially aligned (`A_ViT-B/16 = 0.012` JSD vs. `COCO-MC+` `0.916`); `WhisperX` transcripts carry **`35%` overall WER (`56%` on key child)**, which makes raw non-transcript audio (object impacts, infant-directed prosody, pause boundaries) a genuine test of non-lexical acoustic grounding rather than a clean caption trick.

### Why Regime A Executes First
1. **Immediate public comparability:** `EgoBabyVLM` (`arXiv:2605.19130v1`) and `BabyZWM` (`arXiv:2604.10333v3`) already established exact, independently verified baselines on `BabyView 2025.1`. Breaking `~50%` chance on `Machine-DevBench` or improving `BabyZWM`-style flow/depth when `IMU` is unplugged is an indisputable, non-self-graded benchmark gain.
2. **Zero synthetic-sandbox circularity:** Unlike Phase 2's 630-clip GRAB sandbox (100% aligned speech, 7 shared rooms, `24°` telephoto gaze crop), `BabyView 2025.1` already contains real clutter, real ~88% unaligned chatter, and real continuous head motion.
3. **Fast pre-training signal check (Rung 0):** Before spending a single H100 training week, we can run fast data-only diagnostics (`-5s` to `+5s` non-wrapping lag curves of `IMU` stillness, residual visual flow `Flow − IMU`, and raw acoustic energy) to test whether physical signals peak causally around naming moments.
4. **Keeps Regime B uncoupled and evidence-led:** Running Regime A pilots first lets our real-video findings inform which physical/tactile gap truly needs Regime B.

### What Claims Regime A Supports—and Its Honest Boundary
- **Claims Regime A CAN test cleanly:**
  1. **Self-motion carving (`Video + ΔIMU` → unplugged `Video`):** Does predicting `K`-frame visual transitions conditioned on `1D-Conv(200 Hz IMU Δa)` improve unplugged optical flow (`TAP-Vid-DAVIS`), relative depth (`UniQA-3D`), object segmentation (`SpelkeBench`), and intuitive physics beyond matched continuous `Video-only`, `Optical-Flow-only`, `Placebo Noise`, and `Time-Shifted` controls?
  2. **Acoustic event & prosodic grounding (`Video + Raw Audio` / `Video + IMU + Raw Audio`):** Does cross-predicting raw audio (`Game ④`) help segment events/words and transfer after audio is unplugged?
  3. **Breaking the `~50%` grounding wall (`Machine-DevBench` & `DevBench`):** Does world-carved vision + `Causal Norton` lift zero-web-data acquisition slopes above `BabyView-CLIP+` (`53.6%`) and `BabyView-LLaVA` (`50.5%`) *with `IMU` and raw audio unplugged at test time*, without harming `BERT`/`GPT-2` grammar?
- **Honest Boundary (What Regime A CANNOT test):**
  - `BabyView 2025.1` has **no cutaneous touch, no wrist load/force, no eye-tracker, and no active closed-loop exploration**. As `BabyZWM` (p. 7) explicitly acknowledges, passive head-cam video cannot test truly non-visual properties like **mass/weight, hardness, friction, or active vs. yoked passive motor agency**. Those belong strictly to **Regime B**.

![Empirical Baseline Evidence](figures/egobabyvlm_baselines.png)

*Figure 1 — Quantitative baseline anchor for Regime A (all numbers verified from primary tables in `EgoBabyVLM` `arXiv:2605.19130v1` and `BabyZWM` `arXiv:2604.10333v3`): (A) Passive 1-fps `BabyView-CLIP+` (`53.6 ± 1.5%`) and `BabyView-LLaVA` (`50.5 ± 3.4%`) stall near `50.0%` chance on `Machine-DevBench` (`A_ViT-B/16 = 0.012`), while unimodal vision collapses under `LLaVA` (`45.1% → 36.7%`). (B) Continuous asymmetric prediction (`BabyZWM`) solves optical flow (`61.6%` / `65.0%` 2-frame / `70.1%` full-video vs. `Baby V-JEPA2-L` `21.5%`), depth (`94.2%` / `89.3%` vs. `68.0%`), and physics (`94–95%` MSE, `98–99%` LPIPS vs. `37%`), with Panel B-Inset confirming asymmetric `0–90%` masking drives that advantage (`52.6%` feature-NN flow vs. `12.7%` under `45–45%` symmetric masking).*

---

## 3. Regime B (Candidate Physical/Tactile Regimes — Open Options Compared, NOT Locked)

### Why a Separate Regime B Is Necessary
Suppose Regime A succeeds: head `IMU` helps carve 3D geometry and parallax out of shaky video, lifting `Machine-DevBench` above `53.6%`. Even then, one major developmental claim remains untested: **how do embodied senses unlock non-visual physical concepts (mass, hardness, elasticity, friction, active contact) where vision alone hits a physical wall?**

Because no single 2026 dataset has real infants, real touch/force, real agency, and external credibility all at once ([`design.md` Section 5](design.md#5-training-data--regimes-open--leaning-toward-option-2)), we keep **Regime B deliberately OPEN** across three explicit candidate paths until Regime A pilots complete:

| Dimension | Option B1: Third-Party Real Tactile Video (`Octopi` / `VTV`) | Option B2: Third-Party 3D Embodied Physics (`MIMo v2` / `ThreeDWorld` / `BEHAVIOR`) | Option B3: Rebuilt Confound-Free Controlled Physical Sim |
|---|---|---|---|
| **Core Data & Sensors** | Real human hand–object manipulation paired with high-resolution visuo-tactile gel sensors (`GelSight` / `Octopi` / `VTV-LLM`: visually identical avocados, hardness, friction, elasticity). | **`MIMo v2`** (`trieschlab/MIMo v2.0.0`, MuJoCo 3): growing 0–24 mo body (44/88 DoF), full-body normal+shear touch skin, joint proprioception, vestibular IMU, binocular log-polar foveation, 5 ms delays (`Toys4K` rooms); or **`ThreeDWorld`/`BEHAVIOR`** household physics. | Re-engineered physical manipulation testbed built specifically to fix every Phase 2 confound before any run launches. |
| **Non-Visual Physics (`BabyZWM` p. 7 wall)** | **Yes — real physical touch** (sub-millimeter deformation, slip, hardness, ripeness). | **Yes — simulated physical forces** (exact mass, normal/shear contact force, joint torque, friction). | **Yes — simulated physical forces** (mass, force, contact, unseen object materials). |
| **Active vs. Yoked Passive Control** | **Limited** (prerecorded human demonstrations; cannot cleanly intervene to run yoked active vs. passive motor pairs). | **Full** (true motor efference copy vs. passive replay / yoked twins with identical sensory statistics). | **Full** (exact active/yoked motor commands + controlled `0% → 100%` alignment-noise sweeps). |
| **Infant / Naturalistic Speech** | **No** (descriptive physical-property language/QA; careful audit needed against RGB-derived labels like `TVL`/`Touch100k`). | **`MIMo v2` has ZERO audition/speech** (would require paired non-circular speech or restricting to pre-linguistic concept/causal-physics prerequisites). | Synthetic/controlled speech (risks looking like a self-graded sandbox unless strict unseen-entity splits & external protocols hold). |
| **Required Confound Fixes / Credibility Bar** | **High external credibility** (third-party data & benchmarks; verify zero RGB-only leakage). | **High external credibility** (third-party simulator; avoids "custom toy sim" skepticism). | **Must be earned:** zero `24°` telephoto gaze zoom (matched wide-angle crops only), zero room/video split overlap (fix `7/7` shared rooms & `661/749` shared clips), strictly causal windows (no `±5s BiGRU`), `0%→100%` noise sweep. |
| **Current Decision Status** | **OPEN — Candidate** | **OPEN — Candidate** | **OPEN — Candidate** |

> **Selection Rule (No Premature Lock):** Regime B stays **unlocked** until Regime A Rungs 0–2 produce real-world empirical numbers. If Regime A shows `Causal Norton` + predictive carving needs controlled `0%→100%` alignment-noise sweeps and yoked motor efference copy to pinpoint failure thresholds, **Option B2 (`MIMo v2` / `TDW`)** or **Option B3** rises in priority; if Regime A's bottleneck is specifically **non-visual material semantics** (hardness/mass/elasticity with real visual correlates like squeeze deformation or lift-lag), **Option B1 (`Octopi`/`VTV`)** provides the cleanest real-sensor test.

---

## 4. Experiments, Baselines, Controls & 5-Rung Verification Ladder

Every model in our experimental matrix is held to the **Fairness Contract**:
- **Matched unique experience:** All slopes are plotted against **unique hours / clips of recorded experience** (`10% → 25% → 50% → 100%` nested prefixes), never mismatched epoch counts.
- **Matched capacity & compute:** Identical visual backbone family, identical **active FLOPs per token**, identical participant/recording-disjoint splits, identical seeds (`≥3–5` seeds), symmetric dev-only hyperparameter tuning, and **zero web pretraining** in the developmental track.
- **Matched `K`-frame horizon:** Our internal continuous `Video-only` baseline runs the exact same `K`-frame (`K = 4–8`, canonical `K = 6`) Causal 3D-RoPE ViT + `LeJEPA + SIGReg + SADL` + `Causal Norton` pipeline (just without extra sensors), alongside the published `K = 2` `BabyZWM` reference.
- **Matched frame-view & step budget (`1,536` frames/step):** At canonical batching (`32` stretches × `8` clips × `6` frames = **`1,536` frame views/step** vs. `babyview-dino-vitb16`'s `512` and `BabyZWM`'s `1,024`), **`20,000` steps = `30.72M` frame views** (`~8.6` views/frame on the `10%` / `66 h` slice, matching Stanford's ~10 views/frame density and aligning 1-to-1 with `BabyZWM`'s published `30,000`-step curve point while already exceeding `EgoBabyVLM`'s `468K` 1-fps pairs). All controls and ablations run fast `20,000`-step schedules (evaluated across `step_0002000 … step_0020000` against `BabyZWM`'s `5k–200k` step curve at matched frame views), while final `100%`-tier flagship vision runs extend only the top finalists (`real_imu` vs. `video_only`) to **`~67k–133k` steps** (`102.9M–204.3M` frame views, matching full `200k`-step `babyview-dino-vitb16` / `BabyZWM` budgets).

### 4.1 External Published Baselines (Anchored to Primary Numbers)
1. **`EgoBabyVLM` (`arXiv:2605.19130v1`, `BabyView 2025.1`):**
   - `Machine-DevBench` (`10` tasks: `2` Lexical [`Noun`, `Adj.`] + `8` Grammatical [`Subj-Verb`, `Subj-Adj`, `Neg.`, `Subj-Obj.`, `Prepos.`, `Compar.`, `Count`, `Relative`], all **`Chance = 50.0%`**):
     - `BabyView-CLIP+`: **`53.6 ± 1.5%`** overall (`53.4%` Lexical: `52.0%` Noun, `54.8%` Adj.; `53.8%` Grammatical).
     - `BabyView-LLaVA`: **`50.5 ± 3.4%`** overall (`51.2%` Lexical: `48.7%` Noun, `53.7%` Adj.; `49.7%` Grammatical).
     - Unimodal Vision (`Chance = 2.8%` overall): `BabyView DINOv2` no-FT **`45.1%`** → `CLIP+` `44.4%` → `LLaVA` **`36.7%`** (vs. web `DINOv2-B/14` `59.9%`, `CLIP-B/16` `60.6%`; `COCO-MC-LLaVA` collapses under `shuf75%` to **`18.3%`**).
     - Unimodal Language (`Chance = 50.0%`): `BERT` no-FT **`72.4%`** → `CLIP+` `71.4%`; `GPT-2` no-FT **`58.8%`** → `LLaVA` **`54.6%`** (`COCO-MC` `LT-Swap` drops `80.44% → 65.53%`).
     - `DevBench` (`Chance = 37.5%` agg): `CVCL` `34.7%`, `BabyView-CLIP+` `40.7%`, `BabyView-LLaVA` `39.8%`, `COCO-MC-CLIP+` `63.3%`.
     - Curated / Web Scale Reference Bounds: `COCO-MC-CLIP+` `66.5%` (`shuf100%` `48.8%`), `COCO-MC-LLaVA` `61.9%` (`shuf100%` `49.4%`), web `CLIP-L` `78.8%`, `Gemma 4` `83.8%`, `PE-Core-B` `88.6%`, `LLaVA-v1.6-Mistral-7B` `93.4%`.
   - *(Scale Reference from `BabyView Scaling`, `arXiv:2610.31842v1`, `4AFC`, `25%` chance: `OTS-304M` reaches `81.6%` unfiltered vs. `88.8%` on Gemini-aligned frames.)*
2. **`BabyZWM` (`arXiv:2604.10333v3`):**
   - `BabyZWM-170M` / `-1B` vs. `Baby V-JEPA2-L` (`BabyView`): Optical flow (`TAP-Vid-DAVIS`) **`61.6%` / `65.0%` 2-frame (`70.1%` full-vid)** vs. **`21.5%`**; Relative depth (`UniQA-3D`) **`94.2%` / `89.3%`** vs. **`68.0%`**; Segmentation (`SpelkeBench` mIoU) **`0.496` / `0.500`** vs. **`0.373`**; Intuitive physics **`94%` / `95%` MSE (`98%` / `99%` LPIPS)** vs. **`37%`**.

### 4.2 `Q4` Anti-Shortcut Control Matrix (Closing Every Loophole)
A score gain is scientifically meaningless until it survives every control capable of faking it:

| Control Arm / Check | Exact Mechanism Tested | Shortcut / Illusion It Eliminates |
|---|---|---|
| **1. Factorial Sensory Cells** (`V`, `V+IMU`, `V+Audio`, `V+IMU+Audio`; Regime B: `V`, `V+Touch/Force`, `V+Active`) | Isolates each extra modality alone and in combination against matched `Video-only`. | Prevents missing-cell attribution ambiguity (e.g., Phase 2 never ran `V+B` without gaze). |
| **2. Optical-Flow-Only Control** | Feeds pure visual optical flow into the Predictor's `Δa` slot instead of real `200 Hz IMU`. | Proves real vestibular/head `IMU` adds true self-motion decomposition rather than acting as a crude frame-difference motion filter. |
| **3. Placebo / Noise Sensor** | Feeds matched-statistics (`μ, σ`, token budget) content-free Gaussian noise into the exact same Predictor `Δa` slot. | Eliminates the `Darcet et al.` (register tokens) / `Goyal et al.` (`<pause>` tokens) extra-compute & regularization illusion. |
| **4. Non-Wrapping Linear Time-Shift / Yoked Control** | Shifts `IMU`/sensor streams linearly across non-overlapping time offsets (or swaps across yoked sessions) without circular wraparound. | Preserves exact sensor marginals while breaking physical synchrony—and avoids the `Harris (2021)` circular-shift drift artifact. |
| **5. Strictly Causal Pre-Onset Windows** | Hard mask `S[clip > word_time] = -∞` inside `Causal Norton` + causal `3D-RoPE` visual attention. | Keeps 100% of parent follow-in naming (child reaches/looks first, parent names) while completely blocking post-word reactive head-turn leakage. |
| **6. `2×2` Cue-Withdrawal Factorial** | Evaluate both `(Trained ±Cue) × (Tested ±Cue)` across Regime A & Regime B. | Separates *live online readout crutches* from *permanent representation transfer* left inside Vision/Language after unplugging. |
| **7. `0% → 100%` Alignment-Noise Sweep** | Smoothly dial pair-shuffling / sensor jitter (`0%, 25%, 50%, 75%, 100%`) as a bridge to real ~12% alignment. | Pinpoints the exact signal-to-noise breakdown threshold instead of guessing why a model jumped from clean sim to wild video. |

### 4.3 The 5-Rung Verification Ladder (Fail Fast, Escalate Causally)

1. **Rung 0 — Pre-Training Signal Reality Check (Data-Only, Fast):**
   - Before training a single Transformer, measure `200 Hz IMU` stillness/angular velocity, residual visual motion (`Optical Flow − IMU`), raw audio impact transients / $F_0$ prosody, and `WhisperX` silence/babble error rates across `BabyView` utterances using **non-wrapping linear lag curves (`-5s` to `+5s`)**.
   - *Go/No-Go Check:* Confirm real `IMU` and audio features peak causally around naming/contact events and drop toward baseline under non-wrapping lags—and audit the "mom's talking face" failure mode (`IMU` still while speech is purely social rather than object-directed).

2. **Rung 1 — Unplugged Vision & World-Dynamics Upgrade:**
   - Train matched `Video-only` (`K`-frame Causal 3D-RoPE + `LeJEPA + SIGReg + SADL`), `+ΔIMU`, `+Optical Flow`, `+Placebo Noise`, and `+Time-Shifted IMU` from scratch on `BabyView 2025.1`.
   - **Unplug `IMU` completely at test time** (deleting the Predictor) and evaluate `TAP-Vid-DAVIS` optical flow, `UniQA-3D` depth, `SpelkeBench` segmentation, and intuitive physics, alongside linear/attentive object probes.
   - *Go/No-Go Check:* `+ΔIMU` (unplugged) must beat `Video-only`, `+Placebo`, and `+Time-Shift`—and clarify whether it improves on `+Optical Flow`.

3. **Rung 2 — Language Acquisition Slopes, `EgoBabyVLM` Grounding & Pilot Checks 1–3:**
   - Train across **`10% → 25% → 50% → 100%` unique `BabyView` hours** (recording- and child-disjoint splits) across `V`, `V+IMU`, `V+Audio`, `V+IMU+Audio`, and controls.
   - Evaluate with **all extra cues unplugged** on:
     - `Machine-DevBench` (all 10 tasks + lexical vs. grammatical slopes) & `DevBench`;
     - Unimodal language grammar safety (`Zorro`, `LongTail-Swap`, `BERT`/`GPT-2` probes — verifying zero grammar drop from Track 2 `L_LM`);
     - **Ablation of `Causal Norton` Dustbin vs. uniform `InfoNCE`**;
     - **Pre-Registered Pilot Check 1:** Dense `LeJEPA + SIGReg + SADL` vs. `+ Lightweight Pixel-Patch Anchor` on flow/edges + grounding;
     - **Pre-Registered Pilot Check 2:** Core `Forward + Track` vs. `+ Game ③ Inverse (predict Δa)` on `Real IMU` vs. `Video-only`;
     - **Pre-Registered Pilot Check 3:** `Causal Norton` dustbin rejection audit split by **word-frequency buckets** (top-20 frequent vs. medium vs. rare) to verify ~12% alignment filtering does not starve rare concrete words.

4. **Rung 3 — Regime B Non-Visual Physical & Tactile Causality:**
   - Once Regime B is selected from the open candidates in Section 3, deploy the **exact same** Factorized Predictive architecture (with a dedicated `Tactile`/`Force` encoder in the Predictor cross-prediction loop and `0% → 100%` alignment-noise sweep) on **entity-, object-, and room-disjoint splits** to test non-visual properties (mass/weight, hardness, friction, active vs. yoked passive motor agency) via the full `2×2` cue-withdrawal matrix.

5. **Rung 4 — `Q5` Causal Mechanistic & Statistical Proof:**
   - **Model Stitching:** Freeze `+ΔIMU`-shaped Vision Encoder and stitch it via a tiny linear bridge into `Video-only`'s frozen Language Head (plus reverse stitch `Video-only Vision → +ΔIMU Language Head` and random-encoder control). If `+ΔIMU` Vision immediately boosts `Video-only`'s Language Head, the gain is causally proven to live inside the upgraded visual representation.
   - **Checkpoint Emergence Trajectories:** Save checkpoints across training (`10%…100%`) and verify whether internal visual object/motion stability (`Rung 1` metrics + representation rank/isotropy) emerges *before* `Machine-DevBench` language-grounding slopes diverge.
   - **Rigorous Statistical Guardrails:** Report **clustered confidence intervals** adjusted for recording/child/utterance correlation (`Miller 2024`, avoiding naive ~3× overconfident bars) + stratified bootstrap / IQM across seeds (`Agarwal et al.`); verify **Minimum Detectable Effect (`MDE`)** power prior to interpreting small tasks; and run **equivalence testing (`TOST`) + Bayes Factors** on null controls (`Placebo`, `Time-Shift`, and `Grammar Safety`) so non-differences represent genuine evidence of absence rather than underpowered noise.

![Experimental Roadmap and Controls](figures/experimental_roadmap_controls.png)

*Figure 2 — Integrated roadmap and control design: (A) Regime A (`BabyView 2025.1` + `200 Hz IMU` + audio) executes first, while Regime B options (B1 third-party tactile video, B2 third-party 3D physics, B3 confound-free rebuilt sim) stay explicitly open; (B) Sequential 5-rung verification ladder paired with all six `Q4` anti-shortcut control arms under matched hours, FLOPs/token, splits, and seeds.*

---

## 5. Redivis `BabyView IMU v1.0`, UTD Juno Audit & Databrary `#15815` DMSP Staging Plan

### 5.1 Step-by-Step Access: Redivis `Stanford Data Farm → BabyView IMU v1.0`
- **Primary DOI & URL:** `10.57761/vgr3-4g59` → [`https://stanford.redivis.com/datasets/e7we-asyc0tmc7?v=1.0`](https://stanford.redivis.com/datasets/e7we-asyc0tmc7?v=1.0) (`v1.0` matches `BabyView 2025.1`: **`4,685` files, `32` subjects**; `?v=1.2` corresponds to `BabyView 2026.1` with `14,487` files, `51` subjects).
- **Join Key & Schema:** Files follow `{subject_id}_{date}_{session}_{unique_video_id}_metadata_imu.zip`; `unique_video_id` joins 1-to-1 to Databrary `BabyView` recordings via the `recordings` metadata table (which explicitly flags `imu_available = false` for headlight-cam or failed extractions). Each archive carries merged `~200 Hz` `imu_combined.csv` (`ACCL`, `GYRO`, `GRAV`) plus `CORI`/`IORI` orientation quaternions, camera-body axes, zero GPS, and zero video/audio.
- **Verified Access Steps:**
  1. Confirm institutional Databrary Access Agreement + IRB coverage (`IRB-26-590`, Project `#15815`, already active for PI Dr. Yi Ding and Affiliate Rishi Simhadri) and review [`babyview-project.github.io/data-use/`](https://babyview-project.github.io/data-use/).
  2. Sign in to [`https://stanford.redivis.com`](https://stanford.redivis.com) (or `redivis.com`) with an institutional/academic researcher account.
  3. Open [`e7we-asyc0tmc7?v=1.0`](https://stanford.redivis.com/datasets/e7we-asyc0tmc7?v=1.0) (or search `"BabyView IMU"` in **Stanford Data Farm**).
  4. In the right-hand access panel (*Overview / Metadata / Sample / Data*), click **`Apply for access`** and complete the research-use form and Data Use Agreement terms.
  5. Once approved, export the `recordings` table and bulk-download the IMU archives via the browser or authenticated `redivis` Python/CLI API directly to restricted UTD storage (never into the public Git repository or unapproved directories).

### 5.2 UTD Juno Storage Audit (`2026-12-28 UTC` Read-Only) & Official Policies
All disk usage numbers below were measured read-only on `juno-l-02` (`mfsgetquota -H`, `mfsdirinfo`, `df -h`, `du -sh`) using consistent decimal SI TB units (`1.0 TB = 1,000 GB`, `1.1 TB = 1,100 GB`, `30 TB = 30,000 GB` — matching MooseFS `mfsgetquota -H` percentages `908 / 1,000 = 90.78%` and `867 / 1,000 = 86.70%`) and cross-checked against official UTD Juno documentation (`guides.hpc.utdallas.edu/juno/`) and UTD HPC staff emails (`dal503972@utdallas.edu`):

| Filesystem / Path | Perms / Group | Live Used | Soft / Hard Quota (SI) | Replicated / Backing | Backup & Retention Policy | Critical Audit Finding |
|---|---|---:|---:|---|---|---|
| **Home** (`/home/dal503972`) | `drwx------` (`dal503972:sn`) | **55.0 GB** | **50.0 GB** (`109.88%`) / **55.0 GB** (`99.89%`) | Io MooseFS (`3×`, `165 GB` real) | **Daily** backup; 7-day grace | **CRITICAL — `0.11%` below hard lock.** Driven by `.cache/` (`42.56 GB`: HF `18.47 GB`, pip `12.48 GB`, uv `10.28 GB`, torch `1.24 GB`) + `.conda/` (`10.75 GB`). |
| **Work** (`/work/dal503972`) | `drwx------` (`dal503972:sn`) | **908 GB** | **1.0 TB** (`1,000 GB`, `90.78%`) / **1.1 TB** (`1,100 GB`, `82.53%`) | Io MooseFS (`2×`, `1.8 TB` real) | **Daily** backup (`1.7M / 3.0M` inodes) | Holds 11 legacy dirs (`phase4_public` `190.25 GB`, `nursery` `143.44 GB`, `phase4_restricted` `140.20 GB`, `nursery_u1` `111.73 GB`, `embodied_phase3` `111.54 GB`, etc.). **Full `BV-main` is NOT staged here.** |
| **Group** (`/groups/yding`) | `drwxrws---` (`root:yding`) | **867 GB** | **1.0 TB** (`1,000 GB`, `86.70%`) / **1.1 TB** (`1,100 GB`, `78.82%`) | Io MooseFS (`2×`, shared w/ G2) | **Daily** backup | **Shared lab-wide (`yding`)** holding other lab members' files (`0` `dal503972` dirs). **Do NOT place single-investigator DMSP data here without dedicated restricted group isolation.** |
| **Scratch** (`/scratch/juno/dal503972`) | `drwx------` (`dal503972:sn`) | **~55 MB** | **30 TB** (`30,000 GB`, `<0.01%`) | Weka (`321T / 401T`, `81%`) | **Never backed up; 30-day purge** | Active batch I/O only (`copy in → compute → copy out → clean up`). |
| **Node-local** (`$TMPDIR` / `/lwork`) | Local disk | `52 KB` (`juno-l-02`) | `879 GB` (`juno-l-02` SSD); `480 GB` CPU nodes | Local NVMe/SSD | **Wiped at job end** | Fastest I/O for epoch-level small files; reuse `scripts/juno/stage_caches.py`. |
| **Saturn** *(external NAS)* | PI-sponsored SMB/NFS | — | **10 TB** Starter / **20 TB** Extended / **30 TB** High Activity | Dell Isilon/PowerScale | Enterprise redundancy | Intended for active multi-TB datasets exceeding Juno's 1 TB `work` quota; mountable via NFS on request. |

**Mandatory UTD HPC Operational & Policy Rules (Verified from Staff Emails & Online Docs):**
- **Scratch 30-day purge & `touch` ban (Rajesh Rao, Director of HPC Operations, `2026-08-25`):** Shortened scratch retention from the May 2025 doc's 45 days to **30 days** effective September 2026, and warned explicitly: *"DO NOT implement techniques such as 'touch' to keep file time stamps updated to bypass retention rules. Any such occurrence will result in potential access suspension."* Earlier notice (**`2026-08-21`**) reiterates scratch is **never backed up**, directing persistent data to `~`, `~/work`, or `/groups/<pi-name>`, and **`2026-08-20`** announced the Research Computing User Portal (`https://portal.hpcre.utdallas.edu/`).
- **Gradual GPU scaling & A30/H100 benchmarks first (Khalid Sarwar Warraich, Director of HPC Facilitation, `2026-07-24`):** Account provisioning requires running **benchmarks on A30 and H100 GPUs first** to establish efficient GPU utilization before scaling up.
- **Login limits, Slurm defaults & GPUs (Khalid Sarwar Warraich `2026-04-01`, `2026-04-02`, `2026-07-09`, `2026-10-02` & official `hardware/` docs):** **8 GB** hard memory cap on login sessions; up to **100 queued jobs** (`4` running concurrently per FAQ), **64 GB** default node RAM unless `--mem=xxGB` is specified (`>375 GB/node` requires contacting staff); `2-day` max walltime across `h100` (`3` nodes incl. `4×H100 80 GB NVLink` on `g-04-02`, `2×H100 94 GB NVL`, `1×H100 94 GB NVL`), `h200` (`26` nodes × `2×H200 NVL 141 GB` added July 2026), and `a30` (`4` nodes × `2×A30 24 GB`).
- **Prohibited Technologies (Khalid Sarwar Warraich `2026-10-05`):** Texas state law prohibits PRC-developed software/AI models (e.g., DeepSeek) on UTD HPC systems.
- **Juno Encryption Gap (`guides.hpc.utdallas.edu/juno/getting-started/storage/`):** Official UTD documentation states verbatim: *"Data is not stored in encrypted form on Juno. If your data requires encryption, you must encrypt it yourself."*

### 5.3 Databrary Project `#15815` DMSP Rules & Compliance Checklist
From `Databrary 15815 Data Management and Sharing Plan.docx` (PI **Dr. Yi Ding**, Affiliate **Rishi Simhadri**, **`IRB-26-590`**, contract **`08/03/2026 – 08/02/2028`**, **`4,610` recordings / `~868 h` / planning ceiling up to `15 TB`**):
1. **Public vs. Strictly Withheld Boundary:** Code, preprocessing rules, configs, docs, and non-sensitive aggregate benchmark scores may be released after PI review. **Raw recordings, audio, extracted frames, verbatim speech, participant metadata, detailed file/asset manifests, and credentials are strictly withheld.** Features and trained model weights remain restricted pending separate disclosure-risk review (matching BabyView's gated Hugging Face policy). **Zero upload of controlled data or excerpts to public code, AI, or external model services.**
2. **Owner-Private / Restricted Isolation:** Controlled source files and participant-level derivatives must live in clearly labeled, **owner-private (`drwx------`) or project-restricted** Juno allocations—**never** inside shared group space (`/groups/yding` is `drwxrws---`) without a dedicated restricted UNIX group.
3. **Mandatory Pre-Staging Verification (`hpc@utdallas.edu`):** Before transferring `BV-main` MP4s onto UTD storage, verify with HPC@UTD: **(a) named access permissions**, **(b) encryption at rest** (closing Juno's unencrypted default via encrypted filesystem/containers or verified Saturn/HPC controls), **(c) access logging**, and **(d) backup & restore procedures**.
4. **Scratch & Quarterly Reviews:** `~/scratch` is unbacked and purged on a 30-day cycle—verify outputs in backed-up persistent storage before clearing temporary copies, and log **quarterly access & storage compliance reviews** (plus onboarding, departure, pre-release, and closeout) inside restricted project storage.

### 5.4 Proposed Read-Only Cleanup & Data-Staging Plan (Zero Changes Executed Here)
1. **Immediate `/home/dal503972` Emergency Relief (frees `~53 GB` → drops `/home` from `99.9%` hard limit to `<3 GB`):**
   - Run `pip cache purge` and `uv cache clean` (reclaims **`22.76 GB`** and `~50k` inodes cleanly).
   - Move `.cache/huggingface` (`18.47 GB`), `.cache/torch` (`1.24 GB`), and `.conda` (`10.75 GB`) to `/work/dal503972` (after freeing space there) and export `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `CONDA_PKGS_DIRS` in `~/.bashrc`.
2. **User-Approved `/work/dal503972` Reclamation (currently `908 GB / 1,000 GB` [`1.0 TB` SI]):**
   - After explicit user review, archive or prune superseded legacy workspaces (`phase4_public` `190.25 GB`, `nursery` `143.44 GB`, `embodied_phase3` `111.54 GB`, `synthetic-video-phase4-public` `77.82 GB`, `interactmove_intermimic` `61.15 GB`, `nursery-step7` `52.73 GB` — up to **`~637 GB`** reclaimable), while preserving `nursery_u1` (`111.73 GB`), `nursery_babyllava_gb`, and `egobabyvlm_clip_plus` (`17.66 GB`).
3. **Request `10–30 TB` Saturn / Restricted Allocation & Stage in Sharded Epochs:**
   - Because `BV-main` (several TB up to `15 TB`) exceeds `/work`'s `1.0 TB` (`1,000 GB`) quota and Juno lacks default encryption at rest, request a PI-sponsored **Saturn** allocation (`10–30 TB`) or expanded restricted Juno allocation via `hpc@utdallas.edu` and complete the 4 DMSP pre-staging checks first.
   - Once cleared, run initial A30/H100 efficiency benchmarks (`2026-07-24` staff requirement), stage active training shards into `~/scratch` (`30 TB` / `30,000 GB` Weka, active `<30` days, zero `touch`), copy epoch working batches to compute-node **`$TMPDIR` / `/lwork`** (reusing the `scripts/juno/stage_caches.py` atomic staging + `SIGTERM` cleanup pattern), and write checkpoints back to backed-up **`~/work`** (`drwx------`).

![UTD Juno Storage Quotas and Capacity Gap](figures/juno_storage_quotas.png)

*Figure 3 — Live UTD Juno storage audit (`2026-12-28 UTC`) vs. `BabyView 2025.1` scale: (A) `/home/dal503972` sits at `109.9%` soft / `99.9%` hard quota (`0.11%` from write lock), `/work` at `90.8%`, and shared `/groups/yding` at `86.7%`; (B1) `~53 GB` in `/home` caches and up to `~637 GB` of legacy `/work` workspaces are reclaimable after approval; (B2) `BabyView 2025.1` (`~868 h`, up to `15 TB` DMSP ceiling) requires PI-sponsored Saturn (`10–30 TB`) or expanded restricted storage plus DMSP encryption verification.*

---

## 6. Code Reuse vs. From-Scratch Advice & Repository Audit

### 6.1 Grounded Module-by-Module Reuse Map (`docs/design.md` Section 4)
Phase 1 (`nursery/learner/`, `nursery/simulator/`, `nursery/speech/`, `configs/`) and core `tests/` remain preserved on `main` as historical infrastructure and regression reference. Inside the new predictive architecture, only genuinely clean, confound-free engineering primitives carry forward:

| Existing Module / Asset | Verdict | Exact Technical Rationale |
|---|---|---|
| `nursery/common.py` | **Reuse as-is** | Provides `REPO` and `_output_directory()` git-ignored safety guard. |
| `scripts/juno/stage_caches.py` | **Reuse pattern / adapt** | Node-local `/lwork` NVMe staging (`local_free()`, `ExitStack`, `SIGTERM` handling) applies directly to Juno H100/H200 Slurm runs; strip `U1–U3` task CLI assumptions. |
| `nursery/learner/losses.py` (`weighted_nce`) | **Reuse `weighted_nce`; replace `soft_pool`** | Symmetric `InfoNCE` helper is sound; `soft_pool` is superseded by `Causal Norton` Partial Optimal Transport + percentile dustbin + causal mask `S[clip > word_time] = -∞`. |
| `nursery/learner/embed.py`, `acquisition_data.py`, `evaluate.py` | **Reuse engineering patterns only** | Reuse `sha256` provenance manifests, atomic `.partial` writes, and entity-disjoint split validation (`_source_keys`). Do NOT reuse GRAB/`s8` parquet schemas or frozen `dinov2-base` `16×16` grid assumptions for Regime A continuous video. |
| `nursery/unified/{train,evaluate,u2_data,u4_eval}.py` | **Write from scratch (reuse `choice_credits` pattern only)** | `u2_data.py` and `u4_eval.py` are GRAB-synthetic specific; `train.py` and `evaluate.py` wrap the old 3-stream `Soft-MIL` protocol. Only the split-credit tie-breaking helper `choice_credits(..., atol=1e-6)` (`nursery/unified/evaluate.py:65-70`) is worth reusing. |
| `nursery/simulator/`, `nursery/speech/`, `configs/` | **Preserved on `main`; do NOT use for Regime A** | Preserved untouched on `main` for Phase 1 regression. Never used for `BabyView` Regime A; if Regime B later selects Option B3, it must eliminate the `24°` Blender telephoto zoom (`closeup.py`) and `7/7` room overlap first. |
| `nursery/unified/model.py` (`UnifiedEmbodiedLearner`) | **Write from scratch** | Hard-wired 3-stream `[vis, temp, body]` `Soft-MIL` + shared-projection `24°` close-up + `0.2 L_LM` visual prefix sharing. Cannot support `Causal 3D-RoPE ViT`, Predictor-only `IMU Δa`, `LeJEPA + SIGReg + SADL`, or `Causal Norton`. |
| `nursery/unified/sensory.py` (`StaticVisionGaze`, `TemporalVideoStream`, `BodyStream`) | **Write from scratch** | `±5s` `BiGRU` is non-causal (would leak post-word reactive gaze on real `BabyView` video); `BodyStream` reads center `states[:, 5]` at test time rather than shaping vision during pretraining. |
| `nursery/unified/language.py` (`CausalLanguage`) | **Write from scratch (or clean pure-LM subset)** | Strip `prefix`, `prefix_position`, and `ctx_proj` retrieval residual; build clean `Pure Causal LM` (Track 2) + optional separate `Norton`-gated cross-attention decoder. |
| `nursery/unified/baselines.py` (`CLIPGlobal`, `BabyLLaVANursery`) | **Write from scratch for Regime A** | Must match `EgoBabyVLM` (`CLIP+`, `LLaVA`) and continuous `BabyZWM`-style `Video-only` world model at matched `K`-frame horizon and matched active FLOPs/token. |
| `scripts/plot_u3_curves.py`, `docs/results/noun_action_acquisition_curves/plot_curves.py` | **Reuse styling patterns** | High-DPI PNG (`dpi=200`), clean top/right spine removal, chance baselines, CI bars/bands (exemplified by [`scripts/plot_planning_figures.py`](../scripts/plot_planning_figures.py)). |

### 6.2 Repository Git & Hygiene Audit
- **Preserved Phase 1–2 checkpoint on `main` (and `research/unified-architecture` @ `e0081c2d`):** Keeps the complete `U1–U6` unified-learner checkpoint, public showcase figures, `nursery/{learner,simulator,speech,unified}/`, `archive/`, and historical scripts permanently preserved on `main` (alongside `research/embodied` @ `c13380b4`).
- **Clean active branch (`research/embodied-predictive-plan`):**
  - Strips legacy Phase 1–2 modules, synthetic simulator assets, and milestone scripts so the active codebase follows a clean functional layout: `nursery/{data,models,losses,training,eval,analysis}/`, `configs/`, `scripts/`, and mirrored `tests/{data,analysis}/`.
  - Keeps [`README.md`](../README.md), [`docs/motivation.md`](motivation.md), [`docs/design.md`](design.md), **`docs/planning.md`**, [`scripts/plot_planning_figures.py`](../scripts/plot_planning_figures.py), and `docs/figures/*.png` aligned with zero broken relative links.
