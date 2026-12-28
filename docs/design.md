# Nursery — Research Positioning, Design & Decisions Log

> **Purpose:** Living companion to [motivation.md](motivation.md) and [planning.md](planning.md).  
> `motivation.md` holds *why* (the first-principles evidence and failure modes across Q1–Q5).  
> This document tracks **what we are building**—positioning, goals, literature boundaries, and the locked Factorized Predictive architecture (Section 4)—while [planning.md](planning.md) holds the full operational plan, Regime A/B strategy, controls, 5-rung verification ladder, Redivis/Juno/DMSP staging audit, and code-reuse audit.  
> **Nothing marked `Open` remains prematurely locked.**

---

## Status at a Glance

| Area | Current Status | Summary |
|---|---|---|
| **Positioning** | **Mostly Solid** | Embodied self-action/interaction frame (`Sensory Change = Self-Action + World Response`) driving zero-web-data language acquisition and cue-unplugged representation transfer. |
| **Expectations & Goals** | **Solid** | Steeper early slopes, noise survival, non-visual physical grounding, cue-removed transfer, grammar safety, and causal mechanistic proof (`Q5`). |
| **Literature & Precedence** | **Verified (Dec 2026)** | Adjacent pieces exist in silos (`BabyZWM`, `EgoBabyVLM`, `VT-WMs`), but embodied predictive world models → cue-unplugged language acquisition + causal proof is unoccupied. |
| **Architecture** | **Locked (3 Pilot Checks)** | Factorized Encoders (`Causal K-Frame 3D-RoPE Vision` + `Pure Causal LM`; optional `Audio`/`Touch` encoders in v2/Regime B) + 4L Action Predictor (`1D-Conv` on 200 Hz `IMU Δa`) + `LeJEPA + SIGReg + SADL` + `Causal Norton` + Developmental Joint (+ optional `Norton`-gated caption decoder). |
| **Training Data & Regimes** | **Regime A First / Regime B Open** | **Regime A** (`BabyView 2025.1` + `200 Hz IMU` + raw audio) executes first; **Regime B** (`Octopi`/`VTV` vs. `MIMo v2`/`TDW` vs. confound-free physical sim) stays open. See [planning.md §§ 2–3, 5](planning.md). |
| **Baselines & Comparisons** | **Specified (`planning.md § 4`)** | Primary-verified `EgoBabyVLM` (`CLIP+`/`LLaVA`/`DINOv2`/`BERT`/`GPT-2`), `BabyZWM` & matched-`K`/FLOPs `Video-only`, plus all 7 `Q4` anti-shortcut controls. |
| **Experiments & Ladder** | **Specified (`planning.md § 4`)** | 5-rung ladder: Rung 0 lag check → Rung 1 unplugged vision → Rung 2 `Machine-DevBench` slopes + Pilot Checks 1–3 → Rung 3 Regime B physics → Rung 4 `Q5` stitching & stats. |

---

## 1. Positioning

### Core Thesis (Working)
Extra embodied senses beyond plain text and passive 1-fps video—such as self-motion (`IMU`), raw audio (prosody and physical sounds), and touch/force—are **not** extra clue columns voting on a word label, and they do **not** invent grammar on their own.

Instead, they provide the **self-action and physical interaction frame**:

$$\text{Sensory Change} \;=\; \text{Self-Action} \;+\; \text{World Response}$$

- **Head motion (`IMU`) + visual motion (optical flow):** Separating *"I turned my head"* from *"something in the world moved"* isolates stable objects, 3D geometry, and genuine world events inside shaky, messy continuous video.
- **Hand action / touch / force + vision:** Separating *"how my hand pushed/lifted"* from *"how the object resisted or deformed"* unlocks physical properties (mass, hardness, friction, contact) that pure vision cannot observe.

Used through **self-supervised prediction** rather than naive captioning, extra senses carve messy continuous experience into coherent objects, physical events, and learnable moments—**permanently upgrading visual and linguistic representations even after the extra senses are unplugged at test time.**

### What We Are Pushing Back Against (and What We Are Not)
- **Pushing back against:** Treating embodied language learning as *"image captioning on bad data"* (`1-fps frames + text transcripts`, flat fusion losses, extra senses treated as test-time crutches).
- **Not** chasing text-only `BabyLM` leaderboard wins (where text-only engineering tricks dominate and human alignment doesn't correlate with score).
- **Not** building a robot-control VLA policy on top of web-pretrained adult VLMs.
- **Not** going back to `U6` (a tiny, overly clean synthetic sandbox grading its own homework).

---

## 2. Expectations & Goals

### What We Expect to Show (Success Criteria)
1. **Steeper early learning curves (sample efficiency):** Faster acquisition across matched hours/clips of unique experience, not just a single final endpoint.
2. **Survival on noisy, weakly aligned real experience:** Meaningful cross-modal grounding where passive 1-fps VLMs collapse near random chance (~88% unaligned utterances in `BabyView`).
3. **Permanent cue-removed transfer:** Unplugging `IMU`, raw audio, or touch at test time still leaves a stronger vision–language learner than a matched video-only model.
4. **Non-visual physical grounding (in the tactile/physical regime):** Real gains on physical properties (e.g., weight/mass, hardness, contact actions) where vision alone hits a wall.
5. **Grammar safety:** Multimodal/embodied training must **not** degrade unimodal text syntax or visual representations.
6. **Causal mechanistic proof (`Q5`):** Proving *where* and *when* the internal representation changed (model stitching, checkpoints, counterfactual swaps), not telling post-hoc stories from heatmaps or probes.

### Honest Boundaries (What We Do *Not* Expect)
- Extra senses will **not** create syntax from scratch or beat heavily tuned text-only models on pure grammar (`BLiMP`).
- Unplugging touch will **not** let vision guess the weight of a completely motionless opaque object—only properties with real visual/dynamic correlates (lift-lag, grip deformation, motion/depth, object stability).
- Passive recorded video (`BabyView`) can support **action-conditioned prediction** (using recorded head `IMU`), but **cannot** fake true closed-loop exploration or interactive caregiver repair.

---

## 3. Literature & Precedence Map (Verified Through Dec 2026)

| Neighborhood | Key Prior Work | What Is Already Done | What Is Still Unoccupied |
|---|---|---|---|
| **Developmental video world models** | `BabyZWM` (`arXiv:2604.10333`, Stanford, Dec 2026), `Baby V-JEPA2` | Asymmetric 2-frame prediction on continuous `BabyView` video gets strong zero-shot flow (`65–70%`), depth (`94%`), and physics (`95–99%`). Also showed vanilla `Baby V-JEPA2` struggled badly (`21.5%` flow, `37%` physics). | **Zero `IMU`** (had to pin border patches to fake head motion), **zero raw audio**, **zero language**, and p. 7 explicitly admits it **cannot test mass/weight**. |
| **Infant-scale VLMs & benchmarks** | `EgoBabyVLM` (`arXiv:2605.19130`, Meta/Stanford, May 2026), `CVCL` / SAYCam (2025–26) | Standardized zero-web-data `BabyView` benchmark (`Machine-DevBench`, vision, language probes). `CLIP+` and `LLaVA` on frames + Whisper transcripts collapse near **~50% chance**. | No `BabyView IMU`, no raw non-transcript audio, and no continuous embodied world models applied to break the ~50% grounding wall. |
| **IMU / ego-motion visual SSL** | `Agrawal 2015`, `Jayaraman & Grauman 2015/17`; modern `EgoDistill` (2023), `IMU2CLIP` (2023), `V-JEPA 2-AC` (2025/26) | Pre-ViT CNNs proved ego-motion helps vision; modern papers keep `IMU` plugged in at test time (`EgoDistill`), align to frozen CLIP (`IMU2CLIP`), or freeze the vision encoder (`V-JEPA 2-AC`). | **Unanswered:** (1) Does from-scratch `IMU`-conditioned training beat modern video-only SSL (`BabyZWM`) *after `IMU` is unplugged*? (2) Does `IMU` beat optical flow on real `BabyView` naming moments? |
| **Visually grounded raw speech** | `VG-HuBERT`, `AV-HuBERT`, `BabyHuBERT`, `MJEPA` | Raw speech + visuals causes word boundaries and stronger audio representations to emerge and persist after visual removal. | Not paired with continuous embodied world models + `IMU` on `BabyView` / `EgoBabyVLM`. |
| **Tactile & egocentric world models** | `Touch-JEPA`, `VT-WMs`, `TouchWorld`, `Tactile-VLA`, `EgoWM`, `UniWAM`, `Octopi`, `VTV-LLM` (2025–26) | Visuo-tactile and action-conditioned world models capture slip, contact, friction, and mass—mainly for **robotics / VLA control** using web-pretrained VLMs and test-time sensors. | Not tested for zero-web-data developmental **language acquisition**, cue-unplugged representation transfer, or strict causal/mechanistic verification (`Q4`/`Q5`). |

**Precedence takeaway:** Adjacent pieces exist in separate silos, but **connecting embodied action-conditioned world modeling → zero-web-data, cue-unplugged language acquisition with strict anti-shortcut controls and mechanistic proof** has not been done.

---

## 4. Architecture *(Locked — Factorized Predictive `v1` → `v2` / `Regime B`)*

### What We Have Ruled Out (and Why)
- **Phase 2's hand-wired routing (`Soft-MIL` + non-causal `BiGRUs` + `24°` telephoto gaze):** Task-engineered, leaks post-word gaze on real video, had a privileged-pixel confound, and left body as a test-time readout rather than reshaping vision.
- **Naive multimodal fusion / raw-sensor classification:** Concatenating `IMU` or body numbers into a captioning/matching head creates lazy learners and modality interference.
- **Shared Vision–Text self-attention across Encoder Layers `1…L` (full-layer `MoT` on noisy speech):** Even with private FFNs, shared `Attn(Q_text, K_vis) · V_vis` leaks ~88%-unaligned chatter gradients from `L_LM` back into Vision from Step 0 *and* lets Text tokens copy visual clip fingerprints, breaking `Causal Norton`'s contrastive similarity matrix `S(v_i, u_j)`.
- **Vanilla symmetric `V-JEPA2` with EMA heuristics:** `BabyZWM` (`arXiv:2604.10333v3`) showed symmetric masking (`45-45` / `90-90`) and `Baby V-JEPA2` lose sharply on infant dynamics compared to asymmetric temporal factorization (past 100% visible → heavily masked future).
- **Hand-coded `IMU` filtering rules (e.g., `if head_stillness < 0.2`):** Replaced by emergent `Causal Norton` Partial Optimal Transport.
- **Strict 2-Stage freezing Language for half of training:** Unrealistic for infants (who listen to speech from Day 0) and risks visual drift once World Carving turns off.

### Locked Factorized Predictive Design (`v1` → `v2` / `Regime B` With Zero Redesign)

1. **Factorized Separate Encoders (Zero Leakage, Zero Test-Time Shift) + Shallow Predictor:**
   - **Vision Encoder (`Causal Asymmetric K-Frame 3D-RoPE ViT`, `K = 4–8` over ~3–4 s):** Keeps `BabyZWM`'s exact asymmetric secret—past frames `f_1…f_{K-1}` are 100% visible under causal temporal attention, and future frame `f_K` is 90–100% masked (`K = 2` is a direct special case)—while natively encoding 3–4 s clips (`reach → grasp → lift`) that feed straight into `Causal Norton` with no bolted-on pooler. Outputs `H_vis → Projector Z_vis` matching `SADL`'s exact mathematical boundary.
   - **Causal Language Encoder (Pure Text LM, from scratch):** Processes text strictly unimodally (`Track 2: L_LM` from Step 0 → End), guaranteeing 100% grammar safety (`Zorro`, `BLiMP`, `LongTail-Swap`), native unimodal token generation, and zero noisy-video gradient bleed into Vision.
   - **Clean Physical Split for Extra Streams (`Sensory Change = Self-Action + World Response`):**
     - **Self-Action (`Δa`: 200 Hz head `IMU`, hand motor commands) → Predictor-only:** Never enters the Vision Encoder (zero distribution shift when deleted at test time). Inside the Predictor, each `[t, t+Δt]` raw `IMU` strip passes through a tiny continuous **1D-Conv / MLP** (preserving turn trajectory, jerk, and gravity instead of averaging them away).
     - **Extra World-Response Senses (`Raw Audio` in v2, `Touch/Force` in Regime B) → Dedicated Sensory Encoders:** Separate `Audio` / `Tactile` encoders trained via cross-prediction (`Video ↔ Sensor`) inside the Predictor. Unplugging them at test time has zero distribution shift (transferring visual correlates like lift-lag/deformation), while keeping them plugged in enables the full `2×2` factorial and truly non-visual physical properties (Goal 4).
   - **Shallow World Predictor (`4` Transformer layers, deleted at test time):** Takes past `H_vis` + continuous `1D-Conv(Δa)` (+ optional sensory latents in v2/Regime B) + target mask queries to predict masked future latents.
   - **Optional `Norton`-Gated Cross-Attention Decoder (Toggle Add-On — Off in Core Grounding Runs):** Sits cleanly *above* the separate encoders (mirroring `VL-JEPA`, `arXiv:2512.10942`) when video-conditioned caption generation is evaluated. Its next-token loss is multiplied by `Causal Norton`'s alignment weight `w_i` so ~12% aligned clips train grounded generation while ~88% unaligned chatter gets ~0 weight.

2. **Unified Asymmetric Masking Law (Fair 5-Arm Controls First, Inverse as Clean Ablation):**
   - **Core Games (matched identically across all 5 control arms):**
     - **Game ① (Forward):** Keep past `f_1…f_{K-1}` 100% visible, mask `100%` of `f_K`, condition on `Δa` → forces 3D depth, parallax, and physical world response (`Optical Flow = Self-Motion + World Motion`).
     - **Game ② (Visual Track — `BabyZWM` mode):** Keep past `f_1…f_{K-1}` + 10% of `f_K` visible, **hide `Δa`**, predict `90%`-masked `f_K` → keeps the eyes sharp visually without sensors.
     - *(In **v2 / Regime B**, **Game ④** adds masked `Video ↔ Audio/Touch` latent cross-prediction.)*
   - **Game ③ (Inverse — Dedicated Follow-Up Ablation):** Show unmasked transition, hide `Δa`, predict `Δa` → directly punishes `JEPA`'s static-background shortcut. Kept out of the primary 5-arm control matrix so `Placebo Noise` isn't artificially sabotaged by trying to predict random static; ablated cleanly on `Real IMU` vs. `Video-only` and `Real IMU (Forward + Track)`.

3. **Three Learning Tracks (`Developmental Joint` Training Timeline):**
   - **Track 1 — World Carving (`Step 0 → End`, 100%):** Asymmetric **`LeJEPA + SIGReg + SADL`** (`arXiv:2511.08544v3`, `arXiv:2611.21596v2`). `SIGReg` provides ~50-line isotropic anti-collapse without EMA teachers (computed across batch `B` per spatial patch slot so neighboring patches on the same object aren't forced apart); **`SADL`** adds a zero-parameter, one-sided Supply Regularizer directly on encoder representations `H` so hidden encoder collapse behind any projector drops to `0%` and turns itself off (`S = 0`) once `H` is healthy.
   - **Track 2 — Language Listening (`Step 0 → End`, 100%):** Pure causal `L_LM` inside the separate Language Encoder—runs from Day 0 like a real infant with zero gradient bleed into Vision.
   - **Track 3 — Linking Words ↔ Eyes (`Smooth Ramp 0 → 100%`):** **`Causal Norton`** (`arXiv:2401.16702`, ICLR 2024) over contiguous 1–5 min stretches of `K`-frame clips and utterances — combines fine-grained `log-sum-exp` word picking, a percentile-capped **Alignable Prompt Bucket (Dustbin)** that discards ~88% unaligned chatter without Step-1 cold-start collapse, within-batch faulty-negative OT, and a **1-line causal mask (`S[clip > word_time] = -∞`)** that keeps 100% of parent follow-in labeling while eliminating backward reactive-gaze leakage. Ramping Track 3 smoothly from `0 → 100%` prevents Step-0 random-vector coin flips from firing noisy gradients into the Eyes.

### Three Pre-Registered Empirical Pilot Checks (Not Redesigns)
1. **Pilot Check 1 — Pure Latent vs. `+ Lightweight Pixel-Patch Anchor`:** Verify whether dense-patch `LeJEPA + SIGReg + SADL` matches `BabyZWM`'s sharp 2D edges/flow on its own or benefits from a tiny throwaway pixel-patch auxiliary loss.
2. **Pilot Check 2 — `Forward + Track` vs. `+ Game ③ (Inverse)`:** Verify whether Forward-only `IMU` upgrades unplugged vision cleanly or whether adding Game ③ Inverse on `Real IMU` provides an extra boost against predictor shortcuts.
3. **Pilot Check 3 — `Causal Norton` Frequency-Bucket Audit:** Log dustbin rejection rates split by word frequency (top-20 frequent vs. medium vs. rare) to verify tight ~12% alignment doesn't starve rare words.

---

## 5. Training Data & Regimes *(Regime A First; Regime B Open — See [planning.md §§ 2–3, 5](planning.md))*

> **Operational Detail:** Full quantitative regime specs, candidate Regime B trade-offs, Redivis `BabyView IMU v1.0` access steps, the live `2026-12-28 UTC` UTD Juno storage/policy audit, and Databrary `#15815` DMSP staging steps live in **[planning.md §§ 2–3, 5](planning.md)**.

- **Regime A (Executed First — `BabyView 2025.1` + `200 Hz IMU` + Raw Audio):** `965 h` total / `863 h` English (`32` children, `~12%` alignment `A = 0.012`, `4,685` Redivis `v1.0` `200 Hz` IMU files) directly tests `BabyZWM`-style continuous dynamics and `EgoBabyVLM`'s `~50%` wall with `IMU` and raw audio unplugged at test time.
- **Regime B (Explicitly OPEN — Not Locked):** Three candidates remain open until Regime A Rungs 0–2 complete: **(B1)** third-party tactile video (`Octopi` / `VTV`), **(B2)** third-party 3D physics (`MIMo v2` / `ThreeDWorld` / `BEHAVIOR`), or **(B3)** a rebuilt confound-free physical sim eliminating Phase 2's `24°` zoom, `7/7` room overlap, and `±5s` BiGRU.
- **Infrastructure & DMSP Status:** Full `BV-main` (`4,610` recordings, up to `15 TB` DMSP ceiling) is not yet staged on Juno; `/home/dal503972` is at `99.89%` hard quota (`55/55 GB`) and `/work` is at `90.78%` (`908/1,000 GB`, `1.0 TB` SI), requiring the read-only cleanup + Saturn (`10–30 TB`) + HPC@UTD encryption/logging/backup verification in [planning.md § 5](planning.md) prior to multi-TB staging.

---

## 6. Baselines, Controls & Comparisons *(Specified in [planning.md § 4](planning.md#4-experiments-baselines-controls--5-rung-verification-ladder))*

All comparisons enforce matched unique experience (`10% → 25% → 50% → 100%`), matched **active FLOPs per token**, matched `K`-frame clip horizon on our internal continuous `Video-only` baseline (alongside `K=2` `BabyZWM`), identical child/recording-disjoint splits & seeds, zero web data in the developmental track, and symmetric dev-only tuning:

- **External Published Anchors:** `EgoBabyVLM` (`BabyView-CLIP+` `53.6%`, `BabyView-LLaVA` `50.5%`, `DINOv2`, `GPT-2`, `BERT`, `COCO-MC`, web bounds) and `BabyZWM` (`61.6–70.1%` flow, `94.2%` depth, `0.496–0.500` `SpelkeBench`, `94–99%` physics vs. `Baby V-JEPA2-L` `21.5%` / `37%`).
- **`Q4` Anti-Shortcut Control Matrix:** Factorial sensory cells (`V`, `V+IMU`, `V+Audio`, `V+IMU+Audio`), optical-flow-only control, matched-statistics placebo noise sensor, non-wrapping linear time-shift / yoked control, strictly causal pre-onset windows (`S[clip > word_time] = -∞`), `2×2` cue-withdrawal factorial, and `0%→100%` alignment-noise sweep. See [planning.md § 4.2](planning.md#42-q4-anti-shortcut-control-matrix-closing-every-loophole).

---

## 7. Experiments & 5-Rung Verification Ladder *(Specified in [planning.md § 4.3](planning.md#43-the-5-rung-verification-ladder-fail-fast-escalate-causally))*

Experiments escalate strictly through five falsifiable rungs detailed in **[planning.md § 4.3](planning.md#43-the-5-rung-verification-ladder-fail-fast-escalate-causally)**:

1. **Rung 0:** Pre-training `-5s..+5s` non-wrapping linear lag reality check (`IMU` stillness, residual flow, audio impacts/prosody, ASR babble check).
2. **Rung 1:** Unplugged vision & dynamics (`TAP-Vid-DAVIS`, `UniQA-3D`, `SpelkeBench`, physics) for `Video-only` vs. `+ΔIMU`, `+Optical Flow`, `+Placebo`, `+Time-Shift`.
3. **Rung 2:** `10%→100%` unique-hour `Machine-DevBench` & `DevBench` slopes (cues unplugged), grammar safety (`Zorro`, `LongTail-Swap`), `Causal Norton` Dustbin vs. uniform `InfoNCE`, and Pre-Registered Pilot Checks 1–3 (`SIGReg+SADL` vs. `+Pixel Anchor`, `Forward+Track` vs. `+Game ③ Inverse`, and frequency-bucket dustbin audit).
4. **Rung 3:** Regime B non-visual physical/tactile causality (`0%→100%` alignment-noise sweep, unseen objects/rooms).
5. **Rung 4 (`Q5`):** Model stitching (sensor-shaped Vision → `Video-only` Language Head + reverse/random), checkpoint emergence trajectories, clustered CIs, pre-checked `MDE`, and `TOST` + Bayes Factors on null controls.

---

## 8. Open Decisions Queue (What We Refine Next)

1. **[x] Lock core mechanism & architecture (`v1` → `v2` / `Regime B`):** Factorized Encoders (`Causal Asymmetric K-Frame 3D-RoPE Vision` + `Pure Causal LM`; optional `Audio`/`Touch` encoders) + 4L Action Predictor (`1D-Conv` on 200 Hz `IMU Δa`) + `LeJEPA + SIGReg + SADL` + `Causal Norton` + Developmental Joint (+ optional `Norton`-gated caption decoder, and 3 pre-registered empirical pilot checks).
2. **[x] Audit Juno storage/DMSP, Redivis access, primary baselines & module reuse:** Completed and documented in [planning.md](planning.md).
3. **[ ] Complete pre-staging & Regime A execution:** Clear `/home` & approved `/work` space on Juno, verify DMSP encryption/logging/backup with `hpc@utdallas.edu` + Saturn (`10–30 TB`), obtain Redivis `BabyView IMU v1.0` approval, and run Regime A Rungs 0–2 pilots (`A30`/`H100` efficiency benchmarks first).
4. **[ ] Lock Regime B choice after Regime A Rungs 0–2:** Select between Option B1 (`Octopi`/`VTV`), Option B2 (`MIMo v2`/`TDW`/`BEHAVIOR`), or Option B3 (confound-free physical sim) based on Regime A empirical outcomes.
