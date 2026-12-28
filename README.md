# Nursery · Embodied language learning

**Can seeing where a child looks during training help a model recognize objects later from a photograph alone?**

Nursery pairs a first-person simulator with a multimodal language learner.
Every model receives the same noisy caregiver utterances as text. Some also see where the
simulated child looks or sense what their hands are doing.

**Training with simulated gaze raised four-choice object naming accuracy on real
photographs from 56.5% to 78.0% with DINOv2.** At test time, every model saw
only the photograph and four candidate words. The gain also appeared with a
BabyView-pretrained visual encoder, from **24.8% to 34.1%**.

[Model code](nursery/unified/model.py) · [Simulator](nursery/simulator/) ·
[Experiment index](#experiments) · [Research plan](PLAN.md)

## From simulated play to real photographs

![Konkle object naming accuracy across five training conditions. Video plus gaze scores highest with both visual encoders.](docs/results/transfer.svg)

Each learner trained on 630 simulated clips. We evaluated five seeds on 300
four-choice trials covering 60 Konkle object categories. Within each panel,
the models share a visual encoder. The video-only Nursery model isolates the
gain from adding gaze or body signals. CLIP-Global and BabyLLaVA-Nursery are
[matched baselines trained for this study](docs/unified/step_u3_fair_baselines.md).

Video plus gaze gave the highest mean photo accuracy. Adding body
signals to gaze helped more on tasks involving actions. On held-out simulated
clips with the BabyView encoder, **action–object matching rose from 42.0% with
video to 51.6% with gaze and 63.6% with gaze and body signals**.
[Simulation results](docs/unified/step_u5_babyview_backbone.md) ·
[Active design & planning](docs/planning.md) *(historical U6 notes preserved on `research/unified-architecture` `e0081c2d`)*

## How Nursery works

A caregiver might name a block several seconds after the child picks it up.
The learner has to work out which object and action the words refer to, even
when speech and contact happen at different times.

![A simulated hand approaches a red block, holds it and lifts it. A ring illustrates a possible fixation.](docs/results/simulator.svg)

*Frames from an [early simulator replay](archive/legacy_research/runs/embodied_simulation/bimanual_childlens_gate/stage_d/baseline_head_view.mp4).
The ring illustrates a possible gaze target. The simulator recorded
[contact at 18 seconds](archive/legacy_research/runs/embodied_simulation/bimanual_childlens_gate/stage_d/render/contact_projections.json).*

![The learner scores each word against scene regions, video motion and body signals, then averages the pooled word scores for the clip.](docs/results/architecture.svg)

The [unified learner](nursery/unified/model.py) can rely on different evidence
for different words in the same sentence. A close-up might help identify
“block” while hand motion helps identify “lift.” A second training objective
uses the [same language transformer](nursery/unified/language.py) to predict
the next word from sensory inputs and preceding words.

## Which part of gaze helps?

Gaze changes two things. It directs attention toward a region of the scene and
supplies a sharp crop around the fixation. We separated those effects in a
three-seed follow-up using the same photo naming task.

| Training condition | DINOv2 | BabyView DINO |
|---|---:|---:|
| Video only | 58.8% | 26.2% |
| Spatial attention only | 66.9% | 27.8% |
| Noisy gaze | 69.8% | 30.7% |
| Full gaze | 78.7% | 35.6% |
| Close-up only | **79.0%** | **36.2%** |

The close-up alone matched the full gaze result closely on both encoders.
The small differences between those two conditions do not establish an
advantage for removing spatial attention.
[Active controls & causal design](docs/planning.md) *(historical U6 gaze-ablation runs preserved on `research/unified-architecture` `e0081c2d`)*

## Learning from less experience

In the earlier Phase 1 experiments, the learner with gaze and body signals
reached **68.6% action accuracy with 315 clips**, close to the video-only
learner’s **69.9% with 630 clips**. These curves come from a separate model
and evaluation protocol.

![Noun and action acquisition curves](docs/results/noun_action_acquisition_curves/acquisition_curves.png)

Across 85 training runs, gaze improved noun matching by 9.5–20.0 percentage
points. Adding body signals on top of gaze improved action matching by
6.4–9.5 points. Shuffling the body signals removed nearly all of that gain.
[Phase 1 protocol](archive/phase1_embodied/docs/step_9_acquisition_curves.md) ·
[Curve data and plotting code](docs/results/noun_action_acquisition_curves/)

## Do the models learn words in the same order as children?

We compared model performance by word with children's acquisition ages in
Wordbank. Neither visual encoder showed a reliable relationship after
controlling for word frequency. The shared vocabulary was small, limiting our
ability to detect modest correlations. Whether the gains persist with more
independent experience also remains open.
[Active roadmap & developmental benchmarks](docs/planning.md) *(historical U6 Wordbank scripts preserved on `research/unified-architecture` `e0081c2d`)*

## Experiments

| Study | Question |
|---|---|
| [U1 · Unified learner](docs/unified/step_u1_unified_learner.md) | Can one model learn from all three sensory streams? |
| [U2 · Composition](docs/unified/step_u2_compositional_sentences.md) | Can it distinguish sentences that swap which action goes with which object? |
| [U3 · Baselines](docs/unified/step_u3_fair_baselines.md) | How do matched video-language architectures compare? |
| [U4 · Generation](docs/unified/step_u4_generative_and_grammar.md) | How does sensory input affect grammar and fluency? |
| [U5 · BabyView](docs/unified/step_u5_babyview_backbone.md) | Do the gains hold with an encoder pretrained on infant video? |
| **U6 · Transfer** *(archived)* | Historical photo & Wordbank transfer audit (preserved on `research/unified-architecture` `e0081c2d`; active design & planning in [docs/design.md](docs/design.md) and [docs/planning.md](docs/planning.md)) |

Active motivation, locked architecture, and operational experimental planning now live in [docs/motivation.md](docs/motivation.md), [docs/design.md](docs/design.md), and [docs/planning.md](docs/planning.md) (Phase 2 `U1–U6` history remains preserved on [research/unified-architecture](https://github.com/rishisim/nursery/tree/research/unified-architecture) `e0081c2d`).
The public repository contains code and aggregate findings. Reproducing the
BabyView experiments requires separate access to gated weights. The commands
below run tests in the project's local environments.

<details>
<summary>Repository map</summary>

```text
PLAN.md                         Phase 2 roadmap (U1–U5 + archived U6 pointer)
AGENTS.md                       Repository hygiene and BabyView/Databrary rules
docs/
  motivation.md                 First-principles Q1–Q5 motivation chain
  design.md                     Positioning, literature gap & locked predictive architecture
  planning.md                   Operational plan, Regime A/B, controls, Juno/DMSP & code audit
  figures/                      Reproducible planning figures (scripts/plot_planning_figures.py)
  unified/
    CONTEXT.md                  Phase 2 master context and architecture brief
    step_u1_unified_learner.md  U1: Embodied Baby-CoCa + per-word pooling
    step_u2_compositional_sentences.md  U2: Tier A sentences + Embodied VP-Swap
    step_u3_fair_baselines.md   U3: CLIP-Global & BabyLLaVA-Nursery baselines
    step_u4_generative_and_grammar.md   U4: Grammar, fluency & visual shaping
    step_u5_babyview_backbone.md        U5: mcxfrank/babyview-dino-vitb16 eye
  results/noun_action_acquisition_curves/  Phase 1 Step 9 curves, data & plot script
  learner.md                    Phase 1 learner & feature-store reference
  speech_coupling.md            Speech-generation evidence and assumptions
  literature/                   Literature notes
nursery/
  unified/                      Phase 2 unified learner & baselines (Step U1+)
  learner/                      Reusable Phase 1 data, body, gaze & embed modules
  speech/                       Caregiver utterances, timing, vocabulary and cues
  simulator/                    GRAB replay, body signals, assets and rendering
  embodiedgen_scene.py          Room builder; also used by the renderer
  common.py                     Paths, configuration and ignored-output guard
configs/                        Room-generation configuration
scripts/                        Reusable render/pipeline/seed/summary scripts
tests/                          Core learner, speech, physical, simulator & unified tests
archive/
  phase1_embodied/              Archived Phase 1 Steps 1–9 docs, scripts & script tests
  code/learner/                 Earlier heavy/light, pretraining and old joint pilot
  code/motion/                  Inactive HOIDiNi/InterMimic code and its tests
  language_learning/            Earlier cross-situational & acquisition studies
  legacy_research/              Earlier simulation source/config/test archive
  README.md                     Historical evidence and artifact locations
```

</details>

## Verification

```bash
PYTHONDONTWRITEBYTECODE=1 .external/cue-env/bin/python -m pytest -q -p no:cacheprovider tests/ --ignore=tests/test_simulator.py
PYTHONDONTWRITEBYTECODE=1 .external/egocentric-env/bin/python -m pytest -q -p no:cacheprovider tests/test_simulator.py
```
