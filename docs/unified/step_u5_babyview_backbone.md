# Step U5: Zero-Web-Data Visual Backbone (`mcxfrank/babyview-dino-vitb16`)

Status: **completed & locked (145/145 runs on `mcxfrank/babyview-dino-vitb16`, synced 2026-12-13).**
Context: [CONTEXT.md](CONTEXT.md).

## Objective

Eliminate the last "adult web-pretrained vision" critique by replacing
`facebook/dinov2-base` with Stanford's
[`mcxfrank/babyview-dino-vitb16`](https://huggingface.co/collections/mcxfrank/babyview-dino-models)
(85.7M-parameter DINOv3 ViT-B/16 trained 100% from scratch on 2,701 hours /
~9.7M frames of real infant BabyView head-cam video, zero internet images).

## Governance & Data Handling

- **Databrary access:** Requires approved BabyView access on Databrary +
  Hugging Face access approval from `mcfrank@stanford.edu`.
- **No participant-level BabyView video enters Nursery runs:** Only the
  approved model weights are used to embed Nursery's existing synthetic GRAB +
  EmbodiedGen renders; record the exact model revision and SHA-256 provenance
  in `embedding.json` (never commit weights or caches to Git).

## Execution Protocol

1. **Embedder support (`nursery/learner/embed.py`):** Support ViT-B/16 patch
   geometry (`14×14 + CLS = 197` tokens at 224 px, or `16×16 + CLS = 257`
   tokens at 256 px) into a fresh ignored cache root
   (`outputs/features/babyview_vitb16/`).
2. **Domain-shift sanity check (630 clips, seeds 0–1):** Run `V`, `V+G`,
   `V+G+B`, and shuffled `B` to confirm BabyView-pretrained infant vision
   transfers cleanly to Nursery's rendered rooms.
3. **Final zero-web-data acquisition curves (`63, 158, 315, 473, 630` clips,
   seeds 0–4):** Re-run the exact Step U1–U3 unified learner and fair baselines
   (`CLIP-Global`, `BabyLLaVA-Nursery`) on the single shared
   `babyview-dino-vitb16` eye—producing the final publication-ready curves with
   **zero web pretraining anywhere in the pipeline**.

## Stop / Go Gate

- Verify embedding integrity (finite float16 arrays, exact frame alignment,
  valid patch grid) and confirm `V+G` noun gain and `V+G+B` action/sentence
  gains replicate cleanly on `babyview-dino-vitb16` (prediction: embodied gains
  remain as large or larger because real infant vision is noisier than
  web-scale DINOv2).

## Expected Figures

1. **Final Publication Flagship Curves (Zero Web Data):** The 4-curve plot
   (`V+G+B`, `V+G`, `V`, `CLIP-Global` / `BabyLLaVA-Nursery`) across Nouns,
   Actions, and Compositional Sentences on `mcxfrank/babyview-dino-vitb16`.
   Saved under [outputs/runs/unified_u5_babyview_curves/figures/](../../outputs/runs/unified_u5_babyview_curves/figures/).
2. **3D Experience × Speech Alignment × Accuracy Surface:** Deferred (not
   generated in the locked 145/145 matrix).

## Locked Results Summary (145/145 runs, `n=630`, 5 seeds, 95% joint CIs)

Matrix: 5 core arms (`V+G+B`, `V+G`, `V`, `CLIP-Global`, `BabyLLaVA-Nursery`)
× 5 clip counts (`63, 158, 315, 473, 630`) × 5 seeds (`0–4`) = 125 runs, plus
`V+G+B_shuffled_body` (10 runs at `n=158, 630`) and `V+G_shuffled_gaze`
(10 runs at `n=158, 630`) = **145/145 completed runs** (all rows verified
`n_runs_found = 5` in
[u5_babyview_aggregation.json](../../outputs/runs/unified_u5_babyview_curves/figures/u5_babyview_aggregation.json)).
`BabyLLaVA-Nursery` compositional panels use PMI scoring (`pmi`); all other
rows use `as_trained`.

| Arm | Nouns | Actions | Action+Obj | Property+Obj | Straddling | Negation |
|---|---:|---:|---:|---:|---:|---:|
| **`V+G+B`** | **46.1%** [43.7, 48.3] | **72.3%** [69.3, 75.4] | **63.6%** [59.7, 67.4] | **83.6%** [81.0, 86.1] | **65.0%** [55.0, 74.2] | **66.6%** [63.1, 70.0] |
| `V+G` | 41.7% [38.8, 44.5] | 59.9% [56.5, 63.8] | 51.6% [46.9, 56.2] | 40.4% [36.2, 44.6] | 35.0% [25.8, 44.2] | 56.2% [52.2, 59.9] |
| `V` | 31.4% [29.6, 33.3] | 58.1% [55.8, 60.6] | 42.0% [38.0, 45.9] | 34.1% [29.9, 38.1] | 32.5% [23.3, 41.7] | 48.9% [44.0, 53.2] |
| `CLIP-Global` | 30.5% [28.5, 32.8] | 44.9% [42.2, 47.5] | 35.7% [31.4, 39.8] | 28.8% [24.5, 32.7] | 17.5% [10.0, 25.8] | 50.9% [47.3, 54.6] |
| `BabyLLaVA-Nursery` | 27.8% [25.8, 29.8] | 50.8% [47.8, 53.7] | 35.8% [32.5, 39.2] | 30.5% [23.2, 38.0] | 27.5% [17.5, 38.3] | 45.0% [39.7, 50.6] |
| `V+G+B_shuffled_body` | 39.1% [36.2, 41.7] | 56.4% [54.5, 58.4] | 51.0% [45.7, 56.0] | 41.1% [37.8, 44.4] | 30.8% [21.7, 40.0] | 53.8% [50.6, 56.9] |
| `V+G_shuffled_gaze` | 34.1% [31.9, 36.5] | 55.6% [53.3, 57.9] | 46.2% [41.3, 50.9] | 32.9% [29.5, 36.5] | 26.7% [15.0, 40.0] | 51.4% [48.4, 54.4] |

Key takeaways vs. `dinov2-base` (U3):
- **Embodied gains replicate and sharpen under zero-web-data infant vision:**
  `V+G+B` retains `72.3%` on actions (vs. `73.2%` on U3) and `83.6%` on
  `property_object` (vs. `86.1%` on U3), opening **+43.2 pp** over `V+G`
  (`40.4%`) and **+49.5 pp** over `V` (`34.1%`), with `shuffled_body` collapsing
  back to `41.1%` (`property_object`) and `56.4%` (`action`).
- **Gaze drives nouns & transfers downstream:** `V+G` beats `V` by **+10.3 pp**
  on nouns (`41.7%` vs. `31.4%`) and `V+G_shuffled_gaze` drops back to `34.1%`
  (`-7.6 pp`).
- **Sample efficiency ([u5_babyview_sample_efficiency.csv](../../outputs/runs/unified_u5_babyview_curves/figures/u5_babyview_sample_efficiency.csv)):**
  At `n=158` clips, `V+G+B` achieves `55.1%` on actions (`V` needs `~478` clips,
  **3.03×** more experience) and `39.8%` on `action_object` (`V` needs `~525`
  clips, **3.32×** more); all other `n=158`/`315` `V+G+B` targets are **not
  reached by `n=630`** for `V`, `CLIP-Global`, or `BabyLLaVA-Nursery`.
- **Outputs & artifacts:**
  - [u5_babyview_acquisition_curves.png](../../outputs/runs/unified_u5_babyview_curves/figures/u5_babyview_acquisition_curves.png)
  - [u5_vs_u3_backbone_comparison.png](../../outputs/runs/unified_u5_babyview_curves/figures/u5_vs_u3_backbone_comparison.png)
  - [u5_babyview_aggregation.csv](../../outputs/runs/unified_u5_babyview_curves/figures/u5_babyview_aggregation.csv)
  - [u5_babyview_sample_efficiency.csv](../../outputs/runs/unified_u5_babyview_curves/figures/u5_babyview_sample_efficiency.csv)
  - Raw checkpoints and per-run `metrics.json` remain on Juno under
    `outputs/runs/unified_u5_babyview_curves/` (only figures/aggregations are
    synced locally).

## Controlled Data Flag

Using approved `mcxfrank/babyview-dino-vitb16` weights on synthetic GRAB +
EmbodiedGen renders introduces no participant-level BabyView video or Databrary
recordings into Nursery runs.
