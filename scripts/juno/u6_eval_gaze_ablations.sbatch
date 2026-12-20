#!/bin/bash
#SBATCH -J u6-gaze-eval
#SBATCH -p h200,h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o outputs/runs/u6-gaze-eval-%j.out
set -euo pipefail

cd -- /work/dal503972/nursery_u1
export PYTHONPATH="/work/dal503972/nursery_u1:/work/dal503972/.cache/torchvision_overlay:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "=== Evaluating dinov2-base gaze ablations ==="
.external/cue-env/bin/python -B -u scripts/u6_eval_gaze_ablations.py \
    --baseline-root outputs/runs/unified_u3_curves \
    --ablation-root outputs/runs/unified_u6_gaze_ablations/dinov2 \
    --emb-cache outputs/runs/unified_u6_transfer/dinov2_eval_cache.pt \
    --out-dir outputs/runs/unified_u6_gaze_ablations/dinov2 \
    --backbone-label "dinov2-base (U3)" \
    --seeds 0 1 2 \
    --device cuda

echo "=== Evaluating babyview-dino-vitb16 gaze ablations ==="
.external/cue-env/bin/python -B -u scripts/u6_eval_gaze_ablations.py \
    --baseline-root outputs/runs/unified_u5_babyview_curves \
    --ablation-root outputs/runs/unified_u6_gaze_ablations/babyview \
    --emb-cache outputs/runs/unified_u6_babyview/transfer/babyview_eval_cache.pt \
    --out-dir outputs/runs/unified_u6_gaze_ablations/babyview \
    --backbone-label "babyview-dino-vitb16 (U5)" \
    --seeds 0 1 2 \
    --device cuda
