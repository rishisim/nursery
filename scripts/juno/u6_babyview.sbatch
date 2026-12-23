#!/bin/bash
#SBATCH -J u6-babyview
#SBATCH -p h200,h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o outputs/runs/u6-bv-%j.out
set -euo pipefail

: "${SLURM_JOB_ID:?Submit this job with sbatch}"
cd -- /work/dal503972/nursery_u1
export PYTHONPATH="/work/dal503972/nursery_u1:/work/dal503972/.cache/torchvision_overlay:${PYTHONPATH:-}"
export HF_HOME=/work/dal503972/.cache/huggingface
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "=== Step U6 Part 1: BabyView Wordbank AoA & Vocab Growth ==="
.external/cue-env/bin/python -B -u scripts/u6_wordbank_aoa.py \
    --runs-root outputs/runs/unified_u5_babyview_curves \
    --out-dir outputs/runs/unified_u6_babyview/wordbank \
    --backbone-label "babyview-dino-vitb16 (U5)"

echo "=== Step U6 Part 2: BabyView Konkle & DevBench Transfer ==="
.external/cue-env/bin/python -B -u scripts/u6_devbench_transfer.py \
    --runs-root outputs/runs/unified_u5_babyview_curves \
    --encoder mcxfrank/babyview-dino-vitb16 \
    --hf-cache /work/dal503972/.cache/huggingface \
    --devbench-cache outputs/runs/unified_u6_transfer/devbench_cache \
    --out-dir outputs/runs/unified_u6_babyview/transfer \
    --device cuda
