#!/bin/bash
#SBATCH -J u6-transfer
#SBATCH -p h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o outputs/runs/u6-%j.out
set -euo pipefail

: "${SLURM_JOB_ID:?Submit this job with sbatch}"
cd -- /work/dal503972/nursery_u1
export PYTHONPATH="/work/dal503972/nursery_u1:${PYTHONPATH:-}"
export HF_HOME=/work/dal503972/phase4_public/models/learner-hf-home
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

exec .external/cue-env/bin/python -B -u scripts/u6_devbench_transfer.py \
    --device cuda \
    --hf-cache /work/dal503972/phase4_public/models/learner-hf-home \
    --out-dir outputs/runs/unified_u6_transfer
