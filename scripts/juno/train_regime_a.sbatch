#!/bin/bash
#SBATCH -J nursery-regime-a
#SBATCH -p h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/train-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/train-%j.err
set -euo pipefail

# Canonical Regime A Stage 1 / Stage 2 GPU launcher (A30 / H100 / H200 compatible).
# Usage example:
#   CONFIG=configs/stage1_world_carving.yaml CONTROL=real_imu PREFIX_TIER=10% \
#   sbatch scripts/juno/train_regime_a.sbatch
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/${USER}/stage0_regime_a}"
REPO_DIR="${REPO_DIR:-${STAGING_ROOT}/repo}"
ENV_BIN="${ENV_BIN:-/work/${USER}/embodied_phase3/envs/oscar/bin}"
CONFIG="${CONFIG:-configs/stage1_world_carving.yaml}"
CONTROL="${CONTROL:-real_imu}"
PREFIX_TIER="${PREFIX_TIER:-10%}"
SEED="${SEED:-0}"
CONFIG_TAG="$(basename "${CONFIG}" .yaml)"
OUT_DIR="${OUT_DIR:-/work/${USER}/nursery_runs/${CONFIG_TAG}_${CONTROL}_${PREFIX_TIER//%/pct}_s${SEED}}"
NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-1}}"

mkdir -p "${STAGING_ROOT}/logs" "${OUT_DIR}"

if [[ "${NGPU}" -gt 1 ]]; then
    PYTHONPATH="${REPO_DIR}" "${ENV_BIN}/torchrun" \
        --standalone \
        --nproc_per_node="${NGPU}" \
        "${REPO_DIR}/scripts/train.py" \
        --config "${REPO_DIR}/${CONFIG}" \
        --staging-root "${STAGING_ROOT}" \
        --control "${CONTROL}" \
        --prefix-tier "${PREFIX_TIER}" \
        --seed "${SEED}" \
        --out-dir "${OUT_DIR}" \
        "$@"
else
    PYTHONPATH="${REPO_DIR}" "${ENV_BIN}/python" \
        "${REPO_DIR}/scripts/train.py" \
        --config "${REPO_DIR}/${CONFIG}" \
        --staging-root "${STAGING_ROOT}" \
        --control "${CONTROL}" \
        --prefix-tier "${PREFIX_TIER}" \
        --seed "${SEED}" \
        --out-dir "${OUT_DIR}" \
        "$@"
fi
