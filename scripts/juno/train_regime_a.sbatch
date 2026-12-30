#!/bin/bash
#SBATCH -J nursery-regime-a
#SBATCH -p h100,h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 36:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/train-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/train-%j.err
#SBATCH --open-mode=append
set -euo pipefail

# Canonical Regime A Stage 1 / Stage 2 GPU launcher (A30 / H100 / H200 compatible).
# Usage example:
#   CONFIG=configs/stage1_world_carving.yaml CONTROL=real_imu PREFIX_TIER=10% \
#   sbatch scripts/juno/train_regime_a.sbatch
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/work/${USER}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/work/${USER}/.cache/torch}"

STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/${USER}/stage0_regime_a}"
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/train.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -d "/work/${USER}/nursery_v1" ]]; then
        REPO_DIR="/work/${USER}/nursery_v1"
    else
        REPO_DIR="${STAGING_ROOT}/repo"
    fi
fi
ENV_BIN="${ENV_BIN:-/work/${USER}/embodied_phase3/envs/oscar/bin}"
CONFIG="${CONFIG:-configs/stage1_world_carving.yaml}"
CONTROL="${CONTROL:-real_imu}"
PREFIX_TIER="${PREFIX_TIER:-10%}"
TIER_SLUG="${PREFIX_TIER//%/pct}"
SEED="${SEED:-0}"
CONFIG_TAG="$(basename "${CONFIG}" .yaml)"
RUNS_BASE="${RUNS_BASE:-/work/${USER}/nursery_runs}"
if [[ -z "${STUDY_ROOT:-}" ]]; then
    if [[ "${CONFIG_TAG}" == stage2* ]]; then
        STUDY_ROOT="${RUNS_BASE}/regime_a_stage2_${TIER_SLUG}"
    else
        STUDY_ROOT="${RUNS_BASE}/regime_a_stage1_${TIER_SLUG}"
    fi
fi
OUT_DIR="${OUT_DIR:-${STUDY_ROOT}/${CONFIG_TAG}_${CONTROL}_${TIER_SLUG}_s${SEED}}"
NGPU="${NGPU:-${SLURM_GPUS_ON_NODE:-1}}"

mkdir -p "${STAGING_ROOT}/logs" "$(dirname "${OUT_DIR}")" "${OUT_DIR}"
chmod 700 "${STAGING_ROOT}/logs" "$(dirname "${OUT_DIR}")" "${OUT_DIR}"
if [[ "${OUT_DIR}" == "${RUNS_BASE}"/* && -d "${RUNS_BASE}" ]]; then
    chmod 700 "${RUNS_BASE}"
fi

GIT_SHA="$(git -C "${REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tr '\n' ';' || echo unknown)"
printf '{"event":"job_start","job_id":"%s","host":"%s","gpu":"%s","git_sha":"%s","config":"%s","control":"%s","prefix_tier":"%s","seed":%s,"ngpu":%s,"out_dir":"%s"}\n' \
    "${SLURM_JOB_ID:-local}" "$(hostname)" "${GPU_INFO}" "${GIT_SHA}" "${CONFIG}" "${CONTROL}" "${PREFIX_TIER}" "${SEED}" "${NGPU}" "${OUT_DIR}"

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
        --auto-resume \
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
        --auto-resume \
        "$@"
fi
