#!/bin/bash
#SBATCH -J nursery-build-caches
#SBATCH -p normal
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/build-caches-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/build-caches-%j.err
set -euo pipefail

# Offline builder for Regime A shared 200 Hz IMU / 15 Hz Farneback optical flow caches
# and tier-scoped train-split-only artifacts under caches/tiers/<tier_slug>/
# (imu_stats.json, flow_stats.json, bpe_tokenizer.json, word_freq_buckets.json).
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/work/${USER}/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/work/${USER}/.cache/torch}"

STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/${USER}/stage0_regime_a}"
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/build_caches.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -d "/work/${USER}/nursery_v1" ]]; then
        REPO_DIR="/work/${USER}/nursery_v1"
    else
        REPO_DIR="${STAGING_ROOT}/repo"
    fi
fi
PY="${PY:-/work/${USER}/embodied_phase3/envs/oscar/bin/python}"
MANIFEST="${MANIFEST:-${STAGING_ROOT}/manifests/babyview_nested_prefix_manifest.private.json}"
PREFIX_TIER="${PREFIX_TIER:-25%}"
TIER_SLUG="${PREFIX_TIER//%/pct}"
WORKERS="${SLURM_CPUS_PER_TASK:-16}"
WITH_AUDIO="${WITH_AUDIO:-1}"

mkdir -p "${STAGING_ROOT}/logs" "${STAGING_ROOT}/caches/tiers/${TIER_SLUG}"
chmod 700 "${STAGING_ROOT}/logs" "${STAGING_ROOT}/caches/tiers/${TIER_SLUG}"

EXTRA_ARGS=()
if [[ "${WITH_AUDIO}" == "1" ]]; then
    EXTRA_ARGS+=(--with-audio)
fi

PYTHONPATH="${REPO_DIR}" "${PY}" "${REPO_DIR}/scripts/build_caches.py" \
    --manifest "${MANIFEST}" \
    --staging-root "${STAGING_ROOT}" \
    --prefix-tier "${PREFIX_TIER}" \
    --workers "${WORKERS}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
