#!/bin/bash
#SBATCH -J nursery-prep-eval
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/prep-eval-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/prep-eval-%j.err
set -euo pipefail

# Canonical public evaluation benchmark downloader & converter onto Juno scratch.
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/work/${USER}/.cache/huggingface}"
export HF_HUB_DISABLE_XET=1

STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/${USER}/stage0_regime_a}"
BENCH_ROOT="${BENCH_ROOT:-/scratch/juno/${USER}/eval_benchmarks}"
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/prepare_eval_benchmarks.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -d "/work/${USER}/nursery_v1" ]]; then
        REPO_DIR="/work/${USER}/nursery_v1"
    else
        REPO_DIR="${STAGING_ROOT}/repo"
    fi
fi
ENV_BIN="${ENV_BIN:-/work/${USER}/embodied_phase3/envs/oscar/bin}"
LOCAL_MDB="${LOCAL_MDB:-}"

mkdir -p "${STAGING_ROOT}/logs" "${BENCH_ROOT}"
chmod 700 "${STAGING_ROOT}/logs" "${BENCH_ROOT}"

EXTRA_ARGS=()
if [[ -n "${LOCAL_MDB}" && -d "${LOCAL_MDB}/Lexical" && -d "${LOCAL_MDB}/Grammatical" ]] && compgen -G "${LOCAL_MDB}/Lexical/*/manifest_*.json" >/dev/null; then
    EXTRA_ARGS+=(--local-machine-devbench "${LOCAL_MDB}")
fi

PYTHONPATH="${REPO_DIR}" "${ENV_BIN}/python" "${REPO_DIR}/scripts/prepare_eval_benchmarks.py" \
    --out-root "${BENCH_ROOT}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
