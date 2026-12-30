#!/bin/bash
#SBATCH -J nursery-eval-vision
#SBATCH -p h100,h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/eval-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/eval-%j.err
#SBATCH --open-mode=append
set -euo pipefail

# Canonical Regime A unplugged vision & world-model evaluation launcher (DMSP #15815).
# Usage examples:
#   CHECKPOINT=/work/$USER/nursery_runs/regime_a_stage1_10pct_v2/stage1_world_carving_real_imu_10pct_s0 \
#   BABYVIEW_VAL=1 TAPVID_PATH=/scratch/juno/$USER/eval_benchmarks/tapvid_davis.pkl \
#   sbatch scripts/juno/eval_vision.sbatch
#
#   sbatch scripts/juno/eval_vision.sbatch --checkpoint /work/$USER/nursery_runs/.../arm_a \
#       --checkpoint /work/$USER/nursery_runs/.../arm_b --include-random-baseline
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/${USER}/stage0_regime_a}"
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval_vision.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -d "/work/${USER}/nursery_v1" ]]; then
        REPO_DIR="/work/${USER}/nursery_v1"
    else
        REPO_DIR="${STAGING_ROOT}/repo"
    fi
fi
ENV_BIN="${ENV_BIN:-/work/${USER}/embodied_phase3/envs/oscar/bin}"
CONFIG="${CONFIG:-configs/eval/vision.yaml}"
RUNS_BASE="${RUNS_BASE:-/work/${USER}/nursery_runs}"
EVAL_TAG="${EVAL_TAG:-vision_eval_${SLURM_JOB_ID:-local}}"
OUT_DIR="${OUT_DIR:-${RUNS_BASE}/eval/${EVAL_TAG}}"

mkdir -p "${STAGING_ROOT}/logs" "$(dirname "${OUT_DIR}")" "${OUT_DIR}"
chmod 700 "${STAGING_ROOT}/logs" "$(dirname "${OUT_DIR}")" "${OUT_DIR}"
if [[ "${OUT_DIR}" == "${RUNS_BASE}"/* && -d "${RUNS_BASE}" ]]; then
    chmod 700 "${RUNS_BASE}"
fi

GIT_SHA="$(git -C "${REPO_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tr '\n' ';' || echo unknown)"
printf '{"event":"job_start","job_id":"%s","host":"%s","gpu":"%s","git_sha":"%s","config":"%s","out_dir":"%s"}\n' \
    "${SLURM_JOB_ID:-local}" "$(hostname)" "${GPU_INFO}" "${GIT_SHA}" "${CONFIG}" "${OUT_DIR}"

if [[ "${CONFIG}" = /* ]]; then
    CONFIG_PATH="${CONFIG}"
else
    CONFIG_PATH="${REPO_DIR}/${CONFIG}"
fi

CMD=(
    "${ENV_BIN}/python"
    "${REPO_DIR}/scripts/eval_vision.py"
    --config "${CONFIG_PATH}"
    --out-dir "${OUT_DIR}"
)

if [[ -n "${CHECKPOINT:-}" ]]; then
    CMD+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${CHECKPOINTS:-}" ]]; then
    IFS=':' read -r -a _CKPT_LIST <<< "${CHECKPOINTS}"
    for _ckpt in "${_CKPT_LIST[@]}"; do
        if [[ -n "${_ckpt}" ]]; then
            CMD+=(--checkpoint "${_ckpt}")
        fi
    done
fi
if [[ "${ALL_CHECKPOINTS:-0}" == "1" ]]; then
    CMD+=(--all-checkpoints)
fi
if [[ "${INCLUDE_RANDOM_BASELINE:-0}" == "1" ]]; then
    CMD+=(--include-random-baseline)
fi
if [[ "${BABYVIEW_VAL:-0}" == "1" ]]; then
    CMD+=(--babyview-staging-root "${STAGING_ROOT}")
fi
if [[ -n "${VAL_CONTROL_ARM:-}" ]]; then
    CMD+=(--val-control-arm "${VAL_CONTROL_ARM}")
fi
if [[ -n "${TAPVID_PATH:-}" ]]; then
    CMD+=(--tapvid-path "${TAPVID_PATH}")
fi
if [[ -n "${DENSE_DEPTH_MANIFEST:-}" ]]; then
    CMD+=(--dense-depth-manifest "${DENSE_DEPTH_MANIFEST}")
fi
if [[ -n "${REL_DEPTH_MANIFEST:-}" ]]; then
    CMD+=(--rel-depth-manifest "${REL_DEPTH_MANIFEST}")
fi
if [[ -n "${SEED:-}" ]]; then
    CMD+=(--seed "${SEED}")
fi

PYTHONPATH="${REPO_DIR}" "${CMD[@]}" "$@"
