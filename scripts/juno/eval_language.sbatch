#!/bin/bash
#SBATCH -J nursery-eval-lang
#SBATCH -p h100,h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/eval-lang-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/eval-lang-%j.err
#SBATCH --open-mode=append
set -euo pipefail

# Canonical Regime A Stage 2 unplugged language grounding & grammar launcher (DMSP #15815).
# Usage example:
#   CHECKPOINT=/work/$USER/nursery_runs/regime_a_stage2_10pct/stage2_developmental_joint_real_imu_10pct_s0 \
#   BENCH_ROOT=/scratch/juno/$USER/eval_benchmarks BABYVIEW_VAL=1 \
#   sbatch scripts/juno/eval_language.sbatch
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
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/scripts/eval_language.py" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -d "/work/${USER}/nursery_v1" ]]; then
        REPO_DIR="/work/${USER}/nursery_v1"
    else
        REPO_DIR="${STAGING_ROOT}/repo"
    fi
fi
ENV_BIN="${ENV_BIN:-/work/${USER}/embodied_phase3/envs/oscar/bin}"
CONFIG="${CONFIG:-configs/eval/language.yaml}"
RUNS_BASE="${RUNS_BASE:-/work/${USER}/nursery_runs}"
EVAL_TAG="${EVAL_TAG:-lang_eval_${SLURM_JOB_ID:-local}}"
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

if [[ -n "${BENCH_ROOT:-}" ]]; then
    [[ -z "${MACHINE_DEVBENCH_DIR:-}" && -d "${BENCH_ROOT}/machine_devbench/Lexical" ]] && \
        MACHINE_DEVBENCH_DIR="${BENCH_ROOT}/machine_devbench"
    [[ -z "${ZORRO_DIR:-}" && -d "${BENCH_ROOT}/zorro" ]] && \
        ZORRO_DIR="${BENCH_ROOT}/zorro"
    [[ -z "${LTSWAP_DIR:-}" && -d "${BENCH_ROOT}/ltswap/babyview" ]] && \
        LTSWAP_DIR="${BENCH_ROOT}/ltswap/babyview"
fi

CMD=(
    "${ENV_BIN}/python"
    "${REPO_DIR}/scripts/eval_language.py"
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
if [[ "${BABYVIEW_VAL:-0}" == "1" ]]; then
    CMD+=(--babyview-staging-root "${STAGING_ROOT}")
fi
if [[ -n "${BABYVIEW_PREFIX_TIER:-}" ]]; then
    CMD+=(--babyview-prefix-tier "${BABYVIEW_PREFIX_TIER}")
fi
if [[ -n "${VAL_CONTROL_ARM:-}" ]]; then
    CMD+=(--val-control-arm "${VAL_CONTROL_ARM}")
fi
if [[ -n "${MACHINE_DEVBENCH_DIR:-}" ]]; then
    CMD+=(--machine-devbench-dir "${MACHINE_DEVBENCH_DIR}")
fi
if [[ -n "${ZORRO_DIR:-}" ]]; then
    CMD+=(--zorro-dir "${ZORRO_DIR}")
fi
if [[ -n "${LTSWAP_DIR:-}" ]]; then
    CMD+=(--ltswap-dir "${LTSWAP_DIR}")
fi
if [[ -n "${TOKENIZER_JSON:-}" ]]; then
    CMD+=(--tokenizer-json "${TOKENIZER_JSON}")
fi
if [[ -n "${STITCH_SOURCE_CHECKPOINTS:-}" ]]; then
    IFS=':' read -r -a _STITCH_LIST <<< "${STITCH_SOURCE_CHECKPOINTS}"
    for _src in "${_STITCH_LIST[@]}"; do
        if [[ -n "${_src}" ]]; then
            CMD+=(--stitch-source-checkpoint "${_src}")
        fi
    done
fi
if [[ "${STITCH_INCLUDE_RANDOM:-0}" == "1" ]]; then
    CMD+=(--stitch-include-random)
fi
if [[ -n "${STITCH_CALIB_DIR:-}" ]]; then
    CMD+=(--stitch-calib-dir "${STITCH_CALIB_DIR}")
fi
if [[ -n "${STITCH_MAX_CALIB_IMAGES:-}" ]]; then
    CMD+=(--stitch-max-calib-images "${STITCH_MAX_CALIB_IMAGES}")
fi
if [[ -n "${SEED:-}" ]]; then
    CMD+=(--seed "${SEED}")
fi

PYTHONPATH="${REPO_DIR}" "${CMD[@]}" "$@"
