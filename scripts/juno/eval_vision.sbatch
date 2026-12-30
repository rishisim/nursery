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
#   BABYVIEW_VAL=1 BENCH_ROOT=/scratch/juno/$USER/eval_benchmarks \
#   sbatch scripts/juno/eval_vision.sbatch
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

# Optional convenience: setting BENCH_ROOT auto-wires any staged benchmark present under it.
if [[ -n "${BENCH_ROOT:-}" ]]; then
    [[ -z "${TAPVID_PATH:-}" && -f "${BENCH_ROOT}/tapvid_davis/tapvid_davis.pkl" ]] && \
        TAPVID_PATH="${BENCH_ROOT}/tapvid_davis/tapvid_davis.pkl"
    [[ -z "${STEREO_DEPTH_PATH:-}" && -f "${BENCH_ROOT}/stereo_depth/stereo_depth/dataset.json" ]] && \
        STEREO_DEPTH_PATH="${BENCH_ROOT}/stereo_depth/stereo_depth/dataset.json"
    [[ -z "${SPELKE_PATH:-}" && -f "${BENCH_ROOT}/spelke_bench/spelke_bench.h5" ]] && \
        SPELKE_PATH="${BENCH_ROOT}/spelke_bench/spelke_bench.h5"
    [[ -z "${PHYSICS_DIR:-}" && -f "${BENCH_ROOT}/intuitive_physics/annotations.csv" ]] && \
        PHYSICS_DIR="${BENCH_ROOT}/intuitive_physics"
    [[ -z "${DENSE_DEPTH_MANIFEST:-}" && -f "${BENCH_ROOT}/nyuv2/manifest.jsonl" ]] && \
        DENSE_DEPTH_MANIFEST="${BENCH_ROOT}/nyuv2/manifest.jsonl"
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
if [[ -n "${HF_BACKBONES:-}" ]]; then
    IFS=',' read -r -a _HF_LIST <<< "${HF_BACKBONES}"
    for _hf in "${_HF_LIST[@]}"; do
        if [[ -n "${_hf}" ]]; then
            CMD+=(--hf-backbone "${_hf}")
        fi
    done
fi
if [[ "${HF_LOCAL_FILES_ONLY:-0}" == "1" ]]; then
    CMD+=(--hf-local-files-only)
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
if [[ -n "${TAPVID_PATH:-}" ]]; then
    CMD+=(--tapvid-path "${TAPVID_PATH}")
fi
if [[ -n "${TRACKING_ENCODING_MODE:-}" ]]; then
    CMD+=(--tracking-encoding-mode "${TRACKING_ENCODING_MODE}")
fi
if [[ -n "${TRACKING_QUERY_MODE:-}" ]]; then
    CMD+=(--tracking-query-mode "${TRACKING_QUERY_MODE}")
fi
if [[ -n "${TRACKING_HEIGHT:-}" ]]; then
    CMD+=(--tracking-height "${TRACKING_HEIGHT}")
fi
if [[ -n "${TRACKING_WIDTH:-}" ]]; then
    CMD+=(--tracking-width "${TRACKING_WIDTH}")
fi
if [[ -n "${DENSE_DEPTH_MANIFEST:-}" ]]; then
    CMD+=(--dense-depth-manifest "${DENSE_DEPTH_MANIFEST}")
fi
if [[ -n "${REL_DEPTH_MANIFEST:-}" ]]; then
    CMD+=(--rel-depth-manifest "${REL_DEPTH_MANIFEST}")
fi
if [[ -n "${STEREO_DEPTH_PATH:-}" ]]; then
    CMD+=(--stereo-depth-path "${STEREO_DEPTH_PATH}")
fi
if [[ -n "${STEREO_ENCODING_MODE:-}" ]]; then
    CMD+=(--stereo-encoding-mode "${STEREO_ENCODING_MODE}")
fi
if [[ -n "${SPELKE_PATH:-}" ]]; then
    CMD+=(--spelke-path "${SPELKE_PATH}")
fi
if [[ -n "${PHYSICS_DIR:-}" ]]; then
    CMD+=(--physics-dir "${PHYSICS_DIR}")
fi
if [[ "${PHYSICS_PAD_TO_CLIP_LEN:-}" == "0" ]]; then
    CMD+=(--no-physics-pad-to-clip-len)
elif [[ "${PHYSICS_PAD_TO_CLIP_LEN:-}" == "1" ]]; then
    CMD+=(--physics-pad-to-clip-len)
fi
if [[ -n "${SEED:-}" ]]; then
    CMD+=(--seed "${SEED}")
fi

PYTHONPATH="${REPO_DIR}" "${CMD[@]}" "$@"
