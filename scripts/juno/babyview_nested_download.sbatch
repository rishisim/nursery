#!/bin/bash
#SBATCH -J babyview-nested-dl
#SBATCH -p normal
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 40:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/nested-dl-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/nested-dl-%j.err
set -euo pipefail

# Overnight child-balanced nested-prefix download (10% -> 25% -> 50% -> 100% + extra BV-main IMU).
# Writes atomically via .partial -> final .mp4 so completed files are immediately usable for training.
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/${USER}/stage0_regime_a}"
if [[ -z "${REPO_DIR:-}" ]]; then
    if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/nursery" ]]; then
        REPO_DIR="${SLURM_SUBMIT_DIR}"
    elif [[ -d "/work/${USER}/nursery_v1" ]]; then
        REPO_DIR="/work/${USER}/nursery_v1"
    else
        REPO_DIR="${STAGING_ROOT}/repo"
    fi
fi
SECRETS_DIR="${SECRETS_DIR:-/home/${USER}/.secrets}"
PY="${PY:-/work/${USER}/embodied_phase3/envs/oscar/bin/python}"
DL_WORKERS="${DL_WORKERS:-4}"
PREFIX_TIER="${PREFIX_TIER:-}"
SKIP_REDIVIS="${SKIP_REDIVIS:-0}"

MANIFEST="$STAGING_ROOT/manifests/babyview_nested_prefix_manifest.private.json"

EXTRA_ARGS=()
if [[ -n "${PREFIX_TIER}" ]]; then
    EXTRA_ARGS+=(--prefix-tier "${PREFIX_TIER}")
fi
if [[ "${SKIP_REDIVIS}" == "1" ]]; then
    EXTRA_ARGS+=(--skip-redivis)
fi

echo "[BabyView Nested Download] Starting download queue (tier=${PREFIX_TIER:-all}, workers=$DL_WORKERS, skip_redivis=$SKIP_REDIVIS)..."
PYTHONPATH="$REPO_DIR" "$PY" -m nursery.data.babyview_download \
    --manifest "$MANIFEST" \
    --staging-root "$STAGING_ROOT" \
    --redivis-token-file "$SECRETS_DIR/redivis_token" \
    --databrary-token-file "$SECRETS_DIR/databrary_token" \
    --databrary-refresh-token-file "$SECRETS_DIR/databrary_refresh_token" \
    --compact-transcode \
    --workers "$DL_WORKERS" \
    "${EXTRA_ARGS[@]}" \
    "$@"

echo "[BabyView Nested Download] DONE."
