#!/bin/bash
#SBATCH -J babyview-nested-dl
#SBATCH -p normal
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 40:00:00
#SBATCH -o /scratch/juno/dal503972/stage0_regime_a/logs/nested-dl-%j.out
#SBATCH -e /scratch/juno/dal503972/stage0_regime_a/logs/nested-dl-%j.err
set -euo pipefail

# Overnight child-balanced nested-prefix download (10% -> 25% -> 50% -> 100% + extra BV-main IMU).
# Writes atomically via .partial -> final .mp4 so completed files are immediately usable for training.
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO_DIR="${REPO_DIR:-/scratch/juno/dal503972/stage0_regime_a/repo}"
STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/dal503972/stage0_regime_a}"
SECRETS_DIR="${SECRETS_DIR:-/home/dal503972/.secrets}"
PY="${PY:-/work/dal503972/embodied_phase3/envs/oscar/bin/python}"
DL_WORKERS="${DL_WORKERS:-8}"

MANIFEST="$STAGING_ROOT/manifests/babyview_nested_prefix_manifest.private.json"

echo "[BabyView Nested Download] Starting 10% -> 25% -> 50% -> 100% queue (workers=$DL_WORKERS)..."
PYTHONPATH="$REPO_DIR" "$PY" -m nursery.data.babyview_download \
    --manifest "$MANIFEST" \
    --staging-root "$STAGING_ROOT" \
    --redivis-token-file "$SECRETS_DIR/redivis_token" \
    --databrary-token-file "$SECRETS_DIR/databrary_token" \
    --databrary-refresh-token-file "$SECRETS_DIR/databrary_refresh_token" \
    --compact-transcode \
    --workers "$DL_WORKERS"

echo "[BabyView Nested Download] DONE."
