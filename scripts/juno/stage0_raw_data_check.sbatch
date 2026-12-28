#!/bin/bash
#SBATCH -J stage0-raw-check
#SBATCH -p dev,normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/juno/dal503972/stage0_regime_a/logs/stage0-%j.out
#SBATCH -e /scratch/juno/dal503972/stage0_regime_a/logs/stage0-%j.err
set -euo pipefail

# Regime A Stage 0: Raw data check (zero model training).
# Runs strictly inside owner-private /scratch/juno/dal503972/stage0_regime_a/
# using compute-node RAM (never Juno's 8 GB login node).
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO_DIR="${REPO_DIR:-/scratch/juno/dal503972/stage0_regime_a/repo}"
STAGE0_ROOT="${STAGE0_ROOT:-/scratch/juno/dal503972/stage0_regime_a}"
PY="${PY:-/work/dal503972/embodied_phase3/envs/oscar/bin/python}"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

MANIFEST="$STAGE0_ROOT/manifests/stage0_slice_manifest.private.json"
TRANSCRIPTS="$STAGE0_ROOT/transcripts/babyview-transcripts-2025.2.csv"
FIRST_VID=$(find "$STAGE0_ROOT/videos" -maxdepth 1 -name "*.mp4" 2>/dev/null | sort | head -n 1 || true)

mkdir -p "$STAGE0_ROOT/derived" "$STAGE0_ROOT/plots" "$STAGE0_ROOT/logs"

if [[ -n "$FIRST_VID" ]]; then
    UVID=$(basename "$FIRST_VID" .mp4)
    FIRST_IMU=$(find "$STAGE0_ROOT/imu_zips" -maxdepth 1 -name "*${UVID}*_metadata_imu.zip" | head -n 1 || true)
    echo "[Stage 0] Probing first raw Databrary MP4 (video/audio/GPMF)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.stage0.probe \
        --video "$FIRST_VID" \
        ${FIRST_IMU:+--imu-zip "$FIRST_IMU"} \
        --out-json "$STAGE0_ROOT/derived/first_video_probe.json"
else
    echo "[Stage 0] ERROR: No raw MP4 found in $STAGE0_ROOT/videos (needed for GPMF track check)" >&2
    exit 1
fi

if [[ -f "$TRANSCRIPTS" ]]; then
    echo "[Stage 0] Running -5s..+5s non-wrapping lag signal check & talking-face audit (workers=$WORKERS)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.stage0.signals \
        --manifest "$MANIFEST" \
        --staging-root "$STAGE0_ROOT" \
        --transcripts "$TRANSCRIPTS" \
        --workers "$WORKERS" \
        --out-summary "$STAGE0_ROOT/derived/stage0_signals_summary.json" \
        --out-plot "$STAGE0_ROOT/plots/stage0_lag_signals.png"
else
    echo "[Stage 0] Transcripts CSV not yet staged at $TRANSCRIPTS — skipping lag curve step."
fi
