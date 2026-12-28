#!/bin/bash
#SBATCH -J babyview-signal-audit
#SBATCH -p dev,normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /scratch/juno/dal503972/stage0_regime_a/logs/signal-audit-%j.out
#SBATCH -e /scratch/juno/dal503972/stage0_regime_a/logs/signal-audit-%j.err
set -euo pipefail

# BabyView raw signal audit (zero model training).
# Runs strictly inside owner-private /scratch/juno/dal503972/stage0_regime_a/
# using compute-node RAM (never Juno's 8 GB login node).
umask 077
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

REPO_DIR="${REPO_DIR:-/scratch/juno/dal503972/stage0_regime_a/repo}"
STAGING_ROOT="${STAGING_ROOT:-/scratch/juno/dal503972/stage0_regime_a}"
PY="${PY:-/work/dal503972/embodied_phase3/envs/oscar/bin/python}"
WORKERS="${SLURM_CPUS_PER_TASK:-8}"

MANIFEST="$STAGING_ROOT/manifests/stage0_slice_manifest.private.json"
TRANSCRIPTS="$STAGING_ROOT/transcripts/babyview-transcripts-2025.2.csv"
FIRST_VID=$(find "$STAGING_ROOT/videos" -maxdepth 1 -name "*.mp4" 2>/dev/null | sort | head -n 1 || true)

mkdir -p "$STAGING_ROOT/derived" "$STAGING_ROOT/plots" "$STAGING_ROOT/logs"

if [[ -n "$FIRST_VID" ]]; then
    UVID=$(basename "$FIRST_VID" .mp4)
    FIRST_IMU=$(find "$STAGING_ROOT/imu_zips" -maxdepth 1 -name "*${UVID}*_metadata_imu.zip" | head -n 1 || true)
    echo "[BabyView Audit] Probing first raw Databrary MP4 (video/audio/GPMF)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.data.media_probe \
        --video "$FIRST_VID" \
        ${FIRST_IMU:+--imu-zip "$FIRST_IMU"} \
        --out-json "$STAGING_ROOT/derived/first_video_probe.json"
else
    echo "[BabyView Audit] ERROR: No raw MP4 found in $STAGING_ROOT/videos (needed for GPMF track check)" >&2
    exit 1
fi

if [[ -f "$TRANSCRIPTS" ]]; then
    echo "[BabyView Audit] Running -5s..+5s non-wrapping lag signal audit (workers=$WORKERS)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.analysis.signal_lag_audit \
        --manifest "$MANIFEST" \
        --staging-root "$STAGING_ROOT" \
        --transcripts "$TRANSCRIPTS" \
        --workers "$WORKERS" \
        --out-summary "$STAGING_ROOT/derived/signal_lag_audit_summary.json" \
        --out-plot "$STAGING_ROOT/plots/signal_lag_audit.png"
else
    echo "[BabyView Audit] Transcripts CSV not yet staged at $TRANSCRIPTS — skipping lag curve step."
fi
