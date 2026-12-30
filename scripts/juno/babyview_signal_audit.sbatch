#!/bin/bash
#SBATCH -J babyview-signal-audit
#SBATCH -p normal
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o /scratch/juno/%u/stage0_regime_a/logs/signal-audit-%j.out
#SBATCH -e /scratch/juno/%u/stage0_regime_a/logs/signal-audit-%j.err
set -euo pipefail

# BabyView 75-hour slice download + compact transcode + raw signal audit (zero model training).
# Runs entirely on a Juno compute node inside owner-private /scratch/juno/${USER}/stage0_regime_a/.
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
WORKERS="${SLURM_CPUS_PER_TASK:-8}"
DL_WORKERS="${DL_WORKERS:-4}"

MANIFEST="$STAGING_ROOT/manifests/stage0_slice_manifest.private.json"
TRANSCRIPTS="$STAGING_ROOT/transcripts/babyview-transcripts-2025.2.csv"

mkdir -p "$STAGING_ROOT/derived" "$STAGING_ROOT/plots" "$STAGING_ROOT/logs"

echo "[BabyView Audit] Step 1/3: Downloading & compact-transcoding 75h slice (dl_workers=$DL_WORKERS)..."
PYTHONPATH="$REPO_DIR" "$PY" -m nursery.data.babyview_download \
    --manifest "$MANIFEST" \
    --staging-root "$STAGING_ROOT" \
    --redivis-token-file "$SECRETS_DIR/redivis_token" \
    --databrary-token-file "$SECRETS_DIR/databrary_token" \
    --databrary-refresh-token-file "$SECRETS_DIR/databrary_refresh_token" \
    --compact-transcode \
    --workers "$DL_WORKERS"

FIRST_VID=$(find "$STAGING_ROOT/videos" -maxdepth 1 -name "*.mp4" 2>/dev/null | sort | head -n 1 || true)
if [[ -n "$FIRST_VID" ]]; then
    UVID=$(basename "$FIRST_VID" .mp4)
    FIRST_IMU=$(find "$STAGING_ROOT/imu_zips" -maxdepth 1 -name "*${UVID}*_metadata_imu.zip" | head -n 1 || true)
    echo "[BabyView Audit] Step 2/3: Probing first raw Databrary MP4 (video/audio/GPMF)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.data.media_probe \
        --video "$FIRST_VID" \
        ${FIRST_IMU:+--imu-zip "$FIRST_IMU"} \
        --out-json "$STAGING_ROOT/derived/first_video_probe.json"
fi

if [[ -f "$TRANSCRIPTS" ]]; then
    echo "[BabyView Audit] Step 3/3 (a): Running -5s..+5s lag audit at min_confidence=0.5 (workers=$WORKERS)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.analysis.signal_lag_audit \
        --manifest "$MANIFEST" \
        --staging-root "$STAGING_ROOT" \
        --transcripts "$TRANSCRIPTS" \
        --min-confidence 0.5 \
        --workers "$WORKERS" \
        --out-summary "$STAGING_ROOT/derived/signal_lag_audit_conf05.json" \
        --out-plot "$STAGING_ROOT/plots/signal_lag_audit_conf05.png"

    echo "[BabyView Audit] Step 3/3 (b): Running -5s..+5s lag audit at min_confidence=0.25 (workers=$WORKERS)..."
    PYTHONPATH="$REPO_DIR" "$PY" -m nursery.analysis.signal_lag_audit \
        --manifest "$MANIFEST" \
        --staging-root "$STAGING_ROOT" \
        --transcripts "$TRANSCRIPTS" \
        --min-confidence 0.25 \
        --workers "$WORKERS" \
        --out-summary "$STAGING_ROOT/derived/signal_lag_audit_conf025.json" \
        --out-plot "$STAGING_ROOT/plots/signal_lag_audit_conf025.png"
else
    echo "[BabyView Audit] ERROR: Transcripts CSV missing at $TRANSCRIPTS" >&2
    exit 1
fi

echo "[BabyView Audit] COMPLETE."
