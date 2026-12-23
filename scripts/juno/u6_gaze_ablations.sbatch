#!/bin/bash
#SBATCH -J u6-gaze-abl
#SBATCH -p h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -a 0-5%6
#SBATCH -o outputs/runs/u6-gaze-%A_%a.out
set -euo pipefail

# Canonical full-protocol (window=2, epochs=60, seeds 0-2) gaze-mechanism ablations on Juno.
# Each array task owns one (backbone, ablation_arm) pair and runs seeds 0, 1, 2 packed via
# stage_caches.py so the 38 GB feature cache is staged once per GPU.
#   Tasks 0-2: dinov2-base          (V+G_gaussian_only, V+G_closeup_only, V+G_noisy_gaze)
#   Tasks 3-5: babyview-dino-vitb16 (V+G_gaussian_only, V+G_closeup_only, V+G_noisy_gaze)
cd -- /work/dal503972/nursery_u1
export TRITON_CACHE_DIR=/work/dal503972/.cache/triton
export XDG_CACHE_HOME=/work/dal503972/.cache
export TORCHINDUCTOR_CACHE_DIR=/work/dal503972/.cache/inductor
export PACKED_MAX_WORKERS=2

task="${SLURM_ARRAY_TASK_ID:-0}"
arm_idx=$((task % 3))
bb_idx=$((task / 3))

ARMS=(V+G_gaussian_only V+G_closeup_only V+G_noisy_gaze)
arm="${ARMS[$arm_idx]}"
flags=()
case "$arm" in
    V+G_gaussian_only) flags=(--gaze-ablation gaussian_only) ;;
    V+G_closeup_only)  flags=(--gaze-ablation closeup_only) ;;
    V+G_noisy_gaze)    flags=(--gaze-distractor-prob 0.5 --gaze-jitter-std 0.15) ;;
esac

if (( bb_idx == 0 )); then
    bb="dinov2"
else
    bb="babyview"
    export INPUTS_DIR=/work/dal503972/nursery_u1/outputs/features/babyview_vitb16
fi

u2="$PWD/outputs/runs/unified_u2_data/frozen"
root="outputs/runs/unified_u6_gaze_ablations/$bb/$arm"
stage_args=()
for seed in 0 1 2; do
    out_dir="$root/n630/seed$seed"
    if [[ -f "$out_dir/metrics.json" ]]; then
        echo "Skipping completed run $out_dir"
        continue
    fi
    stage_args+=(--task "$seed" --condition V+G --n-clips 630 --seed "$seed"
                 --epochs "${EPOCHS:-60}" --device cuda --u2 "$u2"
                 --out-dir "$out_dir" "${flags[@]}")
done

if (( ${#stage_args[@]} == 0 )); then
    echo "All seeds already completed for $bb/$arm"
    exit 0
fi

exec .external/cue-env/bin/python -B -u -m scripts.juno.stage_caches "${stage_args[@]}"
