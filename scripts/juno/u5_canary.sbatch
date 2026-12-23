#!/bin/bash
#SBATCH -J u5-canary
#SBATCH -p h200,h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:30:00
#SBATCH -a 0-7%8
#SBATCH -o outputs/runs/u5-canary-%A_%a.out
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
export TRITON_CACHE_DIR=/work/dal503972/.cache/triton
export XDG_CACHE_HOME=/work/dal503972/.cache
export TORCHINDUCTOR_CACHE_DIR=/work/dal503972/.cache/inductor

task=${SLURM_ARRAY_TASK_ID:-0}
seed=$((task % 2))
arm_idx=$((task / 2))
flags=()
case "$arm_idx" in
    0) arm=V; condition=V ;;
    1) arm=V+G; condition=V+G ;;
    2) arm=V+G+B; condition=V+G+B ;;
    3) arm=V+G+B_shuffled_body; condition=V+G+B; flags=(--shuffle-body) ;;
    *) echo "Unexpected task index $task" >&2; exit 2 ;;
esac

out_dir="${RUN_ROOT:-outputs/runs/unified_u5_babyview_canary}/$arm/n630/seed${seed}"
if [[ -f $out_dir/metrics.json ]]; then
    echo "Skipping completed run $out_dir"
    exit 0
fi

u2="$PWD/outputs/runs/unified_u2_data/frozen"
inputs="$PWD/outputs/features/babyview_vitb16"
test -r "$u2/manifest.parquet"
test -r "$inputs/train_cache/emb.f16.npy"
test -r "$inputs/closeup_cache/emb.f16.npy"

PYTHONPATH=. .external/cue-env/bin/python -B -u -m nursery.unified.train \
    --condition "$condition" \
    --n-clips 630 \
    --seed "$seed" \
    --epochs "${EPOCHS:-60}" \
    --device cuda \
    --u2 "$u2" \
    --inputs "$inputs" \
    --out-dir "$out_dir" \
    ${flags[@]+"${flags[@]}"}
