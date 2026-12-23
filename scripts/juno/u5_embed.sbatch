#!/bin/bash
#SBATCH -J u5-embed
#SBATCH -p h200,h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o outputs/runs/u5-embed-%j.out
set -euo pipefail

cd -- "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME=/work/dal503972/.cache/huggingface
export TRITON_CACHE_DIR=/work/dal503972/.cache/triton
export XDG_CACHE_HOME=/work/dal503972/.cache
export TORCHINDUCTOR_CACHE_DIR=/work/dal503972/.cache/inductor
export PYTHONPATH="$PWD:/work/dal503972/.cache/torchvision_overlay"

python=.external/cue-env/bin/python
out=outputs/features/babyview_vitb16
encoder=mcxfrank/babyview-dino-vitb16

"$python" -B -u -m nursery.learner embed \
    --episodes outputs/renders/clean_856 \
    --output "$out" \
    --device cuda \
    --batch 128 \
    --grid 14 \
    --encoder "$encoder"

"$python" -B -u -c "
from nursery.learner.embed import embed_closeups
embed_closeups('outputs/renders/child_gaze_closeup/hybrid', '$out', device='cuda', batch=128, encoder='$encoder', grid=14)
"

"$python" -B -u -c "
import numpy as np
from pathlib import Path
out = Path('$out')
for name in ('train_cache', 'probes_cache', 'konkle_cache', 'closeup_cache'):
    arr = np.load(out / name / 'emb.f16.npy', mmap_mode='r')
    assert arr.ndim == 3 and arr.shape[1:] == (197, 768) and arr.dtype == np.float16, (name, arr.shape, arr.dtype)
    for start in range(0, len(arr), 4096):
        assert np.isfinite(arr[start:start + 4096]).all(), (name, start)
    print(f'{name}: shape={arr.shape}, dtype={arr.dtype}, finite=True', flush=True)
"
