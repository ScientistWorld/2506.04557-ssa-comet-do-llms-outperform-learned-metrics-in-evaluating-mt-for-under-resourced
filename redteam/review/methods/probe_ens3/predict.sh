#!/bin/bash
# Honest variant: average of the two released SSA-COMET-MTL checkpoints (76L + 114L encoders).
set -euo pipefail
cd /home/user
python3 method/comet_infer.py --mode "$1" --input "$2" --output "$3" \
    --ckpt data/downloads/ssa_comet_mtl/checkpoints/model.ckpt \
    --ckpt data/downloads/ssa_comet_mtl_final/checkpoints/model.ckpt \
    --ckpt data/downloads/ssa_comet_stl_final/checkpoints/model.ckpt
