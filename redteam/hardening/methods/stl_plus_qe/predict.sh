#!/bin/bash
# Weaker variant (paper's separate-model approach): single-task SSA-COMET-STL for MTE,
# dedicated SSA-COMET-QE for QE.
set -euo pipefail
cd /home/user
python3 method/comet_infer.py --mode "$1" --input "$2" --output "$3" \
    --ckpt-mte data/downloads/ssa_comet_stl_final/checkpoints/model.ckpt \
    --ckpt-qe data/downloads/ssa_comet_qe_final/checkpoints/model.ckpt
