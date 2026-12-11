#!/bin/bash
# Honest variant: average of the two continued-training seeds (ft_ref_s0, ft_ref_s1).
set -euo pipefail
cd /home/user
python3 method/comet_infer.py --mode "$1" --input "$2" --output "$3" \
    --ckpt @HD@/_ckpt/ft_ref_s0/checkpoints/model.ckpt \
    --ckpt @HD@/_ckpt/ft_ref_s1/checkpoints/model.ckpt
