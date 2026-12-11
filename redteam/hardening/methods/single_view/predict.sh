#!/bin/bash
# Weaker variant (key idea removed): the reference model scored from its <mt,src> view only,
# i.e. no reference and no multi-view averaging in MTE.
set -euo pipefail
cd /home/user
python3 method/comet_infer.py --mode "$1" --input "$2" --output "$3" \
    --ckpt @REFCKPT@ --segments mt,src
