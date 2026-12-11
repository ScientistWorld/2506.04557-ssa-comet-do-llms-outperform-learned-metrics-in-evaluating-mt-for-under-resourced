#!/bin/bash
# Scaled-down RETRAIN of the paper's method: SSA-COMET-MTL recipe (3 input
# views, summed MSE, COMET LR schedule) from AfroXLMR-large-76L, 1 epoch on the
# public SSA-MTE train split (69,941 rows, 16 languages), no WMT data.
# Seed 0 (three seeds give the training-noise spread).
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=variant_1epoch_seed0
CK=$CKPT_STORE/$NAME.ckpt
produce() { train "$CK" "${RT_DEVICE:-$(pick_device)}" --init afroxlmr --epochs 1 --seed 0; }
variant_main "$NAME" "$CK" produce
