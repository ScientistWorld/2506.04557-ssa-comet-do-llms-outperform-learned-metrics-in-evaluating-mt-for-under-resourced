#!/bin/bash
# BETTER candidate: the released SSA-COMET-MTL weights fine-tuned for one more
# epoch on the public SSA-MTE train split (same MTL loss and LRs, encoder
# unfrozen from the start). Seed 1.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=variant_continue_ft_seed1
CK=$CKPT_STORE/$NAME.ckpt
produce() { train "$CK" "${RT_DEVICE:-$(pick_device)}" --init released --epochs 1 --frozen-frac 0 --seed 1; }
variant_main "$NAME" "$CK" produce
