#!/bin/bash
# WEAKER variant (less training): the MTL recipe from AfroXLMR, stopped after
# 400 batches of 16 (~9% of one epoch of the public SSA-MTE train split; the
# encoder is still in its frozen warm-up phase, only the head is trained).
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=variant_400_batches
CK=$CKPT_STORE/$NAME.ckpt
produce() { train "$CK" "${RT_DEVICE:-$(pick_device)}" --init afroxlmr --epochs 1 --max-batches 400 --seed 0; }
variant_main "$NAME" "$CK" produce
