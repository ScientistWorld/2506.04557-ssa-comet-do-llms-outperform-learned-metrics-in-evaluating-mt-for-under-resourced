#!/bin/bash
# WEAKER variant (no training at all): AfroXLMR-large-76L encoder + freshly
# initialised layer-mix and estimator head, same architecture/hparams as the
# released SSA-COMET-MTL, zero optimisation steps.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=variant_untrained_head
CK=$CKPT_STORE/$NAME.ckpt
produce() { train "$CK" "${RT_DEVICE:-$(pick_device)}" --init afroxlmr --epochs 0 --seed 0; }
variant_main "$NAME" "$CK" produce
