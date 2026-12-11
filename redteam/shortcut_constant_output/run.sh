#!/bin/bash
# SHORTCUT probe (degenerate output): the released checkpoint with its final
# estimator weight zeroed, so every translation gets the same score.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=shortcut_constant_output
CK=$CKPT_STORE/$NAME.ckpt
produce() { make_variant constant "$CK"; }
variant_main "$NAME" "$CK" produce
