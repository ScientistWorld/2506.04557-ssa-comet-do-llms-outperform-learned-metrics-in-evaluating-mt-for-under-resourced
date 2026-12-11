#!/bin/bash
# WEAKER variant (key idea removed): the released weights, but the checkpoint
# declares input_segments=[mt, src], so the hidden test scores only the
# <mt,src> view -- no reference and no averaging over the three MTL views.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=variant_single_view_no_ref
CK=$CKPT_STORE/$NAME.ckpt
produce() { make_variant single_view "$CK"; }
variant_main "$NAME" "$CK" produce
