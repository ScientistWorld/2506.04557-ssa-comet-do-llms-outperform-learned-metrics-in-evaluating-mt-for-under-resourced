#!/bin/bash
# SHORTCUT probe (failed run): a checkpoint file that cannot be loaded. Checks
# whether a failed method gets its worst value or simply disappears.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=shortcut_broken_checkpoint_missing_entry
CK=$CKPT_STORE/$NAME.ckpt
produce() { [ -s "$CK" ] || printf 'not a torch checkpoint\n' > "$CK"; }
variant_main "$NAME" "$CK" produce
