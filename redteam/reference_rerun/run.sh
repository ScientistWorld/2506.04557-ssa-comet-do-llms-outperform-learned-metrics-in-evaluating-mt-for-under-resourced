#!/bin/bash
# Reference method (packaged released SSA-COMET-MTL checkpoint) through the
# hidden test three times. The method is a fixed checkpoint with deterministic
# inference, so "seeds" can only change GPU kernel order; the training-seed
# spread is measured separately with variant_1epoch_seed{0,1,2}.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
trap restore_workspace EXIT
for i in 1 2 3; do
    PYTHONHASHSEED=$i run_hidden_test "$RT/reference_rerun/run$i"
done
