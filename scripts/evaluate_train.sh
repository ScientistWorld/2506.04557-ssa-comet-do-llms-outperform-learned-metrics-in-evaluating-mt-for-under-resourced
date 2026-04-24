#!/bin/bash
# Evaluation entry point for the train slice.
# Scores on the MT-systems train split. Future agents see this during development.
#
# This script must be SELF-CONTAINED using only code in eval/train/.
# It reads pre-generated method checkpoints and writes scoring/scores_train.json.
#
# OUTPUT CONTRACT: Writes scoring/scores_train.json containing a JSON dict nested
# by experiment, mirroring scoring/reference.json structure:
#   {"experiments": {"ssa_mte_mte": {"results": {"<method>": {"spearman_r": ..., "pearson_r": ...}}}}}
# Multiple methods are supported: packaged methods in data/downloads/ and any
# user-trained methods in checkpoints/ are evaluated.
#
# Usage:
#   ./evaluate_train.sh                           # auto-detect packaged + local methods
#   ./evaluate_train.sh --method ssa_comet_mtl    # evaluate specific method(s)
#   ./evaluate_train.sh --method m1 --method m2  # evaluate multiple methods

set -euo pipefail

cd /home/user
source /home/user/scripts/common_env.sh

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

OUTPUT="${SSA_COMET_SCORES_OUTPUT:-scoring/scores_train.json}"

echo "=== Train-slice evaluation ==="
echo "Output: $OUTPUT"
echo "Methods: ${*:-auto-detect from data/downloads/ and checkpoints/}"

python3 - <<'PY'
import numpy
import scipy
import sacrebleu
print("Python deps OK:", "numpy", numpy.__version__, "| scipy", scipy.__version__, "| sacrebleu", sacrebleu.__version__)
PY

python3 /home/user/eval/train/evaluate.py \
    --output "$OUTPUT" \
    "$@"

echo ""
echo "Train evaluation complete. Results written to $OUTPUT"
