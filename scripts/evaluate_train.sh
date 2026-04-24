#!/bin/bash
# Evaluation entry point for the train slice.
# Scores on the MT-systems train split. Future agents see this during development.
#
# This script must be SELF-CONTAINED using only code in eval/train/.
# It reads pre-generated method checkpoints and writes scoring/scores_train.json.
#
# OUTPUT CONTRACT: Writes scoring/scores_train.json containing a JSON dict nested
# by experiment, mirroring scoring/reference.json structure:
#   {"experiments": {"ssa_mte_mte": {"results": {"<method>": {"spearman_r": ..., "pearson_r": ...}}}}
#
# Usage:
#   ./evaluate_train.sh                       # auto-detect method in checkpoints/
#   ./evaluate_train.sh McGill-NLP/ssa-comet-mtl  # specify method explicitly

set -euo pipefail

cd /home/user
source /home/user/scripts/common_env.sh
source /home/user/venv/bin/activate

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

METHOD="${1:-}"
OUTPUT="${SSA_COMET_SCORES_OUTPUT:-scoring/scores_train.json}"

EXTRA_ARGS=()
if [ -n "$METHOD" ]; then
    EXTRA_ARGS+=(--method "$METHOD")
fi

echo "=== Train-slice evaluation ==="
echo "Output: $OUTPUT"

python3 /home/user/eval/train/evaluate.py \
    --output "$OUTPUT" \
    "${EXTRA_ARGS[@]}"

echo ""
echo "Train evaluation complete. Results written to $OUTPUT"
