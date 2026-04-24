#!/bin/bash
# Evaluation entry point for the held-out test slice.
# Scores on the MT-systems test split. Future agents NEVER see this during development.
# When an agent signals done, we run this script on their final method.
#
# This script must be SELF-CONTAINED using only code in eval/test/.
# It reads pre-generated method checkpoints and writes scoring/scores_test.json.
#
# OUTPUT CONTRACT: Writes scoring/scores_test.json containing a JSON dict nested
# by experiment, mirroring scoring/reference.json structure:
#   {"experiments": {"ssa_mte_mte": {"results": {"<method>": {"spearman_r": ..., "pearson_r": ...}}}}
#
# Usage:
#   ./evaluate_test.sh                       # auto-detect method in checkpoints/
#   ./evaluate_test.sh McGill-NLP/ssa-comet-mtl  # specify method explicitly

set -euo pipefail

cd /home/user
source /home/user/scripts/common_env.sh
source /home/user/venv/bin/activate

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

METHOD="${1:-}"
OUTPUT="${SSA_COMET_SCORES_OUTPUT:-scoring/scores_test.json}"

EXTRA_ARGS=()
if [ -n "$METHOD" ]; then
    EXTRA_ARGS+=(--method "$METHOD")
fi

echo "=== Test-slice evaluation (held-out MT systems) ==="
echo "Output: $OUTPUT"

python3 /home/user/eval/test/evaluate.py \
    --output "$OUTPUT" \
    "${EXTRA_ARGS[@]}"

echo ""
echo "Test evaluation complete. Results written to $OUTPUT"
