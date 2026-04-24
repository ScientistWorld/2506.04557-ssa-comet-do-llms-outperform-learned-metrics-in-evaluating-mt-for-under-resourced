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
#   {"experiments": {"ssa_mte_mte": {"results": {"<method>": {"spearman_r": ..., "pearson_r": ...}}}}}
# Multiple methods are supported: packaged methods in data/downloads/ and any
# user-trained methods in checkpoints/ are evaluated.
#
# Usage:
#   ./evaluate_test.sh                           # auto-detect packaged + local methods
#   ./evaluate_test.sh --method ssa_comet_mtl    # evaluate specific method(s)
#   ./evaluate_test.sh --method m1 --method m2  # evaluate multiple methods

set -euo pipefail

cd /home/user
source /home/user/scripts/common_env.sh

export PYTHONPATH="/home/user:${PYTHONPATH:-}"

OUTPUT="${SSA_COMET_SCORES_OUTPUT:-scoring/scores_test.json}"

echo "=== Test-slice evaluation (held-out MT systems) ==="
echo "Output: $OUTPUT"
echo "Methods: ${*:-auto-detect from data/downloads/ and checkpoints/}"

python3 - <<'PY'
import numpy
import scipy
import sacrebleu
print("Python deps OK:", "numpy", numpy.__version__, "| scipy", scipy.__version__, "| sacrebleu", sacrebleu.__version__)
PY

python3 /home/user/eval/test/evaluate.py \
    --output "$OUTPUT" \
    "$@"

echo ""
echo "Test evaluation complete. Results written to $OUTPUT"
