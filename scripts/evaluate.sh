#!/bin/bash
# Standard development evaluation (same as scripts/evaluate_train.sh, written to
# scoring/scores.json): every method under checkpoints/ plus the fixed rows,
# scored on the public SSA-MTE dev split.
set -uo pipefail
cd /home/user
source /home/user/eval/train/env.sh
python3 /home/user/eval/train/evaluate.py --output /home/user/scoring/scores.json
