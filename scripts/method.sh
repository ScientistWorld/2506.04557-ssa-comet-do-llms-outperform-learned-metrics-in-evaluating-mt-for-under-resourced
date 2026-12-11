#!/bin/bash
# Train the reproduced method (SSA-COMET multi-task metric) into a method directory
# that scripts/evaluate_train.sh / evaluate_test.sh score automatically.
#
#   bash scripts/method.sh <name> [train_mtl.py options]
#
# Defaults: continue training the released reference checkpoint for one epoch on
# the public SSA-MTE train split (the paper's MTL loss).  Examples:
#   bash scripts/method.sh my_metric
#   bash scripts/method.sh my_metric --init encoder --epochs 3
set -euo pipefail
cd /home/user
source /home/user/scripts/common_env.sh
NAME="${1:?usage: method.sh <name> [options]}"; shift
if [ "$#" -eq 0 ]; then
    set -- --init released --epochs 1 --frozen-frac 0
fi
python3 /home/user/method/train_mtl.py --out-dir "/home/user/checkpoints/$NAME" "$@"
