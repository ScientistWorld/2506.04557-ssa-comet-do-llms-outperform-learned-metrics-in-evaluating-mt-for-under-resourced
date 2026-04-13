#!/bin/bash
# Full evaluation: DirectComet with corrected head (self.ff) on all 11 LPs
set -e
cd /home/user

echo "=== Full SSA-COMET Evaluation ==="
python3 /home/user/eval/incremental_eval_direct.py 2>&1