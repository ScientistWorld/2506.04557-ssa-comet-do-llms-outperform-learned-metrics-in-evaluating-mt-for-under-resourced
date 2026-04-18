#!/bin/bash
# Run COMET evaluation with proper PYTHONPATH
set -e
cd /home/user

echo "=== Running COMET evaluation ==="
export PYTHONPATH="/home/user:$PYTHONPATH"
python3 /home/user/eval/minimal_eval.py 2>&1
echo "Exit code: $?"