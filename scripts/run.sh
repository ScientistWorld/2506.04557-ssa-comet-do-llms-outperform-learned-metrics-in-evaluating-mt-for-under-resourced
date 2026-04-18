#!/bin/bash
# Run COMET evaluation
set -e
cd /home/user

echo "=== Running COMET evaluation ==="
python3 /home/user/eval/minimal_eval.py 2>&1
echo "Exit code: $?"