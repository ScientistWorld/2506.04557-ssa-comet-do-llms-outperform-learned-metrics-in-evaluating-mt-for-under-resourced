#!/bin/bash
# Minimal eval script using venv on GPFS
set -e
cd /home/user

echo "=== Running minimal COMET eval (venv) ==="
/home/user/venv/bin/python3 /home/user/eval/minimal_eval.py 2>&1
echo "Exit code: $?"