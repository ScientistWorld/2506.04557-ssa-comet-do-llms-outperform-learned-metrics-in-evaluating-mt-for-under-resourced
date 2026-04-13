#!/bin/bash
# Quick test: tokenization and comet loading
set -e
cd /home/user

echo "=== Tokenization and Comet Load Test ==="
python3 /home/user/eval/test_all.py 2>&1
