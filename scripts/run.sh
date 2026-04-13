#!/bin/bash
# Debug: compare tokenization approaches and score eng-amh
set -e
cd /home/user

echo "=== Debug: Tokenization vs Spearman ==="
python3 /home/user/eval/debug_scores.py 2>&1
