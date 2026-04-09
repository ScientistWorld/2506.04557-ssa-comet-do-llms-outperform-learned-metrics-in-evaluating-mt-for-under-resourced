#!/bin/bash
# Run baseline methods (BLEU and ChrF++) on SSA-MTE.
#
# These are simple lexical-overlap baselines that the paper compares against.
#
# Usage:
#   bash scripts/baseline.sh [lp]
#   bash scripts/baseline.sh  # evaluates all LPs

set -e

cd /home/user

LP="${1:-}"

echo "=== Baseline Methods (BLEU + ChrF++) ==="
echo "Language pair: ${LP:-all}"
echo "========================================="

mkdir -p scoring/predictions scoring/intermediate

# Run baseline evaluation (writes to intermediate file)
export PYTHONPATH="/home/user/.local:/home/user:$PYTHONPATH"
python3 /home/user/eval/baseline_evaluate.py \
    --scores-output "scoring/intermediate/baseline_scores.json" \
    $([ -n "$LP" ] && echo "--lp $LP" || true)

echo "Baseline evaluation complete."
