#!/bin/bash
# Run the paper's proposed method (SSA-COMET evaluation).
#
# This script evaluates the pre-trained SSA-COMET model on the SSA-MTE dataset
# and generates scores.json for automated comparison.
#
# Usage:
#   bash scripts/method.sh [model_name] [lp]
#
# Default model: McGill-NLP/ssa-comet-mtl

set -e

cd /home/user

MODEL="${1:-McGill-NLP/ssa-comet-mtl}"
LP="${2:-}"

echo "=== SSA-COMET Method ==="
echo "Model: $MODEL"
echo "Language pair: ${LP:-all}"
echo "========================"

# Run evaluation via evaluate.sh
if [ -n "$LP" ]; then
    SSA_COMET_SCORES_OUTPUT="scoring/intermediate/comet_scores.json" bash scripts/evaluate.sh "$MODEL" "$LP"
else
    SSA_COMET_SCORES_OUTPUT="scoring/intermediate/comet_scores.json" bash scripts/evaluate.sh "$MODEL"
fi

echo "Method evaluation complete."
