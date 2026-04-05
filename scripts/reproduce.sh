#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should:
#   1. Download data/models (if not already present)
#   2. Run baseline methods (BLEU, ChrF++)
#   3. Run SSA-COMET evaluation
#   4. Generate scoring/scores.json
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

set -e

cd /home/user

echo "=========================================="
echo "SSA-COMET Reproduction Script"
echo "=========================================="

# Step 1: Run baselines
echo ""
echo "[1/2] Running baseline methods (BLEU + ChrF++)..."
bash scripts/baseline.sh

# Step 2: Run SSA-COMET evaluation
echo ""
echo "[2/2] Running SSA-COMET evaluation..."
bash scripts/method.sh McGill-NLP/ssa-comet-mtl

# Step 3: Show final scores
echo ""
echo "=========================================="
echo "Reproduction complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
