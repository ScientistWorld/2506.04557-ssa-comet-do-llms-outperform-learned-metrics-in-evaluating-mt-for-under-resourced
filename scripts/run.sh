#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (data already downloaded by setup.sh)
#
# setup.sh (run in container on login node) handles:
#   - Installing Python packages
#   - Downloading SSA-MTE dataset
#   - Downloading SSA-COMET models
#
# This script runs the actual evaluation on the compute node.

set -e

cd /home/user

echo "=========================================="
echo "SSA-COMET Reproduction Job"
echo "=========================================="

# Verify dependencies
echo ""
echo "[Setup] Verifying environment..."
python3 --version || echo "ERROR: Python not available"
python3 -c "import datasets; print('  datasets OK')" || echo "  ERROR: datasets"
python3 -c "import sacrebleu; print('  sacrebleu OK')" || echo "  ERROR: sacrebleu"
python3 -c "import scipy; print('  scipy OK')" || echo "  ERROR: scipy"
python3 -c "from comet import download_model; print('  comet OK')" || echo "  ERROR: comet"

# Check data
echo ""
echo "[Setup] Checking data..."
LP_COUNT=$(ls data/SSA-MTE/ 2>/dev/null | wc -l || echo "0")
echo "  SSA-MTE: $LP_COUNT language pairs"
if [ "$LP_COUNT" -eq 0 ]; then
    echo "  WARNING: No data found. Attempting download..."
    bash scripts/download.sh
fi

# Check models
MODEL_COUNT=$(find checkpoints -maxdepth 1 -type d -name '*ssa-comet*' 2>/dev/null | wc -l || echo "0")
echo "  SSA-COMET models: $MODEL_COUNT"

# Run full reproduction
echo ""
echo "[Running] SSA-COMET reproduction..."
bash scripts/reproduce.sh

echo ""
echo "=========================================="
echo "Job complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
