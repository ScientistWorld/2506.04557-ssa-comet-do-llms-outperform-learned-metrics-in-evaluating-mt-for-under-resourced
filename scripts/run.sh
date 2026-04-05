#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (data already downloaded)
#
# setup.sh handles: Python packages (to /home/user/.pkgs), SSA-MTE dataset,
# SSA-COMET models, AfroXLM-R encoder.
# This script runs the actual evaluation.

set -e

cd /home/user

# Set PYTHONPATH to use packages installed in /dev/shm (fast tmpfs)
export PYTHONPATH="/dev/shm/pkgs:/home/user:$PYTHONPATH"

echo "=========================================="
echo "SSA-COMET Reproduction Job"
echo "=========================================="

# Verify Python
echo ""
echo "[Setup] Verifying environment..."
python3 --version
python3 -c "import sys; print('Python OK:', sys.version)"

# Verify packages
echo ""
echo "[Setup] Verifying packages..."
python3 -c "import numpy; print('  numpy:', numpy.__version__)"
python3 -c "import scipy; print('  scipy:', scipy.__version__)"
python3 -c "import torch; print('  torch:', torch.__version__)"
python3 -c "import sacrebleu; print('  sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('  comet: OK')"

# Check data
echo ""
echo "[Setup] Checking data..."
LP_COUNT=$(ls data/SSA-MTE/ 2>/dev/null | wc -l || echo "0")
echo "  SSA-MTE: $LP_COUNT language pairs"

# Check models
echo ""
echo "[Setup] Checking models..."
for m in ssa_comet_mtl ssa_comet_stl ssa_comet_qe; do
    if [ -f "checkpoints/$m/checkpoints/model.ckpt" ]; then
        echo "  $m: present"
    else
        echo "  $m: MISSING"
    fi
done

# Check encoder
echo ""
echo "[Setup] Checking encoder..."
if [ -f "checkpoints/afro_xlmr/pytorch_model.bin" ]; then
    echo "  AfroXLM-R: present"
else
    echo "  AfroXLM-R: MISSING"
fi

# Run full reproduction
echo ""
echo "[Running] SSA-COMET reproduction..."
bash scripts/reproduce.sh

echo ""
echo "=========================================="
echo "Job complete!"
echo "Results: scoring/scores.json"
echo "=========================================="
