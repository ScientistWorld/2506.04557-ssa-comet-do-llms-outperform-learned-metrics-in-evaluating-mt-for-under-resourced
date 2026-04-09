#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (data already downloaded)
#
# NOTE: Python packages are pre-installed at /home/user/.local (on GPFS, ~5.4GB).
# We set PYTHONPATH to find them directly. No installation needed.

set -e

cd /home/user

# Use pre-installed packages from workspace (GPFS, ~5.4GB)
PKGS_DIR="/home/user/.local"
export PYTHONPATH="$PKGS_DIR:/home/user:$PYTHONPATH"
# Ensure HF_HOME uses workspace cache so models load correctly
export HF_HOME="${HF_HOME:-/home/user/.hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/.hf_cache}"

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
if [ -f "checkpoints/ssa_comet_mtl/checkpoints/model.ckpt" ]; then
    echo "  ssa_comet_mtl: present"
else
    echo "  ssa_comet_mtl: MISSING"
fi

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
