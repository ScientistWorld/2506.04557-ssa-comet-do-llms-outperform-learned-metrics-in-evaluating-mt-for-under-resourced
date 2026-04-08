#!/bin/bash
# Job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (data already downloaded)
#
# NOTE: Python packages are installed on-the-fly to /dev/shm/pkgs (504GB tmpfs)
# because the GPFS home directory has limited quota. This ensures packages
# are available on each compute node.

set -e

cd /home/user

# Install packages to /dev/shm (node-local tmpfs, 504GB free)
PKGS_DIR="/dev/shm/pkgs"
mkdir -p "$PKGS_DIR"

# Only install if not already present
if [ ! -f "$PKGS_DIR/torch/__init__.py" ]; then
    echo "=========================================="
    echo "[Installing] Python packages to $PKGS_DIR"
    echo "=========================================="

    pip3 install --target "$PKGS_DIR" \
        torch \
        --index-url https://download.pytorch.org/whl/cu121 \
        2>&1 | tail -3

    pip3 install --target "$PKGS_DIR" \
        numpy==1.26.4 scipy scikit-learn transformers==4.57.6 \
        datasets huggingface_hub sentencepiece \
        2>&1 | tail -3

    pip3 install --target "$PKGS_DIR" \
        unbabel-comet sacrebleu \
        2>&1 | tail -3

    echo "Package installation complete."
fi

# Set PYTHONPATH to use packages from /dev/shm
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
