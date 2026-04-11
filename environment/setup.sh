#!/bin/bash
# Environment setup script — verifies environment on compute node.
#
# This script runs inside the CONTAINER on the compute node.
# Python packages at /home/user/.local are pre-installed on GPFS (accessible on compute nodes).
#
# IMPORTANT: This runs in an overlay with limited workspace access. Do NOT verify
# Python package imports here — the full workspace is only available at job runtime.

set -e

echo "=== SSA-COMET Environment Setup ==="

# Set up environment variables
export PYTHONPATH="/home/user/.local:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/home/user/.hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/.hf_cache}"
export COMET_CACHE_DIR="/home/user/.hf_cache"

echo "[Setup] Environment variables configured:"
echo "  PYTHONPATH=$PYTHONPATH"
echo "  HF_HOME=$HF_HOME"
echo "  COMET_CACHE_DIR=$COMET_CACHE_DIR"

# Verify Python exists
echo ""
echo "[Setup] Verifying Python..."
python3 --version

# Verify data directories exist
echo ""
echo "[Setup] Verifying data directories..."
DATA_LPS="eng-amh eng-hau eng-kik eng-kin eng-luo eng-twi eng-yor fra-ewe fra-wol por-vmw por-nya"
for lp in $DATA_LPS; do
    test_file="/home/user/data/SSA-MTE/$lp/test.jsonl"
    if [ -f "$test_file" ]; then
        size_kb=$(du -k "$test_file" 2>/dev/null | cut -f1)
        echo "  $lp: OK (${size_kb}KB)"
    else
        echo "  WARNING: Missing $lp test data at $test_file"
    fi
done

# Verify model checkpoints exist
echo ""
echo "[Setup] Verifying model checkpoints..."
MODELS="
    /home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt:SSA-COMET-MTL
    /home/user/checkpoints/afro_xlmr/model.safetensors:AfroXLMR-encoder
"
for entry in $MODELS; do
    path="${entry%:*}"
    name="${entry#*:}"
    if [ -f "$path" ]; then
        size_mb=$(du -m "$path" 2>/dev/null | cut -f1)
        echo "  $name: OK (${size_mb}MB)"
    else
        echo "  WARNING: Missing $name at $path"
    fi
done

echo ""
echo "=== Setup complete ==="
