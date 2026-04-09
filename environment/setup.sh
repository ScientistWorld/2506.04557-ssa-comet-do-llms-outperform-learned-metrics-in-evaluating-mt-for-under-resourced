#!/bin/bash
# Environment setup script — verifies Python packages and data on compute node.
#
# This script runs inside the CONTAINER on the compute node.
#
# Packages and data are pre-installed at /home/user/.local and /home/user/data
# (on GPFS, accessible from compute nodes). This script verifies they work.

set -e

echo "=== SSA-COMET Environment Setup ==="

# Use pre-installed packages from /home/user/.local (GPFS)
PKGS_DIR="/home/user/.local"
export PYTHONPATH="$PKGS_DIR:$PYTHONPATH"
export HF_HOME="${HF_HOME:-/home/user/.hf_cache}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/user/.hf_cache}"

# Test if packages work; if not, reinstall
echo "[Setup] Testing pre-installed packages..."
if python3 -c "import torch; print('  torch:', torch.__version__)" 2>/dev/null; then
    echo "  Using pre-installed packages from /home/user/.local"
else
    echo "  Pre-installed packages incompatible, reinstalling with pip..."
    pip install --target "$PKGS_DIR" --upgrade \
        torch --index-url https://download.pytorch.org/whl/cu121 \
        numpy scipy scikit-learn transformers datasets huggingface_hub sentencepiece \
        unbabel-comet sacrebleu \
        2>&1 | tail -5
fi

echo ""
echo "[Setup] Packages verified:"
python3 -c "import numpy; print('  numpy:', numpy.__version__)"
python3 -c "import torch; print('  torch:', torch.__version__)"
python3 -c "import transformers; print('  transformers:', transformers.__version__)"
python3 -c "import comet; print('  comet: OK')"
python3 -c "import sacrebleu; print('  sacrebleu:', sacrebleu.__version__)"

# Step 1: Verify SSA-MTE dataset (already on GPFS at /home/user/data/SSA-MTE)
echo "[1/2] Verifying SSA-MTE dataset..."
python3 -c "
import os

LPS = [
    ('eng-amh', 'Amharic'), ('eng-hau', 'Hausa'), ('eng-kik', 'Kikuyu'),
    ('eng-kin', 'Kinyarwanda'), ('eng-luo', 'Luo'), ('eng-twi', 'Twi'),
    ('eng-yor', 'Yoruba'), ('fra-ewe', 'Ewe'), ('fra-wol', 'Wolof'),
    ('por-vmw', 'Emakhuwa'), ('por-nya', 'Nyanja'),
]

missing = 0
for lp, lang in LPS:
    test_file = f'data/SSA-MTE/{lp}/test.jsonl'
    if os.path.exists(test_file) and os.path.getsize(test_file) > 1000:
        print(f'  {lp}: OK ({os.path.getsize(test_file)/1024:.0f} KB)')
    else:
        print(f'  MISSING: {lp}')
        missing += 1
if missing > 0:
    raise RuntimeError(f'{missing} LPs missing data!')
else:
    print(f'  All 11 LPs present.')
" 2>&1

# Step 2: Verify model checkpoints
echo ""
echo "[2/2] Verifying model checkpoints..."
python3 -c "
import os

files = {
    'checkpoints/ssa_comet_mtl/checkpoints/model.ckpt': 'SSA-COMET-MTL',
    'checkpoints/afro_xlmr/model.safetensors': 'AfroXLM-R (safetensors)',
    'checkpoints/afro_xlmr/tokenizer.json': 'AfroXLM-R tokenizer',
}
for path, name in files.items():
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        size_mb = os.path.getsize(path) / 1024 / 1024
        print(f'  {name}: OK ({size_mb:.0f} MB)')
    else:
        raise RuntimeError(f'MISSING: {name} at {path}')
print('  All checkpoints present.')
" 2>&1

echo ""
echo "=== Setup complete ==="
