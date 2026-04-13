#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip with pinned compatible versions.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Uninstall any pre-installed incompatible packages
echo "Cleaning up old packages..."
python3 -m pip uninstall -y torch transformers pytorch-lightning torchmetrics sentencepiece datasets unbabel-comet numpy 2>/dev/null || true

# Install torch from PyTorch index (CPU)
echo "Installing torch 2.0.1 (CPU)..."
python3 -m pip install --quiet --no-cache-dir "torch>=2.0" --index-url https://download.pytorch.org/whl/cpu

# Install all remaining packages with pinned versions (compatible with torch 2.x)
echo "Installing transformers, comet, and remaining packages..."
python3 -m pip install --quiet --no-cache-dir \
    "numpy<2" \
    scipy \
    sacrebleu \
    "transformers>=4.30,<5.0" \
    "unbabel-comet>=2.0" \
    sentencepiece \
    datasets

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="