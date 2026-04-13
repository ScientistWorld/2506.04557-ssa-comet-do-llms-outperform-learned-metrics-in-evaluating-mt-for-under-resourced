#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip.
# Container has old incompatible packages — uninstall them first.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Uninstall any pre-installed incompatible packages
echo "Cleaning up old packages..."
python3 -m pip uninstall -y torch transformers pytorch-lightning torchmetrics sentencepiece datasets unbabel-comet 2>/dev/null || true

# Install torch (CPU) from PyTorch index
echo "Installing torch (CPU)..."
python3 -m pip install --quiet --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install all remaining packages from PyPI together (pip resolves compatible versions)
echo "Installing transformers, comet, and remaining packages..."
python3 -m pip install --quiet --no-cache-dir \
    numpy scipy sacrebleu transformers unbabel-comet sentencepiece datasets

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="