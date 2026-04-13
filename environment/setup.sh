#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip (fast, incremental installs).
# The overlay is sometimes unavailable on compute nodes, so we install directly.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Install core packages that may not be in the base container
echo "Installing core packages..."
python3 -m pip install --quiet numpy scipy sacrebleu || true

# Install torch (CPU version — faster install, avoids 8GB CUDA download timeout)
echo "Installing torch (CPU)..."
python3 -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu || true

# Install transformers and comet
echo "Installing transformers, datasets, sentencepiece..."
python3 -m pip install --quiet transformers datasets sentencepiece || true

# Install unbabel-comet
echo "Installing unbabel-comet..."
python3 -m pip install --quiet unbabel-comet || true

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
