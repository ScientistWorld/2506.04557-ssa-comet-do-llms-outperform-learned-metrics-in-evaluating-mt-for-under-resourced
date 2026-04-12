#!/bin/bash
# Environment setup — runs inside container at job startup.
# Installs all Python packages needed for SSA-COMET evaluation.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Install numpy and scipy from PyPI first (not on PyTorch index)
echo "Installing numpy..."
pip3 install --no-cache-dir --index-url https://pypi.org/simple/ numpy

echo "Installing scipy..."
pip3 install --no-cache-dir --index-url https://pypi.org/simple/ scipy

# Install torch from PyTorch index (GPU support)
echo "Installing torch..."
pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121

# Install remaining packages
echo "Installing transformers, datasets, sentencepiece, sacrebleu..."
pip3 install --no-cache-dir transformers datasets sentencepiece sacrebleu

# Install unbabel-comet
echo "Installing unbabel-comet..."
pip3 install --no-cache-dir unbabel-comet

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
