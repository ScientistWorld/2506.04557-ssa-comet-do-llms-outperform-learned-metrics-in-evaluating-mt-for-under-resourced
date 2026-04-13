#!/bin/bash
# Environment setup — runs inside container at job startup.
# Installs torch with CUDA support for GPU inference.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Install torch with CUDA 12.1 support from PyTorch index
echo "Installing torch with CUDA 12.1..."
pip3 install --timeout=3600 torch --index-url https://download.pytorch.org/whl/cu121 || \
    pip3 install --timeout=3600 torch --index-url https://download.pytorch.org/whl/cu118 || \
    echo "WARNING: torch CUDA install failed, will try CPU fallback"
    pip3 install torch --index-url https://download.pytorch.org/whl/cpu || true

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
