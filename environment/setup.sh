#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip (fast, incremental installs).

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Install core packages
echo "Installing core packages..."
python3 -m pip install --quiet --no-cache-dir numpy scipy sacrebleu || true

# Install torch (CPU — avoids large CUDA download which may timeout)
echo "Installing torch (CPU)..."
python3 -m pip install --quiet --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu || true

# Install transformers and comet
echo "Installing transformers and comet..."
python3 -m pip install --quiet --no-cache-dir transformers unbabel-comet || true

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
