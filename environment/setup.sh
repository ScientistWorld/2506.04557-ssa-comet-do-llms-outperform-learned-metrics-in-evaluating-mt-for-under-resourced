#!/bin/bash
# Environment setup — runs inside container at job startup.
# Installs all Python packages needed for SSA-COMET evaluation.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Set up Python packages directory
export UV_SYSTEM_PYTHON=1
export UV_BREAK_SYSTEM_PACKAGES=1

# Install packages using pip (pip3 works in container runtime, not during build)
pip3 install --no-cache-dir \
    numpy scipy \
    torch --index-url https://download.pytorch.org/whl/cu121 \
    transformers datasets sentencepiece \
    sacrebleu

# Install unbabel-comet (includes comet library)
pip3 install --no-cache-dir unbabel-comet

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
