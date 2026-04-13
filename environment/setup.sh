#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python 3.12 is installed in container. Use uv for fast installation.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Install Python 3.12 from deadsnakes PPA (needed for overlay packages)
echo "Adding deadsnakes PPA..."
apt-get update
apt-get install -y --no-install-recommends software-properties-common || true
add-apt-repository -y ppa:deadsnakes/ppa || true
apt-get update
apt-get install -y --no-install-recommends python3.12 python3.12-dev python3.12-distutils || true

# Make python3.12 the default
update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 || true
update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 || true
update-alternatives --install /usr/bin/pip3 pip3 /usr/bin/pip3.12 1 || true

echo "Python 3.12: $(python3 --version)"

# Use uv for fast package installation
export UV_SYSTEM_PYTHON=1 UV_BREAK_SYSTEM_PACKAGES=1 UV_PIP_INDEX_URL="https://pypi.org/simple"

echo "Installing packages with uv..."
uv pip install --system numpy scipy || true
uv pip install --system torch --index-url https://download.pytorch.org/whl/cu121 || true
uv pip install --system transformers datasets sentencepiece sacrebleu || true
uv pip install --system unbabel-comet || true

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
