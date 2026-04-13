#!/bin/bash
# Environment setup — runs inside container at job startup.
# Scheduler uses `uv pip install`. CPU torch installed (fast). CUDA torch in job runtime.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Install CPU torch (small, fast - ~200MB)
echo "Installing torch (CPU)..."
uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining packages
echo "Installing transformers, datasets, sentencepiece..."
uv pip install transformers datasets sentencepiece

# Install unbabel-comet
echo "Installing unbabel-comet..."
uv pip install unbabel-comet

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
echo "NOTE: Job runtime will install torch+cu121 for GPU support"
