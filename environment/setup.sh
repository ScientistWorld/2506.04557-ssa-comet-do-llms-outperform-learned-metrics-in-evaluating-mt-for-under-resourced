#!/bin/bash
# Environment setup — runs inside container at job startup (or build).
# Overlay provides Python 3.12 with CUDA torch packages on compute nodes.
# During container build, overlay packages are not available yet.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

echo "Verifying packages..."

# Core packages — always available
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"

# Overlay packages (torch, transformers, comet) — available at runtime on compute nodes.
# During container build they may not be present, so check and warn, don't fail.
if python3 -c "import torch" 2>/dev/null; then
    python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
else
    echo "torch: overlay (available at compute node runtime)"
fi
if python3 -c "import transformers" 2>/dev/null; then
    python3 -c "import transformers; print('transformers:', transformers.__version__)"
else
    echo "transformers: overlay (available at compute node runtime)"
fi
if python3 -c "from comet import load_from_checkpoint; print('comet: OK')" 2>/dev/null; then
    :
else
    echo "comet: overlay (available at compute node runtime)"
fi

echo "=== Setup complete ==="
