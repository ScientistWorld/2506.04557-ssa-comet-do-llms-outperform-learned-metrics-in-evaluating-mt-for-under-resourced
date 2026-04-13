#!/bin/bash
# Environment setup — runs inside container at job startup.
# Packages are pre-installed in the overlay at /home/user/.local.
# This script verifies the environment is ready.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Add .local packages to Python path so the system Python can find them
export PYTHONPATH="/home/user/.local:$PYTHONPATH"

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
