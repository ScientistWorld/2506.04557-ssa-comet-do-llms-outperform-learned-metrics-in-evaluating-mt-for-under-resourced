#!/bin/bash
# Environment setup — runs inside container at job startup.
# All packages are pre-installed in the container at build time.
# This is a lightweight verification script.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Verify key packages are available
python3 -c "import torch; print('torch:', torch.__version__)"
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
