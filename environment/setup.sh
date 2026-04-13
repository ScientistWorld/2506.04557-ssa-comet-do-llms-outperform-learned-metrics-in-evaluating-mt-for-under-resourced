#!/bin/bash
# Environment setup — runs inside container at job startup.
# All packages are provided by the overlay filesystem at compute-node runtime.
# We print what's available and always succeed — actual verification happens in run.sh.

# Use overlay's Python 3.12 with its site-packages (overlay extracted at /squash-root)
OVERLAY_PYTHON="/squash-root/usr/local/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
OVERLAY_SITE="/squash-root/usr/local/lib/python3.12/site-packages"

if [ -x "$OVERLAY_PYTHON" ] && [ -d "$OVERLAY_SITE" ]; then
    export PATH="$(dirname $OVERLAY_PYTHON):$PATH"
    export PYTHONPATH="$OVERLAY_SITE:$PYTHONPATH"
fi

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

echo "Available packages:"
python3 -c "import numpy; print('  numpy:', numpy.__version__)" 2>/dev/null || echo "  numpy: not yet available"
python3 -c "import scipy; print('  scipy:', scipy.__version__)" 2>/dev/null || echo "  scipy: not yet available"
python3 -c "import sacrebleu; print('  sacrebleu:', sacrebleu.__version__)" 2>/dev/null || echo "  sacrebleu: not yet available"
python3 -c "import torch; print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null || echo "  torch: not yet available"
python3 -c "import transformers; print('  transformers:', transformers.__version__)" 2>/dev/null || echo "  transformers: not yet available"
python3 -c "from comet import load_from_checkpoint; print('  comet: OK')" 2>/dev/null || echo "  comet: not yet available"

echo "=== Setup complete ==="
