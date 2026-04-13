#!/bin/bash
# Environment setup — runs inside container at job startup.
# All packages are provided by the overlay filesystem at compute-node runtime.
# This script runs during both container build (fakeroot) and job execution.
# We print what's available and always succeed — actual verification happens in run.sh.

# Ensure overlay Python 3.12 is used (overlay's site-packages are built for py3.12)
if [ -f /squash-root/usr/local/bin/python3 ]; then
    export PATH="/squash-root/usr/local/bin:$PATH"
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
