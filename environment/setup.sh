#!/bin/bash
# Environment setup — runs inside container at job startup.
# All packages are provided by the overlay filesystem at compute-node runtime.
# We print what's available and always succeed — actual verification happens in run.sh.

# Find overlay Python 3.12 — try ext3 overlay mount first, then squashfs
OVERLAY_PYTHON=""
OVERLAY_SITE=""
for mountpt in /var/apptainer/mnt /squash-root; do
    candidate_python="$mountpt/usr/local/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"
    candidate_site="$mountpt/usr/local/lib/python3.12/site-packages"
    if [ -x "$candidate_python" ] && [ -d "$candidate_site" ]; then
        OVERLAY_PYTHON="$candidate_python"
        OVERLAY_SITE="$candidate_site"
        export PATH="$(dirname $OVERLAY_PYTHON):$PATH"
        export PYTHONPATH="$OVERLAY_SITE:$PYTHONPATH"
        break
    fi
done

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
