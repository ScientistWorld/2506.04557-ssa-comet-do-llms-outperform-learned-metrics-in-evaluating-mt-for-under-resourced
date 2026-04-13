#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Uninstall any pre-installed incompatible packages
echo "Cleaning up old packages..."
python3 -m pip uninstall -y torch transformers pytorch-lightning torchmetrics sentencepiece datasets unbabel-comet numpy 2>/dev/null || true

# ── Install torch ─────────────────────────────────────────────────────────────
# Strategy: try pip install first (CUDA then CPU), which handles compatibility
# Better than manual wheel management since pip validates the package.

install_torch() {
    local index_url="$1"
    local desc="$2"
    echo "Installing torch from $index_url ($desc)..."
    if python3 -m pip install --no-cache-dir \
        --timeout 900 \
        "torch>=2.0" \
        --index-url "$index_url" 2>&1; then
        return 0
    fi
    return 1
}

CUDA_INDEX="https://download.pytorch.org/whl/cu121"
CPU_INDEX="https://download.pytorch.org/whl/cpu"

# Check if existing torch has CUDA
if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "torch already has CUDA: $(python3 -c 'import torch; print(torch.__version__)')"
elif install_torch "$CUDA_INDEX" "CUDA 12.1"; then
    echo "CUDA torch installed: $(python3 -c 'import torch; print(torch.__version__)')"
    # Verify CUDA works
    if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        echo "  CUDA detected: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')"
    else
        echo "  CUDA installed but NOT detected — reinstalling..."
        install_torch "$CUDA_INDEX" "CUDA 12.1 retry" || install_torch "$CPU_INDEX" "CPU fallback"
    fi
else
    install_torch "$CPU_INDEX" "CPU only"
fi

echo "=== Installing transformers, comet, and remaining packages ==="
python3 -m pip install --no-cache-dir \
    "numpy<2" \
    scipy \
    sacrebleu \
    "transformers>=4.30,<5.0" \
    "unbabel-comet>=2.0" \
    sentencepiece \
    datasets

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')"

echo "=== Setup complete ==="
