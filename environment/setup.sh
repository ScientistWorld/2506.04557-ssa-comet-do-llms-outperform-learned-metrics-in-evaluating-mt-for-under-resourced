#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip.
# Pre-downloaded CUDA wheels are in /home/user/tmp/wheels/ for fast install.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Uninstall any pre-installed incompatible packages
echo "Cleaning up old packages..."
python3 -m pip uninstall -y torch torchvision torchaudio transformers pytorch-lightning torchmetrics sentencepiece datasets unbabel-comet numpy 2>/dev/null || true

# ── Install torch from pre-downloaded wheels ──────────────────────────────────
# Wheels are at /home/user/tmp/wheels/ (pre-downloaded from PyTorch CDN).
# Using local files avoids CDN timeouts for 2GB+ downloads.

WHEEL_DIR="/home/user/tmp/wheels"
TORCH_WHEEL="$WHEEL_DIR/torch_cu118.whl"
TORCHVISION_WHEEL="$WHEEL_DIR/torchvision_cu118.whl"
TORCHAUDIO_WHEEL="$WHEEL_DIR/torchaudio_cu118.whl"

echo "Installing torch from local wheels..."
if [ -f "$TORCH_WHEEL" ]; then
    echo "  torch: $TORCH_WHEEL"
    python3 -m pip install --no-cache-dir "$TORCH_WHEEL" || {
        echo "  Local torch install failed, trying cu121 CDN..."
        python3 -m pip install --no-cache-dir --timeout 900 "torch>=2.0" --index-url https://download.pytorch.org/whl/cu121 || true
    }
else
    echo "  Local wheel not found, trying PyTorch CDN..."
    python3 -m pip install --no-cache-dir --timeout 900 "torch>=2.0" --index-url https://download.pytorch.org/whl/cu121 || \
    python3 -m pip install --no-cache-dir --timeout 900 "torch>=2.0" --index-url https://download.pytorch.org/whl/cu118 || \
    python3 -m pip install --no-cache-dir --timeout 900 "torch>=2.0" --index-url https://download.pytorch.org/whl/cpu
fi

# Install torchvision and torchaudio if available
if [ -f "$TORCHVISION_WHEEL" ]; then
    echo "Installing torchvision from local wheel..."
    python3 -m pip install --no-cache-dir "$TORCHVISION_WHEEL" || true
fi
if [ -f "$TORCHAUDIO_WHEEL" ]; then
    echo "Installing torchaudio from local wheel..."
    python3 -m pip install --no-cache-dir "$TORCHAUDIO_WHEEL" || true
fi

# Verify CUDA is working
if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "  CUDA detected: $(python3 -c 'import torch; print(torch.__version__ + " | " + torch.cuda.get_device_name(0))')"
else
    echo "  WARNING: CUDA not available, falling back to CPU"
    echo "  torch: $(python3 -c 'import torch; print(torch.__version__)')"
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
