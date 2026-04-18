#!/bin/bash
# Environment setup — runs inside container at job startup.
# Python packages are installed via pip.
# Pre-downloaded CUDA wheels are in /home/user/tmp/wheels/ for fast install.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Remove any broken packages from /home/user/.local that conflict with system packages
echo "Removing broken packages from .local..."
rm -rf /home/user/.local/numpy /home/user/.local/numpy*.dist-info /home/user/.local/numpy.libs 2>/dev/null || true
rm -rf /home/user/.local/scipy /home/user/.local/scipy*.dist-info /home/user/.local/scipy.libs 2>/dev/null || true

# Use system Python packages (numpy, scipy already installed at /usr/local)
export PYTHONPATH="/home/user:$PYTHONPATH"

# Uninstall any pre-installed incompatible packages in system site
python3 -m pip uninstall -y torch torchvision torchaudio pytorch-lightning torchmetrics 2>/dev/null || true

# ── Install torch from pre-downloaded wheels ──────────────────────────────────
# Wheels are at /home/user/tmp/wheels/ (pre-downloaded from PyTorch CDN).
# Using local files avoids CDN timeouts for 2GB+ downloads.

WHEEL_DIR="/home/user/tmp/wheels"
TORCH_WHEEL="$WHEEL_DIR/torch_cu118.whl"
TORCHVISION_WHEEL="$WHEEL_DIR/torchvision_cu118.whl"
TORCHAUDIO_WHEEL="$WHEEL_DIR/torchaudio_cu118.whl"

CUDA_INDEX="https://download.pytorch.org/whl/cu121"
CPU_INDEX="https://download.pytorch.org/whl/cpu"

echo "Installing torch from local wheels..."
if [ -f "$TORCH_WHEEL" ]; then
    echo "  torch: $TORCH_WHEEL"
    python3 -m pip install --no-cache-dir "$TORCH_WHEEL" || {
        echo "  Local torch install failed, trying CDN..."
        python3 -m pip install --no-cache-dir "torch>=2.0" --index-url "$CUDA_INDEX" || \
        python3 -m pip install --no-cache-dir "torch>=2.0" --index-url "$CPU_INDEX" || true
    }
else
    echo "  Local wheel not found, trying PyTorch CDN..."
    python3 -m pip install --no-cache-dir "torch>=2.0" --index-url "$CUDA_INDEX" || \
    python3 -m pip install --no-cache-dir "torch>=2.0" --index-url "$CPU_INDEX"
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

echo "=== Installing remaining packages ==="
python3 -m pip install --no-cache-dir \
    sacrebleu \
    sentencepiece \
    entmax

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"

echo "=== Setup complete ==="
