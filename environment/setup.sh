#!/bin/bash
# Environment setup — runs inside container at job startup.
# Uses uv pip to install packages (works even when pip is broken).

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

# Use uv to upgrade packages (system Python has old PyTorch/transformers)
echo "Installing/upgrading Python packages via uv..."
uv pip install --system --upgrade \
    "torch>=2.0.0" \
    "transformers>=4.40.0" \
    numpy \
    scipy \
    sentencepiece \
    sacrebleu \
    entmax \
    safetensors \
    huggingface-hub \
    unbabel-comet \
    2>&1 | tail -5

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import comet; print('comet:', comet.__version__)"

echo "=== Setup complete ==="