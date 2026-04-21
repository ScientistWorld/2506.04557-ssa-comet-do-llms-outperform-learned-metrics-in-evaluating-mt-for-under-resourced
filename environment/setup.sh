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

# Prefer wheel-bundled CUDA/NCCL libraries during verification, matching the
# runtime job environment in scripts/common_env.sh.
WHEEL_CUDA_LIBS="$(
python3 - <<'PY'
import os
import site

roots = []
for path in site.getsitepackages():
    if os.path.isdir(path):
        roots.append(path)
user_site = site.getusersitepackages()
if isinstance(user_site, str) and os.path.isdir(user_site):
    roots.append(user_site)

rel_paths = [
    "torch/lib",
    "nvidia/nccl/lib",
    "nvidia/cublas/lib",
    "nvidia/cuda_runtime/lib",
    "nvidia/cuda_nvrtc/lib",
    "nvidia/cudnn/lib",
    "nvidia/cufft/lib",
    "nvidia/curand/lib",
    "nvidia/cusolver/lib",
    "nvidia/cusparse/lib",
]

seen = []
for root in roots:
    for rel in rel_paths:
        candidate = os.path.join(root, rel)
        if os.path.isdir(candidate) and candidate not in seen:
            seen.append(candidate)

print(":".join(seen))
PY
)"

if [ -n "${WHEEL_CUDA_LIBS}" ]; then
    export LD_LIBRARY_PATH="${WHEEL_CUDA_LIBS}:${LD_LIBRARY_PATH:-}"
fi

echo "=== Verifying installations ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)"
python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import comet; print('comet:', comet.__version__)"

echo "=== Setup complete ==="
