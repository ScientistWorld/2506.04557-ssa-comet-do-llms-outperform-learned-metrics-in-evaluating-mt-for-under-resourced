#!/bin/bash
# Environment setup — runs inside container at job startup.
# Uses uv pip to install packages (works even when pip is broken).

set -euo pipefail

echo "=== SSA-COMET Environment Setup ==="
echo "Python: $(python3 --version)"

run_and_tail() {
    local log_file="$1"
    shift
    set +e
    "$@" >"$log_file" 2>&1
    local status=$?
    set -e
    tail -50 "$log_file"
    return "$status"
}

# Reinstall the CUDA stack with a pinned PyTorch build. The unpinned install
# could resolve a torch/NCCL combination that fails at import time on the job
# nodes (`libtorch_cuda.so: undefined symbol: ncclCommWindowDeregister`).
echo "Removing previously installed torch/CUDA wheel packages..."
python3 -m pip uninstall -y \
    torch \
    triton \
    nvidia-nccl-cu12 \
    nvidia-cudnn-cu12 \
    nvidia-cublas-cu12 \
    nvidia-cuda-runtime-cu12 \
    nvidia-cuda-nvrtc-cu12 \
    nvidia-cufft-cu12 \
    nvidia-curand-cu12 \
    nvidia-cusolver-cu12 \
    nvidia-cusparse-cu12 \
    nvidia-cuda-cupti-cu12 \
    2>/dev/null || true

echo "Installing pinned PyTorch cu121 stack via uv..."
run_and_tail /tmp/ssa_torch_install.log \
    uv pip install --system --index-url https://download.pytorch.org/whl/cu121 \
    "torch==2.4.1"

echo "Installing/upgrading remaining Python packages via uv..."
run_and_tail /tmp/ssa_python_install.log \
    uv pip install --system --upgrade \
    --index-url https://download.pytorch.org/whl/cu121 \
    --extra-index-url https://pypi.org/simple \
    "torch==2.4.1" \
    "numpy<2" \
    "scipy<1.14" \
    "transformers==4.41.2" \
    "huggingface-hub==0.24.6" \
    "tokenizers<0.20" \
    "sentencepiece>=0.1.99" \
    "sacrebleu>=2.4.2" \
    "entmax>=1.3" \
    "safetensors>=0.4.3" \
    "pytorch-lightning>=2.0,<2.5" \
    "torchmetrics<1.5" \
    "unbabel-comet==2.2.4"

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
python3 -m pip show torch nvidia-nccl-cu12 | sed -n '1,40p'
python3 -c "import scipy; print('scipy:', scipy.__version__)"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import comet; print('comet:', comet.__version__)"

echo "=== Setup complete ==="
