#!/bin/bash
# Common runtime environment for SSA-COMET jobs.

set -euo pipefail

export PYTHONPATH="/home/user:${PYTHONPATH:-}"
export HF_HOME="/home/user/data/downloads/hf_cache"
export TRANSFORMERS_CACHE="/home/user/data/downloads/hf_cache"
export COMET_CACHE_DIR="/home/user/data/downloads/hf_cache"
export HF_HUB_OFFLINE=1

mkdir -p "${HF_HOME}"

# Prefer wheel-bundled CUDA/NCCL libraries over host libraries injected by
# `apptainer --nv`. This avoids symbol mismatches such as
# `ncclCommWindowDeregister` when importing torch inside the container.
_wheel_cuda_libs="$(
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

if [ -n "${_wheel_cuda_libs}" ]; then
    export LD_LIBRARY_PATH="${_wheel_cuda_libs}:${LD_LIBRARY_PATH:-}"
fi
