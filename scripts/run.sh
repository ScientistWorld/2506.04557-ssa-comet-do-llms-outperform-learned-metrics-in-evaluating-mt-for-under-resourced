#!/bin/bash
# Run COMET evaluation with GPU on compute node using comet library directly
set -e
cd /home/user

echo "=== SSA-COMET GPU Evaluation (comet library) ==="
echo "Python: $(python3 --version)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"

export PYTHONPATH="/home/user:$PYTHONPATH"
export HF_HOME="/home/user/shared/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache"

echo "Running evaluation..."
/home/user/venv/bin/python3 /home/user/eval/comet_eval.py 2>&1
echo "Exit code: $?"