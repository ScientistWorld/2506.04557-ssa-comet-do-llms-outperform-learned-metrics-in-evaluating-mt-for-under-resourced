#!/bin/bash
# Run COMET evaluation
set -e
cd /home/user

echo "=== SSA-COMET GPU Evaluation ==="
echo "Python: $(python3 --version)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"

export PYTHONPATH="/home/user:$PYTHONPATH"
export HF_HOME="/home/user/shared/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache"
export HF_HUB_OFFLINE=1

echo "Running diagnostic..."
python3 /home/user/eval/diagnostic.py 2>&1 || echo "Diagnostic failed"

echo "Running evaluation with direct COMET..."
python3 /home/user/eval/minimal_eval.py 2>&1
echo "Exit code: $?"