#!/bin/bash
# Run COMET evaluation using venv with transformers 4.57
set -e
cd /home/user

echo "=== SSA-COMET GPU Evaluation ==="
echo "Using venv Python..."
source /home/user/venv/bin/activate
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"
echo "Transformers: $(python -c 'import transformers; print(transformers.__version__)')"
echo "COMET: $(python -c 'import comet; print(comet.__version__)')"

export PYTHONPATH="/home/user:$PYTHONPATH"
export HF_HOME="/home/user/shared/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache"
export HF_HUB_OFFLINE=1

echo "Running evaluation with comet library..."
python /home/user/eval/comet_eval.py 2>&1
echo "Exit code: $?"