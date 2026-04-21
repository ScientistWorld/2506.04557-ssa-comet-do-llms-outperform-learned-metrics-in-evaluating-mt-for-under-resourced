#!/bin/bash
set -euo pipefail

cd /home/user

export PYTHONPATH="/home/user/.local:/home/user:${PYTHONPATH:-}"
export HF_HOME="/home/user/shared/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache"
export COMET_CACHE_DIR="/home/user/shared/hf_cache"
export HF_HUB_OFFLINE=1

echo "=== SSA-COMET Reproduction Job ==="
python3 --version
python3 -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import comet; print('comet:', comet.__version__)"

bash /home/user/scripts/reproduce.sh
python3 /home/user/validate.py --compare
