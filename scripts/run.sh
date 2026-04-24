#!/bin/bash
set -euo pipefail

cd /home/user

source /home/user/scripts/common_env.sh

echo "=== SSA-COMET Split Evaluation Job ==="
python3 --version
python3 - <<'PY'
import os

paths = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
print("LD_LIBRARY_PATH head:")
for item in paths[:6]:
    print("  ", item)
PY
python3 -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
python3 -c "import transformers; print('transformers:', transformers.__version__)"
python3 -c "import comet; print('comet:', comet.__version__)"

bash /home/user/scripts/evaluate_train.sh \
  --method bleu \
  --method chrf++ \
  --method ssa_comet_mtl \
  --method ssa_comet_mtl_qe

bash /home/user/scripts/evaluate_test.sh \
  --method bleu \
  --method chrf++ \
  --method ssa_comet_mtl \
  --method ssa_comet_mtl_qe
