#!/bin/bash
# Full evaluation: DirectComet with corrected head (self.ff) on all 11 LPs
set -e
cd /home/user

# Print environment info
echo "=== Environment Info ==="
echo "Python: $(python3 --version)"
echo "CUDA available: $(python3 -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'N/A')"
echo "GPFS workspace: $(pwd)"
echo "HF cache: ${HF_HOME:-/home/user/shared/hf_cache}"
echo "CKPT size: $(ls -lh /home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt 2>/dev/null | awk '{print $5}')"
echo "Encoder size: $(ls -lh /home/user/checkpoints/afro_xlmr/model.safetensors 2>/dev/null | awk '{print $5}')"
echo ""

echo "=== Full SSA-COMET Evaluation ==="
# Run with explicit error handling
python3 /home/user/eval/incremental_eval_direct.py 2>&1
echo "Exit code: $?"