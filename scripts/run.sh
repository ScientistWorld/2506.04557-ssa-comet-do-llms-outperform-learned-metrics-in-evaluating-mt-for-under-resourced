#!/bin/bash
# Full evaluation: Using unbabel-comet library's native predict() method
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

# Copy checkpoint to /tmp (local SSD) for faster loading than GPFS
CKPT_SRC="/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt"
CKPT_LOCAL="/tmp/model.ckpt"
if [ ! -f "$CKPT_LOCAL" ]; then
    echo ""
    echo "=== Copying checkpoint to /tmp (local SSD, faster than GPFS) ==="
    cp "$CKPT_SRC" "$CKPT_LOCAL" &
    CP_PID=$!
    # Show progress every 30s
    while kill -0 $CP_PID 2>/dev/null; do
        sleep 30
        if [ -f "$CKPT_LOCAL" ]; then
            SIZE=$(du -sh "$CKPT_LOCAL" 2>/dev/null | awk '{print $1}')
            echo "  Copying... $SIZE copied"
        fi
    done
    wait $CP_PID
    echo "Checkpoint copied to /tmp ($(du -sh $CKPT_LOCAL | awk '{print $1}'))"
else
    echo "Checkpoint already in /tmp ($(du -sh $CKPT_LOCAL | awk '{print $1}'))"
fi

# Update eval script to use local checkpoint
sed -i 's|CKPT = "/home/user/checkpoints/.*"|CKPT = "/tmp/model.ckpt"|' /home/user/eval/comet_eval_direct.py

echo ""
echo "=== Full SSA-COMET Evaluation (comet library, direct forward) ==="
python3 /home/user/eval/comet_eval_direct.py 2>&1
echo "Exit code: $?"