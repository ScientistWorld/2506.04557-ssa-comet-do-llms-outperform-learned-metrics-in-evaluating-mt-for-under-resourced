#!/bin/bash
# Diagnostic test: write Python to file, then run.
# Previous jobs had SIGKILL before producing any output.
# This test aims to find exactly where it dies.

set -e

cd /home/user

unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="/home/user/.local:/home/user:$PYTHONPATH"
export HF_HOME="/home/user/shared/hf_cache"
export TRANSFORMERS_CACHE="/home/user/shared/hf_cache"
export COMET_CACHE_DIR="/home/user/shared/hf_cache"

echo "=========================================="
echo "Container Diagnostic"
echo "=========================================="

python3 --version
echo "CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"

# Write Python script to file using printf (no heredoc)
printf '%s\n' \
    'import sys, os, time' \
    'sys.path.insert(0, "/home/user/.local")' \
    'sys.path.insert(0, "/home/user")' \
    'os.environ["CUDA_VISIBLE_DEVICES"] = ""' \
    '' \
    'print("[1] numpy..."); import numpy as np; print("  " + np.__version__)' \
    'print("[2] scipy..."); import scipy; print("  " + scipy.__version__)' \
    'print("[3] comet..."); from comet import load_from_checkpoint; print("  OK")' \
    'print("[4] data_loader..."); from eval.data_loader import load_ssa_mte_test; print("  OK")' \
    '' \
    'print("[5] Load COMET model...")' \
    'model = load_from_checkpoint("/home/user/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt")' \
    'print("  Model loaded!")' \
    '' \
    'print("[6] Load eng-amh test data...")' \
    'data = load_ssa_mte_test("eng-amh")' \
    'print("  " + str(len(data)) + " samples")' \
    'idx = np.random.choice(len(data), 20, replace=False)' \
    'sample = [data[i] for i in idx]' \
    'print("  Sampled 20")' \
    '' \
    'print("[7] Run COMET inference (batch=8, CPU)...")' \
    'comet_data = [{"src": d["src"], "mt": d["mt"], "ref": d["ref"]} for d in sample]' \
    't0 = time.time()' \
    'scores = model.predict(comet_data, batch_size=8, gpus=0)' \
    'elapsed = time.time() - t0' \
    'print("  Done in %.1fs" % elapsed)' \
    'print("  First 3 scores: " + str(list(scores.segment_scores[:3])))' \
    '' \
    'from scipy.stats import spearmanr' \
    'human = np.array([d["z_score"] for d in sample])' \
    'sr, _ = spearmanr(list(scores.segment_scores), human)' \
    'print("  Spearman: %.3f" % sr)' \
    '' \
    'print("SUCCESS")' \
    > /home/user/tmp/diag.py

echo ""
echo "[Running diagnostic...]"
python3 /home/user/tmp/diag.py

echo ""
echo "=========================================="
echo "Diagnostic complete!"
echo "=========================================="
